import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.deduplicar_frases import deduplicate


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deduplicar_frases.py"


class DedupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="dados com espaços ")
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.entry = self.d / "meu treino.txt"
        self.out = self.d / "limpo novo.txt"

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)],
                              capture_output=True, text=True)

    def test_preserves_first_record_order_whitespace_and_line_endings(self):
        lines = [
            "\ufeff  Cafe\u0301   quente!\r\n", "Café quente!\n", "\r\n",
            "café quente!\n", "Cafe quente!\n", "Café quente?\n",
            "Café quente !\n", "Café quente!\n", "outra"
        ]
        original = "".join(lines).encode()
        self.entry.write_bytes(original)
        r = self.run_cli(self.entry, "-o", self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Duplicatas removidas: 2", r.stdout)
        self.assertEqual(self.out.read_bytes(),
                         "".join(lines[i] for i in [0, 2, 3, 4, 5, 6, 8]).encode())
        self.assertEqual(self.entry.read_bytes(), original)

    def test_ignore_case_is_optional_and_preserves_accents(self):
        self.entry.write_text("AÇÃO fina!\nação fina!\nacao fina!\nação fina?\n", encoding="utf-8")
        r = self.run_cli(self.entry, "--output", self.out, "--ignore-case")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "AÇÃO fina!\nacao fina!\nação fina?\n")

    def test_jsonl_keeps_entire_first_record_and_compares_text_only(self):
        self.entry = self.d / "t.jsonl"
        first = '\ufeff{ "text": "Café\\nna mesa.", "source_id": "primeira", "extra": [4, 2] }\r\n'
        duplicate = json.dumps({"text": " Cafe\u0301  na mesa. ", "source_id": "segunda"}) + "\n"
        last = '{"text":"Café na mesa!"}'
        self.entry.write_bytes((first + duplicate + last).encode())
        r = self.run_cli(self.entry, "-o", self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.out.read_bytes(), (first + last).encode())

    def test_invalid_record_does_not_leave_output_or_temp(self):
        self.entry.write_text('{"text":"linha válida"}\n{"text":123}\n', encoding="utf-8")
        r = self.run_cli(self.entry, "--format", "jsonl", "-o", self.out)
        self.assertEqual(r.returncode, 1)
        self.assertIn("linha 2", r.stderr)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.d.glob(".dedup-*")), [])

    def test_bad_utf8_and_invalid_surrogate_do_not_write(self):
        self.entry.write_bytes(b"bom\n\xff")
        p = self.run_cli(self.entry, "-o", self.out)
        self.assertEqual(p.returncode, 1)
        self.assertIn("UTF-8", p.stderr)
        self.assertFalse(self.out.exists())
        self.entry.write_bytes(b'{"text":"\\ud800"}\n')
        p = self.run_cli(self.entry, "--format", "jsonl", "-o", self.out)
        self.assertEqual(p.returncode, 1)
        self.assertIn("linha 1", p.stderr)
        self.assertFalse(self.out.exists())

    def test_dry_run_and_required_output(self):
        self.entry.write_text("dia\ndia\n", encoding="utf-8")
        r = self.run_cli(self.entry, "--dry-run", "-o", self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Duplicatas a remover: 1", r.stdout)
        self.assertFalse(self.out.exists())
        r = self.run_cli(self.entry)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--output", r.stderr)

    def test_does_not_overwrite_existing_path_or_source(self):
        self.entry.write_text("a\na\n", encoding="utf-8")
        self.out.write_text("não tocar\n", encoding="utf-8")
        for path in (self.out, self.entry):
            before = path.read_bytes()
            r = self.run_cli(self.entry, "-o", path)
            self.assertEqual(r.returncode, 1)
            self.assertIn("já existe", r.stderr)
            self.assertEqual(path.read_bytes(), before)

    def test_atomic_publication_refuses_racing_file(self):
        self.entry.write_text("pão\npão\n", encoding="utf-8")
        real_link = os.link

        def race(tmp, dst):
            Path(dst).write_text("de outro processo", encoding="utf-8")
            return real_link(tmp, dst)

        with patch("scripts.deduplicar_frases.os.link", side_effect=race):
            with self.assertRaisesRegex(FileExistsError, "já existe"):
                deduplicate(self.entry, self.out)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "de outro processo")
        self.assertEqual(list(self.d.glob(".dedup-*")), [])


if __name__ == "__main__":
    unittest.main()
