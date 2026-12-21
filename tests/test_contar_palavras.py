import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.contar_palavras import count_words


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "contar_palavras.py"


class WordCountTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)],
                              capture_output=True, text=True)

    def test_unicode_merging_and_distinct_lines(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root, "treino com espaço.txt")
            p.write_text("São SA\u0303O são\n\nAÇÃO ação ACAO\nSão.\n", encoding="utf-8-sig")
            counts, total = count_words(p, "txt", 2)
            self.assertEqual(total, 7)
            self.assertEqual((counts["são"].hits, counts["são"].lines), (4, 2))
            self.assertEqual([n for n, _ in counts["são"].examples], [1, 4])
            self.assertEqual(counts["ação"].hits, 2)
            self.assertEqual(counts["acao"].hits, 1)

    def test_hyphens_and_numeric_identifiers(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root, "texto.txt")
            p.write_text("Guarda-chuva, guarda‑chuva, d’água, D'ÁGUA, 42, H2O, 12-01, 12abc. Água.", encoding="utf-8")
            counts, total = count_words(p, "txt", 0)
            self.assertEqual(total, 5)
            self.assertEqual({k: v.hits for k, v in counts.items()},
                             {"guarda-chuva": 2, "d'água": 2, "água": 1})

    def test_groups_path_spaces_and_tsv_without_examples(self):
        with tempfile.TemporaryDirectory() as root:
            p, out = Path(root, "treino PT BR.txt"), Path(root, "lista nova.tsv")
            p.write_text("pão pão pão pão pão\nchá chá\nbolo\nágua água água\ncafé café café café\n", encoding="utf-8")
            r = self.run_cli(p, "--examples", "0", "--tsv", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("pão", r.stdout)
            with out.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
            self.assertEqual(rows, [
                ["ocorrencias", "palavra", "linhas_distintas"], ["1", "bolo", "1"],
                ["2", "chá", "1"], ["3", "água", "1"], ["4", "café", "1"]
            ])
            r2 = self.run_cli(p, "--min-count", "5", "--max-count", "0", "--examples", "0")
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("pão | 1 linha(s)", r2.stdout)

    def test_jsonl_metadata_and_embedded_newline(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root, "train.jsonl")
            p.write_text(json.dumps({"text": "farinha\nfarinha", "source_id": "fora"}) + "\n", encoding="utf-8")
            r = self.run_cli(p, "--min-count", "2", "--max-count", "2")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("farinha | 1 linha(s)", r.stdout)
            self.assertNotIn("fora", r.stdout)

    def test_invalid_utf8_and_jsonl_report_clear_errors(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root, "texto.txt")
            p.write_bytes(b"bom\xff")
            r = self.run_cli(p)
            self.assertEqual(r.returncode, 1)
            self.assertIn("UTF-8", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            p = Path(root, "texto.jsonl")
            p.write_text('\n{"source_id": "sem texto"}\n', encoding="utf-8")
            r = self.run_cli(p)
            self.assertEqual(r.returncode, 1)
            self.assertIn("linha 2", r.stderr)
            self.assertNotIn("Traceback", r.stderr)

    def test_existing_export_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root, "corpus.txt")
            p.write_text("chá", encoding="utf-8")
            r = self.run_cli(p, "--tsv", p)
            self.assertEqual(r.returncode, 1)
            self.assertEqual(p.read_text(encoding="utf-8"), "chá")

    def test_spreadsheet_treats_formula_like_snippet_as_text(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root, "dados.txt")
            out = Path(root, "lista.tsv")
            p.write_text("=palavra.\n", encoding="utf-8")
            self.assertEqual(self.run_cli(p, "--tsv", out).returncode, 0)
            with out.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
            self.assertEqual(rows[1][-1], "'=palavra.")

    def test_summary_suppresses_corpus(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root, "dados.txt")
            p.write_text("exemploprivado exemploprivado\n", encoding="utf-8")
            r = self.run_cli(p, "--summary-only")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("exemploprivado", r.stdout)
            self.assertIn("2 ocorrência(s): 1 palavra(s)", r.stdout)


if __name__ == "__main__":
    unittest.main()
