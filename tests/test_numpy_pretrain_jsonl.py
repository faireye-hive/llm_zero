"""Exercita as três CLIs de preparação com documentos sintéticos."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from pretrain_documents import read_jsonl
from tokenizer_v4 import HybridTokenizerV4

ROOT = Path(__file__).resolve().parents[1]


def cli(script, *args):
    return subprocess.run([sys.executable, str(ROOT/script), *map(str, args)],
                          capture_output=True, encoding="utf-8")


def write_rows(path, rows):
    path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\r\n"
                             for row in rows).encode("utf-8"))


class JsonlPretrainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_connected_split_training_text_only_and_exact_tokens(self):
        first = [
            {"source_id":"capitulo-x", "text":"  café aqui?\r\nSegundo período. \t", "other": True},
            {"source_id":"capitulo-x", "text":" AÇÃO   agora !"},
            {"source_id":"capitulo-y", "text":"Ação agora!"},
            {"source_id":"capitulo-y", "text":"Trecho ligado ao próximo registro."},
            {"text":"TRECHO LIGADO AO PRÓXIMO REGISTRO ."},
        ]
        more = [{"source_id":f"indep-{i}", "text":f"Outro  documento {i}."} for i in range(32)]
        corpus = self.root/"corpus.jsonl"
        out = self.root/"split"
        write_rows(corpus, first + more)
        result = cli("split_dataset.py", corpus, "--output", out, "--input-format", "jsonl",
                     "--val-fraction", ".5")
        self.assertEqual(result.returncode, 0, result.stderr)
        train, val = [out/f"{side}.jsonl" for side in ("train", "val")]
        sides = [list(read_jsonl(file)) for file in (train, val)]
        texts = [{text for text, _, _ in side} for side in sides]
        self.assertTrue(any({row["text"] for row in first} <= side for side in texts))
        self.assertEqual(sorted(raw for side in sides for _, _, raw in side),
                         sorted(raw for _, _, raw in read_jsonl(corpus)))
        dedup = self.root/"dedup"
        result = cli("split_dataset.py", corpus, "--output", dedup, "--input-format", "jsonl",
                     "--val-fraction", ".5", "--deduplicate")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((dedup/"split.json").read_text())
        self.assertEqual(report["duplicates_removed"], 2)

        tok_file = self.root/"tokenizer.json"
        result = cli("tokenizer_v4.py", "train", train, "--input-format", "jsonl",
                     "--vocab-size", "512", "--min-freq", "1", "--output", tok_file)
        self.assertEqual(result.returncode, 0, result.stderr)
        stats, _ = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(stats["documents"], len(sides[0]))
        self.assertEqual(stats["input_bytes"], sum(len(text.encode()) for text in texts[0]))
        tok = HybridTokenizerV4().load(tok_file)
        self.assertFalse(any(b"source_id" in piece or b"indep-" in piece
                             for piece in tok.vocab.values()))
        prepared = self.root/"prepared"
        result = cli("prepare_dataset.py", "--train", train, "--val", val,
                     "--tokenizer", tok_file, "--output", prepared, "--input-format", "jsonl")
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, side in zip(("train", "val"), sides):
            ids = np.fromfile(prepared/f"{name}.bin", dtype="<u4").tolist()
            bos, eos = tok.SPECIAL["<BOS>"], tok.SPECIAL["<EOS>"]
            self.assertEqual(ids.count(bos), len(side))
            self.assertEqual(ids.count(eos), len(side))
            offset = 0
            for text, _, _ in side:
                self.assertEqual(ids[offset], bos)
                end = ids.index(eos, offset)
                self.assertEqual(tok.decode(ids[offset:end+1]), text)
                offset = end + 1
            self.assertEqual(offset, len(ids))

    def test_external_splits_reject_duplicate_text_or_source_without_exposing_it(self):
        train, val = self.root/"train", self.root/"val"
        tok = self.root/"tok"
        HybridTokenizerV4().save(tok)
        output = self.root/"prepared"
        write_rows(train, [{"source_id": "sigiloso", "text": "Café  escondido ?\r\nmais"}])
        for rows, label in [
            ([{"text": "CAFÉ escondido? mais"}], "1 documento(s) por texto"),
            ([{"source_id": "sigiloso", "text": "Um trecho diferente."}], "1 por source_id"),
        ]:
            write_rows(val, rows)
            result = cli("prepare_dataset.py", "--train", train, "--val", val,
                         "--tokenizer", tok, "--output", output, "--input-format", "jsonl")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(label, result.stderr)
            self.assertNotIn("escondido", result.stderr)
            self.assertNotIn("sigiloso", result.stderr)
            self.assertFalse(output.exists())

    def test_error_is_atomic_for_bad_or_empty_dataset(self):
        corpus = self.root/"bad"
        for body in ['{"text":"conteúdo-secreto","source_id":12}\n',
                     '{"text":"conteúdo-secreto"\n',
                     '\n']:
            corpus.write_text(body, encoding="utf-8")
            output = self.root/"split"
            result = cli("split_dataset.py", corpus, "--output", output,
                         "--input-format", "jsonl")
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("conteúdo-secreto", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
