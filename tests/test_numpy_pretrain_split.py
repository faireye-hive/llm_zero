"""Regressões para a divisão de documentos de pré-treino; somente dados sintéticos."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np

from prepare_dataset import prepare
from split_dataset import document_key, split
from tokenizer_v4 import HybridTokenizerV4


ROOT = Path(__file__).resolve().parents[1]


class PretrainSplitTests(unittest.TestCase):
    def test_normalization_keeps_meaningful_accents_and_punctuation(self):
        self.assertEqual(document_key("  CADÊ\t o cafe\u0301 ?\r\n"),
                         document_key("Cadê o café?"))
        self.assertNotEqual(document_key("avô"), document_key("avó"))
        self.assertNotEqual(document_key("acabou?"), document_key("acabou!"))

    def test_cli_preserves_bytes_groups_variants_and_optional_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            originals = [f"  AÇÃO   número {i} !\r\n".encode() for i in range(60)]
            variants = [f"ac\u0327a\u0303o número {i}!\n".encode() for i in range(60)]
            # A última linha é um documento legítimo sem quebra de linha.
            variants[-1] = variants[-1].rstrip(b"\n")
            corpus = root/"corpus.txt"
            corpus.write_bytes(b"".join(originals + [b" \r\n"] + variants))
            for dedup in (False, True):
                out = root/f"split-{dedup}"
                cmd = [sys.executable,str(ROOT/"split_dataset.py"),str(corpus),
                       "--output",str(out),"--val-fraction",".25","--seed","42"]
                if dedup:
                    cmd.append("--deduplicate")
                result = subprocess.run(cmd, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr.decode())
                groups, all_lines = [], []
                for side in ("train","val"):
                    lines = (out/f"{side}.txt").read_bytes().splitlines(keepends=True)
                    groups.append({document_key(line.decode()) for line in lines})
                    all_lines += lines
                self.assertFalse(groups[0] & groups[1])
                self.assertTrue(all(groups))
                expected = originals if dedup else originals+variants
                self.assertEqual(Counter(all_lines), Counter(expected))
                report = json.loads((out/"split.json").read_text())
                self.assertEqual(report["input_documents"],120)
                self.assertEqual(report["duplicates_removed"],60 if dedup else 0)

    def test_exact_mode_preserves_historical_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = [f"Palavra  {i}.\r\n" for i in range(80)]*2
            (root/"corpus").write_bytes("".join(lines).encode())
            split(root/"corpus",root/"out",.27,44,group_by="exact")
            expected = {"train":[],"val":[]}
            for line in lines:
                raw = b"44:" + line.rstrip("\r\n").encode()
                n = int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),"big")
                expected["val" if n/2**64<.27 else "train"].append(line)
            for side, items in expected.items():
                self.assertEqual((root/"out"/f"{side}.txt").read_bytes(),"".join(items).encode())

    def test_prepare_can_reject_overlapping_external_splits_without_rewriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train,val = root/"tr",root/"va"
            train.write_bytes("CAFÉ  agora ?\r\nAmanhã.\n".encode())
            val.write_bytes("Cafe\u0301 agora?\n".encode())
            tok = HybridTokenizerV4()
            tok.save(root/"tok.json")
            out = root/"tokens"
            with self.assertRaisesRegex(ValueError,"Sobreposição"):
                prepare(train,val,root/"tok.json",out,check_normalized_overlap=True)
            self.assertFalse(out.exists())
            val.write_bytes("Outra  frase!\r\n".encode())
            result = subprocess.run([sys.executable,str(ROOT/"prepare_dataset.py"),
                                     "--train",str(train),"--val",str(val),
                                     "--tokenizer",str(root/"tok.json"),"--output",str(out),
                                     "--check-overlap"],capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(json.loads(result.stdout)["overlap_check"]["overlapping_validation_documents"],0)
            for src, name in ((train,"train"),(val,"val")):
                ids = np.fromfile(out/f"{name}.bin",dtype="<u4")
                self.assertEqual(tok.decode(ids.tolist()).encode(),src.read_bytes())


if __name__=="__main__":
    unittest.main()
