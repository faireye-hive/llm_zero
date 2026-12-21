import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmark_completion import generate_case, select_cases, summarize
from config import ModelConfig
from educational_numpy.checkpoint_v2 import save
from educational_numpy.data_v2 import DataV2
from educational_numpy.model import NumpyLLM
from educational_numpy.optimizer import AdamW
from prepare_dataset import prepare
from tokenizer_v4 import HybridTokenizerV4


class CompletionBenchmarkTests(unittest.TestCase):
    def test_stratified_fixed_selection_and_reencoding(self):
        tok = HybridTokenizerV4()
        tok._add(b"caf", "subword", 1)
        # Legal but intentionally non-canonical input; preserve exact text, not raw ID segmentation.
        text = "  café! 😊"
        bos, eos = (tok.SPECIAL[x] for x in ("<BOS>", "<EOS>"))
        docs = [[bos, *text.encode(), eos]] + [
            tok.encode(f"{i} " + "a " * n + "fim.", bos=True, eos=True)
            for i, n in enumerate([20, 24, 49, 55, 80, 100])
        ]
        ids = np.array([idx for doc in docs for idx in doc], dtype=np.uint32)
        a = select_cases(tok, ids, 64, 20, 42)
        self.assertEqual(a, select_cases(tok, ids, 64, 20, 42))
        self.assertEqual([case["bucket"] for case in a[:3]], ["curto", "medio", "longo"])
        self.assertEqual(len(a), len(docs))
        sample = next(case for case in a if case["bucket"] == "curto")
        self.assertTrue(sample["prefix_retokenized"])
        self.assertEqual(sample["prompt"] + sample["reference"], text)
        self.assertEqual(sample["prompt_tokens"], len(tok.encode(sample["prompt"], bos=True)))
        self.assertTrue(sample["reference_complete"])
        self.assertTrue(any(not case["reference_complete"] for case in a if case["bucket"] == "longo"))

    def test_mechanical_metrics(self):
        tok = HybridTokenizerV4()
        def result(chosen):
            def forward(ids):
                logits = np.zeros((1, len(ids[0]), tok.vocab_size))
                logits[0, -1, chosen] = 10
                return SimpleNamespace(data=logits)
            model = SimpleNamespace(cfg=SimpleNamespace(context=24), forward=forward)
            return generate_case(model, tok, " ação", 5, 3, 42)
        repeated = result(ord("a"))
        early = result(tok.SPECIAL["<EOS>"])
        self.assertEqual(repeated["repeated_token_trigrams"], 2)
        stats = summarize([repeated, early])
        self.assertEqual((stats["early_eos"], stats["token_budget"]), (1, 1))
        self.assertEqual(stats["generated_tokens"], {"min": 0, "median": 2.5, "max": 5})

    def test_real_cli_checkpoint_comparison_and_prompt_parity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tok = HybridTokenizerV4()
            tok_path = root/"tokenizer_v4.json"
            tok.save(tok_path)
            train, val = root/"train.txt", root/"val.txt"
            train.write_text("Amostra exclusiva de treino.\n", encoding="utf-8")
            val.write_text("  Ação, café 😊 e doce.\n" + "Grande teste " * 20 + "fim.\n",
                           encoding="utf-8")
            data = root/"data"
            prepare(train, val, tok_path, data)
            cfg = ModelConfig(tok.vocab_size, dim=8, layers=1, heads=2, hidden_dim=16, context=32)
            meta = {"version": 4, "step": 1, "config": cfg.to_dict(),
                    "data": DataV2(data, 32).identity}
            model = NumpyLLM(cfg)
            path = root/"one.npz"
            save(path, model, AdamW(list(model.params.values())), meta)
            other = root/"two.npz"
            shutil.copyfile(path, other)
            output = root/"comparison.json"
            subprocess.run([sys.executable, "benchmark_completion.py", "--model", str(path),
                            "--model", str(other), "--eval-data", str(data), "--output", str(output),
                            "--max-new-tokens", "4"], capture_output=True, check=True)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["cases"]), 2)
            self.assertNotIn(str(path), output.read_text(encoding="utf-8"))
            key = json.loads(output.with_suffix(".key.json").read_text(encoding="utf-8"))
            label = next(k for k, v in key.items() if v["checkpoint"] == str(path))
            for case in report["cases"]:
                run = subprocess.run([sys.executable, "chat.py", "--model", str(path),
                                      "--prompt", case["prompt"], "--max-new-tokens", "4"],
                                     check=True, capture_output=True)
                self.assertEqual(run.stdout.decode("utf-8"),
                                 case["prompt"] + case["models"][label]["completion"] + "\n")
                self.assertEqual(case["models"]["A"], case["models"]["B"])
            self.assertNotIn("exclusiva", output.read_text(encoding="utf-8"))

    def test_rejects_validation_binary_equal_to_training_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tok = HybridTokenizerV4()
            tok_path = root / "tokenizer_v4.json"
            tok.save(tok_path)
            train, val = root / "train.txt", root / "val.txt"
            train.write_text("Amostra exclusiva de treino.\n", encoding="utf-8")
            val.write_text("Amostra exclusiva de validação.\n", encoding="utf-8")
            prepare(train, val, tok_path, root / "data")
            # These files are individually legitimate; the comparison leaks
            # because its validation is the source checkpoint's train split.
            prepare(val, train, tok_path, root / "swapped")
            cfg = ModelConfig(tok.vocab_size, dim=8, layers=1, heads=2, hidden_dim=16, context=32)
            model = NumpyLLM(cfg)
            checkpoint = root / "source.npz"
            save(checkpoint, model, AdamW(list(model.parameters())), {
                "version": 4, "step": 1, "config": cfg.to_dict(),
                "data": DataV2(root / "data", 32).identity,
            })
            output = root / "report.json"
            run = subprocess.run([sys.executable, "benchmark_completion.py", "--model",
                                  str(checkpoint), "--eval-data", str(root / "swapped"),
                                  "--output", str(output)], text=True, capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("idêntica ao binário de treino", run.stderr)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".key.json").exists())


if __name__ == "__main__":
    unittest.main()
