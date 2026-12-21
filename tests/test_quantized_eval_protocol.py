"""The protocol is retained when exporting and reopening quantized weights."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from config import ModelConfig
from educational_numpy.checkpoint_v2 import load_model, save
from educational_numpy.data_v2 import DataV2
from educational_numpy.model import NumpyLLM
from educational_numpy.optimizer import AdamW
from educational_numpy.quantization import weight_payload
from prepare_dataset import prepare
from tokenizer_v4 import HybridTokenizerV4


def run(*args):
    return subprocess.check_output([sys.executable, *map(str, args)], text=True)


class QuantizedEvalProtocolTests(unittest.TestCase):
    def test_new_export_preserves_policy_and_old_export_remains_compatible(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tok = HybridTokenizerV4()
            tok_path = root / "tokenizer_v4.json"
            tok.save(tok_path)
            train, val = root / "train.txt", root / "val.txt"
            train.write_text("O início é aqui.\n", encoding="utf-8")
            val.write_text("O fim é logo ali no final da rua da cidade.\n", encoding="utf-8")
            tokens = root / "data"
            prepare(train, val, tok_path, tokens)
            data = DataV2(tokens, 8, packed_eval="once")
            cfg = ModelConfig(tok.vocab_size, dim=8, heads=2, layers=1, hidden_dim=16, context=8)
            model = NumpyLLM(cfg)
            source = root / "source.npz"
            settings = {"packed_eval": "once", "sampling": "packed", "long_conversations": "error"}
            save(source, model, AdamW(list(model.parameters())), {
                "version": 4, "step": 1, "config": cfg.to_dict(), "data": data.identity,
                "settings": {**settings, "lr": 0.123},
            })

            def export(origin, path, *opts):
                return run("-m", "educational_numpy.complexity", "--model", origin,
                           "--export", path, *opts)

            def targets(path, *opts):
                return json.loads(run("chat.py", "--model", path, "--eval-data", tokens,
                                      "--eval-batches", "0", *opts))["all_tokens"]

            fresh, second, legacy, override = (root / name for name in
                                               ("new.npz", "again.npz", "old.npz", "override.npz"))
            export(source, fresh)
            self.assertEqual(load_model(fresh)[2]["settings"], settings)
            self.assertEqual(targets(fresh), targets(source))
            self.assertEqual(targets(fresh), len(data.arrays["val"]) - 1)

            export(fresh, second)
            self.assertEqual(load_model(second)[2]["settings"], settings)
            self.assertEqual(targets(second), targets(fresh))

            legacy.write_bytes(weight_payload(model, data.identity["tokenizer_sha256"], 0.01))
            self.assertNotIn("settings", load_model(legacy)[2])
            self.assertGreater(targets(legacy), targets(fresh))
            self.assertEqual(targets(legacy, "--packed-eval", "once"), targets(fresh))

            export(legacy, override, "--packed-eval", "once")
            self.assertEqual(load_model(override)[2]["settings"], {"packed_eval": "once"})
            self.assertEqual(targets(override), targets(fresh))

    def test_preserves_document_isolation_setting(self):
        tok = HybridTokenizerV4()
        cfg = ModelConfig(tok.vocab_size, dim=8, heads=2, layers=1, hidden_dim=16)
        packed = weight_payload(NumpyLLM(cfg), "digest", 0.01, evaluation_settings={
            "packed_document_isolation": True,
        })
        with np.load(io.BytesIO(packed), allow_pickle=False) as arrays:
            metadata = json.loads(arrays["__metadata__"].tobytes())
        self.assertTrue(metadata["settings"]["packed_document_isolation"])


if __name__ == "__main__":
    unittest.main()
