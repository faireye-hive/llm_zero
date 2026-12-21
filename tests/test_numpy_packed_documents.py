"""Document isolation in NumPy V3/V4, including checkpoint compatibility."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from config import ModelConfig
from educational_numpy.checkpoint_v2 import load_v4
from educational_numpy.data_v2 import BOS, EOS, DataV2, packed_document_count
from educational_numpy.model import NumpyLLM
from educational_numpy.training_v3 import (accumulate_gradients, corpus_totals,
                                           evaluate_v3, regularize_batch, token_byte_lengths)
from prepare_dataset import prepare
from tokenizer_v4 import HybridTokenizerV4
from tokenizer_v5 import SegmentationRegularizer


ROOT = Path(__file__).resolve().parents[1]


def toy_data(ids, context, *, packed_eval="once"):
    data = DataV2.__new__(DataV2)
    data.context = context
    data.sampling = "packed"
    data.packed_eval = packed_eval
    data.packed_document_isolation = True
    data.tok = HybridTokenizerV4()
    data.arrays = {split: np.asarray(ids) for split in ("train", "val")}
    data.packed_documents = {split: packed_document_count(ids) for split in data.arrays}
    return data


class PackedDocumentTests(unittest.TestCase):
    def test_attention_matches_single_document_at_different_offsets(self):
        model = NumpyLLM(ModelConfig(262, dim=16, heads=2, layers=2, hidden_dim=24, context=12))
        first = [[BOS, 65, EOS, BOS, 67, 10, 68],
                 [BOS, 66, 66, EOS, BOS, 67, 10]]
        next_doc_logits = model.forward([[BOS, 67, 10, 68]]).data[0]
        got = model.forward(first, packed_document_isolation=True).data
        np.testing.assert_allclose(got[0, 3:], next_doc_logits, atol=1e-6)
        np.testing.assert_allclose(got[1, 4:], next_doc_logits[:3], atol=1e-6)
        # Keep access to prior words INSIDE a document across a newline.
        other = model.forward([[BOS, 88, 10, 68]], packed_document_isolation=True).data[0]
        self.assertGreater(float(np.max(np.abs(other[-1] - next_doc_logits[-1]))), 1e-5)
        # Legacy packed model retains the original cross-document behavior.
        legacy = model.forward(first).data
        self.assertGreater(float(np.max(np.abs(legacy[0, 3:] - next_doc_logits))), 1e-5)

    def test_target_masks_validation_counters_and_gradients(self):
        ids = [BOS, 65, EOS, BOS, 67, EOS, BOS, 68, 69, EOS]
        model = NumpyLLM(ModelConfig(262, dim=8, heads=2, layers=1, hidden_dim=12, context=9))
        lengths = token_byte_lengths(HybridTokenizerV4())
        for width in (1, 2, 4, 9, 12):
            data = toy_data(ids, width)
            scored = [p for _, y, valid, _ in data.validation_batches(2, 0, 0) for p in y[valid].tolist()]
            self.assertEqual(scored, [65, EOS, 67, EOS, 68, 69, EOS])
            self.assertEqual(corpus_totals(data, lengths), {"canonical_targets": 7, "text_bytes": 4})
            # Exercise a validation cap which would select EOS→BOS only.
            if width == 1:
                seed = next(s for s in range(100)
                            if ids[int(np.random.default_rng(s).choice(len(ids)-1, 1, replace=False)[0])+1] == BOS)
                for protocol in ("once", "windows"):
                    data.packed_eval = protocol
                    weights = evaluate_v3(model, data, 1, 1, seed, lengths)
                    self.assertEqual(weights["all_tokens"], 1)
                    rng = np.random.default_rng(8)
                    for _ in range(32):
                        self.assertTrue(data.sample("train", 3, rng)[2].all())
        data = toy_data(ids, 9)
        batch = data.batch("train", [0])
        loss, mass = accumulate_gradients(model, [batch], "all", 1.,
                                          packed_document_isolation=True)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(mass, 7.)
        self.assertTrue(all(np.isfinite(p.grad).all() for p in model.parameters()))
        for broken in ([65, EOS], [BOS, 65], [BOS, BOS, EOS], [BOS, EOS, 67, EOS]):
            with self.assertRaisesRegex(ValueError, "BOS/EOS|Fronteira inválida"):
                packed_document_count(broken)

    def test_augmentation_retains_internal_bos_and_masks_after_expansion(self):
        data = toy_data([BOS, 65, EOS, BOS, 66, 67, EOS, BOS, 68, EOS], 9)
        tok = data.tok
        tok._add(b"cd", "subword", 2)
        idx = tok.encode("cd")[0]
        data.arrays["train"][5] = idx
        batch = data.batch("train", [0])
        x, y, valid, _ = regularize_batch(data, batch, SegmentationRegularizer(tok, 1.),
                                          np.random.default_rng(42))
        np.testing.assert_array_equal(x[0], [BOS, 65, EOS, BOS, 66, 99, 100, EOS, BOS])
        np.testing.assert_array_equal(y[0], [65, EOS, BOS, 66, 99, 100, EOS, BOS, 68])
        np.testing.assert_array_equal(valid, y != BOS)

    def test_v4_cli_txt_and_jsonl_and_resume_compatibility(self):
        def run(*args, ok=True):
            got = subprocess.run([sys.executable, "-B", "-m", "educational_numpy.train_v4",
                                  *map(str,args)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(got.returncode == 0, ok, got.stdout + got.stderr)
            return got

        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            tok = p/"tokenizer.json"
            HybridTokenizerV4().save(tok)
            args = ["--dim", 8, "--heads", 2, "--hidden-dim", 16, "--layers", 1, "--context", 8,
                    "--eval-batches", 0, "--batch-size", 2, "--generate-every", 0, "--dropout", 0,
                    "--steps", 1]
            for fmt, texts in (("txt", ("Oi.\nAdeus.\n", "Tudo bem.\nAté logo.\n")),
                               ("jsonl", tuple("".join(json.dumps({"text": segment}) + "\n" for segment in docs)
                                               for docs in (("Oi.\nAdeus.", "Dia."), ("Tudo bem.", "Até logo."))))):
                train, val = p/f"train-{fmt}", p/f"val-{fmt}"
                train.write_text(texts[0], encoding="utf-8")
                val.write_text(texts[1], encoding="utf-8")
                data, out = p/f"data-{fmt}", p/f"out-{fmt}"
                m = prepare(train, val, tok, data, input_format=fmt)
                # Exercise the variational wrapper as well as regularizer with opt-in enabled.
                run("--data", data, "--output", out, *args, "--packed-document-isolation",
                    "--subword-dropout", 1., "--mdl-mode", "variational" if fmt=="jsonl" else "none")
                _, _, meta, _ = load_v4(out/"last.npz")
                self.assertIs(meta["settings"]["packed_document_isolation"], True)
                self.assertEqual(meta["corpus_totals"]["canonical_targets"],
                                 m["train"]["tokens"]-m["train"]["documents"])
                logs = [json.loads(line) for line in (out/"metrics.jsonl").read_text().splitlines()]
                for item in [line for line in logs if line["event"]=="validation"]:
                    self.assertEqual(item["all_tokens"], m["val"]["tokens"]-m["val"]["documents"])
                resume = ["--data", data, "--output", out, "--resume", "--steps", 2]
                self.assertIn("Resume incompatível", run(*resume, "--no-packed-document-isolation",
                                                         ok=False).stderr)
                run(*resume)
            legacy = p/"legacy"
            run("--data", data, "--output", legacy, *args, "--mdl-mode", "none")
            # Simulate a V4 checkpoint predating the new setting.
            path = legacy/"last.npz"
            with np.load(path, allow_pickle=False) as checkpoint:
                arrays = dict(checkpoint)
            meta = json.loads(arrays["__metadata__"].tobytes())
            meta["settings"].pop("packed_document_isolation")
            arrays["__metadata__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
            np.savez(path, **arrays)
            run("--data", data, "--output", legacy, "--steps", 2, "--resume")
            _, _, meta, _ = load_v4(path)
            self.assertIs(meta["settings"]["packed_document_isolation"], False)
            self.assertEqual(meta["corpus_totals"]["canonical_targets"], m["train"]["tokens"]-1)


if __name__ == "__main__":
    unittest.main()
