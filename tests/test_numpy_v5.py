import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from config import ModelConfig
from educational_numpy.autograd import Tensor
from educational_numpy.checkpoint_v2 import load_model
from educational_numpy.model import NumpyLLM
from educational_numpy.parity_protocol import enumerate_rows, heldout, partition
from educational_numpy.recursion import RecursiveConfig
from educational_numpy.training_v5 import AdaptiveMDL, Curriculum, shrink
from prepare_dataset import prepare
from tokenizer_v4 import HybridTokenizerV4, read_lines

ROOT = Path(__file__).resolve().parents[1]
ARCH = dict(vocab_size=270, dim=8, layers=2, heads=2, hidden_dim=16, context=12)


class RecursiveTests(unittest.TestCase):
    def test_v4_equivalence_and_parameter_count(self):
        old = NumpyLLM(ModelConfig(**ARCH))
        for copies in (1, 3):
            model = NumpyLLM(RecursiveConfig(**ARCH, repeats=copies))
            self.assertEqual(sum(p.data.size for p in model.parameters()), old.cfg.parameter_count())
            if copies == 1:
                np.testing.assert_array_equal(model.forward([[1, 2]]).data, old.forward([[1, 2]]).data)
        with self.assertRaises(ValueError):
            RecursiveConfig(**ARCH, repeats=0)

    def test_gradient_of_shared_weight(self):
        model = NumpyLLM(RecursiveConfig(**ARCH, repeats=3, residual_scale=.6), dtype=np.float64)
        x, y = [[257, 3, 4]], [[3, 4, 5]]
        model.loss(x, y).backward()
        p = model.params["layer0.out"]
        i = np.unravel_index(np.argmax(np.abs(p.grad)), p.grad.shape)
        before = p.data[i]
        p.data[i] = before + 1e-6
        plus = model.loss(x, y).data.item()
        p.data[i] = before - 1e-6
        minus = model.loss(x, y).data.item()
        p.data[i] = before
        self.assertAlmostEqual(p.grad[i], (plus - minus)/2e-6, places=7)

    def test_deep_autograd_and_shared_leaf(self):
        x = Tensor(2., True)
        y = x
        for _ in range(1600):
            y = y + x
        y.backward(release=True)
        self.assertEqual(x.grad, 1601.)

    def test_cache_and_halting(self):
        for threshold in (0., .06, .2, 100.):
            m = NumpyLLM(RecursiveConfig(**ARCH, repeats=3, residual_scale=.7, halt_threshold=threshold))
            m.trace = []
            expected = m.forward([[257, 6, 3, 4]]).data
            if threshold == 100.:
                self.assertEqual(m.trace[-1]["active"], 0.)
            _, cache = m._forward_kv([[257, 6]])
            self.assertEqual(len(cache), 6)
            actual, _ = m._forward_kv([[3, 4]], cache, 2)
            np.testing.assert_allclose(expected[:, -1], actual, atol=2e-6)
            np.testing.assert_allclose(expected[:, :2], m.forward([[257, 6]]).data, atol=2e-6)
            left = m.forward([[257, 9, 257, 3]], packed_document_isolation=True).data
            np.testing.assert_allclose(left[:, 2:], m.forward([[257, 3]]).data, atol=2e-6)

    def test_partial_halting_gradient(self):
        model = NumpyLLM(RecursiveConfig(**ARCH, repeats=3, residual_scale=.7,
                                        halt_threshold=.06), dtype=np.float64)
        model.trace = []
        x, y = [[257, 6, 3, 4]], [[6, 3, 4, 258]]
        model.loss(x, y).backward()
        self.assertTrue(0 < model.trace[-1]["active"] < 1)
        p = model.params["layer0.down"]
        i = np.unravel_index(np.argmax(np.abs(p.grad)), p.grad.shape)
        value = p.data[i]
        p.data[i] = value + 1e-6
        plus = model.loss(x, y).data.item()
        p.data[i] = value - 1e-6
        minus = model.loss(x, y).data.item()
        self.assertAlmostEqual(p.grad[i], (plus-minus)/2e-6, places=7)

    def test_curriculum_chat_and_validation(self):
        spans = {"train": np.array([[0, 5], [5, 14]]), "val": np.array([[0, 9]])}
        data = SimpleNamespace(spans=spans, context=8, sampling="conversation")
        schedule = Curriculum(data, dict(curriculum_start=4, curriculum_steps=5))
        self.assertEqual(len(schedule.at(1).spans["train"]), 1)
        self.assertEqual(schedule.at(3).context, 6)
        self.assertIs(schedule.at(5), data)
        self.assertEqual(data.context, 8)
        self.assertEqual(len(data.spans["train"]), 2)

    def test_adaptive_and_sparsity(self):
        controller = AdaptiveMDL()
        self.assertAlmostEqual(controller.observe(5.), .1)
        self.assertGreater(controller.observe(1.), .1)
        copy = AdaptiveMDL(controller.state())
        self.assertEqual(controller.observe(2.), copy.observe(2.))
        model = NumpyLLM(ModelConfig(**ARCH))
        original = model.params["embedding"].data.copy()
        self.assertEqual(shrink(model, 100.), 1.)
        np.testing.assert_array_equal(original, model.params["embedding"].data)

    def test_parity_partitions(self):
        train, test = heldout(4096, 6, .2, 42)
        novel, stats = partition(test, train)
        self.assertEqual(len(novel), len(test))
        self.assertEqual(stats["overlap"], 0)
        self.assertEqual(partition(train, train)[0], [])
        self.assertEqual(len(list(enumerate_rows(5, 8))), 480)
        self.assertEqual(sum(y == 49 for _, y in test), len(test)//2)


class V5Integration(unittest.TestCase):
    def cli(self, *args, error=None):
        run = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, text=True, capture_output=True)
        if error:
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(error, run.stderr)
        else:
            self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout

    def test_protocol_summary(self):
        text = self.cli("-m", "educational_numpy.parity_benchmark", "--seeds", 42, 43,
                        "--modes", "none", "--max-train-length", 4, "--max-test-length", 6,
                        "--steps", 2, "--holdout-fraction", .2, "--exhaustive-ood",
                        "--curriculum-start", 2, "--curriculum-steps", 2, "--repeats", 2)
        records = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(records[-1]["ood"]["runs"], 2)
        for r in records:
            if r["event"] == "parity":
                self.assertEqual(r["same_length_counts"]["overlap"], 0)
                self.assertEqual(r["ood_counts"]["unique_unseen"], 96)
                self.assertEqual(set(r["ood_by_length"]), {"5", "6"})

    def test_resume_quantization_external_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, val, test = [root / name for name in ("train", "val", "test")]
            train.write_text("O dia está claro.\nA criança brinca.\n"*6, encoding="utf-8")
            val.write_text("Eu gosto de frutas.\n", encoding="utf-8")
            tok = HybridTokenizerV4()
            tok.train(read_lines(train), vocab_size=300, verbose=False)
            tok.save(root / "tok.json")
            data = root / "tokens"
            prepare(train, val, root / "tok.json", data)
            cli = ["-m", "educational_numpy.train_v5", "--data", data]
            common = ["--eval-every", 2, "--eval-batches", 0, "--generate-every", 0,
                      "--schedule-steps", 4, "--batch-size", 2, "--grad-accum-steps", 2,
                      "--packed-document-isolation", "--log-every", 1]
            arch = ["--dim", 8, "--layers", 1, "--heads", 2, "--context", 12, "--hidden-dim", 16]
            controls = ["--repeats", 2, "--residual-scale", .7, "--halt-threshold", .01,
                        "--mdl-mode", "variational", "--adaptive-mdl", "--mdl-warmup-steps", 1,
                        "--curriculum-start", 4, "--curriculum-steps", 4, "--sparsity-l1", .001,
                        "--monitor-every", 2, "--eval-quantized"]
            full, restart = root / "full", root / "restart"
            for directory, steps in ((full, 4), (restart, 2)):
                self.cli(*cli, *arch, *common, *controls, "--output", directory, "--steps", steps)
            self.cli(*cli, "--output", restart, "--steps", 4, "--resume")
            self.cli(*cli, "--output", restart, "--steps", 5, "--resume", "--repeats", 3,
                     error="Arquitetura")
            with np.load(full / "last.npz") as x, np.load(restart / "last.npz") as y:
                self.assertEqual(set(x.files), set(y.files))
                for k in x.files:
                    np.testing.assert_array_equal(x[k], y[k], err_msg=k)
            logs = [json.loads(l) for l in (full / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["train_context"] for r in logs if r["event"] == "train"], [4, 6, 9, 12])
            self.assertTrue(any(r["event"] == "layers" and len(r["forward"]) == 4 for r in logs))
            export = root/"export"/"quantized.npz"
            self.cli("-m", "educational_numpy.complexity", "--model", full, "--export", export)
            self.assertEqual(load_model(export)[0].cfg, load_model(full)[0].cfg)
            self.cli("chat.py", "--model", export, "--prompt", "O dia", "--max-new-tokens", 4)
            audit = ["-m", "educational_numpy.test_text", "--model", full, "--data", data, "--test", test]
            test.write_text("Uma manhã de sol.\nOutra história.\n", encoding="utf-8")
            result = json.loads(self.cli(*audit))
            self.assertEqual(result["test_documents"], 2)
            self.assertEqual(result["metrics"]["all_tokens"],
                             sum(len(tok.encode(line, eos=True)) for line in read_lines(test)))
            test.write_text("  O DIA está   claro.\n", encoding="utf-8")
            self.cli(*audit, error="presente em train")
            test.write_text(val.read_text(encoding="utf-8"), encoding="utf-8")
            self.cli(*audit, error="presente em val")
            legacy = root / "legacy"
            self.cli("-m", "educational_numpy.train_v4", "--data", data, *arch, *common,
                     "--mdl-mode", "none", "--output", legacy, "--steps", 2)
            self.cli(*cli, *common, "--init-from", legacy, "--output", root/"upgrade",
                     "--repeats", 2, "--steps", 2)
            self.cli(*cli, *arch, *common, "--output", root/"control", "--steps", 2)
            with np.load(legacy/"last.npz") as x, np.load(root/"control"/"last.npz") as y:
                for k in x.files:
                    if k != "__metadata__":
                        np.testing.assert_array_equal(x[k], y[k])


if __name__ == "__main__":
    unittest.main()
