import tempfile
import unittest
import weakref
from pathlib import Path

import numpy as np

from config import ModelConfig
from educational_numpy.autograd import Tensor, cross_entropy, no_grad
from educational_numpy.checkpoint_v2 import load_v4, restore_optimizer, save
from educational_numpy.loss_v2 import weighted_cross_entropy
from educational_numpy.model import NumpyLLM
from educational_numpy.optimizer import AdamW
from prepare_dataset import sha256
from tokenizer_v4 import HybridTokenizerV4


class CoreRegressionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(262, dim=8, heads=2, layers=2, hidden_dim=16, context=8)
        self.x = np.asarray([[257, 97, 98, 97], [257, 98, 97, 99]])
        self.y = np.asarray([[97, 98, 97, 258], [98, 97, 99, 258]])
        self.weights = np.asarray([[1, 0, .4, 1], [1, .3, .8, 1]])

    def loss(self, model):
        logits = model.forward(self.x)
        self.assertEqual(logits.data.dtype, model.dtype)
        return weighted_cross_entropy(logits, self.y, self.weights)

    def test_fp32_forward_gradients_and_adamw(self):
        model = NumpyLLM(self.cfg)
        opt = AdamW(model.parameters())
        for _ in range(2):
            model.zero_grad()
            loss = self.loss(model)
            self.assertEqual(loss.data.dtype, np.float32)
            (loss * .25).backward()
            self.assertTrue(all(p.grad.dtype == np.float32 for p in model.parameters()))
            opt.step()
            self.assertTrue(all(p.data.dtype == np.float32 for p in model.parameters()))
            self.assertTrue(all(a.dtype == np.float32 for a in [*opt.m, *opt.v]))

    def test_fp64_gradient_and_explicit_mixed_precision(self):
        model = NumpyLLM(self.cfg, dtype=np.float64)
        self.loss(model).backward()
        self.assertTrue(all(p.grad.dtype == np.float64 for p in model.parameters()))
        # Includes repeated-index inputs and the tied output weights.
        p = model.params["embedding"]
        i = (97, 2)
        old = p.data[i].item()
        h = 1e-6
        p.data[i] = old + h
        plus = self.loss(model).data.item()
        p.data[i] = old - h
        minus = self.loss(model).data.item()
        p.data[i] = old
        self.assertAlmostEqual((plus - minus) / (2 * h), p.grad[i], places=7)
        t = Tensor(np.ones(1, dtype=np.float32))
        self.assertEqual((t + np.ones(1, dtype=np.float64)).data.dtype, np.float64)

    def test_no_grad_is_nested_and_restored_after_exception(self):
        model = NumpyLLM(self.cfg)
        expected = model.forward(self.x).data.copy()
        with no_grad():
            with self.assertRaises(RuntimeError), no_grad():
                raise RuntimeError("reset the inner guard")
            actual = model.forward(self.x)
            self.assertFalse(actual.requires_grad)
            self.assertEqual(actual.parents, ())
            self.assertIsNone(actual._backward)
            np.testing.assert_array_equal(actual.data, expected)
            ref = weakref.ref(actual)
            del actual
            self.assertIsNone(ref())  # no graph cycle on the returned tensor
        self.assertTrue(model.forward(self.x).requires_grad)

    def test_backward_reuses_graph_without_double_counting(self):
        x = Tensor(np.asarray(2.), True)
        middle = x * x
        loss = middle * 3
        loss.backward()
        self.assertEqual(x.grad.item(), 12.)
        loss.backward()
        self.assertEqual(x.grad.item(), 24.)
        (middle * 2).backward()
        self.assertEqual(x.grad.item(), 32.)

    def test_checkpoint_roundtrip_new_fp32_and_legacy_fp64_moments(self):
        for state_dtype in (np.float32, np.float64):
            with self.subTest(state_dtype=state_dtype), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                tok = tmp / "tokenizer_v4.json"
                HybridTokenizerV4().save(tok)
                model = NumpyLLM(self.cfg)
                opt = AdamW(model.parameters())
                self.loss(model).backward()
                opt.step()
                # Older releases saved float32 weights and widened float64 moments.
                opt.m = [a.astype(state_dtype) for a in opt.m]
                opt.v = [a.astype(state_dtype) for a in opt.v]
                path = tmp / "last.npz"
                save(path, model, opt, {"version": 4, "step": opt.t, "config": self.cfg.to_dict(),
                                       "data": {"tokenizer_sha256": sha256(tok)}})
                restored, _, meta, _ = load_v4(path)
                restored_opt = AdamW(restored.parameters())
                restore_optimizer(path, restored, restored_opt, meta)
                for m, o in ((model, opt), (restored, restored_opt)):
                    m.zero_grad()
                    self.loss(m).backward()
                    o.step()
                    self.assertTrue(all(a.dtype == state_dtype for a in [*o.m, *o.v]))
                self.assertEqual(restored_opt.t, opt.t)
                for a, b in zip([p.data for p in restored.parameters()] + restored_opt.m + restored_opt.v,
                                [p.data for p in model.parameters()] + opt.m + opt.v):
                    np.testing.assert_array_equal(a, b)

    def test_invalid_token_ids_are_not_truncated_or_wrapped(self):
        model = NumpyLLM(self.cfg)
        for invalid in ([[257, -1]], [[257, 1.9]], [[257, self.cfg.vocab_size]]):
            with self.subTest(ids=invalid), self.assertRaisesRegex(ValueError,"vocabulário"):
                model.forward(invalid)

    def test_invalid_config_and_legacy_negative_targets(self):
        for field in ("rope_theta", "norm_eps"):
            for value in (float("nan"), float("inf")):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    ModelConfig(262, **{field: value})
        with self.assertRaises(ValueError):
            cross_entropy(Tensor(np.zeros((1, 3))), [-1])


if __name__ == "__main__":
    unittest.main()
