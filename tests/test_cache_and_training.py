"""Regression coverage for the imported KV cache and weighted training."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from config import ModelConfig
from educational_numpy.model import NumpyLLM
from educational_numpy.autograd import Tensor
from educational_numpy.optimizer import AdamW
from educational_numpy.sampling import generate_utf8
from tokenizer_v4 import HybridTokenizerV4

try:
    import torch
    from model import ModularLLM
    from data import TokenDataset
    from prepare_dataset import prepare
    from tokenizer_v4 import HybridTokenizerV4
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

CFG = ModelConfig(300, dim=16, layers=2, heads=2, hidden_dim=32, context=8)


class NumpyCacheTests(unittest.TestCase):
    def test_cached_logits_match_full_forward(self):
        model = NumpyLLM(CFG, seed=13)
        ids = np.array([[257, 11, 19, 7, 42]])
        _, cache = model._forward_kv(ids[:, :2])
        for end, start in ((4, 2), (5, 4)):
            logits, cache = model._forward_kv(ids[:, start:end], cache, start)
            np.testing.assert_allclose(logits, model.forward(ids[:, :end]).data[:, -1],
                                       atol=1e-6, rtol=1e-5)
        prompt = [257, 1, 2, 3, 4, 5, 6]
        self.assertEqual(model.generate(prompt, max_new=5, temperature=0, use_cache=True),
                         model.generate(prompt, max_new=5, temperature=0, use_cache=False))

    def test_utf8_sampling_cache_matches_reference(self):
        tok = HybridTokenizerV4()
        cfg = ModelConfig(tok.vocab_size, dim=16, layers=1, heads=2, hidden_dim=32, context=8)
        model = NumpyLLM(cfg, seed=7)
        prompt = tok.encode("O dia", bos=True)
        self.assertEqual(generate_utf8(model, tok, prompt, max_new=8, seed=8, use_cache=True),
                         generate_utf8(model, tok, prompt, max_new=8, seed=8, use_cache=False))

    def test_float32_scalar_optimizer_moments(self):
        scalar = Tensor(np.array(1., np.float32), True)
        opt = AdamW([scalar])
        scalar.grad = np.array(.5, np.float32)
        opt.step()
        self.assertEqual(opt.m[0].dtype, np.float32)
        self.assertEqual(opt.v[0].dtype, np.float32)


@unittest.skipIf(torch is None, "PyTorch opcional")
class TorchCacheAndDataTests(unittest.TestCase):
    def test_cached_chunk_is_causal(self):
        model = ModularLLM(CFG, dropout=.1).eval()
        ids = torch.tensor([[257, 11, 19, 7, 42]])
        with torch.no_grad():
            expected, _ = model(ids)
            _, _, cache = model(ids[:, :2], use_cache=True)
            logits, _, cache = model(ids[:, 2:4], past_kvs=cache, use_cache=True)
            torch.testing.assert_close(logits, expected[:, 2:4], atol=1e-6, rtol=1e-5)
            logits, _, _ = model(ids[:, 4:], past_kvs=cache, use_cache=True)
            torch.testing.assert_close(logits, expected[:, 4:], atol=1e-6, rtol=1e-5)
        prompt = torch.tensor([[257, 1, 2, 3, 4, 5, 6]])
        torch.testing.assert_close(model.generate(prompt, max_new_tokens=5, temperature=0, use_cache=True),
                                   model.generate(prompt, max_new_tokens=5, temperature=0, use_cache=False))

    def test_document_isolation_and_weighted_loss(self):
        model = ModularLLM(CFG).eval()
        ids = torch.tensor([[257, 1, 258, 257, 7, 8]])
        other = ids.clone()
        other[0, 1] = 9
        logits, _ = model(ids, packed_document_isolation=True)
        logits2, _ = model(other, packed_document_isolation=True)
        torch.testing.assert_close(logits[:, 3:], logits2[:, 3:])
        target = torch.tensor([[1, 258, -100, 7, 8, 258]])
        weights = torch.tensor([[1., .5, 1., 1., 1., 0.]])
        _, loss = model(ids, target, packed_document_isolation=True, loss_weights=weights)
        per_token = torch.nn.functional.cross_entropy(logits.reshape(-1, 300), target.flatten(),
                                                      reduction="none", ignore_index=-100)
        effective = weights.flatten().masked_fill(target.flatten() == -100, 0)
        torch.testing.assert_close(loss, (per_token * effective).sum() / effective.sum())
        _, zero = model(ids, target, loss_weights=torch.zeros_like(weights))
        zero.backward()
        self.assertEqual(float(zero), 0.)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_isolated_validation_scores_each_target_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok = root / "tok.json"
            HybridTokenizerV4().save(tok)
            train, val = root / "train.txt", root / "val.txt"
            train.write_text("Olá.\nBom dia.\nTudo certo.\n", encoding="utf-8")
            val.write_text("Boa noite.\nAté logo.\n", encoding="utf-8")
            manifest = prepare(train, val, tok, root / "data")
            data = TokenDataset(root / "data", context=8, packed_document_isolation=True)
            count = 0
            for _, target, valid, _ in data.validation_batches(8, 2, 0, 42):
                self.assertFalse(torch.any(target[valid] == 257))
                count += int(valid.sum())
            self.assertEqual(count, manifest["val"]["tokens"] - manifest["val"]["documents"])
