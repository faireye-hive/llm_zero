import unittest
import numpy as np

from config import ModelConfig
from educational_numpy.data_v2 import EOS
from educational_numpy.loss_v2 import weighted_cross_entropy
from educational_numpy.model import NumpyLLM
from educational_numpy.training_v3 import accumulate_gradients


class TestPackedEOSWeight(unittest.TestCase):
    def test_weighted_microbatches_equal_manual_combined_loss_and_gradients(self):
        cfg = ModelConfig(vocab_size=300, dim=12, layers=1, heads=3,
                          hidden_dim=24, context=4)
        model = NumpyLLM(cfg, seed=123)
        reference = NumpyLLM(cfg, seed=123)
        x = np.array([[257, 65, 66], [257, 70, 71]])
        y = np.array([[65, 66, EOS], [70, EOS, 72]])
        valid = np.array([[True, True, True], [True, True, False]])
        assistant = np.zeros_like(valid)
        split = [tuple(a[i:i+1] for a in (x, y, valid, assistant))
                 for i in range(2)]
        loss, mass = accumulate_gradients(model, split, "all", 1., packed_eos_weight=.25)
        weights = np.array([[1., 1., .25], [1., .25, 0.]])
        expected = weighted_cross_entropy(reference.forward(x), y, weights)
        expected.backward()
        self.assertAlmostEqual(loss, float(expected.data), places=5)
        self.assertEqual(mass, 3.5)
        for name, p in model.params.items():
            np.testing.assert_allclose(p.grad, reference.params[name].grad, rtol=1e-4, atol=1e-6)

    def test_no_change_to_default_mass_and_reject_no_eos_supervision(self):
        cfg = ModelConfig(vocab_size=300, dim=8, layers=1, heads=2,
                          hidden_dim=16, context=2)
        model = NumpyLLM(cfg, seed=2)
        x, y = np.array([[257, 65]]), np.array([[65, EOS]])
        valid = np.ones_like(y, dtype=bool)
        batch = [(x, y, valid, np.zeros_like(valid))]
        self.assertEqual(accumulate_gradients(model, batch, "all", 1.)[1], 2.)
        for weight in (0., -1., 1.1, np.nan):
            with self.assertRaises(ValueError):
                accumulate_gradients(model, batch, "all", 1., packed_eos_weight=weight)
