import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from train import finish_optimizer_step


@unittest.skipIf(torch is None, "teste requer PyTorch")
class LegacyOverflowTests(unittest.TestCase):
    def fixture(self, enabled=True):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=0.01, momentum=0.9)
        # Exercise the real GradScaler runtime without requiring CUDA.
        scaler = torch.amp.GradScaler("cpu", enabled=enabled, growth_interval=2)
        return parameter, optimizer, scaler

    def try_step(self, parameter, optimizer, scaler, multiplier, world=1):
        optimizer.zero_grad(set_to_none=True)
        loss = parameter * multiplier
        scaler.scale(loss).backward()
        _, new_scale = finish_optimizer_step(optimizer, scaler, [parameter],
                                             1., loss.detach(), world, 1)
        return new_scale

    def test_fp16_path_recovers_from_scaled_gradient_overflow(self):
        p, optimizer, scaler = self.fixture()
        self.assertIsNone(self.try_step(p, optimizer, scaler, 1.))
        self.assertEqual(scaler.state_dict()["_growth_tracker"], 1)
        saved = p.detach().clone()
        momentum = optimizer.state[p]["momentum_buffer"].clone()
        self.assertEqual(self.try_step(p, optimizer, scaler, 1.e35), 32768.)
        self.assertEqual(p, saved)
        self.assertEqual(optimizer.state[p]["momentum_buffer"], momentum)
        self.assertEqual(scaler.state_dict()["_growth_tracker"], 0)
        self.assertIsNone(self.try_step(p, optimizer, scaler, 1.))
        self.assertLess(p.item(), saved.item())
        self.assertEqual(scaler.get_scale(), 32768.)

    def test_peer_overflow_skips_update_on_finite_local_rank(self):
        p, optimizer, scaler = self.fixture()

        def peer_overflow(flags, op):
            self.assertEqual(flags.tolist(), [1, 1])
            flags[1] = 0

        with patch("train.dist.all_reduce", side_effect=peer_overflow):
            self.assertEqual(self.try_step(p, optimizer, scaler, 1., world=2), 32768.)
        self.assertEqual(p.item(), 1.)
        self.assertFalse(optimizer.state)
        self.assertEqual(scaler.get_scale(), 32768.)
        self.assertIsNone(self.try_step(p, optimizer, scaler, 1.))
        self.assertLess(p.item(), 1.)

    def test_nonfinite_loss_or_unscaled_gradients_still_fail_hard(self):
        p, optimizer, scaler = self.fixture(enabled=False)
        loss = (p - p.detach()) * 1.e38 * 8.
        self.assertTrue(torch.isfinite(loss))
        scaler.scale(loss).backward()
        self.assertTrue(torch.isinf(p.grad))
        with self.assertRaisesRegex(FloatingPointError, "não finito"):
            finish_optimizer_step(optimizer, scaler, [p], 1., loss.detach(), 1, 1)
        self.assertEqual(p.item(), 1.)
        p, optimizer, scaler = self.fixture()
        with self.assertRaisesRegex(FloatingPointError, "não finito"):
            self.try_step(p, optimizer, scaler, float("inf"))
        self.assertEqual(p.item(), 1.)

        def peer_bad_loss(flags, op):
            self.assertEqual(flags.tolist(), [1, 1])
            flags[0] = 0

        p, optimizer, scaler = self.fixture()
        with patch("train.dist.all_reduce", side_effect=peer_bad_loss):
            with self.assertRaisesRegex(FloatingPointError, "não finito"):
                self.try_step(p, optimizer, scaler, 1., world=2)
        self.assertEqual(p.item(), 1.)
