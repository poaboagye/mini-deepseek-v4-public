"""Unit tests for rl.gspo (needs PyTorch; run with MyModel/.venv/bin/python from MyModel/code).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the tests run from any directory

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

if torch is not None:
    from rl.gspo import group_advantages, gspo_loss, k3_kl, sequence_log_ratio


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestKL(unittest.TestCase):
    def test_zero_when_policies_agree(self):
        logp = torch.log(torch.tensor([0.2, 0.5, 0.9]))
        self.assertTrue(torch.allclose(k3_kl(logp, logp), torch.zeros(3)))

    def test_positive_and_matches_formula(self):
        logp = torch.log(torch.tensor([0.2, 0.5]))
        ref = torch.log(torch.tensor([0.4, 0.25]))
        ratio = torch.exp(ref - logp)
        expected = ratio - torch.log(ratio) - 1
        out = k3_kl(logp, ref)
        self.assertTrue(torch.allclose(out, expected))
        self.assertTrue(bool((out > 0).all()))

    def test_old_buggy_formula_would_be_negative(self):
        # The build doc's 'ratio * log(ratio) - 1' gives -1 when the policies agree; ours gives 0.
        logp = torch.log(torch.tensor([0.3]))
        ratio = torch.exp(logp - logp)
        self.assertAlmostEqual(float(ratio * torch.log(ratio) - 1), -1.0)
        self.assertAlmostEqual(float(k3_kl(logp, logp)), 0.0)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestSequenceRatio(unittest.TestCase):
    def test_geometric_mean_over_response_tokens(self):
        new = torch.tensor([[0.0, -1.0, -2.0, 0.0]])
        old = torch.tensor([[0.0, -1.2, -1.8, 5.0]])
        mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])  # prompt token and padding excluded
        expected = ((-1.0 + 1.2) + (-2.0 + 1.8)) / 2
        self.assertAlmostEqual(float(sequence_log_ratio(new, old, mask)), expected, places=6)

    def test_ratio_one_on_first_minibatch(self):
        logp = torch.randn(4, 10)
        mask = torch.ones(4, 10)
        self.assertTrue(torch.allclose(sequence_log_ratio(logp, logp, mask), torch.zeros(4)))


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestGroupAdvantages(unittest.TestCase):
    def test_all_wrong_group_gets_no_signal_even_with_format_bonus(self):
        rewards = torch.tensor([0.1, 0.0, 0.1, 0.0, 1.1, 0.1, 1.1, 0.0])  # group 1 all wrong, group 2 mixed
        correct = torch.tensor([False, False, False, False, True, False, True, False])
        adv, has_signal = group_advantages(rewards, correct, group_size=4)
        self.assertEqual(has_signal.tolist(), [False, True])
        self.assertTrue(torch.allclose(adv[:4], torch.zeros(4)))
        self.assertAlmostEqual(float(adv[4:].mean()), 0.0, places=6)
        self.assertGreater(float(adv[4]), 0.0)
        self.assertLess(float(adv[5]), 0.0)

    def test_all_correct_group_gets_no_signal(self):
        adv, has_signal = group_advantages(torch.ones(4), torch.ones(4, dtype=torch.bool), group_size=4)
        self.assertEqual(has_signal.tolist(), [False])
        self.assertTrue(torch.allclose(adv, torch.zeros(4)))


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestGSPOLoss(unittest.TestCase):
    def test_loss_at_ratio_one_is_minus_mean_advantage(self):
        logp = torch.randn(4, 6, requires_grad=True)
        adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
        loss, stats = gspo_loss(logp, logp.detach(), adv, torch.ones(4, 6))
        self.assertAlmostEqual(float(loss.detach()), -float(adv.mean()), places=6)
        self.assertEqual(stats.clipped_sequence_fraction, 0.0)
        self.assertAlmostEqual(stats.ratio_mean, 1.0, places=6)

    def test_clipping_stops_gradient_for_positive_advantage(self):
        old = torch.zeros(1, 5)
        new = torch.full((1, 5), 0.01, requires_grad=True)  # s = e^0.01 > 1 + 4e-4
        loss, stats = gspo_loss(new, old, torch.tensor([1.0]), torch.ones(1, 5))
        loss.backward()
        self.assertEqual(stats.clipped_sequence_fraction, 1.0)
        self.assertTrue(torch.allclose(new.grad, torch.zeros_like(new.grad)))

    def test_inside_trust_region_gradient_flows(self):
        old = torch.zeros(1, 5)
        new = torch.full((1, 5), 1e-5, requires_grad=True)
        loss, stats = gspo_loss(new, old, torch.tensor([1.0]), torch.ones(1, 5))
        loss.backward()
        self.assertEqual(stats.clipped_sequence_fraction, 0.0)
        # d(-s*A)/d(logp_t) = -s*A/|y| for every response token: all tokens weighted equally
        expected = -math.exp(1e-5) / 5
        self.assertTrue(torch.allclose(new.grad, torch.full_like(new.grad, expected), atol=1e-7))

    def test_negative_advantage_clipped_below(self):
        old = torch.zeros(1, 4)
        new = torch.full((1, 4), -0.01, requires_grad=True)  # s < 1 - 3e-4
        _, stats = gspo_loss(new, old, torch.tensor([-1.0]), torch.ones(1, 4))
        self.assertEqual(stats.clipped_sequence_fraction, 1.0)

    def test_kl_term_added_with_beta(self):
        logp = torch.log(torch.full((2, 3), 0.5)).requires_grad_(True)
        ref = torch.log(torch.full((2, 3), 0.25))
        adv = torch.zeros(2)
        loss, stats = gspo_loss(logp, logp.detach(), adv, torch.ones(2, 3), ref_logp=ref, beta=0.01)
        ratio = 0.5
        expected_kl = ratio - math.log(ratio) - 1
        self.assertAlmostEqual(stats.kl, expected_kl, places=5)
        self.assertAlmostEqual(float(loss.detach()), 0.01 * expected_kl, places=6)


if __name__ == "__main__":
    unittest.main()
