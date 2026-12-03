"""Unit tests for rl.metrics (needs PyTorch; run with MyModel/.venv/bin/python from MyModel/code).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import math
import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

if torch is not None:
    from rl.metrics import (bf16_tie_fraction, completion_lengths, drift_stats, fp32_state_dict, group_counts,
                            group_diversity, length_by_correctness, logp_gap_stats, max_param_diff, quantiles,
                            response_stats, sampled_token_nll, step_alerts)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestGroupsAndResponses(unittest.TestCase):
    def test_group_counts(self):
        correct = torch.tensor([1, 1, 1, 1,  0, 0, 0, 0,  1, 0, 0, 0], dtype=torch.bool)
        self.assertEqual(group_counts(correct, 4), {"groups_all_correct": 1, "groups_all_wrong": 1,
                                                    "groups_mixed": 1, "groups_any_correct": 2})

    def test_response_stats(self):
        out = response_stats(["the answer is 12", "no number here", "7 then 8", "x"], [10, 256, 30, 5],
                             [True, False, True, True], [0.0, -0.5, 0.0, 0.0])
        self.assertEqual(out["answer_found_fraction"], 0.5)
        self.assertEqual(out["truncated_fraction"], 0.25)
        self.assertEqual(out["overlong_penalized_fraction"], 0.25)
        self.assertEqual((out["response_len_min"], out["response_len_max"]), (5, 256))

    def test_quantiles_empty_is_nan(self):
        self.assertTrue(all(math.isnan(q) for q in quantiles(torch.empty(0))))


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestMismatchAndDrift(unittest.TestCase):
    def test_identical_logps_give_zero(self):
        lp = torch.log(torch.tensor([[0.2, 0.5, 0.9], [0.3, 0.3, 0.3]]))
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        gap = logp_gap_stats(lp, lp, mask)
        self.assertEqual((gap["abs_mean"], gap["abs_max"], gap["k3_mean"], gap["w_var"]), (0.0, 0.0, 0.0, 0.0))
        drift = drift_stats(lp, lp, mask)
        self.assertEqual((drift["abs_dlogp_mean"], drift["k3_mean"], drift["seq_outside_window"]), (0.0, 0.0, 0.0))
        self.assertEqual(drift["tokens"], 5)

    def test_k3_matches_half_square_for_tiny_gaps(self):
        # A 3e-6 gap (our fp32 sampler-learner gap) must not vanish: K3 ~ d^2 / 2 = 4.5e-12, needs float64.
        sampler = torch.zeros(1, 4)
        learner = torch.full((1, 4), 3e-6)
        gap = logp_gap_stats(learner, sampler, torch.ones(1, 4))
        self.assertAlmostEqual(gap["k3_mean"] / 4.5e-12, 1.0, places=2)

    def test_drift_flags_sequences_outside_clip_window(self):
        ref = torch.zeros(2, 3)
        new = torch.tensor([[1e-3, 1e-3, 1e-3], [1e-5, 1e-5, 1e-5]])  # s - 1 = 1e-3 (outside), 1e-5 (inside)
        out = drift_stats(new, ref, torch.ones(2, 3), eps_low=3e-4, eps_high=4e-4)
        self.assertEqual(out["seq_outside_window"], 0.5)
        self.assertAlmostEqual(out["seq_dev_max"], math.expm1(1e-3), places=9)

    def test_padding_is_ignored(self):
        ref = torch.zeros(1, 3)
        new = torch.tensor([[0.0, 0.0, 5.0]])  # large change only on a masked-out position
        out = drift_stats(new, ref, torch.tensor([[1.0, 1.0, 0.0]]))
        self.assertEqual((out["abs_dlogp_mean"], out["seq_dev_max"]), (0.0, 0.0))


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestWeights(unittest.TestCase):
    def test_bf16_tie_fraction(self):
        bits = torch.tensor([0x3F808000, 0x3F800000, 0xBF808000 - 2**32, 0x3F801234], dtype=torch.int32)
        module = torch.nn.Module()
        module.w = torch.nn.Parameter(bits.view(torch.float32).clone())
        self.assertEqual(bf16_tie_fraction(module), 0.5)  # two of four values sit exactly on a bf16 tie

    def test_fp32_state_dict_keeps_values_and_int_buffers(self):
        layer = torch.nn.Linear(3, 2).half()
        layer.register_buffer("steps", torch.tensor([7], dtype=torch.int64))
        state = fp32_state_dict(layer)
        self.assertEqual(state["weight"].dtype, torch.float32)
        self.assertTrue(torch.equal(state["weight"], layer.weight.detach().float().cpu()))
        self.assertEqual(state["steps"].dtype, torch.int64)

    def test_fp32_save_keeps_a_small_update_that_fp16_loses(self):
        w = torch.tensor([0.02])
        updated = w + 1e-6  # smaller than half an fp16 step near 0.02 (7.6e-6)
        self.assertEqual(float(updated.half().float()), float(w.half().float()))  # fp16 rounds the update away
        layer = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(float(updated))
        self.assertEqual(float(fp32_state_dict(layer)["weight"]), float(updated))

    def test_max_param_diff(self):
        a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        b.load_state_dict(a.state_dict())
        self.assertEqual(max_param_diff(a, b), 0.0)
        with torch.no_grad():
            b.weight[0, 0] += 0.5
        self.assertAlmostEqual(max_param_diff(a, b), 0.5, places=6)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestAlerts(unittest.TestCase):
    @staticmethod
    def mb(k, clipped=0.0, grad=1.0, loss=0.1):
        return {"k": k, "clipped_token_fraction": clipped, "grad_norm": grad, "loss": loss}

    def test_healthy_step_has_no_alerts(self):
        rec = {"step": 1, "first_minibatch_ratio_dev": 0.0, "first_minibatch_kl": 0.0, "groups_mixed": 3,
               "rollout_vs_train_logp_gap": 3e-6, "minibatches": [self.mb(0), self.mb(1, clipped=0.1)]}
        self.assertEqual(step_alerts(rec, early_gap=None, grad_history=[]), [])

    def test_each_threshold(self):
        rec = {"step": 2, "first_minibatch_ratio_dev": 1e-7, "first_minibatch_kl": 0.2, "groups_mixed": 0,
               "rollout_vs_train_logp_gap": 1e-5,
               "minibatches": [self.mb(0, grad=50.0), self.mb(1, clipped=0.5, loss=float("nan"))]}
        alerts = step_alerts(rec, early_gap=3e-6, grad_history=[1.0] * 10)
        for name in ("first_minibatch_ratio_not_exactly_1", "kl_above_0.1", "later_minibatch_clipping_above_30pct",
                     "sampler_learner_gap_above_2x_early", "grad_norm_spike_10x", "nonfinite_loss", "no_learning_signal"):
            self.assertIn(name, alerts)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestAnswerLengths(unittest.TestCase):
    def test_completion_lengths_count_like_training(self):
        eos = 2
        ids = torch.tensor([[5, 6, 2, 9],    # end token at position 2: 3 tokens, the end token included
                            [5, 6, 7, 8],    # no end token: every masked token
                            [5, 2, 2, 0],    # first end token wins
                            [5, 6, 2, 0]])   # the end token sits on a masked (padding) position: 2 tokens
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0]])
        self.assertEqual(completion_lengths(ids, mask, eos), [3, 4, 2, 2])

    def test_completion_lengths_match_the_trainer_mask(self):
        # The trainer's own rule (rl/minimind_gspo.py, step mask), written out here independently.
        torch.manual_seed(0)
        ids = torch.randint(0, 6, (32, 12))
        mask = (torch.rand(32, 12) > 0.15).long()
        is_eos = (ids == 3) & mask.bool()
        eos_idx = torch.full((32,), 11, dtype=torch.long)
        has = is_eos.any(dim=1)
        eos_idx[has] = is_eos.int().argmax(dim=1)[has]
        expected = ((torch.arange(12).expand(32, 12) <= eos_idx.unsqueeze(1)) & mask.bool()).sum(dim=1).tolist()
        self.assertEqual(completion_lengths(ids, mask, 3), expected)

    def test_length_by_correctness(self):
        # group 1 mixed: right answers 10 and 20 (mean 15), wrong 100 and 50 (mean 75) -> gap 60;
        # group 2 all wrong: counted in the medians, not in the gap.
        lengths = [10, 100, 20, 50, 7, 8, 9, 10]
        correct = [True, False, True, False, False, False, False, False]
        out = length_by_correctness(lengths, correct, 4)
        self.assertEqual(out["response_len_median_correct"], 15.0)
        self.assertEqual(out["response_len_median_wrong"], 9.5)   # 7 8 9 10 50 100
        self.assertEqual(out["mixed_len_gap_wrong_minus_correct"], 60.0)
        none = length_by_correctness([5, 6], [False, False], 2)
        self.assertIsNone(none["response_len_median_correct"])
        self.assertIsNone(none["mixed_len_gap_wrong_minus_correct"])

    def test_sampled_token_nll(self):
        logps = torch.tensor([[-1.0, -2.0, -9.0], [-0.5, -9.0, -9.0]])
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        self.assertAlmostEqual(sampled_token_nll(logps, mask), (1.0 + 2.0 + 0.5) / 3, places=6)
        self.assertIsNone(sampled_token_nll(logps, torch.zeros_like(mask)))

    def test_group_diversity(self):
        answers = ["5 + 5 equals 10", "5 + 5 equals 10",        # group 1: one text, one final number
                   "It is 7", "So 7.0",                          # group 2: two texts, one final number (7 = 7.0)
                   "no idea", "still no idea"]                   # group 3: two texts, one "no number" value
        out = group_diversity(answers, 2)
        self.assertAlmostEqual(out["distinct_answers_per_group"], 5 / 3)
        self.assertAlmostEqual(out["distinct_final_numbers_per_group"], 1.0)


if __name__ == "__main__":
    unittest.main()
