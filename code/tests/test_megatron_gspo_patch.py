"""The GSPO patch to Megatron's RL loss, checked against our tested reference, rl/gspo.py.

The patched function is taken from Megatron's own source (megatron/rl/rl_utils.py) with `ast` and run as it is:
importing megatron.rl needs packages (tensorboard, the inference engine) that these tests do not need. The tests
skip when PyTorch is missing, or when the Megatron checkout is absent or does not carry the patch
(code/patches/megatron-d6316eb45.patch). MEGATRON_PATH overrides the checkout's location.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import ast
import logging
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the tests run from any directory

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover
    torch = None

if torch is not None:
    from rl.gspo import group_advantages, gspo_loss

REPO = Path(__file__).resolve().parents[2]
MEGATRON = Path(os.environ.get("MEGATRON_PATH", REPO / "code" / "third_party" / "Megatron-LM"))
RL_UTILS = MEGATRON / "megatron" / "rl" / "rl_utils.py"
EPS_LOW, EPS_HIGH = 3e-4, 4e-4


def load_megatron_function(name):
    """Compile one top-level function from Megatron's rl_utils.py with only the names it uses; None if absent."""
    if not RL_UTILS.exists():
        return None
    tree = ast.parse(RL_UTILS.read_text(encoding="utf-8"))
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if node is None:
        return None
    namespace = {"torch": torch, "np": np, "logging": logging, "logger": logging.getLogger("rl_utils"),
                 "log_single_rank": lambda *args, **kwargs: None}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(RL_UTILS), "exec"), namespace)
    return namespace[name]


GRPO_LOSS = load_megatron_function("calculate_grpo_loss") if torch is not None else None
PATCHED = GRPO_LOSS is not None and "importance_sampling_level" in GRPO_LOSS.__code__.co_varnames
ADVANTAGES = load_megatron_function("calculate_grpo_advantages") if torch is not None else None
ADV_PATCHED = ADVANTAGES is not None and "correct" in ADVANTAGES.__code__.co_varnames
SEQ_STATS = load_megatron_function("gspo_sequence_stats") if torch is not None else None


# rl/gspo.py casts the mask and the advantages to float32, so it agrees with the float64 patch to about 1e-8.
ATOL = 1e-7


def make_batch(seed, batch=6, seq=12, spread=1e-3, force_clip=True):
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(batch, seq, generator=g) > 0.3).double()
    mask[:, 0] = 1.0  # every sequence has at least one response token
    cur = torch.randn(batch, seq, generator=g, dtype=torch.float64) * 0.1 - 2.0
    old = cur + torch.randn(batch, seq, generator=g, dtype=torch.float64) * spread
    ref = cur + torch.randn(batch, seq, generator=g, dtype=torch.float64) * 0.05
    adv = torch.randn(batch, generator=g, dtype=torch.float64)
    if force_clip:  # make sure both clip directions are in every comparison
        adv[0], adv[1] = 1.0, -1.0
        old[0] -= 2e-3  # s_0 = exp(+2e-3) > 1 + 4e-4 with a positive advantage: clipped
        old[1] += 2e-3  # s_1 = exp(-2e-3) < 1 - 3e-4 with a negative advantage: clipped
    return cur, old, ref, adv, mask


def megatron_sequence_loss(cur, old, ref, adv, mask, beta):
    """Megatron's per-token loss in sequence mode, reduced the way train_rl.loss_func does in that mode."""
    loss, _, ratios, _, above, below = GRPO_LOSS(
        current_logprobs=cur, old_logprobs=old, ref_logprobs=ref, advantages=adv,
        clamp_eps_lower=EPS_LOW, clamp_eps_upper=EPS_HIGH, kl_beta=beta, entropy_weight=0.0,
        importance_sampling_level="sequence", loss_mask=mask)
    num_sequences = (mask.sum(dim=-1) > 0).sum()
    return (loss * mask).sum() / num_sequences, ratios, above, below


@unittest.skipIf(torch is None, "PyTorch not installed")
@unittest.skipUnless(PATCHED, "Megatron checkout absent or without the GSPO patch")
class TestMegatronGSPOPatch(unittest.TestCase):
    def test_sequence_mode_matches_reference_loss_and_gradient(self):
        for seed in (0, 1, 2):
            for beta in (0.0, 0.01):
                with self.subTest(seed=seed, beta=beta):
                    cur, old, ref, adv, mask = make_batch(seed)
                    cur_a = cur.clone().requires_grad_()
                    ours, _, _, _ = megatron_sequence_loss(cur_a, old, ref, adv, mask, beta)
                    ours.backward()
                    cur_b = cur.clone().requires_grad_()
                    reference, _ = gspo_loss(cur_b, old, adv, mask, EPS_LOW, EPS_HIGH, ref_logp=ref, beta=beta)
                    reference.backward()
                    self.assertTrue(torch.allclose(ours, reference, rtol=0, atol=ATOL))
                    self.assertTrue(torch.allclose(cur_a.grad, cur_b.grad, rtol=0, atol=ATOL))

    def test_the_comparison_exercises_the_clip(self):
        """Some, not all, sequences are clipped in the direction of their advantage in the batches above."""
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                cur, old, ref, adv, mask = make_batch(seed)
                _, ratios, _, _ = megatron_sequence_loss(cur, old, ref, adv, mask, 0.0)
                s = ratios[:, 0]  # every sequence has its first token in the mask
                clipped = ((adv > 0) & (s > 1 + EPS_HIGH)) | ((adv < 0) & (s < 1 - EPS_LOW))
                self.assertTrue(0 < int(clipped.sum()) < len(s))

    def test_ratio_is_exactly_one_when_policy_equals_old(self):
        cur, _, ref, adv, mask = make_batch(3)
        _, ratios, above, below = megatron_sequence_loss(cur, cur.clone(), ref, adv, mask, 0.01)
        self.assertTrue(torch.equal(ratios, torch.ones_like(ratios)))
        self.assertFalse(above.any() or below.any())

    def test_clip_is_decided_per_sequence(self):
        cur, old, ref, adv, mask = make_batch(4, spread=0.0, force_clip=False)
        old = old.clone()
        old[2] -= 1e-2  # sequence 2: ratio exp(0.01) > 1 + 4e-4
        _, ratios, above, _ = megatron_sequence_loss(cur, old, ref, adv, mask, 0.0)
        row = ratios[2][mask[2] > 0]
        self.assertTrue(torch.allclose(row, torch.full_like(row, row[0].item())))
        self.assertTrue(bool(above[2][mask[2] > 0].all()))
        self.assertFalse(bool(above[[0, 1, 3, 4, 5]].any()))

    def test_token_mode_is_unchanged(self):
        """The default arguments give Megatron's original per-token GRPO loss."""
        cur, old, ref, adv, _ = make_batch(5)
        loss, _, ratios, _, _, _ = GRPO_LOSS(
            current_logprobs=cur, old_logprobs=old, ref_logprobs=ref, advantages=adv,
            clamp_eps_lower=0.2, clamp_eps_upper=0.28, kl_beta=0.01, entropy_weight=0.0)
        r = (cur - old).exp()
        a = adv.view(-1, 1)
        expected = -torch.min(r * a, r.clamp(0.8, 1.28) * a) + 0.01 * ((ref - cur).exp() - (ref - cur) - 1)
        self.assertTrue(torch.allclose(loss, expected, rtol=0, atol=1e-12))
        self.assertTrue(torch.equal(ratios, r))

    def test_sequence_mode_refuses_packing_and_needs_a_mask(self):
        cur, old, ref, adv, mask = make_batch(6)
        common = dict(current_logprobs=cur, old_logprobs=old, ref_logprobs=ref, advantages=adv,
                      clamp_eps_lower=EPS_LOW, clamp_eps_upper=EPS_HIGH, kl_beta=0.0, entropy_weight=0.0)
        with self.assertRaises(ValueError):
            GRPO_LOSS(**common, importance_sampling_level="sequence")
        with self.assertRaises(NotImplementedError):
            GRPO_LOSS(**common, importance_sampling_level="sequence", loss_mask=mask, seq_starts=[0], seq_lengths=[4])
        with self.assertRaises(ValueError):
            GRPO_LOSS(**common, importance_sampling_level="sentence", loss_mask=mask)


@unittest.skipIf(torch is None, "PyTorch not installed")
@unittest.skipUnless(ADV_PATCHED, "Megatron checkout absent or without the correctness filter")
class TestMegatronCorrectnessFilter(unittest.TestCase):
    REWARDS = [[1.1, 0.1, 0.1], [0.0, 0.1, 0.05], [1.1, 1.05, 1.1]]  # mixed, all wrong, all right
    TURNS = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]

    def test_without_flags_it_is_megatron_unchanged(self):
        """Megatron's own docstring example, and the reward-based behaviour when no flags are given."""
        out = ADVANTAGES([[-1, 1], [4, 4]], [[1, 1], [1, 1]])
        self.assertTrue(np.allclose(out, [-1.0, 1.0, 0.0, 0.0], atol=1e-3))
        plain = ADVANTAGES(self.REWARDS, self.TURNS)
        self.assertNotEqual(plain[3:6], [0.0, 0.0, 0.0])  # rewards differ inside the all-wrong group

    def test_all_right_and_all_wrong_groups_get_zero(self):
        correct = [[True, False, False], [False, False, False], [True, True, True]]
        out = ADVANTAGES(self.REWARDS, self.TURNS, correct=correct)
        self.assertEqual(out[3:], [0.0] * 6)
        self.assertEqual(out[:3], ADVANTAGES(self.REWARDS, self.TURNS)[:3])  # the mixed group is unchanged

    def test_matches_the_reference_zero_pattern(self):
        correct = [[True, False, False], [False, False, False], [True, True, True]]
        out = ADVANTAGES(self.REWARDS, self.TURNS, correct=correct)
        ref, _ = group_advantages(torch.tensor(sum(self.REWARDS, [])), torch.tensor(sum(correct, [])), 3)
        self.assertEqual([v == 0.0 for v in out], [float(v) == 0.0 for v in ref])

    def test_group_with_an_unknown_flag_is_left_as_is(self):
        correct = [[True, False, False], [False, None, False], [True, True, True]]
        out = ADVANTAGES(self.REWARDS, self.TURNS, correct=correct)
        self.assertEqual(out[3:6], ADVANTAGES(self.REWARDS, self.TURNS)[3:6])

    def test_placeholders_are_ignored_and_shape_is_checked(self):
        # The placeholder (0 turns) is wrong-flagged noise; the two real rollouts are one right, one wrong.
        out = ADVANTAGES([[1.1, 0.1, 0.0]], [[1, 1, 0]], correct=[[True, False, None]])
        self.assertNotEqual(out[:2], [0.0, 0.0])
        self.assertEqual(out[2], 0.0)
        with self.assertRaises(AssertionError):
            ADVANTAGES(self.REWARDS, self.TURNS, correct=[[True, False]])


@unittest.skipIf(torch is None, "PyTorch not installed")
@unittest.skipUnless(SEQ_STATS is not None and PATCHED, "Megatron checkout absent or without the statistics patch")
class TestSequenceStats(unittest.TestCase):
    def stats(self, cur, old, ref, adv, mask, **kw):
        _, kl, ratios, _, _, _ = GRPO_LOSS(
            current_logprobs=cur, old_logprobs=old, ref_logprobs=ref, advantages=adv,
            clamp_eps_lower=EPS_LOW, clamp_eps_upper=EPS_HIGH, kl_beta=0.01, entropy_weight=0.0,
            importance_sampling_level="sequence", loss_mask=mask)
        return SEQ_STATS(ratios, adv, kl, mask, EPS_LOW, EPS_HIGH, **kw), kl

    def test_clipped_share_equals_the_laptop_measure(self):
        """C of the calibration rule (spec 3.13): the same number gspo.py reported on the laptop."""
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                cur, old, ref, adv, mask = make_batch(seed)
                s, _ = self.stats(cur, old, ref, adv, mask)
                _, reference = gspo_loss(cur, old, adv, mask, EPS_LOW, EPS_HIGH)
                self.assertAlmostEqual(float(s["clipped"].float().mean()), reference.clipped_sequence_fraction, places=12)

    def test_clip_direction_follows_the_advantage(self):
        cur, old, ref, adv, mask = make_batch(4, spread=0.0, force_clip=False)
        old = old.clone()
        old[0] -= 1e-2; old[1] -= 1e-2; old[2] += 1e-2  # s_0, s_1 above the window; s_2 below it
        adv = adv.clone(); adv[0], adv[1], adv[2] = 1.0, -1.0, -1.0
        s, _ = self.stats(cur, old, ref, adv, mask)
        self.assertEqual(s["clipped"][:3].tolist(), [True, False, True])  # above+positive, above+negative, below+negative

    def test_values_match_their_definitions(self):
        cur, old, ref, adv, mask = make_batch(5)
        s, kl = self.stats(cur, old, ref, adv, mask)  # the statistics are computed in float32 (logging only)
        lengths = mask.sum(-1)
        self.assertTrue(torch.allclose(s["tokens"].double(), lengths))
        self.assertTrue(torch.allclose(s["kl"].double(), (kl * mask).sum(-1) / lengths, atol=1e-6))
        self.assertTrue(torch.allclose(s["log_ratio"].double(), ((cur - old) * mask).sum(-1) / lengths, atol=1e-6))

    def test_sampler_learner_statistics(self):
        cur, old, ref, adv, mask = make_batch(6)
        same, _ = self.stats(cur, old, ref, adv, mask, old_logprobs=old, inference_logprobs=old.clone())
        self.assertTrue(torch.all(same["gap"] == 0) and torch.all(same["d3"] == 0))
        self.assertTrue(torch.allclose(same["w2"], torch.ones_like(same["w2"])))
        gen = old + 0.05
        diff, _ = self.stats(cur, old, ref, adv, mask, old_logprobs=old, inference_logprobs=gen)
        w = torch.exp(torch.tensor(-0.05, dtype=torch.float64))
        self.assertTrue(torch.allclose(diff["gap"], torch.full_like(diff["gap"], 0.05), atol=1e-6))
        self.assertTrue(torch.allclose(diff["d3"], torch.full_like(diff["d3"], float(w - 1 + 0.05)), atol=1e-6))
        self.assertTrue(torch.allclose(diff["w2"], torch.full_like(diff["w2"], float(w * w)), atol=1e-6))


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestGroupFilterSemantics(unittest.TestCase):
    def test_all_wrong_group_gets_no_advantage_even_if_rewards_differ(self):
        """What the correctness filter must reproduce. Group 2 is all wrong, but its rewards differ (format bonus,
        length penalty), so a reward-based filter would keep it."""
        rewards = torch.tensor([1.1, 0.1, 0.1, 0.0, 0.1, 0.05])
        correct = torch.tensor([True, False, False, False, False, False])
        adv, has_signal = group_advantages(rewards, correct, group_size=3)
        self.assertEqual(has_signal.tolist(), [True, False])
        self.assertTrue(torch.equal(adv[3:], torch.zeros(3)))


if __name__ == "__main__":
    unittest.main()
