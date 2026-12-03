"""Tests for rl/rollout.py and the step-2 metrics (lab notebook 2026-11-24, "Plan: step 2", tests T1-T5).

Tiny random MiniMind models on the CPU, with MiniMind's tokenizer. Needs PyTorch, transformers and the MiniMind clone
(code/scripts/day1_setup.sh).
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
MINIMIND = CODE / "third_party" / "minimind"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MINIMIND))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import time  # noqa: E402

from rl.metrics import clock_gap, mismatch_stats, quantile_sorted, step_alerts  # noqa: E402
from rl.minimind_gspo import sampling_configs  # noqa: E402
from rl.rollout import MINIMIND_EVAL, ON_POLICY, SamplingConfig, generate, process_logits  # noqa: E402

try:
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    TOKENIZER = AutoTokenizer.from_pretrained(str(MINIMIND / "model"))
except (ImportError, OSError):  # pragma: no cover
    TOKENIZER = None

PROMPTS = ["What is 12 + 7?", "What is 5 times 6 minus 3?"]


def tiny_model(seed: int = 0, use_moe: bool = False, eos_boost: float = 0.0, k: int = 2):
    """A small random MiniMind model in fp32. eos_boost raises the end token's logit so rows finish early; k is the
    number of experts per token for a MoE (MiniMind's default is 1)."""
    torch.manual_seed(seed)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, use_moe=use_moe, num_experts=4, num_experts_per_tok=k)
    model = MiniMindForCausalLM(cfg).eval()
    if eos_boost:
        with torch.no_grad():
            model.lm_head.weight[TOKENIZER.eos_token_id] *= eos_boost
    return model


def encode(prompts=PROMPTS):
    texts = [TOKENIZER.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True, open_thinking=False) for p in prompts]
    return TOKENIZER(texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False,
                     return_token_type_ids=False)


def minimind_rollout(model, enc, g, max_new, temperature, **kw):
    """Exactly what MiniMind's TorchRolloutEngine.rollout asks of generate (trainer/rollout_engine.py)."""
    return model.generate(input_ids=enc["input_ids"].repeat_interleave(g, dim=0),
                          attention_mask=enc["attention_mask"].repeat_interleave(g, dim=0), max_new_tokens=max_new,
                          do_sample=True, temperature=temperature, num_return_sequences=1,
                          pad_token_id=TOKENIZER.pad_token_id, eos_token_id=TOKENIZER.eos_token_id, **kw)


def reference_q(raw: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Sampling probabilities computed independently of rl/rollout.py, token by token in float64 Python: temperature,
    keep the top_k largest (all if 0), then the smallest prefix of the descending order whose mass reaches top_p
    (the token that crosses top_p is kept, as in MiniMind), renormalise."""
    z = [float(v) / temperature for v in raw.tolist()]
    order = sorted(range(len(z)), key=lambda i: -z[i])
    keep = order[:top_k] if top_k > 0 else order
    if top_p < 1.0:
        zmax = max(z[i] for i in keep)
        weights = [math.exp(z[i] - zmax) for i in keep]
        total, mass, nucleus = sum(weights), 0.0, []
        for i, w in zip(keep, weights):
            nucleus.append(i)
            mass += w / total
            if mass > top_p:
                break
        keep = nucleus
    zmax = max(z[i] for i in keep)
    total = sum(math.exp(z[i] - zmax) for i in keep)
    q = torch.zeros(len(z), dtype=torch.float64)
    for i in keep:
        q[i] = math.exp(z[i] - zmax) / total
    return q


@unittest.skipIf(TOKENIZER is None, "transformers or the MiniMind clone not available")
class TestSamplerProbabilities(unittest.TestCase):
    """T1, the external review's integration test: for a fixed prompt and prefix, capture the sampler's actual
    distribution after its transformations, and compare the selected token's recorded log-probability with an
    independent computation and with the trainer's scoring."""

    def check_first_token(self, cfg: SamplingConfig):
        model, enc = tiny_model(), encode(PROMPTS[:1])
        torch.manual_seed(5)
        ro = generate(model, TOKENIZER, enc["input_ids"], enc["attention_mask"], num_generations=4, max_new_tokens=1,
                      sampling=cfg)
        with torch.no_grad():
            raw = model(enc["input_ids"], enc["attention_mask"]).logits[0, -1]
        q = reference_q(raw, cfg.temperature, cfg.top_k, cfg.top_p)
        trainer = F.log_softmax(raw.double(), dim=-1)     # the trainer's denominator: plain log-softmax, no transforms
        for row in range(4):
            tok = int(ro.completion_ids[row, 0])
            self.assertGreater(q[tok], 0, "a token outside the sampler's support was drawn")
            self.assertAlmostEqual(float(ro.logq[row, 0]), math.log(q[tok]), places=5)
            self.assertAlmostEqual(float(ro.logp_gen[row, 0]), float(trainer[tok]), places=5)
        return ro, q, trainer

    def test_temperature_1_untruncated_sampler_equals_trainer(self):
        ro, _, _ = self.check_first_token(ON_POLICY)
        self.assertTrue(torch.equal(ro.logq, ro.logp_gen))    # same tensor operation on bit-identical logits

    def test_temperature_0_8_differs_from_trainer_by_the_computed_amount(self):
        for cfg in (SamplingConfig(0.8, 0, 1.0), MINIMIND_EVAL):
            ro, q, trainer = self.check_first_token(cfg)
            tok = int(ro.completion_ids[0, 0])
            gap = float(ro.logq[0, 0] - ro.logp_gen[0, 0])
            self.assertAlmostEqual(gap, math.log(q[tok]) - float(trainer[tok]), places=5)
            self.assertNotAlmostEqual(gap, 0.0, places=3)

    def test_every_token_of_a_completion_matches_the_trainers_scoring_at_temperature_1(self):
        model, enc = tiny_model(), encode()
        torch.manual_seed(3)
        ro = generate(model, TOKENIZER, enc["input_ids"], enc["attention_mask"], num_generations=3, max_new_tokens=12,
                      sampling=ON_POLICY)
        full_mask = (ro.output_ids != TOKENIZER.pad_token_id).long()
        full_mask[:, ro.output_ids.size(1) - ro.completion_ids.size(1):] = 1
        with torch.no_grad():
            logits = model(ro.output_ids, attention_mask=full_mask).logits[:, :-1].float()
        scored = F.log_softmax(logits, dim=-1).gather(2, ro.output_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        scored = scored[:, -ro.completion_ids.size(1):]
        diff = (scored - ro.logp_gen)[ro.sampled]
        self.assertLess(float(diff.abs().max()), 1e-4)   # numerics only: incremental decoding vs one full forward


@unittest.skipIf(TOKENIZER is None, "transformers or the MiniMind clone not available")
class TestSameTokensAsMiniMind(unittest.TestCase):
    """T2: with MiniMind's settings and the same random state, the same tokens as MiniMind's generate, and the same
    random state afterwards (an extra or missing draw would shift every later step of a run)."""

    def compare(self, model, temperature, top_k, top_p, g=4, max_new=20, capture=False):
        enc = encode()
        torch.manual_seed(11)
        theirs = minimind_rollout(model, enc, g, max_new, temperature, top_k=top_k, top_p=top_p)
        state_theirs = torch.get_rng_state()
        torch.manual_seed(11)
        ours = generate(model, TOKENIZER, enc["input_ids"], enc["attention_mask"], g, max_new,
                        SamplingConfig(temperature, top_k, top_p), capture_experts=capture)
        self.assertTrue(torch.equal(theirs, ours.output_ids))
        self.assertTrue(torch.equal(state_theirs, torch.get_rng_state()))
        return ours

    def test_minimind_defaults_as_used_in_every_run_so_far(self):
        self.compare(tiny_model(), 0.8, 50, 0.85)        # MiniMind's generate defaults for top_k and top_p

    def test_temperature_1_without_truncation(self):
        self.compare(tiny_model(1), 1.0, 0, 1.0)

    def test_rows_that_finish_early(self):
        self.compare(tiny_model(2, eos_boost=6.0), 0.8, 50, 0.85, max_new=40)

    def test_early_stop_when_every_row_has_finished(self):
        ours = self.compare(tiny_model(2, eos_boost=12.0), 0.8, 50, 0.85, max_new=60)
        self.assertLess(ours.completion_ids.size(1), 60, "the test needs every row to end before the limit")
        self.assertTrue(bool((ours.completion_ids == TOKENIZER.eos_token_id).any(dim=1).all()))

    def test_moe_policy(self):
        self.compare(tiny_model(3, use_moe=True), 0.8, 50, 0.85)

    def test_moe_policy_with_expert_capture_on(self):    # the trainer captures experts for every MoE rollout
        ours = self.compare(tiny_model(3, use_moe=True), 0.8, 50, 0.85, capture=True)
        self.assertIsNotNone(ours.expert_ids)


class ToyLM(torch.nn.Module):
    """A stand-in for MiniMind with known logits: position p gets base + drift * sin(p) * (v / V) for token v, whatever
    the input. It returns .logits and a cache whose length counts the positions processed, which is all `generate`
    uses, so `generate`'s sampling can be checked exactly at every step."""

    def __init__(self, base: torch.Tensor, drift: float = 0.0):
        super().__init__()
        self.base, self.drift = base.float(), drift

    def logits_at(self, position: int) -> torch.Tensor:
        v = self.base.numel()
        return self.base + self.drift * math.sin(position) * torch.arange(v, dtype=torch.float32) / v

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=True):
        past = past_key_values[0][0].shape[1] if past_key_values else 0
        b, t = input_ids.shape
        logits = torch.stack([self.logits_at(p) for p in range(past, past + t)]).unsqueeze(0).expand(b, t, -1).clone()
        cache = [(torch.zeros(b, past + t, 1), torch.zeros(b, past + t, 1))]
        return SimpleNamespace(logits=logits, past_key_values=cache)


def toy_tokenizer(eos: int):
    return SimpleNamespace(eos_token_id=eos, batch_decode=lambda ids, skip_special_tokens=True: ["" for _ in ids])


class TestGenerateSamplesFromQ(unittest.TestCase):
    """T3 through `generate` itself (independent review: the first version tested torch.multinomial only): its draws
    follow the transformed distribution, and logq / logp_gen are right at every step, not only the first."""

    def test_draw_frequencies_match_q(self):
        torch.manual_seed(0)
        base = torch.randn(12) * 1.5
        base[11] = -30.0                                    # the end token: practically never drawn
        prompt = torch.zeros(1, 3, dtype=torch.long)
        for cfg in (ON_POLICY, SamplingConfig(0.8, 6, 0.9)):
            torch.manual_seed(1)
            n = 40_000
            ro = generate(ToyLM(base), toy_tokenizer(11), prompt, torch.ones_like(prompt), n, 1, cfg)
            q = reference_q(base, cfg.temperature, cfg.top_k, cfg.top_p)
            counts = torch.bincount(ro.completion_ids[:, 0], minlength=12).double()
            self.assertEqual(int(counts[q == 0].sum()), 0)
            support = q > 0
            chi2 = float((((counts - n * q) ** 2) / (n * q))[support].sum())
            df = int(support.sum()) - 1
            self.assertLess(chi2, df + 6 * math.sqrt(2 * df))   # far beyond the 99.9th percentile for these df

    def test_logq_and_logp_gen_at_every_step(self):
        torch.manual_seed(2)
        base = torch.randn(64) * 2
        base[63] = -30.0
        model = ToyLM(base, drift=3.0)
        prompt = torch.zeros(2, 4, dtype=torch.long)
        for cfg in (ON_POLICY, SamplingConfig(0.7, 0, 1.0), SamplingConfig(1.0, 0, 0.8), MINIMIND_EVAL):
            torch.manual_seed(3)
            ro = generate(model, toy_tokenizer(63), prompt, torch.ones_like(prompt), 3, 8, cfg)
            checked = 0
            for row in range(ro.completion_ids.size(0)):
                for step in range(ro.completion_ids.size(1)):
                    if not ro.sampled[row, step]:
                        continue
                    raw = model.logits_at(prompt.size(1) - 1 + step)
                    tok = int(ro.completion_ids[row, step])
                    q = reference_q(raw, cfg.temperature, cfg.top_k, cfg.top_p)
                    self.assertAlmostEqual(float(ro.logq[row, step]), math.log(q[tok]), places=5)
                    self.assertAlmostEqual(float(ro.logp_gen[row, step]), float(F.log_softmax(raw.double(), -1)[tok]),
                                           places=5)
                    checked += 1
            self.assertGreater(checked, 30)

    def test_max_new_tokens_must_be_positive(self):
        prompt = torch.zeros(1, 2, dtype=torch.long)
        with self.assertRaises(ValueError):
            generate(ToyLM(torch.zeros(8)), toy_tokenizer(7), prompt, torch.ones_like(prompt), 1, 0, ON_POLICY)


class TestSamplingFrequencies(unittest.TestCase):
    """Sampling transformations against an independent implementation, and the settings' validation."""

    def test_process_logits_matches_the_independent_reference(self):
        torch.manual_seed(2)
        raw = torch.randn(3, 64) * 3     # more tokens than MINIMIND_EVAL's top_k of 50
        for cfg in (ON_POLICY, SamplingConfig(0.7, 0, 1.0), SamplingConfig(1.0, 5, 1.0), SamplingConfig(1.3, 0, 0.6),
                    MINIMIND_EVAL):
            ours = torch.softmax(process_logits(raw.clone(), cfg).double(), dim=-1)
            for r in range(3):
                ref = reference_q(raw[r], cfg.temperature, cfg.top_k, cfg.top_p)
                self.assertTrue(torch.allclose(ours[r], ref, atol=1e-6), cfg)

    def test_config_rejects_invalid_settings(self):
        for bad in ((0.0, 0, 1.0), (float("inf"), 0, 1.0), (1.0, -1, 1.0), (1.0, 0, 0.0), (1.0, 0, 1.5)):
            with self.assertRaises(ValueError):
                SamplingConfig(*bad)
        self.assertTrue(ON_POLICY.untransformed)
        self.assertFalse(MINIMIND_EVAL.untransformed)


@unittest.skipIf(TOKENIZER is None, "transformers or the MiniMind clone not available")
class TestEndOfSequence(unittest.TestCase):
    """T4: rows that end early: forced end tokens are marked unsampled with zero log-probs."""

    def test_masks_after_the_first_end_token(self):
        model, enc = tiny_model(2, eos_boost=6.0), encode()
        torch.manual_seed(4)
        ro = generate(model, TOKENIZER, enc["input_ids"], enc["attention_mask"], 4, 40, ON_POLICY)
        eos = TOKENIZER.eos_token_id
        ended = 0
        for row in range(ro.completion_ids.size(0)):
            ids, sampled = ro.completion_ids[row].tolist(), ro.sampled[row].tolist()
            if eos in ids:
                ended += 1
                first = ids.index(eos)
                self.assertEqual(sampled, [True] * (first + 1) + [False] * (len(ids) - first - 1))
                self.assertTrue(all(t == eos for t in ids[first:]))
                self.assertEqual(float(ro.logq[row, first + 1:].abs().sum()), 0.0)
            else:
                self.assertTrue(all(sampled))
            self.assertTrue(bool((ro.logq[row][ro.sampled[row]] < 0).all()))
        self.assertGreater(ended, 0, "the test needs rows that end early")
        self.assertEqual(ro.completion_mask.shape, ro.completion_ids.shape)
        self.assertTrue(bool((ro.prompt_lens == enc["input_ids"].size(1)).all()))


class TestMismatchStats(unittest.TestCase):
    """T5: the step-2 metrics on hand-computed inputs."""

    def test_hand_computed(self):
        target = torch.tensor([[-1.0, -2.0, -3.0], [-0.5, -0.5, 0.0]])
        behaviour = torch.tensor([[-1.1, -2.0, -2.8], [-0.5, -0.4, 0.0]])
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        s = mismatch_stats(target, behaviour, mask)
        d = [0.1, 0.0, -0.2, 0.0, -0.1]
        self.assertAlmostEqual(s["tok_mean"], sum(d) / 5, places=6)
        self.assertAlmostEqual(s["tok_abs_mean"], 0.4 / 5, places=6)
        self.assertAlmostEqual(s["tok_abs_max"], 0.2, places=6)
        self.assertAlmostEqual(s["k3"], sum(math.exp(x) - 1 - x for x in d) / 5, places=6)
        self.assertAlmostEqual(s["kl_k1"], -sum(d) / 5, places=6)
        self.assertAlmostEqual(s["tok_abs_p99"], 0.1 + 0.96 * (0.2 - 0.1), places=6)   # sorted |d|: 0,0,.1,.1,.2
        self.assertAlmostEqual(s["seq_mean"], ((-0.1 / 3) + (-0.05)) / 2, places=6)
        self.assertAlmostEqual(s["seq_abs_max"], 0.05, places=6)
        self.assertEqual(s["seq_outside_share"], 1.0)         # both far outside GSPO's window
        self.assertEqual((s["tokens"], s["answers"]), (5, 2))

    def test_inside_the_window_and_empty(self):
        target = torch.tensor([[-1.0, -1.0]])
        inside = mismatch_stats(target, target - 1e-5, torch.ones(1, 2))
        self.assertEqual(inside["seq_outside_share"], 0.0)
        self.assertGreater(inside["k3"], 0)
        empty = mismatch_stats(target, target, torch.zeros(1, 2))
        self.assertEqual(empty["tokens"], 0)
        self.assertTrue(math.isnan(empty["k3"]))

    def test_the_window_is_asymmetric(self):
        # GSPO's window is [1 - 3e-4, 1 + 4e-4]: a log-ratio of +3.5e-4 is inside, -3.5e-4 outside.
        target = torch.tensor([[-1.0, -1.0]], dtype=torch.float64)
        self.assertEqual(mismatch_stats(target + 3.5e-4, target, torch.ones(1, 2))["seq_outside_share"], 0.0)
        self.assertEqual(mismatch_stats(target - 3.5e-4, target, torch.ones(1, 2))["seq_outside_share"], 1.0)

    def test_masked_positions_never_leak(self):
        target = torch.tensor([[-1.0, float("inf")], [-1.0, float("nan")]])
        s = mismatch_stats(target, torch.full((2, 2), -1.0), torch.tensor([[1, 0], [1, 0]]))
        self.assertEqual((s["seq_mean"], s["tok_abs_max"]), (0.0, 0.0))

    def test_quantile_by_sorting_matches_torch(self):
        g = torch.Generator().manual_seed(0)
        for n in (1, 2, 7, 1000):
            x = torch.rand(n, generator=g, dtype=torch.float64)
            for q in (0.0, 0.5, 0.99, 1.0):
                self.assertAlmostEqual(quantile_sorted(x, q), float(torch.quantile(x, q)), places=12)

    def test_alerts(self):
        base = {"minibatches": [], "groups_mixed": 1}
        self.assertNotIn("sampler_learner_seq_outside_clip_window_above_1pct",
                         step_alerts({**base, "sampler_learner": {"seq_outside_share": 0.01}}, None, []))
        self.assertIn("sampler_learner_seq_outside_clip_window_above_1pct",
                      step_alerts({**base, "sampler_learner": {"seq_outside_share": 0.02}}, None, []))
        self.assertIn("machine_suspended_during_step", step_alerts({**base, "suspended_seconds": 30.0}, None, []))
        self.assertNotIn("machine_suspended_during_step", step_alerts({**base, "suspended_seconds": 0.0}, None, []))
        # The drift alert also works for --engine ours, which has no re-scoring gap (independent review, F4).
        drifted = {**base, "rollout_vs_train_logp_gap": None, "sampler_learner": {"tok_abs_mean": 5e-6}}
        self.assertIn("sampler_learner_gap_above_2x_early", step_alerts(drifted, 1e-6, []))
        self.assertNotIn("sampler_learner_gap_above_2x_early", step_alerts(drifted, 3e-6, []))

    def test_clock_gap_is_steady_without_a_suspend(self):
        a = clock_gap()
        b = clock_gap()
        self.assertLess(abs(b - a), 0.01)

    def test_clock_gap_grows_by_the_time_suspended(self):
        # Boot-time keeps counting during a suspend and monotonic does not: a 70 s suspend adds 70 s to the gap.
        def fake(boot: float, mono: float):
            return lambda clock: boot if clock == time.CLOCK_BOOTTIME else mono
        with mock.patch("time.clock_gettime", fake(100.0, 40.0)):
            before = clock_gap()
        with mock.patch("time.clock_gettime", fake(200.0, 70.0)):   # 100 s passed, 70 of them suspended
            after = clock_gap()
        self.assertEqual((before, after - before), (60.0, 70.0))


class TestSamplingSettings(unittest.TestCase):
    """The trainer's sampling options (independent review, F2 and F3): no silent defaults for the new engine."""

    def test_minimind_engine_keeps_the_old_behaviour(self):
        train, ev = sampling_configs("minimind", None, None, None, None, None, None)
        self.assertEqual((train.as_dict(), ev.as_dict()), (MINIMIND_EVAL.as_dict(), MINIMIND_EVAL.as_dict()))
        train, ev = sampling_configs("minimind", 1.0, None, None, None, None, None)
        self.assertEqual((train.temperature, ev.temperature), (1.0, 1.0))   # evaluation follows, as before step 2
        with self.assertRaises(ValueError):
            sampling_configs("minimind", 1.0, 0, None, None, None, None)

    def test_our_engine_needs_explicit_training_settings_and_evaluates_unchanged(self):
        for missing in ((None, 0, 1.0), (1.0, None, 1.0), (1.0, 0, None)):
            with self.assertRaises(ValueError):
                sampling_configs("ours", *missing, None, None, None)
        train, ev = sampling_configs("ours", 1.0, 0, 1.0, None, None, None)
        self.assertTrue(train.untransformed)
        self.assertEqual(ev.as_dict(), MINIMIND_EVAL.as_dict())   # not the training temperature
        _, ev = sampling_configs("ours", 1.0, 0, 1.0, 1.0, 0, 1.0)
        self.assertTrue(ev.untransformed)


@unittest.skipIf(TOKENIZER is None, "transformers or the MiniMind clone not available")
class TestExpertCapture(unittest.TestCase):
    """T5: expert ids at each step equal the routing a full forward computes for the same position."""

    def check_capture(self, k: int):
        model, enc = tiny_model(3, use_moe=True, k=k), encode()
        torch.manual_seed(6)
        ro = generate(model, TOKENIZER, enc["input_ids"], enc["attention_mask"], 2, 10, ON_POLICY,
                      capture_experts=True)
        n, r = ro.completion_ids.shape
        self.assertEqual(tuple(ro.expert_ids.shape), (n, r, 2, k))   # 2 layers, top-k of 4 experts
        first: dict[int, torch.Tensor] = {}     # top-1 routing calls the gate twice per forward: keep the first
        layers = [m for m in model.modules() if type(m).__name__ == "MOEFeedForward"]
        hooks = [l.gate.register_forward_hook(lambda _m, _i, out, i=i: first.setdefault(i, out))
                 for i, l in enumerate(layers)]
        full_mask = (ro.output_ids != TOKENIZER.pad_token_id).long()
        full_mask[:, -r:] = 1
        with torch.no_grad():
            model(ro.output_ids, attention_mask=full_mask)
        for h in hooks:
            h.remove()
        self.assertFalse(any(l.gate._forward_hooks for l in layers), "generate left a hook behind")
        p = ro.prompt_lens[0].item()
        agree = total = 0
        for layer in range(len(layers)):
            scores = F.softmax(first[layer].float(), dim=-1).view(n, -1, 4)
            ids = torch.topk(scores, k, dim=-1, sorted=True)[1]
            for step in range(r):
                pos = p - 1 + step      # the position whose logits drew completion token `step`
                live = ro.sampled[:, step]
                agree += int((ids[:, pos][live] == ro.expert_ids[:, step, layer].long()[live]).all(-1).sum())
                total += int(live.sum())
        self.assertGreater(total, 0)
        self.assertGreaterEqual(agree / total, 0.99)

    def test_capture_top2_matches_a_full_forward(self):
        self.check_capture(2)

    def test_capture_top1_matches_a_full_forward(self):   # MiniMind's default, used by the trainer's MoE
        self.check_capture(1)

    def test_dense_model_has_no_expert_ids(self):
        model, enc = tiny_model(), encode(PROMPTS[:1])
        ro = generate(model, TOKENIZER, enc["input_ids"], enc["attention_mask"], 1, 3, ON_POLICY, capture_experts=True)
        self.assertIsNone(ro.expert_ids)


if __name__ == "__main__":
    unittest.main()
