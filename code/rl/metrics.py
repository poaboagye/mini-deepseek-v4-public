"""Monitoring metrics for the GSPO trainer (the project's metrics reference, Stage 3; its public form is the site's metrics glossary).

Every function reads tensors the trainer already has and draws no random numbers, so logging a metric cannot change
the training trajectory. scripts/analyze_run2b.py checks this by re-running Run 2's configuration with the metrics on
and comparing every training field with Run 2's log.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

from rl.rewards import extract_last_number, parse_number

# Alert thresholds ("Key Thresholds and Alerts" in the metrics reference). Alerts are logged, never acted on.
KL_ALERT = 0.1             # K3 KL against the reference, per token
CLIP_ALERT = 0.30          # later-mini-batch clipped-token fraction: 2x the GSPO paper's average of 0.15
GAP_DRIFT_FACTOR = 2.0     # same-weights sampler-learner gap against its early-run level
GRAD_SPIKE_FACTOR = 10.0   # gradient norm against the running median
# Step-2 plan, E4 (lab notebook 2026-11-24): share of answers whose sampler-learner GSPO sequence log-ratio falls
# outside GSPO's clip window, above which a step raises an alert (10 alerted steps in a run stop the plan).
SEQ_MISMATCH_ALERT = 0.01
SUSPEND_ALERT_S = 1.0      # seconds the machine was suspended within one step


def group_counts(correct: torch.Tensor, group_size: int) -> dict[str, int]:
    """All-correct, all-wrong and mixed groups. Only mixed groups carry a GSPO gradient."""
    c = correct.bool().view(-1, group_size)
    all_correct, any_correct = c.all(dim=1), c.any(dim=1)
    return {"groups_all_correct": int(all_correct.sum()), "groups_all_wrong": int((~any_correct).sum()),
            "groups_mixed": int((any_correct & ~all_correct).sum()), "groups_any_correct": int(any_correct.sum())}


def response_stats(completions: list[str], lengths: list[int], has_eos: list[bool],
                   penalties: list[float]) -> dict[str, float]:
    """Length distribution, truncation (no EOS within max_gen_len), overlong penalty, and answer extraction.

    answer_found_fraction is the last_number analogue of format compliance: the share of responses containing a
    number the reward can read.
    """
    n = max(len(lengths), 1)
    s = sorted(lengths)
    return {"response_len_min": s[0] if s else 0, "response_len_median": s[len(s) // 2] if s else 0,
            "response_len_max": s[-1] if s else 0,
            "truncated_fraction": sum(not e for e in has_eos) / n,
            "overlong_penalized_fraction": sum(p < 0 for p in penalties) / n,
            "answer_found_fraction": sum(extract_last_number(t) is not None for t in completions) / n}


def length_by_correctness(lengths: list[int], correct: list[bool], group_size: int) -> dict[str, float | None]:
    """Median length of the correct and of the wrong answers, and, inside mixed groups only, the mean length of the
    wrong answers minus the mean length of the correct ones, averaged over those groups.

    A positive gap means the answers GSPO pushes up (the correct ones) are shorter than the ones it pushes down, which
    is one way training can shorten every answer (lab notebook 2026-11-23, Run 3 investigation).
    """
    def median(xs: list[int]) -> float | None:
        if not xs:
            return None
        s, n = sorted(xs), len(xs)
        return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

    gaps = []
    for g in range(0, len(lengths), group_size):
        ok = correct[g:g + group_size]
        if any(ok) and not all(ok):
            right = [n for n, c in zip(lengths[g:g + group_size], ok) if c]
            wrong = [n for n, c in zip(lengths[g:g + group_size], ok) if not c]
            gaps.append(sum(wrong) / len(wrong) - sum(right) / len(right))
    return {"response_len_median_correct": median([n for n, c in zip(lengths, correct) if c]),
            "response_len_median_wrong": median([n for n, c in zip(lengths, correct) if not c]),
            "mixed_len_gap_wrong_minus_correct": sum(gaps) / len(gaps) if gaps else None}


def sampled_token_nll(per_token_logps: torch.Tensor, mask: torch.Tensor) -> float | None:
    """Mean negative log-probability, under the policy, of the tokens it sampled: a free entropy proxy (the sampler
    already returns these log-probs). With sampling temperature T < 1 it estimates E_{pi_T}[-log pi] = H(pi_T) +
    KL(pi_T || pi), not exactly the entropy; both terms fall toward 0 as the policy collapses onto single answers."""
    m = mask.float()
    n = float(m.sum())
    return float(-(per_token_logps.float() * m).sum() / n) if n else None


def group_diversity(completions: list[str], group_size: int) -> dict[str, float | None]:
    """Mean number of distinct answer texts, and of distinct final numbers (read as the grader reads them; no number
    counts as one value), among each prompt's group of answers. 1 = all answers the same, so no group signal."""
    texts, finals = [], []
    for g in range(0, len(completions), group_size):
        chunk = completions[g:g + group_size]
        texts.append(len(set(chunk)))
        finals.append(len({parse_number(extract_last_number(c)) for c in chunk}))
    return {"distinct_answers_per_group": sum(texts) / len(texts) if texts else None,
            "distinct_final_numbers_per_group": sum(finals) / len(finals) if finals else None}


def quantiles(values: torch.Tensor, qs: tuple[float, ...] = (0.5, 0.99)) -> list[float]:
    """Quantiles of a 1-D tensor (no random subsampling, so no effect on the RNG)."""
    v = values.detach().flatten().double()
    if v.numel() == 0:
        return [float("nan")] * len(qs)
    return [float(x) for x in torch.quantile(v, torch.tensor(qs, dtype=torch.float64, device=v.device))]


def logp_gap_stats(learner: torch.Tensor, sampler: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """Same-weights mismatch between the learner's and the sampler's log-probs of the same sampled tokens.

    d = log pi_learner - log pi_sampler per token and w = exp(d), the token importance weight.
    k3_mean = mean(w - 1 - d) estimates KL(sampler || learner) from the sampler's own samples (the metrics
    reference's "train-inference KL" and its D3 diagnostic). w_var is the importance-weight variance.
    Float64, because d is ~1e-6 in fp32 and k3 ~ d^2 / 2 would vanish in float32.
    """
    d = (learner.double() - sampler.double())[mask.bool()]
    if d.numel() == 0:
        return {"abs_mean": float("nan"), "abs_max": float("nan"), "k3_mean": float("nan"), "w_var": float("nan")}
    w = torch.exp(d)
    return {"abs_mean": float(d.abs().mean()), "abs_max": float(d.abs().max()),
            "k3_mean": float((w - 1.0 - d).mean()), "w_var": float(w.var(unbiased=False))}


def quantile_sorted(values: torch.Tensor, q: float) -> float:
    """q-quantile of a 1-D tensor with linear interpolation (torch.quantile's default), computed by sorting, which
    also works above torch.quantile's limit of 2**24 elements and is deterministic on CUDA."""
    s = values.flatten().sort().values
    pos = q * (s.numel() - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, s.numel() - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def mismatch_stats(target: torch.Tensor, behaviour: torch.Tensor, mask: torch.Tensor,
                   eps_low: float = 3e-4, eps_high: float = 4e-4) -> dict[str, float | int]:
    """Mismatch between two log-probabilities of the same sampled tokens [N, R] (step-2 plan, E5). Per token
    d = target - behaviour, over the tokens where mask is set:
      tok_mean, tok_abs_mean, tok_abs_max, tok_abs_p99   the tail matters: a small mean can hide extreme tokens
      kl_k1  mean(-d): an unbiased estimate of KL(behaviour || target) when the tokens were drawn from behaviour
      k3     mean(exp(d) - 1 - d): lower-variance, but unbiased for that KL only when target puts all its
             probability inside behaviour's support. With top-k or top-p sampling it does not: its expectation is
             then KL - (1 - target's mass inside the kept tokens), biased low (independent review, 2026-11-24; e.g.
             0.008 against a true 0.127 at top-p 0.85). Use kl_k1 for truncated sampling.
    Per answer (rows with at least one masked token), GSPO's length-normalised sequence log-ratio l = mean_t d,
    compared with GSPO's clip window on exp(l), [1 - eps_low, 1 + eps_high]: seq_mean, seq_abs_max,
    seq_outside_share. In our trainer this window is a yardstick, not actual clipping: GSPO's ratio compares the
    trainer's own scorings, so a sampler mismatch never clips the first mini-batch.
    Two uses in the trainer: the sampling settings' effect (target = the plain policy at generation, behaviour = the
    distribution sampled: the tokens are behaviour's draws, so kl_k1 is KL(q || pi_gen)); and sampler vs learner
    (target = the trainer's fp32 scoring, behaviour = the generation forward's plain policy: the KL reading holds when
    sampling is untransformed, so that the plain policy is the one that drew the tokens). Float64, because d can be
    ~1e-6; k3 uses expm1, exact for tiny d."""
    m = mask.bool()
    d_all = torch.where(m, target.double() - behaviour.double(), torch.zeros((), dtype=torch.float64,
                                                                             device=target.device))
    d = d_all[m]
    rows = m.any(dim=1)
    if d.numel() == 0:
        nan = float("nan")
        return {"tok_mean": nan, "tok_abs_mean": nan, "tok_abs_max": nan, "tok_abs_p99": nan, "kl_k1": nan,
                "k3": nan, "seq_mean": nan, "seq_abs_max": nan, "seq_outside_share": nan, "tokens": 0, "answers": 0}
    seq = d_all.sum(dim=1)[rows] / m.sum(dim=1)[rows]
    lo, hi = math.log1p(-eps_low), math.log1p(eps_high)
    return {"tok_mean": float(d.mean()), "tok_abs_mean": float(d.abs().mean()), "tok_abs_max": float(d.abs().max()),
            "tok_abs_p99": quantile_sorted(d.abs(), 0.99), "kl_k1": float(-d.mean()) + 0.0,  # + 0.0: no "-0.0" in logs
            "k3": float((torch.expm1(d) - d).mean()),
            "seq_mean": float(seq.mean()), "seq_abs_max": float(seq.abs().max()),
            "seq_outside_share": float(((seq < lo) | (seq > hi)).double().mean()),
            "tokens": int(d.numel()), "answers": int(rows.sum())}


def clock_gap() -> float:
    """Boot-time clock minus monotonic clock, in seconds. Linux's boot-time clock keeps counting during suspend and
    the monotonic clock does not, so the change in this gap over an interval is the time suspended within it (the
    same method as scripts/run_guard.sh)."""
    import time
    return time.clock_gettime(time.CLOCK_BOOTTIME) - time.clock_gettime(time.CLOCK_MONOTONIC)


def drift_stats(logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor,
                eps_low: float = 3e-4, eps_high: float = 4e-4) -> dict[str, float]:
    """Drift of the current policy from the reference on FIXED sequences sampled by the reference.

    Per token d = log pi_theta - log pi_ref. With samples from pi_ref, rho - 1 - d (rho = exp(d)) estimates
    KL(pi_ref || pi_theta) (K3). abs_dlogp_mean is MAI's Figure 3 statistic. s = exp(mean_t d) is the GSPO
    sequence ratio of each probe sequence; seq_outside_window is the share that GSPO's clip window would clip.
    Fixed inputs make readings at different update counts and learning rates directly comparable (Run 2's
    per-batch KL readings were too noisy for that).
    """
    m = mask.bool()
    zero = torch.zeros((), dtype=torch.float64, device=logp.device)
    d_all = torch.where(m, logp.double() - ref_logp.double(), zero)
    d = d_all[m]
    if d.numel() == 0:
        nan = float("nan")
        return {"abs_dlogp_mean": nan, "dlogp_mean": nan, "k3_mean": nan, "k3_median": nan, "k3_p99": nan,
                "seq_dev_max": nan, "seq_outside_window": nan, "tokens": 0}
    k3 = torch.exp(d) - 1.0 - d
    median, p99 = quantiles(k3)
    s = torch.exp(d_all.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1).double())
    outside = (s > 1.0 + eps_high) | (s < 1.0 - eps_low)
    return {"abs_dlogp_mean": float(d.abs().mean()), "dlogp_mean": float(d.mean()), "k3_mean": float(k3.mean()),
            "k3_median": median, "k3_p99": p99, "seq_dev_max": float((s - 1.0).abs().max()),
            "seq_outside_window": float(outside.double().mean()), "tokens": int(m.sum())}


def bf16_tie_fraction(module: torch.nn.Module) -> float:
    """Share of weights exactly halfway between two bf16 values (low 16 bits of the fp32 pattern = 0x8000).

    Any update tips about half of them a full bf16 step, whatever the learning rate (lab notebook 2026-11-23 08:40).
    """
    ties = total = 0
    for p in module.parameters():
        bits = p.detach().float().contiguous().view(torch.int32)
        ties += int(((bits & 0xFFFF) == 0x8000).sum())
        total += bits.numel()
    return ties / max(total, 1)


def max_param_diff(a: torch.nn.Module, b: torch.nn.Module) -> float:
    """Largest absolute difference between corresponding parameters (0.0 = identical weights)."""
    return max((float((x.detach() - y.detach()).abs().max()) for x, y in zip(a.parameters(), b.parameters())),
               default=0.0)


def fp32_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """CPU copy for saving, with floating tensors in fp32.

    MiniMind's convention (v.half()) rounds away RL updates smaller than half an fp16 step (about 7.6e-6 near
    |w| = 0.02), which is most of a run at learning rate 1e-7 (lab notebook 2026-11-23 13:20).
    """
    return {k: (v.detach().float() if v.is_floating_point() else v.detach()).cpu().clone()
            for k, v in module.state_dict().items()}


def completion_lengths(completion_ids: torch.Tensor, completion_mask: torch.Tensor, eos_id: int) -> list[int]:
    """Tokens per answer, counted the way training counts them (rl/minimind_gspo.py, the step mask): up to and
    including the first end-of-sequence token, inside the completion mask; every masked token if there is none."""
    pad = completion_mask.bool()
    is_eos = (completion_ids == eos_id) & pad
    last = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=is_eos.device)
    has_eos = is_eos.any(dim=1)
    last[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
    keep = (torch.arange(is_eos.size(1), device=is_eos.device).expand_as(is_eos) <= last.unsqueeze(1)) & pad
    return keep.sum(dim=1).tolist()


def file_digests(paths: list[Path]) -> dict[str, str]:
    """Short SHA-256 of each source file, so a log records exactly which code produced it."""
    return {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] for p in paths}


def step_alerts(record: dict, early_gap: float | None, grad_history: list[float]) -> list[str]:
    """Threshold alerts for one step's record. grad_history holds the gradient norms of earlier steps only."""
    alerts = []
    if record.get("first_minibatch_ratio_dev") not in (None, 0.0):
        alerts.append("first_minibatch_ratio_not_exactly_1")
    if record.get("step") == 1 and record.get("first_minibatch_kl") not in (None, 0.0):
        alerts.append("step1_kl_not_exactly_0")
    kl = record.get("first_minibatch_kl")
    if kl is not None and kl > KL_ALERT:
        alerts.append("kl_above_0.1")
    minibatches = record.get("minibatches") or []
    later = [mb["clipped_token_fraction"] for mb in minibatches if mb["k"] >= 1]
    if later and sum(later) / len(later) > CLIP_ALERT:
        alerts.append("later_minibatch_clipping_above_30pct")
    gap = record.get("rollout_vs_train_logp_gap")
    if gap is None:  # --engine ours: the sampler-learner gap on the tokens trained on (independent review, F4)
        gap = (record.get("sampler_learner") or {}).get("tok_abs_mean")
    if gap is not None and early_gap and gap > GAP_DRIFT_FACTOR * early_gap:
        alerts.append("sampler_learner_gap_above_2x_early")
    norms = [mb["grad_norm"] for mb in minibatches]
    if norms and len(grad_history) >= 10:
        median = sorted(grad_history)[len(grad_history) // 2]
        if max(norms) > GRAD_SPIKE_FACTOR * median:
            alerts.append("grad_norm_spike_10x")
    if any(not math.isfinite(mb["loss"]) for mb in minibatches):
        alerts.append("nonfinite_loss")
    if record.get("groups_mixed") == 0:
        alerts.append("no_learning_signal")
    share = (record.get("sampler_learner") or {}).get("seq_outside_share")
    if share is not None and math.isfinite(share) and share > SEQ_MISMATCH_ALERT:
        alerts.append("sampler_learner_seq_outside_clip_window_above_1pct")
    if (record.get("suspended_seconds") or 0.0) > SUSPEND_ALERT_S:
        alerts.append("machine_suspended_during_step")
    return alerts
