"""Run 2b: Run 2 (learning-rate sweep) re-run with full monitoring. Analysis against predictions written before the run.

Usage (from MyModel/code):
  python3 scripts/analyze_run2b.py neutrality <tag>          compare <tag> with Run 2's lr_sweep_1e-6; exit 0 = identical
  python3 scripts/analyze_run2b.py aa <tagA> <tagB>          after a failed neutrality check (see N1); exit 0 = proceed
  python3 scripts/analyze_run2b.py sweep 1e-7 3e-7 1e-6      full analysis of lr_sweep2b_<lr> (and N1 against Run 2)

Predictions, written 2026-11-23 before Run 2b ran:
  N1  Neutrality. The new logging changes nothing: every training field of the 10-step check and of each 60-step run
      equals Run 2's value exactly. Forward determinism is already shown (Run 2's step 1 is bit-identical across its
      three runs); backward determinism is not. If the 10-step check differs from Run 2, a second identical check
      decides: A == B means the new code changed training (stop and debug); A != B means the GPU backward pass is not
      deterministic, and then only step 1's pre-update fields must match Run 2.
  P4' Later mini-batches (k >= 1) clip more at higher LR (replication, now logged per mini-batch).
  P5' On the fixed probe, K3 KL(pi_ref || pi_theta) at exactly 10 and 20 updates scales as LR^2 within 2x:
      3e-7 / 1e-7 in [4.5, 18] and 1e-6 / 1e-7 in [50, 200]. Mean |d log p| scales as LR within 2x: [1.5, 6] and [5, 20].
  P5b At 40 and 80 updates the K3 ratio 1e-6 / 1e-7 falls below LR^2 (< 100x), as Run 2's exploratory windows suggested.
  P6' The same-weights sampler-learner gap does not grow: second-half / first-half mean in [0.5, 2] at every LR.
  P7  Probe drift at 0 updates is exactly 0 at every LR (policy == reference, same kernels).
  P8  MAI Figure 3 shape: within each LR, the mean max |s - 1| of mini-batch k rises with k (k = 1, 2, 3; k with >= 5 steps).
  P9  Batch invariance in fp32: the same rows scored alone vs inside a 4x batch differ by a mean |d log p| in [1e-7, 1e-4].
  P10 The pre-clip gradient norm exceeds the clip threshold 1.0 on most updates (> 50%) at every LR
      (one-update diagnostic, 2026-11-23 08:40: L2 norm 29.9).
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "logs"
TRAIN_FIELDS = ["solve_rate", "reward_mean", "groups_with_signal", "groups", "updates", "clipped_token_fraction",
                "ratio_min", "ratio_max", "kl", "loss", "first_minibatch_ratio_dev", "first_minibatch_kl",
                "response_len_mean", "rollout_vs_train_logp_gap", "mix"]
PRE_UPDATE_FIELDS = ["solve_rate", "reward_mean", "groups_with_signal", "groups", "response_len_mean",
                     "rollout_vs_train_logp_gap", "first_minibatch_ratio_dev", "first_minibatch_kl", "mix"]


def load(tag: str, logs: Path | None = None) -> dict[str, list[dict]]:
    out = {"header": [], "gate": [], "probe": [], "steps": [], "eval": []}
    for line in open((logs or LOGS) / f"minimind_gspo_{tag}.jsonl"):
        r = json.loads(line)
        key = ("header" if "run_header" in r else "gate" if "gate" in r else "probe" if "probe_updates" in r
               else "steps" if "step" in r else "eval")
        out[key].append(r)
    return out


def compare(new: list[dict], old: list[dict], fields: list[str], n: int | None = None) -> tuple[int, str]:
    """(number of differing steps, description of the first difference) over the first n steps."""
    n = min(len(new), len(old)) if n is None else n
    bad, first = 0, ""
    for a, b in zip(new[:n], old[:n]):
        diffs = [f for f in fields if a.get(f) != b.get(f)]
        if diffs:
            bad += 1
            if not first:
                f = diffs[0]
                first = f"step {a['step']}: {f} new {a.get(f)!r} vs old {b.get(f)!r} ({len(diffs)} fields differ)"
    return bad, first


def neutrality(tag: str) -> int:
    new, old = load(tag)["steps"], load("lr_sweep_1e-6")["steps"]
    bad, first = compare(new, old, TRAIN_FIELDS)
    print(f"N1 neutrality, {tag} vs Run 2 lr_sweep_1e-6, {min(len(new), len(old))} steps: "
          + ("IDENTICAL (logging is neutral and the run is deterministic)" if not bad else f"{bad} steps differ; first: {first}"))
    return 0 if not bad else 3


def aa(tag_a: str, tag_b: str) -> int:
    a, b = load(tag_a)["steps"], load(tag_b)["steps"]
    bad, first = compare(a, b, TRAIN_FIELDS)
    if not bad:
        print(f"N1: {tag_a} == {tag_b} but both differ from Run 2: the new code changed training. STOP and debug.")
        return 1
    print(f"N1: {tag_a} != {tag_b} ({bad} steps; first: {first}): the GPU backward pass is not deterministic.")
    bad1, first1 = compare(a, load("lr_sweep_1e-6")["steps"], PRE_UPDATE_FIELDS, n=1)
    print("N1: step 1 pre-update fields vs Run 2: " + ("IDENTICAL, proceed (runs will not replicate Run 2 exactly)"
                                                       if not bad1 else f"DIFFER ({first1}). STOP."))
    return 0 if not bad1 else 1


def gpu_stats(tag: str) -> str:
    path = LOGS / f"minimind_gspo_{tag}_gpu.csv"
    if not path.exists():
        return "no GPU log"
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(open(path))]
    num = lambda key: [float(r[key].split()[0]) for r in rows if r.get(key) and r[key].split()[0].replace(".", "").isdigit()]
    util, temp, power = num("utilization.gpu [%]"), num("temperature.gpu"), num("power.draw [W]")
    clock = num("clocks.current.sm [MHz]")
    reasons = sorted({r.get("clocks_event_reasons.active", "") for r in rows} - {""})
    return (f"util mean {st.mean(util):.0f}% | temp max {max(temp):.0f} C | power max {max(power):.0f} W | "
            f"SM clock median {st.median(clock):.0f} MHz | clock-event reasons seen {reasons}") if util else "empty GPU log"


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def sweep(lrs: list[str]) -> None:
    runs = {lr: load(f"lr_sweep2b_{lr}") for lr in lrs}
    print("=== N1 neutrality: training fields vs Run 2 (same config, same seed)")
    for lr, run in runs.items():
        bad, first = compare(run["steps"], load(f"lr_sweep_{lr}")["steps"], TRAIN_FIELDS)
        print(f"  {lr}: " + ("all 60 steps IDENTICAL" if not bad else f"{bad} steps differ; first: {first}"))

    print("\n=== Run headers and SFT -> RL gate")
    for lr, run in runs.items():
        h, g = run["header"][0], run["gate"][0]
        print(f"  {lr}: commit {h['git_commit']} dirty={h['git_dirty']} | policy vs ref max diff "
              f"{h['policy_vs_ref_max_abs_diff']} | bf16 ties {h['bf16_tie_fraction']:.3%} | batch invariance "
              f"(rows alone vs in {g['batch_invariance_batch']}) mean {g['batch_invariance_abs_mean']:.2e} "
              f"max {g['batch_invariance_abs_max']:.2e} | mixed groups at step 1 {g['groups_mixed_step1']}/{g['groups_step1']}")

    print("\n=== Probe drift (step 1's rollout, fixed inputs): updates -> K3 mean | mean |d log p| | seqs outside clip window")
    probe = {lr: {p["probe_updates"]: p for p in run["probe"]} for lr, run in runs.items()}
    for n in sorted({u for d in probe.values() for u in d}):
        cells = [f"{lr}: {d[n]['probe_k3_mean']:.2e} | {d[n]['probe_abs_dlogp_mean']:.2e} | {d[n]['probe_seq_outside_window']:.0%}"
                 if n in d else f"{lr}: -" for lr, d in probe.items()]
        print(f"  {n:>4} updates  " + "   ".join(cells))
    base = lrs[0]
    for lr in lrs[1:]:
        factor = float(lr) / float(base)
        for n in (10, 20, 40, 80):
            a, b = probe[lr].get(n), probe[base].get(n)
            if a and b and b["probe_k3_mean"] > 0:
                print(f"  P5 {lr} vs {base} at {n} updates: K3 {a['probe_k3_mean'] / b['probe_k3_mean']:.1f}x (LR^2 {factor**2:.0f}x), "
                      f"|d log p| {a['probe_abs_dlogp_mean'] / b['probe_abs_dlogp_mean']:.1f}x (LR {factor:.0f}x)")

    print("\n=== Per mini-batch k (k = updates since the rollout): steps | clipped tokens | max |s-1| | KL")
    for lr, run in runs.items():
        cells = []
        for k in range(4):
            mbs = [mb for r in run["steps"] for mb in r["minibatches"] if mb["k"] == k]
            if mbs:
                dev = mean([max(mb["ratio_max"] - 1, 1 - mb["ratio_min"]) for mb in mbs])
                cells.append(f"k={k}: {len(mbs)} | {mean([mb['clipped_token_fraction'] for mb in mbs]):.3f} | "
                             f"{dev:.2e} | {mean([mb['kl'] for mb in mbs]):.2e}")
        print(f"  {lr}: " + "   ".join(cells))

    print("\n=== Stage 3 metrics per LR (steps 1-20 vs 41-60 where two values)")
    for lr, run in runs.items():
        s = run["steps"]
        first, last = s[:20], s[-20:]
        sr1, sr2 = [r["solve_rate"] for r in first], [r["solve_rate"] for r in last]
        se = (st.variance(sr1) / len(sr1) + st.variance(sr2) / len(sr2)) ** 0.5
        norms = [mb["grad_norm"] for r in s for mb in r["minibatches"]]
        gaps = [r["rollout_vs_train_logp_gap"] for r in s if r["rollout_vs_train_logp_gap"] is not None]
        half = len(gaps) // 2
        alerts: dict[str, int] = {}
        for r in s:
            for a in r["alerts"]:
                alerts[a] = alerts.get(a, 0) + 1
        print(f"  --- {lr}")
        print(f"    reward mean {mean([r['reward_mean'] for r in first]):.3f} -> {mean([r['reward_mean'] for r in last]):.3f} | "
              f"reward std {mean([r['reward_std'] for r in s]):.3f} | advantage mean {mean([r['advantage_mean'] for r in s]):+.1e} "
              f"(|A| {mean([r['advantage_abs_mean'] for r in s]):.2f})")
        print(f"    solve rate {mean(sr1):.3f} -> {mean(sr2):.3f} (z {(mean(sr2) - mean(sr1)) / se if se else float('nan'):.1f}) | "
              f"groups mixed / all-correct / all-wrong: {sum(r['groups_mixed'] for r in first)}/{sum(r['groups_all_correct'] for r in first)}/"
              f"{sum(r['groups_all_wrong'] for r in first)} -> {sum(r['groups_mixed'] for r in last)}/{sum(r['groups_all_correct'] for r in last)}/"
              f"{sum(r['groups_all_wrong'] for r in last)} of 320")
        print(f"    response length median {mean([r['response_len_median'] for r in first]):.0f} -> {mean([r['response_len_median'] for r in last]):.0f} | "
              f"truncated {mean([r['truncated_fraction'] for r in s]):.1%} | answer found {mean([r['answer_found_fraction'] for r in s]):.1%} | "
              f"curriculum position {s[-1]['curriculum_position']}")
        print(f"    KL (on-policy, vs ref) mean {mean([r['kl'] for r in s]):.2e} median {mean([r['kl_token_median'] for r in s]):.2e} "
              f"p99 {mean([r['kl_token_p99'] for r in s]):.2e} | clipped sequences {mean([r['clipped_sequence_fraction'] for r in s]):.3f}")
        print(f"    grad norm median {st.median(norms):.2f} max {max(norms):.2f} | above clip 1.0: "
              f"{sum(n > 1.0 for n in norms) / len(norms):.0%} of {len(norms)} updates (P10)")
        print(f"    P6 same-weights gap {mean(gaps[:half]):.2e} -> {mean(gaps[half:]):.2e} (ratio {mean(gaps[half:]) / mean(gaps[:half]):.2f}) | "
              f"K3 {mean([r['rollout_gap_k3'] for r in s]):.1e} | importance-weight var {mean([r['rollout_gap_w_var'] for r in s]):.1e}")
        print(f"    time/step rollout {mean([r['rollout_seconds'] for r in s]):.2f} s, scoring {mean([r['score_seconds'] for r in s]):.2f} s, "
              f"updates {mean([r['update_seconds'] for r in s]):.2f} s, probe {mean([r['probe_seconds'] for r in s]):.2f} s | "
              f"generation {mean([r['gen_tokens_per_s'] for r in s]):.0f} tok/s")
        print(f"    memory peak rollout {max(r['rollout_peak_mib'] for r in s)} MiB, training {max(r['train_peak_mib'] for r in s)} MiB, "
              f"reserved {max(r['reserved_peak_mib'] for r in s)} MiB | GPU: {gpu_stats(f'lr_sweep2b_{lr}')}")
        print(f"    alerts (steps): {alerts or 'none'}")


def main(argv: list[str]) -> int:
    if not argv or argv[0] == "sweep":
        sweep(argv[1:] or ["1e-7", "3e-7", "1e-6"])
        return 0
    if argv[0] == "neutrality":
        return neutrality(argv[1])
    if argv[0] == "aa":
        return aa(argv[1], argv[2])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
