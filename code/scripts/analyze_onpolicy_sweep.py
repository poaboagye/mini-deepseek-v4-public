"""On-policy learning-rate sweep (Day-1 plan item 9): measures, the selection rule and predictions S1-S4, exactly as
written in the lab notebook's "Plan: on-policy learning-rate sweep" (approved 2026-11-24) before any run.

Runs: logs/minimind_gspo_onpolicy_sweep_<lr>_s<seed>.jsonl, written by scripts/onpolicy_sweep.sh (Run 2's
configuration with --engine ours at temperature 1, no truncation, 60 steps, evaluation off).

Measures per run (training-time only):
  K  the 10-step mean of the first-mini-batch KL to the reference, maximum over the run
  C  the clipped-token fraction on later mini-batches (k >= 1): per step the mean over its later mini-batches, then
     the mean over the steps that have at least two mini-batches
  L  the 10-step mean of the median answer length, minimum over the run
  A  steps with a non-finite loss or a gradient-norm spike above 10x (alerts)
Rule:
  too fast    K > 0.1, or C > 0.30, or L < 20 tokens, or A > 0
  choose      the highest rate that is not too fast
  edge        if the highest rate tested is not too fast, run the next one up (1e-6 -> 3e-6 -> 1e-5), seed 0
  close call  if the rate about to be chosen is within 25% of a limit (K > 0.075, C > 0.225, L < 25), it needs a
              second run with seed 1 that is not too fast; otherwise the next lower rate is considered, the same way
  stop        if no rate passes; if any run has 10 or more steps with the sampler-learner mismatch alert (step-2
              rule E4); or if a run did not complete its 60 steps
Predictions: S1 1e-6 is too fast through C > 0.30; S2 the rule picks 3e-7; S3 at 1e-6, L < 20 within the 60 steps;
  S4 no step of any run has the sampler-learner mismatch alert.

Usage (from MyModel/code; python3 is enough):
  python3 scripts/analyze_onpolicy_sweep.py            report, decision and predictions
  python3 scripts/analyze_onpolicy_sweep.py --decide   last line: "DECISION RUN <lr> <seed>", "DECISION CHOSEN <lr>"
                                                        or "DECISION STOP <reason>" (read by onpolicy_sweep.sh)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from rl.stats import rolling_mean  # noqa: E402

LOGS = CODE.parent / "logs"
STEPS, WINDOW = 60, 10
K_LIMIT, C_LIMIT, L_LIMIT = 0.1, 0.30, 20.0
# "Within 25% of a limit", as the plan states the thresholds (written out: 0.75 * 0.30 is 0.22499999999999998 in
# floating point, which would count a C of exactly 0.225 as near).
K_NEAR, C_NEAR, L_NEAR = 0.075, 0.225, 25.0
EXTEND = {"1e-6": "3e-6", "3e-6": "1e-5"}             # the edge rule's next rate up
BASE_RATES = ("1e-7", "3e-7", "1e-6")
CRASH_ALERTS = ("nonfinite_loss", "grad_norm_spike_10x")
MISMATCH_ALERT = "sampler_learner_seq_outside_clip_window_above_1pct"
MISMATCH_STOP_STEPS = 10


def tag(lr: str, seed: int) -> str:
    return f"onpolicy_sweep_{lr}_s{seed}"


def load(lr: str, seed: int, logs: Path = LOGS) -> list[dict] | None:
    path = logs / f"minimind_gspo_{tag(lr, seed)}.jsonl"
    if not path.exists():
        return None
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def measures(rows: list[dict]) -> dict:
    """K, C, L, A and the reported quantities for one run's log lines."""
    header = rows[0] if rows and rows[0].get("run_header") else {}
    steps = [r for r in rows if "step" in r and "eval_step" not in r and "gate" not in r]
    kl_roll = [k for k in rolling_mean([r["first_minibatch_kl"] for r in steps], WINDOW) if k is not None]
    len_roll = [v for v in rolling_mean([r["response_len_median"] for r in steps], WINDOW) if v is not None]
    later = []
    for r in steps:
        mbs = [mb["clipped_token_fraction"] for mb in (r.get("minibatches") or []) if mb["k"] >= 1]
        if mbs:
            later.append(sum(mbs) / len(mbs))
    alerts = lambda name: sum(name in r["alerts"] for r in steps)
    probe = {p["probe_updates"]: p["probe_k3_mean"] for p in rows if "probe_updates" in p}
    first, last = steps[:20], steps[-20:]
    mean = lambda vals: sum(vals) / len(vals) if vals else None
    sl = [r["sampler_learner"]["tok_abs_mean"] for r in steps if r.get("sampler_learner")]
    return {
        "steps": len(steps), "complete": len(steps) == STEPS, "updates": sum(r["updates"] for r in steps),
        "K": max(kl_roll) if kl_roll else None, "C": mean(later), "C_steps": len(later),
        "L": min(len_roll) if len_roll else None,
        "A": sum(any(a in r["alerts"] for a in CRASH_ALERTS) for r in steps),
        "mismatch_alert_steps": alerts(MISMATCH_ALERT),
        "suspended_seconds": sum(r.get("suspended_seconds") or 0.0 for r in steps),
        "solve_first20": mean([r["solve_rate"] for r in first]), "solve_last20": mean([r["solve_rate"] for r in last]),
        "reward_first20": mean([r["reward_mean"] for r in first]), "reward_last20": mean([r["reward_mean"] for r in last]),
        "probe_k3": {u: probe.get(u) for u in (10, 20, 40)},
        "sampler_learner_abs_mean_max": max(sl) if sl else None,
        "median_len_first_last": (steps[0]["response_len_median"], steps[-1]["response_len_median"]) if steps else None,
        "minutes": sum(r["seconds"] for r in steps) / 60 if steps else None,
        "reserved_peak_mib": max((r.get("reserved_peak_mib") or 0) for r in steps) if steps else None,
        "engine": header.get("engine"), "train_sampling": header.get("train_sampling"),
        "git_dirty": header.get("git_dirty"), "seed": (header.get("args") or {}).get("seed"),
        "lr": (header.get("args") or {}).get("learning_rate"),
    }


def too_fast(m: dict) -> bool:
    return (m["K"] is not None and m["K"] > K_LIMIT) or (m["C"] is not None and m["C"] > C_LIMIT) \
        or (m["L"] is not None and m["L"] < L_LIMIT) or m["A"] > 0


def near_limit(m: dict) -> bool:
    return (m["K"] is not None and m["K"] > K_NEAR) or (m["C"] is not None and m["C"] > C_NEAR) \
        or (m["L"] is not None and m["L"] < L_NEAR)


def decide(results: dict[tuple[str, int], dict]) -> tuple:
    """The rule. results maps (rate, seed) to measures; returns ("RUN", rate, seed), ("CHOSEN", rate) or
    ("STOP", reason)."""
    for (lr, seed), m in results.items():
        if not m["complete"]:
            return ("STOP", f"run {tag(lr, seed)} has {m['steps']} of {STEPS} steps")
        if m["mismatch_alert_steps"] >= MISMATCH_STOP_STEPS:
            return ("STOP", f"sampler-learner mismatch alert in {m['mismatch_alert_steps']} steps of {tag(lr, seed)} "
                            "(step-2 rule E4)")
    for lr in BASE_RATES:
        if (lr, 0) not in results:
            return ("RUN", lr, 0)
    tested = sorted((lr for lr, seed in results if seed == 0), key=float)
    passing = [lr for lr in tested if not too_fast(results[(lr, 0)])]
    if not passing:
        return ("STOP", "no rate passes")
    top = tested[-1]
    if passing[-1] == top and top in EXTEND:
        return ("RUN", EXTEND[top], 0)
    for lr in reversed(passing):
        if not near_limit(results[(lr, 0)]):
            return ("CHOSEN", lr)
        if (lr, 1) not in results:
            return ("RUN", lr, 1)
        if not too_fast(results[(lr, 1)]):
            return ("CHOSEN", lr)
    return ("STOP", "no rate passes with both seeds")


def collect(logs: Path = LOGS) -> dict[tuple[str, int], dict]:
    results = {}
    for lr in ("1e-7", "3e-7", "1e-6", "3e-6", "1e-5"):
        for seed in (0, 1):
            rows = load(lr, seed, logs)
            if rows is not None:
                results[(lr, seed)] = measures(rows)
    return results


def predictions(results: dict, decision: tuple) -> dict[str, bool | None]:
    m6 = results.get(("1e-6", 0))
    return {
        "S1": None if m6 is None else bool(too_fast(m6) and m6["C"] is not None and m6["C"] > C_LIMIT),
        "S2": decision[0] == "CHOSEN" and decision[1] == "3e-7",
        "S3": None if m6 is None or m6["L"] is None else bool(m6["L"] < L_LIMIT),
        "S4": all(m["mismatch_alert_steps"] == 0 for m in results.values()),
    }


def fmt(x, spec=".4f"):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--decide", action="store_true", help="print only the decision line")
    args = p.parse_args(argv)
    results = collect()
    decision = decide(results)
    if args.decide:
        print("DECISION " + " ".join(str(x) for x in decision))
        return 0
    print("On-policy learning-rate sweep (rule and predictions fixed in the notebook before the runs)")
    print(f"limits: K > {K_LIMIT}, C > {C_LIMIT}, L < {L_LIMIT:.0f} or any crash alert = too fast; near a limit: "
          f"K > {K_NEAR}, C > {C_NEAR}, L < {L_NEAR:.0f}")
    for (lr, seed), m in sorted(results.items(), key=lambda kv: (float(kv[0][0]), kv[0][1])):
        verdict = "TOO FAST" if too_fast(m) else ("near a limit" if near_limit(m) else "passes")
        print(f"\n  {lr} seed {seed}: {verdict} | K {fmt(m['K'])} | C {fmt(m['C'], '.3f')} ({m['C_steps']} steps) | "
              f"L {fmt(m['L'], '.1f')} | A {m['A']} | steps {m['steps']}, updates {m['updates']}")
        print(f"    reported: solve {fmt(m['solve_first20'], '.3f')} -> {fmt(m['solve_last20'], '.3f')}, reward "
              f"{fmt(m['reward_first20'], '.3f')} -> {fmt(m['reward_last20'], '.3f')}, probe K3 at 10/20/40 updates "
              f"{' / '.join(fmt(v, '.2e') for v in m['probe_k3'].values())}, median length first/last "
              f"{m['median_len_first_last']}, sampler-learner |d| max {fmt(m['sampler_learner_abs_mean_max'], '.2e')}, "
              f"mismatch alerts {m['mismatch_alert_steps']}, suspended {m['suspended_seconds']:.1f} s, "
              f"{fmt(m['minutes'], '.1f')} min, reserved peak {m['reserved_peak_mib']} MiB, engine {m['engine']} "
              f"{m['train_sampling']}, git_dirty {m['git_dirty']}")
    print(f"\nDecision: {' '.join(str(x) for x in decision)}")
    for name, held in predictions(results, decision).items():
        print(f"  {name}: {'n/a' if held is None else ('HELD' if held else 'DID NOT HOLD')}")
    out = {"decision": list(decision), "predictions": predictions(results, decision),
           "runs": {f"{lr}_s{seed}": m for (lr, seed), m in results.items()}}
    (LOGS / "onpolicy_sweep_analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
