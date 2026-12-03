"""GSPO's learning test (rehearsal, 2026-11-26): did a GSPO run raise a reward the model can earn, against a control
run with no learning signal?

Why: in the rehearsal the shrunk model solves nothing, so every group of 8 answers is all-wrong, and the correctness
filter (--grpo-filter-groups-by-correctness) gives such groups advantage 0. No update carried a signal, so the loop
from a nonzero advantage to a higher reward was never tested. With the filter off (gspo.sh's
GSPO_FILTER_BY_CORRECTNESS=0), the length penalty and the format bonus are a signal even this model can learn. The
control is the same run with the filter on: its advantages are 0, so any change there is noise (or weight decay).

Reads each run's rollouts.jsonl (one row per answer: step, group, reward, tokens, correct; code/rl/megatron_agent.py)
and, when present, seq_stats/rank0.jsonl (the trainer's per-answer KL to the reference, by iteration). Per GSPO step:
the mean reward, the share of answers past the length penalty's end (max_tokens: reward -1 there), the share with the
format bonus, the mean length. Then the first K steps against the last K. Answers in one group share a prompt, so the
standard errors are over group means, not answers. The verdict compares the test's change with the control's: learned
if the reward rose more than the control's by over 2 standard errors.

Usage: python -I learning_check.py --test RUN_DIR --control RUN_DIR [--k 4] [--json OUT]
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from rl.rewards import RewardConfig, overlong_penalty  # noqa: E402

METRICS = ("reward", "overlong", "format", "tokens")
DIRECTION = {"reward": 1, "overlong": -1, "format": 1, "tokens": -1}  # where the reward pushes each one


def load_steps(run_dir: Path, report: dict | None = None) -> dict[int, list[dict]]:
    """The complete steps' rows. A run stopped by --exit-interval can leave its last line cut off and the step it was
    writing short (the rehearsal's control run did: "Unterminated string"), so lines that do not parse are skipped,
    and so are steps with fewer answers than the full steps; both are counted in report."""
    steps: dict[int, list[dict]] = {}
    bad = 0
    for line in (run_dir / "rollouts.jsonl").read_text(encoding="utf-8", errors="replace").split("\n"):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            steps.setdefault(int(row["step"]), []).append(row)
    full = max((len(rows) for rows in steps.values()), default=0)
    short = {s: len(rows) for s, rows in steps.items() if len(rows) < full}
    if report is not None:
        report.update(unparsed_lines=bad, short_steps_dropped=short)
    return dict(sorted((s, rows) for s, rows in steps.items() if s not in short))


def per_answer(row: dict, cfg: RewardConfig) -> dict:
    tokens = int(row["tokens"])
    penalty = overlong_penalty(tokens, cfg.max_tokens, cfg.cache_tokens)
    bonus = float(row["reward"]) - float(bool(row["correct"])) - penalty  # format_bonus or 0
    return {"reward": float(row["reward"]), "overlong": float(tokens > cfg.max_tokens),
            "format": float(bonus > cfg.format_bonus / 2), "tokens": float(tokens)}


def group_means(steps: dict[int, list[dict]], chosen: list[int], cfg: RewardConfig) -> dict[str, list[float]]:
    groups: dict[tuple, list[dict]] = {}
    for step in chosen:
        for row in steps[step]:
            groups.setdefault((step, row.get("group")), []).append(per_answer(row, cfg))
    return {m: [statistics.fmean(a[m] for a in answers) for answers in groups.values()] for m in METRICS}


def mean_se(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else float("nan")
    return mean, se


def summarize(steps: dict[int, list[dict]], k: int, cfg: RewardConfig) -> dict:
    order = list(steps)
    if len(order) < 2 * k:
        raise ValueError(f"need at least {2 * k} steps, found {len(order)}")
    per_step = []
    for step in order:
        answers = [per_answer(r, cfg) for r in steps[step]]
        per_step.append({"step": step, "answers": len(answers),
                         **{m: statistics.fmean(a[m] for a in answers) for m in METRICS}})
    first, last = group_means(steps, order[:k], cfg), group_means(steps, order[-k:], cfg)
    change = {}
    for m in METRICS:
        (f, fse), (l, lse) = mean_se(first[m]), mean_se(last[m])
        change[m] = {"first": f, "last": l, "change": l - f, "se": math.hypot(fse, lse)}
    return {"steps": len(order), "per_step": per_step, "change": change}


def kl_by_iteration(run_dir: Path) -> dict | None:
    path = run_dir / "seq_stats" / "rank0.jsonl"
    if not path.exists():
        return None
    by: dict[int, list[float]] = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if isinstance(row.get("kl"), (int, float)):
                by.setdefault(int(row["iteration"]), []).append(float(row["kl"]))
    if not by:
        return None
    its = sorted(by)
    return {"first_iteration": its[0], "kl_first": statistics.fmean(by[its[0]]),
            "last_iteration": its[-1], "kl_last": statistics.fmean(by[its[-1]])}


def verdict(test: dict, control: dict) -> dict:
    out = {}
    for m in METRICS:
        diff = test["change"][m]["change"] - control["change"][m]["change"]
        se = math.hypot(test["change"][m]["se"], control["change"][m]["se"])
        out[m] = {"test_minus_control": diff, "se": se, "z": diff / se if se else float("nan"),
                  "in_reward_direction": DIRECTION[m] * diff > 0}
    z = out["reward"]["z"]
    out["learned"] = bool(z > 2)
    out["summary"] = (f"learned: the reward rose by {out['reward']['test_minus_control']:+.4f} more than the control's "
                      f"(z = {z:.1f})" if out["learned"] else
                      f"no evidence of learning at 2 standard errors (reward, test minus control: "
                      f"{out['reward']['test_minus_control']:+.4f}, z = {z:.1f})")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4, help="steps at each end (default 4)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    cfg = RewardConfig()  # curriculum_env.yaml: max_tokens 1024, cache_tokens 256, format_bonus 0.1
    result = {}
    for name, run in (("test", args.test), ("control", args.control)):
        skipped: dict = {}
        steps = load_steps(run, skipped)
        result[name] = {"run": str(run), **summarize(steps, args.k, cfg), "kl": kl_by_iteration(run), **skipped}
    result["verdict"] = verdict(result["test"], result["control"])
    for name in ("test", "control"):
        c, kl = result[name]["change"], result[name]["kl"]
        print(f"{name}: {result[name]['steps']} steps; " + "; ".join(
            f"{m} {c[m]['first']:.4g} -> {c[m]['last']:.4g} ({c[m]['change']:+.4g} ± {c[m]['se']:.2g})" for m in METRICS)
              + (f"; KL {kl['kl_first']:.3g} -> {kl['kl_last']:.3g}" if kl else "")
              + (f"; skipped {result[name]['unparsed_lines']} cut-off lines and short steps "
                 f"{result[name]['short_steps_dropped']}" if result[name]["unparsed_lines"]
                 or result[name]["short_steps_dropped"] else ""))
    print(result["verdict"]["summary"])
    if args.json:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
