"""The control run's analysis (Ideas Backlog row 33; RUNBOOK part C, C9): two evaluations compared problem by problem,
and the training trend. Torch-free; runs with the system python3.

eval: two EVAL_RESULTS files (one JSON line per problem, from eval.sh or the in-run evaluations). For each test set in
both:
- avg@k, PocketRL's metric (each problem's share of correct samples, averaged over problems): the paired difference
  with its SE and t, a sign-flip permutation p (20,000 flips, seed 0) and a 95% bootstrap interval (10,000
  resamples, seed 0);
- greedy correctness: McNemar's exact test on the problems that changed;
- the greedy answers' median length in tokens.
A set evaluated without samples (the dev split: eval_samples 0) gets the greedy rows only. Megatron's in-run
evaluation appends one block of rows per evaluation to the same file, and the rows carry no update number, so a file
is split into evaluations where a problem repeats (one evaluation scores each problem once). --before-eval and
--after-eval pick one, counted from 1; the default, -1, is the last. When both evaluations hold the greedy texts, the
count of identical ones is reported too (a saved checkpoint against the run's own evaluation of it).

sets: each model's test sets gathered from several evaluations (the control run read MATH-500 in C6 and in the run,
and PocketRL's five other sets afterwards: control_eval5_env.yaml), compared set by set as in eval, then the
unweighted mean over the sets (PocketRL's six-set mean) and the mean pooled over every problem, each with its paired
difference and SE.

train: step_stats.jsonl (one line per update) in blocks of updates: the solve rate, the share of mixed groups and the
median answer length (each the mean of the updates' values). Then the first half of the updates against the second
(Welch t on the per-update solve rates), and the least-squares slope of the solve rate per update with its t.

Usage:
  python analyze_control.py eval BEFORE AFTER [--before-eval N] [--after-eval N] [--json OUT]
  python analyze_control.py sets --before FILE[@N] [--before ...] --after FILE[@N] [--after ...] [--sets a,b,...]
                                 [--json OUT]
  python analyze_control.py train STEP_STATS [--block 5] [--max-step N] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rl.stats import mcnemar_exact, ols_slope, paired_ci, sign_flip_p, welch_t  # noqa: E402

FLIPS, RESAMPLES, SEED = 20_000, 10_000, 0
SIX = ("math500", "aime24", "aime25", "amc23", "minerva_math", "olympiadbench")  # PocketRL's Table 3, in its order


def split_evaluations(rows: list[dict]) -> list[list[dict]]:
    """The file's evaluations in order: a new one starts where an (env, problem_id) repeats."""
    blocks: list[list[dict]] = []
    seen: set = set()
    for row in rows:
        key = (row["env"], row["problem_id"])
        if not blocks or key in seen:
            blocks.append([])
            seen = set()
        blocks[-1].append(row)
        seen.add(key)
    return blocks


def pick(blocks: list, which: int, name: str):
    """Evaluation number `which`, counted from 1 (negative: from the end)."""
    if which == 0 or abs(which) > len(blocks):
        raise ValueError(f"{name}: {len(blocks)} evaluation(s) in the file; asked for number {which}")
    return blocks[which - 1 if which > 0 else which]


def load_evaluation(path: Path, which: int = -1) -> dict[str, dict[str, dict]]:
    """{env: {problem_id: row}} for one evaluation in the file."""
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out: dict[str, dict[str, dict]] = {}
    for row in pick(split_evaluations(rows), which, str(path)):
        out.setdefault(row["env"], {})[row["problem_id"]] = row
    return out


def avg_at_k(row: dict) -> float | None:
    """The problem's share of correct samples; None when it was evaluated without samples."""
    samples = row["sample_correct"]
    return sum(map(bool, samples)) / len(samples) if samples else None


def compare_env(before: dict[str, dict], after: dict[str, dict]) -> dict:
    """One test set's paired comparison over the problems in both evaluations."""
    keys = sorted(set(before) & set(after))
    if not keys:
        raise ValueError("no problems in common")
    n = len(keys)
    report: dict = {"problems": n}
    a, b = [avg_at_k(before[k]) for k in keys], [avg_at_k(after[k]) for k in keys]
    if all(x is not None and y is not None for x, y in zip(a, b)):
        diffs = [y - x for x, y in zip(a, b)]
        ci = paired_ci(diffs, resamples=RESAMPLES, seed=SEED)
        se = ci["sd"] / math.sqrt(n)
        k = sorted({len(r[key]["sample_correct"]) for r in (before, after) for key in keys})
        report["avg_at_k"] = {"samples_per_problem": k, "before": sum(a) / n, "after": sum(b) / n,
                              "diff": ci["mean"], "se": se, "t": ci["mean"] / se if se else None,
                              "sign_flip_p": sign_flip_p(diffs, FLIPS, SEED),
                              "boot_lo": ci["boot_lo"], "boot_hi": ci["boot_hi"]}

        # Reach: is a problem solved at all? pass@k (any sample right), and "any of the k + 1 tries" (the samples or
        # the greedy answer), problem by problem: which problems the later model reaches that the earlier never did
        # in any try, and the reverse. Sharpening raises avg@k far more than reach.
        def tries(r: dict) -> bool:
            return bool(r["greedy_correct"]) or any(map(bool, r["sample_correct"]))

        rb, ra = [tries(before[k]) for k in keys], [tries(after[k]) for k in keys]
        report["reach"] = {
            "pass_at_k_before": sum(any(map(bool, before[k]["sample_correct"])) for k in keys) / n,
            "pass_at_k_after": sum(any(map(bool, after[k]["sample_correct"])) for k in keys) / n,
            "any_try_before": sum(rb) / n, "any_try_after": sum(ra) / n,
            "newly_reached": sum(y and not x for x, y in zip(rb, ra)),
            "no_longer_reached": sum(x and not y for x, y in zip(rb, ra)),
            "all_samples_right_before": sum(all(map(bool, before[k]["sample_correct"])) for k in keys),
            "all_samples_right_after": sum(all(map(bool, after[k]["sample_correct"])) for k in keys)}
    elif any(x is not None or y is not None for x, y in zip(a, b)):
        raise ValueError("some problems have samples and some do not; expected all or none in both evaluations")
    ga = [bool(before[k]["greedy_correct"]) for k in keys]
    gb = [bool(after[k]["greedy_correct"]) for k in keys]
    up = sum(not x and y for x, y in zip(ga, gb))
    down = sum(x and not y for x, y in zip(ga, gb))
    report["greedy"] = {"before": sum(ga) / n, "after": sum(gb) / n, "wrong_to_right": up, "right_to_wrong": down,
                        "mcnemar_p": mcnemar_exact(up, down)}
    if all("greedy_response" in before[k] and "greedy_response" in after[k] for k in keys):
        # the same model evaluated twice (e.g. the saved checkpoint against the run's own evaluation) gives mostly
        # identical greedy texts; batch-dependent bf16 rounding can still flip a near-tie token
        report["greedy"]["same_text"] = sum(before[k]["greedy_response"] == after[k]["greedy_response"] for k in keys)
    report["greedy_tokens_median"] = {"before": statistics.median(before[k]["greedy_tokens"] for k in keys),
                                      "after": statistics.median(after[k]["greedy_tokens"] for k in keys)}
    return report


def compare(before: dict[str, dict], after: dict[str, dict]) -> dict[str, dict]:
    """compare_env for every test set in both evaluations."""
    envs = sorted(set(before) & set(after))
    if not envs:
        raise ValueError("no test set in both evaluations")
    return {env: compare_env(before[env], after[env]) for env in envs}


def parse_source(text: str) -> tuple[Path, int]:
    """FILE or FILE@N: evaluation N of a results file (from 1; negative from the end; the default, -1, the last)."""
    path, sep, number = text.rpartition("@")
    if sep and number.lstrip("-").isdigit():
        return Path(path), int(number)
    return Path(text), -1


def merge_sets(sources: list[tuple[Path, int]], sets: list[str]) -> dict[str, dict[str, dict]]:
    """The named test sets gathered from several evaluations of one model; each must come from exactly one of them
    (other sets in the files, such as the dev split, are left out)."""
    out: dict[str, dict[str, dict]] = {}
    for path, which in sources:
        evaluation = load_evaluation(path, which)
        for env in sets:
            if env in evaluation:
                if env in out:
                    raise ValueError(f"{env} is in more than one source")
                out[env] = evaluation[env]
    missing = [env for env in sets if env not in out]
    if missing:
        raise ValueError(f"no source has {', '.join(missing)}")
    return out


def set_means(report: dict[str, dict]) -> dict:
    """Over the compared sets: the unweighted mean of their avg@k (PocketRL's six-set mean) and the mean pooled over
    every problem, each with its paired difference. The sets are independent samples, so the SE of a weighted mean
    of their differences is sqrt(sum of (weight x SE)^2)."""
    sets = list(report)
    if not sets or not all("avg_at_k" in report[s] for s in sets):
        raise ValueError("every set needs samples")
    n = sum(report[s]["problems"] for s in sets)
    out: dict = {"sets": sets, "problems": n}
    for name, weights in (("unweighted", {s: 1 / len(sets) for s in sets}),
                          ("pooled", {s: report[s]["problems"] / n for s in sets})):
        before = sum(weights[s] * report[s]["avg_at_k"]["before"] for s in sets)
        after = sum(weights[s] * report[s]["avg_at_k"]["after"] for s in sets)
        se = math.sqrt(sum((weights[s] * report[s]["avg_at_k"]["se"]) ** 2 for s in sets))
        out[name] = {"before": before, "after": after, "diff": after - before, "se": se,
                     "t": (after - before) / se if se else None}
    return out


def training_trend(rows: list[dict], block: int = 5, max_step: int | None = None) -> dict:
    """Blocks of updates, the two halves compared, and the solve rate's slope per update."""
    rows = sorted((r for r in rows if max_step is None or r["step"] <= max_step), key=lambda r: r["step"])
    steps = [r["step"] for r in rows]
    if len(rows) < 4:
        raise ValueError("need at least four updates")
    if len(set(steps)) != len(steps):
        raise ValueError("an update appears more than once (a resumed run?)")

    def mean(key: str, chunk: list[dict]) -> float:
        return sum(r[key] for r in chunk) / len(chunk)

    blocks = [{"first": c[0]["step"], "last": c[-1]["step"], "solve_rate": mean("solve_rate", c),
               "mixed_group_share": mean("mixed_group_share", c), "length_p50": mean("length_p50", c)}
              for c in (rows[i:i + block] for i in range(0, len(rows), block))]
    half = len(rows) // 2
    solve = [r["solve_rate"] for r in rows]
    halves = {"first": [steps[0], steps[half - 1]], "second": [steps[half], steps[-1]],
              "first_solve_rate": sum(solve[:half]) / half, "second_solve_rate": sum(solve[half:]) / (len(rows) - half),
              **welch_t(solve[:half], solve[half:])}
    return {"updates": len(rows), "blocks": blocks, "halves": halves, "slope": ols_slope([float(s) for s in steps], solve)}


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def print_eval(report: dict[str, dict]) -> None:
    for env, r in report.items():
        print(f"{env}: {r['problems']} paired problems")
        if "avg_at_k" in r:
            s = r["avg_at_k"]
            t = "n/a" if s["t"] is None else f"{s['t']:.1f}"
            print(f"  avg@{'/'.join(map(str, s['samples_per_problem']))}  {_pct(s['before'])} -> {_pct(s['after'])}: "
                  f"{100 * s['diff']:+.2f} points (SE {100 * s['se']:.2f}, t {t}; sign-flip p {s['sign_flip_p']:.5f}; "
                  f"95% bootstrap [{100 * s['boot_lo']:+.2f}, {100 * s['boot_hi']:+.2f}])")
            h = r["reach"]
            print(f"  reach   pass@k {_pct(h['pass_at_k_before'])} -> {_pct(h['pass_at_k_after'])}; any try "
                  f"{_pct(h['any_try_before'])} -> {_pct(h['any_try_after'])}: {h['newly_reached']} newly reached, "
                  f"{h['no_longer_reached']} no longer; all samples right {h['all_samples_right_before']} -> "
                  f"{h['all_samples_right_after']}")
        g = r["greedy"]
        same = f"; identical greedy texts {g['same_text']} of {r['problems']}" if "same_text" in g else ""
        print(f"  greedy  {_pct(g['before'])} -> {_pct(g['after'])}: {g['wrong_to_right']} wrong -> right, "
              f"{g['right_to_wrong']} right -> wrong (McNemar p {g['mcnemar_p']:.3g}){same}")
        m = r["greedy_tokens_median"]
        print(f"  greedy answer length, median tokens: {m['before']:g} -> {m['after']:g}")


def print_sets(report: dict) -> None:
    print_eval(report["per_set"])
    m = report["means"]
    for name, label in (("unweighted", f"mean of the {len(m['sets'])} sets (unweighted, PocketRL's)"),
                        ("pooled", f"pooled over {m['problems']} problems")):
        s = m[name]
        t = "n/a" if s["t"] is None else f"{s['t']:.1f}"
        print(f"{label}: {_pct(s['before'])} -> {_pct(s['after'])}: {100 * s['diff']:+.2f} points "
              f"(SE {100 * s['se']:.2f}, t {t})")


def print_train(report: dict) -> None:
    print(f"{report['updates']} updates")
    print("updates      solve   mixed groups   median length")
    for b in report["blocks"]:
        print(f"{b['first']:>3}-{b['last']:<3}   {_pct(b['solve_rate']):>8}   {_pct(b['mixed_group_share']):>12}   "
              f"{b['length_p50']:>13.0f}")
    h, s = report["halves"], report["slope"]
    print(f"halves: updates {h['first'][0]}-{h['first'][1]} {_pct(h['first_solve_rate'])}, "
          f"{h['second'][0]}-{h['second'][1]} {_pct(h['second_solve_rate'])} (Welch t {h['t']:.2f}, df {h['df']:.1f})")
    print(f"slope: {100 * s['slope']:+.3f} points per update (SE {100 * s['se']:.3f}, t {s['t']:.2f}, n {s['n']})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("eval", help="compare two evaluations problem by problem")
    e.add_argument("before", type=Path)
    e.add_argument("after", type=Path)
    e.add_argument("--before-eval", type=int, default=-1)
    e.add_argument("--after-eval", type=int, default=-1)
    e.add_argument("--json", type=Path)
    s = sub.add_parser("sets", help="the test sets of each model gathered from several evaluations, and their means")
    s.add_argument("--before", action="append", required=True, help="FILE or FILE@N; repeat for each source")
    s.add_argument("--after", action="append", required=True, help="FILE or FILE@N; repeat for each source")
    s.add_argument("--sets", default=",".join(SIX), help="comma-separated (default: PocketRL's six)")
    s.add_argument("--json", type=Path)
    t = sub.add_parser("train", help="the training trend from step_stats.jsonl")
    t.add_argument("step_stats", type=Path)
    t.add_argument("--block", type=int, default=5)
    t.add_argument("--max-step", type=int)
    t.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    if args.mode == "eval":
        report = compare(load_evaluation(args.before, args.before_eval), load_evaluation(args.after, args.after_eval))
        print_eval(report)
    elif args.mode == "sets":
        sets = [x for x in args.sets.split(",") if x]
        before = merge_sets([parse_source(x) for x in args.before], sets)
        after = merge_sets([parse_source(x) for x in args.after], sets)
        per_set = {env: compare_env(before[env], after[env]) for env in sets}
        report = {"per_set": per_set, "means": set_means(per_set)}
        print_sets(report)
    else:
        with args.step_stats.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        report = training_trend(rows, args.block, args.max_step)
        print_train(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
