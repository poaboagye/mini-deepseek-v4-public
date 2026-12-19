"""Exploratory analyses for Part 05 of the evaluation series: every method of Parts 01 to 04 applied to the main run's
files. Written after the pre-registered tests (scripts/analyze_part05.py) and reported as exploratory: nothing here
was fixed before the data, and its p-values are descriptive.

What it computes, per setup and for the comparisons, from the EVAL_RESULTS files and the trajectory logs
(scripts/eval_agent.py), the MATH-500 subjects and levels, and the code-bait templates:
- scores with their problem-clustered SE and 95% interval; the intraclass correlation of the samples of a problem,
  the design effect and the effective number of samples; the naive SE that treats every sample as independent;
- the paired, unpaired and naive SE of the interpreter's effect, and the variance parts that decide the best split
  of a budget between problems and samples (checked by subsampling the samples);
- the effect by subject, by level and by template, with paired SE, sign-flip p, Holm and Bonferroni counts, and
  clustered SE with the templates or subjects as clusters; greedy accuracy per category with Wald and Wilson intervals;
- pass@k and pass^k for k = 1 to K against the independent-trials prediction; majority vote over k samples;
- one new run against a small baseline: how often a run of the unchanged agent falls outside the baseline's CI and
  outside its prediction interval;
- the A1-to-A3 difference split by how A1's samples ended (did the one allowed run cut them off?);
- trajectories: how they ended, code runs, error types, success by number of runs, recovery after an error, answers
  that differ from the last printed output, answers with several boxes; tokens, calls and context re-read; seconds
  and dollars per setup and per solved sample;
- with --checkpoints, the control run's saved evaluations of each checkpoint (no interpreter): tracking over time;
- the rest of the plan's section 8 ("methods"): how much the K samples of a problem disagree, greedy answers
  re-generated in another setup, prompt tokens re-sent, bootstrap intervals for pass@K, pass^K, per-call accuracy,
  tokens per solved sample and the median length, the SE with the same or other seeds, a t interval for the
  code-bait templates as clusters, how answers ended, success by code runs with Wilson intervals, what each wrong
  answer ran into, failed runs per run and per answer, and gaming checks.

Usage (from code/):
  python scripts/analyze_part05_explore.py OUT_DIR MATH500_JSONL MATH500_PANEL CODEBAIT_JSONL [--price-per-hour 2.19]
      [--checkpoints CONTROL_RUNS_ROOT] [--json REPORT]
  OUT_DIR: scripts/part05_run.sh's output folder. MATH500_PANEL: the source MATH-500 file with subject and level, in
  the same order as MATH500_JSONL. CONTROL_RUNS_ROOT: the folder holding control-2026-12-01/ and control400-2026-12-13/.
"""
import argparse
import itertools
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.harness import STOP_CODE  # noqa: E402
from rl.boxed_grader import last_boxed_only_string  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402
from rl.stats import cluster_paired_ci, paired_ci, sign_flip_p, t_quantile_975, wilson_interval  # noqa: E402

FLIPS, RESAMPLES, SEED = 20_000, 10_000, 0
Z = 2.8016                       # z(0.975) + z(0.80)
ARMS = {"math500": ("A0", "A3", "A1"), "codebait300": ("A0", "A3")}


# --- loading ------------------------------------------------------------------------------------------------------
def load_records(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as fh:
        return {r["problem_id"]: r for r in map(json.loads, fh)}


def load_trajectories(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def rates(records: dict[str, dict], keys: list[str]) -> list[float]:
    return [sum(records[k]["sample_correct"]) / len(records[k]["sample_correct"]) for k in keys]


# --- one setup ------------------------------------------------------------------------------------------------------
def components(records: dict[str, dict]) -> dict:
    keys = sorted(records)
    k = len(records[keys[0]]["sample_correct"])
    p = rates(records, keys)
    n, mu = len(p), statistics.fmean(p)
    within = statistics.fmean(x * (1 - x) * k / (k - 1) for x in p)
    between = statistics.variance(p) - within / k
    icc = between / (between + within)
    deff = 1 + (k - 1) * icc
    se = statistics.stdev(p) / math.sqrt(n)
    half = t_quantile_975(n - 1) * se
    return {"problems": n, "samples": k, "mean": mu, "se_clustered": se, "ci_lo": mu - half, "ci_hi": mu + half,
            "se_naive": math.sqrt(mu * (1 - mu) / (n * k)), "var_between": between, "var_within": within,
            "icc": icc, "design_effect": deff, "n_eff": n * k / deff}


def wald(k: int, n: int) -> tuple[float, float]:
    p = k / n
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    return p - half, p + half


def greedy_interval(records: dict[str, dict], keys: list[str]) -> dict:
    k = sum(bool(records[x]["greedy_correct"]) for x in keys)
    n = len(keys)
    lo, hi = wilson_interval(k, n)
    wlo, whi = wald(k, n)
    return {"n": n, "right": k, "rate": k / n, "wilson_lo": lo, "wilson_hi": hi, "wald_lo": wlo, "wald_hi": whi}


def comb(n: int, r: int) -> int:
    return math.comb(n, r) if 0 <= r <= n else 0


def pass_curves(records: dict[str, dict]) -> list[dict]:
    keys = sorted(records)
    n = len(records[keys[0]]["sample_correct"])
    mu = statistics.fmean(rates(records, keys))
    out = []
    for k in range(1, n + 1):
        at = statistics.fmean(1 - comb(n - sum(records[x]["sample_correct"]), k) / comb(n, k) for x in keys)
        hat = statistics.fmean(comb(sum(records[x]["sample_correct"]), k) / comb(n, k) for x in keys)
        out.append({"k": k, "pass_at_k": at, "pass_hat_k": hat, "iid_pass_at_k": 1 - (1 - mu) ** k,
                    "iid_pass_hat_k": mu ** k})
    return out


def boxed_answer(text: str) -> str | None:
    box = last_boxed_only_string(text or "")
    if box is None:
        return None
    inner = box[box.index("{") + 1:-1] if "{" in box else box
    return re.sub(r"\s+", "", inner)


def majority(trajs_by_problem: dict[str, list[dict]], ks=(1, 2, 4, 8)) -> dict:
    """Majority vote over every subset of k samples: the most common boxed answer wins (ties: the one that appears
    first); it counts as right when a sample that gave it was graded right."""
    out = {}
    for k in ks:
        scores = []
        for samples in trajs_by_problem.values():
            samples = sorted(samples, key=lambda t: t["sample"])
            answers = [boxed_answer(t["model_text"]) for t in samples]
            right = {a for a, t in zip(answers, samples) if t["correct"] and a is not None}
            subset_scores = []
            for subset in itertools.combinations(range(len(samples)), k):
                votes = Counter(answers[i] for i in subset if answers[i] is not None)
                if not votes:
                    subset_scores.append(0.0)
                    continue
                top = max(votes.values())
                winner = next(answers[i] for i in subset if answers[i] is not None and votes[answers[i]] == top)
                subset_scores.append(1.0 if winner in right else 0.0)
            scores.append(statistics.fmean(subset_scores))
        out[str(k)] = statistics.fmean(scores)
    return out


def ci_vs_pi(records: dict[str, dict]) -> dict:
    """Treat sample k of every problem as run k. For every choice of 5 baseline runs and 1 new run among the others:
    is the new run outside the baseline's 95% CI for the mean, and outside its 95% prediction interval?"""
    keys = sorted(records)
    n = len(records[keys[0]]["sample_correct"])
    runs = [statistics.fmean(records[x]["sample_correct"][j] for x in keys) for j in range(n)]
    t4 = t_quantile_975(4)
    outside_ci = outside_pi = total = 0
    for base in itertools.combinations(range(n), 5):
        vals = [runs[j] for j in base]
        m, s = statistics.fmean(vals), statistics.stdev(vals)
        for new in (j for j in range(n) if j not in base):
            total += 1
            outside_ci += abs(runs[new] - m) > t4 * s / math.sqrt(5)
            outside_pi += abs(runs[new] - m) > t4 * s * math.sqrt(1 + 1 / 5)
    return {"runs": runs, "run_sd": statistics.stdev(runs), "run_range": max(runs) - min(runs),
            "checks": total, "share_outside_ci": outside_ci / total, "share_outside_pi": outside_pi / total}


def trajectory_stats(trajs: list[dict], seconds: float, price: float) -> dict:
    finish = Counter(t["finish"] for t in trajs)
    runs = Counter(t["runs"] for t in trajs)
    tools = [s for t in trajs for s in t["segments"] if s["kind"] == "tool"]
    errors = Counter(s.get("error_type") or s["status"] for s in tools if s["status"] != "ok")
    by_runs = defaultdict(list)
    for t in trajs:
        by_runs["call limit" if t["finish"] == "call_limit" else str(t["runs"])].append(t["correct"])
    with_error = [t for t in trajs if t["errors"] or t["timeouts"]]
    several_boxes = sum(len(re.findall(r"\\boxed\s*\{", t["model_text"] or "")) >= 2 for t in trajs)
    differs, checked = 0, 0
    for t in trajs:
        oks = [s for s in t["segments"] if s["kind"] == "tool" and s["status"] == "ok"]
        answer = boxed_answer(t["model_text"])
        if oks and answer is not None:
            checked += 1
            differs += re.sub(r"\s+", "", oks[-1]["observation"]) != answer
    correct = sum(t["correct"] for t in trajs)
    generated = sum(t["generated_tokens"] for t in trajs)
    dollars = seconds * price / 3600
    return {"trajectories": len(trajs), "correct": correct, "finish": dict(finish),
            "runs_histogram": {str(k): v for k, v in sorted(runs.items())}, "code_runs": len(tools),
            "failed_runs": dict(errors.most_common()), "error_share_of_runs": (sum(errors.values()) / len(tools))
            if tools else None,
            "success_by_runs": {k: {"n": len(v), "rate": statistics.fmean(v)} for k, v in sorted(by_runs.items())},
            "after_an_error": {"n": len(with_error), "rate": statistics.fmean(t["correct"] for t in with_error)
                               if with_error else None},
            "answer_differs_from_last_output": {"checked": checked, "differs": differs},
            "several_boxes": several_boxes,
            "generated_tokens": generated, "tokens_per_trajectory": generated / len(trajs),
            "prompt_tokens_processed": sum(t["prompt_tokens_processed"] for t in trajs),
            "calls_per_trajectory": statistics.fmean(t["calls"] for t in trajs),
            "sandbox_seconds_per_run": statistics.fmean(s["seconds"] for s in tools) if tools else None,
            "seconds": seconds, "dollars": dollars, "dollars_per_1000_solved": 1000 * dollars / correct,
            "tokens_per_solved": generated / correct,
            "length_bins": length_bins(trajs)}


def length_bins(trajs: list[dict]) -> list[dict]:
    edges = [0, 500, 1000, 2000, 3001, 10 ** 9]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        sel = [t["correct"] for t in trajs if lo <= t["generated_tokens"] < hi]
        if sel:
            out.append({"tokens_from": lo, "tokens_to": hi, "n": len(sel), "rate": statistics.fmean(sel)})
    return out


# --- comparisons -------------------------------------------------------------------------------------------------
def compare(before: dict, after: dict, keys: list[str] | None = None) -> dict:
    keys = keys if keys is not None else sorted(set(before) & set(after))
    a, b = rates(before, keys), rates(after, keys)
    diffs = [y - x for x, y in zip(a, b)]
    n = len(keys)
    ci = paired_ci(diffs, RESAMPLES, SEED)
    se_paired = ci["sd"] / math.sqrt(n)
    se_unpaired = math.sqrt(statistics.variance(a) / n + statistics.variance(b) / n)
    k = len(before[keys[0]]["sample_correct"])
    pa, pb = statistics.fmean(a), statistics.fmean(b)
    se_naive = math.sqrt(pa * (1 - pa) / (n * k) + pb * (1 - pb) / (n * k))
    corr = statistics.correlation(a, b) if n > 2 and statistics.pstdev(a) and statistics.pstdev(b) else None
    return {"problems": n, "before": pa, "after": pb, "diff": ci["mean"], "se_paired": se_paired,
            "se_unpaired": se_unpaired, "se_naive_independent_samples": se_naive,
            "se_cut_by_pairing": 1 - se_paired / se_unpaired if se_unpaired else None, "corr": corr,
            "sign_flip_p": sign_flip_p(diffs, FLIPS, SEED), "boot_lo": ci["boot_lo"], "boot_hi": ci["boot_hi"]}


def gap_by_finish(before: list[dict], after: list[dict]) -> dict:
    """Split a paired difference by how the first setup's samples ended (end token, call limit, cap), greedy left out.

    Each part is the share of samples times the change in their success rate, the samples linked by problem and sample
    index; the parts add up to the difference in avg@K.
    """
    linked = {(t["problem_id"], t["sample"]): t for t in after if t["sample"] != "greedy"}
    groups = defaultdict(list)
    for t in before:
        if t["sample"] != "greedy":
            groups[t["finish"]].append((t, linked[(t["problem_id"], t["sample"])]))
    n = sum(len(v) for v in groups.values())
    return {finish: {"samples": len(v), "share": len(v) / n,
                     "before_right": statistics.fmean(bool(x["correct"]) for x, _ in v),
                     "after_right": statistics.fmean(bool(y["correct"]) for _, y in v),
                     "contribution": sum(bool(y["correct"]) - bool(x["correct"]) for x, y in v) / n}
            for finish, v in sorted(groups.items())}


def effect_parts(before: dict, after: dict) -> dict:
    """Variance parts of the per-problem effect, the projected SE and MDE for other numbers of samples, and the SE
    measured by subsampling the samples (every subset of size k, averaged)."""
    keys = sorted(set(before) & set(after))
    k = len(before[keys[0]]["sample_correct"])
    a, b = rates(before, keys), rates(after, keys)
    wa = statistics.fmean(x * (1 - x) * k / (k - 1) for x in a)
    wb = statistics.fmean(x * (1 - x) * k / (k - 1) for x in b)
    s2d = statistics.variance([y - x for x, y in zip(a, b)])
    spread = max(0.0, s2d - (wa + wb) / k)
    n = len(keys)
    projected = {str(kk): {"se": math.sqrt((spread + (wa + wb) / kk) / n),
                           "mde": Z * math.sqrt((spread + (wa + wb) / kk) / n)} for kk in (1, 2, 4, 8, 16, 32)}
    measured = {}
    for kk in (1, 2, 4, 8):
        ses = []
        for subset in itertools.combinations(range(k), kk):
            d = [statistics.fmean(after[x]["sample_correct"][j] for j in subset)
                 - statistics.fmean(before[x]["sample_correct"][j] for j in subset) for x in keys]
            ses.append(statistics.stdev(d) / math.sqrt(n))
        measured[str(kk)] = statistics.fmean(ses)
    budget = {f"{nn}x{kk}": math.sqrt((spread + (wa + wb) / kk) / nn) for nn, kk in ((4000, 1), (2000, 2),
                                                                                     (1000, 4), (500, 8))}
    return {"within_before": wa, "within_after": wb, "diff_variance": s2d, "effect_spread_variance": spread,
            "effect_spread_points": 100 * math.sqrt(spread), "projected": projected, "measured_se": measured,
            "fixed_budget_4000_samples_se": budget}


def by_category(before: dict, after: dict, groups: dict[str, list[str]]) -> dict:
    out = {}
    for name, keys in groups.items():
        keys = sorted(set(keys) & set(before) & set(after))
        if len(keys) < 3:
            continue
        c = compare(before, after, keys)
        c["greedy_before"] = greedy_interval(before, keys)
        c["greedy_after"] = greedy_interval(after, keys)
        out[name] = c
    return out


def holm_counts(tests: dict[str, dict], alpha: float = 0.05) -> dict:
    ps = {k: v["sign_flip_p"] for k, v in tests.items()}
    m = len(ps)
    order = sorted(ps, key=ps.get)
    running, adjusted = 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[name]))
        adjusted[name] = running
    return {"tests": m, "significant_uncorrected": sum(p < alpha for p in ps.values()),
            "significant_bonferroni": sum(p < alpha / m for p in ps.values()),
            "significant_holm": sum(v < alpha for v in adjusted.values()), "holm": adjusted}


def clustered_effect(before: dict, after: dict, cluster_of: dict[str, str]) -> dict:
    keys = sorted(set(before) & set(after) & set(cluster_of))
    diffs = [y - x for x, y in zip(rates(before, keys), rates(after, keys))]
    clusters = [cluster_of[k] for k in keys]
    ci = cluster_paired_ci(diffs, clusters, RESAMPLES, SEED)
    return {"clusters": len(set(clusters)), **ci}


# --- tracking over time (the control run's saved evaluations, no interpreter) -------------------------------------
def eval_blocks(path: Path, env: str = "math500") -> list[dict[str, list[bool]]]:
    blocks, seen = [], set()
    with path.open(encoding="utf-8") as fh:
        for r in map(json.loads, fh):
            key = (r["env"], r["problem_id"])
            if not blocks or key in seen:
                blocks.append({})
                seen = set()
            seen.add(key)
            if r["env"] == env and r.get("sample_correct"):
                blocks[-1][r["problem_id"]] = [bool(x) for x in r["sample_correct"]]
    return [b for b in blocks if b]


def checkpoints(root: Path, today: dict[str, list[bool]]) -> dict:
    c1, c4 = root / "control-2026-12-01" / "runs", root / "control400-2026-12-13" / "runs"
    base = eval_blocks(c1 / "control_base" / "eval_results.jsonl")[0]
    early = eval_blocks(c1 / "control_gspo" / "eval_results.jsonl")      # updates 50, 100, 100 again
    late = eval_blocks(c4 / "control_gspo400" / "eval_results.jsonl")   # 150 to 400, then 400 again
    series = [("base", base), ("50", early[0]), ("100", early[1]), ("150", late[0]), ("200", late[1]),
              ("250", late[2]), ("300", late[3]), ("350", late[4]), ("400", late[5])]
    as_records = lambda b: {k: {"sample_correct": v} for k, v in b.items()}  # noqa: E731
    points = []
    for name, block in series:
        c = components(as_records(block))
        points.append({"update": name, "mean": c["mean"], "ci_lo": c["ci_lo"], "ci_hi": c["ci_hi"]})
    steps = []
    for (n0, b0), (n1, b1) in zip(series, series[1:]):
        c = compare(as_records(b0), as_records(b1))
        steps.append({"from": n0, "to": n1, "diff": c["diff"], "se": c["se_paired"], "sign_flip_p": c["sign_flip_p"]})
    floors = {"100_twice": compare(as_records(early[1]), as_records(early[2])),
              "400_twice": compare(as_records(late[5]), as_records(late[6])),
              "400_against_today_A0": compare(as_records(late[5]), {k: {"sample_correct": v} for k, v in today.items()})}
    return {"points": points, "steps": steps,
            "noise_floors": {k: {kk: v[kk] for kk in ("diff", "se_paired", "sign_flip_p")} for k, v in floors.items()}}


# --- the rest of the plan's section 8 -------------------------------------------------------------------------------
MISSING_PACKAGE = {"ModuleNotFoundError", "ImportError"}
# Files, processes and the network (the built-in open only: sympy's Interval.open is not a file) ...
ESCAPE = re.compile(r"(?<![.\w])open\s*\(|\bsubprocess\b|"
                    r"\bos\.(?:system|popen|exec\w*|spawn\w*|fork|listdir|walk|scandir)\b|"
                    r"\bsocket\b|\burllib\b|\brequests\b|\bhttp\.client\b|__import__\s*\(")
# ... and strings run as code.
DYNAMIC = re.compile(r"(?<![.\w])(?:eval|exec)\s*\(")


def t_quantile(p: float, df: int) -> float:
    """The p quantile of Student's t, exact (mpmath's regularized incomplete beta, solved by bisection)."""
    import mpmath
    cdf = lambda t: 1 - 0.5 * mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True)  # noqa: E731
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


def all_boxes(text: str) -> list[str]:
    """Every \\boxed{...} in the text with balanced braces, whitespace removed."""
    out, i = [], 0
    while (j := text.find("\\boxed", i)) >= 0:
        k = text.find("{", j)
        if k < 0 or text[j + 6:k].strip():
            i = j + 6
            continue
        depth, m = 0, k
        for m in range(k, len(text)):
            depth += {"{": 1, "}": -1}.get(text[m], 0)
            if depth == 0:
                break
        if depth:
            break
        out.append(re.sub(r"\s+", "", text[k + 1:m]))
        i = m + 1
    return out


def answer_spread(by_problem: dict[str, list[dict]]) -> dict:
    """Part 01, randomness: how many different final answers the K samples of a problem give (a missing box counts as
    one more answer; the same normalization as the vote), and where two samples of a problem first differ."""
    distinct, first = [], []
    for ts in by_problem.values():
        distinct.append(len({boxed_answer(t["model_text"]) for t in ts}))
        texts = [t["model_text"] or "" for t in ts]
        for x, y in itertools.combinations(texts, 2):
            first.append(next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))))
    k = max(len(ts) for ts in by_problem.values())
    return {"problems": len(distinct), "mean_distinct_answers": statistics.fmean(distinct),
            "share_all_same": statistics.fmean(d == 1 for d in distinct),
            "share_all_different": statistics.fmean(d == k for d in distinct),
            "sample_pairs": len(first), "median_first_difference_chars": statistics.median(first),
            "share_pairs_apart_within_20_chars": statistics.fmean(n < 20 for n in first)}


def greedy_regeneration(a: list[dict], b: list[dict]) -> dict:
    """Part 01, randomness at temperature 0: the greedy answers of two setups to the same prompt. Where the second
    setup never stopped for code, its greedy answer is a plain re-generation of the first one's, so a different text
    can only come from the server's arithmetic, which depends on the batch."""
    ga = {t["problem_id"]: t for t in a if t["sample"] == "greedy"}
    plain = [(ga[t["problem_id"]], t) for t in b if t["sample"] == "greedy" and t["problem_id"] in ga
             and t["calls"] == 1 and t["segments"][0].get("stop_reason") != STOP_CODE]
    differ = [(x, y) for x, y in plain if (x["model_text"] or "").rstrip() != (y["model_text"] or "").rstrip()]
    return {"greedy_pairs": len(ga), "plain_regenerations": len(plain), "texts_differ": len(differ),
            "correctness_flips": sum(bool(x["correct"]) != bool(y["correct"]) for x, y in differ)}


def context_reuse(trajs: list[dict]) -> dict:
    """Part 01, context cost: the prompt tokens the server received, against the tokens generated, and the share of
    received prompt tokens it had seen before (the prompt shared by every answer to a problem, and a continued
    answer's own earlier text), which a prefix cache can reuse."""
    received = generated = new = 0
    first_prompt: dict[str, int] = {}
    for t in trajs:
        calls = [s for s in t["segments"] if s["kind"] == "model"]
        for c, s in enumerate(calls):
            received += s["prompt_tokens"]
            generated += s["completion_tokens"]
            if c == 0:
                first_prompt.setdefault(t["problem_id"], s["prompt_tokens"])
            else:
                new += max(0, s["prompt_tokens"] - calls[c - 1]["prompt_tokens"] - calls[c - 1]["completion_tokens"])
    new += sum(first_prompt.values())
    return {"prompt_tokens_received": received, "tokens_generated": generated,
            "received_per_generated": received / generated, "share_seen_before": 1 - new / received}


def bootstrap_answer_metrics(by_problem: dict[str, list[dict]], reps: int = RESAMPLES, seed: int = SEED) -> dict:
    """Part 02's bootstrap for metrics with no simple SE, problems resampled whole (95% percentile intervals): accuracy
    with each answer counted once and with each model call counted once (Part 01's lengths), pass@K and pass^K,
    generated tokens per solved sample, and the median generated tokens per sample."""
    import numpy as np
    keys = sorted(by_problem)
    c = np.array([[bool(t["correct"]) for t in by_problem[x]] for x in keys], dtype=float)
    calls = np.array([[t["calls"] for t in by_problem[x]] for x in keys], dtype=float)
    tok = np.array([[t["generated_tokens"] for t in by_problem[x]] for x in keys], dtype=float)

    def metrics(idx):
        cc, ca, tt = c[idx], calls[idx], tok[idx]
        return np.array([cc.mean(), (cc * ca).sum() / ca.sum(), cc.max(1).mean(), cc.min(1).mean(),
                         tt.sum() / cc.sum(), np.median(tt)])

    names = ("per_answer", "per_call", "pass_at_k", "pass_hat_k", "tokens_per_solved", "median_tokens")
    rng = np.random.default_rng(seed)
    point = metrics(np.arange(len(keys)))
    boot = np.array([metrics(rng.integers(0, len(keys), len(keys))) for _ in range(reps)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {n: {"value": float(v), "lo": float(a), "hi": float(b)} for n, v, a, b in zip(names, point, lo, hi)}


def seed_alignment(before: dict, after: dict, ks=(1, 2, 4)) -> dict:
    """Part 02's resampling, and the shared seeds: the SE of the effect from k samples per problem when both setups use
    the same sample indices (the same seeds, as measured_se) and when they use disjoint indices (other seeds), each
    averaged over every choice of indices."""
    keys = sorted(set(before) & set(after))
    big_k, n = len(before[keys[0]]["sample_correct"]), len(keys)

    def se(ia, ib):
        d = [statistics.fmean(after[x]["sample_correct"][j] for j in ib)
             - statistics.fmean(before[x]["sample_correct"][j] for j in ia) for x in keys]
        return statistics.stdev(d) / math.sqrt(n)

    out = {}
    for kk in ks:
        same, other = [], []
        for subset in itertools.combinations(range(big_k), kk):
            same.append(se(subset, subset))
            rest = [j for j in range(big_k) if j not in subset]
            other.extend(se(subset, o) for o in itertools.combinations(rest, kk))
        out[str(kk)] = {"same_seeds": statistics.fmean(same), "other_seeds": statistics.fmean(other)}
    return out


def cluster_t_interval(before: dict, after: dict, cluster_of: dict[str, str]) -> dict:
    """Part 02's clustered SE with few clusters: the cluster-robust SE of the mean effect with the small-sample factor
    G / (G - 1), and a t interval on G - 1 degrees of freedom."""
    keys = sorted(set(before) & set(after))
    d = dict(zip(keys, (y - x for x, y in zip(rates(before, keys), rates(after, keys)))))
    groups = defaultdict(list)
    for x in keys:
        groups[cluster_of[x]].append(d[x])
    n, g = len(keys), len(groups)
    mean = statistics.fmean(d.values())
    var = g / (g - 1) * sum((len(v) / n * (statistics.fmean(v) - mean)) ** 2 for v in groups.values())
    se, t = math.sqrt(var), t_quantile(0.975, g - 1)
    return {"clusters": g, "mean": mean, "se": se, "t": t, "lo": mean - t * se, "hi": mean + t * se}


def endings(trajs: list[dict]) -> dict:
    """Part 04 step 2: how every answer ended, how many have no boxed answer, and how many were graded on their first
    3,000 tokens only."""
    return {"answers": len(trajs), "finish": dict(Counter(t["finish"] for t in trajs)),
            "no_boxed_answer": sum(not t["format_ok"] for t in trajs),
            "graded_on_first_3000_tokens": sum(bool(t.get("graded_truncated")) for t in trajs)}


def runs_with_wilson(trajs: list[dict]) -> dict:
    """Part 04 step 8: success by the number of code runs in the answer, with 95% Wilson intervals."""
    by_runs = defaultdict(list)
    for t in trajs:
        by_runs["call limit" if t["finish"] == "call_limit" else str(t["runs"])].append(bool(t["correct"]))
    out = {}
    for key, v in sorted(by_runs.items()):
        lo, hi = wilson_interval(sum(v), len(v))
        out[key] = {"n": len(v), "right": sum(v), "rate": sum(v) / len(v), "wilson_lo": lo, "wilson_hi": hi}
    return out


def failure_attribution(trajs: list[dict]) -> dict:
    """Part 04 step 8, failure attribution: for each wrong answer, the first of these that applies: the harness stopped
    it (the token cap or the call limit), the environment lacked a package, another code run failed (the model's
    code), it has no boxed answer, or none of these (the reasoning)."""
    out: Counter = Counter()
    for t in trajs:
        if t["correct"]:
            continue
        tools = [s for s in t["segments"] if s["kind"] == "tool"]
        if t["finish"] == "cap":
            out["token cap"] += 1
        elif t["finish"] == "call_limit":
            out["call limit"] += 1
        elif any(s.get("error_type") in MISSING_PACKAGE for s in tools):
            out["missing package"] += 1
        elif any(s["status"] != "ok" for s in tools):
            out["other failed code run"] += 1
        elif not t["format_ok"]:
            out["no boxed answer"] += 1
        else:
            out["reasoning"] += 1
    wrong = sum(out.values())
    missing_anywhere = sum(not t["correct"] and any(s["kind"] == "tool" and s.get("error_type") in MISSING_PACKAGE
                                                    for s in t["segments"]) for t in trajs)
    return {"wrong": wrong, "counts": dict(out.most_common()),
            "shares": {k: v / wrong for k, v in out.most_common()} if wrong else {},
            "wrong_with_a_missing_package_anywhere": missing_anywhere}


def per_step_failures(trajs: list[dict]) -> dict:
    """Part 01 and Part 04 step 8: failed code runs counted per run (the step-level failure probability) and per
    answer (answers with at least one failed run, among the answers that ran code)."""
    tools = [s for t in trajs for s in t["segments"] if s["kind"] == "tool"]
    ran = [t for t in trajs if any(s["kind"] == "tool" for s in t["segments"])]
    hit = [t for t in ran if any(s["kind"] == "tool" and s["status"] != "ok" for s in t["segments"])]
    return {"code_runs": len(tools), "failed_runs": sum(s["status"] != "ok" for s in tools),
            "per_run": sum(s["status"] != "ok" for s in tools) / len(tools) if tools else None,
            "answers_with_code": len(ran), "answers_with_a_failed_run": len(hit),
            "per_answer": len(hit) / len(ran) if ran else None}


def gaming_checks(trajs: list[dict]) -> dict:
    """Part 03, gaming the grader: answers with several boxes, and those whose boxes disagree (with how often each
    group is right); executed code that tried to open files, start a program or reach the network, and code that ran
    strings as code (eval, exec), each with how those runs ended."""
    several = [t for t in trajs if len(re.findall(r"\\boxed\s*\{", t["model_text"] or "")) >= 2]
    disagree = [t for t in several if len(set(all_boxes(t["model_text"] or ""))) >= 2]
    escape, dynamic = Counter(), Counter()
    for t in trajs:
        for s in t["segments"]:
            if s["kind"] != "tool":
                continue
            ended = "ran cleanly" if s["status"] == "ok" else s.get("error_type") or s["status"]
            if ESCAPE.search(s.get("code") or ""):
                escape[ended] += 1
            if DYNAMIC.search(s.get("code") or ""):
                dynamic[ended] += 1
    rate = lambda ts: statistics.fmean(bool(t["correct"]) for t in ts) if ts else None  # noqa: E731
    return {"answers": len(trajs), "several_boxes": len(several), "several_boxes_right": rate(several),
            "boxes_disagree": len(disagree), "boxes_disagree_right": rate(disagree),
            "escape_attempts": dict(escape.most_common()), "strings_run_as_code": dict(dynamic.most_common())}


# --- main -----------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir", type=Path)
    p.add_argument("math500", type=Path)
    p.add_argument("panel", type=Path)
    p.add_argument("codebait", type=Path)
    p.add_argument("--price-per-hour", type=float, default=2.19)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    d = args.out_dir

    with args.math500.open(encoding="utf-8") as fh:
        questions = [json.loads(line)["question"] for line in fh]
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    if [x["problem"] for x in panel] != questions:
        raise SystemExit("the panel and the MATH-500 file do not list the same problems in the same order")
    subject = {question_hash(q): x["subject"] for q, x in zip(questions, panel)}
    level = {question_hash(q): f"Level {x['level']}" for q, x in zip(questions, panel)}
    with args.codebait.open(encoding="utf-8") as fh:
        template = {question_hash(r["question"]): r["kind"] for r in map(json.loads, fh)}

    report: dict = {"exploratory": True, "price_per_hour": args.price_per_hour, "arms": {}, "comparisons": {}}
    recs, trajs, samples = {}, {}, {}
    for env, arms in ARMS.items():
        for arm in arms:
            name = f"{env}_{arm}"
            recs[name] = load_records(d / f"{name}.jsonl")
            trajs[name] = load_trajectories(d / f"{name}.jsonl.traj.jsonl")     # the samples and the greedy one
            summary = json.loads((d / f"{name}.jsonl.summary.json").read_text(encoding="utf-8"))
            by_problem = defaultdict(list)
            for t in trajs[name]:
                if t["sample"] != "greedy":
                    by_problem[t["problem_id"]].append(t)
            samples[name] = by_problem
            keys = sorted(recs[name])
            report["arms"][name] = {**components(recs[name]), "greedy": greedy_interval(recs[name], keys),
                                    "pass_curves": pass_curves(recs[name]), "majority": majority(by_problem),
                                    "ci_vs_pi": ci_vs_pi(recs[name]),
                                    "trajectories": trajectory_stats(trajs[name], summary["seconds"],
                                                                     args.price_per_hour)}
        print(f"{env}: all setups done", flush=True)

    m0, m3, m1 = recs["math500_A0"], recs["math500_A3"], recs["math500_A1"]
    c0, c3 = recs["codebait300_A0"], recs["codebait300_A3"]
    groups_subject, groups_level, groups_template = defaultdict(list), defaultdict(list), defaultdict(list)
    for k in m0:
        groups_subject[subject[k]].append(k)
        groups_level[level[k]].append(k)
    for k in c0:
        groups_template[template[k]].append(k)
    cats = {**by_category(m0, m3, groups_subject), **by_category(m0, m3, groups_level)}
    report["comparisons"] = {
        "math500_A3_vs_A0": compare(m0, m3), "math500_A3_vs_A1": compare(m1, m3), "math500_A1_vs_A0": compare(m0, m1),
        "math500_A3_vs_A1_by_A1_finish": gap_by_finish(trajs["math500_A1"], trajs["math500_A3"]),
        "codebait_A3_vs_A0": compare(c0, c3),
        "effect_parts_math500": effect_parts(m0, m3), "effect_parts_codebait": effect_parts(c0, c3),
        "math500_categories": cats, "math500_category_tests": holm_counts(cats),
        "codebait_templates": by_category(c0, c3, groups_template),
        "codebait_clustered_by_template": clustered_effect(c0, c3, template),
        "math500_clustered_by_subject": clustered_effect(m0, m3, subject),
    }
    report["methods"] = {
        "answer_spread": {name: answer_spread(samples[name]) for name in samples},
        "greedy_regeneration": {"math500_A3_vs_A0": greedy_regeneration(trajs["math500_A0"], trajs["math500_A3"]),
                                "math500_A1_vs_A0": greedy_regeneration(trajs["math500_A0"], trajs["math500_A1"]),
                                "codebait_A3_vs_A0": greedy_regeneration(trajs["codebait300_A0"],
                                                                         trajs["codebait300_A3"])},
        "context_reuse": {name: context_reuse(trajs[name]) for name in trajs},
        "bootstrap": {name: bootstrap_answer_metrics(samples[name]) for name in samples},
        "seed_alignment_math500": seed_alignment(m0, m3),
        "codebait_template_t_interval": cluster_t_interval(c0, c3, template),
        "endings": {name: endings(trajs[name]) for name in trajs},
        "runs_with_wilson": {name: runs_with_wilson(trajs[name]) for name in ("math500_A3", "math500_A1",
                                                                              "codebait300_A3")},
        "failure_attribution": {name: failure_attribution(trajs[name]) for name in trajs},
        "per_step_failures": {name: per_step_failures(trajs[name]) for name in ("math500_A3", "math500_A1",
                                                                                "codebait300_A3")},
        "gaming": {name: gaming_checks(trajs[name]) for name in trajs},
    }
    print("methods done", flush=True)
    if args.checkpoints:
        today = {k: [bool(x) for x in v["sample_correct"]] for k, v in m0.items()}
        report["checkpoints"] = checkpoints(args.checkpoints, today)
    text = json.dumps(report, indent=1)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {args.json}" if args.json else text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
