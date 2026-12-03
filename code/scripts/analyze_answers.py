"""Run 3 follow-up, step 1: read the held-out answers. Is Run 3's gain new right numbers, or the right number moved
to the end of the answer (format)?

Exploratory: this reads Run 3's own data. The checks, definitions, decision rule and prediction below were written
before any answer was read (lab notebook 2026-11-23 18:10, "Plan: read Run 3's answers"). Answer classes: rl/answers.py.

Runs (scripts/run3_answers.sh):
  run3_repro50    Run 3's config and seed to step 50, writing every held-out answer: answers at steps 0 and 50
  run3_s300_eval  evaluation only, of Run 3's saved step-300 weights: its "step 0" answers are Run 3's step 300
Checks; all must pass, or the answers do not describe Run 3:
  C1  run3_repro50's steps 1-50 equal Run 3's in every training field, and its evaluations at steps 0 and 50 equal
      Run 3's problem by problem;
  C2  run3_s300_eval's two evaluations equal Run 3's step-300 evaluation problem by problem;
  C3  the two step-0 evaluations of each run give the same answers, text for text;
  C4  correct counts recomputed from each answer file equal the logged per-problem counts.
  (C5, the weights saved at the step-50 evaluation equal the final save, is checked in scripts/run3_answers.sh.)
Measures at steps 0, 50 and 300:
  correct share C and gold-present share G (G on non-ambiguous problems only); wrong answers by class; median
  tokens and the share at the 256-token cap; the ten commonest answer shapes; examples of each class.
Decision: on the non-ambiguous problems, the format share of the gain since step 0 is (dC - dG) / dC, where dC and dG
  are the changes in the correct and the gold-present shares (paired by problem; 95% bootstrap percentile interval
  over problems, 2,000 resamples, seed 0). Format share 1 means every new correct answer already had the right number
  at step 0, just not last; 0 means every one is a right number the step-0 model did not write at all.
    interval entirely above 0.5: format is the larger part of the gain;
    interval entirely below 0.5: new right numbers are the larger part;
    otherwise: undetermined. Reported for steps 50 and 300.
Predictions (written before running, low confidence): (A) step 300 is undetermined; (B) at step 50 the median
  held-out answer is at most 12 tokens (training medians were 9-10 tokens then).

Usage (from MyModel/code):  python3 scripts/analyze_answers.py
"""
from __future__ import annotations

import json
import random
import statistics as st
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
from analyze_run2b import LOGS, TRAIN_FIELDS, compare, load  # noqa: E402
from rl.answers import CLASSES, classify, is_ambiguous, template  # noqa: E402
from rl.stats import paired_ci  # noqa: E402

RUN3, REPRO, S300 = "run3_1e-6", "run3_repro50", "run3_s300_eval"
CAP = 256
PRESENT = ("correct", "gold not last")


def answer_sets(tag: str, logs: Path | None = None) -> dict[int, list[list[dict]]]:
    """Each evaluation's answers, by step, in file order (step 0 has two sets: the seed check)."""
    first = load(tag, logs)["eval"][0]
    n = first["eval_problems"] * first["eval_samples"]
    rows: dict[int, list[dict]] = {}
    for line in open((logs or LOGS) / f"minimind_gspo_{tag}_eval_answers.jsonl", encoding="utf-8"):
        answer = json.loads(line)
        rows.setdefault(answer["eval_step"], []).append(answer)
    return {s: [r[i:i + n] for i in range(0, len(r), n)] for s, r in rows.items()}


def evals_at(run: dict, step: int) -> list[list[int]]:
    return [e["eval_correct_per_problem"] for e in run["eval"] if e["eval_step"] == step]


def counts_from(answers: list[dict], problems: int) -> list[int]:
    counts = [0] * problems
    for a in answers:
        counts[a["problem"]] += int(a["correct"])
    return counts


def classes_of(answers: list[dict]) -> list[str]:
    """Class of each answer. A non-numeric gold answer can never be "present" (those problems are also left out of the
    gold-presence measures as ambiguous)."""
    return [classify(a["response"], Fraction(a["gold"]) if a["numeric"] else None, a["correct"]) for a in answers]


def per_problem(answers: list[dict], cls: list[str], keep: list[int], samples: int) -> tuple[list[float], list[float]]:
    """Correct and gold-present shares for each kept problem."""
    c: dict[int, int] = {}
    g: dict[int, int] = {}
    for a, k in zip(answers, cls):
        c[a["problem"]] = c.get(a["problem"], 0) + (k == "correct")
        g[a["problem"]] = g.get(a["problem"], 0) + (k in PRESENT)
    return [c.get(p, 0) / samples for p in keep], [g.get(p, 0) / samples for p in keep]


def format_share(dc: list[float], dg: list[float], resamples: int = 2000, seed: int = 0):
    """(point, low, high, resamples skipped because the resampled gain was not positive)."""
    n = len(dc)
    mc, mg = sum(dc) / n, sum(dg) / n
    point = (mc - mg) / mc if mc > 0 else None
    rng, values, skipped = random.Random(seed), [], 0
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        bc, bg = sum(dc[i] for i in idx) / n, sum(dg[i] for i in idx) / n
        if bc <= 0:
            skipped += 1
            continue
        values.append((bc - bg) / bc)
    values.sort()
    if not values:
        return point, None, None, skipped
    return point, values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1], skipped


def verdict(lo: float | None, hi: float | None) -> str:
    """The decision rule written before running: the 95% interval against 0.5."""
    if lo is None:
        return "no gain to split"
    if lo > 0.5:
        return "format is the larger part"
    if hi < 0.5:
        return "new right numbers are the larger part"
    return "undetermined (the interval includes 0.5)"


def per_template(before: list[dict], after: list[dict], samples: int, resamples: int = 10_000,
                 seed: int = 0) -> list[dict]:
    """Accuracy by problem type, paired by problem (added 2026-11-24 after an external review: an overall gain can
    hide a type that does not move). A problem's type is its question with every number replaced by N
    (rl.answers.template). `before` and `after` are one evaluation's answers each, on the same problems. For each type:
    problems, distinct question texts, answers, correct before and after, and the mean change in per-problem accuracy
    with a 95% bootstrap percentile interval over that type's problems (and a t-interval)."""
    def by_problem(answers: list[dict]) -> tuple[dict[int, str], dict[int, int], dict[int, int]]:
        question, correct, count = {}, {}, {}
        for a in answers:
            p = a["problem"]
            question.setdefault(p, a["question"])
            correct[p] = correct.get(p, 0) + int(a["correct"])
            count[p] = count.get(p, 0) + 1
        return question, correct, count
    q0, c0, n0 = by_problem(before)
    q1, c1, n1 = by_problem(after)
    if q0 != q1:
        raise ValueError("the two evaluations are not on the same problems")
    if any(n != samples for n in list(n0.values()) + list(n1.values())):
        raise ValueError(f"every problem must have {samples} answers in each evaluation")
    types: dict[str, list[int]] = {}
    for p in sorted(q0):
        types.setdefault(template(q0[p], width=10_000), []).append(p)
    rows = []
    for name, problems in sorted(types.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        diffs = [(c1.get(p, 0) - c0.get(p, 0)) / samples for p in problems]
        ci = paired_ci(diffs, resamples=resamples, seed=seed)
        rows.append({"type": name, "problems": len(problems), "distinct_questions": len({q0[p] for p in problems}),
                     "answers": len(problems) * samples, "correct_before": sum(c0.get(p, 0) for p in problems),
                     "correct_after": sum(c1.get(p, 0) for p in problems), "change": ci["mean"],
                     "boot_lo": ci["boot_lo"], "boot_hi": ci["boot_hi"], "t_lo": ci["t_lo"], "t_hi": ci["t_hi"]})
    return rows


def print_per_template(rows: list[dict], label_before: str, label_after: str) -> None:
    total = sum(r["answers"] for r in rows)
    print(f"\nAccuracy by problem type ({label_before} -> {label_after}; paired by problem; 95% bootstrap interval, "
          f"10,000 resamples over the type's problems):")
    for r in rows:
        print(f"  {r['type']:<24} {r['problems']:>3} problems ({r['distinct_questions']} distinct), "
              f"{r['answers'] / total:4.0%} of answers | {r['correct_before']:>3}/{r['answers']} -> "
              f"{r['correct_after']:>3}/{r['answers']} | change {r['change']:+.4f} "
              f"[{r['boot_lo']:+.4f}, {r['boot_hi']:+.4f}]; t [{r['t_lo']:+.4f}, {r['t_hi']:+.4f}]")


def show(text: str, width: int = 160) -> str:
    return text.replace("\n", "\\n")[:width]


def main() -> int:
    run3, repro, s300 = load(RUN3), load(REPRO), load(S300)
    sets_repro, sets_s300 = answer_sets(REPRO), answer_sets(S300)
    problems, samples = run3["eval"][0]["eval_problems"], run3["eval"][0]["eval_samples"]

    print("Checks (all must pass, or the answers do not describe Run 3):")
    bad, first = compare(repro["steps"], run3["steps"][:50], TRAIN_FIELDS)
    c1 = (len(repro["steps"]) == 50 and not bad and evals_at(repro, 0) == evals_at(run3, 0)
          and evals_at(repro, 50) == evals_at(run3, 50))
    print(f"  C1 run3_repro50 = Run 3, steps 1-50 and evaluations at 0 and 50: {'PASS' if c1 else 'FAIL'}"
          + (f" ({bad} steps differ; first: {first})" if bad else ""))
    c2 = evals_at(s300, 0) == evals_at(run3, 300) * 2
    print(f"  C2 step-300 weights re-evaluated = Run 3's step-300 evaluation: {'PASS' if c2 else 'FAIL'}")
    c3 = all(len(sets[0]) == 2 and [a["response"] for a in sets[0][0]] == [a["response"] for a in sets[0][1]]
             for sets in (sets_repro, sets_s300))
    print(f"  C3 the two step-0 evaluations give identical answers, text for text: {'PASS' if c3 else 'FAIL'}")
    c4 = all(counts_from(a, problems) == e for run, sets in ((repro, sets_repro), (s300, sets_s300))
             for step in sets for a, e in zip(sets[step], evals_at(run, step)))
    print(f"  C4 counts recomputed from the answers = logged counts: {'PASS' if c4 else 'FAIL'}")
    if not (c1 and c2 and c3 and c4):
        print("  STOP: a check failed, so the measures below may not describe Run 3.")

    answers = {0: sets_repro[0][0], 50: sets_repro[50][0], 300: sets_s300[0][0]}
    if not all(a["numeric"] for rows in answers.values() for a in rows):
        print("  note: some gold answers are not numeric; they are left out of the gold-presence measures")
    one_row = {a["problem"]: a for a in answers[0]}  # one answer per problem, for its question and gold
    ambiguous = {p for p, a in one_row.items() if not a["numeric"] or is_ambiguous(a["question"], Fraction(a["gold"]))}
    keep = [p for p in range(problems) if p not in ambiguous]
    keep_set = set(keep)
    cls = {s: classes_of(rows) for s, rows in answers.items()}
    print(f"\n{len(ambiguous)} of {problems} problems are ambiguous (the gold answer also appears in the question); "
          f"gold-presence measures use the other {len(keep)}.")

    print("\nBy step (answers; C = correct, G = gold present; wrong answers split by class):")
    print("  step |    C   |    G   | gold not last | wrong number | no number | median tokens | at the cap")
    for s, rows in answers.items():
        k = cls[s]
        wrong = [c for c in k if c != "correct"]
        g = sum(k[i] in PRESENT for i, a in enumerate(rows) if a["problem"] in keep_set) / sum(
            a["problem"] in keep_set for a in rows)
        share = {name: wrong.count(name) / len(wrong) for name in CLASSES[1:]}
        tokens = [a["tokens"] for a in rows]
        print(f"  {s:>4} | {k.count('correct') / len(k):.4f} | {g:.4f} | {share['gold not last']:>13.3f} | "
              f"{share['wrong number']:>12.3f} | {share['no number']:>9.3f} | {st.median(tokens):>13.1f} | "
              f"{sum(t >= CAP for t in tokens) / len(tokens):.3f}")
    print("  median tokens by class (correct / gold not last / wrong number / no number):")
    for s, rows in answers.items():
        med = [st.median([a["tokens"] for a, c in zip(rows, cls[s]) if c == name]) if name in cls[s] else None
               for name in CLASSES]
        print(f"  {s:>4}: " + " / ".join("n/a" if m is None else f"{m:.1f}" for m in med))

    print("\nDecision: format share of the gain since step 0 = (dC - dG) / dC on the non-ambiguous problems")
    c0, g0 = per_problem(answers[0], cls[0], keep, samples)
    for s in (50, 300):
        c1s, g1s = per_problem(answers[s], cls[s], keep, samples)
        dc = [b - a for a, b in zip(c0, c1s)]
        dg = [b - a for a, b in zip(g0, g1s)]
        ci_c, ci_g = paired_ci(dc, resamples=2000), paired_ci(dg, resamples=2000)
        point, lo, hi, skipped = format_share(dc, dg)
        interval = "n/a" if lo is None else f"[{lo:.2f}, {hi:.2f}]"
        print(f"  step {s:>3}: dC {ci_c['mean']:+.4f} [{ci_c['boot_lo']:+.4f}, {ci_c['boot_hi']:+.4f}] | "
              f"dG {ci_g['mean']:+.4f} [{ci_g['boot_lo']:+.4f}, {ci_g['boot_hi']:+.4f}] | format share "
              f"{'n/a' if point is None else f'{point:.2f}'} {interval} ({skipped} resamples skipped) -> {verdict(lo, hi)}")
        if s == 300:
            print(f"  Prediction A (step 300 undetermined): "
                  f"{'HELD' if verdict(lo, hi).startswith('undetermined') else 'DID NOT HOLD'}")
    median50 = st.median(a["tokens"] for a in answers[50])
    print(f"  Prediction B (step-50 median answer at most 12 tokens): {median50:.1f} -> "
          f"{'HELD' if median50 <= 12 else 'DID NOT HOLD'}")

    print("\nThe ten commonest answer shapes (numbers shown as N):")
    for s, rows in answers.items():
        print(f"  step {s}:")
        for shape, count in Counter(template(a["response"]) for a in rows).most_common(10):
            print(f"    {count:>4} ({count / len(rows):.1%})  {shape!r}")

    print("\nProblems that gained at least 3 of 8 correct by step 300, with their step-0 answers by class:")
    c300, _ = per_problem(answers[300], cls[300], list(range(problems)), samples)
    c000, _ = per_problem(answers[0], cls[0], list(range(problems)), samples)
    for p in sorted(range(problems), key=lambda q: c000[q] - c300[q]):
        if c300[p] - c000[p] < 3 / samples:
            break
        rows0 = [(a, c) for a, c in zip(answers[0], cls[0]) if a["problem"] == p]
        tally = Counter(c for _, c in rows0)
        flag = " (ambiguous)" if p in ambiguous else ""
        print(f"  {rows0[0][0]['question']!r} gold {rows0[0][0]['gold']}{flag}: {round(c000[p] * samples)} -> "
              f"{round(c300[p] * samples)} of {samples}; step-0 classes {dict(tally)}")

    print("\nExamples (up to 4 per class and step, chosen with a fixed seed):")
    rng = random.Random(0)
    for s, rows in answers.items():
        for name in CLASSES:
            picked = [a for a, c in zip(rows, cls[s]) if c == name]
            for a in rng.sample(picked, min(4, len(picked))):
                print(f"  step {s:>3} | {name:<13} | {a['question']!r} gold {a['gold']} | {a['tokens']} tokens | "
                      f"{show(a['response'])!r}")
    return 0 if (c1 and c2 and c3 and c4) else 3


if __name__ == "__main__":
    sys.exit(main())
