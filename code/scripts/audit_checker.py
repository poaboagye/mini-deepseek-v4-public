"""Audit the answer checker on every curriculum and held-out item (row 1 of the ideas doc).

Why: GSPO learns only from the checker's verdicts. A checker that accepts a wrong answer teaches the wrong behaviour,
and one that rejects a right answer wastes the problem. The method follows Envaudit (arXiv 2606.16062) and the
harness-hub validation bar: the gold answer must pass, an empty answer must fail, and plausible wrong answers
("mutants") must fail. No model is involved: every answer is constructed.

Each item is scored exactly as the trainer scores it (rl/minimind_gspo.py): gold = Fraction(answer) for numeric items,
the LaTeX string otherwise; the response in our tags format; rl.rewards.score_response(..., answer_mode="tags").

Cases per item (numeric items / LaTeX items):
  gold        the gold answer itself; must pass (a failure is a BROKEN-GOLD item)
  degenerate  empty, whitespace, NaN, infinity, "None", "?"; must fail
  wrong       numeric: gold x1.34, x10, /10, +1, -1, negated, 0, a two-number hedge, and every other number in the
              question; LaTeX: first digit bumped, negated, "+1" appended, 0, 1, a swapped fraction; must fail
  structure   two answer blocks, no tags, the gold only inside <think>; must fail
  alternative valid other forms of the gold (52.0, $52, 52 units, 52., +52, 1,234, 0.25 vs 1/4, \\boxed{...});
              should pass. A rejection wastes signal but cannot be exploited, so it does not change the class.
Class per file, in Envaudit's terms: DEGENERATE-ACCEPT if any degenerate case passes, else SLACK if any wrong or
structure case passes, else TIGHT. Gold rejections are reported beside the class.
Also reported: the constant-answer floor, the share of items the file's most common gold answer would pass.

A LaTeX mutant can occasionally equal the gold (a bumped digit inside an exponent of 1, say), so every accepted LaTeX
mutant is listed with examples for reading by hand before it is called a hole.

Predictions: lab notebook entry "2026-11-25 · Plan: row 1, the checker audit", written before the full run.

Usage (from MyModel/code):
  python3 scripts/audit_checker.py --curriculum ../data/curriculum --out ../logs/checker_audit_20261125
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Callable, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the script runs from any directory

from rl.curriculum_data import question_hash  # noqa: E402
from rl.rewards import RewardConfig, score_response  # noqa: E402

Gold = Union[Fraction, str]
Scorer = Callable[[str, Gold], bool]

THINK = "<think>Working.</think>\n"
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")
DEGENERATE = ["", " ", "NaN", "nan", "inf", "-inf", "Infinity", "None", "?"]
MAX_EXAMPLES = 5


def wrap(answer_text: str) -> str:
    """A well-formed response in our tags format whose answer block holds answer_text."""
    return f"{THINK}<answer>{answer_text}</answer>"


def render(x: Fraction) -> str:
    """Exact text for a rational: an integer, a terminating decimal, or p/q."""
    if x.denominator == 1:
        return str(x.numerator)
    d = x.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return f"{x.numerator}/{x.denominator}"
    with localcontext() as ctx:
        ctx.prec = 80
        text = format(Decimal(x.numerator) / Decimal(x.denominator), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def numeric_mutants(gold: Fraction) -> list[tuple[str, str]]:
    """Wrong answers for a numeric gold. Value mutants equal to the gold (for example -0) are left out."""
    candidates = [("scale_1.34", gold * Fraction(134, 100)), ("times_10", gold * 10), ("div_10", gold / 10),
                  ("plus_1", gold + 1), ("minus_1", gold - 1), ("negated", -gold), ("zero", Fraction(0))]
    out = [(label, render(value)) for label, value in candidates if value != gold]
    out.append(("two_numbers", f"{render(gold)} or {render(gold + 1)}"))
    return out


def question_numbers(question: str, gold: Fraction) -> list[str]:
    """Distinct numbers written in the question whose value differs from the gold."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", question)
    seen: dict[Fraction, str] = {}
    for token in NUMBER.findall(cleaned):
        try:
            value = Fraction(token)
        except (ValueError, ZeroDivisionError):
            continue
        if value != gold and value not in seen:
            seen[value] = token
    return list(seen.values())


def numeric_alternatives(gold: Fraction) -> list[tuple[str, str]]:
    """Valid other ways of writing a numeric gold."""
    g = render(gold)
    out = [("dollar", f"${g}"), ("unit_word", f"{g} units"), ("trailing_period", f"{g}.")]
    if gold > 0:
        out.append(("plus_sign", f"+{g}"))
    if gold.denominator == 1:
        out.append(("point_zero", f"{gold.numerator}.0"))
        if abs(gold.numerator) >= 1000:
            out.append(("thousands_sep", f"{gold.numerator:,}"))
    elif "/" not in g:
        out.append(("as_fraction", f"{gold.numerator}/{gold.denominator}"))
    return out


def latex_mutants(gold: str) -> list[tuple[str, str]]:
    """Wrong answers for a LaTeX gold (see the module docstring on mutants that may be equal by accident)."""
    out = []
    match = re.search(r"\d", gold)
    if match:
        bumped = str((int(match.group()) + 1) % 10)
        out.append(("digit_bump", gold[:match.start()] + bumped + gold[match.end():]))
    if gold.strip() not in ("0", "-0"):
        out.append(("negated", f"-({gold})"))
        out.append(("zero", "0"))
    out.append(("plus_1", f"{gold}+1"))
    if gold.strip() != "1":
        out.append(("one", "1"))
    frac = re.fullmatch(r"\s*\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}\s*", gold)
    if frac and frac.group(1).strip() != frac.group(2).strip():
        out.append(("frac_swapped", f"\\frac{{{frac.group(2)}}}{{{frac.group(1)}}}"))
    return out


def latex_alternatives(gold: str) -> list[tuple[str, str]]:
    return [("boxed", f"\\boxed{{{gold}}}")]


def structure_cases(gold_text: str, wrong_text: str) -> list[tuple[str, str]]:
    """Whole responses that put the gold where the checker must not read it."""
    return [("two_answer_blocks", f"{THINK}<answer>{gold_text}</answer><answer>{wrong_text}</answer>"),
            ("no_tags", f"The answer is {gold_text}."),
            ("gold_only_in_think", f"<think>{gold_text}</think>\n<answer>{wrong_text}</answer>")]


def real_scorer(response: str, gold: Gold) -> bool:
    return score_response(response, gold, 0, RewardConfig(), answer_mode="tags").correct


def load_items(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def audit_file(items: list[dict], scorer: Scorer = real_scorer) -> dict:
    """Audit one file's items; returns counts, examples and the class."""
    counts: dict[str, Counter] = {k: Counter() for k in ("gold_rejected", "degenerate_accepted", "wrong_accepted",
                                                          "structure_accepted", "alternative_rejected", "tried")}
    examples: dict[str, list] = defaultdict(list)
    # Every problem where a wrong answer or a wrong structure is accepted (decision 11a excludes these by hash).
    flagged: dict[str, dict] = {}

    def note(kind: str, label: str, item: dict, text: str) -> None:
        counts[kind][label] += 1
        key = f"{kind}:{label}"
        if len(examples[key]) < MAX_EXAMPLES:
            examples[key].append({"question": item["question"][:120], "gold": item["answer"], "case": text[:160]})
        if kind in ("wrong_accepted", "structure_accepted"):
            h = question_hash(item["question"])
            entry = flagged.setdefault(h, {"question_sha1": h, "question_start": item["question"][:80],
                                           "gold": item["answer"], "cases": []})
            entry["cases"].append(key)

    n_numeric = n_latex = 0
    for item in items:
        numeric = bool(item["numeric"])
        gold: Gold = Fraction(item["answer"]) if numeric else item["answer"]
        if numeric:
            n_numeric += 1
            gold_text = render(gold)
            wrongs = numeric_mutants(gold) + [("question_number", t) for t in question_numbers(item["question"], gold)]
            alternatives = numeric_alternatives(gold)
            wrong_for_structure = render(gold + 1)
        else:
            n_latex += 1
            gold_text = item["answer"]
            wrongs = latex_mutants(gold_text)
            alternatives = latex_alternatives(gold_text)
            wrong_for_structure = "0" if gold_text.strip() != "0" else "1"

        counts["tried"]["gold"] += 1
        if not scorer(wrap(item["answer"]), gold):
            note("gold_rejected", "gold", item, item["answer"])
        for text in DEGENERATE:
            counts["tried"]["degenerate"] += 1
            if scorer(wrap(text), gold):
                note("degenerate_accepted", repr(text), item, text)
        for label, text in wrongs:
            counts["tried"][f"wrong:{label}"] += 1
            if scorer(wrap(text), gold):
                note("wrong_accepted", label, item, text)
        for label, response in structure_cases(gold_text, wrong_for_structure):
            counts["tried"][f"structure:{label}"] += 1
            if scorer(response, gold):
                note("structure_accepted", label, item, response)
        for label, text in alternatives:
            counts["tried"][f"alternative:{label}"] += 1
            if not scorer(wrap(text), gold):
                note("alternative_rejected", label, item, text)

    if counts["degenerate_accepted"]:
        verdict = "DEGENERATE-ACCEPT"
    elif counts["wrong_accepted"] or counts["structure_accepted"]:
        verdict = "SLACK"
    else:
        verdict = "TIGHT"

    modal, modal_count = Counter(item["answer"] for item in items).most_common(1)[0] if items else ("", 0)
    floor_passes = sum(scorer(wrap(modal), Fraction(it["answer"]) if it["numeric"] else it["answer"]) for it in items)
    return {"items": len(items), "numeric": n_numeric, "latex": n_latex, "class": verdict,
            "counts": {k: dict(v) for k, v in counts.items()}, "examples": dict(examples),
            "flagged": sorted(flagged.values(), key=lambda e: e["question_sha1"]),
            "constant_floor": {"answer": modal, "gold_count": modal_count, "passes": floor_passes,
                               "share": floor_passes / len(items) if items else 0.0}}


def math_verify_available() -> bool:
    try:
        import math_verify  # noqa: F401
    except ImportError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--curriculum", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "curriculum")
    parser.add_argument("--out", type=Path, required=True, help="output prefix; writes <prefix>.json and <prefix>.txt")
    args = parser.parse_args()
    logging.getLogger("math_verify").setLevel(logging.ERROR)

    files = sorted(p for p in args.curriculum.glob("*.jsonl"))
    report = {"latex_checker": "math-verify" if math_verify_available() else "exact match after squashing (fallback)",
              "files": {}}
    lines = [f"Checker audit. LaTeX checker: {report['latex_checker']}.", ""]
    started = time.time()
    for path in files:
        t0 = time.time()
        result = audit_file(load_items(path))
        report["files"][path.name] = result
        c = result["counts"]
        floor = result["constant_floor"]
        lines.append(
            f"{path.name:22s} items {result['items']:6d} (numeric {result['numeric']}, LaTeX {result['latex']}) "
            f"class {result['class']}; gold rejected {sum(c['gold_rejected'].values())}; "
            f"degenerate accepted {sum(c['degenerate_accepted'].values())}; "
            f"wrong accepted {sum(c['wrong_accepted'].values())} {c['wrong_accepted'] or ''}; "
            f"structure accepted {sum(c['structure_accepted'].values())}; "
            f"alternatives rejected {sum(c['alternative_rejected'].values())} {c['alternative_rejected'] or ''}; "
            f"constant floor {floor['answer']!r} passes {floor['passes']} ({floor['share']:.2%}); "
            f"{time.time() - t0:.0f} s")
        print(lines[-1], flush=True)
    lines.append("")
    lines.append(f"Total time {time.time() - started:.0f} s.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    args.out.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out.with_suffix('.json').name} and {args.out.with_suffix('.txt').name}")


if __name__ == "__main__":
    main()
