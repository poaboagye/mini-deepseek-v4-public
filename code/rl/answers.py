"""Classify held-out answers: is a gain in accuracy new right numbers, or the right number moved to the end? (torch-free)

Definitions, written before any answer was read (lab notebook 2026-11-23, plan for the Run 3 follow-up, step 1):
- numbers: every number in the answer, found exactly as the grader finds them (rl/rewards.py: after the final
  </think> if there is one, thousands separators removed, the same number pattern).
- correct: the grader's verdict (the last number equals the gold answer). Every other answer is in exactly one class:
  - "no number": the answer contains no number;
  - "gold not last": the gold answer is among the numbers but is not the last one, so the grader marks it wrong;
  - "wrong number": the answer has numbers, none equal to the gold answer.
- "gold present" means correct or "gold not last".
- A problem is "ambiguous" when its gold answer also appears as a number in its question ("What is 5 times 1?"):
  the gold may then be a restated operand, not a result. Gold-presence measures leave ambiguous problems out.
"""
from __future__ import annotations

import re
from fractions import Fraction

from rl.rewards import _NUMBER  # the grader's own number pattern, so both find the same numbers

CLASSES = ("correct", "gold not last", "wrong number", "no number")


def answer_numbers(text: str) -> list[Fraction]:
    """Every number in the text, in order, as the grader reads them."""
    tail = text.rsplit("</think>", 1)[-1]
    out = []
    for match in _NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", tail)):
        try:
            out.append(Fraction(match))
        except (ValueError, ZeroDivisionError):
            continue
    return out


def classify(response: str, gold: Fraction, correct: bool) -> str:
    """One of CLASSES. The grader's verdict decides "correct"; the rest is decided from the answer's numbers."""
    if correct:
        return "correct"
    numbers = answer_numbers(response)
    if not numbers:
        return "no number"
    return "gold not last" if gold in numbers else "wrong number"


def is_ambiguous(question: str, gold: Fraction) -> bool:
    """True when the gold answer also appears as a number in the question."""
    return gold in answer_numbers(question)


def template(response: str, width: int = 60) -> str:
    """The answer's shape: numbers replaced by N, whitespace collapsed, cut to `width` characters."""
    return re.sub(r"\s+", " ", _NUMBER.sub("N", response)).strip()[:width]
