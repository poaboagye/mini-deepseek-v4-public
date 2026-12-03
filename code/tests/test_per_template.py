"""Tests for per_template in scripts/analyze_answers.py: accuracy by problem type, paired by problem.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
from analyze_answers import per_template  # noqa: E402


def answers(spec: dict[int, tuple[str, list[bool]]]) -> list[dict]:
    """spec: problem -> (question, correctness of each answer)."""
    return [{"problem": p, "question": q, "correct": c} for p, (q, cs) in spec.items() for c in cs]


QUESTIONS = {0: "What is 12 + 3?", 1: "What is 5 + 7?", 2: "What is 9 + 4 - 2?", 3: "What is 1 + 1 - 1?"}


class TestPerTemplate(unittest.TestCase):
    def test_hand_computed_counts_and_change(self):
        before = answers({0: (QUESTIONS[0], [False, False]), 1: (QUESTIONS[1], [True, False]),
                          2: (QUESTIONS[2], [True, False]), 3: (QUESTIONS[3], [False, False])})
        after = answers({0: (QUESTIONS[0], [True, True]), 1: (QUESTIONS[1], [True, True]),
                         2: (QUESTIONS[2], [True, False]), 3: (QUESTIONS[3], [False, False])})
        rows = {r["type"]: r for r in per_template(before, after, samples=2, resamples=500)}
        self.assertEqual(set(rows), {"What is N + N?", "What is N + N - N?"})
        add = rows["What is N + N?"]
        self.assertEqual((add["problems"], add["distinct_questions"], add["answers"]), (2, 2, 4))
        self.assertEqual((add["correct_before"], add["correct_after"]), (1, 4))
        self.assertAlmostEqual(add["change"], (1.0 + 0.5) / 2)           # per-problem changes +1 and +0.5
        two_op = rows["What is N + N - N?"]
        self.assertEqual((two_op["correct_before"], two_op["correct_after"]), (1, 1))
        self.assertEqual((two_op["change"], two_op["boot_lo"], two_op["boot_hi"]), (0.0, 0.0, 0.0))  # did not move

    def test_repeated_question_text_counts_once_as_distinct(self):
        spec = {0: (QUESTIONS[0], [True]), 1: (QUESTIONS[0], [False])}
        (row,) = per_template(answers(spec), answers(spec), samples=1, resamples=100)
        self.assertEqual((row["problems"], row["distinct_questions"]), (2, 1))

    def test_refuses_different_problems_or_sample_counts(self):
        a = answers({0: (QUESTIONS[0], [True, False])})
        with self.assertRaises(ValueError):
            per_template(a, answers({0: (QUESTIONS[1], [True, False])}), samples=2)
        with self.assertRaises(ValueError):
            per_template(a, answers({0: (QUESTIONS[0], [True])}), samples=2)


if __name__ == "__main__":
    unittest.main()
