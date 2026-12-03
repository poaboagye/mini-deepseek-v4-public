"""Unit tests for rl.answers (no PyTorch needed).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import unittest
from fractions import Fraction

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the tests run from any directory

from rl.answers import CLASSES, answer_numbers, classify, is_ambiguous, template
from rl.rewards import score_response


class TestAnswers(unittest.TestCase):
    def test_numbers_are_read_as_the_grader_reads_them(self):
        self.assertEqual(answer_numbers("57 + 10 equals 67."), [57, 10, 67])
        self.assertEqual(answer_numbers("It costs $1,234.50 or 1/2"), [Fraction("1234.50"), Fraction(1, 2)])
        self.assertEqual(answer_numbers("<think>2 + 2</think> so 4"), [4])   # only after the final </think>
        self.assertEqual(answer_numbers("-3 and 2.5"), [-3, Fraction(5, 2)])
        self.assertEqual(answer_numbers("no digits here"), [])

    def test_each_class(self):
        gold = Fraction(67)
        self.assertEqual(classify("57 + 10 equals 67", gold, True), "correct")
        self.assertEqual(classify("57 + 10 = 67, plus 1 is 68", gold, False), "gold not last")
        self.assertEqual(classify("57 + 10 equals 77", gold, False), "wrong number")
        self.assertEqual(classify("I am not sure.", gold, False), "no number")
        self.assertEqual(set(CLASSES), {"correct", "gold not last", "wrong number", "no number"})

    def test_classes_agree_with_the_grader(self):
        cases = [("57 + 10 equals 67", 67), ("57 + 10 = 67, plus 1 is 68", 67), ("67 then 7", 67),
                 ("The answer is 1,067.", 1067), ("I cannot say", 3), ("12 times 6 is 72.0", 72)]
        for text, gold in cases:
            ok = score_response(text, Fraction(gold), 0, answer_mode="last_number").correct
            cls = classify(text, Fraction(gold), ok)
            self.assertEqual(cls == "correct", ok, text)
            if not ok:   # a wrong answer whose last number is the gold cannot exist
                self.assertNotEqual(answer_numbers(text)[-1:], [Fraction(gold)], text)

    def test_ambiguous_when_the_gold_is_in_the_question(self):
        self.assertTrue(is_ambiguous("What is 5 times 1?", Fraction(5)))
        self.assertFalse(is_ambiguous("What is 57 + 10?", Fraction(67)))

    def test_template(self):
        self.assertEqual(template("57 + 10  equals\n67"), "N + N equals N")
        self.assertEqual(len(template("1 " * 100)), 60)


if __name__ == "__main__":
    unittest.main()
