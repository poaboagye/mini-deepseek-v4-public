"""Offline tests for rl.curriculum_data: one schema sample per dataset, cleaning, and tier mixing.

Run from MyModel/code:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import random
import unittest
from fractions import Fraction

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the tests run from any directory

from rl.curriculum_data import (Item, TieredCurriculum, clean_training_items, from_asdiv, from_gsm8k, from_math,
                                from_mawps, from_multiarith, from_svamp, math_level, warmup_items)
from rl.rewards import latex_answers_match, score_response

try:
    import math_verify  # noqa: F401
    HAVE_MATH_VERIFY = True
except ImportError:
    HAVE_MATH_VERIFY = False


class TestSchemas(unittest.TestCase):
    """Field names and answer formats as seen on the Hub on 2026-11-23."""

    def test_mawps(self):
        item = from_mawps({"question": "Mark had 2 Doll. Now Mark has 161 Doll. How many did Roland give him?",
                           "result": "159"})
        self.assertEqual((item.answer, item.tier, item.numeric), ("159", "easy", True))

    def test_multiarith(self):
        item = from_multiarith({"question": " There are 64 students trying out ... ", "final_ans": "7"})
        self.assertEqual((item.answer, item.question[:9]), ("7", "There are"))

    def test_asdiv_answer_with_unit(self):
        item = from_asdiv({"body": "Seven red apples and two green apples are in the basket.",
                           "question": "How many apples are in the basket?", "answer": "9 (apples)"})
        self.assertEqual((item.answer, item.tier), ("9", "medium"))
        self.assertIn("basket? ", item.question.replace("basket.", "basket? "))

    def test_asdiv_non_numeric_answer_is_skipped(self):
        self.assertIsNone(from_asdiv({"body": "b", "question": "q?", "answer": "4:3 (ratio of x to y)"}))

    def test_svamp_float_answer(self):
        item = from_svamp({"question_concat": "There are 290 bananas in 2 groups. How big is each group?",
                           "Answer": "145.0"})
        self.assertEqual(item.answer, "145")

    def test_gsm8k(self):
        item = from_gsm8k({"question": "Natalia sold clips ...", "answer": "48+24 = <<48+24=72>>72\n#### 72"})
        self.assertEqual((item.answer, item.source), ("72", "gsm8k"))

    def test_math_latex_and_numeric(self):
        latex = from_math({"problem": "Simplify.", "level": "Level 2", "solution": "So $\\boxed{\\frac{1}{2}}$."})
        self.assertEqual((latex.answer, latex.numeric), ("\\frac{1}{2}", False))
        number = from_math({"problem": "Count.", "level": "Level 1", "solution": "There are $\\boxed{24}$ ways."})
        self.assertEqual((number.answer, number.numeric), ("24", True))
        self.assertIsNone(from_math({"problem": "p", "level": "Level 1", "solution": "no box"}))
        self.assertEqual(math_level({"level": "Level 3"}), 3)
        self.assertIsNone(math_level({"level": "Level ?"}))


class TestCleaning(unittest.TestCase):
    def test_dedupe_and_decontaminate(self):
        held = [Item("Janet's ducks lay 16 eggs per day and she eats three for breakfast every morning ok", "18",
                     True, "gsm8k", "heldout")]
        train = [
            Item("What is 2 + 2?", "4", True, "mawps", "easy"),
            Item("what is 2+2 ?", "4", True, "svamp", "medium"),  # duplicate after normalisation
            Item("Janet's ducks lay 16 eggs per day and she eats three for breakfast every morning. Then what?",
                 "9", True, "gsm8k", "hard"),                      # shares a 10-gram with held-out
        ]
        kept, counts = clean_training_items(train, held)
        self.assertEqual([i.source for i in kept], ["mawps"])
        self.assertEqual((counts["duplicate"], counts["contaminated"], counts["kept"]), (1, 1, 1))
        self.assertEqual(counts["contaminated_by_source"], {"gsm8k": 1})


class TestHashSplit(unittest.TestCase):
    def test_deterministic_and_roughly_twenty_percent(self):
        from rl.curriculum_data import split_by_hash
        items = [Item(f"Problem number {i} about apples and pears", str(i), True, "asdiv", "medium") for i in range(2000)]
        train_a, test_a = split_by_hash(items)
        train_b, test_b = split_by_hash(list(reversed(items)))
        self.assertEqual({i.question for i in test_a}, {i.question for i in test_b})  # order-independent
        self.assertEqual(len(train_a) + len(test_a), 2000)
        self.assertTrue(0.17 < len(test_a) / 2000 < 0.23)


class TestTieredCurriculum(unittest.TestCase):
    def setUp(self):
        mk = lambda tier, n: [Item(f"{tier} q{i}", str(i), True, "x", tier) for i in range(n)]
        self.tiers = {"warmup": mk("warmup", 5), "easy": mk("easy", 5), "medium": mk("medium", 5), "hard": mk("hard", 5)}

    def test_starts_on_easy_and_moves_by_solve_rate(self):
        cur = TieredCurriculum(self.tiers)
        self.assertEqual(cur.mix()["easy"], 1.0)
        for _ in range(50):
            cur.record(0.9)
        cur.adjust()
        self.assertEqual(cur.mix(), {"warmup": 0.0, "easy": 0.5, "medium": 0.5, "hard": 0.0})
        for _ in range(50):
            cur.record(0.5)
        cur.adjust()
        self.assertEqual(cur.mix()["medium"], 0.5)  # learning zone: no change
        for _ in range(3):
            cur.record(0.05)
            cur.adjust()
        self.assertEqual(cur.mix()["warmup"], 1.0)   # fell back to the warm-up tier

    def test_clamped_at_hardest_tier(self):
        cur = TieredCurriculum(self.tiers, start_tier="hard")
        cur.record(1.0)
        cur.adjust()
        self.assertEqual(cur.mix()["hard"], 1.0)

    def test_sampling_follows_mix(self):
        cur = TieredCurriculum(self.tiers)
        cur.position = 1.5
        tiers = [item.tier for item in cur.sample(2000, random.Random(0))]
        share_easy = tiers.count("easy") / len(tiers)
        self.assertTrue(0.45 < share_easy < 0.55)
        self.assertEqual(set(tiers), {"easy", "medium"})

    def test_warmup_items(self):
        items = warmup_items(200, seed=1)
        self.assertEqual(len({i.question for i in items}), 200)
        self.assertTrue(all(i.tier == "warmup" and i.numeric for i in items))


class TestLatexScoring(unittest.TestCase):
    @unittest.skipUnless(HAVE_MATH_VERIFY, "math-verify not installed")
    def test_math_verify_equivalence(self):
        self.assertTrue(latex_answers_match("0.5", "\\frac{1}{2}"))
        self.assertTrue(latex_answers_match("\\dfrac{1}{2}", "\\frac{1}{2}"))
        self.assertFalse(latex_answers_match("\\frac{1}{3}", "\\frac{1}{2}"))

    def test_score_response_with_latex_gold(self):
        response = "<think>half</think>\n<answer>\\frac{1}{2}</answer>"
        self.assertTrue(score_response(response, "\\frac{1}{2}", num_tokens=10).correct)
        self.assertTrue(score_response("<think>x</think><answer>145</answer>", Fraction(145), 10).correct)


if __name__ == "__main__":
    unittest.main()
