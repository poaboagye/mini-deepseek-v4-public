"""Unit tests for rl.rewards and rl.curriculum (standard library only).

Run from MyModel/code:  python -m unittest discover -s tests -v
"""
import random
import unittest
from fractions import Fraction

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the tests run from any directory

from rl.curriculum import MAX_LEVEL, MIN_LEVEL, Curriculum, fixed_eval_set, make_problem
from rl.rewards import (RewardConfig, extract_answer, extract_boxed, format_ok, gsm8k_gold, overlong_penalty,
                        parse_number, score_response)

GOOD = "<think>12 apples at $3 is 36, 8 oranges at $2 is 16, 36 + 16 = 52.</think>\n<answer>52</answer>"


class TestAnswerExtraction(unittest.TestCase):
    def test_single_answer_block(self):
        self.assertEqual(extract_answer(GOOD), "52")

    def test_missing_or_repeated_block_is_rejected(self):
        self.assertIsNone(extract_answer("<think>x</think> 52"))
        self.assertIsNone(extract_answer("<answer>52</answer><answer>53</answer>"))
        self.assertIsNone(extract_answer("<think>x</think><answer>52"))  # truncated

    def test_parse_number_forms(self):
        for text in ["52", "$52", "52.0", "52.", " 52 ", "52 dollars", "\\$52"]:
            self.assertEqual(parse_number(text), Fraction(52), text)
        self.assertEqual(parse_number("1,234"), Fraction(1234))
        self.assertEqual(parse_number("-3"), Fraction(-3))
        self.assertEqual(parse_number("1/2"), Fraction(1, 2))
        self.assertIsNone(parse_number("52 or 53"))
        self.assertIsNone(parse_number("no idea"))
        self.assertIsNone(parse_number(None))


class TestGoldAnswers(unittest.TestCase):
    def test_gsm8k_uses_text_after_delimiter(self):
        field = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 eggs.\nShe makes 9 * 2 = $<<9*2=18>>18.\n#### 18"
        self.assertEqual(gsm8k_gold(field), Fraction(18))
        self.assertEqual(gsm8k_gold("... #### 1,234"), Fraction(1234))

    def test_gsm8k_without_delimiter_raises(self):
        with self.assertRaises(ValueError):
            gsm8k_gold("The answer is 18")

    def test_boxed_handles_nested_braces(self):
        self.assertEqual(extract_boxed("so the answer is $\\boxed{\\frac{1}{2}}$."), "\\frac{1}{2}")
        self.assertEqual(extract_boxed("\\boxed{3} then \\boxed{4}"), "4")
        self.assertIsNone(extract_boxed("\\boxed{\\frac{1}{2}"))
        self.assertIsNone(extract_boxed("no box"))


class TestFormatAndScore(unittest.TestCase):
    def test_format(self):
        self.assertTrue(format_ok(GOOD))
        self.assertFalse(format_ok("<answer>52</answer>"))
        self.assertFalse(format_ok("\n12 + 40</think>\n<answer>52</answer>"))  # prefilled <think> breaks format
        self.assertFalse(format_ok(GOOD + " extra text"))

    def test_overlong_penalty_boundaries(self):
        self.assertEqual(overlong_penalty(2500, 3000, 500), 0.0)
        self.assertAlmostEqual(overlong_penalty(2750, 3000, 500), -0.5)
        self.assertEqual(overlong_penalty(3000, 3000, 500), -1.0)
        self.assertEqual(overlong_penalty(4000, 3000, 500), -1.0)
        with self.assertRaises(ValueError):
            overlong_penalty(10, 100, 0)

    def test_score_correct_and_wrong(self):
        right = score_response(GOOD, Fraction(52), num_tokens=40)
        self.assertTrue(right.correct and right.format_ok)
        self.assertAlmostEqual(right.reward, 1.1)
        wrong = score_response(GOOD.replace("52</answer>", "53</answer>"), Fraction(52), num_tokens=40)
        self.assertFalse(wrong.correct)
        self.assertAlmostEqual(wrong.reward, 0.1)

    def test_last_number_mode_for_sandbox_models(self):
        from rl.rewards import extract_last_number
        self.assertEqual(extract_last_number("<think>23+47=70, check 70</think>The answer is 70."), "70")
        self.assertEqual(extract_last_number("I think 1,234 apples"), "1234")
        self.assertIsNone(extract_last_number("no digits here"))
        score = score_response("so 23 + 47 = 70", Fraction(70), 8, answer_mode="last_number")
        self.assertTrue(score.correct)
        self.assertFalse(score.format_ok)  # no format bonus in sandbox mode
        with self.assertRaises(ValueError):
            score_response("70", Fraction(70), 1, answer_mode="other")

    def test_length_penalty_applies_to_wrong_answers_too(self):
        config = RewardConfig(format_bonus=0.1, max_tokens=100, cache_tokens=50)
        wrong_long = score_response(GOOD.replace("52</answer>", "53</answer>"), Fraction(52), 200, config)
        self.assertAlmostEqual(wrong_long.reward, 0.1 - 1.0)


class TestCurriculum(unittest.TestCase):
    def test_answers_are_non_negative_integers_at_every_level(self):
        rng = random.Random(0)
        for level in range(MIN_LEVEL, MAX_LEVEL + 1):
            for _ in range(2000):
                problem = make_problem(level, rng)
                self.assertIsInstance(problem.answer, int)
                self.assertGreaterEqual(problem.answer, 0, problem.question)
                self.assertEqual(problem.level, level)

    def test_known_example(self):
        # The plan's medium example: 12 apples at $3 and 8 oranges at $2 -> $52.
        self.assertEqual(12 * 3 + 8 * 2, 52)

    def test_eval_set_is_fixed_and_unique(self):
        a, b = fixed_eval_set(50, seed=7), fixed_eval_set(50, seed=7)
        self.assertEqual([p.question for p in a], [p.question for p in b])
        self.assertEqual(len(a), 50 * MAX_LEVEL)
        self.assertEqual(len({p.question for p in a}), len(a))

    def test_training_samples_exclude_eval_questions(self):
        held_out = {p.question for p in fixed_eval_set(100, seed=1)}
        curriculum = Curriculum(level=1)
        sampled = curriculum.sample(500, random.Random(2), exclude=held_out)
        self.assertFalse(held_out & {p.question for p in sampled})

    def test_controller_thresholds(self):
        curriculum = Curriculum(level=2)
        for _ in range(50):
            curriculum.record(0.9)
        self.assertEqual(curriculum.adjust(), 3)          # > 0.8 -> harder
        for _ in range(50):
            curriculum.record(0.05)
        self.assertEqual(curriculum.adjust(), 2)          # < 0.1 -> easier
        for _ in range(50):
            curriculum.record(0.5)
        self.assertEqual(curriculum.adjust(), 2)          # learning zone -> stay
        top = Curriculum(level=MAX_LEVEL)
        top.record(1.0)
        self.assertEqual(top.adjust(), MAX_LEVEL)         # clamped


if __name__ == "__main__":
    unittest.main()
