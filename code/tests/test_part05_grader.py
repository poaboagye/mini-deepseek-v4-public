"""Tests for scripts/analyze_part05_grader.py: the box edits behind the mutation tests, the mutations themselves, the
paired effect, and the second grader on clear cases (skipped where math-verify is not installed)."""
import importlib.util
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

import analyze_part05_grader as gr  # noqa: E402

HAS_MATH_VERIFY = importlib.util.find_spec("math_verify") is not None


class TestBoxes(unittest.TestCase):
    def test_the_last_box_is_read_and_replaced(self):
        text = "first \\boxed{5}, then \\boxed{\\frac{1}{2}}."
        self.assertEqual(gr.box_content(text), "\\frac{1}{2}")
        self.assertEqual(gr.with_box(text, "7"), "first \\boxed{5}, then \\boxed{7}.")
        self.assertIsNone(gr.box_content("no box here"))

    def test_mutations(self):
        m = gr.mutations("5", "5", "8")
        self.assertEqual(m["another problem's answer"], ("8", False))
        self.assertEqual(m["the answer plus one"], ("6", False))
        self.assertEqual(m["spaces inside the box"], (" 5 ", True))
        frac = gr.mutations("\\frac{1}{2}", "\\frac{1}{2}", "3")
        self.assertNotIn("the answer plus one", frac)
        self.assertEqual(frac["\\frac written as \\dfrac"], ("\\dfrac{1}{2}", True))
        self.assertEqual(gr.mutations("\\dfrac{1}{2}", "\\frac12", "3")["\\dfrac written as \\frac"],
                         ("\\frac{1}{2}", True))

    def test_paired_effect(self):
        out = gr.paired({"p": [False, False], "q": [True, False]}, {"p": [True, False], "q": [True, True]})
        self.assertAlmostEqual(out["diff"], 0.5)
        self.assertAlmostEqual(out["se_paired"], 0.0)


@unittest.skipUnless(HAS_MATH_VERIFY, "math-verify is not installed")
class TestSecondGrader(unittest.TestCase):
    def test_clear_cases(self):
        self.assertTrue(gr.math_verify_right("0.5", "\\frac{1}{2}"))
        self.assertTrue(gr.math_verify_right("\\dfrac{1}{2}", "\\frac{1}{2}"))
        self.assertFalse(gr.math_verify_right("3", "2"))
        self.assertFalse(gr.math_verify_right(None, "2"))


if __name__ == "__main__":
    unittest.main()
