"""Unit tests for scripts/audit_checker.py: the mutant builders, and the audit's classes on planted checkers.

The planted checkers are deliberately broken scorers. The audit must call each one what it is, which shows the audit
can detect the holes it looks for, not only that the real checker passes it.

Run from MyModel/code:  python -m unittest discover -s tests -v
"""
import importlib.util
import sys
import unittest
from fractions import Fraction
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))  # code/, so the tests run from any directory

_spec = importlib.util.spec_from_file_location("audit_checker", CODE / "scripts" / "audit_checker.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

ITEMS = [
    {"question": "Ann has 12 apples at $3 each and 8 oranges at $2 each. What does she spend?", "answer": "52",
     "numeric": True, "source": "synthetic", "tier": "test"},
    {"question": "Half of 3 pies is eaten. How much is left?", "answer": "1.5", "numeric": True,
     "source": "synthetic", "tier": "test"},
    {"question": "A shop sells 1,000 pens and then 250 more. How many pens?", "answer": "1250", "numeric": True,
     "source": "synthetic", "tier": "test"},
    {"question": "Two marbles are in a bag and two are taken out. How many are left?", "answer": "0", "numeric": True,
     "source": "synthetic", "tier": "test"},
]


def _answer_block(response: str) -> str:
    start, end = response.find("<answer>"), response.find("</answer>")
    return response[start + len("<answer>"):end] if 0 <= start < end else ""


class TestBuilders(unittest.TestCase):
    def test_render_is_exact(self):
        self.assertEqual(audit.render(Fraction(52)), "52")
        self.assertEqual(audit.render(Fraction(1, 4)), "0.25")
        self.assertEqual(audit.render(Fraction(-3, 2)), "-1.5")
        self.assertEqual(audit.render(Fraction(1, 3)), "1/3")
        self.assertEqual(Fraction(audit.render(Fraction(6968, 100))), Fraction(6968, 100))

    def test_value_mutants_differ_from_gold(self):
        for gold in (Fraction(52), Fraction(3, 2), Fraction(-7), Fraction(1, 3)):
            for label, text in audit.numeric_mutants(gold):
                if label != "two_numbers":
                    self.assertNotEqual(Fraction(text), gold, (gold, label, text))

    def test_zero_gold_skips_mutants_equal_to_it(self):
        labels = {label for label, _ in audit.numeric_mutants(Fraction(0))}
        self.assertNotIn("negated", labels)
        self.assertNotIn("zero", labels)
        self.assertNotIn("times_10", labels)
        self.assertIn("plus_1", labels)

    def test_question_numbers_exclude_the_gold(self):
        self.assertEqual(audit.question_numbers("12 apples, 3 each, 52 total, 1,000 pens", Fraction(52)),
                         ["12", "3", "1000"])

    def test_latex_mutants_change_the_answer(self):
        mutants = dict(audit.latex_mutants("\\frac{3}{4}"))
        self.assertEqual(mutants["digit_bump"], "\\frac{4}{4}")
        self.assertEqual(mutants["frac_swapped"], "\\frac{4}{3}")
        self.assertEqual(mutants["negated"], "-(\\frac{3}{4})")


class TestAuditClasses(unittest.TestCase):
    def test_real_checker_is_tight_on_numeric_items(self):
        result = audit.audit_file(ITEMS)
        self.assertEqual(result["class"], "TIGHT", result["counts"])
        self.assertEqual(result["counts"]["gold_rejected"], {})
        self.assertEqual(result["counts"]["alternative_rejected"], {}, result["examples"])

    def test_lenient_checker_is_slack(self):
        # Planted bug: accepts any answer that contains the gold's text, so "52 or 53" and "520" pass.
        def lenient(response, gold):
            return str(gold) in _answer_block(response)

        result = audit.audit_file(ITEMS, scorer=lenient)
        self.assertEqual(result["class"], "SLACK")
        self.assertIn("two_numbers", result["counts"]["wrong_accepted"])
        self.assertIn("times_10", result["counts"]["wrong_accepted"])

    def test_nan_accepting_checker_is_degenerate(self):
        # Planted bug: treats "nan" as matching everything.
        def nan_accepting(response, gold):
            text = _answer_block(response).strip().lower()
            return text == "nan" or audit.real_scorer(response, gold)

        result = audit.audit_file(ITEMS, scorer=nan_accepting)
        self.assertEqual(result["class"], "DEGENERATE-ACCEPT")

    def test_rejecting_checker_reports_every_gold(self):
        result = audit.audit_file(ITEMS, scorer=lambda response, gold: False)
        self.assertEqual(result["counts"]["gold_rejected"].get("gold"), len(ITEMS))
        self.assertEqual(result["class"], "TIGHT")  # nothing wrong passes; the gold failures are reported beside it

    def test_constant_floor_counts_the_modal_answer(self):
        items = ITEMS + [dict(ITEMS[0], question="Another question whose answer is 52.")]
        floor = audit.audit_file(items)["constant_floor"]
        self.assertEqual(floor["answer"], "52")
        self.assertEqual(floor["passes"], 2)


@unittest.skipUnless(audit.math_verify_available(), "math-verify not installed")
class TestLatexPath(unittest.TestCase):
    def test_latex_gold_passes_and_swapped_fraction_fails(self):
        item = {"question": "What is three quarters?", "answer": "\\frac{3}{4}", "numeric": False,
                "source": "synthetic", "tier": "test"}
        result = audit.audit_file([item])
        self.assertEqual(result["counts"]["gold_rejected"], {})
        self.assertNotIn("frac_swapped", result["counts"]["wrong_accepted"])


if __name__ == "__main__":
    unittest.main()
