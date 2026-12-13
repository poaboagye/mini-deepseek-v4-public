"""Unit tests for DemoBench (demo/demobench.py) and its per-category summary (demo/eval_demobench.py): the same seed
gives the same rows, every generated answer is exact (recomputed here independently), and the plain-text conversion
of MATH-500 problems follows its rules.

Run from code/:  python -m unittest tests.test_demobench
"""
import math
import re
import sys
import unittest
from fractions import Fraction
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "demo")]

import demobench  # noqa: E402

# A stand-in for MATH-500: problems the conversion can handle, mixed with ones it must refuse.
FAKE_MATH500 = []
for i in range(1, 261):
    FAKE_MATH500.append({"question": f"What is $\\frac{{{i}}}{{2}} + \\sqrt{{{i * i}}}$?", "answer": str(Fraction(i, 2) + i)})
    if i % 10 == 0:
        FAKE_MATH500.append({"question": "Find $\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}$.", "answer": "0"})
        FAKE_MATH500.append({"question": "[asy] draw((0,0)--(1,1)); [/asy] Find $x$.", "answer": "1"})


def gold_value(answer: str) -> Fraction:
    m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", answer)
    return Fraction(int(m.group(2)), int(m.group(3))) * (-1 if m.group(1) else 1) if m else Fraction(answer)


def exact(expr: str) -> Fraction:
    """Evaluate a generated arithmetic expression with exact fractions."""
    expr = expr.replace("×", "*").replace(" x ", "*").replace("÷", "/").replace("**", "^").replace("^", "**")
    expr = re.sub(r"\d+(?:\.\d+)?", lambda m: f"Fraction('{m.group(0)}')", expr)
    return eval(expr, {"Fraction": Fraction})  # the expressions come from the generator, not from users


class DemoBenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = demobench.build(FAKE_MATH500, 2026)

    def by(self, cat):
        return [r for r in self.rows if r["category"] == cat]

    def test_same_seed_same_rows_and_the_planned_counts(self):
        self.assertEqual(self.rows, demobench.build(FAKE_MATH500, 2026))
        self.assertNotEqual(self.rows, demobench.build(FAKE_MATH500, 7))
        self.assertEqual({c: len(self.by(c)) for c in demobench.COUNTS}, demobench.COUNTS)
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))
        self.assertEqual(len({(r["category"], r["question"]) for r in self.rows}), len(self.rows))

    def test_arithmetic_answers_are_exact(self):
        for r in self.by("A"):
            self.assertEqual(exact(r["question"]), gold_value(r["answer"]), r["question"])

    def test_equation_answers_solve_their_equations(self):
        for r in self.by("B"):
            v = next(ch for ch in "xyt" if ch in r["question"])
            lhs, rhs = r["question"].split("=")
            put = lambda side: re.sub(rf"(\d)\(", r"\1*(", re.sub(rf"(\d){v}", rf"\1*{v}", side)).replace(v, f"({gold_value(r['answer'])})")
            self.assertEqual(exact(put(lhs)), exact(put(rhs)), r["question"])

    def test_requests_reuse_correct_answers(self):
        for r in self.by("C"):
            if r["kind"] == "percent":
                p, n = map(int, re.findall(r"\d+", r["question"]))
                self.assertEqual(gold_value(r["answer"]), Fraction(p * n, 100))
            elif r["kind"] == "request + expression":
                expr = re.sub(r"^(what's|what is|calculate|compute|evaluate|how much is) ", "", r["question"])
                self.assertEqual(exact(expr), gold_value(r["answer"]), r["question"])

    def test_code_bait_answers_recomputed(self):
        def is_prime(n):
            return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))
        checked = 0
        for r in self.by("E"):
            nums = list(map(int, re.findall(r"\d+", r["question"])))
            if r["kind"] == "sum of primes":
                primes = [p for p in range(2, 1000) if is_prime(p)][:nums[0]]
                self.assertEqual(int(r["answer"]), sum(primes))
            elif r["kind"] == "trailing zeros":
                s = str(math.factorial(nums[0]))
                self.assertEqual(int(r["answer"]), len(s) - len(s.rstrip("0")))
            elif r["kind"] == "divisor count":
                self.assertEqual(int(r["answer"]), sum(1 for d in range(1, nums[0] + 1) if nums[0] % d == 0))
            elif r["kind"] == "power remainder":
                self.assertEqual(int(r["answer"]), nums[0] ** nums[1] % nums[2])
            else:
                continue
            checked += 1
        self.assertGreater(checked, 10)

    def test_plain_text_conversion(self):
        f = demobench.latex_to_plain
        self.assertEqual(f("What is $\\frac{1}{2} + \\sqrt{9}$?"), "What is (1)/(2) + sqrt(9)?")
        self.assertEqual(f("Find $x^{10} - x^2$ for $x \\le 3$."), "Find x^(10) - x^2 for x <= 3.")
        self.assertEqual(f("It costs \\$3, which is $5\\%$ of the total."), "It costs $3, which is 5% of the total.")
        self.assertEqual(f("$\\dfrac{a}{\\sqrt[3]{b}}$"), "(a)/((b)^(1/3))")
        self.assertIsNone(f("[asy] draw((0,0)--(1,1)); [/asy]"))
        self.assertIsNone(f("$\\begin{pmatrix} 1 \\end{pmatrix}$"))
        self.assertIsNone(f("$\\mathcal{A}$"))
        for r in self.by("D"):
            self.assertNotIn("\\", r["question"])
            self.assertNotIn("$", r["question"])

    def test_summary_by_category(self):
        import eval_demobench
        rows = [{"category": "A", "correct": True, "boxed": True, "loop": False, "cap": False, "fabricated_output": True,
                 "question": "1+1", "sent": "What is $1+1$?", "tokens": 10},
                {"category": "A", "correct": False, "boxed": False, "loop": True, "cap": True,
                 "fabricated_output": False, "question": "2+2", "sent": "2+2", "tokens": 30}]
        s = eval_demobench.summarize(rows)
        self.assertEqual(s["A"]["n"], 2)
        self.assertEqual((s["A"]["accuracy"], s["A"]["loop"], s["A"]["cap"]), (0.5, 0.5, 0.5))
        self.assertEqual((s["A"]["rewritten"], s["A"]["median_tokens"]), (0.5, 20))
        self.assertEqual(s["all"], s["A"])


if __name__ == "__main__":
    unittest.main()
