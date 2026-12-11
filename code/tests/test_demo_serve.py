"""Unit tests for demo/serve.py, the public front door of the control-run demo: which questions are rewritten before
the model sees them (as_question), when an answer counts as stuck repeating itself (loop_start), and who a visitor is
behind the tunnel (visitor). No model, vLLM or web framework is needed.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import sys
import types
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "demo")]

import serve  # noqa: E402


class AsQuestion(unittest.TestCase):
    def test_numbers_only_become_what_is(self):
        self.assertEqual(serve.as_question("1 + 1"), "What is $1 + 1$?")
        self.assertEqual(serve.as_question("1+1="), "What is $1+1$?")
        self.assertEqual(serve.as_question("2 + 2 = ?"), "What is $2 + 2$?")
        self.assertEqual(serve.as_question("$\\frac{3}{4} \\cdot 8$"), "What is $\\frac{3}{4} \\cdot 8$?")

    def test_equation_in_a_variable_becomes_solve(self):
        self.assertEqual(serve.as_question("10x^3 = 10"), "Solve $10x^3 = 10$.")   # the input that looped
        self.assertEqual(serve.as_question("$10x^3 = 10$"), "Solve $10x^3 = 10$.")
        self.assertEqual(serve.as_question("2x + 3 > 7"), "Solve $2x + 3 > 7$.")
        self.assertEqual(serve.as_question("x^2 \\le 4"), "Solve $x^2 \\le 4$.")
        self.assertEqual(serve.as_question("\\sqrt{x} = 3"), "Solve $\\sqrt{x} = 3$.")
        self.assertEqual(serve.as_question("3y ≥ 12"), "Solve $3y ≥ 12$.")
        self.assertEqual(serve.as_question("ab = 12"), "Solve $ab = 12$.")          # also looped as typed
        self.assertEqual(serve.as_question("10xy^3 = 10"), "Solve $10xy^3 = 10$.")  # also looped as typed

    def test_short_requests_before_the_math(self):
        # As typed, greedy (2026-12-11): "solve 10 + 1" gave 100, "what is 10 + 1" 15, "how much is 12/4" 6.
        self.assertEqual(serve.as_question("solve 10 + 1"), "What is $10 + 1$?")
        self.assertEqual(serve.as_question("what is 10 + 1"), "What is $10 + 1$?")
        self.assertEqual(serve.as_question("What is 1 + 1?"), "What is $1 + 1$?")
        self.assertEqual(serve.as_question("how much is 12/4"), "What is $12/4$?")
        self.assertEqual(serve.as_question("please compute 3 + 4 * 2"), "What is $3 + 4 * 2$?")
        self.assertEqual(serve.as_question("Solve 10x^3 = 10"), "Solve $10x^3 = 10$.")
        self.assertEqual(serve.as_question("simplify x^2 + 2x + 1"), "Simplify $x^2 + 2x + 1$.")

    def test_left_alone(self):
        for q in ["How many positive divisors does $6!$ have?", "how is 10 + 1 = 56",
                  "Calculate the area of a circle of radius 2", "Find all x such that x^2 = 4",
                  "Solve for $x$: $10x^3 = 10$.",
                  "x^2 + 2x + 1",                 # no relation: the model already answers this well
                  "\\left(x + 1\\right)^2",       # \left is not \le
                  "x = 3 or x = 4", "if 2x = 6",  # common two-letter words
                  "10x^3 = 10 xyz",               # three letters in a row count as a word
                  "$a$ + $b$ = 3",                # math already marked up in pieces
                  "x = y",                        # no digit
                  "hello", "1" * 201 + " + 1"]:
            self.assertEqual(serve.as_question(q), q, q)


class LoopStart(unittest.TestCase):
    def test_the_loop_seen_in_the_demo(self):
        text = "10x^3 = 10\n" + "严肃\n" * 100
        start, period = serve.loop_start(text)
        self.assertEqual(period, 3)
        self.assertEqual(text[:start + period], "10x^3 = 10\n严肃")   # what the visitor is left with

    def test_caught_early_when_checked_as_the_answer_streams(self):
        text, caught = "10x^3 = 10\n" + "严肃\n" * 700, None
        for end in range(serve.LOOP_CHECK_EVERY, len(text) + 1, serve.LOOP_CHECK_EVERY):
            if serve.loop_start(text[:end])[0] >= 0:
                caught = end
                break
        self.assertIsNotNone(caught)
        self.assertLessEqual(caught, len("10x^3 = 10\n") + serve.LOOP_MIN_SPAN + serve.LOOP_CHECK_EVERY)

    def test_long_unit_needs_four_copies(self):
        head, unit = "Some reasoning first.\n", "Given the complexity, let's assume a simpler form and check again.\n"
        start, period = serve.loop_start(head + unit * 5)
        self.assertEqual(period, len(unit))
        self.assertLessEqual(start, len(head))
        self.assertEqual(serve.loop_start(head + unit * 3), (-1, 0))

    def test_a_repeated_paragraph(self):
        # "how is 10 + 1 = 56" (2026-12-11) repeated a 555-character paragraph to the token cap; the ceiling was 400.
        unit = ("This doesn't match 56, so let's try another interpretation. If we interpret the problem as a base-8 "
                "number system where the digits are concatenated and then converted to base-10, we can see that:\n\n"
                "In base-8, the number 10 is equivalent to \\(1 \\times 8^1 + 0 \\times 8^0 = 8_{10}\\).\n"
                "Adding 1 in base-8 gives us \\(8_{10} + 1_{10} = 9_{10}\\).\nHowever, if we interpret the problem "
                "as a base-8 number system where the digits are concatenated and then converted to base-10, we get "
                "\\(10_8 + 1_8 = 11_8\\), which is \\(1 \\times 8^1 + 1 \\times 8^0 = 9_{10}\\).\n\n")
        self.assertGreater(len(unit), 400)
        start, period = serve.loop_start("Let's break down the problem step by step.\n\n" + unit * 5)
        self.assertEqual(period, len(unit))
        self.assertEqual(serve.loop_start("Let's break down the problem step by step.\n\n" + unit * 3), (-1, 0))

    def test_normal_answers_are_not_loops(self):
        answers = [
            "To solve \\(2x + 3 = 7\\), subtract 3 from both sides: \\(2x = 4\\), so \\(x = 2\\).\n\\[\n\\boxed{2}\n\\]",
            "\\begin{pmatrix}" + "\\\\\n".join(["0 & 0 & 0 & 0 & 0 & 0"] * 6) + "\\end{pmatrix}",
            "\n".join(f"| {k} | {k * k} |" for k in range(1, 60)),
            "```output\n" + "\n".join(str(k) for k in range(100)) + "\n```",
            "", "0.3333",
        ]
        for a in answers:
            self.assertEqual(serve.loop_start(a), (-1, 0), a[:40])


class Visitor(unittest.TestCase):
    @staticmethod
    def request(host, forwarded=None):
        headers = {} if forwarded is None else {"x-forwarded-for": forwarded}
        return types.SimpleNamespace(client=types.SimpleNamespace(host=host), headers=headers)

    def test_tunnel_header_is_trusted_only_from_this_machine(self):
        self.assertEqual(serve.visitor(self.request("127.0.0.1", "203.0.113.9")), "203.0.113.9")
        self.assertEqual(serve.visitor(self.request("127.0.0.1", "198.51.100.1, 203.0.113.9")), "203.0.113.9")
        self.assertEqual(serve.visitor(self.request("198.51.100.7", "203.0.113.9")), "198.51.100.7")
        self.assertEqual(serve.visitor(self.request("127.0.0.1")), "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
