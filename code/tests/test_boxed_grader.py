"""The vendored PocketRL grader (rl/boxed_grader.py): byte for byte its source after our note, and its verdicts on
known cases. The verdict tests need PocketRL's [math] extra (sympy 1.14.0, pylatexenc 3.0b2, math-verify 0.9.0)
and skip without it.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import hashlib
import signal
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

GRADER = CODE / "rl" / "boxed_grader.py"
NOTE_LINES = 7  # our note above the original file
SOURCE_SHA256 = "9c9af417a3dff4274ef3ac5766f41b8e3535d11780fedb18fc204b207f1f5674"  # pocketrl/_math_grader.py, 82ffdcc5

try:
    from rl.boxed_grader import boxed_reward_fn
    AVAILABLE = True
except ImportError:  # pragma: no cover  (the [math] extra is not installed)
    AVAILABLE = False


class TestVendoredFile(unittest.TestCase):
    def test_the_original_follows_our_note_unchanged(self):
        data = GRADER.read_bytes()
        offset = 0
        for _ in range(NOTE_LINES):
            line_end = data.index(b"\n", offset)
            self.assertTrue(data[offset:line_end].startswith(b"# "), data[offset:line_end])
            offset = line_end + 1
        self.assertEqual(hashlib.sha256(data[offset:]).hexdigest(), SOURCE_SHA256)


@unittest.skipUnless(AVAILABLE, "PocketRL's [math] extra is not installed")
class TestBoxedReward(unittest.TestCase):
    def reward(self, response, gold):
        return boxed_reward_fn(response, gold, fast=False)  # PocketRL's mode (rewards.py boxed_math)

    def test_correct_wrong_and_unformatted(self):
        self.assertEqual(self.reward("So the answer is $\\boxed{4}$.", "4"), ({"formatted": True}, 1.0))
        self.assertEqual(self.reward("So the answer is $\\boxed{5}$.", "4"), ({"formatted": True}, 0.0))
        self.assertEqual(self.reward("So the answer is 4.", "4"), ({"formatted": False}, 0.0))

    def test_the_last_box_counts(self):
        self.assertEqual(self.reward("First \\boxed{3}, then corrected: \\boxed{4}", "4")[1], 1.0)
        self.assertEqual(self.reward("First \\boxed{4}, then changed to \\boxed{3}", "4")[1], 0.0)

    def test_equivalent_forms(self):
        self.assertEqual(self.reward("\\boxed{0.5}", "\\frac{1}{2}")[1], 1.0)
        self.assertEqual(self.reward("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}")[1], 1.0)
        self.assertEqual(self.reward("\\boxed{p - q}", "p - q")[1], 1.0)  # MATH-500's second problem

    def test_list_gold_accepts_any_element(self):
        self.assertEqual(self.reward("\\boxed{8}", ["7", "8"])[1], 1.0)
        self.assertEqual(self.reward("\\boxed{9}", ["7", "8"])[1], 0.0)

    def test_math500_first_problem(self):
        gold = "\\left( 3, \\frac{\\pi}{2} \\right)"
        self.assertEqual(self.reward(f"\\boxed{{{gold}}}", gold)[1], 1.0)
        self.assertEqual(self.reward("\\boxed{(3, \\frac{\\pi}{2})}", gold)[1], 1.0)
        self.assertEqual(self.reward("\\boxed{(3, \\pi)}", gold)[1], 0.0)

    def test_the_callers_alarm_handler_is_restored(self):
        def mine(signum, frame):
            pass
        previous = signal.signal(signal.SIGALRM, mine)
        try:
            self.reward("\\boxed{x^2+2x+1}", "(x+1)^2")  # reaches Math-Verify, under the grader's 1-s alarm
            self.assertIs(signal.getsignal(signal.SIGALRM), mine)
        finally:
            signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    unittest.main()
