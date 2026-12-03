"""rl.rewards.score_boxed's guards, added after the control run's first GSPO run hung for good inside the grader
(2026-12-01): unfinished training answers are not graded, and a runaway grading is stopped by a CPU-time limit even
when the grader swallows the interrupt. Needs PocketRL's [math] extra (rl/boxed_grader.py); skips without it.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import signal
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import rl.rewards as rw  # noqa: E402

try:
    import rl.boxed_grader as bg
    GRADER = True
except ImportError:  # pragma: no cover
    GRADER = False

RIGHT = "So the answer is $\\boxed{4}$."


def spin(response, gold, fast=False):
    while True:
        pass


def swallow_then_spin(response, gold, fast=False):
    try:
        while True:
            pass
    except:  # noqa: E722  the grader's own style (are_equal_under_sympy, mathd_normalize_answer)
        pass
    while True:
        pass


@unittest.skipUnless(GRADER, "PocketRL's [math] extra is not installed")
class TestScoreBoxedGuards(unittest.TestCase):
    def test_unfinished_training_answers_are_not_graded(self):
        with mock.patch.object(bg, "boxed_reward_fn", side_effect=AssertionError("graded")):
            score = rw.score_boxed(RIGHT, "4", 100, finished=False)
        self.assertEqual((score.reward, score.correct, score.format_ok), (0.0, False, True))

    def test_evaluation_still_grades_unfinished_answers(self):
        score = rw.score_boxed(RIGHT, "4", 100, finished=False, zero_on_truncation=False)
        self.assertEqual((score.reward, score.correct), (1.0, True))

    def test_a_runaway_grading_is_stopped_and_scored_zero(self):
        for runaway in (spin, swallow_then_spin):
            before, started = rw.BOXED_GRADE_TIMEOUTS, time.process_time()
            with mock.patch.object(bg, "boxed_reward_fn", side_effect=runaway):
                score = rw.score_boxed(RIGHT, "4", 100, finished=True, cpu_seconds=0.2)
            self.assertEqual((score.reward, score.correct, score.format_ok), (0.0, False, True), runaway.__name__)
            self.assertEqual(rw.BOXED_GRADE_TIMEOUTS, before + 1)
            self.assertLess(time.process_time() - started, 5.0, runaway.__name__)

    def test_the_timer_and_handler_are_restored(self):
        previous = signal.getsignal(signal.SIGPROF)
        score = rw.score_boxed(RIGHT, "4", 100, finished=True)
        self.assertEqual(score.reward, 1.0)
        self.assertEqual(signal.getitimer(signal.ITIMER_PROF), (0.0, 0.0))
        self.assertIs(signal.getsignal(signal.SIGPROF), previous)


if __name__ == "__main__":
    unittest.main()
