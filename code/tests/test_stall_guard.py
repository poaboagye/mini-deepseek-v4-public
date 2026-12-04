"""Unit tests for scripts/stall_guard.py (the `run` helper of the pretraining guide): a quiet command is stopped with its children;
a command that keeps talking, or whose sibling log keeps growing, runs to its end; the exit code passes through.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import stall_guard as sg  # noqa: E402


# In NVIDIA's PyTorch container, BASH_ENV (carried into env.sh) makes every new bash run nvidia-smi first: about 1.4 s
# per shell, longer while a GPU job runs. These tests time windows of seconds around short bash commands, so they run
# without it; the guard's real windows are minutes.
_SAVED_BASH_ENV = None


def setUpModule():
    global _SAVED_BASH_ENV
    _SAVED_BASH_ENV = os.environ.pop("BASH_ENV", None)


def tearDownModule():
    if _SAVED_BASH_ENV is not None:
        os.environ["BASH_ENV"] = _SAVED_BASH_ENV


def guarded(cmd, stall_s, watch=None):
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "run.log"
        out = io.StringIO()
        t0 = time.monotonic()
        code = sg.run(cmd, log, watch, stall_s, poll_s=0.2, grace_s=2.0, out=out)
        return code, time.monotonic() - t0, log.read_text(), out.getvalue()


class TestStallGuard(unittest.TestCase):
    def test_a_quiet_command_and_its_child_are_stopped(self):
        # r_bi_2's shape: output, then silence while a child keeps the process alive
        with tempfile.TemporaryDirectory() as d:
            pid_file = Path(d) / "child.pid"
            code, took, log, out = guarded(["bash", "-c", f"echo start; sleep 300 & echo $! > {pid_file}; wait"], 3.0)
            child = int(pid_file.read_text())
        self.assertEqual(code, sg.STALL_EXIT)
        self.assertLess(took, 15)
        self.assertIn("start", log)
        self.assertIn("stall_guard: no output and no *.log change", log)
        self.assertEqual(log, out)  # the terminal sees what the log gets, as with tee
        self.assertFalse(sg.alive(child))

    def test_a_talking_command_runs_to_its_end_with_its_exit_code(self):
        code, took, log, _ = guarded(["bash", "-c", "for i in $(seq 10); do echo tick $i; sleep 0.4; done; exit 3"], 3.0)
        self.assertEqual(code, 3)
        self.assertIn("tick 10", log)
        self.assertNotIn("stall_guard", log)
        self.assertGreater(took, 3.0)  # longer than the stall limit: only the output kept it alive

    def test_a_growing_sibling_log_counts_as_output(self):
        # eval_budget.py's shape: quiet itself, while eval.sh writes <runs>/<name>_subset.log
        with tempfile.TemporaryDirectory() as d:
            inner = Path(d) / "inner_subset.log"
            code, _, log, _ = guarded(["bash", "-c", f"for i in $(seq 10); do echo $i >> {inner}; sleep 0.4; done"],
                                      3.0, watch=Path(d))
        self.assertEqual(code, 0)
        self.assertNotIn("stall_guard", log)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "r.log"
            self.assertEqual(sg.main(["--log", str(log), "--", "bash", "-c", "echo ok; exit 0"]), 0)
            self.assertEqual(log.read_text(), "ok\n")
            self.assertEqual(sg.main(["--log", str(log), "--", "bash", "-c", "exit 5"]), 5)
            self.assertEqual(sg.main(["--log", str(log)]), 2)  # no command


if __name__ == "__main__":
    unittest.main()
