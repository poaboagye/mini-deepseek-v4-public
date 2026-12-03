"""Unit tests for scripts/restart_check.py.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import restart_check as rc  # noqa: E402


def line(i, loss, grad):
    return f" iteration {i:8d}/   32000 | lm loss: {loss:.6E} | loss scale: 1.0 | grad norm: {grad:.3f} |\n"


def make(root, name, losses, loaded=None, hashes=("a", "b")):
    run = root / name
    (run / "seq_stats").mkdir(parents=True)
    text = "".join(line(i, l, 1.0) for i, l in losses.items())
    if loaded is not None:
        text = f"  successfully loaded checkpoint from /x/ckpt [ t 1/1 ] at iteration {loaded}\n" + text
    run.with_name(name + ".log").write_text(text)
    (run / "rollouts.jsonl").write_text("".join(json.dumps({"step": 3, "response_sha1": h}) + "\n" for h in hashes))
    (run / "seq_stats" / "rank0.jsonl").write_text(json.dumps({"iteration": 8, "tokens": 5, "kl": 0.1, "log_ratio": 0.0}) + "\n")
    return run


class TestRestart(unittest.TestCase):
    def test_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = make(root, "a", {9: 0.5, 10: 0.4})
            self.assertTrue(rc.compare(a, make(root, "b", {9: 0.5, 10: 0.4}, loaded=8), 8)["verdict"].startswith("PASS: resumed"))
            self.assertIn("differences", rc.compare(a, make(root, "c", {9: 0.5, 10: 0.41}, loaded=8), 8)["verdict"])
            self.assertIn("resume only", rc.compare(a, make(root, "e", {9: 0.5}, loaded=8, hashes=("x",)), 8)["verdict"])
            bad = rc.compare(a, make(root, "f", {1: 0.9}, loaded=0), 8)
            self.assertTrue(bad["verdict"].startswith("FAIL"))
            self.assertEqual(rc.main([str(a), str(root / "b"), "--resume-at", "8"]), 0)


if __name__ == "__main__":
    unittest.main()
