"""Unit tests for scripts/batch_invariance_check.py.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import batch_invariance_check as bic  # noqa: E402


def make_run(root: Path, name: str, gaps, hashes) -> Path:
    run = root / name
    (run / "seq_stats").mkdir(parents=True)
    rows = [{"iteration": 0, "tokens": 10 + i, "gap": g, "kl": 0.0} for i, g in enumerate(gaps)]
    rows += [{"iteration": 1, "tokens": 10, "gap": 9.0, "kl": 0.1}]  # later updates are ignored
    (run / "seq_stats" / "rank0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    (run / "rollouts.jsonl").write_text("".join(json.dumps({"step": 1, "response_sha1": h}) + "\n" for h in hashes))
    return run


class TestBatchInvariance(unittest.TestCase):
    def test_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = make_run(root, "a", [0.01, 0.02], ["x", "y"])
            self.assertTrue(bic.compare(a, make_run(root, "b", [0.01, 0.02], ["x", "y"]))["verdict"].startswith("identical"))
            self.assertTrue(bic.compare(a, make_run(root, "c", [0.01, 0.0200000004], ["x", "y"]))["verdict"].startswith("within"))
            self.assertTrue(bic.compare(a, make_run(root, "d", [0.01, 0.03], ["x", "y"]))["verdict"].startswith("different"))
            self.assertIn("rollouts differ", bic.compare(a, make_run(root, "e", [0.01, 0.02], ["x", "z"]))["verdict"])
            self.assertEqual(bic.main([str(a), str(root / "b")]), 0)


if __name__ == "__main__":
    unittest.main()
