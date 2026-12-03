"""Unit tests for scripts/router_zloss.py.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import router_zloss as rz  # noqa: E402


class TestZLoss(unittest.TestCase):
    def test_logsumexp_is_stable(self):
        self.assertAlmostEqual(rz.logsumexp([0.0, 0.0]), math.log(2))
        self.assertAlmostEqual(rz.logsumexp([1000.0, 1000.0]), 1000 + math.log(2))

    def test_z_stats(self):
        s = rz.z_stats([[0.0, 0.0], [math.log(3), 0.0]])  # logsumexp: log 2 and log 4
        self.assertAlmostEqual(s["z_loss"], (math.log(2) ** 2 + math.log(4) ** 2) / 2)
        self.assertEqual(s["tokens"], 2)
        self.assertAlmostEqual(s["logit_max"], math.log(3))


if __name__ == "__main__":
    unittest.main()
