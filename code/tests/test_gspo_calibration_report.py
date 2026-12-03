"""Unit tests for scripts/gspo_calibration_report.py (the pre-registered rule of spec section 3.13).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gspo_calibration_report as cal  # noqa: E402


def write_run(root: Path, clipped_by_update: list[list[bool]], first_iteration: int = 0) -> Path:
    (root / "seq_stats").mkdir(parents=True)
    with (root / "seq_stats" / "rank0.jsonl").open("w") as f:
        for k, flags in enumerate(clipped_by_update):
            for flag in flags:
                f.write(json.dumps({"iteration": first_iteration + k, "clipped": flag}) + "\n")
    return root


class TestCalibration(unittest.TestCase):
    def test_first_update_is_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(Path(tmp), [[True] * 4, [True, False], [False, False], [False, True]], first_iteration=1)
            c, n = cal.clipped_share(run)
            self.assertEqual(n, 6)
            self.assertAlmostEqual(c, 2 / 6)

    def test_rule_takes_the_highest_passing_rate(self):
        self.assertEqual(cal.choose({1e-7: 0.05, 3e-7: 0.20, 1e-6: 0.52}), 3e-7)
        self.assertEqual(cal.choose({1e-7: 0.05, 3e-7: 0.30, 1e-6: 0.31}), 3e-7)  # 0.30 passes
        self.assertEqual(cal.choose({1e-7: 0.40, 3e-7: 0.50, 1e-6: 0.60}), 1e-7)  # none passes
        self.assertEqual(cal.choose({}), 3e-7)  # no calibration: the fallback

    def test_a_run_without_four_updates_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(Path(tmp), [[True], [False], [False]])
            with self.assertRaises(ValueError):
                cal.clipped_share(run)


if __name__ == "__main__":
    unittest.main()
