"""Unit tests for rl.stats (no PyTorch needed).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import unittest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the tests run from any directory

from rl.stats import (cluster_paired_ci, mcnemar_exact, ols_slope, paired_ci, rolling_mean, sign_flip_p,  # noqa: E402
                      t_quantile_975, welch_t)


class TestStats(unittest.TestCase):
    def test_t_quantile_matches_tables(self):
        self.assertAlmostEqual(t_quantile_975(199), 1.97196, places=4)
        self.assertAlmostEqual(t_quantile_975(30), 2.04227, places=3)
        self.assertAlmostEqual(t_quantile_975(10), 2.22814, places=2)

    def test_constant_differences_give_a_zero_width_interval(self):
        out = paired_ci([0.25] * 50, resamples=500)
        self.assertEqual((out["mean"], out["boot_lo"], out["boot_hi"]), (0.25, 0.25, 0.25))
        self.assertAlmostEqual(out["t_lo"], 0.25)

    def test_interval_brackets_the_mean_and_is_deterministic(self):
        diffs = [0.0] * 180 + [0.125] * 15 + [-0.125] * 5   # like 200 problems, most unchanged
        a, b = paired_ci(diffs, resamples=2000, seed=0), paired_ci(diffs, resamples=2000, seed=0)
        self.assertEqual(a, b)
        self.assertLess(a["boot_lo"], a["mean"])
        self.assertGreater(a["boot_hi"], a["mean"])
        self.assertAlmostEqual(a["mean"], 0.00625)  # (15 - 5) * 0.125 / 200

    def test_bootstrap_and_t_intervals_roughly_agree(self):
        diffs = [((i * 37) % 17 - 8) / 64 for i in range(200)]
        out = paired_ci(diffs, resamples=4000)
        self.assertAlmostEqual(out["boot_lo"], out["t_lo"], delta=0.01)
        self.assertAlmostEqual(out["boot_hi"], out["t_hi"], delta=0.01)

    def test_cluster_ci_with_singleton_clusters_equals_paired_ci(self):
        diffs = [((i * 37) % 17 - 8) / 64 for i in range(200)]
        a = paired_ci(diffs, resamples=2000, seed=0)
        b = cluster_paired_ci(diffs, list(range(200)), resamples=2000, seed=0)
        self.assertEqual((a["mean"], a["boot_lo"], a["boot_hi"]), (b["mean"], b["boot_lo"], b["boot_hi"]))
        self.assertEqual(b["clusters"], 200)

    def test_cluster_ci_is_wider_when_items_are_duplicated(self):
        # 50 independent values, each copied 4 times: per-item resampling treats 200 items as independent
        base = [((i * 37) % 17 - 8) / 64 for i in range(50)]
        diffs = [d for d in base for _ in range(4)]
        clusters = [i for i in range(50) for _ in range(4)]
        naive = paired_ci(diffs, resamples=4000, seed=0)
        clustered = cluster_paired_ci(diffs, clusters, resamples=4000, seed=0)
        self.assertAlmostEqual(naive["mean"], clustered["mean"])
        self.assertGreater(clustered["boot_hi"] - clustered["boot_lo"], 1.5 * (naive["boot_hi"] - naive["boot_lo"]))

    def test_cluster_ci_is_deterministic_and_checks_inputs(self):
        diffs, clusters = [0.1, 0.2, -0.1, 0.05], ["a", "a", "b", "c"]
        self.assertEqual(cluster_paired_ci(diffs, clusters, resamples=500), cluster_paired_ci(diffs, clusters, resamples=500))
        with self.assertRaises(ValueError):
            cluster_paired_ci([0.1], ["a", "b"])

    def test_rolling_mean_skips_missing_values(self):
        self.assertEqual(rolling_mean([1.0, None, 3.0, None], 2), [1.0, 1.0, 3.0, 3.0])
        self.assertEqual(rolling_mean([None, None], 3), [None, None])


class TestPairedTests(unittest.TestCase):
    """The control run's tests (scripts/analyze_control.py), checked against values worked out by hand."""

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(5, 0), 0.0625)  # 2 / 2**5
        self.assertEqual(mcnemar_exact(0, 5), 0.0625)
        self.assertEqual(mcnemar_exact(10, 2), 158 / 4096)  # 2 * (1 + 12 + 66) / 2**12
        self.assertEqual(mcnemar_exact(3, 3), 1.0)
        with self.assertRaises(ValueError):
            mcnemar_exact(-1, 2)

    def test_sign_flip_p(self):
        self.assertEqual(sign_flip_p([0.0] * 10), 1.0)
        self.assertEqual(sign_flip_p([0.125, -0.125] * 10), 1.0)  # observed sum 0: every flip reaches it
        self.assertEqual(sign_flip_p([0.125] * 30, flips=2000), 1 / 2001)  # all one way: chance 2 / 2**30
        diffs = [0.125, 0.25, -0.125, 0.375, 0.0, 0.125]
        self.assertEqual(sign_flip_p(diffs, flips=500), sign_flip_p(diffs + [0.0] * 7, flips=500))  # zeros left out

    def test_welch_t(self):
        out = welch_t([1, 2, 3, 4], [3, 4, 5, 6])
        self.assertAlmostEqual(out["diff"], 2.0)
        self.assertAlmostEqual(out["t"], 2.0 / (5 / 6) ** 0.5)  # each mean's squared SE: (5/3) / 4
        self.assertAlmostEqual(out["df"], 6.0)  # equal sizes and variances: n_a + n_b - 2
        self.assertEqual(welch_t([1, 1], [1, 1])["t"], 0.0)
        with self.assertRaises(ValueError):
            welch_t([1], [2, 3])

    def test_ols_slope(self):
        out = ols_slope([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
        self.assertAlmostEqual(out["slope"], 0.6)  # Sxy 6 / Sxx 10
        self.assertAlmostEqual(out["se"], (0.8 / 10) ** 0.5)  # residual SS 2.4 on 3 degrees of freedom
        self.assertAlmostEqual(out["t"], 0.6 / (0.08 ** 0.5))
        self.assertEqual(ols_slope([1, 2, 3], [3, 5, 7])["t"], float("inf"))  # an exact line
        with self.assertRaises(ValueError):
            ols_slope([1, 1, 1], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
