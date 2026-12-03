"""Unit tests for scripts/gspo_run_report.py (spec sections 3.7, 3.10, 3.11).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import gspo_run_report as rep  # noqa: E402


def row(iteration, kl=0.01, log_ratio=0.0, clipped=False, tokens=10, **extra):
    return {"iteration": iteration, "kl": kl, "log_ratio": log_ratio, "clipped": clipped, "tokens": tokens,
            "advantage": 1.0, **extra}


class TestReport(unittest.TestCase):
    def test_steps_and_staleness(self):
        rows = [row(0), row(0), row(1, log_ratio=0.01, clipped=True), row(1, log_ratio=-0.02),
                row(2, log_ratio=0.03), row(3), row(4), row(5, clipped=True)]
        recs = rep.report(rows)
        self.assertEqual([r["step"] for r in recs], [0, 1])
        first = recs[0]
        self.assertEqual((first["answers"], first["updates"]), (6, 4))
        self.assertAlmostEqual(first["clip_share_k_ge_1"], 1 / 4)  # one of the 4 answers on k = 1..3
        self.assertEqual(first["clip_share_by_k"][1], 0.5)
        self.assertAlmostEqual(first["max_abs_ratio_minus_1_by_k"][1], 1 - math.exp(-0.02))
        self.assertEqual(first["max_abs_ratio_minus_1_by_k"][0], 0.0)
        self.assertEqual(first["alarms"], [])

    def test_kl_quantiles_and_window_alarm(self):
        rows = [row(4 * s + k, kl=0.2) for s in range(10) for k in range(4)]
        recs = rep.report(rows)
        self.assertEqual(recs[8]["alarms"], [])  # 9 steps: no full 10-step window yet
        self.assertTrue(any("10-step mean KL" in a for a in recs[9]["alarms"]))
        r = rep.report([row(0, kl=x) for x in (0.0, 0.1, 0.2, 0.3, 1.0)])[0]
        self.assertAlmostEqual(r["kl_median"], 0.2)
        self.assertAlmostEqual(r["kl_p99"], 0.3 + 0.7 * 0.96)  # interpolated between 0.3 and 1.0

    def test_clip_and_ratio_alarms(self):
        rows = [row(0), row(1, clipped=True), row(2, clipped=True), row(3)]
        self.assertTrue(any("clipping" in a for a in rep.report(rows)[0]["alarms"]))  # 2/3 > 0.30
        bad = rep.report([row(0, log_ratio=1e-6), row(1)])[0]
        self.assertTrue(any("not exactly 1" in a for a in bad["alarms"]))

    def test_mismatch_is_token_weighted(self):
        rows = [row(0, gap=0.1, d3=0.001, w2=1.0, tokens=10), row(0, gap=0.4, d3=0.004, w2=1.2, tokens=30)]
        r = rep.report(rows)[0]
        self.assertAlmostEqual(r["gap_mean"], (0.1 * 10 + 0.4 * 30) / 40)
        self.assertAlmostEqual(r["w2_mean"], (1.0 * 10 + 1.2 * 30) / 40)
        self.assertAlmostEqual(r["d3_peak_over_median"], 0.004 / 0.0025)
        self.assertNotIn("gap_mean", rep.report([row(0)])[0])  # no engine log-probs: no mismatch fields

    def test_main_reads_seq_stats_and_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "seq_stats").mkdir()
            (run / "seq_stats" / "rank0.jsonl").write_text("".join(json.dumps(row(i)) + "\n" for i in range(8)))
            self.assertEqual(rep.main([str(run)]), 0)
            lines = (run / "gspo_report.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(rep.main([str(run / "missing")]), 1)


if __name__ == "__main__":
    unittest.main()
