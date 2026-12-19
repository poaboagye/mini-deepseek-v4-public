"""Unit tests for Part 05's pre-registered tests (scripts/analyze_part05.py) on synthetic EVAL_RESULTS files whose
answers are known: the paired difference, Welch's comparison of two sets, the reliability-minus-reach statistic, and
Holm's adjustment.

Run from code/:  python -m unittest tests.test_analyze_part05
"""
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import analyze_part05 as a5  # noqa: E402

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def write(path: Path, rows: dict[str, list[bool]]) -> None:
    path.write_text("".join(json.dumps({"env": "x", "problem_id": k, "sample_correct": v}) + "\n"
                            for k, v in rows.items()), encoding="utf-8")


class TestPieces(unittest.TestCase):
    def test_paired_difference(self):
        before = {f"p{i}": [True] * 4 + [False] * 4 for i in range(20)}
        after = {f"p{i}": [True] * 6 + [False] * 2 for i in range(20)}
        r = a5.paired(before, after)
        self.assertEqual(r["problems"], 20)
        self.assertAlmostEqual(r["diff"], 0.25)
        self.assertAlmostEqual(r["se"], 0.0)

    def test_reliability_minus_reach(self):
        # Problem 0: A3 all right (A0 some right): reliability +1, reach 0 -> e = +1.
        # Problem 1: A3 some right (A0 none right): reliability 0, reach +1 -> e = -1.
        # Problem 2: no change -> e = 0.
        before = {"p0": [True, False], "p1": [False, False], "p2": [True, True]}
        after = {"p0": [True, True], "p1": [True, False], "p2": [True, True]}
        r = a5.reliability_minus_reach(before, after)
        self.assertAlmostEqual(r["diff"], 0.0)
        self.assertAlmostEqual(r["pass_hat_K_before"], 1 / 3)
        self.assertAlmostEqual(r["pass_hat_K_after"], 2 / 3)
        self.assertAlmostEqual(r["pass_at_K_before"], 2 / 3)
        self.assertAlmostEqual(r["pass_at_K_after"], 1.0)

    def test_holm(self):
        adjusted = a5.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["c"], 0.06)
        self.assertAlmostEqual(adjusted["b"], 0.06)     # never below the step before it

    @unittest.skipUnless(HAS_SCIPY, "scipy missing")
    def test_two_sample(self):
        a = [0.0, 0.1, -0.1, 0.05, -0.05] * 10
        b = [0.3, 0.4, 0.2, 0.35, 0.25] * 10
        r = a5.two_sample(a, b)
        self.assertAlmostEqual(r["diff"], 0.3)
        self.assertLess(r["p"], 1e-10)
        self.assertLess(r["boot_lo"], 0.3)
        self.assertGreater(r["boot_hi"], 0.3)


@unittest.skipUnless(HAS_SCIPY, "scipy missing")
class TestMain(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            base = {f"m{i}": [i % 2 == 0] * 8 for i in range(40)}
            better = {f"m{i}": [True] * 8 for i in range(40)}
            write(d / "math500_A0.jsonl", base)
            write(d / "math500_A1.jsonl", base)
            write(d / "math500_A3.jsonl", better)
            write(d / "codebait300_A0.jsonl", {f"c{i}": [False] * 8 for i in range(30)})
            write(d / "codebait300_A3.jsonl", {f"c{i}": [True] * 8 for i in range(30)})
            out = d / "report.json"
            self.assertEqual(a5.main([str(d), "--json", str(out)]), 0)
            r = json.loads(out.read_text())
            self.assertAlmostEqual(r["H1_math500_A3_vs_A0"]["diff"], 0.5)
            self.assertAlmostEqual(r["H2_codebait_minus_math500"]["diff"], 0.5)
            self.assertAlmostEqual(r["A1_vs_A3_math500"]["diff"], 0.5)
            self.assertEqual(set(r["holm"]), {"H2", "H3", "A1_vs_A3"})
            self.assertTrue(all(0 <= v <= 1 for v in r["holm"].values()))
            self.assertTrue(math.isfinite(r["H3_reliability_minus_reach"]["diff"]))


if __name__ == "__main__":
    unittest.main()
