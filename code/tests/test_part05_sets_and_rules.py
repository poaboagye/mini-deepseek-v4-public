"""Unit tests for Part 05's code-bait set (scripts/make_codebait.py) and the rules applied to its pilot
(scripts/agent_pilot_rule.py): the set is the same for the same seed, holds no DemoBench item, and the grader accepts
every gold answer; the rule for K and the state rule give the documented answers on data whose variances are known.

Run from code/:  python -m unittest tests.test_part05_sets_and_rules
"""
import importlib.util
import math
import subprocess
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts"), str(CODE / "demo")]

import agent_pilot_rule as rule  # noqa: E402
import make_codebait  # noqa: E402

GRADER = all(importlib.util.find_spec(m) for m in ("sympy", "math_verify", "pylatexenc"))


class TestCodeBait(unittest.TestCase):
    def test_same_seed_same_items(self):
        self.assertEqual(make_codebait.build(40, 7, set()), make_codebait.build(40, 7, set()))
        self.assertNotEqual(make_codebait.build(40, 7, set()), make_codebait.build(40, 8, set()))

    def test_excluded_items_never_appear(self):
        first = make_codebait.build(20, 7, set())
        exclude = {r["question"] for r in first[:10]}
        rows = make_codebait.build(40, 7, exclude)
        self.assertEqual(len(rows), 40)
        self.assertFalse(exclude & {r["question"] for r in rows})
        self.assertEqual(len({r["question"] for r in rows}), 40)
        self.assertEqual([r["id"] for r in rows[:3]], ["CB000", "CB001", "CB002"])

    @unittest.skipUnless(GRADER, "grader packages missing")
    def test_grader_accepts_every_gold_answer(self):
        make_codebait.check_gold(make_codebait.build(60, 2027, set()))


class TestPilotRules(unittest.TestCase):
    def test_k_rule_on_known_variances(self):
        # 100 problems, 16 samples: A0 always 8 of 16 right; A3 12 of 16 on half the problems and 4 on the rest.
        a0 = {f"p{i}": [True] * 8 + [False] * 8 for i in range(100)}
        a3 = {f"p{i}": ([True] * 12 + [False] * 4) if i % 2 else ([True] * 4 + [False] * 12) for i in range(100)}
        r = rule.k_rule(a0, a3)
        w0 = 0.25 * 16 / 15
        w3 = 0.1875 * 16 / 15
        self.assertAlmostEqual(r["within_A0"], w0)
        self.assertAlmostEqual(r["within_A3"], w3)
        s2d = 0.0625 * 100 / 99      # the differences are +0.25 and -0.25
        self.assertAlmostEqual(r["diff_variance"], s2d)
        spread = s2d - (w0 + w3) / 16
        self.assertAlmostEqual(r["effect_spread_variance"], spread)
        for k in (8, 16, 32):
            self.assertAlmostEqual(r["mde_points"][str(k)],
                                   round(100 * 2.8016 * math.sqrt((spread + (w0 + w3) / k) / 500), 3))
        self.assertEqual(r["K"], 32)    # an effect this uneven cannot get under 2.5 points

    def test_k_rule_picks_the_smallest_k_that_qualifies(self):
        a = {f"p{i}": [True] * 15 + [False] for i in range(50)}
        r = rule.k_rule(a, a)           # no spread, small within-problem variance
        self.assertEqual(r["effect_spread_variance"], 0.0)
        self.assertEqual(r["K"], 8)

    def test_state_rule(self):
        self.assertEqual(rule.state_rule(2, 100)["state"], "newest")
        self.assertEqual(rule.state_rule(3, 100)["state"], "cumulative")
        self.assertEqual(rule.state_rule(0, 0)["state"], "newest")


class TestRunScript(unittest.TestCase):
    SCRIPT = CODE / "scripts" / "part05_run.sh"

    def test_bash_syntax(self):
        subprocess.run(["bash", "-n", str(self.SCRIPT)], check=True)

    def test_usage_without_arguments(self):
        r = subprocess.run(["bash", str(self.SCRIPT)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("Usage", r.stdout)

    def test_checksums_match_the_preregistration(self):
        text = self.SCRIPT.read_text(encoding="utf-8")
        self.assertIn("c71991f1b8e2a62c10fcd13f4330d4a17c27508084c7122d4f5ab3e9a123e22d", text)
        self.assertIn("19328985cb6d533e304a0905682ac2ae75e94ef9b40f134a1db0d24d61493025", text)


if __name__ == "__main__":
    unittest.main()
