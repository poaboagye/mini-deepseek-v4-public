"""Unit tests for Part 05's exploratory analyses (scripts/analyze_part05_explore.py and
scripts/analyze_part05_invented.py) on synthetic data whose answers are known: the ICC and effective sample size,
Wald against Wilson, pass@k and pass^k at k = K, the majority vote, the one-run-against-a-baseline check, the variance
parts of an effect, and how an invented output is matched against a real one.

Run from code/:  python -m unittest tests.test_part05_explore
"""
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import analyze_part05_explore as ex  # noqa: E402
import analyze_part05_invented as inv  # noqa: E402


def records(rows: dict[str, list[bool]], greedy: dict[str, bool] | None = None) -> dict[str, dict]:
    return {k: {"sample_correct": v, "greedy_correct": (greedy or {}).get(k, v[0])} for k, v in rows.items()}


class TestOneArm(unittest.TestCase):
    def test_all_or_nothing_problems_count_once(self):
        r = records({f"p{i}": [i % 2 == 0] * 8 for i in range(40)})
        c = ex.components(r)
        self.assertAlmostEqual(c["icc"], 1.0)
        self.assertAlmostEqual(c["design_effect"], 8.0)
        self.assertAlmostEqual(c["n_eff"], 40.0)
        self.assertAlmostEqual(c["mean"], 0.5)

    def test_wald_leaves_the_range_where_wilson_does_not(self):
        keys = [f"p{i}" for i in range(43)]
        r = records({k: [True] * 8 for k in keys}, {k: i >= 2 for i, k in enumerate(keys)})
        g = ex.greedy_interval(r, keys)
        self.assertEqual((g["right"], g["n"]), (41, 43))
        self.assertGreater(g["wald_hi"], 1.0)
        self.assertLessEqual(g["wilson_hi"], 1.0)

    def test_pass_curves_at_k_equal_to_samples(self):
        r = records({"a": [True] * 4, "b": [True, False, False, False], "c": [False] * 4})
        last = ex.pass_curves(r)[-1]
        self.assertEqual(last["k"], 4)
        self.assertAlmostEqual(last["pass_at_k"], 2 / 3)     # a and b have at least one right
        self.assertAlmostEqual(last["pass_hat_k"], 1 / 3)    # only a has all four right

    def test_majority_vote(self):
        def t(sample, text, correct):
            return {"sample": sample, "model_text": text, "correct": correct}
        problems = {"p": [t(0, "\\boxed{7}", True), t(1, "\\boxed{7}", True), t(2, "\\boxed{9}", False),
                          t(3, "\\boxed{9}", False)]}
        votes = ex.majority(problems, ks=(1, 2, 4))
        self.assertAlmostEqual(votes["1"], 0.5)
        self.assertAlmostEqual(votes["4"], 1.0)              # a 2-2 tie goes to the answer that appears first
        self.assertAlmostEqual(votes["2"], 5 / 6)            # 6 pairs: 1 of 7-7, 4 mixed (the first wins), 1 of 9-9

    def test_new_run_against_a_baseline(self):
        r = records({f"p{i}": [(i + j) % 3 == 0 for j in range(8)] for i in range(30)})
        c = ex.ci_vs_pi(r)
        self.assertEqual(c["checks"], 56 * 3)                # 5 of 8 runs as the baseline, then 1 of the other 3
        self.assertLessEqual(c["share_outside_pi"], c["share_outside_ci"])


class TestEffects(unittest.TestCase):
    def test_measured_se_at_full_k_is_the_paired_se(self):
        before = records({f"p{i}": [j < (i % 5) for j in range(8)] for i in range(50)})
        after = records({f"p{i}": [j < (i % 5) + 2 for j in range(8)] for i in range(50)})
        parts = ex.effect_parts(before, after)
        self.assertAlmostEqual(parts["measured_se"]["8"], ex.compare(before, after)["se_paired"])
        self.assertGreaterEqual(parts["effect_spread_variance"], 0.0)

    def test_holm_counts(self):
        tests = {"a": {"sign_flip_p": 0.001}, "b": {"sign_flip_p": 0.02}, "c": {"sign_flip_p": 0.4}}
        h = ex.holm_counts(tests)
        self.assertEqual((h["significant_uncorrected"], h["significant_holm"], h["significant_bonferroni"]), (2, 2, 1))


class TestGapByFinish(unittest.TestCase):
    def test_parts_add_up_to_the_difference(self):
        def traj(pid, sample, finish, correct):
            return {"problem_id": pid, "sample": sample, "finish": finish, "correct": correct}
        a1 = [traj("p", 0, "eos", True), traj("p", 1, "eos", False), traj("q", 0, "call_limit", False),
              traj("q", 1, "call_limit", False), traj("q", "greedy", "call_limit", False)]
        a3 = [traj("p", 0, "eos", True), traj("p", 1, "eos", False), traj("q", 0, "eos", True),
              traj("q", 1, "eos", False), traj("q", "greedy", "eos", True)]
        parts = ex.gap_by_finish(a1, a3)
        self.assertEqual(parts["eos"]["samples"], 2)
        self.assertEqual(parts["call_limit"]["samples"], 2)                  # greedy left out
        self.assertAlmostEqual(parts["eos"]["contribution"], 0.0)
        self.assertAlmostEqual(parts["call_limit"]["contribution"], 0.25)
        self.assertAlmostEqual(parts["call_limit"]["after_right"], 0.5)
        self.assertAlmostEqual(sum(x["contribution"] for x in parts.values()), 2 / 4 - 1 / 4)


class TestInventedOutputs(unittest.TestCase):
    def test_agree(self):
        self.assertTrue(inv.agree("8", " 8\n"))
        self.assertTrue(inv.agree("0.5", "0.50000000001"))
        self.assertTrue(inv.agree("[1, 2, 3]", "[1,  2,  3]"))
        self.assertFalse(inv.agree("1/2", "0.5"))
        self.assertFalse(inv.agree("41", "42"))
        self.assertFalse(inv.agree("yes", "no"))

    def test_pairs_are_found_in_the_model_text(self):
        text = ("First.\n```python\nprint(2 ** 3)\n```\n```output\n8\n```\nThen.\n```python\nx = 1\nprint(x)\n```\n"
                "```output\n1\n```\nSo \\boxed{8}.")
        self.assertEqual(inv.PAIR.findall(text), [("print(2 ** 3)\n", "8\n"), ("x = 1\nprint(x)\n", "1\n")])

    def test_same_start(self):
        a0 = {"segments": [{"text": "Think.\n```python\nprint(1)\n```\n```output\n2\n```\nSo \\boxed{2}."}]}
        stop = lambda text: {"segments": [{"text": text, "stop_reason": "```output"}]}  # noqa: E731
        done = lambda text: {"segments": [{"text": text, "stop_reason": None}]}  # noqa: E731
        self.assertTrue(inv.same_start(a0, stop("Think.\n```python\nprint(1)\n```")))
        self.assertFalse(inv.same_start(a0, stop("Thinks.\n```python\nprint(1)\n```")))   # drifted before the block
        self.assertFalse(inv.same_start(a0, stop("Think.")))                                # stopped somewhere else
        plain = {"segments": [{"text": "Plain. \\boxed{3}"}]}
        self.assertTrue(inv.same_start(plain, done("Plain. \\boxed{3}\n")))
        self.assertFalse(inv.same_start(plain, done("Plain. \\boxed{4}")))


if __name__ == "__main__":
    unittest.main()
