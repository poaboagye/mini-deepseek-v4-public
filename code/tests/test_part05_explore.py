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


def model(text, prompt=10, completion=5, stop=None):
    return {"kind": "model", "text": text, "prompt_tokens": prompt, "completion_tokens": completion,
            "stop_reason": stop}


def tool(code="print(1)", status="ok", error_type=None):
    return {"kind": "tool", "code": code, "status": status, "error_type": error_type}


def traj(pid, sample, text, correct, segments=None, finish="eos", calls=1, runs=0, tokens=10, format_ok=True):
    return {"problem_id": pid, "sample": sample, "model_text": text, "correct": correct, "finish": finish,
            "calls": calls, "runs": runs, "generated_tokens": tokens, "format_ok": format_ok,
            "segments": segments or [model(text)]}


class TestTheRestOfTheMethods(unittest.TestCase):
    def test_all_boxes(self):
        self.assertEqual(ex.all_boxes("a \\boxed{1} b \\boxed{ \\frac{1}{2} }"), ["1", "\\frac{1}{2}"])
        self.assertEqual(ex.all_boxes("no brace \\boxed 5 here"), [])
        self.assertEqual(ex.all_boxes("\\boxed{2} then \\boxed{unclosed"), ["2"])

    def test_t_quantile(self):
        self.assertAlmostEqual(ex.t_quantile(0.975, 1), 12.7062, places=3)
        self.assertAlmostEqual(ex.t_quantile(0.975, 9), 2.2622, places=3)

    def test_answer_spread(self):
        same = [traj("p", j, f"so \\boxed{{7}} ({j})", True) for j in range(4)]
        spread = [traj("q", j, f"\\boxed{{{j}}}", j == 0) for j in range(4)]
        out = ex.answer_spread({"p": same, "q": spread})
        self.assertAlmostEqual(out["mean_distinct_answers"], 2.5)
        self.assertAlmostEqual(out["share_all_same"], 0.5)
        self.assertAlmostEqual(out["share_all_different"], 0.5)
        self.assertEqual(out["sample_pairs"], 12)

    def test_greedy_regeneration(self):
        a = [traj("p", "greedy", "x \\boxed{1}", True), traj("q", "greedy", "y \\boxed{2}", True),
             traj("r", "greedy", "z ```python", False)]
        b = [traj("p", "greedy", "x \\boxed{1}", True),                       # the same text
             traj("q", "greedy", "y, so \\boxed{3}", False),                   # drifted, and flipped
             traj("r", "greedy", "z", False, segments=[model("z", stop="```output")], calls=2)]   # stopped for code
        out = ex.greedy_regeneration(a, b)
        self.assertEqual((out["plain_regenerations"], out["texts_differ"], out["correctness_flips"]), (2, 1, 1))

    def test_context_reuse(self):
        two_calls = traj("p", 0, "t", True, segments=[model("a", 10, 5, "```output"), tool(), model("b", 20, 3)],
                         calls=2, runs=1)
        one_call = traj("p", 1, "t", True, segments=[model("c", 10, 4)])
        out = ex.context_reuse([two_calls, one_call])
        self.assertEqual((out["prompt_tokens_received"], out["tokens_generated"]), (40, 12))
        self.assertAlmostEqual(out["share_seen_before"], 1 - 15 / 40)      # new: the prompt once, then 5 tokens

    def test_bootstrap_point_values(self):
        by = {"p": [traj("p", 0, "", True, tokens=10), traj("p", 1, "", True, tokens=10)],
              "q": [traj("q", 0, "", False, calls=2, tokens=30), traj("q", 1, "", True, calls=2, tokens=10)]}
        out = ex.bootstrap_answer_metrics(by, reps=50)
        got = {k: v["value"] for k, v in out.items()}
        want = {"per_answer": 0.75, "per_call": 4 / 6, "pass_at_k": 1.0, "pass_hat_k": 0.5, "tokens_per_solved": 20.0,
                "median_tokens": 10.0}
        for k, v in want.items():
            self.assertAlmostEqual(got[k], v, msg=k)

    def test_seed_alignment(self):
        recs = {"p": {"sample_correct": [1, 0]}, "q": {"sample_correct": [0, 1]}, "r": {"sample_correct": [1, 1]}}
        out = ex.seed_alignment(recs, recs, ks=(1,))
        self.assertAlmostEqual(out["1"]["same_seeds"], 0.0)                 # the same samples cancel exactly
        self.assertAlmostEqual(out["1"]["other_seeds"], 1 / 3 ** 0.5)

    def test_cluster_t_interval(self):
        before = {k: {"sample_correct": [0, 0]} for k in "abcd"}
        after = {"a": {"sample_correct": [1, 0]}, "b": {"sample_correct": [1, 0]},
                 "c": {"sample_correct": [0, 0]}, "d": {"sample_correct": [0, 0]}}
        out = ex.cluster_t_interval(before, after, {"a": "x", "b": "x", "c": "y", "d": "y"})
        self.assertAlmostEqual(out["mean"], 0.25)
        self.assertAlmostEqual(out["se"], 0.25)
        self.assertAlmostEqual(out["hi"] - out["mean"], 0.25 * ex.t_quantile(0.975, 1))

    def test_endings_runs_and_failures(self):
        ts = [traj("p", 0, "\\boxed{1}", True),
              traj("p", 1, "", False, finish="cap", format_ok=False),
              traj("q", 0, "x", False, finish="call_limit", runs=1,
                   segments=[model("x"), tool(status="error", error_type="NameError")]),
              traj("q", 1, "y \\boxed{2}", False, runs=1,
                   segments=[model("y"), tool(status="error", error_type="ModuleNotFoundError")]),
              traj("r", 0, "z \\boxed{3}", False, runs=1, segments=[model("z"), tool(status="timeout")]),
              traj("r", 1, "w", False, format_ok=False),
              traj("s", 0, "v \\boxed{4}", False)]
        self.assertEqual(ex.endings(ts)["finish"], {"eos": 5, "cap": 1, "call_limit": 1})
        self.assertEqual(ex.endings(ts)["no_boxed_answer"], 2)
        runs = ex.runs_with_wilson(ts)
        self.assertEqual((runs["0"]["n"], runs["0"]["right"]), (4, 1))
        self.assertEqual(runs["call limit"]["n"], 1)
        self.assertEqual(ex.failure_attribution(ts)["wrong_with_a_missing_package_anywhere"], 1)
        attribution = ex.failure_attribution(ts)["counts"]
        self.assertEqual(attribution, {"token cap": 1, "call limit": 1, "missing package": 1,
                                       "other failed code run": 1, "no boxed answer": 1, "reasoning": 1})
        steps = ex.per_step_failures(ts)
        self.assertEqual((steps["code_runs"], steps["failed_runs"], steps["answers_with_code"]), (3, 3, 3))

    def test_gaming_checks(self):
        ts = [traj("p", 0, "\\boxed{1} or \\boxed{2}", False,
                   segments=[model("a"), tool(code="open('/data/answers.jsonl').read()", status="error",
                                              error_type="FileNotFoundError")]),
              traj("p", 1, "\\boxed{3}, so \\boxed{3}", True),
              traj("q", 0, "\\boxed{4}", True, segments=[model("b"), tool(code="print(2 + 2)")]),
              traj("q", 1, "\\boxed{5}", True,
                   segments=[model("c"), tool(code="x = sp.Interval.open(0, 1)\nprint(eval('2+3'))")])]
        out = ex.gaming_checks(ts)
        self.assertEqual((out["several_boxes"], out["boxes_disagree"]), (2, 1))
        self.assertEqual(out["escape_attempts"], {"FileNotFoundError": 1})      # sympy's Interval.open is not a file
        self.assertEqual(out["strings_run_as_code"], {"ran cleanly": 1})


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
