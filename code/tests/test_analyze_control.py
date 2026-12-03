"""Unit tests for scripts/analyze_control.py (no GPU, no PyTorch).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import analyze_control as ac  # noqa: E402


def row(env, pid, greedy, samples, tokens=100):
    return {"env": env, "problem_id": pid, "greedy_correct": greedy, "sample_correct": samples,
            "greedy_tokens": tokens}


def one_evaluation(greedy):
    return [row("math500", "p1", greedy, [True] * 2 + [False] * 6), row("math500", "p2", True, [True] * 8),
            row("curriculum", "p1", False, [])]  # the dev split shares no ids with MATH-500, but env keeps them apart


class TestSplit(unittest.TestCase):
    def test_appended_evaluations_split_where_a_problem_repeats(self):
        blocks = ac.split_evaluations(one_evaluation(False) + one_evaluation(True))
        self.assertEqual([len(b) for b in blocks], [3, 3])
        self.assertEqual([b[0]["greedy_correct"] for b in blocks], [False, True])
        self.assertEqual(len(ac.split_evaluations(one_evaluation(False))), 1)
        self.assertEqual(ac.split_evaluations([]), [])

    def test_pick_counts_from_one_and_from_the_end(self):
        blocks = [["a"], ["b"]]
        self.assertEqual(ac.pick(blocks, 1, "f"), ["a"])
        self.assertEqual(ac.pick(blocks, 2, "f"), ["b"])
        self.assertEqual(ac.pick(blocks, -1, "f"), ["b"])
        for bad in (0, 3, -3):
            with self.assertRaises(ValueError):
                ac.pick(blocks, bad, "f")


class TestCompare(unittest.TestCase):
    def test_avg_at_k_greedy_and_lengths(self):
        before = {f"p{i}": row("m", f"p{i}", i < 2, [True] * 2 + [False] * 6, 200 + i) for i in range(10)}
        after = {f"p{i}": row("m", f"p{i}", 1 <= i <= 5, [True] * (4 + i % 3) + [False] * (4 - i % 3), 100)
                 for i in range(10)}
        r = ac.compare_env(before, after)
        diffs = [(4 + i % 3) / 8 - 0.25 for i in range(10)]
        self.assertAlmostEqual(r["avg_at_k"]["diff"], sum(diffs) / 10)
        self.assertAlmostEqual(r["avg_at_k"]["before"], 0.25)
        self.assertEqual(r["avg_at_k"]["samples_per_problem"], [8])
        self.assertAlmostEqual(r["avg_at_k"]["t"], r["avg_at_k"]["diff"] / r["avg_at_k"]["se"])
        self.assertLess(r["avg_at_k"]["sign_flip_p"], 0.01)  # all ten differences positive: 2 / 2**10
        self.assertLessEqual(r["avg_at_k"]["boot_lo"], r["avg_at_k"]["diff"])
        # greedy: p2..p5 wrong -> right, p0 right -> wrong, p1 right both times
        self.assertEqual((r["greedy"]["wrong_to_right"], r["greedy"]["right_to_wrong"]), (4, 1))
        self.assertEqual((r["greedy"]["before"], r["greedy"]["after"]), (0.2, 0.5))
        self.assertEqual(r["greedy_tokens_median"], {"before": 204.5, "after": 100})  # a true median, not the upper

    def test_reach_counts_problems_solved_at_all(self):
        before = {"p": row("m", "p", False, [False] * 8), "q": row("m", "q", True, [False] * 8),
                  "r": row("m", "r", False, [True] + [False] * 7), "s": row("m", "s", True, [True] * 8)}
        after = {"p": row("m", "p", False, [True] * 2 + [False] * 6), "q": row("m", "q", False, [False] * 8),
                 "r": row("m", "r", True, [True] * 8), "s": row("m", "s", True, [True] * 8)}
        h = ac.compare_env(before, after)["reach"]
        self.assertEqual((h["pass_at_k_before"], h["pass_at_k_after"]), (0.5, 0.75))  # r, s -> p, r, s
        self.assertEqual((h["any_try_before"], h["any_try_after"]), (0.75, 0.75))  # q (greedy) counts as a try
        self.assertEqual((h["newly_reached"], h["no_longer_reached"]), (1, 1))  # p reached; q lost
        self.assertEqual((h["all_samples_right_before"], h["all_samples_right_after"]), (1, 2))

    def test_a_set_without_samples_gets_the_greedy_rows_only(self):
        r = ac.compare_env({"p": row("dev", "p", False, [])}, {"p": row("dev", "p", True, [])})
        self.assertNotIn("avg_at_k", r)
        self.assertEqual(r["greedy"]["wrong_to_right"], 1)

    def test_samples_in_one_evaluation_only_are_refused(self):
        with self.assertRaises(ValueError):
            ac.compare_env({"p": row("m", "p", False, [])}, {"p": row("m", "p", True, [True] * 8)})

    def test_problems_are_paired_by_id(self):
        before = {"p1": row("m", "p1", True, [True]), "p2": row("m", "p2", False, [False])}
        after = {"p2": row("m", "p2", True, [True]), "p3": row("m", "p3", False, [False])}
        r = ac.compare_env(before, after)
        self.assertEqual(r["problems"], 1)
        self.assertEqual(r["greedy"]["wrong_to_right"], 1)
        with self.assertRaises(ValueError):
            ac.compare_env({"p1": before["p1"]}, {"p3": after["p3"]})


class TestTrainingTrend(unittest.TestCase):
    ROWS = [{"step": s, "solve_rate": 0.2 + 0.01 * s + (0.01 if s % 2 else -0.01), "mixed_group_share": 0.7,
             "length_p50": 700 + s} for s in range(1, 21)]

    def test_blocks_halves_and_slope(self):
        r = ac.training_trend(list(reversed(self.ROWS)), block=5)  # order in the file does not matter
        self.assertEqual([(b["first"], b["last"]) for b in r["blocks"]], [(1, 5), (6, 10), (11, 15), (16, 20)])
        self.assertAlmostEqual(r["blocks"][0]["length_p50"], 703)
        self.assertEqual((r["halves"]["first"], r["halves"]["second"]), ([1, 10], [11, 20]))
        self.assertAlmostEqual(r["halves"]["second_solve_rate"] - r["halves"]["first_solve_rate"], 0.1)
        self.assertGreater(r["halves"]["t"], 5)
        self.assertAlmostEqual(r["slope"]["slope"], 0.01 - 0.1 / 665)  # the zigzag's covariance with the step: -0.1
        self.assertEqual(ac.training_trend(self.ROWS, max_step=10)["updates"], 10)

    def test_repeated_updates_and_too_few_are_refused(self):
        with self.assertRaises(ValueError):
            ac.training_trend(self.ROWS + self.ROWS[:1])
        with self.assertRaises(ValueError):
            ac.training_trend(self.ROWS[:3])


class TestMain(unittest.TestCase):
    def test_eval_picks_evaluations_from_an_appended_file_and_writes_json(self):
        with tempfile.TemporaryDirectory() as d:
            results, out = Path(d) / "eval_results.jsonl", Path(d) / "report.json"
            results.write_text("".join(json.dumps(r) + "\n" for r in one_evaluation(False) + one_evaluation(True)))
            with redirect_stdout(StringIO()) as printed:
                ac.main(["eval", str(results), str(results), "--before-eval", "1", "--json", str(out)])
            report = json.loads(out.read_text())
        self.assertEqual(report["math500"]["greedy"]["wrong_to_right"], 1)  # p1: wrong in the first, right in the last
        self.assertNotIn("avg_at_k", report["curriculum"])
        self.assertIn("McNemar", printed.getvalue())


class TestSets(unittest.TestCase):
    """The six-set comparison: each model's sets come from more than one evaluation."""

    def write(self, d, name, rows):
        path = Path(d) / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_parse_source(self):
        self.assertEqual(ac.parse_source("a.jsonl"), (Path("a.jsonl"), -1))
        self.assertEqual(ac.parse_source("a.jsonl@2"), (Path("a.jsonl"), 2))
        self.assertEqual(ac.parse_source("a.jsonl@-1"), (Path("a.jsonl"), -1))
        self.assertEqual(ac.parse_source("x@y/a.jsonl"), (Path("x@y/a.jsonl"), -1))  # an @ in a folder name

    def test_merge_takes_each_set_from_its_one_source_and_leaves_out_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            a = self.write(d, "a.jsonl", [row("s1", "p", False, [False] * 8), row("dev", "p", False, []),
                                          row("s1", "p", True, [True] * 8), row("dev", "p", True, [])])
            b = self.write(d, "b.jsonl", [row("s2", "q", True, [True] * 8), row("dev", "p", True, [])])
            merged = ac.merge_sets([(a, 2), (b, -1)], ["s1", "s2"])
            self.assertEqual(sorted(merged), ["s1", "s2"])  # the dev split in both files is not asked for
            self.assertTrue(merged["s1"]["p"]["greedy_correct"])  # evaluation 2 of a.jsonl
            with self.assertRaises(ValueError):
                ac.merge_sets([(a, 1), (a, 2)], ["s1"])  # one set from two sources
            with self.assertRaises(ValueError):
                ac.merge_sets([(a, 1)], ["s1", "s2"])  # a set from none

    def test_set_means_and_their_standard_errors(self):
        report = {"a": {"problems": 100, "avg_at_k": {"before": 0.2, "after": 0.4, "se": 0.03}},
                  "b": {"problems": 300, "avg_at_k": {"before": 0.1, "after": 0.2, "se": 0.04}}}
        m = ac.set_means(report)
        self.assertEqual((m["sets"], m["problems"]), (["a", "b"], 400))
        u, p = m["unweighted"], m["pooled"]
        self.assertAlmostEqual(u["before"], 0.15)
        self.assertAlmostEqual(u["diff"], 0.15)
        self.assertAlmostEqual(u["se"], 0.025)  # sqrt((0.03 / 2)^2 + (0.04 / 2)^2)
        self.assertAlmostEqual(u["t"], 6.0)
        self.assertAlmostEqual(p["before"], 0.125)  # 0.25 x 0.2 + 0.75 x 0.1
        self.assertAlmostEqual(p["diff"], 0.125)
        self.assertAlmostEqual(p["se"], (0.0075 ** 2 + 0.03 ** 2) ** 0.5)
        with self.assertRaises(ValueError):
            ac.set_means({"dev": {"problems": 5, "greedy": {}}})

    def test_identical_greedy_texts_are_counted(self):
        before = {"p": {**row("m", "p", True, []), "greedy_response": "x"},
                  "q": {**row("m", "q", True, []), "greedy_response": "y"}}
        after = {"p": {**row("m", "p", True, []), "greedy_response": "x"},
                 "q": {**row("m", "q", False, []), "greedy_response": "z"}}
        self.assertEqual(ac.compare_env(before, after)["greedy"]["same_text"], 1)
        self.assertNotIn("same_text", ac.compare_env({"p": row("m", "p", 1, [])}, {"p": row("m", "p", 1, [])})["greedy"])

    def test_main_sets_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            base_a = self.write(d, "base_a.jsonl", [row("s1", "p", False, [False] * 8)])
            base_b = self.write(d, "base_b.jsonl", [row("s2", "q", False, [True] + [False] * 7)])
            run = self.write(d, "run.jsonl", [row("s1", "p", False, [False] * 8), row("s1", "p", True, [True] * 8)])
            final_b = self.write(d, "final_b.jsonl", [row("s2", "q", True, [True] * 4 + [False] * 4)])
            out = Path(d) / "sets.json"
            with redirect_stdout(StringIO()) as printed:
                ac.main(["sets", "--before", str(base_a), "--before", str(base_b), "--after", f"{run}@2",
                         "--after", str(final_b), "--sets", "s1,s2", "--json", str(out)])
            report = json.loads(out.read_text())
        self.assertEqual(sorted(report["per_set"]), ["s1", "s2"])
        self.assertAlmostEqual(report["means"]["unweighted"]["after"], (1.0 + 0.5) / 2)
        self.assertAlmostEqual(report["means"]["unweighted"]["before"], (0.0 + 0.125) / 2)
        self.assertIn("mean of the 2 sets", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
