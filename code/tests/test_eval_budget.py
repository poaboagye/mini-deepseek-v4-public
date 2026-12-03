"""Unit tests for scripts/eval_budget.py (decision E).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import eval_budget as eb  # noqa: E402

SIZES = {"gsm8k_test.jsonl": 1319, "math_test.jsonl": 4981, "mawps_test.jsonl": 520, "multiarith_test.jsonl": 180,
         "asdiv_test.jsonl": 407, "svamp_test.jsonl": 300}


class TestPlan(unittest.TestCase):
    def test_smallest_sets_first_within_the_budget(self):
        # 0.01 s per generation, 9 per problem: SVAMP's 100 extra problems cost 9 s, ASDiv 18.6 s, MAWPS 28.8 s,
        # GSM8K 100.7 s, MATH 430 s; 60 s of start-up.
        chosen = eb.choose_full_sets(SIZES, 0.01, 60.0, 120.0, 9)
        self.assertEqual(chosen, ["svamp_test.jsonl", "asdiv_test.jsonl", "mawps_test.jsonl"])
        self.assertEqual(eb.choose_full_sets(SIZES, 0.01, 60.0, 50.0, 9), [])  # not even the start-up fits
        everything = eb.choose_full_sets(SIZES, 0.01, 60.0, 10_000.0, 9)
        self.assertNotIn("multiarith_test.jsonl", everything)  # already whole in the subset pass
        self.assertEqual(len(everything), 5)

    def test_config_keeps_the_curriculum_agent(self):
        config = [{"agent_type": "CurriculumMathAgent", "agent_args": {}},
                  {"agent_type": "HeldOutTestAgent", "agent_args": {"test_file": "gsm8k_test.jsonl"}},
                  {"agent_type": "HeldOutTestAgent", "agent_args": {"test_file": "svamp_test.jsonl"}}]
        kept = eb.config_with(config, ["svamp_test.jsonl"])
        self.assertEqual([e["agent_type"] for e in kept], ["CurriculumMathAgent", "HeldOutTestAgent"])
        self.assertEqual(eb.held_out_files(config), ["gsm8k_test.jsonl", "svamp_test.jsonl"])

    def test_dry_run_writes_the_plan(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cur = root / "cur"
            cur.mkdir()
            for f, n in (("gsm8k_test.jsonl", 1319), ("svamp_test.jsonl", 300)):
                (cur / f).write_text("{}\n" * n)
            cfg = root / "env.yaml"
            cfg.write_text("- {agent_type: CurriculumMathAgent, agent_args: {}}\n"
                           "- {agent_type: HeldOutTestAgent, agent_args: {test_file: gsm8k_test.jsonl, eval_samples: 8}}\n"
                           "- {agent_type: HeldOutTestAgent, agent_args: {test_file: svamp_test.jsonl, eval_samples: 8}}\n")
            rc = eb.main(["--name", "e", "--ckpt", "/c", "--config", str(cfg), "--budget-min", "15", "--runs",
                          str(root), "--curriculum-dir", str(cur), "--dry-run", "--subset-s", "300"])
            self.assertEqual(rc, 0)
            plan = json.loads((root / "e_budget.json").read_text())
            self.assertEqual(plan["samples_per_problem"], 9)
            self.assertIn("svamp_test.jsonl", plan["full_sets_chosen"])
            self.assertTrue((root / "e_full_env.yaml").exists())


if __name__ == "__main__":
    unittest.main()
