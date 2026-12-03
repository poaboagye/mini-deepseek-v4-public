"""Unit tests for scripts/build_learnable_tier.py (B5c's learnable medium tier) and its filter config.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import build_learnable_tier as blt  # noqa: E402
from rl.curriculum_data import question_hash  # noqa: E402


def item(q: str, answer: str = "3") -> str:
    return json.dumps({"question": q, "answer": answer, "numeric": True, "source": "svamp", "tier": "medium"})


class TestBuildLearnableTier(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.src, self.out, self.results = root / "src", root / "out", root / "eval_results.jsonl"
        self.src.mkdir()
        self.qs = ["Tom has 2 apples. He gets 1 more. How many?", "A train goes 60 miles in 2 hours. Speed?",
                   "Sam had 5 pens and lost 5. How many are left?"]
        (self.src / "medium.jsonl").write_text("\n".join(item(q) for q in self.qs) + "\n", encoding="utf-8")
        (self.src / "easy.jsonl").write_text(item("1 + 1?") + "\n", encoding="utf-8")
        (self.src / "gsm8k_test.jsonl").write_text(item("2 + 2?") + "\n", encoding="utf-8")
        rows = [
            {"env": "medium_filter", "problem_id": question_hash(self.qs[0]), "sample_correct": [True] + [False] * 15},
            {"env": "medium_filter", "problem_id": question_hash(self.qs[1]), "sample_correct": [False] * 16},
            {"env": "medium_filter", "problem_id": question_hash(self.qs[2]), "sample_correct": [True] * 16},
            {"env": "curriculum", "problem_id": question_hash(self.qs[1]), "sample_correct": [True, False]},
        ]
        self.results.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_keeps_only_mixed_problems_verbatim_and_copies_the_rest(self):
        self.assertEqual(blt.main([str(self.results), str(self.src), str(self.out)]), 0)
        kept = (self.out / "medium.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(kept, [item(self.qs[0])])  # 1 of 16 right: kept; all wrong and all right: dropped
        for name in ("easy.jsonl", "gsm8k_test.jsonl"):
            self.assertEqual((self.out / name).read_text(encoding="utf-8"),
                             (self.src / name).read_text(encoding="utf-8"))
        m = json.loads((self.out / "learnable_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((m["kept"], m["tier_lines"], m["all_wrong"], m["all_right"], m["samples"]),
                         (1, 3, 1, 1, [16]))  # the other env's row is ignored

    def test_refuses_an_existing_output_folder(self):
        self.out.mkdir()
        self.assertEqual(blt.main([str(self.results), str(self.src), str(self.out)]), 1)

    def test_no_rows_for_the_env_is_an_error(self):
        self.assertEqual(blt.main([str(self.results), str(self.src), str(self.out), "--env", "other"]), 1)
        self.assertFalse(self.out.exists())


class TestFilterConfig(unittest.TestCase):
    def test_filter_config_reads_the_medium_tier_with_16_samples(self):
        import yaml
        rl = CODE / "rl"
        cfg = yaml.safe_load((rl / "medium_filter_env.yaml").read_text(encoding="utf-8"))
        medium = yaml.safe_load((rl / "curriculum_env_medium.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg[0], medium[0])  # the rollout agent is the main run's
        args = cfg[1]["agent_args"]
        self.assertEqual((cfg[1]["agent_type"], args["test_file"], args["eval_samples"], args["name"]),
                         ("HeldOutTestAgent", "medium.jsonl", 16, "medium_filter"))
        self.assertTrue(cfg[1]["evaluation_only"])


if __name__ == "__main__":
    unittest.main()
