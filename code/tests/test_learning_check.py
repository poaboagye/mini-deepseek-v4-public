"""Unit tests for scripts/learning_check.py (the rehearsal's GSPO learning test).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import learning_check as lc  # noqa: E402
from rl.rewards import RewardConfig, overlong_penalty  # noqa: E402


def write_run(root: Path, name: str, overlong_share_by_step, seed: int, format_share: float = 0.2) -> Path:
    """A run whose answers run past 1,024 tokens with the given share per step (8 groups of 8 answers per step)."""
    rng, cfg = random.Random(seed), RewardConfig()
    run = root / name
    run.mkdir()
    rows = []
    for step, share in enumerate(overlong_share_by_step, start=1):
        for group in range(8):
            for _ in range(8):
                tokens = rng.randint(1100, 1500) if rng.random() < share else rng.randint(40, 300)
                fmt = rng.random() < format_share
                reward = 0.0 + (cfg.format_bonus if fmt else 0.0) + overlong_penalty(tokens, cfg.max_tokens,
                                                                                      cfg.cache_tokens)
                rows.append({"step": step, "group": group, "reward": reward, "tokens": tokens, "correct": False})
    (run / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run


class TestLearningCheck(unittest.TestCase):
    def test_per_answer_recovers_the_format_bonus_and_the_overlong_flag(self):
        cfg = RewardConfig()
        a = lc.per_answer({"reward": 0.1 - 1.0, "tokens": 1200, "correct": False}, cfg)
        self.assertEqual((a["overlong"], a["format"]), (1.0, 1.0))
        b = lc.per_answer({"reward": 0.0, "tokens": 100, "correct": False}, cfg)
        self.assertEqual((b["overlong"], b["format"]), (0.0, 0.0))
        c = lc.per_answer({"reward": 1.0 + 0.1, "tokens": 100, "correct": True}, cfg)
        self.assertEqual(c["format"], 1.0)

    def test_a_falling_overlong_share_is_learning_and_a_flat_one_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            learn = write_run(root, "learn", [0.30 - 0.018 * s for s in range(16)], seed=1)  # 0.30 -> 0.03
            ctl = write_run(root, "ctl", [0.30] * 16, seed=2)
            flat = write_run(root, "flat", [0.30] * 16, seed=3)
            cfg = RewardConfig()
            good = lc.verdict(lc.summarize(lc.load_steps(learn), 4, cfg), lc.summarize(lc.load_steps(ctl), 4, cfg))
            none = lc.verdict(lc.summarize(lc.load_steps(flat), 4, cfg), lc.summarize(lc.load_steps(ctl), 4, cfg))
        self.assertTrue(good["learned"], good["summary"])
        self.assertTrue(good["overlong"]["in_reward_direction"])
        self.assertFalse(none["learned"], none["summary"])

    def test_a_cut_off_last_line_and_a_short_last_step_are_skipped(self):
        # The rehearsal's control run stopped mid-write: 16 full steps, then a few rows of step 17 and half a line.
        with tempfile.TemporaryDirectory() as d:
            run = write_run(Path(d), "ctl", [0.3] * 16, seed=7)
            with open(run / "rollouts.jsonl", "a") as f:
                f.write(json.dumps({"step": 17, "group": 0, "reward": 0.0, "tokens": 50, "correct": False}) + "\n")
                f.write('{"step": 17, "group": 0, "reward": 0.0, "question": "Tom has')
            report = {}
            steps = lc.load_steps(run, report)
        self.assertEqual((len(steps), report["unparsed_lines"], report["short_steps_dropped"]), (16, 1, {17: 1}))

    def test_a_raw_next_line_character_inside_an_answer_is_not_a_line_break(self):
        # The rehearsal's rows hold the tiny model's text; json.dumps(ensure_ascii=False) leaves U+0085 raw, and
        # str.splitlines() splits on it (the control run's 1,024 rows read as 1,027 pieces).
        with tempfile.TemporaryDirectory() as d:
            run = write_run(Path(d), "r", [0.3] * 8, seed=8)
            rows = [json.loads(l) for l in (run / "rollouts.jsonl").read_text().split("\n") if l.strip()]
            rows[5]["response"] = "seven\u0085eight nine"
            (run / "rollouts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                encoding="utf-8")
            report = {}
            steps = lc.load_steps(run, report)
        self.assertEqual((len(steps), report["unparsed_lines"], report["short_steps_dropped"]), (8, 0, {}))
        self.assertEqual(sum(len(v) for v in steps.values()), 8 * 64)

    def test_command_line_and_too_few_steps(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            learn = write_run(root, "learn", [0.3] * 8, seed=4)
            ctl = write_run(root, "ctl", [0.3] * 8, seed=5)
            out = root / "lc.json"
            self.assertEqual(lc.main(["--test", str(learn), "--control", str(ctl), "--json", str(out)]), 0)
            self.assertIn("verdict", json.loads(out.read_text()))
            short = write_run(root, "short", [0.3] * 5, seed=6)
            with self.assertRaises(ValueError):
                lc.summarize(lc.load_steps(short), 4, RewardConfig())


if __name__ == "__main__":
    unittest.main()
