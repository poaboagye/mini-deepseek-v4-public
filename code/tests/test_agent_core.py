"""Unit tests for rl.agent_core (the curriculum RL environment behind the Megatron agent).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, so the tests run from any directory

from rl.agent_core import LATEX_FLAGGED, CurriculumCore, flagged_hashes, prompt_for  # noqa: E402
from rl.curriculum_data import TIER_ORDER, question_hash  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REAL_CURRICULUM = REPO / "data" / "curriculum"
GOOD = "<think>\n2 + 3 = 5\n</think>\n<answer>5</answer>"
BAD = "<think>\n2 + 3 = 6\n</think>\n<answer>6</answer>"


def write_tiers(root: Path, per_tier: int = 300) -> None:
    for tier in ("warmup", "easy", "medium", "hard"):
        with (root / f"{tier}.jsonl").open("w", encoding="utf-8") as f:
            for i in range(per_tier):
                f.write(json.dumps({"question": f"{tier} problem {i}: what is 2 + 3?", "answer": "5",
                                    "numeric": True, "source": "test", "tier": tier}) + "\n")


class TestCore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_tiers(self.root)
        self.flagged = self.root / "flagged.json"
        self.flagged.write_text(json.dumps({"hard.jsonl": [{"question_sha1": question_hash("hard problem 7: what is 2 + 3?")}]}))

    def tearDown(self):
        self.tmp.cleanup()

    def core(self, **kw):
        return CurriculumCore(self.root, exclusions=self.flagged, **kw)

    def test_flagged_problem_is_dropped_from_training_and_dev(self):
        c = self.core()
        self.assertEqual(c.excluded, 1)
        everything = c.train_tiers["hard"] + c.dev_tiers["hard"]
        self.assertEqual(len(everything), 299)
        self.assertNotIn("hard problem 7: what is 2 + 3?", {it.question for it in everything})

    def test_dev_split_is_small_disjoint_and_repeatable(self):
        a, b = self.core(), self.core()
        for tier in ("warmup", "easy", "medium", "hard"):
            train = {it.question for it in a.train_tiers[tier]}
            dev = {it.question for it in a.dev_tiers[tier]}
            self.assertFalse(train & dev)
            self.assertLess(len(dev), 0.06 * (len(train) + len(dev)))
            self.assertEqual(dev, {it.question for it in b.dev_tiers[tier]})

    def test_prompt_is_the_sft_user_turn_and_training_never_samples_dev(self):
        c = self.core()
        dev = {it.question for it in c.dev_items()}
        for _ in range(500):
            prompt, golden = c.next_problem()
            self.assertEqual(prompt, prompt_for(golden["question"]))
            self.assertEqual(prompt, golden["question"] + "\n")
            self.assertNotIn(golden["question"], dev)
            self.assertEqual(golden["problem_id"], question_hash(golden["question"]))

    def test_validation_walks_the_dev_split_in_order(self):
        c = self.core()
        n = len(c.dev_items())
        first = [c.next_problem(validation=True)[1]["question"] for _ in range(n)]
        second = [c.next_problem(validation=True)[1]["question"] for _ in range(n)]
        self.assertEqual(first, [it.question for it in c.dev_items()])
        self.assertEqual(first, second)

    def test_scoring_uses_our_reward(self):
        c = self.core()
        golden = {"answer": "5", "numeric": True}
        good, bad = c.score(GOOD, golden, num_tokens=20), c.score(BAD, golden, num_tokens=20)
        self.assertTrue(good.correct and good.format_ok)
        self.assertAlmostEqual(good.reward, 1.1)
        self.assertFalse(bad.correct)
        self.assertAlmostEqual(bad.reward, 0.1)
        self.assertLess(c.score(GOOD, golden, num_tokens=1000).reward, good.reward)  # the overlong penalty

    def test_controller_moves_harder_after_50_all_correct_steps(self):
        c = self.core(rollouts_per_step=8)
        start = c.curriculum.position
        for _ in range(8 * 49):
            c.observe(True)
        self.assertEqual(c.curriculum.position, start)  # 49 steps: not yet
        for _ in range(8):
            c.observe(True)
        self.assertEqual(c.steps_recorded, 50)
        self.assertEqual(c.curriculum.position, start + 0.5)
        self.assertEqual(c.state()["position"], start + 0.5)


class TestStepSummary(unittest.TestCase):
    @staticmethod
    def rec(group, correct, tokens, answer, logp=0.5, tier="easy"):
        from rl.agent_core import RolloutRecord
        return RolloutRecord(group=group, problem_id=f"p{group}", tier=tier, correct=correct,
                             reward=1.1 if correct else 0.1, tokens=tokens, answer=answer, mean_neg_logp=logp)

    def test_group_and_length_statistics(self):
        from rl.agent_core import step_summary
        records = [self.rec(0, True, 10, "5"), self.rec(0, True, 12, "5"), self.rec(0, False, 30, "6"),
                   self.rec(0, False, 40, "7"), *[self.rec(1, False, 50, "9") for _ in range(4)]]
        s = step_summary(records)
        self.assertEqual((s["rollouts"], s["groups"]), (8, 2))
        self.assertAlmostEqual(s["solve_rate"], 0.25)
        self.assertAlmostEqual(s["group_coverage"], 0.5)
        self.assertAlmostEqual(s["all_correct_share"], 0.0)
        self.assertAlmostEqual(s["mixed_group_share"], 0.5)
        self.assertAlmostEqual(s["groups_skipped_share"], 0.5)
        self.assertEqual((s["mixed_correct_length_p50"], s["mixed_wrong_length_p50"]), (12.0, 40.0))  # upper medians
        self.assertEqual(s["mixed_wrong_minus_correct_length"], 28.0)
        self.assertAlmostEqual(s["answers_per_group"], (3 + 1) / 2)  # {5, 6, 7} and {9}
        self.assertAlmostEqual(s["answer_spread"], 0.5)
        self.assertEqual(s["length_max"], 50.0)
        self.assertAlmostEqual(s["length_mean"], (10 + 12 + 30 + 40 + 4 * 50) / 8)

    def test_group_advantages_match_megatron(self):
        from rl.agent_core import group_advantages
        recs = [self.rec(0, False, 10, "1"), self.rec(0, True, 10, "2"), self.rec(1, True, 10, "3"),
                self.rec(1, True, 10, "3")]
        recs[0] = recs[0].__class__(**{**recs[0].__dict__, "reward": -1.0})
        recs[1] = recs[1].__class__(**{**recs[1].__dict__, "reward": 1.0})
        adv = group_advantages(recs)  # Megatron's docstring example: [[-1, 1], [4, 4]] -> ~[-1, 1, 0, 0]
        self.assertAlmostEqual(adv[0], -1.0, places=3)
        self.assertAlmostEqual(adv[1], 1.0, places=3)
        self.assertEqual(adv[2:], [0.0, 0.0])  # group 1 is all correct: filtered by correctness
        wrong = [self.rec(0, False, 10, "1"), self.rec(0, False, 900, "2")]
        wrong[1] = wrong[1].__class__(**{**wrong[1].__dict__, "reward": -0.5})  # rewards differ (length penalty)
        self.assertEqual(group_advantages(wrong), [0.0, 0.0])
        self.assertNotEqual(group_advantages(wrong, filter_by_correctness=False), [0.0, 0.0])

    def test_distinct_texts_per_group(self):
        from rl.agent_core import RolloutRecord, step_summary
        mk = lambda g, h: RolloutRecord(group=g, problem_id="p", tier="easy", correct=False, reward=0.0, tokens=5,
                                        answer="1", mean_neg_logp=0.1, response_sha1=h)  # noqa: E731
        s = step_summary([mk(0, "a"), mk(0, "a"), mk(0, "b"), mk(1, "c")])
        self.assertAlmostEqual(s["distinct_texts_per_group"], (2 + 1) / 2)
        self.assertIsNone(step_summary([self.rec(0, True, 10, "5")])["distinct_texts_per_group"])  # no hashes

    def test_summary_arrives_at_the_step_boundary_with_group_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tiers(root)
            c = CurriculumCore(root, rollouts_per_step=8)
            groups = [c.next_problem()[1]["group_id"] for _ in range(2)]
            self.assertEqual(groups, [0, 1])
            self.assertNotIn("group_id", c.next_problem(validation=True)[1])
            out = [c.observe_rollout(self.rec(g, True, 10, "5")) for g in (0, 0, 0, 0, 1, 1, 1)]
            self.assertTrue(all(x is None for x in out))
            last = c.observe_rollout(self.rec(1, False, 20, "6"))
            self.assertEqual((last["step"], last["rollouts"], last["groups"]), (1, 8, 2))
            self.assertIn("tier_position", last)

    def test_logged_advantages_follow_the_correctness_filter(self):
        # The rehearsal's learning test ran Megatron with the filter off; the log must then show its nonzero advantages.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tiers(root)
            for flt, expect_zero in ((True, True), (False, False)):
                c = CurriculumCore(root, rollouts_per_step=2, filter_by_correctness=flt)
                a = self.rec(0, False, 10, "1")
                b = self.rec(0, False, 900, "2").__class__(**{**self.rec(0, False, 900, "2").__dict__, "reward": -0.5})
                c.observe_rollout(a)
                c.observe_rollout(b)  # all wrong, rewards differ (the length penalty)
                self.assertEqual(all(x == 0.0 for x in c.last_step_advantages), expect_zero, flt)


class TestLaunchConsistency(unittest.TestCase):
    def test_env_config_matches_gspo_launch(self):
        """The controller records one solve rate per GSPO step only if rollouts_per_step = prompts x group size."""
        import re
        yaml_text = (REPO / "code" / "rl" / "curriculum_env.yaml").read_text(encoding="utf-8")
        script = (REPO / "code" / "scripts" / "megatron" / "gspo.sh").read_text(encoding="utf-8")
        rollouts = int(re.search(r"rollouts_per_step:\s*(\d+)", yaml_text).group(1))
        prompts = int(re.search(r"PROMPTS_PER_STEP=\$\{PROMPTS_PER_STEP:-(\d+)\}", script).group(1))
        group = int(re.search(r"^GROUP_SIZE=\$\{GROUP_SIZE:-(\d+)\}", script, re.M).group(1))
        self.assertEqual(rollouts, prompts * group)
        self.assertEqual(int(re.search(r"max_tokens:\s*(\d+)", yaml_text).group(1)), 1024)  # the reward's cap
        self.assertIn('--langrl-env-config "${RL_ENV_CONFIG:-$CODE_DIR/rl/curriculum_env.yaml}"', script)

    def test_medium_config_differs_only_in_the_tier_and_its_hold(self):
        """The 8 x H100 main run's config (2026-11-26): the default with start_tier medium and steps_per_adjust 1000000,
        and 16 prompts x 32 answers = its rollouts_per_step."""
        import yaml
        rl = REPO / "code" / "rl"
        default = yaml.safe_load((rl / "curriculum_env.yaml").read_text(encoding="utf-8"))
        medium = yaml.safe_load((rl / "curriculum_env_medium.yaml").read_text(encoding="utf-8"))
        self.assertEqual(medium[0]["agent_args"]["start_tier"], "medium")
        self.assertIn("medium", TIER_ORDER)
        self.assertEqual(medium[0]["agent_args"]["steps_per_adjust"], 1000000)
        self.assertEqual(medium[0]["agent_args"]["rollouts_per_step"], 16 * 32)
        for d in (default, medium):
            d[0]["agent_args"].pop("start_tier")
            d[0]["agent_args"].pop("steps_per_adjust")
        self.assertEqual(default, medium)


class TestExclusionFile(unittest.TestCase):
    def test_decision_11a_counts(self):
        self.assertEqual(len(flagged_hashes("hard.jsonl", LATEX_FLAGGED)), 9)
        self.assertEqual(len(flagged_hashes("math_test.jsonl", LATEX_FLAGGED)), 19)

    @unittest.skipUnless((REAL_CURRICULUM / "hard.jsonl").exists(), "data/curriculum not built")
    def test_real_hard_tier_loses_exactly_nine(self):
        c = CurriculumCore(REAL_CURRICULUM)
        self.assertEqual(c.excluded, 9)
        dev = sum(len(v) for v in c.dev_tiers.values())
        total = dev + sum(len(v) for v in c.train_tiers.values())
        self.assertTrue(0.015 < dev / total < 0.025, f"dev share {dev / total:.4f}")  # the 2% hash split


class TestState(unittest.TestCase):
    def test_restore_resumes_the_controller_and_the_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tiers(root)
            a = CurriculumCore(root, rollouts_per_step=4)
            for _ in range(4 * 50 + 3):  # one adjustment, and a partial step pending
                a.observe(True)
            state = json.loads(json.dumps(a.state()))  # through JSON, as it is written to disk
            b = CurriculumCore(root, rollouts_per_step=4)
            b.load_state(state)
            self.assertEqual(b.curriculum.position, a.curriculum.position)
            self.assertEqual(b.steps_recorded, a.steps_recorded)
            self.assertEqual([b.next_problem()[1]["question"] for _ in range(20)],
                             [a.next_problem()[1]["question"] for _ in range(20)])


if __name__ == "__main__":
    unittest.main()
