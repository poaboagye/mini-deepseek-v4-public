"""The control run's agents (Ideas Backlog row 33): PocketRL's qwen-math prompt and boxed reward in our curriculum
core and Megatron agents (rl/agent_core.py, rl/megatron_agent.py), and the control's environment configs.

The core tests need PocketRL's [math] extra (rl/boxed_grader.py); the agent tests also need the Megatron checkout with
our patch. Each class skips without what it needs.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
MEGATRON = Path(os.environ.get("MEGATRON_PATH", CODE / "third_party" / "Megatron-LM"))
sys.path[:0] = [str(CODE), str(MEGATRON)]

from rl.agent_core import CurriculumCore, prompt_for  # noqa: E402

try:
    import rl.boxed_grader  # noqa: F401
    GRADER = True
except ImportError:  # pragma: no cover
    GRADER = False

try:
    from megatron.rl.agent.reward_only_agent import EpisodeResult
    from megatron.rl.agent.weighted_multi_task import WeightedMultiTask
    from megatron.rl.inference.api import InferenceResponse, LLMChatMessage
    from megatron.rl.inference.inference_interface import ReturnsTokens
    from rl.megatron_agent import CurriculumMathAgent, HeldOutTestAgent
    import rl.megatron_agent as ma
    MEGATRON_OK = True
except Exception:  # pragma: no cover
    MEGATRON_OK = False

RIGHT = "Adding the two numbers gives $\\boxed{4}$."
WRONG = "Adding the two numbers gives $\\boxed{5}$."
POCKETRL_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def write_control(root: Path) -> None:
    """A tiny control folder: the one training tier and MATH-500, in prepare_control_data.py's row format."""
    rows = [{"question": f"What is {i} + {4 - i}?", "answer": "4", "numeric": False, "source": "math",
             "tier": "medium"} for i in range(5)]
    (root / "medium.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    test = [{"question": "Compute 2 + 2.", "answer": "4", "numeric": False, "source": "MATH-500",
             "tier": "eval_math500"}]
    for name in ("math500", "aime24", "aime25", "amc23", "minerva_math", "olympiadbench"):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in test), encoding="utf-8")


class TestQwenMathPrompt(unittest.TestCase):
    def test_pocketrl_prompt_verbatim(self):
        """pocketrl/data.py prompt_tokens, mode qwen-math (commit 82ffdcc5)."""
        q = "What is $1+1$?"
        expected = (f"<|im_start|>system\n{POCKETRL_SYSTEM}<|im_end|>\n"
                    f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(prompt_for(q, "qwen-math"), expected)
        self.assertEqual(prompt_for(q), q + "\n")  # the main run's prompt is unchanged
        with self.assertRaises(ValueError):
            prompt_for(q, "chat")


@unittest.skipUnless(GRADER, "PocketRL's [math] extra is not installed")
class TestControlCore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_control(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def core(self, **kw):
        return CurriculumCore(self.root, start_tier="medium", steps_per_adjust=1_000_000, prompt_mode="qwen-math",
                              reward_mode="boxed", **kw)

    def test_one_tier_folder_samples_its_tier_with_the_qwen_prompt(self):
        core = self.core()
        prompt, golden = core.next_problem()
        self.assertEqual(golden["tier"], "medium")
        self.assertEqual(prompt, prompt_for(golden["question"], "qwen-math"))

    def test_pocketrl_reward(self):
        core, golden = self.core(), {"answer": "4"}
        right, wrong = core.score(RIGHT, golden, 100, ended=True), core.score(WRONG, golden, 100, ended=True)
        self.assertEqual((right.reward, right.correct, right.format_ok, right.length_penalty), (1.0, True, True, 0.0))
        self.assertEqual((wrong.reward, wrong.correct, wrong.format_ok), (0.0, False, True))
        self.assertEqual(core.score("Four.", golden, 100).format_ok, False)

    def test_training_zeroes_an_answer_that_did_not_end_within_3000_tokens(self):
        core, golden = self.core(), {"answer": "4"}
        self.assertEqual(core.score(RIGHT, golden, 100, ended=False).reward, 0.0)  # cut at the sequence cap
        self.assertEqual(core.score(RIGHT, golden, 3001, ended=True).reward, 0.0)  # ended, but after 3,000 tokens
        self.assertEqual(core.score(RIGHT, golden, 3000, ended=True).reward, 1.0)

    def test_without_zeroing_an_unfinished_right_answer_counts(self):
        core = self.core(zero_on_truncation=False)
        self.assertEqual(core.score(RIGHT, {"answer": "4"}, 100, ended=False).reward, 1.0)

    def test_unknown_modes_are_refused(self):
        with self.assertRaises(ValueError):
            CurriculumCore(self.root, start_tier="medium", prompt_mode="chat")
        with self.assertRaises(ValueError):
            CurriculumCore(self.root, start_tier="medium", reward_mode="pass")


def _episode(text, n_prompt=40, n_response=20):
    response = InferenceResponse(response=LLMChatMessage(role="assistant", content=text), raw_text=text,
                                 token_ids=list(range(n_prompt + n_response)), prompt_length=n_prompt,
                                 logprobs=[-0.5] * n_response, finish_reason="stop", completion_id="c")
    return EpisodeResult(responses=[response], conversation=[])


def _request(validation=False):
    class Tokens(ReturnsTokens):
        pass
    return type("Request", (), {"inference_interface": Tokens(), "validation": validation})()


@unittest.skipUnless(GRADER and MEGATRON_OK, "needs PocketRL's [math] extra and the Megatron checkout with our patch")
class TestControlAgents(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_control(self.root)

    def tearDown(self):
        for path in list(ma._APPEND_HANDLES):
            if path.startswith(self.tmp.name):
                ma._APPEND_HANDLES.pop(path).close()
        self.tmp.cleanup()

    def trainer(self):
        return CurriculumMathAgent(curriculum_dir=str(self.root), start_tier="medium", rollouts_per_step=2,
                                   steps_per_adjust=1_000_000, prompt_mode="qwen-math", reward_mode="boxed")

    def held_out(self):
        return HeldOutTestAgent(test_file="math500.jsonl", curriculum_dir=str(self.root), name="math500",
                                prompt_mode="qwen-math", reward_mode="boxed")

    def test_training_rollouts_carry_pocketrl_reward_and_the_boxed_answer(self):
        a = self.trainer()
        prompt, golden = asyncio.run(a.get_prompt())
        self.assertTrue(prompt.startswith("<|im_start|>system\n"))
        log = self.root / "rollouts.jsonl"
        with mock.patch.dict(os.environ, {"RL_ROLLOUT_LOG": str(log)}):
            right = asyncio.run(a._rollout_from_episode(_request(), _episode(RIGHT), golden))
            wrong = asyncio.run(a._rollout_from_episode(_request(), _episode(WRONG), golden))
        self.assertEqual((right.reward, right.correct, wrong.reward, wrong.correct), (1.0, True, 0.0, False))
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([r["answer"] for r in rows], ["4", "5"])  # the boxed answers, for answers per group

    def test_an_answer_cut_at_the_sequence_cap_scores_zero_in_training(self):
        a = self.trainer()
        _, golden = asyncio.run(a.get_prompt())
        episode = _episode(RIGHT, n_prompt=40, n_response=60)
        with mock.patch.object(ma, "_sequence_cap", return_value=100):  # 40 + 60 tokens: the cap, no end token
            self.assertEqual(asyncio.run(a._rollout_from_episode(_request(), episode, golden)).reward, 0.0)
        with mock.patch.object(ma, "_sequence_cap", return_value=101):  # one short of the cap: it ended
            self.assertEqual(asyncio.run(a._rollout_from_episode(_request(), episode, golden)).reward, 1.0)

    def test_evaluation_grades_the_first_3000_tokens_and_does_not_zero(self):
        a = self.held_out()
        prompt, golden = asyncio.run(a.evaluation_prompts(1))[0]
        self.assertEqual(prompt, prompt_for("Compute 2 + 2.", "qwen-math"))
        long_answer = _episode(WRONG, n_prompt=40, n_response=3005).responses
        seen = {}

        def detokenize(ids):
            seen["n"] = len(ids)
            return RIGHT  # the answer's first 3,000 tokens end with the right box; its full text does not

        with mock.patch.object(ma, "_detokenize", side_effect=detokenize), \
                mock.patch.object(ma, "_sequence_cap", return_value=3045):  # cut at the cap, too
            score = a._score(long_answer, golden)
        self.assertEqual(seen["n"], 3000)
        self.assertEqual((score.reward, score.correct), (1.0, True))

    def test_the_main_run_agents_keep_their_reward(self):
        """Defaults unchanged: no detokenizing, our tags reward (rl/rewards.score_response)."""
        a = HeldOutTestAgent(test_file="math500.jsonl", curriculum_dir=str(self.root))
        with mock.patch.object(ma, "_detokenize", side_effect=AssertionError("not for the main run")):
            score = a._score(_episode("<think>2+2</think> <answer>4</answer>", n_response=3005).responses,
                             {"answer": "4", "numeric": False})
        self.assertTrue(score.correct)
        self.assertLess(score.reward, 1.1)  # the overlong penalty of our reward applies past 1,024 tokens

    def test_unknown_modes_are_refused(self):
        with self.assertRaises(ValueError):
            HeldOutTestAgent(test_file="math500.jsonl", curriculum_dir=str(self.root), reward_mode="pass")

    def test_control_env_configs_build_through_megatron(self):
        import yaml
        with mock.patch.dict(os.environ, {"CURRICULUM_DIR": str(self.root)}):
            for name, held_out in (("control_env.yaml", ["math500"]), ("control_eval500_env.yaml", ["math500"]),
                                   ("control_eval_env.yaml", ["math500", "aime24", "aime25", "amc23",
                                                              "minerva_math", "olympiadbench"]),
                                   ("control_eval5_env.yaml", ["aime24", "aime25", "amc23", "minerva_math",
                                                               "olympiadbench"])):
                task = WeightedMultiTask.from_config(yaml.safe_load((CODE / "rl" / name).read_text()))
                trainer, tests = task.agents[0], task.agents[1:]
                self.assertIsInstance(trainer, CurriculumMathAgent, name)
                self.assertEqual((trainer.core.prompt_mode, trainer.core.reward_mode, trainer.core.zero_on_truncation,
                                  trainer.core.max_new_tokens), ("qwen-math", "boxed", True, 3000), name)
                self.assertEqual([t.env_id for t in tests], held_out, name)
                self.assertTrue(all((t.prompt_mode, t.reward_mode, t.zero_on_truncation, t.eval_samples)
                                    == ("qwen-math", "boxed", False, 8) for t in tests), name)

    def test_the_five_set_config_is_the_six_set_config_without_math500(self):
        import yaml
        six = yaml.safe_load((CODE / "rl" / "control_eval_env.yaml").read_text())
        five = yaml.safe_load((CODE / "rl" / "control_eval5_env.yaml").read_text())
        self.assertEqual(five, [e for e in six if e.get("agent_args", {}).get("name") != "math500"])
        self.assertEqual(len(five), len(six) - 1)


if __name__ == "__main__":
    unittest.main()
