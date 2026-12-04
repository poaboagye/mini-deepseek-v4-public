"""The curriculum agent inside Megatron's agent machinery (rl/megatron_agent.py), driven by fake inference responses.

Needs the Megatron checkout with our patch (code/patches/megatron-d6316eb45.patch) importable; skips otherwise.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
MEGATRON = Path(os.environ.get("MEGATRON_PATH", CODE / "third_party" / "Megatron-LM"))
sys.path[:0] = [str(CODE), str(MEGATRON)]

try:
    from megatron.rl.agent.api import EvaluationRequest
    from megatron.rl.agent.registry import AGENT_REGISTRY, get_agent_class
    from megatron.rl.agent.reward_only_agent import EpisodeResult
    from megatron.rl.agent.weighted_multi_task import WeightedMultiTask
    from megatron.rl.inference.api import InferenceResponse, LLMChatMessage
    from megatron.rl.inference.inference_interface import ReturnsTokens
    from rl.megatron_agent import CorrectnessEvaluationResponse, CurriculumMathAgent, HeldOutTestAgent
    import rl.megatron_agent as ma
    AVAILABLE = "CurriculumMathAgent" in AGENT_REGISTRY and "HeldOutTestAgent" in AGENT_REGISTRY
except Exception:  # pragma: no cover  (no checkout, missing packages, or an unpatched registry)
    AVAILABLE = False

REAL_CURRICULUM = CODE.parent / "data" / "curriculum"

from tests.test_agent_core import BAD, GOOD, write_tiers  # noqa: E402


@unittest.skipUnless(AVAILABLE, "Megatron checkout with our patch not importable")
class TestHeldAppendHandles(unittest.TestCase):
    """The JSONL writers hold one handle per path: opened per line they cost 11 ms a line on the pod's network
    volume, about 11 s per GSPO step of 512 rollouts (2026-11-26)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "a.jsonl")

    def tearDown(self):
        held = ma._APPEND_HANDLES.pop(self.path, None)
        if held is not None:
            held.close()
        self.tmp.cleanup()

    def read(self) -> list:
        return [json.loads(line) for line in Path(self.path).read_text(encoding="utf-8").split("\n") if line]

    def test_one_handle_for_many_lines_each_readable_at_once(self):
        ma._append_jsonl(self.path, {"i": 0})
        held = ma._APPEND_HANDLES[self.path]
        for i in range(1, 50):
            ma._append_jsonl(self.path, {"i": i})
            self.assertEqual(self.read()[-1], {"i": i})  # flushed: a reader sees the line at once
        self.assertIs(ma._APPEND_HANDLES[self.path], held)
        self.assertEqual([r["i"] for r in self.read()], list(range(50)))

    def test_a_batch_is_written_in_order(self):
        ma._append_lines(self.path, [{"i": i} for i in range(5)])
        ma._append_lines(self.path, [])
        self.assertEqual([r["i"] for r in self.read()], [0, 1, 2, 3, 4])

    def test_a_replaced_or_recreated_file_gets_the_later_lines(self):
        ma._append_jsonl(self.path, {"i": 0})
        os.remove(self.path)
        ma._append_jsonl(self.path, {"i": 1})
        self.assertEqual(self.read(), [{"i": 1}])
        Path(self.path + ".new").write_text('{"x": 9}\n', encoding="utf-8")
        os.replace(self.path + ".new", self.path)
        ma._append_jsonl(self.path, {"i": 2})
        self.assertEqual(self.read(), [{"x": 9}, {"i": 2}])

    def test_a_file_rewritten_in_place_keeps_its_appends_after_the_new_content(self):
        ma._append_jsonl(self.path, {"i": 0})
        Path(self.path).write_text('{"x": 9}\n', encoding="utf-8")  # the same file, truncated
        ma._append_jsonl(self.path, {"i": 1})
        self.assertEqual(self.read(), [{"x": 9}, {"i": 1}])

    def test_no_path_writes_nothing(self):
        ma._append_lines(None, [{"i": 1}])
        ma._append_lines("", [{"i": 1}])
        self.assertNotIn(None, ma._APPEND_HANDLES)
        self.assertNotIn("", ma._APPEND_HANDLES)


@unittest.skipUnless(AVAILABLE, "Megatron checkout with our patch not importable")
class TestCurriculumMathAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_tiers(self.root)
        self.state = self.root / "curriculum_state.json"

    def tearDown(self):
        self.tmp.cleanup()

    def agent(self, **kw):
        return CurriculumMathAgent(curriculum_dir=str(self.root), rollouts_per_step=2, steps_per_adjust=1,
                                   state_path=str(self.state), **kw)

    @staticmethod
    def request(validation=False):
        class Tokens(ReturnsTokens):
            pass
        return type("Request", (), {"inference_interface": Tokens(), "validation": validation})()

    @staticmethod
    def episode(text, n_prompt=6, n_response=20):
        response = InferenceResponse(response=LLMChatMessage(role="assistant", content=text), raw_text=text,
                                     token_ids=list(range(n_prompt + n_response)), prompt_length=n_prompt,
                                     logprobs=[-0.5] * n_response, finish_reason="stop", completion_id="c")
        return EpisodeResult(responses=[response], conversation=[])

    def test_registry_resolves_to_our_class(self):
        self.assertIs(get_agent_class("CurriculumMathAgent"), CurriculumMathAgent)

    def test_prompt_is_the_sft_user_turn(self):
        prompt, golden = asyncio.run(self.agent().get_prompt(validation=False))
        self.assertEqual(prompt, golden["question"] + "\n")

    def test_rollout_carries_our_reward_and_correctness(self):
        a = self.agent()
        _, golden = asyncio.run(a.get_prompt(validation=False))
        good = asyncio.run(a._rollout_from_episode(self.request(), self.episode(GOOD), golden))
        bad = asyncio.run(a._rollout_from_episode(self.request(), self.episode(BAD), golden))
        self.assertAlmostEqual(good.reward, 1.1)
        self.assertTrue(good.correct)
        self.assertAlmostEqual(bad.reward, 0.1)
        self.assertFalse(bad.correct)
        self.assertEqual(json.loads(json.dumps(good.model_dump()))["correct"], True)  # survives serialisation

    def test_controller_counts_training_rollouts_only_and_persists_its_state(self):
        a = self.agent()
        _, golden = asyncio.run(a.get_prompt(validation=False))
        for _ in range(4):
            asyncio.run(a._rollout_from_episode(self.request(validation=True), self.episode(GOOD), golden))
        self.assertEqual(a.core.steps_recorded, 0)  # validation rollouts never move the curriculum
        for _ in range(2):
            asyncio.run(a._rollout_from_episode(self.request(), self.episode(GOOD), golden))
        self.assertEqual(a.core.steps_recorded, 1)
        self.assertTrue(self.state.exists())
        restarted = self.agent()
        self.assertEqual(restarted.core.steps_recorded, 1)
        self.assertEqual(restarted.core.curriculum.position, a.core.curriculum.position)

    def test_gspo_sets_the_controller_step_from_its_prompts_per_step(self):
        os.environ["RL_ROLLOUTS_PER_STEP"] = "64"  # gspo.sh: PROMPTS_PER_STEP 8 x GROUP_SIZE 8 (the rehearsal)
        try:
            a = self.agent()  # the YAML-style argument says 2
        finally:
            del os.environ["RL_ROLLOUTS_PER_STEP"]
        self.assertEqual(a.core.rollouts_per_step, 64)
        self.assertEqual(self.agent().core.rollouts_per_step, 2)  # without it, the argument stands

    def test_rollout_log_and_step_statistics_files(self):
        log, steps, lps = self.root / "rollouts.jsonl", self.root / "steps.jsonl", self.root / "logprobs.jsonl"
        os.environ.update(RL_ROLLOUT_LOG=str(log), RL_STEP_STATS=str(steps), RL_ROLLOUT_LOGPROBS=str(lps))
        try:
            a = self.agent()  # rollouts_per_step=2
            _, golden = asyncio.run(a.get_prompt(validation=False))
            asyncio.run(a._rollout_from_episode(self.request(), self.episode(GOOD), golden))
            asyncio.run(a._rollout_from_episode(self.request(), self.episode(BAD), golden))
        finally:
            for key in ("RL_ROLLOUT_LOG", "RL_STEP_STATS", "RL_ROLLOUT_LOGPROBS"):
                del os.environ[key]
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([r["correct"] for r in rows], [True, False])
        self.assertEqual([r["tokens"] for r in rows], [20, 20])
        self.assertAlmostEqual(rows[0]["mean_neg_logp"], 0.5)
        self.assertEqual(rows[0]["response"], GOOD)
        self.assertEqual([r["step"] for r in rows], [1, 1])
        self.assertEqual(rows[0]["question"], golden["question"])  # the prompt's question
        self.assertGreater(rows[0]["advantage"], 0)  # the right answer of a mixed group
        self.assertLess(rows[1]["advantage"], 0)
        self.assertEqual(len({r["response_sha1"] for r in rows}), 2)
        logprob_rows = [json.loads(line) for line in lps.read_text().splitlines()]
        self.assertEqual(len(logprob_rows), 2)
        self.assertEqual(len(logprob_rows[0]["logprobs"]), 20)  # one per generated token
        self.assertEqual(len(logprob_rows[0]["token_ids"]), 20)  # the engine's own ids, one per log-prob
        self.assertGreater(len(logprob_rows[0]["prompt_ids"]), 0)
        summary = [json.loads(line) for line in steps.read_text().splitlines()]
        self.assertEqual(len(summary), 1)
        self.assertAlmostEqual(summary[0]["solve_rate"], 0.5)
        self.assertAlmostEqual(summary[0]["mixed_group_share"], 1.0)

    def test_evaluation_prompts_come_from_the_dev_split(self):
        a = self.agent()
        dev = {it.question for it in a.core.dev_items()}
        prompts = asyncio.run(a.evaluation_prompts(5))
        self.assertTrue(prompts)
        self.assertTrue(all(golden["question"] in dev for _, golden in prompts))


if AVAILABLE:
    class FakeEngine(ReturnsTokens):
        """Greedy requests (temperature 0) get a correct answer; sampled requests alternate correct and wrong."""
        calls: int = 0

        async def base_generate(self, request):
            greedy = request.generation_args.temperature == 0.0
            if not greedy:
                self.calls += 1
            text = GOOD if greedy or self.calls % 2 else BAD
            return InferenceResponse(response=LLMChatMessage(role="assistant", content=text), raw_text=text,
                                     token_ids=list(range(26)), prompt_length=6, logprobs=[-0.5] * 20,
                                     finish_reason="stop", completion_id="c")


@unittest.skipUnless(AVAILABLE, "Megatron checkout with our patch not importable")
class TestCorrectnessEvaluation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_tiers(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def request(num_prompts=3):
        return EvaluationRequest(inference_interface=FakeEngine(), num_prompts=num_prompts, validation=True,
                                 rank_info=None, generation_args={"temperature": 1.0, "top_p": 1.0, "top_k": -1})

    def test_pass_at_k_is_judged_by_correctness_not_reward(self):
        a = CurriculumMathAgent(curriculum_dir=str(self.root), eval_samples=8)
        prompt, golden = asyncio.run(a.evaluation_prompts(1))[0]
        response = asyncio.run(a.evaluation(prompt, golden, self.request()))
        self.assertIsInstance(response, CorrectnessEvaluationResponse)
        result = response.results[0]
        self.assertEqual(sum(result.correct), 4)  # 4 of 8 sampled answers correct (rewards 1.1 and 0.1, never 1.0)
        self.assertAlmostEqual(result.pass_at[1], 0.5)
        self.assertAlmostEqual(result.pass_at[8], 1.0)
        self.assertTrue(result.greedy_correct)
        metrics = response.metrics()
        self.assertEqual(sorted(k for k in metrics if k.startswith("pass_at_")), [f"pass_at_{k}" for k in range(1, 9)])
        self.assertEqual(metrics["greedy_correct"], [1.0])

    def test_greedy_only_evaluation(self):
        a = CurriculumMathAgent(curriculum_dir=str(self.root), eval_samples=0)
        prompt, golden = asyncio.run(a.evaluation_prompts(1))[0]
        metrics = asyncio.run(a.evaluation(prompt, golden, self.request())).metrics()
        self.assertEqual(metrics["greedy_correct"], [1.0])
        self.assertFalse([k for k in metrics if k.startswith("pass_at_")])

    def test_run_evaluation_writes_one_record_per_problem(self):
        out = self.root / "eval.jsonl"
        os.environ["EVAL_RESULTS"] = str(out)
        try:
            a = CurriculumMathAgent(curriculum_dir=str(self.root), eval_samples=2)
            response = asyncio.run(a.run_evaluation(self.request(num_prompts=3)))
        finally:
            del os.environ["EVAL_RESULTS"]
        self.assertEqual(len(response.results), 3)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["greedy_correct"] and r["env"] == "curriculum" for r in rows))
        self.assertTrue(all(r["greedy_format_ok"] for r in rows))  # GOOD is well-formed: the gate's measure
        self.assertTrue(all(isinstance(r["greedy_response"], str) and "<answer>" in r["greedy_response"]
                            for r in rows))  # the text itself, for reading by eye

    @unittest.skipUnless((REAL_CURRICULUM / "math_test.jsonl").exists(), "data/curriculum not built")
    def test_math_test_leaves_out_the_19_and_orders_by_hash(self):
        from rl.curriculum_data import question_hash
        a = HeldOutTestAgent(test_file="math_test.jsonl", curriculum_dir=str(REAL_CURRICULUM))
        self.assertEqual(a.excluded, 19)
        self.assertEqual(len(a.items), 5000 - 19)
        subset = asyncio.run(a.evaluation_prompts(200))
        hashes = [g["problem_id"] for _, g in subset]
        self.assertEqual(hashes, sorted(question_hash(it.question) for it in a.items)[:200])
        self.assertTrue(all(p == g["question"] + "\n" for p, g in subset))

    @unittest.skipUnless((REAL_CURRICULUM / "math_test.jsonl").exists(), "data/curriculum not built")
    def test_both_env_configs_build_through_megatron(self):
        import yaml
        os.environ["CURRICULUM_DIR"] = str(REAL_CURRICULUM)
        try:
            expected = {"curriculum_env.yaml": 7, "heldout_eval_env.yaml": 6, "dev_eval_env.yaml": 0,
                        "gsm8k_eval_env.yaml": 1}
            for name, n_held_out in expected.items():
                task = WeightedMultiTask.from_config(yaml.safe_load((CODE / "rl" / name).read_text()))
                kinds = [type(agent).__name__ for agent in task.agents]
                self.assertEqual(kinds, ["CurriculumMathAgent"] + ["HeldOutTestAgent"] * n_held_out, name)
                if name == "curriculum_env.yaml":  # the in-run pass@1-8 subset: its own name, 50 prompts
                    last = task.agents[-1]
                    self.assertEqual((last.env_id, last.max_prompts, last.eval_samples), ("gsm8k_pass8", 50, 8))
                    self.assertEqual(len(asyncio.run(last.evaluation_prompts(200))), 50)
                    self.assertEqual(task.agents[1].env_id, "gsm8k_test")  # the greedy GSM8K agent keeps its name
        finally:
            del os.environ["CURRICULUM_DIR"]


if __name__ == "__main__":
    unittest.main()
