"""Unit tests for scripts/megatron/check_flags.py's own refusals (the ones neither validate_args nor the
TransformerConfig makes), on our real launch arrays.

Needs the Megatron checkout (code/third_party/Megatron-LM or MEGATRON_PATH); skips otherwise.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
MEGATRON = Path(os.environ.get("MEGATRON_PATH", CODE / "third_party" / "Megatron-LM"))
SCRIPTS = CODE / "scripts" / "megatron"
sys.path[:0] = [str(SCRIPTS), str(MEGATRON)]

try:
    import check_flags
    from megatron.training.arguments import add_megatron_arguments  # noqa: F401
    AVAILABLE = True
except Exception:  # pragma: no cover  (no checkout, or missing packages)
    AVAILABLE = False



# pod_setup.sh's env.sh exports settings that change what a launch script builds (MODEL_FAMILY switches to Qwen's
# shape, for one). These tests check the scripts' own defaults, so they run without those settings and restore them.
_LAUNCH_ENV = ("MODEL_FAMILY", "MAIN_ROUTER", "TOKENIZER_DIR", "CURRICULUM_DIR", "DATA_CACHE_DIR", "PROJECT_DIR",
               "QWEN_HF_DIR")
_SAVED_ENV: dict = {}


def setUpModule():
    for key in _LAUNCH_ENV:
        if key in os.environ:
            _SAVED_ENV[key] = os.environ.pop(key)


def tearDownModule():
    os.environ.update(_SAVED_ENV)

def gspo_args(extra: list[str]):
    """gspo.sh's arguments as launched, then `extra` last (how EXTRA_ARGS overrides: argparse keeps the last value)."""
    entry, nproc, argv = check_flags.script_args(SCRIPTS / "gspo.sh", str(MEGATRON), {})
    return entry, nproc, check_flags.build_parser(entry).parse_args(argv + extra)


@unittest.skipUnless(AVAILABLE, "Megatron checkout not importable")
class TestRlMicroBatch(unittest.TestCase):
    def test_gspo_at_micro_batch_2_is_refused(self):
        # The rehearsal's r_bi_2 (2026-11-26): Megatron's checks pass it, and it stopped in TE's fused RoPE.
        entry, nproc, parsed = gspo_args(["--micro-batch-size", "2"])
        result = check_flags.validate(parsed, entry, nproc)
        self.assertTrue(result.startswith("FAIL: --micro-batch-size 2 in an RL run"), result)

    def test_gspo_as_launched_passes(self):
        entry, nproc, parsed = gspo_args([])
        self.assertEqual(parsed.micro_batch_size, 1)
        self.assertTrue(parsed.moe_pad_experts_for_cuda_graph_inference)  # rl_common.sh's MODEL_RL
        result = check_flags.validate(parsed, entry, nproc)
        self.assertTrue(result.startswith("OK"), result)

    def test_expert_parallel_rl_without_the_cuda_graph_padding_is_refused(self):
        # The 8 x H100 pod's before-SFT evaluation (2026-11-26): Megatron's RL inference always captures local CUDA
        # graphs, and with expert parallelism TextGenerationController asserts the decode-time expert padding.
        entry, nproc, parsed = gspo_args([])
        self.assertGreater(parsed.expert_model_parallel_size, 1)
        parsed.moe_pad_experts_for_cuda_graph_inference = False
        result = check_flags.validate(parsed, entry, nproc)
        self.assertTrue(result.startswith("FAIL: an RL run with expert parallelism"), result)
        # Megatron's assertion exempts the inference-optimized layers; so does the refusal.
        parsed.transformer_impl = "inference_optimized"
        result = check_flags.validate(parsed, entry, nproc)
        self.assertFalse(result.startswith("FAIL: an RL run with expert parallelism"), result)


# The control run (Ideas Backlog row 33): Qwen2.5-Math-1.5B through our gspo.sh and eval.sh (RUNBOOK part C).
CONTROL = {"MODEL_FAMILY": "qwen2p5_math_1p5b", "PROMPTS_PER_STEP": "16", "GROUP_SIZE": "8", "UPDATES_PER_STEP": "1",
           "RL_PROMPTS_PER_EVAL": "500", "RL_CUDA_GRAPHS": "1", "RL_SEQ": "4096",
           "RL_ENV_CONFIG": str(CODE / "rl" / "control_env.yaml")}


@unittest.skipUnless(AVAILABLE, "Megatron checkout not importable")
class TestControlRunLaunch(unittest.TestCase):
    def launched(self, script: str, variant: dict):
        entry, nproc, argv = check_flags.script_args(SCRIPTS / script, str(MEGATRON), variant)
        return entry, nproc, argv, check_flags.build_parser(entry).parse_args(argv)

    def assert_qwen_shape(self, parsed):
        self.assertEqual((parsed.num_layers, parsed.hidden_size, parsed.ffn_hidden_size, parsed.num_attention_heads,
                          parsed.num_query_groups, parsed.kv_channels), (28, 1536, 8960, 12, 2, 128))
        self.assertEqual((parsed.rotary_base, parsed.layernorm_epsilon, parsed.seq_length), (10000, 1e-6, 4096))
        self.assertTrue(parsed.add_qkv_bias)
        self.assertFalse(parsed.untie_embeddings_and_output_weights)  # tied, as in the model's config.json
        self.assertIsNone(parsed.num_experts)
        self.assertFalse(parsed.moe_pad_experts_for_cuda_graph_inference)
        self.assertEqual((parsed.cuda_graph_impl, parsed.inference_dynamic_batching_num_cuda_graphs), ("local", 1))

    def test_control_gspo_as_launched_passes(self):
        entry, nproc, argv, parsed = self.launched("gspo.sh", CONTROL)
        self.assertEqual(nproc, 1)
        self.assert_qwen_shape(parsed)
        self.assertEqual(parsed.global_batch_size, 128)  # one update per step of 16 prompts x 8 answers
        self.assertEqual((parsed.grpo_prompts_per_step, parsed.grpo_group_size), (16, 8))
        self.assertEqual((parsed.eval_interval, parsed.save_interval), (50, 50))  # every 50 updates
        self.assertEqual(parsed.rl_prompts_per_eval, 500)
        self.assertNotIn("--save-tokens-per-expert-interval", argv)
        result = check_flags.validate(parsed, entry, nproc)
        self.assertTrue(result.startswith("OK"), result)

    def test_control_eval_as_launched_passes(self):
        variant = {**CONTROL, "EVAL_CONFIG": str(CODE / "rl" / "control_eval_env.yaml"), "EVAL_PROMPTS": "500",
                   "EVAL_COLLECT_PROMPTS": "16"}
        entry, nproc, argv, parsed = self.launched("eval.sh", variant)
        self.assertEqual(nproc, 1)
        self.assert_qwen_shape(parsed)
        self.assertEqual((parsed.grpo_prompts_per_step, parsed.rl_prompts_per_eval), (16, 500))
        result = check_flags.validate(parsed, entry, nproc)
        self.assertTrue(result.startswith("OK"), result)

    def test_the_main_run_launch_is_unchanged(self):
        entry, nproc, argv, parsed = self.launched("gspo.sh", {})
        self.assertEqual(nproc, 8)
        self.assertEqual((parsed.num_experts, parsed.num_layers), (64, 16))
        self.assertEqual(parsed.global_batch_size, 64 * 8 // 4)  # 4 updates per rollout batch
        self.assertEqual((parsed.eval_interval, parsed.rl_prompts_per_eval), (200, 200))
        self.assertIn("--save-tokens-per-expert-interval", argv)
        self.assertNotIn("--cuda-graph-impl", argv)


if __name__ == "__main__":
    unittest.main()
