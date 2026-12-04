"""The ModelOpt files in scripts/megatron/modelopt/ against our launch arrays and Megatron's code (spec sections 4-5).

  - The teacher YAML has, for every field, the value Megatron's parser gives our MoE arrays, so it cannot drift from
    the model that was trained; and it builds a TransformerConfig the way ModelOpt builds the teacher's
    (megatron/post_training/model_builder.py, _load_teacher_model_config).
  - The recipe's expert pattern selects the routed-expert weights and nothing else, under ModelOpt's rule that
    entries apply in order and later ones win (nvidia-modelopt 0.48.0, quantization/conversion.py).
  - The distillation YAML uses only fields of ModelOpt 0.48's DistillationConfig, none of the removed ones.

Needs the Megatron checkout (code/third_party/Megatron-LM or MEGATRON_PATH) for the first group; skips otherwise.
Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import argparse
import fnmatch
import os
import sys
import unittest
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[1]
MEGATRON = Path(os.environ.get("MEGATRON_PATH", CODE / "third_party" / "Megatron-LM"))
SCRIPTS = CODE / "scripts" / "megatron"
MODELOPT = SCRIPTS / "modelopt"
sys.path[:0] = [str(SCRIPTS), str(MEGATRON)]

try:
    import check_flags
    from megatron.training.arguments import core_transformer_config_from_args, validate_args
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

def parsed_args(script: str, variant: dict, world: int = 8) -> argparse.Namespace:
    """The arguments a launch script would run with, parsed and validated as its entry point does (CPU only)."""
    entry, nproc, argv = check_flags.script_args(SCRIPTS / script, str(MEGATRON), variant)
    args = check_flags.build_parser(entry).parse_args(argv)
    os.environ.update(RANK="0", WORLD_SIZE=str(world), LOCAL_RANK="0")
    args.rank, args.world_size, args.log_max_attention_logit = 0, world, False
    validate_args(args, {"tokenizer_type": "GPT2BPETokenizer"})
    return args


@unittest.skipUnless(AVAILABLE, "Megatron checkout not importable")
class TestTeacherConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.teacher_yaml = yaml.safe_load((MODELOPT / "teacher_moe.yaml").read_text())
        cls.teacher = parsed_args("distill.sh", {"DISTILL_STAGE": "eval", "DISTILL_ARM": "teacher"})
        cls.student = parsed_args("distill.sh", {"DISTILL_STAGE": "train", "DISTILL_ARM": "kd"})

    def test_every_field_is_the_trained_teachers(self):
        for key, value in self.teacher_yaml.items():
            self.assertEqual(getattr(self.teacher, key), value, key)

    def test_the_teacher_is_the_main_moe(self):
        main = parsed_args("moe_pretrain.sh", {})
        for key in self.teacher_yaml:
            self.assertEqual(getattr(main, key), getattr(self.teacher, key), key)

    def test_the_student_differs_only_where_the_yaml_says(self):
        for key in ("seq_length", "padded_vocab_size", "rotary_base", "normalization", "swiglu", "qk_layernorm",
                    "kv_channels", "num_query_groups", "group_query_attention", "position_embedding_type"):
            self.assertEqual(getattr(self.student, key), getattr(self.teacher, key), key)
        self.assertIsNone(self.student.num_experts)  # dense
        self.assertIsNone(self.student.activation_func_clamp_value)  # Megatron allows the clamp only with MoE

    def test_modelopt_builds_the_teacher_config(self):
        # megatron/post_training/model_builder.py, _load_teacher_model_config: the student's arguments, kv_channels
        # dropped, the YAML applied; then core_transformer_config_from_args.
        teacher_args = vars(self.student).copy()
        del teacher_args["kv_channels"]
        teacher_args.update(self.teacher_yaml)
        teacher_args["apply_rope_fusion"] = False  # needs Transformer Engine, absent on the laptop; not under test
        config = core_transformer_config_from_args(argparse.Namespace(**teacher_args))
        self.assertEqual((config.num_layers, config.hidden_size, config.num_moe_experts, config.moe_router_topk),
                         (16, 2048, 64, 8))
        self.assertEqual(config.moe_router_score_function, "sqrtsoftplus")
        self.assertEqual(config.activation_func_clamp_value, 10.0)
        self.assertEqual(config.kv_channels, 64)

    def test_the_rehearsal_teacher_differs_only_in_size(self):
        small = yaml.safe_load((MODELOPT / "teacher_moe_rehearsal.yaml").read_text())
        self.assertEqual(small.keys(), self.teacher_yaml.keys())
        sizes = {"num_layers", "hidden_size", "ffn_hidden_size", "num_attention_heads", "num_query_groups",
                 "num_experts", "moe_ffn_hidden_size", "moe_router_topk"}
        self.assertEqual({k for k in small if small[k] != self.teacher_yaml[k]}, sizes)


class TestQuantRecipe(unittest.TestCase):
    """Our quantizer names (Megatron's ModelOpt spec: SequentialMLP experts, plain linears) through the recipe's
    entries, last match wins. base_disable_all is {'*': off}; the default exclusions do not touch these names."""

    NAMES = {
        "decoder.layers.0.mlp.experts.local_experts.3.linear_fc1.weight_quantizer": True,
        "decoder.layers.15.mlp.experts.local_experts.63.linear_fc2.weight_quantizer": True,
        "decoder.layers.0.mlp.experts.local_experts.3.linear_fc1.input_quantizer": False,
        "decoder.layers.0.mlp.experts.local_experts.3.linear_fc1.output_quantizer": False,
        "decoder.layers.0.self_attention.linear_qkv.weight_quantizer": False,
        "decoder.layers.0.self_attention.linear_proj.weight_quantizer": False,
        "decoder.layers.0.mlp.shared_experts.linear_fc1.weight_quantizer": False,
        "output_layer.weight_quantizer": False,
    }

    def enabled(self, name: str, entries: list) -> bool:
        on = False
        for entry in entries:
            if fnmatch.fnmatch(name, entry["quantizer_name"]):
                on = entry.get("enable", True) if "cfg" not in entry else True
        return on

    def test_only_routed_expert_weights_are_quantized(self):
        recipe = yaml.safe_load((MODELOPT / "int4_experts_w4a16.yaml").read_text())
        entries = [{"quantizer_name": "*", "enable": False}]  # base_disable_all
        entries += [e for e in recipe["quantize"]["quant_cfg"] if "quantizer_name" in e]
        for name, expected in self.NAMES.items():
            self.assertEqual(self.enabled(name, entries), expected, name)
        self.assertEqual(recipe["quantize"]["algorithm"], "max")
        self.assertEqual(recipe["quantize"]["quant_cfg"][0], {"$import": "base_disable_all"})  # denies first


class TestDistillConfig(unittest.TestCase):
    FIELDS = {"intermediate_layer_pairs", "logit_layers", "kd_loss_alpha", "logit_kl_temperature", "logit_kl_topk",
              "logit_kl_top_p", "logit_kl_top_p_min_k", "freeze_mtp"}  # DistillationConfig, nvidia-modelopt 0.48.0
    REMOVED = {"kd_loss_scale", "skip_lm_loss"}  # raise ValueError in 0.48.0

    def test_fields_exist_and_none_was_removed(self):
        cfg = yaml.safe_load((MODELOPT / "distill_alpha05.yaml").read_text())
        self.assertLessEqual(cfg.keys(), self.FIELDS)
        self.assertFalse(cfg.keys() & self.REMOVED)
        self.assertEqual((cfg["kd_loss_alpha"], cfg["logit_kl_temperature"]), (0.5, 1.0))
        self.assertEqual(cfg["logit_layers"], ["output_layer", "output_layer"])


if __name__ == "__main__":
    unittest.main()
