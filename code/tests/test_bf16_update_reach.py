"""Unit tests for scripts/bf16_update_reach.py (spec section 23, item 6).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import bf16_update_reach as reach  # noqa: E402


class TestParts(unittest.TestCase):
    def test_keys_map_to_parts(self):
        cases = {
            "decoder.layers.0.mlp.router.expert_bias": "expert_bias",
            "decoder.layers.0.mlp.router.weight": "router",
            "decoder.layers.0.mlp.experts.linear_fc1.weight": "routed_experts",
            "decoder.layers.0.mlp.shared_experts.linear_fc2.weight": "shared_experts",
            "decoder.layers.0.self_attention.linear_qkv.weight": "attention",
            "embedding.word_embeddings.weight": "embedding_output",
            "output_layer.weight": "embedding_output",
            "decoder.final_layernorm.weight": "norms",
            "decoder.layers.0.self_attention.linear_qkv.layer_norm_weight": "attention",
        }
        for key, part in cases.items():
            self.assertEqual(reach.part_of(key), part, key)


class TestCompare(unittest.TestCase):
    def test_share_counts_changed_bf16_values(self):
        w = torch.full((10,), 0.02, dtype=torch.bfloat16)
        moved = w.clone()
        moved[:3] = moved[:3] + 0.001  # well above half a bf16 step at 0.02 (about 6e-5)
        tiny = w.clone()
        tiny[:] = (w.float() + 1e-7).to(torch.bfloat16)  # rounds back to the same bf16 value
        base = {"decoder.layers.0.mlp.experts.linear_fc1.weight": w, "embedding.word_embeddings.weight": w}
        run = {"decoder.layers.0.mlp.experts.linear_fc1.weight": moved, "embedding.word_embeddings.weight": tiny}
        r = reach.compare(base, run)
        self.assertEqual(r["weights"], 20)
        self.assertEqual(r["changed"], 3)
        self.assertAlmostEqual(r["share"], 0.15)
        self.assertAlmostEqual(r["by_part"]["routed_experts"]["share"], 0.3)
        self.assertEqual(r["by_part"]["embedding_output"]["changed"], 0)
        self.assertGreater(r["median_abs_change"], 5e-4)

    def test_expert_bias_is_reported_apart(self):
        b = torch.zeros(8, dtype=torch.float32)
        r = reach.compare({"decoder.layers.0.mlp.router.expert_bias": b},
                          {"decoder.layers.0.mlp.router.expert_bias": b + 1e-3})
        self.assertEqual(r["weights"], 0)  # not counted in the optimizer's share
        self.assertEqual(r["by_part"]["expert_bias"]["changed"], 8)

    def test_mismatches_and_non_tensors_are_left_out(self):
        w = torch.ones(4, dtype=torch.bfloat16)
        r = reach.compare({"a.weight": w, "b.weight": w, "extra": b"bytes", "only_base": w},
                          {"a.weight": w.float(), "b.weight": w, "extra": b"bytes", "only_run": w})
        self.assertEqual(r["skipped"], ["a.weight"])  # dtype differs
        self.assertEqual((r["weights"], r["changed"]), (4, 0))
        self.assertEqual((r["only_in_base"], r["only_in_run"]), (1, 1))


class TestIterationDir(unittest.TestCase):
    def test_tracker_and_plain_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(reach.iteration_dir(root), root)
            (root / "latest_checkpointed_iteration.txt").write_text("4\n")
            self.assertEqual(reach.iteration_dir(root), root / "iter_0000004")
            (root / "latest_checkpointed_iteration.txt").write_text("release")
            self.assertEqual(reach.iteration_dir(root), root / "release")


if __name__ == "__main__":
    unittest.main()
