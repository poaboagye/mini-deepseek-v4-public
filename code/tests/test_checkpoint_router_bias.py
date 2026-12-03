"""Unit tests for scripts/checkpoint_router_bias.py (spec sections 1.6, 2.7, 3.9).

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts")]

import checkpoint_router_bias as crb  # noqa: E402


class TestBiasStats(unittest.TestCase):
    def test_spread_and_change_per_layer(self):
        k0, k1 = "decoder.layers.0.mlp.router.expert_bias", "decoder.layers.1.mlp.router.expert_bias"
        now = {k1: torch.tensor([0.0, 0.02, -0.01, 0.01]), k0: torch.tensor([0.001, -0.001, 0.0, 0.0])}
        base = {k0: torch.zeros(4), k1: torch.zeros(4)}
        rows = crb.bias_stats(now, base)
        self.assertEqual([r["layer"] for r in rows], [0, 1])  # sorted by layer number
        self.assertAlmostEqual(rows[1]["spread"], 0.03)
        self.assertAlmostEqual(rows[1]["mean_abs_change"], (0.0 + 0.02 + 0.01 + 0.01) / 4)
        self.assertEqual(rows[0]["experts"], 4)
        self.assertNotIn("mean_abs_change", crb.bias_stats(now)[0])

    def test_the_loaders_common_state_is_dropped(self):
        # Megatron's load returns the common state (args: an argparse Namespace, iteration, ...) merged with the
        # requested tensors; the rehearsal's first comparison stopped on it (2026-11-26).
        import argparse
        k0 = "decoder.layers.0.mlp.router.expert_bias"
        loaded = {k0: torch.tensor([0.01, -0.01]), "args": argparse.Namespace(lr=1e-4), "iteration": 104}
        self.assertEqual(list(crb.only_requested(loaded, {k0: None})), [k0])
        rows = crb.bias_stats(loaded, {"args": argparse.Namespace(), k0: torch.zeros(2)})
        self.assertEqual([r["key"] for r in rows], [k0])
        self.assertAlmostEqual(rows[0]["mean_abs_change"], 0.01)

    def test_stacked_layers_give_one_row_each(self):
        # torch_dist stacks every layer's bias: "decoder.layers.mlp.router.expert_bias", [layers, experts]
        key = "decoder.layers.mlp.router.expert_bias"
        now = {key: torch.tensor([[0.0, 0.02, -0.01, 0.01], [0.001, -0.001, 0.0, 0.0]])}
        rows = crb.bias_stats(now, {key: torch.zeros(2, 4)})
        self.assertEqual([(r["layer"], r["experts"]) for r in rows], [(0, 4), (1, 4)])
        self.assertAlmostEqual(rows[0]["spread"], 0.03)
        self.assertAlmostEqual(rows[1]["mean_abs_change"], 0.0005)

    def test_both_bias_kinds_and_nothing_else(self):
        # The keys of the 8 x H100 pod's checkpoints (2026-11-26): V4's sign-rule bias and quantile balancing's.
        self.assertTrue(crb.is_bias_key("decoder.layers.mlp.router.expert_bias"))
        self.assertTrue(crb.is_bias_key("decoder.layers.mlp.router.qb_beta"))
        for key in ("decoder.layers.mlp.router.weight", "decoder.layers.mlp.router.qb_beta_accum",
                    "decoder.layers.mlp.router.qb_beta_count"):
            self.assertFalse(crb.is_bias_key(key), key)

    def test_layer_numbers_and_iterations(self):
        self.assertEqual(crb.layer_of("decoder.layers.12.mlp.router.expert_bias"), 12)
        self.assertIsNone(crb.layer_of("embedding.word_embeddings.weight"))
        self.assertEqual(crb.iteration_of(Path("x/iter_0000200")), 200)
        self.assertEqual(crb.iteration_of(Path("x/release")), "release")

    def test_iteration_dirs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for n in (200, 400):
                (root / f"iter_{n:07d}").mkdir()
            (root / "latest_checkpointed_iteration.txt").write_text("400")
            self.assertEqual(crb.iteration_dirs(root, False), [root / "iter_0000400"])
            self.assertEqual(crb.iteration_dirs(root, True), [root / "iter_0000200", root / "iter_0000400"])


if __name__ == "__main__":
    unittest.main()
