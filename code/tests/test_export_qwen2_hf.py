"""Unit tests for scripts/megatron/export_qwen2_hf.py (a Megatron checkpoint of a Qwen2 model written as a Hugging
Face folder), on tiny random tensors: the export must invert convert_qwen2_hf.map_qwen2 exactly, take the embedding
rows past Megatron's padded vocabulary from the base, refuse tensors without a place, and load a checkpoint whose
pickled args hold Megatron classes while Megatron is not installed.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts" / "megatron")]

import convert_qwen2_hf as cq  # noqa: E402
import export_qwen2_hf as ex  # noqa: E402

LAYERS, HIDDEN, HEADS, KV, HEAD_DIM, FFN, VOCAB, PADDED = 2, 8, 4, 2, 2, 6, 20, 16
EMB = "model.embed_tokens.weight"
MC_EMB = "embedding.word_embeddings.weight"
CONFIG = {"num_hidden_layers": LAYERS, "hidden_size": HIDDEN, "intermediate_size": FFN, "num_attention_heads": HEADS,
          "num_key_value_heads": KV, "rope_theta": 10000, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
          "tie_word_embeddings": True}


def hf_state(seed=0, lm_head=False):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    state = {EMB: r(VOCAB, HIDDEN), "model.norm.weight": r(HIDDEN)}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        state.update({p + "input_layernorm.weight": r(HIDDEN), p + "post_attention_layernorm.weight": r(HIDDEN),
                      p + "self_attn.q_proj.weight": r(HEADS * HEAD_DIM, HIDDEN), p + "self_attn.q_proj.bias": r(HEADS * HEAD_DIM),
                      p + "self_attn.k_proj.weight": r(KV * HEAD_DIM, HIDDEN), p + "self_attn.k_proj.bias": r(KV * HEAD_DIM),
                      p + "self_attn.v_proj.weight": r(KV * HEAD_DIM, HIDDEN), p + "self_attn.v_proj.bias": r(KV * HEAD_DIM),
                      p + "self_attn.o_proj.weight": r(HIDDEN, HEADS * HEAD_DIM),
                      p + "mlp.gate_proj.weight": r(FFN, HIDDEN), p + "mlp.up_proj.weight": r(FFN, HIDDEN),
                      p + "mlp.down_proj.weight": r(HIDDEN, FFN)})
    if lm_head:
        state["lm_head.weight"] = state[EMB].clone()
    return {k: v.to(torch.bfloat16) for k, v in state.items()}


def megatron_state(hf):
    """What a trained checkpoint holds: Megatron names, the padded vocabulary's rows, and _extra_state entries."""
    mc = {k: v.clone() for k, v in cq.map_qwen2(hf, LAYERS, KV, HEAD_DIM).items()}
    mc[MC_EMB] = mc[MC_EMB][:PADDED].clone()
    mc["decoder.final_layernorm._extra_state"] = torch.zeros(0, dtype=torch.uint8)
    mc["output_layer._extra_state"] = None
    for i in range(LAYERS):
        mc[f"decoder.layers.{i}.self_attention.linear_qkv._extra_state"] = torch.zeros(0, dtype=torch.uint8)
    return mc


def layout(hf):
    return {k: (tuple(v.shape), v.dtype) for k, v in hf.items()}


class TestUnmap(unittest.TestCase):
    def test_inverts_map_exactly(self):
        for lm_head in (False, True):
            hf = hf_state(lm_head=lm_head)
            mc = megatron_state(hf)
            out = ex.unmap_qwen2(mc, layout(hf), hf[EMB], LAYERS, HEADS, KV, HEAD_DIM)
            self.assertEqual(set(out), set(hf))
            for key in hf:
                self.assertTrue(torch.equal(out[key], hf[key]), key)
            self.assertEqual(ex.round_trip(out, mc, LAYERS, KV, HEAD_DIM),
                             sum(1 for k, v in mc.items() if torch.is_tensor(v) and not k.endswith("_extra_state")))

    def test_trained_rows_from_the_checkpoint_the_rest_from_the_base(self):
        hf = hf_state()
        mc = megatron_state(hf)
        mc[MC_EMB] = torch.full_like(mc[MC_EMB], 3.0)  # "trained" rows
        out = ex.unmap_qwen2(mc, layout(hf), hf[EMB], LAYERS, HEADS, KV, HEAD_DIM)
        self.assertTrue(torch.equal(out[EMB][:PADDED], mc[MC_EMB]))
        self.assertTrue(torch.equal(out[EMB][PADDED:], hf[EMB][PADDED:]))

    def test_refuses_what_does_not_fit(self):
        hf = hf_state()
        extra = megatron_state(hf)
        extra["decoder.layers.0.mlp.router.weight"] = torch.zeros(2, HIDDEN, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "no Hugging Face place"):
            ex.unmap_qwen2(extra, layout(hf), hf[EMB], LAYERS, HEADS, KV, HEAD_DIM)
        missing = megatron_state(hf)
        del missing["decoder.layers.1.mlp.linear_fc2.weight"]
        with self.assertRaises(KeyError):
            ex.unmap_qwen2(missing, layout(hf), hf[EMB], LAYERS, HEADS, KV, HEAD_DIM)
        renamed = dict(layout(hf), **{"model.layers.0.extra.weight": ((HIDDEN,), torch.bfloat16)})
        with self.assertRaisesRegex(ValueError, "names differ"):
            ex.unmap_qwen2(megatron_state(hf), renamed, hf[EMB], LAYERS, HEADS, KV, HEAD_DIM)
        wrong_dtype = dict(layout(hf), **{"model.norm.weight": ((HIDDEN,), torch.float32)})
        with self.assertRaisesRegex(ValueError, "model.norm.weight"):
            ex.unmap_qwen2(megatron_state(hf), wrong_dtype, hf[EMB], LAYERS, HEADS, KV, HEAD_DIM)


class FakeBackend:
    """A stand-in for a Megatron enum value in the pickled args."""

    def __init__(self, value):
        self.value = value

    def __reduce__(self):
        return (type(self), (self.value,))


def save_with_fake_megatron(obj, path):
    """torch.save while a module named megatron.core.fake_enums exists, then remove it again."""
    names = ["megatron", "megatron.core", "megatron.core.fake_enums"]
    modules = {n: types.ModuleType(n) for n in names}
    modules["megatron.core.fake_enums"].FakeBackend = FakeBackend
    FakeBackend.__module__ = "megatron.core.fake_enums"
    sys.modules.update(modules)
    try:
        torch.save(obj, path)
    finally:
        for n in names:
            sys.modules.pop(n, None)


class TestExport(unittest.TestCase):
    def test_end_to_end_without_megatron(self):
        from safetensors.torch import load_file, save_file

        hf = hf_state(seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = tmp / "base"
            base.mkdir()
            save_file(hf, str(base / "model.safetensors"))
            (base / "config.json").write_text(json.dumps(CONFIG))
            ckpt = tmp / "ckpt"
            (ckpt / "iter_0000007" / "mp_rank_00").mkdir(parents=True)
            (ckpt / "latest_checkpointed_iteration.txt").write_text("7")
            args = argparse.Namespace(num_layers=LAYERS, hidden_size=HIDDEN, num_attention_heads=HEADS,
                                      num_query_groups=KV, ffn_hidden_size=FFN,
                                      untie_embeddings_and_output_weights=False, attention_backend=FakeBackend(5))
            save_with_fake_megatron({"args": args, "iteration": 7, "model": megatron_state(hf)},
                                    ckpt / "iter_0000007" / "mp_rank_00" / "model_optim_rng.pt")
            self.assertNotIn("megatron", sys.modules)

            record = ex.export(ckpt, base, tmp / "out")
            out = load_file(str(tmp / "out" / "model.safetensors"))
            self.assertEqual(set(out), set(hf))
            for key in hf:
                self.assertTrue(torch.equal(out[key], hf[key]), key)
            self.assertEqual((tmp / "out" / "config.json").read_text(), (base / "config.json").read_text())
            saved = json.loads((tmp / "out" / "export.json").read_text())
            self.assertEqual(saved, record)
            self.assertEqual(record["iteration"], 7)
            self.assertEqual(record["checkpoint"], "iter_0000007/mp_rank_00/model_optim_rng.pt")
            self.assertEqual(record["embedding_rows"], {"from_checkpoint": PADDED, "from_base": VOCAB - PADDED,
                                                        "of": VOCAB})
            self.assertEqual(record["round_trip_equal"], 2 + LAYERS * 7)  # embedding, final norm, 7 per layer
            self.assertNotIn(str(tmp), json.dumps(record))  # relative paths only
            with self.assertRaises(FileExistsError):
                ex.export(ckpt, base, tmp / "out")
            _, state = ex.load_checkpoint(ckpt, iteration=7)
            self.assertEqual(state["args"].attention_backend.__class__.__module__, "megatron.core.fake_enums")


if __name__ == "__main__":
    unittest.main()
