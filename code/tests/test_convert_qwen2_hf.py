"""Unit tests for scripts/megatron/convert_qwen2_hf.py (Hugging Face Qwen2 weights into a Megatron skeleton), on tiny
random tensors: the fused QKV and SwiGLU layouts are checked against how Megatron's layers read them.

Run:  ../.venv/bin/python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "scripts" / "megatron")]

import convert_qwen2_hf as cq  # noqa: E402

LAYERS, HIDDEN, HEADS, KV, HEAD_DIM, FFN, VOCAB, PADDED = 2, 8, 4, 2, 2, 6, 20, 16


def hf_state(seed=0, lm_head=False):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    state = {"model.embed_tokens.weight": r(VOCAB, HIDDEN), "model.norm.weight": r(HIDDEN)}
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
        state["lm_head.weight"] = state["model.embed_tokens.weight"].clone()
    return {k: v.to(torch.bfloat16) for k, v in state.items()}


def skeleton_model():
    """A Megatron-style model state: the TE names, zeros of the right shapes in bf16, and _extra_state entries."""
    qkv_rows = (HEADS + 2 * KV) * HEAD_DIM
    state = {"embedding.word_embeddings.weight": torch.zeros(PADDED, HIDDEN, dtype=torch.bfloat16),
             "decoder.final_layernorm.weight": torch.zeros(HIDDEN, dtype=torch.bfloat16),
             "decoder.final_layernorm._extra_state": None}
    for i in range(LAYERS):
        d = f"decoder.layers.{i}."
        state.update({d + "self_attention.linear_qkv.layer_norm_weight": torch.zeros(HIDDEN, dtype=torch.bfloat16),
                      d + "self_attention.linear_qkv.weight": torch.zeros(qkv_rows, HIDDEN, dtype=torch.bfloat16),
                      d + "self_attention.linear_qkv.bias": torch.zeros(qkv_rows, dtype=torch.bfloat16),
                      d + "self_attention.linear_qkv._extra_state": None,
                      d + "self_attention.linear_proj.weight": torch.zeros(HIDDEN, HEADS * HEAD_DIM, dtype=torch.bfloat16),
                      d + "self_attention.linear_proj._extra_state": None,
                      d + "mlp.linear_fc1.layer_norm_weight": torch.zeros(HIDDEN, dtype=torch.bfloat16),
                      d + "mlp.linear_fc1.weight": torch.zeros(2 * FFN, HIDDEN, dtype=torch.bfloat16),
                      d + "mlp.linear_fc1._extra_state": None,
                      d + "mlp.linear_fc2.weight": torch.zeros(HIDDEN, FFN, dtype=torch.bfloat16),
                      d + "mlp.linear_fc2._extra_state": None})
    return state


SKELETON_ARGS = SimpleNamespace(num_layers=LAYERS, hidden_size=HIDDEN, num_attention_heads=HEADS, num_query_groups=KV,
                                ffn_hidden_size=FFN, untie_embeddings_and_output_weights=False)
CONFIG = {"num_hidden_layers": LAYERS, "hidden_size": HIDDEN, "intermediate_size": FFN, "num_attention_heads": HEADS,
          "num_key_value_heads": KV, "rope_theta": 10000, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
          "tie_word_embeddings": True}


class TestLayouts(unittest.TestCase):
    def test_fuse_and_split_are_inverse(self):
        hf = hf_state()
        q, k, v = (hf[f"model.layers.0.self_attn.{n}_proj.weight"] for n in "qkv")
        for a, b in zip(cq.split_qkv(cq.fuse_qkv(q, k, v, KV, HEAD_DIM), HEADS, KV, HEAD_DIM), (q, k, v)):
            self.assertTrue(torch.equal(a, b))
        qb, kb, vb = (hf[f"model.layers.0.self_attn.{n}_proj.bias"] for n in "qkv")
        for a, b in zip(cq.split_qkv(cq.fuse_qkv(qb, kb, vb, KV, HEAD_DIM), HEADS, KV, HEAD_DIM), (qb, kb, vb)):
            self.assertTrue(torch.equal(a, b))

    def test_megatron_reads_the_fused_qkv_as_hugging_face_heads(self):
        """Megatron's SelfAttention.get_query_key_value_tensors: view the fused output as [groups, (hpg + 2) * hd],
        split [hpg*hd, hd, hd], and query heads come out group-major. They must be Hugging Face's heads, with key and
        value head g serving query heads g*hpg .. (g+1)*hpg-1 (repeat_kv)."""
        hf = {k: v.float() for k, v in hf_state().items()}
        p = "model.layers.0.self_attn."
        fused_w = cq.fuse_qkv(hf[p + "q_proj.weight"], hf[p + "k_proj.weight"], hf[p + "v_proj.weight"], KV, HEAD_DIM)
        fused_b = cq.fuse_qkv(hf[p + "q_proj.bias"], hf[p + "k_proj.bias"], hf[p + "v_proj.bias"], KV, HEAD_DIM)
        x = torch.randn(5, HIDDEN)
        mixed = (x @ fused_w.T + fused_b).view(5, KV, (HEADS // KV + 2) * HEAD_DIM)
        q, k, v = torch.split(mixed, [HEADS // KV * HEAD_DIM, HEAD_DIM, HEAD_DIM], dim=2)
        q = q.reshape(5, HEADS, HEAD_DIM)
        hf_q = (x @ hf[p + "q_proj.weight"].T + hf[p + "q_proj.bias"]).view(5, HEADS, HEAD_DIM)
        hf_k = (x @ hf[p + "k_proj.weight"].T + hf[p + "k_proj.bias"]).view(5, KV, HEAD_DIM)
        hf_v = (x @ hf[p + "v_proj.weight"].T + hf[p + "v_proj.bias"]).view(5, KV, HEAD_DIM)
        self.assertTrue(torch.allclose(q, hf_q, atol=1e-5))
        self.assertTrue(torch.allclose(k.squeeze(2) if k.dim() == 4 else k, hf_k, atol=1e-5))
        self.assertTrue(torch.allclose(v, hf_v, atol=1e-5))

    def test_megatron_swiglu_on_the_stacked_fc1_is_hugging_faces_mlp(self):
        hf = {k: v.float() for k, v in hf_state().items()}
        p = "model.layers.1.mlp."
        mapped = cq.map_qwen2(hf_state(), LAYERS, KV, HEAD_DIM)
        fc1 = mapped["decoder.layers.1.mlp.linear_fc1.weight"].float()
        x = torch.randn(3, HIDDEN)
        a, b = torch.chunk(x @ fc1.T, 2, dim=-1)  # Megatron's swiglu: silu(first half) * second half
        megatron = torch.nn.functional.silu(a) * b
        hugging_face = torch.nn.functional.silu(x @ hf[p + "gate_proj.weight"].T) * (x @ hf[p + "up_proj.weight"].T)
        self.assertTrue(torch.allclose(megatron, hugging_face, atol=2e-2))  # bf16 weights


class TestFill(unittest.TestCase):
    def test_every_tensor_replaced_dtype_kept_embedding_trimmed(self):
        hf, model = hf_state(), skeleton_model()
        report = cq.fill_skeleton(model, cq.map_qwen2(hf, LAYERS, KV, HEAD_DIM))
        self.assertEqual(report["replaced"], 2 + LAYERS * 7)
        self.assertEqual(report["kept_extra_state"], 1 + LAYERS * 4)
        self.assertEqual(report["embedding_rows"], {"kept": PADDED, "of": VOCAB})
        self.assertTrue(torch.equal(model["embedding.word_embeddings.weight"], hf["model.embed_tokens.weight"][:PADDED]))
        self.assertTrue(torch.equal(model["decoder.layers.1.mlp.linear_fc2.weight"], hf["model.layers.1.mlp.down_proj.weight"]))
        self.assertTrue(all(v is None for k, v in model.items() if k.endswith("_extra_state")))
        self.assertTrue(all(v.dtype == torch.bfloat16 for k, v in model.items() if not k.endswith("_extra_state")))

    def test_refusals(self):
        mapped = cq.map_qwen2(hf_state(), LAYERS, KV, HEAD_DIM)
        model = skeleton_model()
        model["output_layer.weight"] = torch.zeros(PADDED, HIDDEN, dtype=torch.bfloat16)  # an untied skeleton
        with self.assertRaisesRegex(ValueError, "keys differ"):
            cq.fill_skeleton(model, dict(mapped))
        wrong = skeleton_model()
        wrong["decoder.layers.0.mlp.linear_fc2.weight"] = torch.zeros(HIDDEN, FFN + 1, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "shape"):
            cq.fill_skeleton(wrong, dict(mapped))
        small = dict(mapped)
        small["embedding.word_embeddings.weight"] = small["embedding.word_embeddings.weight"][:PADDED - 1]
        with self.assertRaisesRegex(ValueError, "rows"):
            cq.fill_skeleton(skeleton_model(), small)

    def test_hugging_face_side_checks(self):
        cq.map_qwen2(hf_state(lm_head=True), LAYERS, KV, HEAD_DIM)  # tied lm_head: accepted
        untied = hf_state(lm_head=True)
        untied["lm_head.weight"] = untied["lm_head.weight"] + 1
        with self.assertRaisesRegex(ValueError, "tied"):
            cq.map_qwen2(untied, LAYERS, KV, HEAD_DIM)
        extra = hf_state()
        extra["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "no Megatron place"):
            cq.map_qwen2(extra, LAYERS, KV, HEAD_DIM)

    def test_dimension_checks(self):
        self.assertEqual(cq.check_dims(SKELETON_ARGS, CONFIG), (LAYERS, KV, HEAD_DIM))
        with self.assertRaisesRegex(ValueError, "num_query_groups"):
            cq.check_dims(SimpleNamespace(**{**vars(SKELETON_ARGS), "num_query_groups": 4}), CONFIG)
        with self.assertRaisesRegex(ValueError, "tied"):
            cq.check_dims(SKELETON_ARGS, {**CONFIG, "tie_word_embeddings": False})


class TestConvert(unittest.TestCase):
    def test_end_to_end_files(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skeleton, hf_dir, out = root / "skeleton", root / "hf", root / "out"
            (skeleton / "iter_0000001" / "mp_rank_00").mkdir(parents=True)
            (skeleton / cq.TRACKER).write_text("1")
            torch.save({"args": SKELETON_ARGS, "model": skeleton_model(), "iteration": 1, "checkpoint_version": 3.0},
                       skeleton / "iter_0000001" / "mp_rank_00" / cq.CKPT_FILE)
            hf_dir.mkdir()
            (hf_dir / "config.json").write_text(json.dumps(CONFIG))
            hf = hf_state()
            save_file(hf, str(hf_dir / "model.safetensors"))
            record = cq.convert(skeleton, hf_dir, out)
            self.assertEqual((out / cq.TRACKER).read_text(), "1")
            state = torch.load(cq.checkpoint_file(out), map_location="cpu", weights_only=False)
            self.assertEqual(state["iteration"], 1)
            self.assertTrue(torch.equal(state["model"]["decoder.final_layernorm.weight"], hf["model.norm.weight"]))
            self.assertIn("model.safetensors", record["sha256"])
            self.assertTrue((out / "conversion.json").is_file())
            with self.assertRaises(FileExistsError):
                cq.convert(skeleton, hf_dir, out)


if __name__ == "__main__":
    unittest.main()
