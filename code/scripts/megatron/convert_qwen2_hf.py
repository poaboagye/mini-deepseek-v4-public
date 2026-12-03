"""Put Qwen2.5-Math-1.5B's Hugging Face weights into the skeleton checkpoint of qwen_skeleton.sh (the control run,
Ideas Backlog row 33; RUNBOOK part C). Plain PyTorch: no Megatron start-up, only its checkpoint file.

The mapping (Megatron's Transformer Engine layer names, tools/checkpoint/schema_core.py; Hugging Face's
Qwen2ForCausalLM):
  embedding.word_embeddings.weight                              model.embed_tokens.weight, the first rows
  decoder.layers.i.self_attention.linear_qkv.layer_norm_weight  model.layers.i.input_layernorm.weight
  decoder.layers.i.self_attention.linear_qkv.weight and .bias   the q, k and v projections, fused per KV group
  decoder.layers.i.self_attention.linear_proj.weight            self_attn.o_proj.weight
  decoder.layers.i.mlp.linear_fc1.layer_norm_weight             post_attention_layernorm.weight
  decoder.layers.i.mlp.linear_fc1.weight                        [mlp.gate_proj.weight; mlp.up_proj.weight]
  decoder.layers.i.mlp.linear_fc2.weight                        mlp.down_proj.weight
  decoder.final_layernorm.weight                                model.norm.weight
- Fused QKV: Megatron holds, per key-value group g, the group's query heads, then its key head, then its value head
  (heads per group + 2 blocks of head_dim rows). Hugging Face's query heads g*hpg .. (g+1)*hpg-1 share key and value
  head g (repeat_kv), so they are group g.
- SwiGLU: Megatron's linear_fc1 output is chunked in two, the first half through the activation (the gate), the
  second multiplied in (up), as Hugging Face's act(gate(x)) * up(x).
- Tied embeddings (tie_word_embeddings true): the output layer is the embedding. If the file has lm_head.weight, it
  must equal the embedding.
- Vocabulary: Megatron pads the tokenizer's 151,665 tokens to a multiple of 128 (151,680); the model's embedding has
  151,936 rows, of which the first rows are kept (the others are no token's).
Every skeleton tensor except Transformer Engine's _extra_state is replaced, with the skeleton's shape and dtype; a key
missing on either side is refused, and the model's dimensions must match the skeleton's own args.

Usage: python convert_qwen2_hf.py SKELETON_DIR HF_DIR OUT_DIR
  SKELETON_DIR: qwen_skeleton.sh's --save folder (Megatron's torch format: latest_checkpointed_iteration.txt and
                iter_XXXXXXX/mp_rank_00/model_optim_rng.pt). Loading it unpickles Megatron's args, so Megatron must
                be importable (PYTHONPATH) and the file must be one we made.
  HF_DIR:       the Hugging Face model folder (config.json and model.safetensors, or a sharded index).
  OUT_DIR:      created (it must not exist): the skeleton's layout with the weights replaced, and conversion.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

CKPT_FILE = "model_optim_rng.pt"
TRACKER = "latest_checkpointed_iteration.txt"


def fuse_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_kv_heads: int, head_dim: int) -> torch.Tensor:
    """Megatron's fused QKV (weights [rows, hidden] or biases [rows]) from the separate projections."""
    rest = q.shape[1:]
    q = q.reshape(num_kv_heads, -1, *rest)
    k = k.reshape(num_kv_heads, head_dim, *rest)
    v = v.reshape(num_kv_heads, head_dim, *rest)
    return torch.cat([q, k, v], dim=1).reshape(-1, *rest)


def split_qkv(fused: torch.Tensor, num_heads: int, num_kv_heads: int, head_dim: int):
    """The inverse of fuse_qkv: (q, k, v) in Hugging Face's layout."""
    per_group = num_heads // num_kv_heads
    rest = fused.shape[1:]
    grouped = fused.reshape(num_kv_heads, (per_group + 2) * head_dim, *rest)
    q, k, v = torch.split(grouped, [per_group * head_dim, head_dim, head_dim], dim=1)
    return q.reshape(-1, *rest), k.reshape(-1, *rest), v.reshape(-1, *rest)


def map_qwen2(hf: dict[str, torch.Tensor], num_layers: int, num_kv_heads: int, head_dim: int) -> dict[str, torch.Tensor]:
    """Megatron-named tensors from a Qwen2ForCausalLM state dict. Every Hugging Face tensor must be used (lm_head only
    as a check: tied embeddings)."""
    used = set()

    def take(name: str) -> torch.Tensor:
        used.add(name)
        return hf[name]

    out = {"embedding.word_embeddings.weight": take("model.embed_tokens.weight"),
           "decoder.final_layernorm.weight": take("model.norm.weight")}
    for i in range(num_layers):
        hf_l, mc_l = f"model.layers.{i}.", f"decoder.layers.{i}."
        attn = mc_l + "self_attention."
        out[attn + "linear_qkv.layer_norm_weight"] = take(hf_l + "input_layernorm.weight")
        for part in ("weight", "bias"):
            out[attn + f"linear_qkv.{part}"] = fuse_qkv(take(hf_l + f"self_attn.q_proj.{part}"),
                                                       take(hf_l + f"self_attn.k_proj.{part}"),
                                                       take(hf_l + f"self_attn.v_proj.{part}"), num_kv_heads, head_dim)
        out[attn + "linear_proj.weight"] = take(hf_l + "self_attn.o_proj.weight")
        out[mc_l + "mlp.linear_fc1.layer_norm_weight"] = take(hf_l + "post_attention_layernorm.weight")
        out[mc_l + "mlp.linear_fc1.weight"] = torch.cat([take(hf_l + "mlp.gate_proj.weight"),
                                                         take(hf_l + "mlp.up_proj.weight")], dim=0)
        out[mc_l + "mlp.linear_fc2.weight"] = take(hf_l + "mlp.down_proj.weight")
    if "lm_head.weight" in hf:
        used.add("lm_head.weight")
        if not torch.equal(hf["lm_head.weight"], hf["model.embed_tokens.weight"]):
            raise ValueError("lm_head.weight differs from the embedding: this converter is for tied embeddings")
    unused = sorted(set(hf) - used)
    if unused:
        raise ValueError(f"{len(unused)} Hugging Face tensors have no Megatron place, e.g. {unused[:5]}")
    return out


def fill_skeleton(model_state: dict, mapped: dict[str, torch.Tensor]) -> dict:
    """The skeleton's model state with every tensor but _extra_state replaced; returns what was done."""
    expected = {k for k in model_state if not k.endswith("_extra_state")}
    missing, extra = sorted(expected - set(mapped)), sorted(set(mapped) - expected)
    if missing or extra:
        raise ValueError(f"keys differ: skeleton without a Hugging Face tensor {missing[:5]} ({len(missing)}); "
                         f"Hugging Face tensors without a skeleton key {extra[:5]} ({len(extra)})")
    report = {"replaced": 0, "kept_extra_state": len(model_state) - len(expected)}
    for key in sorted(expected):
        target, source = model_state[key], mapped[key]
        if key == "embedding.word_embeddings.weight" and source.shape[0] != target.shape[0]:
            if source.shape[0] < target.shape[0]:
                raise ValueError(f"the embedding has {source.shape[0]} rows, Megatron's vocabulary {target.shape[0]}")
            report["embedding_rows"] = {"kept": target.shape[0], "of": source.shape[0]}
            source = source[:target.shape[0]]
        if tuple(source.shape) != tuple(target.shape):
            raise ValueError(f"{key}: shape {tuple(source.shape)} against the skeleton's {tuple(target.shape)}")
        model_state[key] = source.to(dtype=target.dtype).contiguous().clone()
        report["replaced"] += 1
    return report


def load_hf_weights(hf_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    index = hf_dir / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    state: dict[str, torch.Tensor] = {}
    for name in files:
        state.update(load_file(str(hf_dir / name)))
    return state


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_file(ckpt_dir: Path) -> Path:
    iteration = (ckpt_dir / TRACKER).read_text().strip()
    return ckpt_dir / f"iter_{int(iteration):07d}" / "mp_rank_00" / CKPT_FILE


def check_dims(args, config: dict) -> tuple[int, int, int]:
    """(num_layers, num_kv_heads, head_dim) from the Hugging Face config, checked against the skeleton's args."""
    layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
    kv_heads, hidden = config["num_key_value_heads"], config["hidden_size"]
    pairs = {"num_layers": layers, "hidden_size": hidden, "num_attention_heads": heads,
             "num_query_groups": kv_heads, "ffn_hidden_size": config["intermediate_size"]}
    wrong = {k: (getattr(args, k, None), v) for k, v in pairs.items() if getattr(args, k, None) != v}
    if wrong:
        raise ValueError(f"the skeleton's args differ from the model's config (skeleton, config): {wrong}")
    if not config.get("tie_word_embeddings", False) or getattr(args, "untie_embeddings_and_output_weights", False):
        raise ValueError("this converter is for tied embeddings, in both the model and the skeleton")
    return layers, kv_heads, hidden // heads


def convert(skeleton: Path, hf_dir: Path, out: Path) -> dict:
    source_file = checkpoint_file(skeleton)
    state = torch.load(source_file, map_location="cpu", weights_only=False)  # our own file: Megatron's args inside
    config = json.loads((hf_dir / "config.json").read_text())
    layers, kv_heads, head_dim = check_dims(state["args"], config)
    mapped = map_qwen2(load_hf_weights(hf_dir), layers, kv_heads, head_dim)
    report = fill_skeleton(state["model"], mapped)
    shutil.copytree(skeleton, out, ignore=shutil.ignore_patterns(CKPT_FILE))  # refuses an existing folder
    target = out / source_file.relative_to(skeleton)
    torch.save(state, target)
    record = {
        "hf_dir": str(hf_dir), "skeleton": str(source_file), "out": str(target),
        "model_config": {k: config[k] for k in ("num_hidden_layers", "hidden_size", "intermediate_size",
                                                 "num_attention_heads", "num_key_value_heads", "rope_theta",
                                                 "rms_norm_eps", "vocab_size", "tie_word_embeddings")},
        "sha256": {name: _sha256(hf_dir / name) for name in sorted(p.name for p in hf_dir.glob("*.safetensors"))},
        **report,
    }
    (out / "conversion.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("skeleton_dir", type=Path)
    parser.add_argument("hf_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    record = convert(args.skeleton_dir, args.hf_dir, args.out_dir)
    print(json.dumps({k: record[k] for k in ("replaced", "kept_extra_state", "out")} |
                     {"embedding_rows": record.get("embedding_rows")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
