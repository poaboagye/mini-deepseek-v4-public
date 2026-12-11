"""Write a Megatron checkpoint of a Qwen2 model (the control run's GSPO model, trained from Qwen2.5-Math-1.5B) as a
Hugging Face model folder. It is the inverse of convert_qwen2_hf.py, which put the base model's weights into
Megatron, and it uses the same tensor mapping (see that file's docstring). Plain PyTorch: no Megatron start-up.

The base Hugging Face folder the run started from supplies the tensor names, shapes and dtypes, the config, and the
embedding rows Megatron does not hold. Megatron pads the tokenizer's 151,665 tokens to 151,680 rows; the model has
151,936, and the rows from 151,680 on belong to no token, so they are copied from the base unchanged.

Checks, each fatal: every Megatron tensor except Transformer Engine's _extra_state is used; every base tensor gets a
value of its own shape and dtype; and mapping the result back with convert_qwen2_hf.map_qwen2 gives the checkpoint's
tensors bit for bit.

Loading the checkpoint unpickles Megatron's args. Megatron need not be installed: classes from megatron,
transformer_engine and apex become empty stand-ins, and only plain values (num_layers and so on) are read. Use it only
on checkpoints you made, because unpickling runs code that a file asks for.

Usage: python export_qwen2_hf.py CKPT_DIR BASE_HF_DIR OUT_DIR [--iteration N]
  CKPT_DIR:     Megatron's torch format: latest_checkpointed_iteration.txt and iter_XXXXXXX/mp_rank_00/model_optim_rng.pt
  BASE_HF_DIR:  the base model folder (config.json and model.safetensors, or a sharded index)
  OUT_DIR:      created (it must not exist): model.safetensors, config.json (the base's, copied unchanged) and
                export.json (the inputs' SHA-256 digests and the checks). Add the run's tokenizer files and a
                generation_config.json to make it a complete model folder.
  --iteration:  export iter_N instead of the iteration latest_checkpointed_iteration.txt names
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_qwen2_hf as cq  # noqa: E402  (the mapping, split_qkv and the file helpers)

STUB_PACKAGES = ("megatron", "transformer_engine", "apex")
SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class _StandIn:
    """An empty object in place of a Megatron class found in the pickled checkpoint."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_pickled_state"] = state


class _StandInUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in STUB_PACKAGES:
            return type(name, (_StandIn,), {"__module__": module})
        return super().find_class(module, name)


def load_checkpoint(ckpt_dir: Path, iteration: int | None = None) -> tuple[Path, dict]:
    """(the file, its contents) for iter_N, or for the iteration the tracker file names."""
    if iteration is None:
        path = cq.checkpoint_file(ckpt_dir)
    else:
        path = ckpt_dir / f"iter_{iteration:07d}" / "mp_rank_00" / cq.CKPT_FILE
    stub = types.ModuleType("stand_in_pickle")
    stub.Unpickler, stub.load = _StandInUnpickler, pickle.load
    return path, torch.load(path, map_location="cpu", weights_only=False, pickle_module=stub)


def base_layout(base_dir: Path) -> tuple[dict[str, tuple[tuple[int, ...], torch.dtype]], torch.Tensor]:
    """The base model's tensors as {name: (shape, dtype)}, and its embedding. Only the embedding is read into memory."""
    from safetensors import safe_open

    index = base_dir / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    layout, embedding = {}, None
    for name in files:
        with safe_open(str(base_dir / name), framework="pt") as f:
            for key in f.keys():
                part = f.get_slice(key)
                layout[key] = (tuple(part.get_shape()), SAFETENSORS_DTYPES[part.get_dtype()])
                if key == "model.embed_tokens.weight":
                    embedding = f.get_tensor(key)
    if embedding is None:
        raise ValueError("the base model has no model.embed_tokens.weight")
    return layout, embedding


def unmap_qwen2(mc: dict, layout: dict, base_embedding: torch.Tensor, num_layers: int, num_heads: int,
                num_kv_heads: int, head_dim: int) -> dict[str, torch.Tensor]:
    """Hugging Face Qwen2 tensors from Megatron-named ones: the inverse of convert_qwen2_hf.map_qwen2."""
    used = set()

    def take(name: str) -> torch.Tensor:
        if name not in mc or not torch.is_tensor(mc[name]):
            raise KeyError(f"the checkpoint has no tensor {name}")
        used.add(name)
        return mc[name]

    rows = take("embedding.word_embeddings.weight")
    if rows.shape[0] > base_embedding.shape[0] or rows.shape[1:] != base_embedding.shape[1:]:
        raise ValueError(f"the checkpoint's embedding {tuple(rows.shape)} does not fit the base's "
                         f"{tuple(base_embedding.shape)}")
    embedding = base_embedding.clone()
    embedding[: rows.shape[0]] = rows.to(embedding.dtype)
    out = {"model.embed_tokens.weight": embedding, "model.norm.weight": take("decoder.final_layernorm.weight")}
    for i in range(num_layers):
        hf_l, mc_l = f"model.layers.{i}.", f"decoder.layers.{i}."
        attn = mc_l + "self_attention."
        out[hf_l + "input_layernorm.weight"] = take(attn + "linear_qkv.layer_norm_weight")
        for part in ("weight", "bias"):
            q, k, v = cq.split_qkv(take(attn + f"linear_qkv.{part}"), num_heads, num_kv_heads, head_dim)
            out[hf_l + f"self_attn.q_proj.{part}"] = q
            out[hf_l + f"self_attn.k_proj.{part}"] = k
            out[hf_l + f"self_attn.v_proj.{part}"] = v
        out[hf_l + "self_attn.o_proj.weight"] = take(attn + "linear_proj.weight")
        out[hf_l + "post_attention_layernorm.weight"] = take(mc_l + "mlp.linear_fc1.layer_norm_weight")
        gate, up = torch.chunk(take(mc_l + "mlp.linear_fc1.weight"), 2, dim=0)  # SwiGLU: gate first, then up
        out[hf_l + "mlp.gate_proj.weight"], out[hf_l + "mlp.up_proj.weight"] = gate, up
        out[hf_l + "mlp.down_proj.weight"] = take(mc_l + "mlp.linear_fc2.weight")
    if "lm_head.weight" in layout:
        out["lm_head.weight"] = embedding.clone()  # tied embeddings: the output layer is the embedding

    unused = sorted(k for k, v in mc.items() if torch.is_tensor(v) and not k.endswith("_extra_state") and k not in used)
    if unused:
        raise ValueError(f"{len(unused)} checkpoint tensors have no Hugging Face place, e.g. {unused[:5]}")
    missing, extra = sorted(set(layout) - set(out)), sorted(set(out) - set(layout))
    if missing or extra:
        raise ValueError(f"names differ from the base model: missing {missing[:5]} ({len(missing)}), "
                         f"extra {extra[:5]} ({len(extra)})")
    for key, tensor in out.items():
        shape, dtype = layout[key]
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(f"{key}: {tuple(tensor.shape)} {tensor.dtype} against the base's {shape} {dtype}")
    return {k: v.contiguous() for k, v in out.items()}


def round_trip(hf: dict[str, torch.Tensor], mc: dict, num_layers: int, num_kv_heads: int, head_dim: int) -> int:
    """Map the export back with convert_qwen2_hf.map_qwen2; every tensor must equal the checkpoint's, bit for bit."""
    back = cq.map_qwen2(hf, num_layers, num_kv_heads, head_dim)
    rows = mc["embedding.word_embeddings.weight"].shape[0]
    back["embedding.word_embeddings.weight"] = back["embedding.word_embeddings.weight"][:rows]
    for key, tensor in back.items():
        if not torch.equal(tensor, mc[key]):
            raise ValueError(f"the round trip changed {key}")
    return len(back)


def export(ckpt_dir: Path, base_dir: Path, out: Path, iteration: int | None = None) -> dict:
    from safetensors.torch import save_file

    source, state = load_checkpoint(ckpt_dir, iteration)
    config = json.loads((base_dir / "config.json").read_text())
    layers, kv_heads, head_dim = cq.check_dims(state["args"], config)
    layout, base_embedding = base_layout(base_dir)
    hf = unmap_qwen2(state["model"], layout, base_embedding, layers, config["num_attention_heads"], kv_heads, head_dim)
    checked = round_trip(hf, state["model"], layers, kv_heads, head_dim)
    out.mkdir(parents=True, exist_ok=False)
    save_file(hf, str(out / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy2(base_dir / "config.json", out / "config.json")
    rows = state["model"]["embedding.word_embeddings.weight"].shape[0]
    record = {
        "checkpoint": str(source.relative_to(ckpt_dir)),
        "iteration": state.get("iteration"),
        "sha256": {
            "checkpoint": cq._sha256(source),
            "base": {p.name: cq._sha256(p) for p in sorted(base_dir.glob("*.safetensors"))},
            "base_config.json": cq._sha256(base_dir / "config.json"),
            "model.safetensors": cq._sha256(out / "model.safetensors"),
        },
        "tensors": len(hf),
        "round_trip_equal": checked,
        "embedding_rows": {"from_checkpoint": rows, "from_base": base_embedding.shape[0] - rows,
                           "of": base_embedding.shape[0]},
    }
    (out / "export.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ckpt_dir", type=Path)
    parser.add_argument("base_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--iteration", type=int, default=None)
    args = parser.parse_args(argv)
    record = export(args.ckpt_dir, args.base_dir, args.out_dir, args.iteration)
    print(json.dumps({k: record[k] for k in ("iteration", "tensors", "round_trip_equal", "embedding_rows")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
