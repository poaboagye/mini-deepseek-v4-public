"""The router's per-expert biases, read from Megatron checkpoints: V4's expert_bias or quantile balancing's qb_beta (metrics reference: "Expert bias spread",
"Router bias drift" in SFT, "Router bias change" in RL; spec sections 1.6, 2.7, 3.9).

(the main run's router from 2026-11-26, MAIN_ROUTER=qb). The biases live only in the checkpoints (the router's
expert_bias or qb_beta buffer, [layers, experts] in torch_dist), and the run deletes older checkpoints for
disk, so this is run on the pod before they go. It loads the expert_bias tensors alone (Megatron's
load_tensors_metadata, then load on that subset), not the checkpoint's weights or optimizer state.

Per checkpoint and MoE layer it prints one JSON line: iteration, layer, mean, std, min, max, spread (max - min), and
with --base the mean |change| from the base checkpoint's bias (e.g. the end of pretraining, for SFT and GSPO).

Usage: python -I checkpoint_router_bias.py MEGATRON_PATH CKPT [CKPT ...] [--base CKPT] > router_bias.jsonl
       (CKPT: a checkpoint directory with latest_checkpointed_iteration.txt, or an iter_* directory;
        with --all, every iter_* directory under each CKPT)
"""

import argparse
import json
import os
import re
import socket
import sys
from pathlib import Path


def is_bias_key(key: str) -> bool:
    """V4's sign-rule bias (expert_bias) or quantile balancing's (qb_beta); not qb_beta_accum or qb_beta_count."""
    return key.endswith("expert_bias") or key.endswith("qb_beta")


def layer_of(key: str) -> int | None:
    m = re.search(r"layers\.(\d+)\.", key)
    return int(m.group(1)) if m else None


def iteration_dirs(path: Path, every: bool) -> list[Path]:
    if every:
        return sorted(p for p in path.glob("iter_*") if p.is_dir())
    tracker = path / "latest_checkpointed_iteration.txt"
    if tracker.exists():
        text = tracker.read_text(encoding="utf-8").strip()
        return [path / ("release" if text == "release" else f"iter_{int(text):07d}")]
    return [path]


def bias_stats(biases: dict, base: dict | None = None) -> list[dict]:
    """Per layer: the spread of the bias over experts, and its mean |change| from the base checkpoint."""
    rows = []
    tensors = {k: v for k, v in biases.items() if hasattr(v, "float")}  # never the checkpoint's common state (args)
    for key in sorted(tensors, key=lambda k: (layer_of(k) is None, layer_of(k) or 0, k)):
        t = tensors[key].float()
        old = base.get(key) if base is not None else None
        old = old.float() if hasattr(old, "shape") and old.shape == t.shape else None
        # Megatron's torch_dist checkpoints stack the layers' biases into one [layers, experts] tensor under
        # "decoder.layers.mlp.router.expert_bias" (the rehearsal: 2 layers x 8 experts): one row per layer.
        if layer_of(key) is None and t.dim() == 2:
            parts = [(i, t[i], None if old is None else old[i]) for i in range(t.shape[0])]
        else:
            parts = [(layer_of(key), t.flatten(), None if old is None else old.flatten())]
        for layer, b, o in parts:
            row = {"layer": layer, "key": key, "experts": b.numel(), "mean": float(b.mean()),
                   "std": float(b.std()) if b.numel() > 1 else 0.0, "min": float(b.min()), "max": float(b.max()),
                   "spread": float(b.max() - b.min())}
            if o is not None:
                row["mean_abs_change"] = float((b - o).abs().mean())
            rows.append(row)
    return rows


def only_requested(loaded: dict, wanted: dict) -> dict:
    """Megatron's dist_checkpointing.load returns the checkpoint's common state (args, iteration, ...) merged with
    the requested tensors; keep the requested ones. The rehearsal's run without this stopped at the first
    comparison: "'Namespace' object has no attribute 'float'" (2026-11-26)."""
    return {k: v for k, v in loaded.items() if k in wanted}


def load_biases(megatron_path: str, iter_dir: Path) -> dict:
    """Only the router-bias tensors (expert_bias or qb_beta) of a torch_dist checkpoint, whole, on the CPU."""
    sys.path.insert(0, megatron_path)
    import torch
    from megatron.core.dist_checkpointing import load, load_tensors_metadata

    if not torch.distributed.is_initialized():  # Megatron's loader runs inside a process group; one CPU process here
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ.setdefault("MASTER_PORT", str(s.getsockname()[1]))
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    metadata = load_tensors_metadata(str(iter_dir))
    wanted = {k: v for k, v in metadata.items() if is_bias_key(k)}
    if not wanted:
        return {}
    return only_requested(load(wanted, str(iter_dir), validate_access_integrity=False), wanted)


def iteration_of(iter_dir: Path) -> int | str:
    m = re.fullmatch(r"iter_(\d+)", iter_dir.name)
    return int(m.group(1)) if m else iter_dir.name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("megatron_path")
    ap.add_argument("ckpts", nargs="+", type=Path)
    ap.add_argument("--base", type=Path, help="a checkpoint to measure the change from")
    ap.add_argument("--all", action="store_true", help="every iter_* directory under each CKPT")
    args = ap.parse_args(argv)
    base = None
    if args.base:
        base = load_biases(args.megatron_path, iteration_dirs(args.base, False)[0])
    found = 0
    for ckpt in args.ckpts:
        for iter_dir in iteration_dirs(ckpt, args.all):
            biases = load_biases(args.megatron_path, iter_dir)
            for row in bias_stats(biases, base):
                print(json.dumps({"checkpoint": str(ckpt), "iteration": iteration_of(iter_dir), **row}))
                found += 1
    if not found:
        print("no expert_bias or qb_beta tensors found (a router without a per-expert bias?)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
