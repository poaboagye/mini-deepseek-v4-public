"""How much of one GSPO update reached the bf16 weights (spec section 23, item 6; section 3.13).

Under --bf16, Megatron keeps fp32 main weights in the optimizer and runs every forward on bf16 copies of them. An
update that moves an fp32 weight by less than half a bf16 step leaves its bf16 copy unchanged, and the next forward
does not see it. So a very small learning rate can look harmless (clipping and KL near 0) only because it barely
reached the model.

This compares the bf16 weights a calibration run saved after its one GSPO step (CALIBRATION=1 CALIBRATION_SAVE=1
gspo.sh, 4 optimizer updates) with the SFT checkpoint it started from, tensor by tensor, and reports the share of
weights whose saved value changed: overall, and by part of the model. The router's expert bias is reported apart: the
V4 router moves it by its own rule (--moe-router-bias-update-rate), not through the optimizer.

Usage: python -I bf16_update_reach.py MEGATRON_PATH --base <SFT checkpoint dir> --run 1e-7=<run dir>/save ...
       (a checkpoint dir is the one holding latest_checkpointed_iteration.txt, or an iter_* dir itself)
Prints one JSON line per rate, then a table.
"""

import argparse
import json
import os
import socket
import sys
from pathlib import Path

PARTS = ("expert_bias", "router", "routed_experts", "shared_experts", "attention", "embedding_output", "norms", "other")


def part_of(key: str) -> str:
    """The part of the model a checkpoint key belongs to."""
    k = key.lower()
    if "expert_bias" in k:
        return "expert_bias"
    if ".router." in k or k.endswith(".router.weight"):
        return "router"
    if "shared_expert" in k:
        return "shared_experts"
    if ".experts." in k:
        return "routed_experts"
    if "self_attention" in k or ".attention." in k:
        return "attention"
    if "embedding" in k or "output_layer" in k:
        return "embedding_output"
    if "norm" in k:
        return "norms"
    return "other"


def iteration_dir(path: Path) -> Path:
    """The iter_* (or release) directory of a Megatron checkpoint directory."""
    tracker = path / "latest_checkpointed_iteration.txt"
    if not tracker.exists():
        return path
    text = tracker.read_text(encoding="utf-8").strip()
    return path / ("release" if text == "release" else f"iter_{int(text):07d}")


def compare(base: dict, run: dict) -> dict:
    """The share of weights whose saved value differs between two state dicts of tensors, overall and by part."""
    import torch

    totals = {p: [0, 0] for p in PARTS}  # part -> [weights, changed]
    changes = []
    skipped = []
    for key in sorted(set(base) & set(run)):
        a, b = base[key], run[key]
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or not a.is_floating_point():
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            skipped.append(key)
            continue
        changed = a != b
        part = part_of(key)
        totals[part][0] += a.numel()
        totals[part][1] += int(changed.sum())
        if part != "expert_bias" and changed.any():
            changes.append((b.float() - a.float())[changed].abs().flatten())
    weights = sum(t[0] for p, t in totals.items() if p != "expert_bias")
    changed = sum(t[1] for p, t in totals.items() if p != "expert_bias")
    median = float(torch.cat(changes).median()) if changes else 0.0
    return {
        "weights": weights, "changed": changed, "share": changed / weights if weights else 0.0,
        "median_abs_change": median,
        "by_part": {p: {"weights": t[0], "changed": t[1], "share": t[1] / t[0] if t[0] else 0.0}
                    for p, t in totals.items() if t[0]},
        "only_in_base": len(set(base) - set(run)), "only_in_run": len(set(run) - set(base)), "skipped": skipped,
    }


def load(megatron_path: str, path: Path) -> dict:
    """Every tensor of a torch_dist checkpoint, whole (Megatron's load_plain_tensors), on the CPU."""
    sys.path.insert(0, megatron_path)
    import torch
    from megatron.core.dist_checkpointing import load_plain_tensors

    if not torch.distributed.is_initialized():  # Megatron's loader runs inside a process group; one CPU process here
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(port))
        torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    return load_plain_tensors(str(iteration_dir(path)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("megatron_path")
    parser.add_argument("--base", type=Path, required=True, help="the SFT checkpoint the calibration runs started from")
    parser.add_argument("--run", action="append", required=True, metavar="RATE=DIR",
                        help="a calibration run's weights-only save, by its learning rate")
    args = parser.parse_args(argv)
    base = load(args.megatron_path, args.base)
    rows = []
    for item in args.run:
        rate, _, path = item.partition("=")
        result = {"rate": rate, **compare(base, load(args.megatron_path, Path(path)))}
        rows.append(result)
        print(json.dumps(result))
    print(f"\n{'rate':>6}  {'weights changed':>15}  {'median |change|':>15}  " + "  ".join(f"{p:>16}" for p in PARTS))
    for r in rows:
        parts = "  ".join(f"{r['by_part'][p]['share']:>16.2%}" if p in r["by_part"] else f"{'-':>16}" for p in PARTS)
        print(f"{r['rate']:>6}  {r['share']:>15.2%}  {r['median_abs_change']:>15.3g}  {parts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
