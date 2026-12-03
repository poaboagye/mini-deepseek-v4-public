"""Compare the model weights in two MiniMind checkpoints bit for bit (GPU check V4; plan update 2026-11-24).

Accepts a resume checkpoint (its "model" entry) or a plain state dict. Prints the number of tensors, how many differ, the
largest absolute difference and the first differing tensor. Exit 0 = identical, 1 = different, 2 = the key sets
differ, 3 = a file is missing or unreadable, or a tensor's shape or dtype differs. Bitwise: -0.0 and 0.0 count as different, and a NaN equals the same NaN bit pattern.
Usage:  ../.venv/bin/python scripts/compare_checkpoints.py A.pth B.pth
"""
from __future__ import annotations

import sys

import torch


def load(path: str) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state["model"] if isinstance(state, dict) and "model" in state else state


def bitwise_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Same bits in every element (torch.equal treats -0.0 == 0.0 and NaN != NaN)."""
    if x.is_floating_point():
        ints = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
        return torch.equal(x.contiguous().view(ints), y.contiguous().view(ints))
    return torch.equal(x, y)


def compare(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict:
    if set(a) != set(b):
        return {"same_keys": False, "only_a": sorted(set(a) - set(b))[:5], "only_b": sorted(set(b) - set(a))[:5]}
    mismatched = [k for k in sorted(a) if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype]
    if mismatched:
        return {"same_keys": True, "mismatched": mismatched[:5]}
    differing = [k for k in sorted(a) if not bitwise_equal(a[k], b[k])]
    max_diff = max((float((a[k].double() - b[k].double()).abs().nan_to_num(nan=float("inf")).max()) for k in differing),
                   default=0.0)
    return {"same_keys": True, "tensors": len(a), "differing": len(differing), "max_abs_diff": max_diff,
            "first": differing[0] if differing else None}


def main(argv: list[str]) -> int:
    try:
        result = compare(load(argv[0]), load(argv[1]))
    except Exception as err:  # missing or unreadable file: never report it as "different"
        print(f"ERROR: could not compare: {err}")
        return 3
    if result.get("mismatched"):
        print(f"ERROR: shape or dtype differs for {result['mismatched']}")
        return 3
    if not result["same_keys"]:
        print(f"different key sets: only in A {result['only_a']}, only in B {result['only_b']}")
        return 2
    verdict = "IDENTICAL" if result["differing"] == 0 else "DIFFERENT"
    print(f"{verdict}: {result['differing']} of {result['tensors']} tensors differ, max |diff| {result['max_abs_diff']:.3g}"
          + (f", first {result['first']}" if result["first"] else ""))
    return 0 if result["differing"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
