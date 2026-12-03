"""The 4-bit expert weights of a ModelOpt checkpoint (PTQ or QAD): quantization error, the INT4 code histogram, and
the fake-quant vs deployment-path check (metrics reference, Stage 4: "Expert weight distribution", "Quantization
error", "Fake-quant vs real kernel"; spec section 4).

Our recipe is W4A16, INT4 with one amax per block of 128 inputs, max calibration, on the routed experts' weights
(modelopt/int4_experts_w4a16.yaml). For each expert weight W and its saved amax this computes:
  - q(W), ModelOpt's own fake quantization (TensorQuantizer, num_bits 4, block_sizes {-1: 128}; for INT4 the model's
    StaticBlockScaleQuantizer falls through to it): on the fp32 weight, and on the bf16 weight as the model's
    forward applies it;
  - the INT4 codes an export would store, clamp(round(W * s), -8, 7) with s = 7 / amax in fp32 (ModelOpt's own order
    of operations: multiplying by 7/amax and dividing by 7 * amax^-1 differ at exact ties, 37 of 131,072 weights in a
    rehearsal tensor), and their dequantization codes / s: the deployment path the reference names, weight-only
    4-bit with BF16 compute ("dequantize-then-BF16");
  - checks: ModelOpt's fp32 q(W) has exactly those codes, and the saved amax equals each block's max |W| (max
    calibration; this also fixes the order of fc1's two saved halves);
  - the fake-quant vs deployment gap, two ways: (a) codes exported from ModelOpt's own fake-quant output (the
    deployment path that matches QAT by construction; its only gap is the bf16 rounding of code / s), and (b) codes
    recomputed independently from W (the rehearsal measured 99.95% agreement: ModelOpt rounds half to even, but its
    internal arithmetic still differs on ~0.05% of weights, one INT4 step each); weight and layer-output gaps on the
    same random inputs for both;
  - per layer and linear: MSE, relative error ||q(W) - W|| / ||W||, max |error|; over all experts: the code histogram
    (-8..7) with its mean and skew ("should be roughly symmetric");
  - the layer-level gap between the fake-quant and the dequantize-then-BF16 forward on the same random inputs (no INT4
    kernel exists in our H100 stack: Megatron's real-quant layer specs are FP8 only, so this is the comparison that
    can be made, and it is exact by construction when the two weights agree).
Runs on the pod (ModelOpt and Megatron's checkpoint loader).

Usage: python -I qat_weights_report.py MEGATRON_PATH CKPT [--name ptq] [--json OUT]
"""

import argparse
import json
import os
import re
import socket
import sys
from collections import Counter, defaultdict
from pathlib import Path


def iteration_dir(path: Path) -> Path:
    tracker = path / "latest_checkpointed_iteration.txt"
    if not tracker.exists():
        return path
    text = tracker.read_text(encoding="utf-8").strip()
    return path / ("release" if text == "release" else f"iter_{int(text):07d}")


def int4_codes(w, amax_blocks):
    """codes = clamp(round(W * s), -8, 7) per block of 128 inputs, s = 7 / amax (ModelOpt's order of operations);
    amax_blocks: [rows, blocks]. Returns the codes [rows, blocks, 128] and s [rows, blocks, 1]."""
    import torch
    rows, cols = w.shape
    blocks = amax_blocks.shape[1]
    wb = w.float().reshape(rows, blocks, cols // blocks)
    s = (7.0 / amax_blocks.float().clamp(min=1e-12)).unsqueeze(-1)
    return torch.clamp(torch.round(wb * s), -8, 7), s


def dequant(codes, s, shape):
    return (codes / s).reshape(shape)


def codes_of(values, s, shape_blocks):
    """The integer codes behind fake-quantized values (values = code / s)."""
    import torch
    return torch.round(values.float().reshape(shape_blocks) * s)


def code_histogram(codes) -> dict:
    import torch
    values, counts = torch.unique(codes.flatten(), return_counts=True)
    return {int(v): int(c) for v, c in zip(values.tolist(), counts.tolist())}


def skew(hist: dict) -> dict:
    n = sum(hist.values())
    mean = sum(k * c for k, c in hist.items()) / n
    var = sum(c * (k - mean) ** 2 for k, c in hist.items()) / n
    third = sum(c * (k - mean) ** 3 for k, c in hist.items()) / n
    return {"mean_code": mean, "skew": third / var ** 1.5 if var else 0.0}


def load_expert_tensors(megatron_path: str, ckpt: Path) -> dict:
    sys.path.insert(0, megatron_path)
    import torch
    from megatron.core.dist_checkpointing import load, load_tensors_metadata

    if not torch.distributed.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            os.environ.setdefault("MASTER_PORT", str(s.getsockname()[1]))
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    d = iteration_dir(ckpt)
    md = load_tensors_metadata(str(d))
    want = {k: v for k, v in md.items() if ".experts." in k and (k.endswith("weight_quantizer._amax")
                                                                or re.search(r"\.weight(_[vw])?$", k))}
    return load(want, str(d), validate_access_integrity=False)


def fc1_weight(tensors: dict, prefix: str, amax):
    """fc1's weight as the quantizer saw it: saved as two halves (weight_w, weight_v); the order whose per-block max
    equals the saved amax (max calibration) is the right one."""
    import torch
    if prefix + ".weight" in tensors:
        return tensors[prefix + ".weight"], "single"
    w, v = tensors[prefix + ".weight_w"], tensors[prefix + ".weight_v"]
    for order, cat in (("w,v", torch.cat([w, v])), ("v,w", torch.cat([v, w]))):
        blocks = amax.shape[1]
        absmax = cat.float().abs().reshape(cat.shape[0], blocks, -1).amax(-1)
        if torch.allclose(absmax, amax.float(), rtol=1e-3, atol=1e-6):
            return cat, order
    return torch.cat([w, v]), "w,v (amax did not match either order)"


def report(tensors: dict, seed: int = 0) -> dict:
    import torch
    from modelopt.torch.quantization.config import QuantizerAttributeConfig
    from modelopt.torch.quantization.nn import TensorQuantizer

    gen = torch.Generator().manual_seed(seed)
    per = defaultdict(lambda: {"weights": 0, "sq_err": 0.0, "sq_w": 0.0, "max_err": 0.0, "fq_vs_deq_max": 0.0,
                               "out_gap_rel_max": 0.0, "amax_matches": 0, "tensors": 0})
    hist, orders = Counter(), Counter()
    for amax_key in sorted(k for k in tensors if k.endswith("weight_quantizer._amax")):
        prefix = amax_key[: -len(".weight_quantizer._amax")]
        amax = tensors[amax_key].float()
        if amax.dim() == 1:
            amax = amax.reshape(-1, 1)
        if prefix.endswith("linear_fc1"):
            w, order = fc1_weight(tensors, prefix, amax)
            orders[order] += 1
        else:
            w = tensors[prefix + ".weight"]
        w = w.float()
        q = TensorQuantizer(QuantizerAttributeConfig(num_bits=4, block_sizes={-1: 128}))
        q.amax = amax.reshape(-1, 1)
        fq32 = q(w)  # ModelOpt on the fp32 weight
        fq = q(w.to(torch.bfloat16)).float()  # as the model's bf16 forward applies it
        codes, scale7 = int4_codes(w, amax)  # an independent export: codes recomputed from W
        blocks_shape = codes.shape
        codes_mo = codes_of(fq, scale7, blocks_shape)  # the codes behind the model's own fake quantization
        deq = dequant(codes, scale7, w.shape).to(torch.bfloat16).float()
        deq_mo = dequant(codes_mo, scale7, w.shape).to(torch.bfloat16).float()  # exported from ModelOpt's codes
        fq_b = fq.to(torch.bfloat16).float()
        layer = re.search(r"layers\.(\d+)\.", prefix).group(1)
        kind = "fc1" if prefix.endswith("linear_fc1") else "fc2"
        st = per[(int(layer), kind)]
        st.setdefault("codes_equal_fp32", []).append(float((codes_of(fq32, scale7, blocks_shape) == codes).float().mean()))
        st.setdefault("codes_equal_model_bf16", []).append(float((codes_mo == codes).float().mean()))
        err = fq - w
        st["weights"] += w.numel()
        st["sq_err"] += float((err ** 2).sum())
        st["sq_w"] += float((w ** 2).sum())
        st["max_err"] = max(st["max_err"], float(err.abs().max()))
        st["fq_vs_deq_max"] = max(st["fq_vs_deq_max"], float((fq_b - deq).abs().max()))
        st["fq_vs_deq_mo_max"] = max(st.get("fq_vs_deq_mo_max", 0.0), float((fq_b - deq_mo).abs().max()))
        absmax = w.abs().reshape(w.shape[0], amax.shape[1], -1).amax(-1)
        st["amax_matches"] += int(torch.allclose(absmax, amax, rtol=1e-3, atol=1e-6))
        st["tensors"] += 1
        x = torch.randn(256, w.shape[1], generator=gen).to(torch.bfloat16)
        y_fq = (x @ fq_b.to(torch.bfloat16).T).float()
        norm = y_fq.abs().max().clamp(min=1e-12)
        st["out_gap_rel_max"] = max(st["out_gap_rel_max"], float((y_fq - (x @ deq.to(torch.bfloat16).T).float()).abs().max() / norm))
        st["out_gap_mo_rel_max"] = max(st.get("out_gap_mo_rel_max", 0.0),
                                       float((y_fq - (x @ deq_mo.to(torch.bfloat16).T).float()).abs().max() / norm))
        hist.update(code_histogram(codes_mo))
    rows = []
    for (layer, kind), st in sorted(per.items()):
        rows.append({"layer": layer, "linear": kind, "tensors": st["tensors"], "weights": st["weights"],
                     "mse": st["sq_err"] / st["weights"], "relative_error": (st["sq_err"] / st["sq_w"]) ** 0.5,
                     "max_abs_error": st["max_err"],
                     # the deployment path (dequantize-then-BF16) against the model's fake quantization:
                     "export_from_modelopt_codes": {"weight_gap_max": st["fq_vs_deq_mo_max"],
                                                    "layer_output_gap_relative_max": st["out_gap_mo_rel_max"]},
                     "export_recomputing_codes_from_W": {"codes_equal": min(st["codes_equal_model_bf16"]),
                                                         "codes_equal_vs_modelopt_fp32": min(st["codes_equal_fp32"]),
                                                         "weight_gap_max": st["fq_vs_deq_max"],
                                                         "layer_output_gap_relative_max": st["out_gap_rel_max"]},
                     "amax_is_block_absmax": f"{st['amax_matches']}/{st['tensors']}"})
    h = dict(sorted(hist.items()))
    return {"layers": rows, "code_histogram": h, **skew(h), "fc1_half_order": dict(orders)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("megatron_path")
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--name", default="model")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    result = {"name": args.name, **report(load_expert_tensors(args.megatron_path, args.ckpt))}
    for r in result["layers"]:
        print(json.dumps(r))
    print(json.dumps({k: v for k, v in result.items() if k != "layers"}))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
