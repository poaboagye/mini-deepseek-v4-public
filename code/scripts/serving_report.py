"""Summarise a serving-benchmark run (spec section 3.14) from the JSON Megatron's inference examples write.

The file (--output-path; examples/inference/utils.py, dump_inference_results_to_json, and
examples/inference/advanced/gpt_dynamic_inference.py) holds one entry per request, keyed by request id, with
"generated_tokens", "ttft" and "latency" in seconds, plus top-level keys such as "throughput" (one value per pass).

  TTFT  first-token time minus the time the engine queued the request (megatron/core/inference/engines/
        dynamic_engine.py): queueing and prefill.
  TPOT  (latency - ttft) / (generated tokens - 1): the decode time per token after the first. Needs a latency;
        offline_inference.py fills it only with --use-coordinator.

Prints one JSON line per file: requests, tokens per request, TTFT and TPOT in ms (mean, p50, p90, max) and the
throughput of the last pass in tokens/s. From the run beside the file (RUN_DIR/run_meta.txt and the log RUN_DIR.log,
when present): tokens/s per GPU (NPROC GPUs), and the engine's KV-cache summary, which gives the KV bytes per token
(block bytes / block tokens) and the batch capacity: the KV-limited one (usable blocks / blocks per request at the
maximum sequence length) and the engine's, also bounded by max_requests (metrics reference, "Inference / Serving").

Usage: python -I serving_report.py RESULTS.json [...]
"""
import json
import re
import sys
from pathlib import Path


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks (numpy's default)."""
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def stats_ms(values: list[float]) -> dict | None:
    if not values:
        return None
    ms = [v * 1000 for v in values]
    return {"mean": sum(ms) / len(ms), "p50": percentile(ms, 0.5), "p90": percentile(ms, 0.9), "max": max(ms)}


def summarise(results: dict) -> dict:
    requests = [v for v in results.values() if isinstance(v, dict) and "ttft" in v]
    if not requests:
        raise ValueError("no request entries (dicts with a 'ttft') in the file")
    tokens = [len(r["generated_tokens"]) for r in requests]
    ttft = [r["ttft"] for r in requests if r["ttft"] is not None]
    tpot = [(r["latency"] - r["ttft"]) / (len(r["generated_tokens"]) - 1) for r in requests
            if r.get("latency") is not None and r["ttft"] is not None and len(r["generated_tokens"]) > 1]
    throughput = results.get("throughput") or [None]
    return {"requests": len(requests), "tokens_min": min(tokens), "tokens_max": max(tokens),
            "ttft_ms": stats_ms(ttft), "tpot_ms": stats_ms(tpot), "tpot_requests": len(tpot),
            "throughput_tok_s": throughput[-1]}


def kv_summary(log_text: str) -> dict:
    """The dynamic engine's KV-cache summary lines (block_size_bytes, block_size_tokens, usable_blocks, max_requests,
    max_kv_blocks_per_req), with the bytes per token and the batch capacity they give."""
    out = {}
    for key in ("max_requests", "block_size_tokens", "max_kv_blocks_per_req", "usable_blocks", "block_size_bytes"):
        m = re.search(rf"^\s*{key}:\s+([0-9.e+]+)", log_text, re.M)
        if m:
            out[key] = float(m.group(1))
    if "block_size_bytes" in out and out.get("block_size_tokens"):
        out["kv_bytes_per_token"] = out["block_size_bytes"] / out["block_size_tokens"]
    if "usable_blocks" in out and out.get("max_kv_blocks_per_req"):
        out["batch_capacity_kv"] = int(out["usable_blocks"] // out["max_kv_blocks_per_req"])
        if "max_requests" in out:
            out["batch_capacity"] = min(out["batch_capacity_kv"], int(out["max_requests"]))
    return out


def gpus_of(run_dir: Path) -> int | None:
    meta = run_dir / "run_meta.txt"
    if not meta.exists():
        return None
    m = re.search(r"NPROC=(\d+)", meta.read_text(encoding="utf-8"))
    return int(m.group(1)) if m else None


def main() -> int:
    for path in map(Path, sys.argv[1:]):
        row = {"file": path.name, **summarise(json.loads(path.read_text(encoding="utf-8")))}
        run_dir = path.parent
        gpus = gpus_of(run_dir)
        if gpus and row.get("throughput_tok_s") is not None:
            row.update(gpus=gpus, throughput_tok_s_per_gpu=row["throughput_tok_s"] / gpus)
        log = run_dir.with_name(run_dir.name + ".log")
        if log.exists():
            row.update(kv_summary(log.read_text(encoding="utf-8", errors="replace")))
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
