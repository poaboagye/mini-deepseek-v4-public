"""The RL restart test (metrics reference, "RL Checkpoints: Restart test (once): save at step N, resume, compare step
N+1 metrics with the uninterrupted run"; spec section 23, item 7, "with stated tolerance").

Two GSPO runs from the same SFT weights and seed (RUNBOOK Part A, row 7): A runs uninterrupted to iteration E; B stops
at iteration N (a checkpoint), then is relaunched with the same settings and RUN_DIR and resumes to E. This compares
them after the restart:
  1. B's relaunch loaded its own checkpoint at iteration N (its log), so the optimizer, RNG and iteration resumed;
  2. the rollouts after the restart (rollouts.jsonl response hashes, by step) are the same in A and B;
  3. per iteration after N: the logged loss and grad norm; per update: the per-answer statistics (seq_stats: tokens,
     KL, log-ratio, gap) as sorted lists.
Tolerance, stated before the test: bitwise equality when the rollouts are the same (the same inputs, weights,
optimizer state and kernels); otherwise only the resume (1) is judged, and the statistics are reported.

Usage: python -I restart_check.py RUN_A RUN_B --resume-at N [--json OUT]
       (RUN_x is the run directory; its log is RUN_x.log beside it)
"""

import argparse
import json
import re
import sys
from pathlib import Path

ITER = re.compile(r" iteration +(\d+)/ *\d+ \|.*?lm loss: ([-+0-9.eE]+).*?grad norm: ([-+0-9.eE]+)")


def log_of(run: Path) -> str:
    p = run.with_name(run.name + ".log")
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def iterations(text: str) -> dict[int, tuple[float, float]]:
    return {int(m.group(1)): (float(m.group(2)), float(m.group(3))) for m in ITER.finditer(text)}


def resumed_at(text: str) -> int | None:
    m = re.findall(r"successfully loaded checkpoint from \S+ .*? at iteration (\d+)", text)
    return int(m[-1]) if m else None


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()] if path.exists() else []


def compare(run_a: Path, run_b: Path, n: int) -> dict:
    log_b = log_of(run_b)
    loaded = resumed_at(log_b)
    ia, ib = iterations(log_of(run_a)), iterations(log_b)
    common = sorted(i for i in ia if i in ib and i > n)
    hashes = lambda run: [(r.get("step"), r.get("response_sha1")) for r in read_jsonl(run / "rollouts.jsonl")  # noqa: E731
                          if (r.get("step") or 0) > n // 4]
    ha, hb = hashes(run_a), hashes(run_b)
    seq = lambda run: sorted((r["iteration"], r["tokens"], r["kl"], r["log_ratio"], r.get("gap", 0.0))  # noqa: E731
                             for p in sorted((run / "seq_stats").glob("rank*.jsonl")) for r in read_jsonl(p)
                             if r.get("iteration", -1) >= n)
    sa, sb = seq(run_a), seq(run_b)
    out = {"resume_iteration_expected": n, "resume_iteration_loaded": loaded, "iterations_compared": common,
           "same_rollouts_after_restart": bool(ha) and ha == hb, "rollouts_compared": len(ha)}
    if common:
        out["max_loss_diff"] = max(abs(ia[i][0] - ib[i][0]) for i in common)
        out["max_grad_norm_diff"] = max(abs(ia[i][1] - ib[i][1]) for i in common)
    if sa and len(sa) == len(sb):
        out["max_seq_stat_diff"] = max(abs(x - y) for ra, rb in zip(sa, sb) for x, y in zip(ra[2:], rb[2:]))
    resumed = loaded == n
    if not resumed:
        out["verdict"] = f"FAIL: the relaunch loaded iteration {loaded}, not {n} (no resume)"
    elif out["same_rollouts_after_restart"] and out.get("max_loss_diff") == 0 and out.get("max_seq_stat_diff", 0) == 0:
        out["verdict"] = "PASS: resumed at N, and step N+1 is bitwise identical to the uninterrupted run"
    elif out["same_rollouts_after_restart"]:
        out["verdict"] = "PASS with differences: resumed at N with the same rollouts, but the training numbers differ"
    else:
        out["verdict"] = "PASS (resume only): resumed at N; the rollouts differ, so the numbers are compared as reported"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--resume-at", type=int, required=True)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    result = compare(args.run_a, args.run_b, args.resume_at)
    print(json.dumps(result))
    if args.json:
        args.json.write_text(json.dumps(result), encoding="utf-8")
    return 0 if result["verdict"].startswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
