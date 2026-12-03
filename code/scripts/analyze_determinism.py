"""Determinism diagnostic: why did the 18:21 replay of Run 3 drift from Run 3 at step 41, and does PyTorch's
deterministic mode make runs repeatable? Plan, checks and predictions: lab notebook 2026-11-23 18:59.

Runs (scripts/determinism_check.sh):
  det_warn          Run 3's config, 10 steps, deterministic mode in warn-only form: lists each kernel that has no
                    deterministic version
  run3_repro50_b    the 18:21 replay again, same code and flags (only the tag and weight prefix differ)
  det_on_a, det_on_b  Run 3's config to step 45, evaluation off, deterministic mode on, twice
Readings:
  D1  the kernels listed in det_warn's warnings;
  D2  run3_repro50_b against run3_repro50 (50 steps and the evaluations at steps 0 and 50):
        identical  -> the replay is repeatable, so its drift from Run 3 came from the code change (memory layout);
        different  -> run-to-run randomness;
  D3  det_on_a against det_on_b over 45 steps (must be identical), each against Run 3 (expected to differ: other
      kernels), and the cost per step against Run 3's steps 1-45.
Predictions (written before running): D1 lists at least one kernel (moderate confidence); D2 different (moderate);
  D3 identical over 45 steps (moderate), at most 1.3x Run 3's time per step (low).

Usage (from MyModel/code):  python3 scripts/analyze_determinism.py
"""
from __future__ import annotations

import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "scripts"))
from analyze_run2b import LOGS, TRAIN_FIELDS, compare, load  # noqa: E402

WARNING = re.compile(r"(\S+) does not have a deterministic implementation")


def exists(tag: str) -> bool:
    return (LOGS / f"minimind_gspo_{tag}.jsonl").exists()


def evals(run: dict) -> list[tuple[int, list[int]]]:
    return [(e["eval_step"], e["eval_correct_per_problem"]) for e in run["eval"]]


def first_difference(a: list[dict], b: list[dict]) -> str:
    bad, first = compare(a, b, TRAIN_FIELDS)
    n = min(len(a), len(b))
    return f"IDENTICAL over {n} steps" if not bad else f"{bad} of {n} steps differ; first: {first}"


def step_seconds(steps: list[dict]) -> float:
    return st.mean(r["seconds"] for r in steps)


def main() -> int:
    run3 = load("run3_1e-6")
    print("D1. Kernels without a deterministic version (det_warn, 10 steps, warn-only):")
    out = LOGS / "minimind_gspo_det_warn.out"
    if out.exists():
        found = Counter(WARNING.findall(out.read_text(errors="replace")))
        print("  " + (", ".join(f"{k} ({v}x)" for k, v in found.most_common()) if found else "none"))
        if exists("det_warn"):
            h = load("det_warn")["header"][0]
            print(f"  header: deterministic {h.get('deterministic_algorithms')}, warn-only "
                  f"{h.get('deterministic_warn_only')}, CUBLAS_WORKSPACE_CONFIG {h.get('cublas_workspace_config')}")
    else:
        print("  det_warn did not run")

    print("\nD2. The 18:21 replay run again with the same code and flags:")
    if exists("run3_repro50_b"):
        a, b = load("run3_repro50_b"), load("run3_repro50")
        print(f"  vs the first replay: {first_difference(a['steps'], b['steps'])}; "
              f"evaluations {'identical' if evals(a) == evals(b) else 'DIFFERENT'}")
        print(f"  vs Run 3 (first 50 steps): {first_difference(a['steps'], run3['steps'][:50])}")
        same = not compare(a["steps"], b["steps"], TRAIN_FIELDS)[0]
        print("  -> " + ("the replay is repeatable, so its drift from Run 3 came from the code change (memory layout)"
                         if same else "run-to-run randomness: the same program gave different results"))
    else:
        print("  run3_repro50_b did not run")

    print("\nD3. Deterministic mode on, Run 3's config to step 45, evaluation off, twice:")
    if exists("det_on_a") and exists("det_on_b"):
        a, b = load("det_on_a")["steps"], load("det_on_b")["steps"]
        print(f"  det_on_a vs det_on_b: {first_difference(a, b)}")
        print(f"  det_on_a vs Run 3: {first_difference(a, run3['steps'][:len(a)])}")
        base = step_seconds(run3["steps"][:len(a)])
        mode = st.mean([step_seconds(a), step_seconds(b)])
        print(f"  seconds per step: deterministic {mode:.2f} vs Run 3 {base:.2f} ({mode / base:.2f}x); "
              f"generation share {sum(r['rollout_seconds'] for r in a) / sum(r['seconds'] for r in a):.2f}")
    else:
        print("  det_on_a / det_on_b missing: deterministic mode stopped at a kernel without a deterministic version "
              "(see logs/minimind_gspo_det_on_a.out)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
