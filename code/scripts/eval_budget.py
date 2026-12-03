"""An evaluation within its time budget (decision E, agreed 2026-11-25; metrics reference, "Evaluation Checkpoints"):
a fixed subset first (the first 200 problems of each set by hash, all 180 of MultiArith), then the rest of the full
sets one whole set at a time while the budget lasts (before SFT 10 min, after SFT 15, after GSPO 15). Full-set
numbers are reported only for the sets that finished.

It runs eval.sh twice (it sources nothing itself: run it after `source /workspace/env.sh`, as the RUNBOOK does):
  1. the subset pass (EVAL_PROMPTS=200) into RUN_DIR=<runs>/<name>_subset, timed;
  2. from that pass's time per evaluated problem, the full sets that fit the remaining budget, smallest first (so as
     many sets as possible finish whole), in one pass with a generated config holding only those sets
     (EVAL_PROMPTS=5000: each set whole) into <runs>/<name>_full.
The plan and its timings go to <runs>/<name>_budget.json, which the final report reads.

Usage: python -I eval_budget.py --name eval_sft --ckpt /workspace/ckpt/sft --config code/rl/heldout_eval_env.yaml \\
           --budget-min 15 [--runs /workspace/runs] [--curriculum-dir $CURRICULUM_DIR] [--dry-run]
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SUBSET = 200
HERE = Path(__file__).resolve().parent


def set_sizes(curriculum_dir: Path, test_files: list[str]) -> dict[str, int]:
    """Problems per test set (MATH minus the 19 of decision 11a, as the agent counts them)."""
    sizes = {}
    for f in test_files:
        n = sum(1 for line in (curriculum_dir / f).read_text(encoding="utf-8").splitlines() if line.strip())
        sizes[f] = n - (19 if f == "math_test.jsonl" else 0)
    return sizes


def held_out_files(config: list[dict]) -> list[str]:
    return [e["agent_args"]["test_file"] for e in config if e.get("agent_type") == "HeldOutTestAgent"]


def choose_full_sets(sizes: dict[str, int], seconds_per_problem: float, startup_s: float, remaining_s: float,
                     samples_per_problem: int) -> list[str]:
    """The sets whose remaining problems fit the remaining time, smallest first, after one more start-up."""
    chosen, used = [], startup_s
    for f in sorted(sizes, key=lambda f: sizes[f]):
        extra = max(sizes[f] - SUBSET, 0)
        if extra == 0:
            continue  # already whole in the subset pass (MultiArith: 180)
        cost = extra * samples_per_problem * seconds_per_problem
        if used + cost <= remaining_s:
            chosen.append(f)
            used += cost
    return chosen


def config_with(config: list[dict], keep: list[str]) -> list[dict]:
    """The same config with only the chosen held-out sets (the curriculum agent stays: Megatron needs it)."""
    return [e for e in config if e.get("agent_type") != "HeldOutTestAgent" or e["agent_args"]["test_file"] in keep]


def run_eval(runs: Path, name: str, ckpt: str, config_path: Path, prompts: int, dry: bool) -> float:
    env = dict(os.environ, RUN_NAME=name, RUN_DIR=str(runs / name), EVAL_CKPT=ckpt, EVAL_CONFIG=str(config_path),
               EVAL_PROMPTS=str(prompts))
    (runs / name).mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    if not dry:
        with open(runs / f"{name}.log", "w") as log:
            subprocess.run(["bash", str(HERE / "megatron" / "eval.sh")], env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True)
    return time.monotonic() - t0


def count_results(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").split("\n") if line.strip()) if path.exists() else 0


def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--budget-min", type=float, required=True)
    ap.add_argument("--runs", type=Path, default=Path("/workspace/runs"))
    ap.add_argument("--curriculum-dir", type=Path, default=Path(os.environ.get("CURRICULUM_DIR", "data/curriculum")))
    ap.add_argument("--startup-s", type=float, default=None, help="launch overhead (default: a third of the subset pass)")
    ap.add_argument("--dry-run", action="store_true", help="plan only, with --subset-s as the subset pass's time")
    ap.add_argument("--subset-s", type=float, default=120.0)
    args = ap.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    files = held_out_files(config)
    sizes = set_sizes(args.curriculum_dir, files)
    samples = 1 + max((e["agent_args"].get("eval_samples", 0) for e in config if e.get("agent_type") == "HeldOutTestAgent"),
                      default=0)  # greedy + the samples per problem
    budget = args.budget_min * 60
    t_subset = args.subset_s if args.dry_run else run_eval(args.runs, f"{args.name}_subset", args.ckpt, args.config,
                                                           SUBSET, False)
    n_subset = count_results(args.runs / f"{args.name}_subset" / "eval_results.jsonl") or sum(min(n, SUBSET) for n in sizes.values())
    startup = args.startup_s if args.startup_s is not None else t_subset / 3
    per_problem = max(t_subset - startup, 1e-3) / (max(n_subset, 1) * samples)
    chosen = choose_full_sets(sizes, per_problem, startup, budget - t_subset, samples)
    plan = {"name": args.name, "budget_s": budget, "subset_s": t_subset, "subset_problems": n_subset,
            "seconds_per_generation": per_problem, "startup_s": startup, "samples_per_problem": samples,
            "set_sizes": sizes, "full_sets_chosen": chosen, "full_s": None, "full_sets_finished": []}
    if chosen:
        cfg = args.runs / f"{args.name}_full_env.yaml"
        cfg.write_text(yaml.safe_dump(config_with(config, chosen), sort_keys=False), encoding="utf-8")
        try:
            plan["full_s"] = run_eval(args.runs, f"{args.name}_full", args.ckpt, cfg, 5000, args.dry_run)
            plan["full_sets_finished"] = chosen if not args.dry_run else []
        except subprocess.CalledProcessError as err:
            plan["full_error"] = str(err)
    plan["total_s"] = t_subset + (plan["full_s"] or 0)
    (args.runs / f"{args.name}_budget.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(json.dumps(plan))
    return 0


if __name__ == "__main__":
    sys.exit(main())
