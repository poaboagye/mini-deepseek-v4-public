"""Build a curriculum folder whose medium tier holds only the learnable problems (B5c, decided 2026-11-26).

Learnable, fixed before the filter pass ran: the kept SFT model solved the problem in some but not all of its sampled
answers (0 < correct < samples) in the filter pass (eval.sh with code/rl/medium_filter_env.yaml: the HeldOutTestAgent
named medium_filter over medium.jsonl, 16 samples per problem). GSPO learns only from groups with mixed results, and
on the full medium tier ~60% of the main run's groups had none (all 32 answers wrong).

Every other file of the source curriculum folder is copied unchanged, and the kept lines of the tier are copied
verbatim, so the curriculum code reads the new folder exactly as it reads the old one. The output folder must not
exist yet. Writes OUT_DIR/learnable_manifest.json with the counts and the rule.

Usage: python -I build_learnable_tier.py EVAL_RESULTS SOURCE_DIR OUT_DIR [--env medium_filter] [--tier medium]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from rl.curriculum_data import question_hash  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("eval_results", type=Path, help="the filter pass's eval_results.jsonl")
    p.add_argument("source_dir", type=Path, help="the curriculum folder the filter pass read")
    p.add_argument("out_dir", type=Path, help="the new curriculum folder (must not exist)")
    p.add_argument("--env", default="medium_filter", help="the filter agent's env id in eval_results.jsonl")
    p.add_argument("--tier", default="medium", help="the tier to filter")
    a = p.parse_args(argv)

    with a.eval_results.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r.get("env") == a.env and r.get("sample_correct")]
    if not rows:
        print(f"no sampled rows for env {a.env!r} in {a.eval_results}", file=sys.stderr)
        return 1
    counts = {r["problem_id"]: (sum(bool(c) for c in r["sample_correct"]), len(r["sample_correct"])) for r in rows}
    learnable = {pid for pid, (right, n) in counts.items() if 0 < right < n}
    if a.out_dir.exists():
        print(f"{a.out_dir} exists: refusing to overwrite it", file=sys.stderr)
        return 1
    a.out_dir.mkdir(parents=True)
    tier_file = f"{a.tier}.jsonl"
    for f in sorted(a.source_dir.iterdir()):
        if f.is_file() and f.name != tier_file:
            shutil.copy2(f, a.out_dir / f.name)
    total = kept = 0
    with (a.source_dir / tier_file).open(encoding="utf-8") as fin, \
            (a.out_dir / tier_file).open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            if question_hash(json.loads(line)["question"]) in learnable:
                fout.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    manifest = {
        "rule": "0 < correct < samples (fixed before the filter pass)",
        "env": a.env, "tier": a.tier, "samples": sorted({n for _, n in counts.values()}),
        "problems_scored": len(counts), "tier_lines": total, "kept": kept,
        "all_wrong": sum(1 for right, _ in counts.values() if right == 0),
        "all_right": sum(1 for right, n in counts.values() if right == n),
        "eval_results": str(a.eval_results), "source_dir": str(a.source_dir),
    }
    (a.out_dir / "learnable_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"{a.tier}: {kept} of {total} problems kept (learnable); scored {len(counts)}, "
          f"all wrong {manifest['all_wrong']}, all right {manifest['all_right']}; wrote {a.out_dir}")
    return 0 if kept else 1


if __name__ == "__main__":
    sys.exit(main())
