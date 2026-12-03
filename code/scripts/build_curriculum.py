"""Build the tiered RL curriculum and the held-out eval sets (plan decision 3) and write them as JSONL.

Usage (from MyModel/code):  ../.venv/bin/python scripts/build_curriculum.py [--out DIR]
Output: MyModel/data/curriculum/ (or DIR): warmup, easy, medium, hard and the held-out *_test sets as JSONL, and
report.json. The datasets are read at the revisions pinned in rl/curriculum_data.py (REVISIONS).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # MyModel/
sys.path.insert(0, str(ROOT / "code"))

from rl.curriculum_data import load_held_out, load_training_tiers, warmup_items  # noqa: E402


def write_jsonl(path: Path, items) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "data" / "curriculum", help="output directory")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    held_out = load_held_out()
    tiers, report = load_training_tiers(held_out)
    tiers["warmup"] = warmup_items()
    for name, items in {**tiers, **held_out}.items():
        write_jsonl(out / f"{name}.jsonl", items)
    report["warmup"] = len(tiers["warmup"])
    report["held_out"] = {name: len(items) for name, items in held_out.items()}
    report["non_numeric_answers"] = {name: sum(not i.numeric for i in items)
                                     for name, items in {**tiers, **held_out}.items()}
    report["sources_per_tier"] = {name: sorted({i.source for i in items}) for name, items in tiers.items()}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
