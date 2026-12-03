"""Prepare the control run's data (Ideas Backlog row 33): PocketRL's MATH training set and its six test sets, in our
curriculum row format.

Ported from PocketRL (Chung and Du, 2026; https://github.com/dualverse-ai/pocketrl at commit 82ffdcc5,
pocketrl/paper_data.py and pocketrl/recipes/math_holdout_ids.json; Apache-2.0). The same pinned sources and SHA-256
digests, and the same filter: MATH levels 3-5, minus PocketRL's held-out ids and every MATH-500 problem, which must
leave exactly 8,552 training problems (the paper's count). Problems and answers are copied verbatim, so the prompts
match PocketRL's exactly.

The output folder (it must not exist yet):
  medium.jsonl      the 8,552 training problems as one tier, so the curriculum agent reads it unchanged (start_tier
                    medium). Not hard.jsonl: decision 11a's exclusions apply to that file name, and they would drop
                    problems PocketRL trains on.
  math500.jsonl, aime24.jsonl, aime25.jsonl, amc23.jsonl, minerva_math.jsonl, olympiadbench.jsonl
                    the six test sets of PocketRL's Table 3, in their source order
  manifest.json     the sources, their digests, the PocketRL commit and the counts
Rows: {"question", "answer", "numeric": false, "source", "tier"}. An answer can be a list (as in PocketRL, where any
element counts as correct).

Usage: python -I prepare_control_data.py OUT_DIR [--sources DIR]
  --sources: a folder that already holds the source files under their names below (tests, or an offline rebuild);
             their digests are checked all the same.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

POCKETRL_COMMIT = "82ffdcc5b8bc4f02975c4c824c2bd1ea92448a09"
_RAW = "https://raw.githubusercontent.com/"
_THINKER = _RAW + "stephen-chung-mh/thinker-task/a30d48a2f486243bdc24b2ede6032713506f047e/data/eval_data/"

# name -> (url, sha256). The first seven are PocketRL's own SOURCES (paper_data.py); the last is its held-out id list.
SOURCES: dict[str, tuple[str, str]] = {
    "math_train.json": (_RAW + "rasbt/math_full_minus_math500/1636438eae81f1a7179de613f1c4aa52782b3a18/"
                        "math_full_minus_math500.json",
                        "25677d1623060e59c23dde70ec570fe9f3f1cc9bdead787e1fa592018fb54a94"),
    "panels/math500.json": (_RAW + "rasbt/reasoning-from-scratch/a788466dc85cfe8617b6c0b809ed4ab9084485de/"
                            "ch03/01_main-chapter-code/math500_test.json",
                            "a9eccff7e25ecaf3952614e5b92fe081b4f0549c68ae6a387b96e131df9ddf41"),
    "panels/aime24.json": (_THINKER + "aime24.json", "ef02255e61539115f6274a0765ff10076df416db5f90d41500d472cb5184e560"),
    "panels/aime25.json": (_THINKER + "aime25.json", "122a9f857fe5b8dbc4a557c9fdebe7d605f962967457800fa533870ea955667e"),
    "panels/amc23.json": (_THINKER + "amc23.json", "c8d6a28195823aa573a291f43c6c28f361b6c74971be5bd71409f52bc94cead3"),
    "panels/minerva_math.json": (_THINKER + "minerva_math.json",
                                 "103035424ee8438d47831db831afe7885a7e18dc3b8cc2e229d86afa1649c8b9"),
    "panels/olympiadbench.json": (_THINKER + "olympiadbench.json",
                                  "943e29af5ab58b476f6f06cb04ef8da13890b8f7c0acc00aa3264bacf980ec43"),
    "math_holdout_ids.json": (_RAW + f"dualverse-ai/pocketrl/{POCKETRL_COMMIT}/pocketrl/recipes/math_holdout_ids.json",
                              "245e9551fff67d81c28d028b194db4ef9a4564dbc6ad61e925d26e15bb023b41"),
}

# PocketRL's test sets (paper_data.py SPLITS and SIZES; the names of data.py PAPER_SETS).
TEST_SETS = (("math500", "MATH-500", 500), ("aime24", "AIME 2024", 30), ("aime25", "AIME 2025", 30),
             ("amc23", "AMC 2023", 40), ("minerva_math", "Minerva Math", 272), ("olympiadbench", "OlympiadBench", 675))
TRAIN_LEVELS = {"Level 3", "Level 4", "Level 5"}
TRAIN_COUNT = 8552


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fetch_sources(target: Path, sources: dict[str, tuple[str, str]] = SOURCES, timeout: int = 120) -> None:
    """Download every source into target under its name, refusing any whose SHA-256 differs from the pinned one."""
    for name, (url, digest) in sources.items():
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = response.read()
        if sha256(payload) != digest:
            raise ValueError(f"unexpected contents for {url}: sha256 {sha256(payload)}, pinned {digest}")
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def check_sources(root: Path, sources: dict[str, tuple[str, str]] = SOURCES) -> None:
    """Every source file is present under root with its pinned digest."""
    for name, (_, digest) in sources.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing source {path}")
        if sha256(path.read_bytes()) != digest:
            raise ValueError(f"{path}: sha256 differs from the pinned {digest}")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_rows(panel: list[dict]) -> list[tuple[str, object]]:
    """(problem, answer) per row of a test file, read as PocketRL reads them (paper_data.py)."""
    out = []
    for row in panel:
        prompt = row["problem"] if "problem" in row else row["prompt"][0]["value"]
        answer = row["answer"] if "answer" in row else row["final_answer"]
        out.append((prompt, answer))
    return out


def train_rows(source: list[dict], holdout: set[str], excluded_problems: set[str]) -> list[tuple[str, object]]:
    """PocketRL's training filter (paper_data.py): MATH levels 3-5, minus the held-out ids and the MATH-500 problems."""
    return [(row["problem"], row["answer"]) for row in source
            if row["level"] in TRAIN_LEVELS
            and str(row["unique_id"]).split("/")[-1].removesuffix(".json") not in holdout
            and row["problem"] not in excluded_problems]


def item(question: str, answer: object, tier: str, source: str) -> dict:
    """One row in our curriculum format (rl.curriculum_data.Item), the text verbatim."""
    return {"question": question, "answer": answer, "numeric": False, "source": source, "tier": tier}


def prepare(root: Path, out: Path, train_count: int = TRAIN_COUNT,
            test_sets: tuple = TEST_SETS) -> dict:
    """Write the control folder from the source files under root; returns the manifest."""
    tests: dict[str, list[tuple[str, object]]] = {}
    for split, name, size in test_sets:
        rows = test_rows(_read(root / "panels" / f"{split}.json"))
        if len(rows) != size:
            raise ValueError(f"{name} needs {size} rows, found {len(rows)}")
        tests[split] = rows
    holdout = set(_read(root / "math_holdout_ids.json"))
    excluded = {problem for problem, _ in tests.get("math500", [])}
    train = train_rows(_read(root / "math_train.json"), holdout, excluded)
    if len(train) != train_count:
        raise ValueError(f"expected {train_count:,} training problems after the filter, found {len(train):,}")
    out.mkdir(parents=True)  # refuses an existing folder
    files = {"medium.jsonl": [item(q, a, "medium", "math") for q, a in train]}
    for split, name, _ in test_sets:
        files[f"{split}.jsonl"] = [item(q, a, f"eval_{split}", name) for q, a in tests[split]]
    for file_name, rows in files.items():
        with (out / file_name).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "pocketrl_commit": POCKETRL_COMMIT,
        "sources": {name: {"url": url, "sha256": digest} for name, (url, digest) in SOURCES.items()},
        "counts": {file_name: len(rows) for file_name, rows in files.items()},
        "filter": "MATH levels 3-5, minus PocketRL's held-out ids and every MATH-500 problem",
        "list_answers": dict(Counter(file_name for file_name, rows in files.items()
                                     for row in rows if isinstance(row["answer"], list))),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="the folder to create (must not exist)")
    parser.add_argument("--sources", type=Path, help="a folder already holding the source files")
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        parser.error(f"{args.out_dir} exists; choose a new folder")
    if args.sources:
        root = args.sources
    else:
        root = args.out_dir.parent / f".{args.out_dir.name}-sources"
        root.mkdir(parents=True, exist_ok=True)
        fetch_sources(root)
    check_sources(root)
    manifest = prepare(root, args.out_dir)
    print(json.dumps(manifest["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
