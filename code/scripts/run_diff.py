"""Print every setting two runs differ in, before their results are compared.

Lesson from 2026-11-23 (lab notebook, 18:59 entry, correction of 2026-11-24): a deterministic run was compared with
Run 3 and the difference was blamed on deterministic mode, but the two runs also differed in their training pool
(evaluation on vs off removes 200 held-out problems from it). Listing every differing setting first would have shown
that the comparison could not isolate one cause.

Compares the run headers: every trainer argument, the git commit and dirty flag, each source file's hash, and the
library and hardware versions. Run tags name logs/minimind_gspo_<tag>.jsonl.

Runs from before the header existed (Run 2 and earlier, before 2026-11-23 14:04) cannot be compared this way; the
script says so instead of guessing.

Usage (from MyModel/code):  python3 scripts/run_diff.py TAG_A TAG_B
Exit code: 0 if the runs differ only in the tag, 1 if any setting differs, 2 if a run has no header.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LOGS = Path(__file__).resolve().parents[2] / "logs"
IGNORED_ARGS = {"tag"}  # differs by construction
IGNORED_FIELDS = {"run_header", "tag", "started", "args", "code_sha256"}  # compared separately or not settings


def header(tag: str) -> dict | None:
    """The run header, or None if the run predates headers."""
    with open(LOGS / f"minimind_gspo_{tag}.jsonl", encoding="utf-8") as f:
        first = json.loads(f.readline())
    return first if first.get("run_header") else None


def header_diff(a: dict, b: dict) -> dict[str, tuple]:
    """{setting: (value in a, value in b)} for every setting that differs. Missing settings show as None."""
    out: dict[str, tuple] = {}
    args_a, args_b = a.get("args", {}), b.get("args", {})
    for key in sorted(set(args_a) | set(args_b)):
        if key not in IGNORED_ARGS and args_a.get(key) != args_b.get(key):
            out[f"args.{key}"] = (args_a.get(key), args_b.get(key))
    code_a, code_b = a.get("code_sha256", {}), b.get("code_sha256", {})
    for key in sorted(set(code_a) | set(code_b)):
        if code_a.get(key) != code_b.get(key):
            out[f"code_sha256.{key}"] = (code_a.get(key), code_b.get(key))
    for key in sorted((set(a) | set(b)) - IGNORED_FIELDS):
        if a.get(key) != b.get(key):
            out[key] = (a.get(key), b.get(key))
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    headers = [header(tag) for tag in argv]
    missing = [tag for tag, h in zip(argv, headers) if h is None]
    if missing:
        print(f"{' and '.join(missing)}: no run header (the run predates headers), so its settings are unknown and the "
              "comparison cannot be checked for other differences")
        return 2
    diff = header_diff(*headers)
    print(f"{argv[0]} vs {argv[1]}: " + (f"{len(diff)} settings differ" if diff else "no settings differ except the tag"))
    for key, (va, vb) in diff.items():
        print(f"  {key}: {va!r} vs {vb!r}")
    return 0 if not diff else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
