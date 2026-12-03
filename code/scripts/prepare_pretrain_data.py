"""Prepare FineWeb-Edu for Megatron pretraining: mask PII, decontaminate, hold out 1%, tokenize, write .bin/.idx.

Plan (REVISED-CLAUDE-CODE-INSTRUCTIONS.md, Day 2): about 2.5B tokens of FineWeb-Edu, PII filter, decontamination
against the held-out test sets (10-gram overlap removal), 1% held out for validation, tokenized into Megatron's
.bin/.idx format. Lab notebook: "2026-11-25 · Day 2: FineWeb-Edu downloaded, and the tokenizer confirmed".

Per document, in file and row-group order (deterministic):
  1. PII: e-mail addresses become "email@example.com" and IPv4 addresses "0.0.0.0" (FineWeb already anonymised
     both; this pass makes it a property of our pipeline, and counts what it finds).
  2. Decontamination: the document is dropped if any 10 consecutive words (lowercased, letters and digits only)
     also occur in a question of any held-out test set (data/curriculum/*_test.jsonl).
  3. Split: validation if int(sha1(id)[:8], 16) % 100 == 0 (about 1%), else training.
  4. Tokenize with the given tokenizer.json (no special tokens added), then append <|end_of_text|>, as the HF MoE
     handbook's datatrove pipeline does.
  5. Write Megatron indexed datasets with Megatron's own IndexedDatasetBuilder (int32 tokens: vocab 128,256 > 65,535).
Stops once the training split reaches --max-train-tokens. Writes <out>/manifest.json with every count.

Usage (from MyModel/code):
  python3 scripts/prepare_pretrain_data.py --input-dir ../data/fineweb-edu/raw/sample/10BT \\
      --tokenizer ../data/tokenizer/llama-3.2/tokenizer.json --heldout-dir ../data/curriculum \\
      --out-dir ../data/pretrain --max-train-tokens 2600000000 --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # parallelism comes from the worker processes

import numpy as np  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
MEGATRON = CODE / "third_party" / "Megatron-LM"

EMAIL = re.compile(r"\b[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
WORD = re.compile(r"[a-z0-9]+")
NGRAM = 10
EOS_TEXT = "<|end_of_text|>"


def mask_pii(text: str) -> tuple[str, int, int]:
    """Replace e-mail and IPv4 addresses; return the text and the two replacement counts."""
    text, n_email = EMAIL.subn("email@example.com", text)
    text, n_ip = IPV4.subn("0.0.0.0", text)
    return text, n_email, n_ip


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def heldout_ngrams(heldout_dir: Path, n: int = NGRAM) -> set[tuple[str, ...]]:
    """Every n-gram of words in the questions of the held-out test sets."""
    grams: set[tuple[str, ...]] = set()
    for path in sorted(heldout_dir.glob("*_test.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    w = words(json.loads(line)["question"])
                    grams.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return grams


def contaminated(text: str, grams: set[tuple[str, ...]], starts: set[str], n: int = NGRAM) -> tuple[str, ...] | None:
    """The first n-gram of text found in grams, or None. `starts` (first words of grams) skips most windows cheaply."""
    w = words(text)
    for i in range(len(w) - n + 1):
        if w[i] in starts:
            gram = tuple(w[i:i + n])
            if gram in grams:
                return gram
    return None


def is_validation(doc_id: str) -> bool:
    return int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:8], 16) % 100 == 0


# Worker state, set once per process by _init_worker (fork start method on Linux).
_TOKENIZER = None
_EOS = None
_GRAMS: set = set()
_STARTS: set = set()


def _init_worker(tokenizer_path: str, grams: set, starts: set) -> None:
    global _TOKENIZER, _EOS, _GRAMS, _STARTS
    from tokenizers import Tokenizer
    _TOKENIZER = Tokenizer.from_file(tokenizer_path)
    _EOS = _TOKENIZER.token_to_id(EOS_TEXT)
    if _EOS is None:
        raise ValueError(f"tokenizer has no {EOS_TEXT} token")
    _GRAMS, _STARTS = grams, starts


def process_row_group(task: tuple[str, int]) -> dict:
    """Clean, split and tokenize one parquet row group; returns token arrays and counts."""
    import pyarrow.parquet as pq
    path, group = task
    table = pq.ParquetFile(path).read_row_group(group, columns=["id", "text"]).to_pydict()
    out = {"train": [], "valid": [], "docs": 0, "dropped": 0, "emails": 0, "ips": 0, "drop_examples": []}
    keep_texts, keep_split = [], []
    for doc_id, text in zip(table["id"], table["text"]):
        out["docs"] += 1
        text, n_email, n_ip = mask_pii(text)
        out["emails"] += n_email
        out["ips"] += n_ip
        hit = contaminated(text, _GRAMS, _STARTS)
        if hit is not None:
            out["dropped"] += 1
            if len(out["drop_examples"]) < 3:
                out["drop_examples"].append({"id": doc_id, "ngram": " ".join(hit)})
            continue
        keep_texts.append(text)
        keep_split.append("valid" if is_validation(doc_id) else "train")
    for split, encoding in zip(keep_split, _TOKENIZER.encode_batch(keep_texts, add_special_tokens=False)):
        ids = np.asarray(encoding.ids + [_EOS], dtype=np.int32)
        out[split].append(ids)
    return out


def row_group_tasks(input_dir: Path) -> list[tuple[str, int]]:
    import pyarrow.parquet as pq
    tasks = []
    for path in sorted(input_dir.glob("*.parquet")):
        tasks.extend((str(path), g) for g in range(pq.ParquetFile(path).num_row_groups))
    return tasks


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare(input_dir: Path, tokenizer_path: Path, heldout_dir: Path, out_dir: Path, max_train_tokens: int,
            workers: int, prefix: str = "fineweb_edu_llama32", log=print) -> dict:
    sys.path.insert(0, str(MEGATRON))
    import torch
    from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder

    started = time.time()
    grams = heldout_ngrams(heldout_dir)
    starts = {g[0] for g in grams}
    tasks = row_group_tasks(input_dir)
    log(f"{len(tasks)} row groups; {len(grams)} held-out {NGRAM}-grams; target {max_train_tokens:,} training tokens")

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: out_dir / f"{prefix}_{s}_text_document" for s in ("train", "valid")}
    builders = {s: IndexedDatasetBuilder(str(paths[s]) + ".bin", dtype=np.int32) for s in paths}
    totals = {"row_groups": 0, "docs": 0, "dropped": 0, "emails": 0, "ips": 0, "train_docs": 0, "valid_docs": 0,
              "train_tokens": 0, "valid_tokens": 0}
    drop_examples: list = []
    # "spawn", not fork: the parent already runs threads (pyarrow, torch), and forking a threaded process can deadlock.
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(str(tokenizer_path), grams, starts)) as pool:
        for result in pool.imap(process_row_group, tasks, chunksize=1):
            totals["row_groups"] += 1
            for key in ("docs", "dropped", "emails", "ips"):
                totals[key] += result[key]
            if len(drop_examples) < 10:
                drop_examples.extend(result["drop_examples"][:10 - len(drop_examples)])
            for split in ("train", "valid"):
                for ids in result[split]:
                    builders[split].add_item(torch.from_numpy(ids))
                    builders[split].end_document()
                    totals[f"{split}_docs"] += 1
                    totals[f"{split}_tokens"] += int(ids.size)
            if totals["row_groups"] % 200 == 0:
                rate = totals["train_tokens"] / max(time.time() - started, 1e-9)
                log(f"row groups {totals['row_groups']}/{len(tasks)}: train {totals['train_tokens']:,} tokens, "
                    f"valid {totals['valid_tokens']:,}, dropped {totals['dropped']}, {rate / 1e6:.2f}M train tok/s")
            if totals["train_tokens"] >= max_train_tokens:
                log(f"reached the target after {totals['row_groups']} row groups")
                pool.terminate()
                break
    for split in paths:
        builders[split].finalize(str(paths[split]) + ".idx")

    manifest = {
        "inputs": [{"file": p.name, "sha256": sha256_file(p)} for p in sorted(input_dir.glob("*.parquet"))],
        "tokenizer": {"file": tokenizer_path.name, "sha256": sha256_file(tokenizer_path), "eos": EOS_TEXT},
        "heldout_files": [p.name for p in sorted(heldout_dir.glob("*_test.jsonl"))],
        "ngram": NGRAM, "heldout_ngrams": len(grams), "max_train_tokens": max_train_tokens, "workers": workers,
        "outputs": {s: str(paths[s].name) for s in paths}, "totals": totals, "drop_examples": drop_examples,
        "seconds": round(time.time() - started, 1), "code_commit": git_head(CODE), "megatron_commit": git_head(MEGATRON),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"done in {manifest['seconds']} s: {json.dumps(totals)}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True, help="path to tokenizer.json")
    parser.add_argument("--heldout-dir", type=Path, required=True, help="directory with *_test.jsonl files")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-train-tokens", type=int, default=2_600_000_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.input_dir, args.tokenizer, args.heldout_dir, args.out_dir, args.max_train_tokens, args.workers,
            log=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
