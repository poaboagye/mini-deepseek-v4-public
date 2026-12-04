#!/usr/bin/env bash
# Download the OpenMathInstruct-2 "train" split (32 parquet files, 7.58 GB) at a pinned Hub revision and verify
# every file against the SHA-256 the Hub records for it (its Git LFS object id).
# Source data for the SFT set built by code/scripts/prepare_sft_data.py.
#
# Dataset: nvidia/OpenMathInstruct-2, CC BY 4.0, generated with Llama-3.1-405B-Instruct
# (Toshniwal et al., 2024, arXiv:2410.01560).
#
# Usage (from the repository root/):  bash code/scripts/download_openmathinstruct2.sh
set -euo pipefail

REV=469216e3f46f4dacf476b382e192485ea51a143e   # the dataset's head commit on 2026-11-25 (last change 2024-11-25)
REPO=nvidia/OpenMathInstruct-2
DEST=data/sft/openmathinstruct2/$REV
JOBS=${JOBS:-4}

mkdir -p "$DEST"
echo "$(date -u +%FT%TZ) listing $REPO@$REV"
curl -sSfL --retry 3 --max-time 120 "https://huggingface.co/api/datasets/$REPO/tree/$REV/data" -o "$DEST/tree.json"
python3 -I -c '
import json, sys
files = [f for f in json.load(open(sys.argv[1])) if f["path"].startswith("data/train-")]
assert len(files) == 32, len(files)
for f in sorted(files, key=lambda f: f["path"]):
    print(f["lfs"]["oid"] + "  " + f["path"].split("/")[-1])
' "$DEST/tree.json" > "$DEST/SHA256SUMS"

echo "$(date -u +%FT%TZ) downloading 32 files with $JOBS parallel jobs"
cut -d' ' -f3 "$DEST/SHA256SUMS" | xargs -P "$JOBS" -I{} \
    curl -sSfL --retry 5 --retry-delay 5 --max-time 3600 -C - -o "$DEST/{}" \
    "https://huggingface.co/datasets/$REPO/resolve/$REV/data/{}"

echo "$(date -u +%FT%TZ) verifying SHA-256"
(cd "$DEST" && sha256sum -c --quiet SHA256SUMS && echo "all 32 files match the Hub's SHA-256")
du -sb "$DEST"/*.parquet | awk '{s += $1} END {printf "%d files, %d bytes\n", NR, s}'
echo "$(date -u +%FT%TZ) done"
