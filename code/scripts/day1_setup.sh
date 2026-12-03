#!/usr/bin/env bash
# Phase 0, Day 1 setup: recreates, from a fresh clone, the exact environment and inputs every result in
# lab-notebook.md was produced with, and refuses to finish if anything differs.
#   1. a venv at MyModel/.venv with the exact packages (code/reproducibility/requirements-lock.txt; PyTorch 2.11.0
#      for CUDA 13.0 from the PyTorch index)
#   2. MiniMind and TorchFeather in MyModel/code/third_party/, checked out at the pinned commits
#   3. MiniMind's minimal data, from a pinned Hugging Face dataset revision
#   4. MiniMind's released SFT weights (the GSPO starting point and the distillation teachers), from a pinned revision
#   5. the training and held-out slices (fixed line ranges of MiniMind's data)
#   6. the RL curriculum (scripts/build_curriculum.py; Hugging Face datasets at revisions pinned in
#      rl/curriculum_data.py)
#   7. a check of every file above against code/reproducibility/inputs.sha256
# Safe to re-run: finished steps are skipped, and an existing checkout on another commit is refused, not changed.
# Needs: Linux, Python 3.12 (python3), git, curl, an NVIDIA driver for CUDA 13.0 (only for GPU work), about 10 GB of
# disk. Steps 1, 3, 4 and 6 download.
# Usage (from anywhere):  bash MyModel/code/scripts/day1_setup.sh 2>&1 | tee MyModel/logs/day1_setup.log
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # MyModel/
VENV="$ROOT/.venv"
REPOS="$ROOT/code/third_party"
MM="$REPOS/minimind"
LOCK="$ROOT/code/reproducibility/requirements-lock.txt"
MANIFEST="$ROOT/code/reproducibility/inputs.sha256"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"
# Pinned versions of everything downloaded (the ones our results were produced with, 2026-11-23).
MINIMIND_COMMIT=858008eb98da4428f78053a1cc4d3a3bd5973629
TORCHFEATHER_COMMIT=c416ab1ad0fd3567a0a6c8ad0da570c8fd6e55aa
DATASET_REV=312afb4f76391145c6902f765bb51691c09a12f5   # huggingface.co/datasets/jingyaogong/minimind_dataset
WEIGHTS_REV=edba70ec15e06bc4280fbb96ac3383d73a7eab91   # huggingface.co/jingyaogong/minimind-3-pytorch
mkdir -p "$REPOS" "$ROOT/logs"

download() {  # <url> <destination>: skipped if the file exists; its content is checked in step 7
  if [[ ! -s "$2" ]]; then
    mkdir -p "$(dirname "$2")"
    curl -fL --retry 3 --retry-delay 5 -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
}

echo "== 1. venv and packages: $VENV =="
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -c 'import sys; v = sys.version_info[:2]; print("python", sys.version.split()[0]);
sys.exit(0) if v == (3, 12) else print("WARNING: results were produced with Python 3.12; the lock file may not install")'
"$VENV/bin/pip" install --quiet -r "$LOCK" --extra-index-url "$TORCH_INDEX"
"$VENV/bin/python" - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| transformers", transformers.__version__,
      "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"device: {torch.cuda.get_device_name(0)} | free {free / 2**30:.2f} GiB of {total / 2**30:.2f} GiB")
PY

echo "== 2. pinned clones =="
clone_pinned() {  # <url> <dir> <commit>
  if [[ ! -d "$2/.git" ]]; then
    git init -q "$2"
    git -C "$2" remote add origin "$1"
    git -C "$2" fetch -q --depth 1 origin "$3"
    git -C "$2" checkout -q --detach FETCH_HEAD
  fi
  local head
  head=$(git -C "$2" rev-parse HEAD)
  if [[ "$head" != "$3" ]]; then
    echo "day1_setup: $2 is at $head, not the pinned $3; refusing to continue (move it aside and re-run)"; exit 1
  fi
  echo "$(basename "$2") at the pinned commit $head"
}
clone_pinned https://github.com/jingyaogong/minimind "$MM" "$MINIMIND_COMMIT"
clone_pinned https://github.com/hkproj/torchfeather "$REPOS/torchfeather" "$TORCHFEATHER_COMMIT"

echo "== 3. MiniMind minimal data (dataset revision $DATASET_REV) =="
for f in pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl rlaif.jsonl; do
  download "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/$DATASET_REV/$f" "$MM/dataset/$f"
done

echo "== 4. MiniMind's released SFT weights (model revision $WEIGHTS_REV) =="
for f in full_sft_768.pth full_sft_768_moe.pth; do
  download "https://huggingface.co/jingyaogong/minimind-3-pytorch/resolve/$WEIGHTS_REV/$f" "$MM/out/$f"
done

echo "== 5. slices (line ranges of MiniMind's data) =="
S="$MM/dataset/slices"
mkdir -p "$S"
head -n 20000 "$MM/dataset/pretrain_t2t_mini.jsonl" > "$S/pretrain_20k.jsonl"            # training: lines 1-20,000
sed -n '20001,21000p' "$MM/dataset/pretrain_t2t_mini.jsonl" > "$S/pretrain_heldout_1k.jsonl"  # held out
head -n 20000 "$MM/dataset/sft_t2t_mini.jsonl" > "$S/sft_20k.jsonl"                      # training: lines 1-20,000
sed -n '20001,22000p' "$MM/dataset/sft_t2t_mini.jsonl" > "$S/sft_heldout_2k.jsonl"       # held out
head -n 50 "$S/sft_heldout_2k.jsonl" > "$S/sft_heldout_50.jsonl"                          # teacher check
head -n 2000 "$S/sft_20k.jsonl" > "$S/sft_20k_first2k.jsonl"                              # P7 check, training text

echo "== 6. RL curriculum =="
if [[ ! -s "$ROOT/data/curriculum/report.json" ]]; then
  (cd "$ROOT/code" && "$VENV/bin/python" scripts/build_curriculum.py > /dev/null)
fi

echo "== 7. checking every input against $(basename "$MANIFEST") =="
if ! (cd "$ROOT" && sha256sum --quiet -c "$MANIFEST"); then
  echo "day1_setup: an input differs from the one our results were produced with (see above)"; exit 1
fi
echo "all $(grep -vc '^#' "$MANIFEST") inputs match"
echo "== done: $(date -Is) =="
