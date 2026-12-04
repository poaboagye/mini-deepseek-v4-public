#!/usr/bin/env bash
# pod_setup.sh: prepare a GPU machine for the run (spec section 12), failing fast on anything that would waste
# time. Run once per pod, from the repository root, after `hf auth login` (a READ token) and
# `wandb login` (both by hand; no key ever goes into a file of this repository).
#
#   HF_DATASET=<hf-user>/mini-deepseek-v4-data WORKDIR=/workspace EXPECT_GPUS=8 bash code/scripts/pod_setup.sh
#
# Writes $WORKDIR/pod_setup_report.txt and $WORKDIR/env.sh (source it before any launch script).
#
# The control run (Ideas Backlog row 33; RUNBOOK part C): CONTROL_ONLY=1 EXPECT_GPUS=1 MIN_FREE_GB=100. Its model
# (Qwen2.5-Math-1.5B) and data (PocketRL's) are public, so no `hf auth login` and no HF_DATASET: steps 6-7b and 8b
# (our data and tokenizer) are skipped, PocketRL's grader packages are installed, and env.sh points at the control's
# folders under $WORKDIR (qwen/, data/control) with MODEL_FAMILY=qwen2p5_math_1p5b.
# Safe to re-run: finished steps are skipped (a checkout on another commit is refused, not changed).
set -euo pipefail
CONTROL_ONLY=${CONTROL_ONLY:-0}
[ "$CONTROL_ONLY" = 1 ] || : "${HF_DATASET:?the private dataset, <hf-user>/mini-deepseek-v4-data}"
WORKDIR=${WORKDIR:-/workspace}
mkdir -p "$WORKDIR"

# An SSH session starts with sshd's clean environment, not the container's. NGC's image defines over 100 variables in
# its Docker ENV: CUDA_HOME, PATH and LD_LIBRARY_PATH (with the CUDA compat libraries), TRITON_* (without
# TRITON_CUDART_PATH, torch.compile's Triton cannot find cuda.h: the rehearsal's first runs), NCCL_*,
# PIP_BREAK_SYSTEM_PACKAGES (its image marks the system Python externally managed, PEP 668),
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE and others. Take them from the container's first process, the environment NVIDIA
# ships and Megatron's CI runs in, leaving out secrets (the provider injects an API key) and per-session names. env.sh
# sources the same file, so every launch gets it.
CONTAINER_ENV="$WORKDIR/container_env.sh"
python3 - "$CONTAINER_ENV" <<'PY'
import re, shlex, sys
skip = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|^(HOSTNAME|HOME|PWD|OLDPWD|SHLVL|_|TERM|SSH_[A-Z_]*)$")
pairs = [item.decode(errors="replace").partition("=") for item in open("/proc/1/environ", "rb").read().split(b"\0") if item]
lines = [f"export {n}={shlex.quote(v)}" for n, _, v in pairs
         if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) and not skip.search(n)]
open(sys.argv[1], "w").write("# The container's environment (/proc/1/environ), secrets and session names left out."
                             " Written by pod_setup.sh.\n" + "\n".join(lines) + "\n")
print(f"container environment: {len(lines)} variables -> {sys.argv[1]}")
PY
# shellcheck disable=SC1090
source "$CONTAINER_ENV"
export PIP_BREAK_SYSTEM_PACKAGES=1  # NGC's own value; set again in case an image lacks it
EXPECT_GPUS=${EXPECT_GPUS:-8}            # 1 for the rehearsal
MIN_FREE_GB=${MIN_FREE_GB:-1000}         # spec 1.4 and 12: ~7 full checkpoints of ~100 GB in the main run, plus the
                                         # rest; the rehearsal: 60 (checked after the 10.6 GB data pull). On the pod
                                         # /workspace is a network filesystem whose df shows the whole cluster, so the
                                         # real limit is the volume size chosen when the pod is created (1,200 GB).
REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"   # the repository root

MEGATRON_COMMIT=d6316eb45bf1bfbb6f1f848c0b56e55166564d80
GIST_URL=https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139.git
GIST_COMMIT=283029be10b078ac02cf334174d5620fbef8cc0f
TOKENIZER_REPO=unsloth/Llama-3.2-1B
TOKENIZER_REV=9535bd9b1d1dea6acafbdc4813b728796aeb28da
MIN_TE=2.9.0                             # --log-max-attention-logit; the overlap arm needs 2.8.0 (validate_args)

REPORT="$WORKDIR/pod_setup_report.txt"
: > "$REPORT"
say() { echo "$*" | tee -a "$REPORT"; }
fail() { say "FAIL: $*"; exit 1; }

say "== pod setup $(date -u +%Y-%m-%dT%H:%M:%SZ), repository $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"

say "== 1. GPUs"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee -a "$REPORT"
n=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$n" -eq "$EXPECT_GPUS" ] || fail "expected $EXPECT_GPUS GPUs, found $n"
# Each check reads a captured output, never `nvidia-smi ... | grep -q`: grep -q exits at its first match,
# nvidia-smi then dies writing to the closed pipe (SIGPIPE, 141), and pipefail fails the check. The 8 x H100 pod
# hit it on the NVLink check with NV18 between every pair (2026-11-26); one GPU never ran that line.
names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
grep -q "H100" <<< "$names" || fail "not an H100 pod"
if [ "$EXPECT_GPUS" -gt 1 ]; then
    topo=$(nvidia-smi topo -m)
    tee -a "$REPORT" <<< "$topo"
    grep -q "NV1[0-9]" <<< "$topo" || fail "no NVLink between the GPUs (need an SXM pod, spec 12)"
fi

say "== 2. Python, torch, Transformer Engine"
python - <<'EOF' 2>&1 | tee -a "$REPORT"
import sys, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| cuda available", torch.cuda.is_available())
import transformer_engine
print("transformer_engine", transformer_engine.__version__)
try:
    import flash_attn
    print("flash_attn", flash_attn.__version__)
except ImportError:
    print("flash_attn MISSING")
EOF
python - "$MIN_TE" <<'EOF' || fail "Transformer Engine older than $MIN_TE: every launch would stop in validate_args (spec 12)"
import sys
from packaging.version import Version
import transformer_engine
sys.exit(0 if Version(transformer_engine.__version__.split("+")[0]) >= Version(sys.argv[1]) else 1)
EOF
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || fail "PyTorch sees no GPU: the host driver is too old for the image's CUDA 13.4 (choose a pod with CUDA >= 13)"
# Megatron's dynamic inference engine (GSPO's rollouts, eval.sh, the serving benchmark) asserts flash-attn >= 2.7.3,
# or FA3 / FA4 (megatron/core/transformer/attention.py), with no fallback; Megatron's pyproject.toml does not
# install it, so it must come with the image.
python - <<'EOF' || fail "no flash-attn >= 2.7.3 (nor FA3/FA4): GSPO's rollouts, eval.sh and serving cannot run"
import sys
from packaging.version import Version
ok = False
try:
    import flash_attn
    ok = Version(flash_attn.__version__.split("+")[0]) >= Version("2.7.3")
except ImportError:
    pass
for name in ("flash_attn_3", "flashattn_hopper"):
    try:
        __import__(name)
        ok = True
    except ImportError:
        pass
sys.exit(0 if ok else 1)
EOF

say "== 3. Packages (pinned where the laptop measured them)"
# math-verify at the laptop's version, as in the checker audit (decision 11a). wandb and pyyaml: the image's own
# versions when present (NGC 26.08: wandb 0.28.2, PyYAML 6.0.1), installed only if missing; pip_freeze.txt records them.
python -m pip install -q "math-verify==0.9.0" 2>&1 | tail -2 | tee -a "$REPORT"
# The control run: PocketRL's grader (code/rl/boxed_grader.py) with PocketRL's pinned [math] extra.
if [ "$CONTROL_ONLY" = 1 ]; then
    python -m pip install -q "pylatexenc==3.0b2" "math-verify[antlr4-13-2]==0.9.0" "sympy==1.14.0" 2>&1 | tail -2 \
        | tee -a "$REPORT"
fi
# transformers: Megatron's HuggingFace and SFT tokenizers need it, and NGC 26.08 does not ship it. The version is
# Megatron d6316eb45's own CI lock (uv.lock: transformers 5.14.1). Step 7b re-checks our prompts with it.
python -c "import transformers" 2>/dev/null || python -m pip install -q "transformers==5.14.1" 2>&1 | tail -2 | tee -a "$REPORT"
python -c "import wandb, yaml" 2>/dev/null || python -m pip install -q wandb pyyaml 2>&1 | tail -2 | tee -a "$REPORT"
# The RL entry point's own imports, which NGC 26.08 lacks: openai (megatron/rl/inference/megatron.py L8, reached from
# train_rl.py), fastapi and uvicorn (Megatron's "dev" extra, pyproject.toml L94-119). Without openai every RL run
# stopped at import in the rehearsal (2026-11-26). Megatron d6316eb45's uv.lock versions, with the GPU stack held
# where it is (as in modelopt_setup.sh); aiohttp is already the lock's 3.14.3 in the image.
python -m pip list --format=freeze | grep -i -E '^(torch|torchvision|torchaudio|triton|pytorch-triton[^=]*|transformer[-_]engine[^=]*|flash[-_]attn[^=]*|numpy|transformers|tokenizers|nvidia-[^=]*)==' \
    > "$WORKDIR/constraints_rl.txt"
# msgpack and orjson: the inference engine's data-parallel coordinator, which the RL rollouts start, asserts msgpack
# (dynamic_engine.py L230, L1224); both are optional imports there, so step 4c checks the engine's HAVE_* flags too.
python -c "import openai, fastapi, uvicorn, msgpack, orjson" 2>/dev/null || python -m pip install -q \
    -c "$WORKDIR/constraints_rl.txt" "openai[aiohttp]==2.53.0" "fastapi==0.141.1" "uvicorn==0.52.1" "msgpack==1.2.1" \
    "orjson==3.11.9" 2>&1 | tail -2 | tee -a "$REPORT"
python -c "import openai, fastapi, uvicorn, msgpack, orjson" || fail "an RL package did not install"
# Quart and Hypercorn: the web server the RL rollouts talk to (Megatron's dynamic text-generation server, a guarded
# import: HAS_BACKEND, text_generation_server.py L12-19; without it the rollouts fail with "Web backend framework
# (Quart) not available"). Quart's Flask 3.1.3 needs blinker >= 1.9, and the image's blinker 1.7.0 is a Debian
# package pip cannot uninstall (no RECORD file), so blinker 1.9.0 goes in beside it with --ignore-installed: pip's
# site-packages comes first on the path. All three at Megatron d6316eb45's uv.lock versions.
if ! python -c "import quart, hypercorn" 2>/dev/null; then
    python -m pip install -q --ignore-installed "blinker==1.9.0" 2>&1 | tail -2 | tee -a "$REPORT"
    python -m pip install -q -c "$WORKDIR/constraints_rl.txt" "quart==0.21.0" "hypercorn==0.18.0" 2>&1 | tail -2 \
        | tee -a "$REPORT"
fi
python -c "import quart, hypercorn" || fail "quart or hypercorn did not install"

say "== 4. Megatron-LM at $MEGATRON_COMMIT with our patch"
MEGATRON_PATH="$WORKDIR/Megatron-LM"
if [ ! -d "$MEGATRON_PATH/.git" ]; then
    git clone -q https://github.com/NVIDIA/Megatron-LM.git "$MEGATRON_PATH"
    git -C "$MEGATRON_PATH" checkout -q --detach "$MEGATRON_COMMIT"
fi
[ "$(git -C "$MEGATRON_PATH" rev-parse HEAD)" = "$MEGATRON_COMMIT" ] || fail "Megatron checkout is on another commit"
PATCH="$REPO_DIR/code/patches/megatron-d6316eb45.patch"
if git -C "$MEGATRON_PATH" apply --reverse --check "$PATCH" 2>/dev/null; then
    say "patch already applied"
else
    git -C "$MEGATRON_PATH" apply --check "$PATCH" || fail "our patch does not apply"
    git -C "$MEGATRON_PATH" apply "$PATCH"
fi
git -C "$MEGATRON_PATH" diff --stat | tail -1 | tee -a "$REPORT"

say "== 4b. NVIDIA Model Optimizer 0.48.0, then the package report"
# The version our QAT and distillation were read against (spec section 4.4). The image ships an older one (NGC
# 26.08: 0.45), which every Megatron entry point imports, so the upgrade is made here, once, for every run. After
# step 4: the install check imports ModelOpt's Megatron plugin, which needs the checkout.
MEGATRON_PATH="$MEGATRON_PATH" WORKDIR="$WORKDIR" bash "$REPO_DIR/code/scripts/modelopt_setup.sh" 2>&1 \
    | tee -a "$REPORT" || fail "nvidia-modelopt 0.48.0 did not install without changing the held packages"

say "== 4c. Every entry point our scripts launch imports with this image's packages (no GPU used)"
# Each entry point runs as a module under another name (runpy), so its top-level imports execute and its
# `if __name__ == "__main__":` block does not: no GPU or distributed work. (Not --help: argparse cannot format one of
# Megatron's help strings at d6316eb45, "unsupported format character".) The rehearsal found train_rl.py unable to
# import (no openai) only when a run started; this finds it here. The script's own folder is on the path, as when it
# is run. Our GSPO agent is loaded by the RL environment at run time, so it is imported directly.
for entry in pretrain_gpt.py train_rl.py examples/inference/advanced/gpt_dynamic_inference.py \
             examples/inference/offline_inference.py examples/post_training/modelopt/quantize.py; do
    PYTHONPATH="$MEGATRON_PATH:$MEGATRON_PATH/$(dirname "$entry")" python -c \
        "import runpy, sys; sys.argv = ['$entry']; runpy.run_path('$MEGATRON_PATH/$entry', run_name='import_check')" \
        > "$WORKDIR/import_check.txt" 2>&1 \
        || { tail -n 5 "$WORKDIR/import_check.txt" | tee -a "$REPORT"; fail "$entry does not import with this image"; }
    say "imports: $entry"
done
PYTHONPATH="$REPO_DIR/code:$MEGATRON_PATH" python -c "import rl.megatron_agent" 2>&1 | tail -n 5 | tee -a "$REPORT"
PYTHONPATH="$REPO_DIR/code:$MEGATRON_PATH" python -c "import rl.megatron_agent" 2>/dev/null \
    || fail "rl/megatron_agent.py does not import with this image"
say "imports: rl/megatron_agent.py"
# The inference engine imports zmq, msgpack, psutil, wandb and tqdm optionally (HAVE_* flags, dynamic_engine.py
# L216-247) and fails only when a rollout starts; the rehearsal lost runs to msgpack this way. All must be True.
if ! PYTHONPATH="$MEGATRON_PATH" python -c "
import megatron.core.inference.engines.dynamic_engine as d
flags = {k: v for k, v in vars(d).items() if k.startswith('HAVE_')}
missing = [k for k, v in flags.items() if not v]
print('inference engine optional imports:', ', '.join(f'{k}={v}' for k, v in flags.items()))
raise SystemExit(f'missing: {missing}' if missing else 0)" > "$WORKDIR/engine_flags.txt" 2>&1; then
    tail -n 2 "$WORKDIR/engine_flags.txt" | tee -a "$REPORT"
    fail "the inference engine lacks an optional package it needs"
fi
tail -n 1 "$WORKDIR/engine_flags.txt" | tee -a "$REPORT"
PYTHONPATH="$MEGATRON_PATH" python -c "
import megatron.core.inference.text_generation_server.dynamic_text_gen_server.text_generation_server as t
raise SystemExit(0 if t.HAS_BACKEND else 'no web backend (quart, hypercorn)')" \
    || fail "the RL text-generation server has no web backend"
say "the RL text-generation server's web backend: present"
python -m pip freeze > "$WORKDIR/pip_freeze.txt"
grep -i -E "^(math-verify|wandb|torch|transformer.engine|flash.attn|datasets|transformers|pydantic|nvidia-modelopt)==" \
    "$WORKDIR/pip_freeze.txt" | tee -a "$REPORT"

say "== 5. The handbook gist (router_watch.py, expert_watch.py) at $GIST_COMMIT"
GIST_DIR="$WORKDIR/moe-handbook-gist"
[ -d "$GIST_DIR/.git" ] || git clone -q "$GIST_URL" "$GIST_DIR"
git -C "$GIST_DIR" checkout -q --detach "$GIST_COMMIT"

DATA_ROOT="$WORKDIR/data"
if [ "$CONTROL_ONLY" = 1 ]; then
say "== 6-7b. Skipped (CONTROL_ONLY=1): the control run builds its data and tokenizer itself (the control-run guide, step C2)"
else
say "== 6. Data from $HF_DATASET, checked"
hf download "$HF_DATASET" --repo-type dataset --local-dir "$DATA_ROOT" ${HF_DATASET_REV:+--revision "$HF_DATASET_REV"} \
    > /dev/null
(cd "$DATA_ROOT" && sha256sum --quiet -c SHA256SUMS) || fail "data checksums differ"
(cd "$DATA_ROOT/sft/megatron" && sha256sum --quiet -c SHA256SUMS) || fail "packed SFT checksums differ"
say "data: $(wc -l < "$DATA_ROOT/SHA256SUMS") + $(wc -l < "$DATA_ROOT/sft/megatron/SHA256SUMS") files match"

say "== 7. Tokenizer $TOKENIZER_REPO at $TOKENIZER_REV, checked"
TOKENIZER_DIR="$DATA_ROOT/tokenizer"
hf download "$TOKENIZER_REPO" tokenizer.json tokenizer_config.json special_tokens_map.json \
    --revision "$TOKENIZER_REV" --local-dir "$TOKENIZER_DIR" > /dev/null
(cd "$TOKENIZER_DIR" && sha256sum --quiet -c "$DATA_ROOT/tokenizer-SHA256SUMS") || fail "tokenizer checksums differ"

say "== 7b. The RL prompt is the SFT user turn, with this pod's transformers (spec section 23, item 17)"
# The laptop checked all 23,226 prompts with transformers 4.57.6; the pod's tokenizer stack differs, so check again.
python -I "$REPO_DIR/code/scripts/check_prompt_tokens.py" "$MEGATRON_PATH" "$TOKENIZER_DIR" \
    $(ls "$DATA_ROOT"/curriculum/*.jsonl) > "$WORKDIR/check_prompt_tokens.txt" 2>&1 || true
grep -E "^prompts " "$WORKDIR/check_prompt_tokens.txt" | tee -a "$REPORT" || true
grep -q "RL prompt != SFT user turn: 0 | RL prompts starting with BOS: 0" "$WORKDIR/check_prompt_tokens.txt" \
    || fail "RL prompts differ from the SFT user turns, or the check did not run ($WORKDIR/check_prompt_tokens.txt)"
fi

say "== 8. Disk, tools, W&B"
free_gb=$(df -BG --output=avail "$WORKDIR" | tail -1 | tr -dc '0-9')
say "free disk: ${free_gb} GB (need ${MIN_FREE_GB})"
[ "$free_gb" -ge "$MIN_FREE_GB" ] || fail "less than ${MIN_FREE_GB} GB free"
for tool in nsys ncu dcgmi; do say "$tool: $(command -v $tool || echo 'not installed')"; done
# ncu needs GPU performance counters, which the driver may keep for root (RmProfilingAdminOnly: 1); we run as root
# here, but the setting is recorded for the write-up (metrics reference, "Profiling").
say "GPU counters (ncu): $(grep -h RmProfilingAdminOnly /proc/driver/nvidia/params 2>/dev/null || echo 'setting not readable')"
python -c "import wandb; ok = bool(wandb.Api().api_key); print('wandb login:', 'yes' if ok else 'NO')" 2>/dev/null \
    | tee -a "$REPORT" || say "wandb login: NO (run 'wandb login'; WANDB_MODE=offline is the fallback)"

if [ "$CONTROL_ONLY" = 1 ]; then
say "== 8b. Skipped (CONTROL_ONLY=1): no indexed data (RL generates its own)"
DATA_RUN="$DATA_ROOT" CACHE_RUN="$WORKDIR/data-cache"
else
say "== 8b. The runs' data on local memory when $WORKDIR is network storage"
# Our recipe reads without memory-mapping (--no-mmap-bin-files, spec section 1.2), so Megatron opens and closes the .bin
# file for every document it reads. On the pod's network volume (NFS) each close took ~150 ms, and the 8 x H100
# dense baseline ran 3x slow with its GPUs idle (2026-11-26). In /dev/shm (RAM) those calls are local.
# STAGE_DATA=1 always copies, STAGE_DATA=0 never; the default copies only from network storage.
DATA_RUN="$DATA_ROOT" CACHE_RUN="$WORKDIR/data-cache"
fs=$(stat -f -c %T "$WORKDIR")
stage=${STAGE_DATA:-auto}
if [ "$stage" = auto ]; then case "$fs" in nfs*|fuse*|cifs|smb*|ceph*|lustre*) stage=1 ;; *) stage=0 ;; esac; fi
if [ "$stage" = 1 ]; then
    need=$(du -sb "$DATA_ROOT" | cut -f1); have=$(df -B1 --output=avail /dev/shm | tail -1 | tr -dc '0-9')
    [ "$have" -gt $((2 * need)) ] || fail "/dev/shm has $((have >> 30)) GiB free, under twice the data's $((need >> 30)) GiB"
    mkdir -p /dev/shm/data /dev/shm/data-cache
    cp -r "$DATA_ROOT/." /dev/shm/data/   # plain -r: tmpfs refuses the volume's owners (cp -a fails)
    [ -d "$CACHE_RUN" ] && cp -r "$CACHE_RUN/." /dev/shm/data-cache/
    (cd /dev/shm/data && sha256sum --quiet -c SHA256SUMS) || fail "the data's copy in /dev/shm differs"
    (cd /dev/shm/data/sft/megatron && sha256sum --quiet -c SHA256SUMS) || fail "the packed SFT copy in /dev/shm differs"
    (cd /dev/shm/data/tokenizer && sha256sum --quiet -c ../tokenizer-SHA256SUMS) || fail "the tokenizer copy differs"
    DATA_RUN=/dev/shm/data CACHE_RUN=/dev/shm/data-cache
    say "data: $WORKDIR is $fs, so the runs read the checked copy in /dev/shm ($((need >> 20)) MiB of RAM; a container" \
        "restart empties it: run this script again)"
else
    say "data: $WORKDIR is $fs; the runs read it there"
fi
fi

say "== 9. env.sh for the launch scripts"
cat > "$WORKDIR/env.sh" <<EOF
# Written by pod_setup.sh $(date -u +%Y-%m-%dT%H:%M:%SZ). Source before any launch script; set RUN_DIR and RUN_NAME per run.
source "$CONTAINER_ENV"   # the container's own environment (see pod_setup.sh)
export PROJECT_DIR="$REPO_DIR" MEGATRON_PATH="$MEGATRON_PATH" GIST_DIR="$GIST_DIR"
export TOKENIZER_DIR="$DATA_RUN/tokenizer" DATA_DIR="$DATA_RUN/pretrain" SFT_DIR="$DATA_RUN/sft/megatron"
export CURRICULUM_DIR="$DATA_RUN/curriculum" WANDB_PROJECT=\${WANDB_PROJECT:-mini-deepseek-v4}
# One dataset-index cache for every run: Megatron keys it by the dataset settings, so runs share it safely.
export DATA_CACHE_DIR="$CACHE_RUN"
EOF
if [ "$CONTROL_ONLY" = 1 ]; then  # the control run's folders (the control-run guide, step C2); every launch is the Qwen model's
    cat >> "$WORKDIR/env.sh" <<EOF
export MODEL_FAMILY=qwen2p5_math_1p5b TOKENIZER_DIR="$WORKDIR/qwen/tokenizer" QWEN_HF_DIR="$WORKDIR/qwen/hf"
export CURRICULUM_DIR="$DATA_ROOT/control" DATA_DIR="$DATA_ROOT/control"
EOF
fi
say "wrote $WORKDIR/env.sh"

say "== 10. Every launch script's flags, with this pod's Megatron and Transformer Engine (no GPU used)"
# check_flags.py parses each script's arguments with its entry point's parser, runs validate_args at the run's world
# size, and builds the TransformerConfig, whose __post_init__ holds the checks validate_args lacks (the MoE overlap's
# among them). The laptop has no Transformer Engine, so there a few runs stop at a TE check; here every check runs.
# Saturday's settings, whatever this pod's GPU count: the check needs no GPU.
if python -I "$REPO_DIR/code/scripts/megatron/check_flags.py" --validate "$MEGATRON_PATH" > "$WORKDIR/check_flags.txt" 2>&1; then
  say "all $(grep -c -E '^[a-z_0-9]+\.sh.*: OK' "$WORKDIR/check_flags.txt") runs: parser, validate_args and TransformerConfig OK ($(grep -c 'TransformerConfig built' "$WORKDIR/check_flags.txt") configs built)"
else
  grep -E "FAIL" "$WORKDIR/check_flags.txt" | tee -a "$REPORT"
  fail "a launch script that Megatron would refuse; see $WORKDIR/check_flags.txt"
fi
say "== ready"
