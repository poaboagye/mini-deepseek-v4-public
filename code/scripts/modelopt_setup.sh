#!/usr/bin/env bash
# modelopt_setup.sh: NVIDIA Model Optimizer at the version our QAT and distillation were read against (spec section
# 4.4), run by pod_setup.sh (step 4b) on both pods, so every run uses the same environment.
#
# The image already ships an older ModelOpt (NGC pytorch:26.08: 0.45), and with nvidia-modelopt installed,
# pretrain_gpt.py, train_rl.py and model_provider.py import it; Megatron's own CI runs that way. This replaces it
# with 0.48.0. The image's torch, Transformer Engine, flash-attn, triton, numpy, transformers, tokenizers and nvidia-*
# libraries are held at their installed versions by a pip constraint file (pip fails rather than change them); every
# other version change is printed. Then the Megatron plugin is imported explicitly: ModelOpt only warns when a
# plugin fails to import, and the quantizers would silently not be inserted.
#
#   MEGATRON_PATH=/workspace/Megatron-LM WORKDIR=/workspace bash code/scripts/modelopt_setup.sh
set -euo pipefail
: "${MEGATRON_PATH:?source env.sh first}"
WORKDIR=${WORKDIR:-/workspace}
MODELOPT_VERSION=0.48.0  # the newest stable release at least two weeks old on 2026-11-25 (released 2026-11-02)

before="$WORKDIR/pip_list_before_modelopt.txt"
after="$WORKDIR/pip_list_after_modelopt.txt"
constraints="$WORKDIR/constraints_modelopt.txt"
python -m pip list --format=freeze > "$before"
grep -i -E '^(torch|torchvision|torchaudio|triton|pytorch-triton[^=]*|transformer[-_]engine[^=]*|flash[-_]attn[^=]*|numpy|transformers|tokenizers|nvidia-[^=]*)==' \
    "$before" | grep -i -v '^nvidia-modelopt' > "$constraints"
echo "holding $(wc -l < "$constraints") packages at their installed versions ($constraints)"
grep -i '^nvidia-modelopt' "$before" && echo "(the image already had ModelOpt: the earlier runs imported it)" || true

python -m pip install -q -c "$constraints" "nvidia-modelopt==$MODELOPT_VERSION"
python -m pip list --format=freeze > "$after"
echo "== packages added or changed"
diff "$before" "$after" | grep '^[<>]' || echo "(none)"

PYTHONPATH="$MEGATRON_PATH${PYTHONPATH:+:$PYTHONPATH}" python - <<'EOF'
import modelopt
import modelopt.torch.distill.plugins.megatron  # noqa: F401  (the distillation loss for Megatron)
import modelopt.torch.quantization.plugins.megatron  # noqa: F401  (the quantized Megatron linears and experts)
print("nvidia-modelopt", modelopt.__version__, "with its Megatron plugins")
EOF
