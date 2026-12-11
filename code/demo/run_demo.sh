#!/usr/bin/env bash
# Start the demo on one GPU: vLLM with the measured settings (see README.md), then the front door (serve.py).
# Usage: bash demo/run_demo.sh [MODEL_DIR_OR_REPO] [serve.py options, e.g. --allow-origin https://example.org]
# Then open http://127.0.0.1:8188/ . Stop with Ctrl+C (vLLM is stopped too).
set -euo pipefail
MODEL="${1:-paboagye/mini-deepseek-v4-control-qwen2.5-math-1.5b}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VLLM_PORT="${VLLM_PORT:-8000}"
# On a GPU larger than 6 GB, drop --kv-cache-memory-bytes and let --gpu-memory-utilization size the KV cache.
vllm serve "$MODEL" --served-model-name control --host 127.0.0.1 --port "$VLLM_PORT" \
  --dtype bfloat16 --max-model-len 3584 --generation-config vllm --disable-uvicorn-access-log \
  --gpu-memory-utilization 0.92 --max-num-seqs 64 --kv-cache-memory-bytes 1500000000 &
VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$VLLM_PORT/health" >/dev/null; do
  kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited before it was ready" >&2; exit 1; }
  sleep 2
done
python "$HERE/serve.py" --backend "http://127.0.0.1:$VLLM_PORT" --served-name control --tokenizer "$MODEL" \
  --port 8188 "${@:2}"
