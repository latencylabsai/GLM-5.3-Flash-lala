#!/usr/bin/env bash
set -euo pipefail
runtime=/opt/glm-lala-windows
mkdir -p "$runtime/cache"
exec docker run --rm --name glm-lala-windows --network host --ipc host --gpus all \
  --env HF_HUB_OFFLINE=1 --env VLLM_NO_USAGE_STATS=1 \
  --mount "type=bind,src=$runtime/model,dst=/model,readonly" \
  --mount "type=bind,src=$runtime/cache,dst=/root/.cache/vllm" \
  glm-lala-windows:v0.32.0 /model \
  --served-model-name glm-5.3-flash-lala --host 127.0.0.1 --port 8000 \
  --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 --kv-cache-memory-bytes 8589934592 \
  --kv-cache-dtype fp8 --dtype bfloat16 --enable-chunked-prefill \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}' \
  --kernel-config '{"enable_jit_warmup":false}' \
  --language-model-only --skip-mm-profiling --mm-processor-cache-gb 0 \
  --reasoning-parser glm47 --enable-auto-tool-choice --tool-call-parser glm47
