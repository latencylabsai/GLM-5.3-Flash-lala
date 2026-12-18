#!/usr/bin/env bash
set -euo pipefail
runtime="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$runtime/cache"

mounts=()
if [[ ${LALA_MTP:-1} == 0 ]]; then
  decode_args=(
    --kv-cache-memory-bytes 8589934592
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}'
  )
else
  mounts=(
    --mount "type=bind,src=$runtime/mtp/quantization_config.json,dst=/model/quantization_config.json,readonly"
    --mount "type=bind,src=$runtime/mtp/mtp.py,dst=/usr/local/lib/python3.12/dist-packages/vllm/models/glm5next/common/mtp.py,readonly"
  )
  decode_args=(
    --kv-cache-memory-bytes 6442450944
    --enforce-eager --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
    --prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint
  )
fi

exec docker run --rm --name glm-lala-windows --network host --ipc host --gpus all \
  --env HF_HUB_OFFLINE=1 --env VLLM_NO_USAGE_STATS=1 \
  --mount "type=bind,src=$runtime/model,dst=/model,readonly" \
  --mount "type=bind,src=$runtime/cache,dst=/root/.cache/vllm" \
  "${mounts[@]}" \
  glm-lala-windows:v0.32.0 /model \
  --served-model-name glm-5.3-flash-lala --host 127.0.0.1 --port 8000 \
  --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 --kv-cache-dtype fp8 --dtype bfloat16 --enable-chunked-prefill \
  "${decode_args[@]}" \
  --kernel-config '{"enable_jit_warmup":false}' \
  --language-model-only --skip-mm-profiling --mm-processor-cache-gb 0 \
  --reasoning-parser glm47 --enable-auto-tool-choice --tool-call-parser glm47
