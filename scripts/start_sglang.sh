#!/usr/bin/env bash

set -euo pipefail

IMAGE="lmsysorg/sglang:v0.5.6.post2"
MODEL="Qwen/Qwen3-1.7B"

nvidia-smi

sudo docker pull "$IMAGE"

sudo docker run -d \
  --name sglang \
  --gpus all \
  --ipc=host \
  -p 127.0.0.1:30000:30000 \
  -v sglang_model_cache:/root/.cache/huggingface \
  "$IMAGE" \
  python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --host 0.0.0.0 \
  --port 30000 \
  --context-length 4096 \
  --mem-fraction-static 0.70 \
  --enable-metrics