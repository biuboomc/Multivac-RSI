#!/usr/bin/env bash
set -euo pipefail

run_root=/mnt/shared-storage-user/account/rsi/runs/framework-trio-smoke-20261012-01
export LD_LIBRARY_PATH="/usr/local/nvidia/lib64:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"
export USER=account
export HOME="$run_root"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$run_root/control/torch_cache"
export VLLM_ENABLE_V1_MULTIPROCESSING=0

/usr/bin/python3 "$run_root/control/tiny_pilot_vllm.py" \
  "$run_root/outputs/train" \
  "$run_root/outputs/vllm_batch.json"
