#!/usr/bin/env bash
set -euo pipefail

run_root=/mnt/shared-storage-user/account/rsi/runs/framework-trio-smoke-20261012-01
export USER=account
export HOME="$run_root"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$run_root/control/torch_cache"

/usr/bin/python3 -m lm_eval \
  --model hf \
  --model_args "pretrained=$run_root/outputs/train,dtype=float32" \
  --tasks tiny_arithmetic \
  --include_path "$run_root/control/eval_tasks" \
  --device cpu \
  --batch_size 1 \
  --limit 2 \
  --seed 23 \
  --output_path "$run_root/outputs/lm_eval" \
  2>&1 | tee "$run_root/control/lm_eval.log"
