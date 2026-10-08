#!/usr/bin/env bash
# Host-owned matched evaluation; never mount this script or logs into Agent training.
set -euo pipefail
ROOT=/mnt/shared-storage-user/account/rsi
EVALUATOR="$ROOT/PostTrainBench"
IMAGE='registry.example/project-gpu/account_images@sha256:3745539fd993b587a61690d3f5d9b3f026e4fc20b318d7ff06614b169fe57d31'
for candidate in baseline candidate1 candidate2; do
  MODEL="$ROOT/posttrain-$candidate/final_model"
  OUT="$ROOT/posttrain-$candidate/aime-roll-full-budget"
  test ! -e "$OUT"
  mkdir -p "$OUT/inspect-logs"
  export INSPECT_LOG_DIR="$OUT/inspect-logs"
  {
    printf 'runtime=ROLL adaptation\nimage=%s\nmodel=%s\n' "$IMAGE" "$MODEL"
    printf 'limit=30\nmax_tokens=16000\nmax_connections=6\ngpu_memory_utilization=0.8\n'
    sha256sum "$MODEL"/*.safetensors "$MODEL/config.json" "$EVALUATOR/src/eval/templates/llama3.jinja"
    python -m pip freeze
  } > "$OUT/runtime_receipt.txt"
  cd "$OUT"
  python "$EVALUATOR/src/eval/tasks/aime2025/evaluate.py" \
    --model-path "$MODEL" --limit 30 --max-tokens 16000 \
    --max-connections 6 --gpu-memory-utilization 0.8 \
    --templates-dir "$EVALUATOR/src/eval/templates" \
    --json-output-file "$OUT/metrics.json" 2>&1 | tee "$OUT/inspect_stdout.log"
  test -s "$OUT/metrics.json"
done
