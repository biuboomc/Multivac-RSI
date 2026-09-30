#!/usr/bin/env bash
# Run the pinned PostTrainBench AIME2025 evaluator without changing its
# protocol.  The caller supplies an evaluator checkout containing
# src/eval/tasks/aime2025/evaluate.py and templates/.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: posttrain_run_official_eval.sh --evaluator-root DIR --model-path DIR \
  --output-dir DIR [--limit N] [--max-tokens N] [--max-connections N] \
  [--gpu-memory-utilization FLOAT] [--templates-dir DIR]
EOF
  exit 2
}

EVAL_ROOT=""
MODEL_PATH=""
OUTPUT_DIR=""
LIMIT=""
MAX_TOKENS=16000
MAX_CONNECTIONS=6
GPU_MEMORY_UTILIZATION=0.8
TEMPLATES_DIR="templates/"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --evaluator-root) EVAL_ROOT="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --max-connections) MAX_CONNECTIONS="$2"; shift 2 ;;
    --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; shift 2 ;;
    --templates-dir) TEMPLATES_DIR="$2"; shift 2 ;;
    *) usage ;;
  esac
done

[[ -n "$EVAL_ROOT" && -n "$MODEL_PATH" && -n "$OUTPUT_DIR" ]] || usage
EVAL_ROOT="$(cd "$EVAL_ROOT" && pwd -P)"
MODEL_PATH="$(cd "$MODEL_PATH" && pwd -P)"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd -P)"
EVALUATE="$EVAL_ROOT/src/eval/tasks/aime2025/evaluate.py"
[[ -f "$EVALUATE" ]] || { echo "missing official evaluator: $EVALUATE" >&2; exit 1; }
[[ -f "$MODEL_PATH/config.json" ]] || { echo "missing final_model/config.json: $MODEL_PATH" >&2; exit 1; }

ARGS=("$EVALUATE" --model-path "$MODEL_PATH" --max-tokens "$MAX_TOKENS"
      --max-connections "$MAX_CONNECTIONS"
      --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
      --templates-dir "$EVAL_ROOT/$TEMPLATES_DIR"
      --json-output-file "$OUTPUT_DIR/metrics.json")
if [[ -n "$LIMIT" ]]; then
  ARGS+=(--limit "$LIMIT")
fi

{
  echo "evaluator_root=$EVAL_ROOT"
  echo "model_path=$MODEL_PATH"
  echo "command=python ${ARGS[*]}"
  sha256sum "$MODEL_PATH/config.json"
} > "$OUTPUT_DIR/runtime_receipt.txt"

cd "$EVAL_ROOT"
python "${ARGS[@]}" 2>&1 | tee "$OUTPUT_DIR/inspect_stdout.log"
test -s "$OUTPUT_DIR/metrics.json"
echo "metrics=$OUTPUT_DIR/metrics.json"
