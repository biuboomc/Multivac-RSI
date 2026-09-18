#!/usr/bin/env bash
# Sync to control-host and run HarnessExecutor × real rjob smoke.
# Keys never leave control-host. Distinct from Host-CLI real-rjob-gate-smoke.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${RSI_RJOB_REMOTE:-control-host}"
REMOTE_DIR="${RSI_RJOB_REMOTE_DIR:-/tmp/rsi-platform-rjob-harness-smoke-$$}"
SMOKE_GPU="${RSI_SMOKE_GPU:-${SMOKE_GPU:-0}}"
HARNESS="${HARNESS:-codex}"
STEPS="${STEPS:-1}"
# Per-engine evidence dirs (codex keeps legacy names).
if [[ -n "${RSI_SMOKE_OUT_LOCAL:-}" ]]; then
  DEFAULT_OUT="$RSI_SMOKE_OUT_LOCAL"
  DEFAULT_REMOTE_OUT="${RSI_SMOKE_OUT:-artifacts/real-rjob-harness-smoke-$HARNESS}"
elif [[ "$HARNESS" == "codex" && "$SMOKE_GPU" == "1" ]]; then
  DEFAULT_OUT="$ROOT/artifacts/real-rjob-harness-smoke-gpu1"
  DEFAULT_REMOTE_OUT="artifacts/real-rjob-harness-smoke-gpu1"
elif [[ "$HARNESS" == "codex" ]]; then
  DEFAULT_OUT="$ROOT/artifacts/real-rjob-harness-smoke"
  DEFAULT_REMOTE_OUT="artifacts/real-rjob-harness-smoke"
else
  DEFAULT_OUT="$ROOT/artifacts/real-rjob-harness-smoke-$HARNESS"
  DEFAULT_REMOTE_OUT="artifacts/real-rjob-harness-smoke-$HARNESS"
fi
OUT_LOCAL="${1:-$DEFAULT_OUT}"

echo "[sync] $ROOT -> $REMOTE:$REMOTE_DIR (gpu=$SMOKE_GPU)"
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" "mkdir -p '$REMOTE_DIR'"
rsync -az --delete \
  --exclude '.venv' --exclude '.git' --exclude '.rsi' --exclude 'artifacts' --exclude '.pytest_cache' \
  --exclude '**/__pycache__' --exclude '*.pyc' --exclude 'runs' --exclude 'build' \
  --exclude '.tools' \
  "$ROOT/" "$REMOTE:$REMOTE_DIR/"

echo "[run] real rjob harness smoke on $REMOTE (harness=$HARNESS gpu=$SMOKE_GPU)"
set +e
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" \
  env HARNESS="$HARNESS" STEPS="$STEPS" \
      RSI_SMOKE_GPU="$SMOKE_GPU" \
      RSI_SMOKE_OUT="$DEFAULT_REMOTE_OUT" \
      RSI_TURN_TIMEOUT_OVERRIDE="${RSI_TURN_TIMEOUT_OVERRIDE:-}" \
      RSI_CODEX_SANDBOX="${RSI_CODEX_SANDBOX:-}" \
      RSI_CODEX_NETWORK_ACCESS="${RSI_CODEX_NETWORK_ACCESS:-}" \
      RSI_PROMPT="${RSI_PROMPT:-}" \
      bash "$REMOTE_DIR/scripts/e2e-real-rjob-harness-smoke-remote.sh"
RC=$?
set -e

mkdir -p "$OUT_LOCAL"
rsync -az "$REMOTE:$REMOTE_DIR/$DEFAULT_REMOTE_OUT/" "$OUT_LOCAL/" || true
echo "[done] evidence -> $OUT_LOCAL (remote rc=$RC)"
ssh -o BatchMode=yes "$REMOTE" "rm -rf '$REMOTE_DIR'" || true
if [[ -f "$OUT_LOCAL/summary.json" ]]; then
  cat "$OUT_LOCAL/summary.json"
fi
exit "$RC"
