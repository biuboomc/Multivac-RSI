#!/usr/bin/env bash
# Sync to control-host and run non-stub × real rjob × ≥3 eval full-loop.
# Keys never leave control-host. Prefer invoke from Mac jump host.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${RSI_RJOB_REMOTE:-control-host}"
REMOTE_DIR="${RSI_RJOB_REMOTE_DIR:-/tmp/rsi-platform-nonstub-rjob-$$}"
SMOKE_GPU="${RSI_SMOKE_GPU:-${SMOKE_GPU:-0}}"
HARNESS="${RSI_HARNESS:-${HARNESS:-codex}}"
MULTI="${MULTI_IN_TURN:-3}"
OUT_LOCAL="${1:-$ROOT/artifacts/e2e-nonstub-rjob-full-loop-run}"
OUT_REMOTE="${RSI_SMOKE_OUT:-artifacts/e2e-nonstub-rjob-full-loop-run}"

echo "[sync] $ROOT -> $REMOTE:$REMOTE_DIR (gpu=$SMOKE_GPU harness=$HARNESS multi=$MULTI)"
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" "mkdir -p '$REMOTE_DIR'"
rsync -az --delete \
  --exclude '.venv' --exclude '.git' --exclude '.rsi' --exclude 'artifacts' --exclude '.pytest_cache' \
  --exclude '**/__pycache__' --exclude '*.pyc' --exclude 'runs' --exclude 'build' \
  --exclude '.tools' \
  "$ROOT/" "$REMOTE:$REMOTE_DIR/"

echo "[run] nonstub rjob full-loop on $REMOTE"
set +e
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" \
  env HARNESS="$HARNESS" RSI_HARNESS="$HARNESS" \
      RSI_SMOKE_GPU="$SMOKE_GPU" SMOKE_GPU="$SMOKE_GPU" \
      MULTI_IN_TURN="$MULTI" \
      RSI_SMOKE_OUT="$OUT_REMOTE" \
      RSI_TURN_TIMEOUT_S="${RSI_TURN_TIMEOUT_S:-1800}" \
      RSI_CODEX_SANDBOX="${RSI_CODEX_SANDBOX:-workspace-write}" \
      RSI_CODEX_NETWORK_ACCESS="${RSI_CODEX_NETWORK_ACCESS:-1}" \
      RSI_CODEX_COMPUTE_HINT="${RSI_CODEX_COMPUTE_HINT:-0}" \
      RSI_TIP="${RSI_TIP:-}" \
      bash "$REMOTE_DIR/scripts/e2e-nonstub-rjob-full-loop-remote.sh"
RC=$?
set -e

mkdir -p "$OUT_LOCAL"
rsync -az "$REMOTE:$REMOTE_DIR/$OUT_REMOTE/" "$OUT_LOCAL/" || true
echo "[done] evidence -> $OUT_LOCAL (remote rc=$RC)"
# Keep remote dir briefly for debug unless RSI_KEEP_REMOTE=1 cleanup skip
if [[ "${RSI_KEEP_REMOTE:-0}" != "1" ]]; then
  ssh -o BatchMode=yes "$REMOTE" "rm -rf '$REMOTE_DIR'" || true
fi
if [[ -f "$OUT_LOCAL/summary.json" ]]; then
  cat "$OUT_LOCAL/summary.json"
fi
exit "$RC"
