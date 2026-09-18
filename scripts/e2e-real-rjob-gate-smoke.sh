#!/usr/bin/env bash
# Sync to control-host and run real rjob × AgentGate smoke. Keys never leave control-host.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${RSI_RJOB_REMOTE:-control-host}"
REMOTE_DIR="${RSI_RJOB_REMOTE_DIR:-/tmp/rsi-platform-rjob-smoke-$$}"
OUT_LOCAL="${1:-$ROOT/artifacts/real-rjob-gate-smoke}"

echo "[sync] $ROOT -> $REMOTE:$REMOTE_DIR"
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" "mkdir -p '$REMOTE_DIR'"
rsync -az --delete \
  --exclude '.venv' --exclude '.git' --exclude '.rsi' --exclude 'artifacts' --exclude '.pytest_cache' \
  --exclude '**/__pycache__' --exclude '*.pyc' \
  "$ROOT/" "$REMOTE:$REMOTE_DIR/"

echo "[run] real rjob gate smoke on $REMOTE"
set +e
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" bash -s <<REMOTE
set -euo pipefail
source /etc/profile.d/ssh-init.sh 2>/dev/null || true
cd '$REMOTE_DIR'
python3 -m venv .venv
.venv/bin/pip -q install -U pip
.venv/bin/pip -q install -e .
mkdir -p artifacts/real-rjob-gate-smoke
.venv/bin/python scripts/e2e_real_rjob_gate_smoke.py --out artifacts/real-rjob-gate-smoke
REMOTE
RC=$?
set -e

mkdir -p "$OUT_LOCAL"
rsync -az "$REMOTE:$REMOTE_DIR/artifacts/real-rjob-gate-smoke/" "$OUT_LOCAL/" || true
echo "[done] evidence -> $OUT_LOCAL (remote rc=$RC)"
ssh -o BatchMode=yes "$REMOTE" "rm -rf '$REMOTE_DIR'" || true
if [[ -f "$OUT_LOCAL/summary.json" ]]; then
  cat "$OUT_LOCAL/summary.json"
fi
exit "$RC"
