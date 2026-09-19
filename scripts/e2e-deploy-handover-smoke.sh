#!/usr/bin/env bash
# Run FROM Mac (youngdeMac-mini): sync dirty platform → control-host, run gen2 handover.
# Do NOT rjob delete. Do NOT touch Sep18 probes. Do NOT stop gen1 until attach done.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${RSI_RJOB_REMOTE:-control-host}"
STAMP="$(date +%Y%m%d-%H%M%S)"
REMOTE_DIR="${RSI_RJOB_REMOTE_DIR:-/tmp/rsi-platform-deploy-handover-$STAMP}"
OUT_LOCAL="${1:-$ROOT/artifacts/deploy-handover-gen2-20260919}"
shift || true
OUT_REMOTE="artifacts/deploy-handover-gen2-20260919"

PLATFORM_RSI_NAME="${RSI_PLATFORM_RSI_NAME:-rsi-20260919-033935-6eb296a6}"
PREV_RJOB="${RSI_PREV_RJOB:-rsi-20260919-090343-0f1334-23866135}"
PREV_LEASE="${RSI_PREV_LEASE:-lease-b16399788ac4}"
READY_TIMEOUT="${RSI_READY_TIMEOUT:-900}"
SKIP_COPY="${RSI_SKIP_COPY:-0}"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform-rsi-name) PLATFORM_RSI_NAME="$2"; shift 2 ;;
    --platform-rsi-name=*) PLATFORM_RSI_NAME="${1#*=}"; shift ;;
    --prev-rjob-name) PREV_RJOB="$2"; shift 2 ;;
    --prev-rjob-name=*) PREV_RJOB="${1#*=}"; shift ;;
    --prev-lease-id) PREV_LEASE="$2"; shift 2 ;;
    --prev-lease-id=*) PREV_LEASE="${1#*=}"; shift ;;
    --skip-copy) SKIP_COPY=1; shift ;;
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    --ready-timeout=*) READY_TIMEOUT="${1#*=}"; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

SMOKE_FLAGS=(
  --out "$OUT_REMOTE"
  --keep-gen2
  --ready-timeout "$READY_TIMEOUT"
  --platform-rsi-name "$PLATFORM_RSI_NAME"
  --prev-rjob-name "$PREV_RJOB"
  --prev-lease-id "$PREV_LEASE"
)
if [[ "$SKIP_COPY" == "1" || "$SKIP_COPY" == "true" ]]; then
  SMOKE_FLAGS+=(--skip-copy)
fi
if ((${#EXTRA_ARGS[@]})); then
  SMOKE_FLAGS+=("${EXTRA_ARGS[@]}")
fi

mkdir -p "$OUT_LOCAL"
{
  echo "driver_start=$(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "root=$ROOT"
  echo "remote=$REMOTE"
  echo "remote_dir=$REMOTE_DIR"
  echo "smoke_flags=${SMOKE_FLAGS[*]}"
  hostname; whoami
} | tee "$OUT_LOCAL/00-driver-start.txt"

echo "[preflight] protected probes + gen1 must be Running"
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" bash -s <<REMOTE_PRE
set -euo pipefail
source /etc/profile.d/ssh-init.sh 2>/dev/null || true
which rjob
echo '--- list ---'
rjob list 2>&1 | head -100 || true
echo '--- protected ---'
rjob list 2>&1 | grep -E 'rsi-ssh-probe-20260918|rsi-gate-client-20260918' || echo '(grep miss)'
echo '--- gen1 ---'
rjob get '$PREV_RJOB' 2>&1 | head -40 || true
REMOTE_PRE
ssh -o BatchMode=yes "$REMOTE" 'source /etc/profile.d/ssh-init.sh 2>/dev/null; rjob list 2>&1 | head -100' \
  | tee "$OUT_LOCAL/01-rjob-list-before.txt"

echo "[sync] $ROOT -> $REMOTE:$REMOTE_DIR"
ssh -o BatchMode=yes "$REMOTE" "mkdir -p '$REMOTE_DIR/docs'"
if command -v rsync >/dev/null 2>&1; then
  rsync -az \
    --exclude '.venv' --exclude '.git' --exclude '.rsi' --exclude 'artifacts' \
    --exclude '.pytest_cache' --exclude '**/__pycache__' --exclude '*.pyc' \
    --exclude 'runs' --exclude 'build' --exclude '.tools' --exclude '*.bak' \
    "$ROOT/src" "$ROOT/tests" "$ROOT/scripts" "$ROOT/pyproject.toml" "$ROOT/README.md" \
    "$REMOTE:$REMOTE_DIR/"
  rsync -az "$ROOT/docs/ADAPTER_CONTRACT.md" "$ROOT/docs/TEST_SAFETY.md" \
    "$REMOTE:$REMOTE_DIR/docs/" 2>/dev/null || true
else
  tar -C "$ROOT" -czf - \
    --exclude='.venv' --exclude='.git' --exclude='artifacts' \
    --exclude='__pycache__' --exclude='.pytest_cache' --exclude='*.bak' \
    src tests scripts pyproject.toml README.md \
    | ssh -o BatchMode=yes "$REMOTE" "mkdir -p '$REMOTE_DIR' && tar -C '$REMOTE_DIR' -xzf -"
fi

FLAGS_STR="$(printf '%q ' "${SMOKE_FLAGS[@]}")"
echo "[run] handover smoke on $REMOTE"
set +e
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" bash -s <<REMOTE_RUN
set -euo pipefail
source /etc/profile.d/ssh-init.sh 2>/dev/null || true
cd '$REMOTE_DIR'
ROOT_R='$REMOTE_DIR'
cd "\$ROOT_R"
export PYTHONPATH="\$ROOT_R/src:\${PYTHONPATH:-}"
echo "[remote] python3 scripts/e2e_deploy_handover_smoke.py $FLAGS_STR"
# shellcheck disable=SC2086
python3 scripts/e2e_deploy_handover_smoke.py $FLAGS_STR
REMOTE_RUN
RC=$?
set -e

mkdir -p "$OUT_LOCAL"
rsync -az "$REMOTE:$REMOTE_DIR/$OUT_REMOTE/" "$OUT_LOCAL/" 2>/dev/null || \
  scp -r "$REMOTE:$REMOTE_DIR/$OUT_REMOTE/." "$OUT_LOCAL/" 2>/dev/null || true

echo "[post] rjob list after"
ssh -o BatchMode=yes "$REMOTE" 'source /etc/profile.d/ssh-init.sh 2>/dev/null; rjob list 2>&1 | head -100' \
  | tee "$OUT_LOCAL/99-rjob-list-after.txt"

echo "[done] evidence -> $OUT_LOCAL (remote rc=$RC)"
if [[ -f "$OUT_LOCAL/summary.json" ]]; then
  python3 -c "import json;print(json.dumps(json.load(open('$OUT_LOCAL/summary.json')),indent=2)[:5000])"
fi
exit "$RC"
