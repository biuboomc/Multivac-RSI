#!/usr/bin/env bash
# Run FROM Mac (youngdeMac-mini): sync dirty platform code → control-host, run deploy INIT.
# Do NOT commit/push. Do NOT rjob delete. KEEP deploy running (--keep default).
#
# Extra flags (env or args after out dir):
#   RSI_PLATFORM_RSI_NAME / --platform-rsi-name  remount existing rsi-* dir
#   RSI_SKIP_COPY=1 / --skip-copy               reuse self/<gen>/ weights
#   RSI_READY_TIMEOUT / --ready-timeout         default 900
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${RSI_RJOB_REMOTE:-control-host}"
STAMP="$(date +%Y%m%d-%H%M%S)"
REMOTE_DIR="${RSI_RJOB_REMOTE_DIR:-/tmp/rsi-platform-deploy-init-$STAMP}"
OUT_LOCAL="${1:-$ROOT/artifacts/deploy-init-smoke-20260919}"
shift || true
OUT_REMOTE="artifacts/deploy-init-smoke-20260919"

PLATFORM_RSI_NAME="${RSI_PLATFORM_RSI_NAME:-rsi-20260919-033935-6eb296a6}"
SKIP_COPY="${RSI_SKIP_COPY:-1}"
READY_TIMEOUT="${RSI_READY_TIMEOUT:-900}"
EXTRA_ARGS=()
# Allow overriding via remaining CLI tokens
while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform-rsi-name)
      PLATFORM_RSI_NAME="$2"; shift 2 ;;
    --platform-rsi-name=*)
      PLATFORM_RSI_NAME="${1#*=}"; shift ;;
    --skip-copy)
      SKIP_COPY=1; shift ;;
    --no-skip-copy)
      SKIP_COPY=0; shift ;;
    --ready-timeout)
      READY_TIMEOUT="$2"; shift 2 ;;
    --ready-timeout=*)
      READY_TIMEOUT="${1#*=}"; shift ;;
    --keep|--no-keep)
      EXTRA_ARGS+=("$1"); shift ;;
    *)
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

SMOKE_FLAGS=(--out "$OUT_REMOTE" --keep --ready-timeout "$READY_TIMEOUT")
if [[ -n "$PLATFORM_RSI_NAME" ]]; then
  SMOKE_FLAGS+=(--platform-rsi-name "$PLATFORM_RSI_NAME")
fi
if [[ "$SKIP_COPY" == "1" || "$SKIP_COPY" == "true" || "$SKIP_COPY" == "yes" ]]; then
  SMOKE_FLAGS+=(--skip-copy)
fi
SMOKE_FLAGS+=("${EXTRA_ARGS[@]}")

echo "[prep] local evidence dir $OUT_LOCAL"
mkdir -p "$OUT_LOCAL"
{
  echo "driver_start=$(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "root=$ROOT"
  echo "remote=$REMOTE"
  echo "remote_dir=$REMOTE_DIR"
  echo "platform_rsi_name=$PLATFORM_RSI_NAME"
  echo "skip_copy=$SKIP_COPY"
  echo "ready_timeout=$READY_TIMEOUT"
  echo "smoke_flags=${SMOKE_FLAGS[*]}"
  hostname
  whoami
} | tee "$OUT_LOCAL/01-driver-start.txt"

echo "[preflight] remote rjob + protected jobs"
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" bash -s <<'REMOTE_PRE'
set -euo pipefail
source /etc/profile.d/ssh-init.sh 2>/dev/null || source /etc/profile 2>/dev/null || true
which rjob
rjob list 2>&1 | head -80 || true
echo '--- protected names must remain ---'
rjob list 2>&1 | grep -E 'rsi-ssh-probe|rsi-gate-client' || echo '(none matched in list head — ok if already finished or different page)'
REMOTE_PRE
ssh -o BatchMode=yes "$REMOTE" 'source /etc/profile.d/ssh-init.sh 2>/dev/null; rjob list 2>&1 | head -80' \
  | tee "$OUT_LOCAL/02-rjob-list-before.txt"

echo "[sync] $ROOT -> $REMOTE:$REMOTE_DIR (src+tests+scripts+pyproject; no .git/.venv/artifacts overwrite)"
ssh -o BatchMode=yes "$REMOTE" "mkdir -p '$REMOTE_DIR'"
if command -v rsync >/dev/null 2>&1; then
  rsync -az \
    --exclude '.venv' --exclude '.git' --exclude '.rsi' --exclude 'artifacts' \
    --exclude '.pytest_cache' --exclude '**/__pycache__' --exclude '*.pyc' \
    --exclude 'runs' --exclude 'build' --exclude '.tools' \
    "$ROOT/src" "$ROOT/tests" "$ROOT/scripts" "$ROOT/pyproject.toml" "$ROOT/README.md" \
    "$REMOTE:$REMOTE_DIR/"
  rsync -az "$ROOT/docs/ADAPTER_CONTRACT.md" "$ROOT/docs/TEST_SAFETY.md" \
    "$REMOTE:$REMOTE_DIR/docs/" 2>/dev/null || \
    ssh -o BatchMode=yes "$REMOTE" "mkdir -p '$REMOTE_DIR/docs'"
else
  tar -C "$ROOT" -czf - \
    --exclude='.venv' --exclude='.git' --exclude='artifacts' \
    --exclude='__pycache__' --exclude='.pytest_cache' \
    src tests scripts pyproject.toml README.md \
    | ssh -o BatchMode=yes "$REMOTE" "mkdir -p '$REMOTE_DIR' && tar -C '$REMOTE_DIR' -xzf -"
fi

# Serialize flags for remote (safe printf)
FLAGS_STR="$(printf '%q ' "${SMOKE_FLAGS[@]}")"

echo "[run] deploy init smoke on $REMOTE (KEEP job; remount/skip-copy as flagged)"
set +e
ssh -o BatchMode=yes -o ClearAllForwardings=yes "$REMOTE" bash -s <<REMOTE_RUN
set -euo pipefail
source /etc/profile.d/ssh-init.sh 2>/dev/null || true
cd '$REMOTE_DIR'
if [[ -d src/rsiplat ]]; then
  ROOT_R='$REMOTE_DIR'
elif [[ -d rsi-platform/src/rsiplat ]]; then
  ROOT_R='$REMOTE_DIR/rsi-platform'
else
  ROOT_R='$REMOTE_DIR'
fi
cd "\$ROOT_R"
export PYTHONPATH="\$ROOT_R/src:\${PYTHONPATH:-}"
echo "[remote] python3 scripts/e2e_deploy_init_smoke.py $FLAGS_STR"
# shellcheck disable=SC2086
python3 scripts/e2e_deploy_init_smoke.py $FLAGS_STR
REMOTE_RUN
RC=$?
set -e

mkdir -p "$OUT_LOCAL"
rsync -az "$REMOTE:$REMOTE_DIR/$OUT_REMOTE/" "$OUT_LOCAL/" 2>/dev/null || \
  scp -r "$REMOTE:$REMOTE_DIR/$OUT_REMOTE/." "$OUT_LOCAL/" 2>/dev/null || true

echo "[post] rjob list after (deploy should still be RUNNING if ok+keep)"
ssh -o BatchMode=yes "$REMOTE" 'source /etc/profile.d/ssh-init.sh 2>/dev/null; rjob list 2>&1 | head -80' \
  | tee "$OUT_LOCAL/03-rjob-list-after.txt"

echo "[done] evidence -> $OUT_LOCAL (remote rc=$RC)"
if [[ -f "$OUT_LOCAL/summary.json" ]]; then
  cat "$OUT_LOCAL/summary.json"
fi
exit "$RC"
