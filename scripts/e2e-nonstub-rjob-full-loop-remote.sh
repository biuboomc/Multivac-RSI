#!/usr/bin/env bash
# Runs ON control-host after sync. Non-stub × real rjob × ≥3 eval.submit_attempt.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source /etc/profile.d/ssh-init.sh 2>/dev/null || true

HARNESS="${RSI_HARNESS:-${HARNESS:-codex}}"
MULTI="${MULTI_IN_TURN:-3}"
SMOKE_GPU="${RSI_SMOKE_GPU:-${SMOKE_GPU:-0}}"
OUT_REL="${RSI_SMOKE_OUT:-artifacts/e2e-nonstub-rjob-full-loop-run}"
ENV_FILE="${ENV_FILE:-$HOME/newapi-harness.env}"
VENDOR_SRC="${RSI_VENDOR_SRC:-$HOME/rsi-platform-build/docker/agent-runner/vendor}"
CACHE="${RSI_HARNESS_BIN_CACHE:-/tmp/rsi-harness-bin}"

if [[ -f "$ENV_FILE" ]]; then set -a; # shellcheck disable=SC1090
  source "$ENV_FILE"; set +a; fi

mkdir -p "$CACHE" "$ROOT/.tools" "$CACHE/lib" "$CACHE/pi-home"

_extract_from_vendor() {
  [[ -d "$VENDOR_SRC/bin" ]] || return 1
  for bin in bwrap codex opencode node; do
    if [[ -x "$VENDOR_SRC/bin/$bin" ]]; then
      cp -f "$VENDOR_SRC/bin/$bin" "$CACHE/$bin"
    fi
  done
  if [[ -d "$VENDOR_SRC/lib" ]]; then
    cp -a "$VENDOR_SRC/lib/." "$CACHE/lib/" 2>/dev/null || true
  fi
}
_extract_from_docker() {
  local cid="rsi-harness-extract-$$"
  sudo -n docker create --name "$cid" rsiplat-agent-runner:full >/dev/null 2>&1 || return 1
  for bin in bwrap codex opencode node; do
    sudo -n docker cp "$cid:/opt/harness/bin/$bin" "$CACHE/$bin" 2>/dev/null || true
  done
  sudo -n docker cp "$cid:/opt/harness/bin/codex-linux-sandbox" \
    "$CACHE/codex-linux-sandbox" 2>/dev/null || true
  sudo -n docker cp "$cid:/opt/harness/lib/." "$CACHE/lib/" 2>/dev/null || true
  sudo -n docker rm "$cid" >/dev/null 2>&1 || true
}

if [[ ! -x "$CACHE/codex" ]]; then
  _extract_from_vendor || _extract_from_docker || true
fi

export PATH="$CACHE:/usr/local/bin:$PATH"
export RSI_HARNESS="$HARNESS"
export RSI_COMPUTE=rjob
export RSI_SMOKE_GPU="$SMOKE_GPU"
export MULTI_IN_TURN="$MULTI"
export RSI_CODEX_SANDBOX="${RSI_CODEX_SANDBOX:-workspace-write}"
export RSI_CODEX_NETWORK_ACCESS="${RSI_CODEX_NETWORK_ACCESS:-1}"
export RSI_CODEX_COMPUTE_HINT="${RSI_CODEX_COMPUTE_HINT:-0}"
export RSI_CODEX_RESUME="${RSI_CODEX_RESUME:-0}"
export RSI_TURN_TIMEOUT_S="${RSI_TURN_TIMEOUT_S:-1800}"
export RSI_TIP="${RSI_TIP:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${OPENAI_MODEL:-}" ]]; then
  export RSI_CODEX_MODEL="${RSI_CODEX_MODEL:-$OPENAI_MODEL}"
fi
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  export RSI_CODEX_BASE_URL="${RSI_CODEX_BASE_URL:-$OPENAI_BASE_URL}"
  export RSI_CODEX_PROVIDER="${RSI_CODEX_PROVIDER:-newapi}"
fi

OUT_ABS="$ROOT/$OUT_REL"
mkdir -p "$(dirname "$OUT_ABS")"
# Short Host run dir under $HOME (AF_UNIX + Codex CODEX_HOME).
RUN_DIR="${RSI_RUN_DIR:-$HOME/rsi-flnr-$$}"

echo "[remote] harness=$HARNESS compute=rjob gpu=$SMOKE_GPU multi=$MULTI out=$OUT_ABS run_dir=$RUN_DIR"
echo "[remote] tip=$RSI_TIP which_codex=$(command -v codex) which_rjob=$(command -v rjob)"

set +e
python3 "$ROOT/scripts/e2e_nonstub_full_loop.py" \
  --out "$OUT_ABS" \
  --harness "$HARNESS" \
  --steps 1 \
  --multi-in-turn "$MULTI" \
  --compute rjob \
  --gpu "$SMOKE_GPU" \
  --turn-timeout "$RSI_TURN_TIMEOUT_S" \
  --run-dir "$RUN_DIR" \
  --ready-timeout "${RSI_READY_TIMEOUT:-480}"
RC=$?
set -e

# Copy host_run crumbs that may live outside OUT (run_dir under $HOME).
if [[ -d "$RUN_DIR" ]]; then
  mkdir -p "$OUT_ABS/host_run_snapshot"
  for f in gate_audit.jsonl monitor_trajectory.jsonl; do
    [[ -f "$RUN_DIR/$f" ]] && cp -f "$RUN_DIR/$f" "$OUT_ABS/host_run_snapshot/" || true
  done
  if [[ -f "$RUN_DIR/workspace/.rsi/last_connect.json" ]]; then
    cp -f "$RUN_DIR/workspace/.rsi/last_connect.json" "$OUT_ABS/last_connect.json" || true
  fi
  # Scrub: never keep private keys in evidence
  find "$OUT_ABS" -type f \( -name 'id_*' -o -name '*.pem' \) -delete 2>/dev/null || true
fi

if [[ -f "$OUT_ABS/summary.json" ]]; then
  python3 -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1])),indent=2,ensure_ascii=False)[:4000])" "$OUT_ABS/summary.json"
fi
exit "$RC"
