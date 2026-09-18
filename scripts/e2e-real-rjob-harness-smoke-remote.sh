#!/usr/bin/env bash
# Runs ON control-host after sync. Invoked by e2e-real-rjob-harness-smoke.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source /etc/profile.d/ssh-init.sh 2>/dev/null || true

HARNESS="${HARNESS:-codex}"
STEPS="${STEPS:-1}"
SMOKE_GPU="${RSI_SMOKE_GPU:-${SMOKE_GPU:-0}}"
OUT_REL="${RSI_SMOKE_OUT:-artifacts/real-rjob-harness-smoke}"
ENV_FILE="${ENV_FILE:-$HOME/newapi-harness.env}"
VENDOR_SRC="${RSI_VENDOR_SRC:-$HOME/rsi-platform-build/docker/agent-runner/vendor}"

# Prefer :full / vendor native CLIs (cached). Host npm @openai/codex lacks
# sandbox helper and fails: bwrap: execvp codex-linux-sandbox.
CACHE="${RSI_HARNESS_BIN_CACHE:-/tmp/rsi-harness-bin}"
mkdir -p "$ROOT/.tools" "$CACHE" "$CACHE/lib" "$CACHE/pi-home"

_extract_from_docker() {
  local cid="rsi-harness-extract-$$"
  sudo -n docker create --name "$cid" rsiplat-agent-runner:full >/dev/null 2>&1 || return 1
  for bin in bwrap codex opencode node; do
    sudo -n docker cp "$cid:/opt/harness/bin/$bin" "$CACHE/$bin" 2>/dev/null || true
  done
  sudo -n docker cp "$cid:/opt/harness/bin/codex-linux-sandbox" \
    "$CACHE/codex-linux-sandbox" 2>/dev/null || true
  # Pi tree + libatomic (wrapper rewritten below)
  sudo -n docker cp "$cid:/opt/harness/pi/." "$CACHE/pi-home/" 2>/dev/null || true
  sudo -n docker cp "$cid:/opt/harness/lib/." "$CACHE/lib/" 2>/dev/null || true
  sudo -n docker rm "$cid" >/dev/null 2>&1 || true
}

_extract_from_vendor() {
  [[ -d "$VENDOR_SRC/bin" ]] || return 1
  for bin in bwrap codex opencode node; do
    if [[ -x "$VENDOR_SRC/bin/$bin" ]]; then
      cp -f "$VENDOR_SRC/bin/$bin" "$CACHE/$bin"
    fi
  done
  if [[ -d "$VENDOR_SRC/pi" ]]; then
    rsync -a --delete "$VENDOR_SRC/pi/" "$CACHE/pi-home/"
  fi
  if [[ -d "$VENDOR_SRC/lib" ]]; then
    cp -a "$VENDOR_SRC/lib/." "$CACHE/lib/" 2>/dev/null || true
  fi
}

need_extract=0
for bin in bwrap codex; do
  if [[ ! -x "$CACHE/$bin" ]]; then need_extract=1; fi
done
# Also refresh opencode/node/pi when harness asks for them.
case "$HARNESS" in
  opencode)
    [[ -x "$CACHE/opencode" ]] || need_extract=1
    ;;
  pi)
    [[ -x "$CACHE/node" && -f "$CACHE/pi-home/dist/bundle/cli.js" ]] || need_extract=1
    ;;
esac

if [[ "$need_extract" == "1" ]]; then
  if ! _extract_from_vendor; then
    if command -v docker >/dev/null 2>&1; then
      _extract_from_docker || true
    fi
  fi
fi

# Host pi wrapper: image's /opt/harness/bin/pi hard-codes /opt/harness paths.
if [[ -f "$CACHE/pi-home/dist/bundle/cli.js" && -x "$CACHE/node" ]]; then
  cat > "$CACHE/pi" <<PIWRAP
#!/bin/sh
export LD_LIBRARY_PATH="$CACHE/lib:\${LD_LIBRARY_PATH:-}"
exec "$CACHE/node" "$CACHE/pi-home/dist/bundle/cli.js" "\$@"
PIWRAP
  chmod +x "$CACHE/pi"
fi

for bin in bwrap codex opencode node pi; do
  if [[ -e "$CACHE/$bin" ]]; then
    ln -sfn "$CACHE/$bin" "$ROOT/.tools/$bin"
  fi
done
# Native codex expects a sibling helper named codex-linux-sandbox (same binary).
if [[ -e "$CACHE/codex" ]]; then
  ln -sfn "$CACHE/codex" "$CACHE/codex-linux-sandbox"
  ln -sfn "$CACHE/codex-linux-sandbox" "$ROOT/.tools/codex-linux-sandbox"
fi
if [[ ! -e "$ROOT/.tools/bwrap" && -x /tmp/rsi-bwrap ]]; then
  cp -f /tmp/rsi-bwrap "$ROOT/.tools/bwrap" || true
fi
chmod +x "$ROOT/.tools"/* 2>/dev/null || true
export RSI_HARNESS_LIB="$CACHE/lib"
export LD_LIBRARY_PATH="$CACHE/lib:${LD_LIBRARY_PATH:-}"

python3 -m venv .venv
.venv/bin/pip -q install -U pip
.venv/bin/pip -q install -e .

# DSH: host is often py3.10 while vendor pydantic_core is cp312 — prefer online
# index (pjlab mirror) when harness=dsh so SDK imports on the control plane.
if [[ "$HARNESS" == "dsh" ]]; then
  if ! .venv/bin/python -c "import deepseek_harness" 2>/dev/null; then
    if [[ -d "$VENDOR_SRC/wheels" ]]; then
      .venv/bin/pip -q install --no-index --find-links="$VENDOR_SRC/wheels" \
        deepseek-harness-sdk deepseek-harness-runtime-bin 2>/dev/null || true
    fi
  fi
  if ! .venv/bin/python -c "import deepseek_harness" 2>/dev/null; then
    .venv/bin/pip -q install "deepseek-harness-sdk==0.1.5rc1" || true
  fi
fi

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

# ~/newapi-harness.env historically set DSH_PROVIDER=openai which is NOT a
# registered adapter — force deepseek-official + reuse OPENAI_* as DEEPSEEK_*.
if [[ "${DSH_PROVIDER:-}" == "openai" ]]; then
  echo "[remote] WARNING: DSH_PROVIDER=openai is invalid; overriding to deepseek-official"
  unset DSH_PROVIDER
fi
export DSH_PROVIDER="${DSH_PROVIDER:-deepseek-official}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  export DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-$OPENAI_BASE_URL}"
  export DSH_BASE_URL="${DSH_BASE_URL:-$OPENAI_BASE_URL}"
fi
if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:-$OPENAI_API_KEY}"
  export DSH_API_KEY="${DSH_API_KEY:-$OPENAI_API_KEY}"
fi
export DSH_MAX_TOKENS="${DSH_MAX_TOKENS:-8192}"
export DSH_MODEL="${DSH_MODEL:-${OPENAI_MODEL:-gemini-3.8-flash}}"

# OpenCode: bare model + provider → newapi/<model>
export RSI_OPENCODE_PROVIDER="${RSI_OPENCODE_PROVIDER:-newapi}"
export RSI_OPENCODE_MODEL="${RSI_OPENCODE_MODEL:-${OPENAI_MODEL:-gemini-3.8-flash}}"

# Pi NewAPI wiring
export RSI_PI_PROVIDER="${RSI_PI_PROVIDER:-openai}"
export RSI_PI_MODEL="${RSI_PI_MODEL:-${OPENAI_MODEL:-gemini-3.8-flash}}"
export RSI_PI_BASE_URL="${RSI_PI_BASE_URL:-${OPENAI_BASE_URL:-}}"

if [[ -n "${RSI_TURN_TIMEOUT_OVERRIDE:-}" ]]; then
  export RSI_TURN_TIMEOUT_S="$RSI_TURN_TIMEOUT_OVERRIDE"
else
  cur="${RSI_TURN_TIMEOUT_S:-0}"
  if [[ "$cur" -lt 1200 ]]; then
    export RSI_TURN_TIMEOUT_S=1200
  fi
fi

export RSI_HARNESS="$HARNESS"
export HARNESS="$HARNESS"
export STEPS="$STEPS"
export RSI_SMOKE_GPU="$SMOKE_GPU"
export RSI_CODEX_SANDBOX="${RSI_CODEX_SANDBOX:-workspace-write}"
export RSI_CODEX_NETWORK_ACCESS="${RSI_CODEX_NETWORK_ACCESS:-1}"
export PATH="$ROOT/.venv/bin:$ROOT/.tools:${PATH}"

echo "[remote] harness=$HARNESS gpu=$SMOKE_GPU out=$OUT_REL sandbox=$RSI_CODEX_SANDBOX net=$RSI_CODEX_NETWORK_ACCESS timeout=$RSI_TURN_TIMEOUT_S bwrap=$(command -v bwrap || echo missing) codex=$(command -v codex || echo missing) opencode=$(command -v opencode || echo missing) pi=$(command -v pi || echo missing) dsh_sdk=$(.venv/bin/python -c "import deepseek_harness; print('yes')" 2>/dev/null || echo no)"
mkdir -p "$OUT_REL"
set +e
.venv/bin/python scripts/e2e_real_rjob_harness_smoke.py --out "$OUT_REL" --gpu "$SMOKE_GPU"
RC=$?
set -e
exit "$RC"
