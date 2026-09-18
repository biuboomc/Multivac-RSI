#!/usr/bin/env bash
# Option A non-stub smoke for control-host :full (Docker isolation of harness binaries).
# Host path inside container uses LocalProcessBackend + AgentGate.
# Default harness is codex (needs bwrap in :full + nested-userns docker caps).
# Usage:
#   bash scripts/e2e-option-a-nonstub-smoke.sh
#   HARNESS=codex STEPS=2 bash scripts/e2e-option-a-nonstub-smoke.sh
#   HARNESS=opencode STEPS=2 bash scripts/e2e-option-a-nonstub-smoke.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-rsiplat-agent-runner:full}"
HARNESS="${HARNESS:-codex}"
STEPS="${STEPS:-1}"
ENV_FILE="${ENV_FILE:-$HOME/newapi-harness.env}"
WORKDIR_HOST="${WORKDIR_HOST:-$(mktemp -d /tmp/rsi-oa-XXXXXX)}"
SRC_HOST="${SRC_HOST:-$ROOT/src}"
SCRIPT_HOST="${SCRIPT_HOST:-$ROOT/scripts/e2e_option_a_nonstub_smoke.py}"
mkdir -p "$WORKDIR_HOST/run" "$WORKDIR_HOST/artifacts"
# container user in :full may be non-root
chmod -R a+rwX "$WORKDIR_HOST"

DOCKER_ENV=(
  -e RSI_HARNESS="$HARNESS"
  -e STEPS="$STEPS"
  -e PYTHONPATH=/opt/rsiplat-src
  -e RSI_RUN_DIR=/workspace/run
  -e RSI_ARTIFACTS=/workspace/artifacts
)
# Optional override prompt for compute-flow forcing
if [[ -n "${RSI_PROMPT:-}" ]]; then
  DOCKER_ENV+=( -e RSI_PROMPT )
fi
# Product default: unset connect-cli scaffold
DOCKER_ENV+=( -e RSI_EXECUTE_MODE= )
DOCKER_ENV+=( -e RSI_CODEX_SANDBOX )

if [[ "$HARNESS" != "stub" && -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
  export RSI_OPENCODE_MODEL="${RSI_OPENCODE_MODEL:-${OPENAI_MODEL:-gemini-3.8-flash}}"
  export RSI_OPENCODE_PROVIDER="${RSI_OPENCODE_PROVIDER:-newapi}"
  DOCKER_ENV+=(
    -e OPENAI_API_KEY -e OPENAI_BASE_URL -e OPENAI_MODEL -e OPENAI_API_BASE
    -e RSI_OPENCODE_MODEL -e RSI_OPENCODE_PROVIDER
    -e RSI_CODEX_MODEL -e RSI_CODEX_BASE_URL
    -e DSH_MODEL -e DSH_PROVIDER -e DEEPSEEK_API_KEY -e DEEPSEEK_BASE_URL
    -e RSI_TURN_TIMEOUT_S -e NEWAPI_URL -e NEWAPI_KEY -e NEWAPI_MODEL
    -e ANTHROPIC_API_KEY -e ANTHROPIC_BASE_URL
  )
fi

# newapi-harness.env may pin RSI_TURN_TIMEOUT_S=180; codex sandbox turns need more.
if [[ -n "${RSI_TURN_TIMEOUT_OVERRIDE:-}" ]]; then
  export RSI_TURN_TIMEOUT_S="$RSI_TURN_TIMEOUT_OVERRIDE"
elif [[ "$HARNESS" == "codex" ]]; then
  cur="${RSI_TURN_TIMEOUT_S:-0}"
  if [[ "$cur" -lt 720 ]]; then
    export RSI_TURN_TIMEOUT_S=720
  fi
fi

# Prefer workspace-write + network_access (UDS connect). danger-full-access
# only when caller sets RSI_CODEX_SANDBOX explicitly.
if [[ "$HARNESS" == "codex" && -z "${RSI_CODEX_SANDBOX:-}" ]]; then
  export RSI_CODEX_SANDBOX=workspace-write
fi
if [[ "$HARNESS" == "codex" && -z "${RSI_CODEX_NETWORK_ACCESS:-}" ]]; then
  export RSI_CODEX_NETWORK_ACCESS=1
fi
DOCKER_ENV+=( -e RSI_CODEX_NETWORK_ACCESS )

# Codex workspace-write sandbox uses bwrap; nested userns needs SYS_ADMIN +
# seccomp=unconfined on this control-host kernel (plain docker run fails pivot_root).
DOCKER_CAPS=()
if [[ "$HARNESS" == "codex" || "${RSI_DOCKER_BWRAP_CAPS:-0}" == "1" ]]; then
  DOCKER_CAPS+=(--cap-add=SYS_ADMIN --security-opt seccomp=unconfined)
fi

echo "===== option-a nonstub harness=$HARNESS steps=$STEPS workdir=$WORKDIR_HOST ====="
set +e
sudo -n docker run --rm \
  "${DOCKER_CAPS[@]}" \
  -v "$WORKDIR_HOST:/workspace" \
  -v "$SRC_HOST:/opt/rsiplat-src:ro" \
  -v "$SCRIPT_HOST:/opt/smoke.py:ro" \
  -e PATH="/opt/harness/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  "${DOCKER_ENV[@]}" \
  -e RSI_TURN_TIMEOUT_S="${RSI_TURN_TIMEOUT_S:-720}" \
  --entrypoint python \
  "$IMAGE" /opt/smoke.py
ec=$?
set -e
echo "===== artifacts (redacted cycles tail) ====="
if [[ -f "$WORKDIR_HOST/artifacts/summary.json" ]]; then
  cat "$WORKDIR_HOST/artifacts/summary.json"
fi
if [[ -f "$WORKDIR_HOST/artifacts/last_connect.json" ]]; then
  echo "----- last_connect.json -----"
  cat "$WORKDIR_HOST/artifacts/last_connect.json"
fi
if [[ -f "$WORKDIR_HOST/artifacts/gate_audit.jsonl" ]]; then
  echo "----- gate_audit.jsonl -----"
  cat "$WORKDIR_HOST/artifacts/gate_audit.jsonl"
fi
if [[ -f "$WORKDIR_HOST/artifacts/cycles.jsonl" ]]; then
  tail -n "$STEPS" "$WORKDIR_HOST/artifacts/cycles.jsonl" \
    | sed -E 's/(sk-[A-Za-z0-9_\-]+|[A-Za-z0-9_\-]{24,})/[REDACTED]/g'
fi
# Persist workdir path for callers (no secrets)
echo "WORKDIR_HOST=$WORKDIR_HOST"
exit "$ec"
