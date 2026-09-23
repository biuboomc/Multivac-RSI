#!/usr/bin/env bash
# Non-stub HarnessExecutor × same-session ≥3 eval full-loop.
# Default compute=local (LocalProcess + harbor fixture).
# For true rjob on control-host see scripts/e2e-nonstub-rjob-full-loop.sh.
# Prefer short --out path (AF_UNIX). Requires NewAPI env + opencode|codex on PATH.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/artifacts/e2e-nonstub-full-loop-run}"
shift || true
HARNESS="${RSI_HARNESS:-opencode}"
STEPS="${STEPS:-3}"
COMPUTE="${RSI_COMPUTE:-local}"
ENV_FILE="${ENV_FILE:-$HOME/newapi-harness.env}"
if [[ -f "$ENV_FILE" ]]; then set -a; # shellcheck disable=SC1090
  source "$ENV_FILE"; set +a; fi
export RSI_HARNESS="$HARNESS"
export RSI_OPENCODE_RESUME="${RSI_OPENCODE_RESUME:-1}"
export RSI_CODEX_COMPUTE_HINT="${RSI_CODEX_COMPUTE_HINT:-0}"
export RSI_CODEX_SANDBOX="${RSI_CODEX_SANDBOX:-workspace-write}"
export RSI_CODEX_NETWORK_ACCESS="${RSI_CODEX_NETWORK_ACCESS:-1}"
export RSI_TURN_TIMEOUT_S="${RSI_TURN_TIMEOUT_S:-600}"
export RSI_TIP="${RSI_TIP:-$(git -C "$ROOT" rev-parse HEAD)}"
export PYTHONPATH="${PYTHONPATH:-$ROOT/src}"
exec python3 "$ROOT/scripts/e2e_nonstub_full_loop.py" \
  --out "$OUT" --harness "$HARNESS" --steps "$STEPS" --compute "$COMPUTE" "$@"
