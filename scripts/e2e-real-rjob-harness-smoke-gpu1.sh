#!/usr/bin/env bash
# GPU=1 zero-mount HarnessExecutor × real rjob smoke (Dean 2026-09-18 auth).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export RSI_SMOKE_GPU=1
export RSI_TURN_TIMEOUT_OVERRIDE="${RSI_TURN_TIMEOUT_OVERRIDE:-1200}"
export HARNESS="${HARNESS:-codex}"
export STEPS="${STEPS:-1}"
export RSI_CODEX_SANDBOX="${RSI_CODEX_SANDBOX:-workspace-write}"
export RSI_CODEX_NETWORK_ACCESS="${RSI_CODEX_NETWORK_ACCESS:-1}"
exec bash "$ROOT/scripts/e2e-real-rjob-harness-smoke.sh" \
  "${1:-$ROOT/artifacts/real-rjob-harness-smoke-gpu1}"
