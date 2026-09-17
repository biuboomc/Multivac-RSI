#!/usr/bin/env bash
# E2E smoke (Option A): harness session initiates lease/connect (not Host ConnectCli).
# No real rjob / sandboxctl / PJLab keys.
#
# Usage:
#   bash scripts/e2e-harness-gate-smoke.sh
#   RSI_E2E_BACKEND=mock-rjob bash scripts/e2e-harness-gate-smoke.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
fi
export RSI_E2E_BACKEND="${RSI_E2E_BACKEND:-local}"
exec "$PY" "${ROOT}/scripts/e2e_harness_gate_smoke.py" "$@"
