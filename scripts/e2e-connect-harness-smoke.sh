#!/usr/bin/env bash
# E2E smoke (mock/local only): Host + agent gate + workplace + connect CLI + cycles.
# No real rjob / sandboxctl / PJLab keys.
#
# Usage:
#   bash scripts/e2e-connect-harness-smoke.sh
#   RSI_E2E_BACKEND=mock-rjob bash scripts/e2e-connect-harness-smoke.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
fi
export RSI_E2E_BACKEND="${RSI_E2E_BACKEND:-local}"
exec "$PY" "${ROOT}/scripts/e2e_connect_harness_smoke.py" "$@"
