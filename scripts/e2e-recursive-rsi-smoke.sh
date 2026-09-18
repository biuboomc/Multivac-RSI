#!/usr/bin/env bash
# E2E smoke: one-layer recursive RSI via RecursiveSubject + HarnessExecutor stub.
# Box-local — no real rjob / GPU / mount / hold.
#
# Usage:
#   bash scripts/e2e-recursive-rsi-smoke.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
fi
exec "$PY" "${ROOT}/scripts/e2e_recursive_rsi_smoke.py" "$@"
