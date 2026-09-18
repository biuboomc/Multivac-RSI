#!/usr/bin/env bash
# E2E smoke: harness self-mod on HarnessExecutor (same session / workspace).
# Box-local stub + CliHarnessGlue surface — no real rjob / GPU.
#
# Usage:
#   bash scripts/e2e-harness-self-mod-smoke.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
fi
exec "$PY" "${ROOT}/scripts/e2e_harness_self_mod_smoke.py" "$@"
