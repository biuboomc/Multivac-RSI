#!/usr/bin/env bash
# Local stub smoke for RSIBench-Data eval/target contract (no network/GPU/secrets).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# Prefer repo venv when present
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  exec "$ROOT/.venv/bin/python" "$ROOT/scripts/e2e_rsibench_eval_contract_smoke.py" "$@"
fi
exec python3 "$ROOT/scripts/e2e_rsibench_eval_contract_smoke.py" "$@"
