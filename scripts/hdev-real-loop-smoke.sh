#!/usr/bin/env bash
# Real observe/improve multi-round smoke for control-host.
# Stub first (2–3 cycles), then optional opencode if HARNESS=opencode.
#
# Usage:
#   bash /workspace/runs/hdev-real-loop-smoke.sh
#   STEPS=2 HARNESS=stub bash .../hdev-real-loop-smoke.sh
#   HARNESS=opencode ENV_FILE=~/newapi-harness.env bash .../hdev-real-loop-smoke.sh
#
# Never prints secrets. Do NOT start rjob/sandbox here — parent owns that.
set -euo pipefail
IMAGE="${IMAGE:-rsiplat-agent-runner:full}"
HARNESS="${HARNESS:-stub}"
STEPS="${STEPS:-3}"
ENV_FILE="${ENV_FILE:-$HOME/newapi-harness.env}"
WORKDIR_HOST="${WORKDIR_HOST:-$(mktemp -d /tmp/rsi-loop-XXXXXX)}"
PROMPT="${PROMPT:-Improve the workspace so .rsi/checks.json smoke check keeps passing.}"

mkdir -p "$WORKDIR_HOST"

DOCKER_ENV=(
  -e RSI_HARNESS="$HARNESS"
  -e RSI_DISABLE_PROXY="${RSI_DISABLE_PROXY:-1}"
  -e STEPS="$STEPS"
  -e RSI_PROMPT="$PROMPT"
)
if [[ "$HARNESS" != "stub" && -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
  export RSI_OPENCODE_MODEL="${RSI_OPENCODE_MODEL:-${OPENAI_MODEL:-gemini-3.8-flash}}"
  export RSI_OPENCODE_PROVIDER="${RSI_OPENCODE_PROVIDER:-newapi}"
  DOCKER_ENV+=(
    -e OPENAI_API_KEY -e OPENAI_BASE_URL -e OPENAI_MODEL
    -e RSI_OPENCODE_MODEL -e RSI_OPENCODE_PROVIDER
    -e RSI_CODEX_MODEL -e RSI_CODEX_BASE_URL
    -e DSH_MODEL -e DEEPSEEK_API_KEY -e DEEPSEEK_BASE_URL
    -e RSI_PI_MODEL -e RSI_PI_PROVIDER -e RSI_PI_BASE_URL
  )
fi

DRIVER=$(cat <<'PY'
import json, os, sys
from pathlib import Path

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.loop import InnerLoop
from rsiplat.runner import CYCLES_REL, KernelCycleImprover, read_cycles
from rsiplat.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)

steps = int(os.environ.get("STEPS", "3"))
harness = os.environ.get("RSI_HARNESS", "stub")
prompt = os.environ.get("RSI_PROMPT") or "smoke cycle"
# Mounted host dir is /workspace; Host puts agent workspace under run_dir/workspace.
run_dir = Path("/workspace/run")
run_dir.mkdir(parents=True, exist_ok=True)
spec = TaskSpec(
    task_id="real-loop-smoke",
    run_id="smoke-1",
    goal="multi-round observe/improve smoke",
    domain="smoke",
    feedback=FeedbackGranularity.AGGREGATE,
    compute_mode=ComputeMode.INTERACTIVE_WORKER,
    budget=BudgetSpec(wall_s=600, gpu_s=0, llm_tokens=50_000, lease_count=100, max_concurrent_leases=4),
    roles=dev_open_role_table(train_gpu=0),
    isolation_label="dev-open",
)
host = Host.create(spec, LocalProcessBackend(run_dir / "units"), run_dir)
ws = host.agent_context().workspace
rsi = ws / ".rsi"
rsi.mkdir(parents=True, exist_ok=True)
checks = rsi / "checks.json"
if not checks.exists():
    checks.write_text(
        '[{"name":"smoke","argv":["python","-c","print(\'ok\')"]}]',
        encoding="utf-8",
    )
improver = KernelCycleImprover(harness, initial_plan=prompt)
try:
    rep = InnerLoop(host, improver, max_steps=steps).run()
finally:
    improver.stop()
    host.close()
n = len(read_cycles(ws))
out = {
    "ok": rep.errors == 0 and rep.steps == steps and n == steps,
    "harness": harness,
    "steps": rep.steps,
    "stop_reason": rep.stop_reason,
    "errors": rep.errors,
    "cycles_jsonl_lines": n,
    "cycles_path": str(ws / CYCLES_REL),
    "last_ok": None if improver.last is None else getattr(improver.last.observation, "ok", None),
}
print(json.dumps(out, ensure_ascii=False))
sys.exit(0 if out["ok"] else 1)
PY
)

echo "===== real-loop smoke harness=$HARNESS steps=$STEPS workdir=$WORKDIR_HOST ====="
sudo docker run --rm \
  -v "$WORKDIR_HOST:/workspace" \
  -e PATH="/opt/harness/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  "${DOCKER_ENV[@]}" \
  --entrypoint python \
  "$IMAGE" -c "$DRIVER"
echo "===== cycles.jsonl (tail) ====="
CYCLES=$(find "$WORKDIR_HOST" -name cycles.jsonl 2>/dev/null | head -1 || true)
if [[ -n "$CYCLES" && -f "$CYCLES" ]]; then
  echo "path=$CYCLES"
  tail -n "$STEPS" "$CYCLES" | sed -E 's/(sk-[A-Za-z0-9_\-]+|[A-Za-z0-9_\-]{24,})/[REDACTED]/g'
else
  echo "(no cycles.jsonl yet — container may have failed before persist)"
fi
echo "SMOKE_OK harness=$HARNESS"
