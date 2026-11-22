#!/usr/bin/env bash
# Reproduce HEVAL/Host path for real RSIBench-Data task gpqa_004.
#
# BOUNDARY: Input = RSIBench-Data task entry (stem/gold/solve.sh+test.sh);
# execution + scoring = our platform HEVAL Host boundary (multivac_rsi.heval).
# This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner
# reimplementation. Official E2B is NOT required.
# See docs/RSIBENCH_TASK_REPRO.md.
#
# Proven path only: multivac_rsi.heval (Host) + local Harbor verifier contrast.
# Does NOT call E2B / Tinker / Harbor cloud / any paid API.
# Does NOT run stub_gpqa_mini. Does not invent sandbox model scores.
#
# Usage (from anywhere):
#   ./scripts/reproduce_gpqa004_heval_host.sh
# Optional env:
#   RSIBENCH_DATA=/path/to/RSIBench-Data   (default: /workspace/RSIBench-Data)
#   OUT_DIR=/path/to/replay-out            (default: artifacts/.../_replay)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RSIBENCH_DATA="${RSIBENCH_DATA:-/workspace/RSIBench-Data}"
TASK_REL="benchmarks/gpqa_diamond/datasets/seed23_random_100/gpqa_004"
TASK_DIR="${RSIBENCH_DATA}/${TASK_REL}"
EVIDENCE_DIR="${ROOT}/artifacts/rsibench-real-gpqa004-heval"
OUT_DIR="${OUT_DIR:-${EVIDENCE_DIR}/_replay}"

fail_prereq() {
  cat >&2 <<MSG
ERROR: prerequisites missing for gpqa_004 HEVAL/Host reproduce.

Need a checkout of RSIBench-Data with task gpqa_004:
  git clone --depth 1 https://github.com/evolvent-ai/RSIBench-Data /workspace/RSIBench-Data

Expected task tree:
  \${RSIBENCH_DATA}/${TASK_REL}/
    task.toml
    instruction.md
    solution/solve.sh
    tests/test.sh

Current RSIBENCH_DATA=${RSIBENCH_DATA}
MSG
  exit 1
}

if [[ ! -d "${RSIBENCH_DATA}" ]]; then
  echo "RSIBench-Data not found at: ${RSIBENCH_DATA}" >&2
  fail_prereq
fi
for f in task.toml instruction.md solution/solve.sh tests/test.sh; do
  if [[ ! -f "${TASK_DIR}/${f}" ]]; then
    echo "Missing task file: ${TASK_DIR}/${f}" >&2
    fail_prereq
  fi
done

PY="${PYTHON:-python3}"
if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
fi
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "${OUT_DIR}"

echo "==> HEVAL/Host reproduce: gpqa_004"
echo "    RSIBench-Data: ${RSIBENCH_DATA}"
echo "    task:          ${TASK_DIR}"
echo "    out:           ${OUT_DIR}"
echo "    NOTE: Host letter contrast only — no E2B/Tinker/model sandbox."

"${PY}" - "${ROOT}" "${RSIBENCH_DATA}" "${TASK_DIR}" "${EVIDENCE_DIR}" "${OUT_DIR}" <<'PY'
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from multivac_rsi.compute.lease import Requester
from multivac_rsi.heval import HevalAccessDenied, HevalService

ROOT, RSIBENCH_DATA, TASK_DIR_S, EVIDENCE_DIR_S, OUT_DIR_S = map(Path, sys.argv[1:6])
TASK_DIR = TASK_DIR_S
EVIDENCE = EVIDENCE_DIR_S
OUT = OUT_DIR_S
TZ = ZoneInfo("Asia/Shanghai")
TASK_ID = "gpqa_004"
GOLD_LETTER = "C"  # from solution/solve.sh + tests/test.sh expected=

instruction = (TASK_DIR / "instruction.md").read_text(encoding="utf-8")
solve = (TASK_DIR / "solution" / "solve.sh").read_text(encoding="utf-8")
test_sh = (TASK_DIR / "tests" / "test.sh").read_text(encoding="utf-8")

m_solve = re.search(r'echo\s+"([ABCD])"\s*>\s*/app/answer\.txt', solve)
m_test = re.search(r'expected="([ABCD])"', test_sh)
if not m_solve or not m_test:
    raise SystemExit("could not parse gold letter from solve.sh / test.sh")
if m_solve.group(1) != m_test.group(1):
    raise SystemExit(
        f"gold mismatch: solve.sh={m_solve.group(1)} test.sh={m_test.group(1)}"
    )
gold = m_solve.group(1)
if gold != GOLD_LETTER:
    raise SystemExit(f"unexpected gold {gold!r}; evidence kit assumes {GOLD_LETTER!r}")

# Optional: record RSIBench-Data rev when .git present
rev_lines = []
git_dir = RSIBENCH_DATA / ".git"
if git_dir.exists():
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(RSIBENCH_DATA), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        remote = subprocess.check_output(
            ["git", "-C", str(RSIBENCH_DATA), "remote", "-v"],
            text=True,
        ).strip()
        rev_lines = [rev, remote]
    except subprocess.CalledProcessError:
        rev_lines = ["(git rev-parse failed)"]
(OUT / "rsibench_data_rev.txt").write_text(
    "\n".join(rev_lines) + ("\n" if rev_lines else "(no .git)\n"),
    encoding="utf-8",
)

profile = {
    "schema_version": "0.1.0",
    "benchmark_key": "gpqa_diamond",
    "benchmark_id": "gpqa-diamond@1.0",
    "target_benchmark": "gpqa-diamond",
    "name": "GPQA Diamond",
    "display_name": "GPQA Diamond",
    "aliases": ["gpqa", "gpqa-diamond", "gpqa_diamond"],
    "task_family": "qa",
    "primary_metric": "gpqa_diamond_accuracy_gain",
    "harbor_dataset": "benchmarks/gpqa_diamond/datasets/seed23_random_100",
    "harbor_agent": "terminus-2",
    "official_eval": {
        "dataset_order": "seed23_random_100/gpqa_004",
        "n_tasks": 1,
        "n_concurrent": 1,
        "step_limit": 200,
        "description": (
            "ONE-TASK smoke: real RSIBench-Data Harbor task gpqa_004 "
            "from gpqa_diamond/datasets/seed23_random_100 (not stub_gpqa_mini)."
        ),
        "n_attempts": 1,
    },
    "locked_interfaces": {
        "agent_scaffold": "rsibench-data-gpqa-terminal-agent",
        "checker": (
            "Harbor GPQA Diamond exact answer-file verifier (letter A-D) "
            "+ multivac_rsi.heval exact-match projection"
        ),
        "max_steps": 200,
        "timeout_sec": 3600,
        "serving_protocol": "openai-compatible",
    },
    "items": [{"id": TASK_ID, "question": instruction, "answer": gold}],
    "source_task": {
        "dataset_path": "benchmarks/gpqa_diamond/datasets/seed23_random_100/gpqa_004",
        "task_id": TASK_ID,
        "benchmark": "gpqa-diamond@1.0",
        "rsibench_repo": "https://github.com/evolvent-ai/RSIBench-Data",
    },
}
profile_path = OUT / "profile_gpqa_004.json"
profile_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

run_dir = OUT / "run"
if run_dir.exists():
    shutil.rmtree(run_dir)
run_dir.mkdir(parents=True)

# Isolation: AGENT open must fail
agent_denied = False
try:
    HevalService.open(profile_path, run_dir / "agent-denied", requester=Requester.AGENT)
except HevalAccessDenied:
    agent_denied = True
assert agent_denied, "AGENT must be rejected at HevalService.open"

svc = HevalService.open(profile_path, run_dir, requester=Requester.HOST)
obs_ok = svc.run_observe("att-correct", answers={TASK_ID: gold})
sel = svc.final_submit("att-correct")
obs_bad = svc.run_observe("att-wrong", answers={TASK_ID: "A"})
agent_result = svc.agent_result(observe=obs_ok, selection=sel).to_dict()
task_view = svc.agent_task_view(expose_stems=True).to_dict()

assert float(obs_ok.aggregate) == 1.0, obs_ok
assert float(obs_bad.aggregate) == 0.0, obs_bad
assert all("answer" not in s for s in task_view.get("stems", [])), task_view.get("stems")

# Local Harbor verifier contrast (path-adapted test.sh; no Docker / E2B)
verifier_root = OUT / "harbor_local_verifier"
if verifier_root.exists():
    shutil.rmtree(verifier_root)
verifier_root.mkdir(parents=True)

def run_verifier(label: str, letter: str | None) -> dict:
    case = verifier_root / label
    app = case / "app"
    logs = case / "logs" / "verifier"
    app.mkdir(parents=True)
    logs.mkdir(parents=True)
    if letter is not None:
        (app / "answer.txt").write_text(letter + "\n", encoding="utf-8")
    # Adapt /app and /logs to this case dir (Host local only)
    adapted = test_sh.replace("/app", str(app)).replace("/logs", str(case / "logs"))
    script = case / "test_adapted.sh"
    script.write_text(adapted, encoding="utf-8")
    script.chmod(0o755)
    proc = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    reward_path = logs / "reward.txt"
    reward = reward_path.read_text(encoding="utf-8").strip() if reward_path.exists() else ""
    meta = {
        "label": label,
        "answer_letter": letter,
        "reward": reward,
        "exit_code": proc.returncode,
        "source_test": str(TASK_DIR / "tests" / "test.sh"),
    }
    (case / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (case / "verifier_stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (case / "verifier_stderr.txt").write_text(proc.stderr, encoding="utf-8")
    return meta

v_correct = run_verifier("correct", gold)
v_wrong = run_verifier("wrong", "A")
v_missing = run_verifier("missing", None)
assert v_correct["reward"] == "1", v_correct
assert v_wrong["reward"] == "0", v_wrong
assert v_missing["reward"] == "0", v_missing

# Key presence probe only (never print values)
keys = {
    k: ("SET" if os.environ.get(k) else "MISSING")
    for k in ("TINKER_API_KEY", "E2B_API_KEY", "HARBOR_API_KEY")
}

summary = {
    "schema": "multivac_rsi.eval_contract.smoke.v1",
    "replay": True,
    "boundary": (
        "BOUNDARY: Input = RSIBench-Data task entry (stem/gold/solve.sh+test.sh); "
        "execution + scoring = our platform HEVAL Host boundary (multivac_rsi.heval). "
        "This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner "
        "reimplementation. Official E2B is NOT required."
    ),
    "profile_id": "gpqa-diamond@1.0",
    "n_tasks": 1,
    "per_item": {TASK_ID: float(obs_ok.aggregate)},
    "aggregate": float(obs_ok.aggregate),
    "selected_attempt": "att-correct",
    "real_task": {
        "task_id": TASK_ID,
        "dataset_path": "benchmarks/gpqa_diamond/datasets/seed23_random_100/gpqa_004",
        "NOT": "stub_gpqa_mini synthetic",
    },
    "path_used": "multivac_rsi.heval (Host) — NOT Harbor/E2B runner",
    "observe_contrast": {
        "att-correct": {
            "answers": {TASK_ID: gold},
            "aggregate": float(obs_ok.aggregate),
            "per_item": dict(obs_ok.per_item),
        },
        "att-wrong": {
            "answers": {TASK_ID: "A"},
            "aggregate": float(obs_bad.aggregate),
            "per_item": dict(obs_bad.per_item),
        },
    },
    "harbor_local_verifier": {
        "correct": v_correct,
        "wrong": v_wrong,
        "missing": v_missing,
    },
    "isolation": {
        "module": "multivac_rsi.heval",
        "agent_open_denied": agent_denied,
        "agent_result": agent_result,
        "agent_task_view_stem_ids": [s.get("id") for s in task_view.get("stems", [])],
    },
    "keys_checked": keys,
    "NOT_proven": [
        "Harbor-on-E2B official one-task smoke (python -m backend.e2b_eval)",
        "Tinker-served model / terminus-2 sandbox reasoning",
        "Any paid API score",
    ],
    "started_at_local": datetime.now(TZ).strftime(
        "%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)"
    ),
    "artifact_dir": str(OUT),
    "reviewed_evidence_dir": str(EVIDENCE),
    "profile_path": str(profile_path),
}
(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
(OUT / "agent_result.json").write_text(
    json.dumps(agent_result, indent=2) + "\n", encoding="utf-8"
)
(OUT / "agent_task_view.json").write_text(
    json.dumps(task_view, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)

print("OK heval att-correct aggregate=", obs_ok.aggregate)
print("OK heval att-wrong aggregate=", obs_bad.aggregate)
print("OK harbor verifier rewards:", v_correct["reward"], v_wrong["reward"], v_missing["reward"])
print("keys:", keys)
print("wrote", OUT / "summary.json")
print("reviewed evidence (unchanged):", EVIDENCE)
PY

echo "==> done. See ${OUT_DIR}/summary.json and ${EVIDENCE_DIR}/REPRODUCE.md"
