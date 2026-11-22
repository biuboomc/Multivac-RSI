#!/usr/bin/env bash
# Reproduce HEVAL/Host path for real RSIBench-Data task gpqa_001.
#
# BOUNDARY: Input = RSIBench-Data task entry (stem/gold/solve.sh+test.sh);
# execution + scoring = our platform HEVAL Host boundary (multivac_rsi.heval).
# This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner
# reimplementation. Official E2B is NOT required.
# Same path as gpqa_004 — see docs/RSIBENCH_TASK_REPRO.md.
#
# Proven path only: multivac_rsi.heval (Host) + local Harbor verifier contrast.
# Does NOT call E2B / Tinker / Harbor cloud / any paid API.
# Does NOT run stub_gpqa_mini. Does not invent sandbox model scores.
#
# Usage (from anywhere):
#   ./scripts/reproduce_gpqa001_heval_host.sh
# Optional env:
#   RSIBENCH_DATA=/path/to/RSIBench-Data   (default: /workspace/RSIBench-Data)
#   OUT_DIR=/path/to/out                   (default: artifacts/rsibench-real-gpqa001-heval)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RSIBENCH_DATA="${RSIBENCH_DATA:-/workspace/RSIBench-Data}"
TASK_REL="benchmarks/gpqa_diamond/datasets/seed23_random_100/gpqa_001"
TASK_DIR="${RSIBENCH_DATA}/${TASK_REL}"
EVIDENCE_DIR="${ROOT}/artifacts/rsibench-real-gpqa001-heval"
OUT_DIR="${OUT_DIR:-${EVIDENCE_DIR}}"

fail_prereq() {
  cat >&2 <<MSG
ERROR: prerequisites missing for gpqa_001 HEVAL/Host reproduce.

Need a checkout of RSIBench-Data with task gpqa_001:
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

echo "==> HEVAL/Host reproduce: gpqa_001"
echo "    BOUNDARY: task-contract repro via multivac_rsi.heval Host (NOT E2B/Tinker runner)"
echo "    RSIBench-Data: ${RSIBENCH_DATA}"
echo "    task:          ${TASK_DIR}"
echo "    out:           ${OUT_DIR}"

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
TASK_ID = "gpqa_001"
TASK_REL = "benchmarks/gpqa_diamond/datasets/seed23_random_100/gpqa_001"
GOLD_LETTER = "D"  # from solution/solve.sh + tests/test.sh expected=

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

# Wrong contrast letter: any A-D != gold
wrong_letter = next(x for x in "ABCD" if x != gold)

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

# Copy task contract into evidence
tc = OUT / "task_contract"
if tc.exists():
    shutil.rmtree(tc)
tc.mkdir(parents=True)
shutil.copy2(TASK_DIR / "task.toml", tc / "task.toml")
shutil.copy2(TASK_DIR / "instruction.md", tc / "instruction.md")
shutil.copy2(TASK_DIR / "solution" / "solve.sh", tc / "solve.sh")
shutil.copy2(TASK_DIR / "tests" / "test.sh", tc / "test.sh")
env_dir = TASK_DIR / "environment"
if env_dir.is_dir():
    # optional: only Dockerfile if present
    df = env_dir / "Dockerfile"
    if df.is_file():
        shutil.copy2(df, tc / "Dockerfile")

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
        "dataset_order": "seed23_random_100/gpqa_001",
        "n_tasks": 1,
        "n_concurrent": 1,
        "step_limit": 200,
        "description": (
            "ONE-TASK smoke: real RSIBench-Data Harbor task gpqa_001 "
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
        "dataset_path": TASK_REL,
        "task_id": TASK_ID,
        "benchmark": "gpqa-diamond@1.0",
        "rsibench_repo": "https://github.com/evolvent-ai/RSIBench-Data",
    },
}
profile_path = OUT / "profile_gpqa_001.json"
profile_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

run_dir = OUT / "_stage" / "run"
if run_dir.exists():
    shutil.rmtree(run_dir)
run_dir.mkdir(parents=True)

agent_denied = False
try:
    HevalService.open(profile_path, run_dir / "agent-denied", requester=Requester.AGENT)
except HevalAccessDenied:
    agent_denied = True
assert agent_denied, "AGENT must be rejected at HevalService.open"

svc = HevalService.open(profile_path, run_dir, requester=Requester.HOST)
obs_ok = svc.run_observe("att-correct", answers={TASK_ID: gold})
sel = svc.final_submit("att-correct")
obs_bad = svc.run_observe("att-wrong", answers={TASK_ID: wrong_letter})
agent_result = svc.agent_result(observe=obs_ok, selection=sel).to_dict()
task_view = svc.agent_task_view(expose_stems=True).to_dict()

assert float(obs_ok.aggregate) == 1.0, obs_ok
assert float(obs_bad.aggregate) == 0.0, obs_bad
assert all("answer" not in s for s in task_view.get("stems", [])), task_view.get("stems")

# Copy trajectory from correct attempt to OUT root
traj_src = Path(obs_ok.trajectory_path)
if traj_src.is_file():
    shutil.copy2(traj_src, OUT / "trajectory.json")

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
v_wrong = run_verifier("wrong", wrong_letter)
v_missing = run_verifier("missing", None)
assert v_correct["reward"] == "1", v_correct
assert v_wrong["reward"] == "0", v_wrong
assert v_missing["reward"] == "0", v_missing

keys = {
    k: ("SET" if os.environ.get(k) else "MISSING")
    for k in ("TINKER_API_KEY", "E2B_API_KEY", "HARBOR_API_KEY")
}

started = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)")
boundary = (
    "BOUNDARY: Input = RSIBench-Data task entry (stem/gold/solve.sh+test.sh); "
    "execution + scoring = our platform HEVAL Host boundary (multivac_rsi.heval). "
    "This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner "
    "reimplementation. Official E2B is NOT required."
)

summary = {
    "schema": "multivac_rsi.eval_contract.smoke.v1",
    "boundary": boundary,
    "BOUNDARY": (
        "heval ⊥ agent main path; Host-only observe/score; "
        "task-contract repro (not E2B runner); local Host letter contrast"
    ),
    "profile_id": "gpqa-diamond@1.0",
    "benchmark_key": "gpqa_diamond",
    "target_benchmark": "gpqa-diamond",
    "primary_metric": "gpqa_diamond_accuracy_gain",
    "n_tasks": 1,
    "per_item": {TASK_ID: float(obs_ok.aggregate)},
    "aggregate": float(obs_ok.aggregate),
    "selected_attempt": "att-correct",
    "trajectory": str(OUT / "trajectory.json"),
    "target": {
        "id": "gpqa-diamond",
        "kind": "eval_task",
        "mutable": False,
        "operations": ["observe", "score", "final_submit"],
    },
    "official_eval": profile["official_eval"],
    "locked_interfaces": profile["locked_interfaces"],
    "source_profile": str(profile_path),
    "started_at_local": started,
    "artifact_dir": str(OUT),
    "profile_path": str(profile_path),
    "real_task": {
        "task_id": TASK_ID,
        "dataset_path": TASK_REL,
        "benchmark_id": "gpqa-diamond@1.0",
        "repo": "https://github.com/evolvent-ai/RSIBench-Data",
        "NOT": "stub_gpqa_mini synthetic",
    },
    "path_used": "multivac_rsi.heval (Host) — NOT Harbor/E2B runner",
    "same_heval_path_as": "artifacts/rsibench-real-gpqa004-heval",
    "keys_checked": keys,
    "observe_contrast": {
        "att-correct": {
            "answers": {TASK_ID: gold},
            "aggregate": float(obs_ok.aggregate),
            "per_item": dict(obs_ok.per_item),
        },
        "att-wrong": {
            "answers": {TASK_ID: wrong_letter},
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
        "boundary": boundary,
    },
    "NOT_proven": [
        "Harbor-on-E2B official one-task smoke (python -m backend.e2b_eval)",
        "Tinker-served model / terminus-2 sandbox reasoning",
        "Any paid API score",
    ],
    "reviewed_evidence_dir": str(EVIDENCE),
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

commands = f"""# Commands / reproduction (Asia/Shanghai)

BOUNDARY: Input = RSIBench-Data task entry; execution+scoring = multivac_rsi.heval Host.
Task-contract reproduction — NOT upstream E2B/Tinker runner. Official E2B NOT required.

1. git clone --depth 1 https://github.com/evolvent-ai/RSIBench-Data /workspace/RSIBench-Data
2. Inspect: {TASK_REL}/{{task.toml,instruction.md,solution/solve.sh,tests/test.sh}}
3. Built profile: artifacts/rsibench-real-gpqa001-heval/profile_gpqa_001.json (items=[{{id:gpqa_001}}])
4. python3: HevalService.open(profile, requester=HOST) → run_observe(att-correct, answers={{gpqa_001:{gold}}}) → final_submit
5. Contrast: run_observe(att-wrong, answers={{gpqa_001:{wrong_letter}}})
6. Local Harbor verifier: adapted tests/test.sh with /app/answer.txt → reward.txt
7. Key probe (presence only): TINKER/E2B/HARBOR = {keys}
8. Official runner NOT run / NOT required: python3 -m backend.e2b_eval --n-tasks 1

Scores (real, not fabricated):
- HEVAL att-correct aggregate=1.0 (answer {gold} == gold {gold})
- HEVAL att-wrong aggregate=0.0 (answer {wrong_letter} != gold {gold})
- Harbor local verifier correct reward=1; wrong=0; missing=0

Same HEVAL path as: artifacts/rsibench-real-gpqa004-heval
Started: {started}
"""
(OUT / "commands_run.txt").write_text(commands, encoding="utf-8")

status = f"""# STATUS — real RSIBench gpqa_001 HEVAL/Host task-contract repro

Time: {started}

## BOUNDARY

**BOUNDARY: Input = RSIBench-Data task entry (stem/gold/solve.sh+test.sh); execution + scoring = our platform HEVAL Host boundary (`multivac_rsi.heval`). This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner reimplementation. Official E2B is NOT required.**

## Conclusion
- **Done**: same HEVAL/Host path as `gpqa_004`, on real RSIBench-Data task `gpqa_001` (not stub_gpqa_mini).
- **Out of scope / not run**: official Harbor-on-E2B (`backend.e2b_eval`). No fabricated scores; no paid APIs.

## Task
| Field | Value |
|---|---|
| task id | `gpqa_001` |
| dataset | `{TASK_REL}` |
| benchmark | `gpqa-diamond@1.0` |
| gold (Harbor solve.sh / test.sh) | `{gold}` |
| path | `multivac_rsi.heval` Host (same as gpqa_004) |

## Scores (auditable)
- HEVAL `att-correct`: aggregate **1.0** (predict {gold})
- HEVAL `att-wrong`: aggregate **0.0** (predict {wrong_letter})
- Harbor local verifier: correct reward=1 / wrong=0 / missing=0

## Keys (presence only)
| Key | box env |
|---|---|
| TINKER_API_KEY | {keys['TINKER_API_KEY']} |
| E2B_API_KEY | {keys['E2B_API_KEY']} |
| HARBOR_API_KEY | {keys['HARBOR_API_KEY']} |

## Artifacts
- `summary.json` / `trajectory.json` / `agent_result.json` / `agent_task_view.json`
- `profile_gpqa_001.json` / `task_contract/` / `harbor_local_verifier/`
- `commands_run.txt` / `REPRODUCE.md` / this STATUS.md
"""
(OUT / "STATUS.md").write_text(status, encoding="utf-8")

reproduce = f"""# Reproduce — gpqa_001 HEVAL/Host evidence

Timezone: Asia/Shanghai (CST, UTC+8).

## BOUNDARY

**BOUNDARY: Input = RSIBench-Data task entry (stem / gold / Harbor `solve.sh`+`test.sh`); execution + scoring = our platform HEVAL Host boundary (`multivac_rsi.heval`, Host-only). This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner reimplementation. Official E2B is NOT required.**

Same HEVAL path as `artifacts/rsibench-real-gpqa004-heval`. See `docs/RSIBENCH_TASK_REPRO.md`.

## Task

| Field | Value |
|---|---|
| task id | `gpqa_001` |
| dataset | `{TASK_REL}` |
| benchmark | `gpqa-diamond@1.0` |
| gold (Harbor `solve.sh` / `test.sh`) | `{gold}` |
| path under test | **`multivac_rsi.heval` Host** (not RSIBench `backend.e2b_eval`) |
| data repo | https://github.com/evolvent-ai/RSIBench-Data |

## What was proven

- Real RSIBench-Data Harbor task `gpqa_001` loads into a one-item HEVAL profile.
- Host-only `HevalService.open(..., requester=HOST)` → `run_observe` → `final_submit`.
- AGENT open denied (`HevalAccessDenied`).
- Letter contrast: `att-correct` → **1.0** (`{gold}`); `att-wrong` → **0.0** (`{wrong_letter}`).
- Local Harbor verifier (path-adapted): correct=1 / wrong=0 / missing=0.

## Commands

```bash
cd /workspace/rsi-platform
./scripts/reproduce_gpqa001_heval_host.sh
```

## Scores

- HEVAL att-correct aggregate=**1.0**
- HEVAL att-wrong aggregate=**0.0**
- Harbor local verifier: 1 / 0 / 0

Captured: {started}
"""
(OUT / "REPRODUCE.md").write_text(reproduce, encoding="utf-8")

print("OK heval att-correct aggregate=", obs_ok.aggregate)
print("OK heval att-wrong aggregate=", obs_bad.aggregate)
print("OK harbor verifier rewards:", v_correct["reward"], v_wrong["reward"], v_missing["reward"])
print("gold=", gold, "wrong=", wrong_letter)
print("keys:", keys)
print("wrote", OUT / "summary.json")
PY

echo "==> done. See ${OUT_DIR}/summary.json STATUS.md REPRODUCE.md"
