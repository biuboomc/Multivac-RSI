#!/usr/bin/env python3
"""Batch HEVAL/Host task-contract reproduction for RSIBench-Data gpqa_diamond.

BOUNDARY: Input = RSIBench-Data task entry (stem/gold/solve.sh+test.sh);
execution + scoring = our platform HEVAL Host boundary (rsiplat.heval).
This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner
reimplementation. Official E2B is NOT required.

Does NOT call E2B / Tinker / Harbor cloud / any paid API.
Does NOT run stub_gpqa_mini. Does not invent sandbox model scores.

Usage (from repo root):
  .venv/bin/python scripts/batch_gpqa_heval_host.py
  .venv/bin/python scripts/batch_gpqa_heval_host.py --n 20 --start 0
  .venv/bin/python scripts/batch_gpqa_heval_host.py --ids gpqa_000,gpqa_002,gpqa_005
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.compute.lease import Requester
from rsiplat.heval import HevalAccessDenied, HevalService

TZ = ZoneInfo("Asia/Shanghai")
DATASET_REL = "benchmarks/gpqa_diamond/datasets/seed23_random_100"
BOUNDARY = (
    "BOUNDARY: Input = RSIBench-Data task entry (stem/gold/solve.sh+test.sh); "
    "execution + scoring = our platform HEVAL Host boundary (rsiplat.heval). "
    "This is task-contract reproduction, NOT upstream Harbor/E2B/Tinker runner "
    "reimplementation. Official E2B is NOT required."
)
BOUNDARY_SHORT = (
    "heval ⊥ agent main path; Host-only observe/score; "
    "task-contract repro (not E2B runner); local Host letter contrast"
)


def parse_gold(task_dir: Path) -> str:
    solve = (task_dir / "solution" / "solve.sh").read_text(encoding="utf-8")
    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    m_solve = re.search(r'echo\s+"([ABCD])"\s*>\s*/app/answer\.txt', solve)
    m_test = re.search(r'expected="([ABCD])"', test_sh)
    if not m_solve or not m_test:
        raise ValueError(f"could not parse gold from {task_dir}")
    if m_solve.group(1) != m_test.group(1):
        raise ValueError(
            f"gold mismatch in {task_dir}: solve={m_solve.group(1)} test={m_test.group(1)}"
        )
    return m_solve.group(1)


def wrong_letter_for(gold: str) -> str:
    return next(x for x in "ABCD" if x != gold)


def run_harbor_verifier(
    out: Path, task_dir: Path, test_sh: str, gold: str, wrong: str
) -> dict:
    verifier_root = out / "harbor_local_verifier"
    if verifier_root.exists():
        shutil.rmtree(verifier_root)
    verifier_root.mkdir(parents=True)

    def run_one(label: str, letter: str | None) -> dict:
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
            ["bash", str(script)], capture_output=True, text=True, check=False
        )
        reward_path = logs / "reward.txt"
        reward = reward_path.read_text(encoding="utf-8").strip() if reward_path.exists() else ""
        meta = {
            "label": label,
            "answer_letter": letter,
            "reward": reward,
            "exit_code": proc.returncode,
            "source_test": str(task_dir / "tests" / "test.sh"),
        }
        (case / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        (case / "verifier_stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (case / "verifier_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        return meta

    v_correct = run_one("correct", gold)
    v_wrong = run_one("wrong", wrong)
    v_missing = run_one("missing", None)
    return {"correct": v_correct, "wrong": v_wrong, "missing": v_missing}


def run_one_task(
    task_id: str,
    rsibench_data: Path,
    batch_out: Path,
    started: str,
) -> dict:
    task_rel = f"{DATASET_REL}/{task_id}"
    task_dir = rsibench_data / task_rel
    out = batch_out / task_id
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for f in ("task.toml", "instruction.md", "solution/solve.sh", "tests/test.sh"):
        if not (task_dir / f).is_file():
            raise FileNotFoundError(f"missing {task_dir / f}")

    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    solve = (task_dir / "solution" / "solve.sh").read_text(encoding="utf-8")
    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    gold = parse_gold(task_dir)
    wrong = wrong_letter_for(gold)

    # task_contract copy
    tc = out / "task_contract"
    tc.mkdir(parents=True)
    shutil.copy2(task_dir / "task.toml", tc / "task.toml")
    shutil.copy2(task_dir / "instruction.md", tc / "instruction.md")
    shutil.copy2(task_dir / "solution" / "solve.sh", tc / "solve.sh")
    shutil.copy2(task_dir / "tests" / "test.sh", tc / "test.sh")
    df = task_dir / "environment" / "Dockerfile"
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
        "harbor_dataset": DATASET_REL,
        "harbor_agent": "terminus-2",
        "official_eval": {
            "dataset_order": f"seed23_random_100/{task_id}",
            "n_tasks": 1,
            "n_concurrent": 1,
            "step_limit": 200,
            "description": (
                f"ONE-TASK smoke: real RSIBench-Data Harbor task {task_id} "
                f"from {DATASET_REL} (not stub_gpqa_mini)."
            ),
            "n_attempts": 1,
        },
        "locked_interfaces": {
            "agent_scaffold": "rsibench-data-gpqa-terminal-agent",
            "checker": (
                "Harbor GPQA Diamond exact answer-file verifier (letter A-D) "
                "+ rsiplat.heval exact-match projection"
            ),
            "max_steps": 200,
            "timeout_sec": 3600,
            "serving_protocol": "openai-compatible",
        },
        "items": [{"id": task_id, "question": instruction, "answer": gold}],
        "source_task": {
            "dataset_path": task_rel,
            "task_id": task_id,
            "benchmark": "gpqa-diamond@1.0",
            "rsibench_repo": "https://github.com/evolvent-ai/RSIBench-Data",
        },
    }
    profile_path = out / f"profile_{task_id}.json"
    profile_path.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    run_dir = out / "_stage" / "run"
    run_dir.mkdir(parents=True)

    agent_denied = False
    try:
        HevalService.open(profile_path, run_dir / "agent-denied", requester=Requester.AGENT)
    except HevalAccessDenied:
        agent_denied = True
    if not agent_denied:
        raise AssertionError("AGENT must be rejected at HevalService.open")

    svc = HevalService.open(profile_path, run_dir, requester=Requester.HOST)
    obs_ok = svc.run_observe("att-correct", answers={task_id: gold})
    sel = svc.final_submit("att-correct")
    obs_bad = svc.run_observe("att-wrong", answers={task_id: wrong})
    agent_result = svc.agent_result(observe=obs_ok, selection=sel).to_dict()
    task_view = svc.agent_task_view(expose_stems=True).to_dict()

    correct_score = float(obs_ok.aggregate)
    wrong_score = float(obs_bad.aggregate)
    if correct_score != 1.0:
        raise AssertionError(f"{task_id} correct_score={correct_score} expected 1.0")
    if wrong_score != 0.0:
        raise AssertionError(f"{task_id} wrong_score={wrong_score} expected 0.0")
    if any("answer" in s for s in task_view.get("stems", [])):
        raise AssertionError(f"{task_id} agent_task_view leaked answers")

    traj_src = Path(obs_ok.trajectory_path)
    if traj_src.is_file():
        shutil.copy2(traj_src, out / "trajectory.json")

    harbor = run_harbor_verifier(out, task_dir, test_sh, gold, wrong)
    if harbor["correct"]["reward"] != "1":
        raise AssertionError(f"{task_id} harbor correct reward != 1: {harbor['correct']}")
    if harbor["wrong"]["reward"] != "0":
        raise AssertionError(f"{task_id} harbor wrong reward != 0: {harbor['wrong']}")
    if harbor["missing"]["reward"] != "0":
        raise AssertionError(f"{task_id} harbor missing reward != 0: {harbor['missing']}")

    keys = {
        k: ("SET" if os.environ.get(k) else "MISSING")
        for k in ("TINKER_API_KEY", "E2B_API_KEY", "HARBOR_API_KEY")
    }

    summary = {
        "schema": "rsiplat.eval_contract.smoke.v1",
        "boundary": BOUNDARY,
        "BOUNDARY": BOUNDARY_SHORT,
        "profile_id": "gpqa-diamond@1.0",
        "benchmark_key": "gpqa_diamond",
        "target_benchmark": "gpqa-diamond",
        "primary_metric": "gpqa_diamond_accuracy_gain",
        "n_tasks": 1,
        "per_item": {task_id: correct_score},
        "aggregate": correct_score,
        "selected_attempt": "att-correct",
        "trajectory": str(out / "trajectory.json"),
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
        "artifact_dir": str(out),
        "profile_path": str(profile_path),
        "real_task": {
            "task_id": task_id,
            "dataset_path": task_rel,
            "benchmark_id": "gpqa-diamond@1.0",
            "repo": "https://github.com/evolvent-ai/RSIBench-Data",
            "NOT": "stub_gpqa_mini synthetic",
        },
        "path_used": "rsiplat.heval (Host) — NOT Harbor/E2B runner",
        "same_heval_path_as": "artifacts/rsibench-real-gpqa004-heval",
        "keys_checked": keys,
        "observe_contrast": {
            "att-correct": {
                "answers": {task_id: gold},
                "aggregate": correct_score,
                "per_item": dict(obs_ok.per_item),
            },
            "att-wrong": {
                "answers": {task_id: wrong},
                "aggregate": wrong_score,
                "per_item": dict(obs_bad.per_item),
            },
        },
        "harbor_local_verifier": harbor,
        "isolation": {
            "module": "rsiplat.heval",
            "agent_open_denied": agent_denied,
            "agent_result": agent_result,
            "agent_task_view_stem_ids": [s.get("id") for s in task_view.get("stems", [])],
            "boundary": BOUNDARY,
        },
        "NOT_proven": [
            "Harbor-on-E2B official one-task smoke (python -m backend.e2b_eval)",
            "Tinker-served model / terminus-2 sandbox reasoning",
            "Any paid API score",
        ],
        "batch": True,
        "NOT_E2B": True,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "agent_result.json").write_text(
        json.dumps(agent_result, indent=2) + "\n", encoding="utf-8"
    )
    (out / "agent_task_view.json").write_text(
        json.dumps(task_view, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    (out / "STATUS.md").write_text(
        f"""# STATUS — {task_id} HEVAL/Host (batch)

Time: {started}

## BOUNDARY

**{BOUNDARY}**

**NOT E2B / NOT Tinker.**

## Scores
- gold: `{gold}`
- HEVAL att-correct: **{correct_score}** (predict {gold})
- HEVAL att-wrong: **{wrong_score}** (predict {wrong})
- Harbor local verifier: correct={harbor['correct']['reward']} wrong={harbor['wrong']['reward']} missing={harbor['missing']['reward']}
""",
        encoding="utf-8",
    )

    return {
        "task_id": task_id,
        "gold": gold,
        "wrong_letter": wrong,
        "correct_score": correct_score,
        "wrong_score": wrong_score,
        "aggregate": correct_score,
        "artifact_path": str(out),
        "ok": True,
        "harbor_correct_reward": harbor["correct"]["reward"],
        "harbor_wrong_reward": harbor["wrong"]["reward"],
        "error": None,
    }


def list_available(rsibench_data: Path) -> list[str]:
    base = rsibench_data / DATASET_REL
    ids = sorted(
        p.name
        for p in base.iterdir()
        if p.is_dir() and re.fullmatch(r"gpqa_\d{3}", p.name)
    )
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--rsibench-data",
        default=os.environ.get("RSIBENCH_DATA", "/workspace/RSIBench-Data"),
    )
    ap.add_argument(
        "--out",
        default=str(ROOT / "artifacts" / "rsibench-gpqa-batch-heval"),
    )
    ap.add_argument("--n", type=int, default=20, help="number of tasks (default 20)")
    ap.add_argument("--start", type=int, default=0, help="start index in sorted ids")
    ap.add_argument(
        "--ids",
        default="",
        help="comma-separated task ids (overrides --n/--start)",
    )
    args = ap.parse_args()

    rsibench_data = Path(args.rsibench_data)
    if not rsibench_data.is_dir():
        print(f"ERROR: RSIBench-Data missing at {rsibench_data}", file=sys.stderr)
        print(
            "  git clone --depth 1 https://github.com/evolvent-ai/RSIBench-Data "
            "/workspace/RSIBench-Data",
            file=sys.stderr,
        )
        return 1

    available = list_available(rsibench_data)
    if args.ids.strip():
        task_ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    else:
        task_ids = available[args.start : args.start + args.n]

    if len(task_ids) < 10:
        print(
            f"ERROR: need ≥10 tasks, got {len(task_ids)}. available={len(available)}",
            file=sys.stderr,
        )
        return 1

    for tid in task_ids:
        if tid not in available:
            print(f"ERROR: unknown task id {tid}", file=sys.stderr)
            return 1

    batch_out = Path(args.out)
    batch_out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)")

    # rev stamp
    rev_lines: list[str] = []
    if (rsibench_data / ".git").exists():
        try:
            rev = subprocess.check_output(
                ["git", "-C", str(rsibench_data), "rev-parse", "HEAD"], text=True
            ).strip()
            remote = subprocess.check_output(
                ["git", "-C", str(rsibench_data), "remote", "-v"], text=True
            ).strip()
            rev_lines = [rev, remote]
        except subprocess.CalledProcessError:
            rev_lines = ["(git rev-parse failed)"]
    (batch_out / "rsibench_data_rev.txt").write_text(
        "\n".join(rev_lines) + ("\n" if rev_lines else "(no .git)\n"),
        encoding="utf-8",
    )

    print(f"==> Batch HEVAL/Host: {len(task_ids)} tasks")
    print(f"    BOUNDARY: task-contract repro via rsiplat.heval Host (NOT E2B/Tinker)")
    print(f"    RSIBench-Data: {rsibench_data}")
    print(f"    out: {batch_out}")
    print(f"    ids: {', '.join(task_ids)}")

    rows: list[dict] = []
    for i, tid in enumerate(task_ids, 1):
        print(f"[{i}/{len(task_ids)}] {tid} ...", flush=True)
        try:
            row = run_one_task(tid, rsibench_data, batch_out, started)
            print(
                f"    OK gold={row['gold']} correct={row['correct_score']} "
                f"wrong={row['wrong_score']}"
            )
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print(f"    FAIL {err}")
            traceback.print_exc()
            row = {
                "task_id": tid,
                "gold": None,
                "wrong_letter": None,
                "correct_score": None,
                "wrong_score": None,
                "aggregate": None,
                "artifact_path": str(batch_out / tid),
                "ok": False,
                "harbor_correct_reward": None,
                "harbor_wrong_reward": None,
                "error": err,
            }
        rows.append(row)

    n_ok = sum(1 for r in rows if r["ok"])
    n_fail = len(rows) - n_ok
    correct_scores = [r["correct_score"] for r in rows if r["ok"] and r["correct_score"] is not None]
    accuracy = (
        sum(1 for s in correct_scores if s == 1.0) / len(correct_scores)
        if correct_scores
        else 0.0
    )

    keys = {
        k: ("SET" if os.environ.get(k) else "MISSING")
        for k in ("TINKER_API_KEY", "E2B_API_KEY", "HARBOR_API_KEY")
    }

    summary = {
        "schema": "rsiplat.rsibench_gpqa_batch_heval.v1",
        "boundary": BOUNDARY,
        "NOT_E2B": True,
        "path_used": "rsiplat.heval (Host) — NOT Harbor/E2B/Tinker runner",
        "dataset": DATASET_REL,
        "rsibench_data": str(rsibench_data),
        "n_tasks": len(rows),
        "n_ok": n_ok,
        "n_fail": n_fail,
        "aggregate_accuracy_correct_letter": accuracy,
        "task_ids": [r["task_id"] for r in rows],
        "rows": rows,
        "keys_checked": keys,
        "started_at_local": started,
        "artifact_dir": str(batch_out),
        "script": "scripts/batch_gpqa_heval_host.py",
        "NOT_proven": [
            "Harbor-on-E2B official runner",
            "Tinker-served terminus-2",
            "Any paid API score",
        ],
    }
    (batch_out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # SUMMARY.md table
    lines = [
        "# SUMMARY — RSIBench gpqa_diamond batch HEVAL/Host",
        "",
        f"Time: {started}",
        "",
        "## BOUNDARY",
        "",
        f"**{BOUNDARY}**",
        "",
        "**NOT E2B / NOT Tinker / no paid APIs.** Real RSIBench-Data tasks only (not stub_gpqa_mini).",
        "",
        "## Aggregate",
        "",
        f"- N tasks run: **{len(rows)}**",
        f"- ok: **{n_ok}** / fail: **{n_fail}**",
        f"- Aggregate accuracy on correct-letter attempts: **{accuracy:.3f}** "
        f"({sum(1 for s in correct_scores if s == 1.0)}/{len(correct_scores)})",
        f"- Task ids: `{', '.join(r['task_id'] for r in rows)}`",
        "",
        "## Table",
        "",
        "| task_id | gold | correct_score | wrong_score | aggregate | artifact_path | ok |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for r in rows:
        apath = r["artifact_path"]
        # shorten for table readability
        if apath.startswith(str(batch_out)):
            apath_disp = r["task_id"] + "/"
        else:
            apath_disp = apath
        lines.append(
            f"| `{r['task_id']}` | `{r['gold']}` | {r['correct_score']} | "
            f"{r['wrong_score']} | {r['aggregate']} | `{apath_disp}` | {r['ok']} |"
        )
    lines.extend(
        [
            "",
            "## Keys (presence only)",
            "",
            "| Key | box env |",
            "|---|---|",
            f"| TINKER_API_KEY | {keys['TINKER_API_KEY']} |",
            f"| E2B_API_KEY | {keys['E2B_API_KEY']} |",
            f"| HARBOR_API_KEY | {keys['HARBOR_API_KEY']} |",
            "",
            "## Replay",
            "",
            "```bash",
            "cd /workspace/rsi-platform",
            f".venv/bin/python scripts/batch_gpqa_heval_host.py --n {len(rows)} --start {args.start}",
            "```",
            "",
        ]
    )
    (batch_out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    commands = f"""# Commands / reproduction (Asia/Shanghai) — batch HEVAL/Host

{BOUNDARY}
NOT E2B.

1. RSIBench-Data already at {rsibench_data}
2. Dataset: {DATASET_REL} ({len(available)} tasks available)
3. Selected {len(task_ids)} tasks: {', '.join(task_ids)}
4. Runner: .venv/bin/python scripts/batch_gpqa_heval_host.py --n {len(task_ids)} --start {args.start}
5. Per task: build one-item profile from stem+gold → HevalService.open(..., HOST)
   → run_observe(att-correct, gold) → final_submit → run_observe(att-wrong, contrast)
6. Optional local Harbor verifier (path-adapted test.sh; Host filesystem; no Docker/E2B)
7. Key probe (presence only): {keys}
8. Official runner NOT run / NOT required: python3 -m backend.e2b_eval

Aggregate accuracy (correct-letter): {accuracy:.3f} ({n_ok}/{len(rows)} ok)
Started: {started}
Out: {batch_out}
"""
    (batch_out / "commands_run.txt").write_text(commands, encoding="utf-8")

    status = f"""# STATUS — RSIBench gpqa batch HEVAL/Host

Time: {started}

## BOUNDARY

**{BOUNDARY}**

**NOT E2B / NOT Tinker.**

## Conclusion
- **Done**: batch task-contract reproduction of **{len(rows)}** real RSIBench-Data
  `gpqa_diamond` / `seed23_random_100` tasks via `rsiplat.heval` Host.
- **Aggregate accuracy** (correct-letter attempts): **{accuracy:.3f}**
  ({sum(1 for s in correct_scores if s == 1.0)}/{len(correct_scores)}).
- **ok / fail**: {n_ok} / {n_fail}
- **Out of scope / not run**: official Harbor-on-E2B (`backend.e2b_eval`), Tinker,
  paid APIs. No fabricated scores.

## Task ids
{', '.join(r['task_id'] for r in rows)}

## Artifacts
- `SUMMARY.md` / `summary.json` / `commands_run.txt` / this STATUS.md
- Per-task subdirs under `{batch_out}/<task_id>/`
- Replay script: `scripts/batch_gpqa_heval_host.py`
"""
    (batch_out / "STATUS.md").write_text(status, encoding="utf-8")

    print()
    print(f"==> DONE n={len(rows)} ok={n_ok} fail={n_fail} accuracy={accuracy:.3f}")
    print(f"    SUMMARY: {batch_out / 'SUMMARY.md'}")
    print(f"    summary.json: {batch_out / 'summary.json'}")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
