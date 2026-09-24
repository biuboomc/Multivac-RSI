#!/usr/bin/env python3
"""Host thin wrapper: launch pack1 harness ONLY via run_agent_cpu_worker.

Worker-resident product path (Dean / lead 2026-09-24):
  Host opens AgentGate + stages files → run_agent_cpu_worker →
  container ``python -m rsiplat.runner.main`` (pid/logs in replica).

Refuses Host HarnessExecutor / Host answers / close_loop-as-closing modes.
Does **not** change AgentGate semantics or DEFAULT_RJOB_IMAGE.

Usage
-----
  PYTHONPATH=src python scripts/rsibench_gpqa_agent_cpu_launch.py --check
  # real run (PM-approved only; not today by default):
  # PYTHONPATH=src python scripts/rsibench_gpqa_agent_cpu_launch.py --harness codex ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PKG = ROOT / "examples" / "task_packages" / "rsibench_gpqa_diamond"
VOID_SESSION_ID = "t2-fe-rjob-f6f8011b"
FORBIDDEN_HOST_MODES = frozenset(
    {
        "answers",
        "host-answers",
        "host_answers",
        "harness-executor",
        "harness_executor",
        "host-harness",
        "host_harness",
        "close-loop",
        "close_loop",
        "driver_free_explore",
        "driver-free-explore",
    }
)


def _fail(msg: str) -> int:
    print(f"FAIL: {msg}", file=sys.stderr)
    return 2


def check_contracts(*, package: Path = PKG) -> list[str]:
    """Validate pack1 worker-resident + train-role contracts (no GPU / no rjob)."""
    from rsiplat.agent_cpu import AGENT_RUNNER_IMAGE, agent_cpu_argv, run_agent_cpu_worker
    from rsiplat.closing_sot import (
        VOIDED_HOST_ANSWERS_SESSIONS,
        close_loop_script_forbidden_as_closing_sot,
        package_docs_closing_contract_phrases,
    )
    from rsiplat.spec import Role
    from rsiplat.task_package import load_task_package

    errors: list[str] = []

    if not package.is_dir():
        return [f"package missing: {package}"]

    # 1) task_spec: train requestable + notes
    pkg = load_task_package(package)
    ts = pkg.host.task_spec
    if Role.TRAIN not in ts.agent_requestable:
        errors.append("Role.TRAIN not in task_spec.agent_requestable")
    if ts.roles[Role.TRAIN].max_gpu != 1:
        errors.append("roles.train.max_gpu must be 1")
    if ts.roles[Role.AGENT].max_gpu != 0:
        errors.append("roles.agent.max_gpu must be 0 (CPU session)")
    img = str(ts.extra.get("agent_runner_image") or "")
    if "root_v2" not in img:
        errors.append("extra.agent_runner_image must pin root_v2")
    if "root_v2" not in AGENT_RUNNER_IMAGE:
        errors.append("AGENT_RUNNER_IMAGE must pin root_v2")
    residence = str(ts.extra.get("NOTE_agent_cpu_residence") or "")
    if "run_agent_cpu_worker" not in residence and "agent_cpu" not in residence:
        errors.append("NOTE_agent_cpu_residence missing worker-resident language")
    if VOID_SESSION_ID not in residence and VOID_SESSION_ID not in str(
        ts.extra.get("NOTE_agentgate_gpu") or ""
    ):
        errors.append(f"task_spec must void session {VOID_SESSION_ID}")
    orch = str(ts.extra.get("NOTE_train_orchestration") or "")
    if "lease" not in orch or "train" not in orch:
        errors.append("NOTE_train_orchestration must nail lease+--role train")
    if "tools_missing" not in orch:
        errors.append("NOTE_train_orchestration must reject tools_missing false positive")

    # 2) docs phrases (incl. void session / weights / worker-resident)
    for doc_name, phrases in package_docs_closing_contract_phrases().items():
        path = package / doc_name
        if not path.is_file():
            errors.append(f"missing doc {doc_name}")
            continue
        text = path.read_text(encoding="utf-8")
        for phrase in phrases:
            if phrase not in text:
                errors.append(f"{doc_name} missing phrase: {phrase!r}")

    # 3) skill + CLI help: train role is agent-usable
    skill = (
        ROOT / "src" / "rsiplat" / "runner" / "skills_data" / "rsiplat-compute.md"
    ).read_text(encoding="utf-8")
    if "--role train" not in skill:
        errors.append("rsiplat-compute.md must teach --role train")
    if "train_orchestration_tools_missing" not in skill:
        errors.append("skill must explicitly reject tools_missing false positive")
    if "kind weights" not in skill and "--kind weights" not in skill:
        errors.append("skill must point eval --kind weights for closing")

    cli_src = (ROOT / "src" / "rsiplat" / "agent_cli.py").read_text(encoding="utf-8")
    if "AgentGate GPU self-declare" not in cli_src:
        errors.append("agent_cli --role help must note train = AgentGate GPU self-declare")

    # 4) launch surface: only run_agent_cpu_worker; argv = runner.main
    argv = agent_cpu_argv(prompt="check", harness="stub")
    if "rsiplat.runner.main" not in argv:
        errors.append("agent_cpu_argv must invoke rsiplat.runner.main")
    if run_agent_cpu_worker is None:  # pragma: no cover
        errors.append("run_agent_cpu_worker import failed")

    # 5) close_loop script forbidden as closing SoT
    close_loop = ROOT / "scripts" / "rsibench_gpqa_minicpm_close_loop.py"
    if not close_loop_script_forbidden_as_closing_sot(close_loop):
        errors.append("closing_sot must forbid *_close_loop.py as closing SoT")
    if VOID_SESSION_ID not in VOIDED_HOST_ANSWERS_SESSIONS:
        errors.append(f"{VOID_SESSION_ID} must be in VOIDED_HOST_ANSWERS_SESSIONS")

    return errors


def refuse_host_mode(mode: str | None) -> str | None:
    """Return error message if mode is a forbidden Host answers / HarnessExecutor path."""
    if mode is None:
        return None
    key = str(mode).strip().lower().replace(" ", "-")
    if key in FORBIDDEN_HOST_MODES or "answer" in key or "close_loop" in key.replace("-", "_"):
        return (
            f"refusing Host mode {mode!r}: pack1 launch only calls run_agent_cpu_worker; "
            f"Host HarnessExecutor / answers / close_loop are not closing paths "
            f"(void session {VOID_SESSION_ID})"
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Pack1 Host thin launch → run_agent_cpu_worker only "
            "(worker-resident harness; no Host answers mode)"
        )
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="validate worker-resident / train-role / void-session contracts; exit 0/2",
    )
    p.add_argument(
        "--package",
        type=Path,
        default=PKG,
        help="task package path (default: rsibench_gpqa_diamond)",
    )
    p.add_argument(
        "--mode",
        default="agent_cpu",
        help="launch mode (only agent_cpu / worker-resident accepted)",
    )
    p.add_argument("--harness", default="stub", help="harness id for worker runner.main")
    p.add_argument("--prompt", default="pack1 worker-resident free explore")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--workdir", default="/workspace")
    p.add_argument(
        "--gate-endpoint",
        default=None,
        help="tcp:// gate for container (required for real run)",
    )
    p.add_argument("--gate-token", default=None)
    p.add_argument("--advertise-host", default=None)
    p.add_argument(
        "--dry-run-launch",
        action="store_true",
        help="after checks, print planned run_agent_cpu_worker kwargs; do not call compute",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    refused = refuse_host_mode(args.mode)
    if refused:
        return _fail(refused)
    mode = str(args.mode).strip().lower().replace("-", "_")
    if mode not in {"agent_cpu", "worker_resident", "worker-resident".replace("-", "_")}:
        return _fail(
            f"unsupported --mode {args.mode!r}; only agent_cpu / worker_resident "
            "(Host wrapper must ONLY call run_agent_cpu_worker)"
        )

    if args.check or args.dry_run_launch:
        errors = check_contracts(package=Path(args.package))
        if errors:
            for e in errors:
                print(f"FAIL: {e}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "agent_cpu",
                    "worker_resident": True,
                    "train_role_available": True,
                    "void_session": VOID_SESSION_ID,
                    "launch": "run_agent_cpu_worker",
                    "runner": "python -m rsiplat.runner.main",
                    "close_loop_as_closing": False,
                    "host_answers_as_closing": False,
                },
                ensure_ascii=False,
            )
        )
        if args.check and not args.dry_run_launch:
            return 0

    if args.check and not args.dry_run_launch:
        return 0

    # Real launch path — requires compute client; not used in --check.
    from rsiplat.agent_cpu import agent_cpu_argv, run_agent_cpu_worker

    planned: dict[str, Any] = {
        "fn": "run_agent_cpu_worker",
        "harness": args.harness,
        "prompt": args.prompt,
        "timeout_s": args.timeout,
        "workdir": args.workdir,
        "gate_endpoint": args.gate_endpoint,
        "argv": agent_cpu_argv(
            prompt=args.prompt, harness=args.harness, workdir=args.workdir
        ),
        "NOTE": (
            "Host must supply a ComputeClient; this script never calls "
            "HarnessExecutor.run_turn or submits Host answers."
        ),
    }
    if args.dry_run_launch:
        print(json.dumps(planned, ensure_ascii=False, indent=2))
        return 0

    if not args.gate_endpoint:
        return _fail("real launch requires --gate-endpoint tcp://… (or use --check)")

    # Import compute only when actually launching (keeps --check GPU-free).
    try:
        from rsiplat.compute.client import ComputeClient  # type: ignore
    except Exception:
        ComputeClient = None  # type: ignore

    if ComputeClient is None:
        return _fail(
            "ComputeClient unavailable in this environment; use --check / --dry-run-launch"
        )

    return _fail(
        "refusing unsupervised real cluster launch from this tip "
        "(no real cluster run today; PM must approve a separate run window)"
    )


if __name__ == "__main__":
    raise SystemExit(main())
