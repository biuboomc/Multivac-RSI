#!/usr/bin/env python3
"""Host thin wrapper: launch pack1 harness ONLY via run_agent_cpu_worker.

Worker-resident product path (Dean / lead 2026-09-24; tip A):
  Host opens AgentGate + stages files → run_agent_cpu_worker →
  container ``python -m rsiplat.runner.main`` (pid/logs in replica).

Tip A wires the real path (Host ``ComputeClient`` + worker ``env=`` injection).
Operators must not unsupervised-run without a PM window; ``--dry-run-launch``
is the safe verify. Host process must supply model id + API key; launch injects
them via ``env=`` (see ``collect_worker_env``).

Refuses Host HarnessExecutor / Host answers / close_loop-as-closing modes.
Does **not** change AgentGate semantics or DEFAULT_RJOB_IMAGE.

Timeouts / compute hint (pack1) — ENV_NAIL
-----------------------------------------
  Launch ``--timeout`` is the agent_cpu **lease wall**. Codex turn wall clock is
  ``RSI_TURN_TIMEOUT_S`` (pack1 default ``0`` = no turn kill; see
  ``cli_glue.turn_timeout_s``). Pack1 also defaults ``RSI_CODEX_COMPUTE_HINT=0``
  so opening_brief / skill ``role=train`` is not overridden by the env-lease
  FIRST four-step probe in ``CodexHarness._augment_prompt``.

  Delivery: ``collect_worker_env`` nails → ``run_agent_cpu_worker`` promotes
  TIMEOUT/HINT via ``set_extra_policy_env`` (same Host path as GATE) **and**
  ``compute.exec(..., env=)``. Live evidence at worker start:
  ``.rsi/worker_live_env.json`` (TIMEOUT/HINT, resolved turn_timeout,
  rsiplat.__file__/version, sys.path[0]; never secrets). Post-run: copy that
  file from the worker workdir. Fail-closed if nail=0 but glue still returns a
  positive turn_timeout (stale wheel).

Usage
-----
  PYTHONPATH=src python scripts/rsibench_gpqa_agent_cpu_launch.py --check
  PYTHONPATH=src python scripts/rsibench_gpqa_agent_cpu_launch.py --dry-run-launch \\
    --gate-endpoint tcp://10.1.2.3:9400 --advertise-host 10.1.2.3 --gate-token tok
  # real run (PM-approved only):
  # PYTHONPATH=src python scripts/rsibench_gpqa_agent_cpu_launch.py \\
  #   --harness codex --run-dir /path/run --gate-endpoint tcp://… \\
  #   --advertise-host … --gate-token … [--backend rjob|local]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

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

# Keep Host (and its AgentGate) alive across the worker call.
_HOST_KEEPALIVE: list[Any] = []


def _fail(msg: str) -> int:
    print(f"FAIL: {msg}", file=sys.stderr)
    return 2


# mihomo on h-dev-new (moved 140 → 167). Pack1 launch forbids RSI_DISABLE_PROXY.
_DEFAULT_HTTP_PROXY = "http://100.96.226.167:17890"
_DEFAULT_ALL_PROXY = "socks5h://100.96.226.167:17891"
_HTTP_PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
_ALL_PROXY_KEYS = ("ALL_PROXY", "all_proxy")
_NO_PROXY_KEYS = ("NO_PROXY", "no_proxy")
_PROXY_TRUTHY = frozenset({"1", "true", "yes", "on"})


class ProxyPolicyError(ValueError):
    """Raised when pack1 agent_cpu launch would disable the required mihomo proxy."""


def assert_proxy_policy(environ: Mapping[str, str] | None = None) -> None:
    """Fail if Host sets RSI_DISABLE_PROXY; pack1 must keep mihomo proxy on.

    Never inject ``RSI_DISABLE_PROXY`` into worker env.
    """
    src = dict(environ) if environ is not None else dict(os.environ)
    raw = (src.get("RSI_DISABLE_PROXY") or "").strip()
    if raw.lower() in _PROXY_TRUTHY:
        raise ProxyPolicyError(
            "pack1 agent_cpu launch forbids RSI_DISABLE_PROXY "
            f"(Host set RSI_DISABLE_PROXY={raw!r}); worker must use mihomo "
            f"proxy at {_DEFAULT_HTTP_PROXY} / {_DEFAULT_ALL_PROXY}"
        )


def _proxy_host_only(url: str) -> str:
    """Parse host from a proxy URL without printing userinfo/secrets."""
    from urllib.parse import urlparse

    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    return (parsed.hostname or "").strip()


def collect_worker_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Collect Host-process env keys to inject into the agent_cpu worker.

    Model / base URL / key equivalents:
      - RSI_CODEX_MODEL or OPENAI_MODEL
      - RSI_CODEX_BASE_URL or OPENAI_BASE_URL
      - RSI_LLM_API_KEY or OPENAI_API_KEY → always set RSI_LLM_API_KEY in worker
        env (cli_glue maps it to OPENAI_API_KEY); also set OPENAI_API_KEY when
        available so engines.py Codex path works.
    Optional defaults when unset: RSI_CODEX_SANDBOX=workspace-write,
    RSI_CODEX_NETWORK_ACCESS=1.

    Proxy (mihomo 100.96.226.167):
      Pass through Host HTTP(S)_PROXY / ALL_PROXY / NO_PROXY (any case) when set.
      If Host has none of the HTTP(S)_PROXY variants, nail defaults to
      ``100.96.226.167:17890`` (http) and ``:17891`` (socks5h ALL_PROXY).
      Never inject RSI_DISABLE_PROXY; assert_proxy_policy fails if Host sets it.

    Turn timeout / Codex compute hint (pack1):
      Pass through Host ``RSI_TURN_TIMEOUT_S`` / ``RSI_CODEX_COMPUTE_HINT`` when
      set (non-empty after strip). If unset, nail ``RSI_TURN_TIMEOUT_S=0``
      (no turn wall kill) and ``RSI_CODEX_COMPUTE_HINT=0`` (skip env four-step
      probe so opening_brief / skill role=train stays authoritative).
    """
    src = dict(environ) if environ is not None else dict(os.environ)
    assert_proxy_policy(src)
    out: dict[str, str] = {}

    model = (src.get("RSI_CODEX_MODEL") or src.get("OPENAI_MODEL") or "").strip()
    if model:
        out["RSI_CODEX_MODEL"] = model
        openai_model = (src.get("OPENAI_MODEL") or "").strip()
        out["OPENAI_MODEL"] = openai_model or model

    base = (src.get("RSI_CODEX_BASE_URL") or src.get("OPENAI_BASE_URL") or "").strip()
    if base:
        out["RSI_CODEX_BASE_URL"] = base
        openai_base = (src.get("OPENAI_BASE_URL") or "").strip()
        out["OPENAI_BASE_URL"] = openai_base or base

    key = (src.get("RSI_LLM_API_KEY") or src.get("OPENAI_API_KEY") or "").strip()
    if key:
        out["RSI_LLM_API_KEY"] = key
        out["OPENAI_API_KEY"] = key

    sandbox = (src.get("RSI_CODEX_SANDBOX") or "").strip() or "workspace-write"
    out["RSI_CODEX_SANDBOX"] = sandbox
    net = (src.get("RSI_CODEX_NETWORK_ACCESS") or "").strip() or "1"
    out["RSI_CODEX_NETWORK_ACCESS"] = net

    # Proxy pass-through / default nail (never RSI_DISABLE_PROXY).
    http_present = any((src.get(k) or "").strip() for k in _HTTP_PROXY_KEYS)
    if http_present:
        for k in _HTTP_PROXY_KEYS + _ALL_PROXY_KEYS:
            v = (src.get(k) or "").strip()
            if v:
                out[k] = v
    else:
        for k in _HTTP_PROXY_KEYS:
            out[k] = _DEFAULT_HTTP_PROXY
        for k in _ALL_PROXY_KEYS:
            out[k] = _DEFAULT_ALL_PROXY
    for k in _NO_PROXY_KEYS:
        v = (src.get(k) or "").strip()
        if v:
            out[k] = v

    # Pack1: nail turn wall + compute hint when Host unset.
    # RSI_TURN_TIMEOUT_S<=0 → cli_glue.turn_timeout_s returns None (no wall kill).
    # RSI_CODEX_COMPUTE_HINT in {0,false,no,off} → CodexHarness skips env four-step.
    turn_to = (src.get("RSI_TURN_TIMEOUT_S") or "").strip()
    out["RSI_TURN_TIMEOUT_S"] = turn_to if turn_to else "0"
    hint = (src.get("RSI_CODEX_COMPUTE_HINT") or "").strip()
    out["RSI_CODEX_COMPUTE_HINT"] = hint if hint else "0"

    return out


def redact_env_for_plan(env: Mapping[str, str]) -> dict[str, Any]:
    """Public view of worker env for dry-run / result JSON — never secret values."""
    model_id = (env.get("RSI_CODEX_MODEL") or env.get("OPENAI_MODEL") or "").strip()
    api_key_set = bool(
        (env.get("RSI_LLM_API_KEY") or env.get("OPENAI_API_KEY") or "").strip()
    )
    http_url = (
        (env.get("HTTP_PROXY") or "").strip()
        or (env.get("HTTPS_PROXY") or "").strip()
        or (env.get("http_proxy") or "").strip()
        or (env.get("https_proxy") or "").strip()
    )
    all_url = (
        (env.get("ALL_PROXY") or "").strip()
        or (env.get("all_proxy") or "").strip()
    )
    return {
        "model_id": model_id,
        "api_key_set": api_key_set,
        "base_url_set": bool(
            (env.get("RSI_CODEX_BASE_URL") or env.get("OPENAI_BASE_URL") or "").strip()
        ),
        "proxy_http_host": _proxy_host_only(http_url),
        "proxy_all_host": _proxy_host_only(all_url),
        # Success path never injects RSI_DISABLE_PROXY; Host truthy value fails earlier.
        "rsi_disable_proxy_set": False,
        "rsi_turn_timeout_s": (env.get("RSI_TURN_TIMEOUT_S") or "").strip(),
        "rsi_codex_compute_hint": (env.get("RSI_CODEX_COMPUTE_HINT") or "").strip(),
        "keys_present": sorted(str(k) for k in env.keys()),
    }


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
    if "@sha256:" not in img:
        errors.append(
            "extra.agent_runner_image must be digest-pinned (@sha256:...); "
            "floating :root_v2 alone is refused"
        )
    if "@sha256:" not in AGENT_RUNNER_IMAGE:
        errors.append("AGENT_RUNNER_IMAGE must be digest-pinned (@sha256:...)")
    # Genealogy: tip family still named root_v2; digest pin is the hard gate.
    if "root_v2" not in img and "rsiplat-agent-runner" not in img:
        errors.append("extra.agent_runner_image must name rsiplat-agent-runner")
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

    # 5) committed wheel tip hard gate (TIMEOUT=0→None, dump helper, HINT skip)
    try:
        from rsiplat.agent_runner_gate import (
            AgentRunnerImageGateError,
            assert_committed_wheel_tip_semantics,
            wheel_contains_dump_helper,
        )

        if not wheel_contains_dump_helper():
            errors.append(
                "committed agent-runner wheel missing dump_worker_live_env / "
                "WORKER_LIVE_ENV_JSON (refresh docker/agent-runner/wheels)"
            )
        else:
            assert_committed_wheel_tip_semantics()
    except AgentRunnerImageGateError as e:
        errors.append(f"agent-runner wheel tip gate: {e}")
    except Exception as e:  # noqa: BLE001
        errors.append(f"agent-runner wheel tip gate error: {e}")

    # 6) close_loop script forbidden as closing SoT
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


def resolve_gate_token(args: argparse.Namespace) -> str:
    return (
        (args.gate_token or "").strip()
        or (os.environ.get("RSI_AGENT_GATE_TOKEN") or "").strip()
    )


def build_launch_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Call-site plan for run_agent_cpu_worker (safe for dry-run JSON)."""
    from rsiplat.agent_cpu import AGENT_RUNNER_IMAGE, agent_cpu_argv

    worker_env = collect_worker_env()
    token = resolve_gate_token(args)
    plan: dict[str, Any] = {
        "fn": "run_agent_cpu_worker",
        "harness": args.harness,
        "prompt": args.prompt,
        "timeout_s": args.timeout,
        "workdir": args.workdir,
        "gate_endpoint": args.gate_endpoint,
        "gate_token_set": bool(token),
        "advertise_host": args.advertise_host,
        "image": AGENT_RUNNER_IMAGE,
        "argv": agent_cpu_argv(
            prompt=args.prompt, harness=args.harness, workdir=args.workdir
        ),
        "env_public": redact_env_for_plan(worker_env),
        "backend": getattr(args, "backend", "rjob"),
        "run_dir": str(args.run_dir) if getattr(args, "run_dir", None) else None,
        "evidence_dir": (
            str(args.evidence_dir)
            if getattr(args, "evidence_dir", None)
            else (
                str(Path(args.run_dir) / "artifacts")
                if getattr(args, "run_dir", None)
                else None
            )
        ),
        "require_live_env": bool(getattr(args, "require_live_env", True)),
        "NOTE": (
            "Host must supply model id + API key in process env; launch injects "
            "via env=. Secrets never appear in this plan. Proxy host is public "
            "(mihomo 100.96.226.167); RSI_DISABLE_PROXY is forbidden for pack1. "
            "This script never calls HarnessExecutor.run_turn or submits Host answers."
        ),
    }
    stage = getattr(args, "stage_dir", None)
    if stage is not None:
        plan["stage_dir"] = str(stage)
    return plan


def open_host_compute(
    package: Path,
    run_dir: Path,
    backend: str,
) -> Any:
    """Build Host + backend; return Host ComputeClient (keep Host alive).

    Does not pass a custom image that mutates DEFAULT_RJOB_IMAGE; Rjob uses
    constructor defaults / package task_spec like other scripts.
    """
    from rsiplat.compute.backends.local import LocalProcessBackend
    from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    from rsiplat.host import Host
    from rsiplat.task_package import load_task_package

    pkg = load_task_package(package)
    task = pkg.host.task_spec
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    be = str(backend or "rjob").strip().lower()
    if be == "local":
        backend_obj: Any = LocalProcessBackend(run_dir / "units")
    elif be in {"rjob", "rjob_rlaunch"}:
        # Constructor defaults — do not override image / DEFAULT_RJOB_IMAGE.
        backend_obj = RjobRlaunchBackend()
    else:
        raise ValueError(f"unsupported backend {backend!r}; use rjob or local")

    host = Host.create(task, backend_obj, run_dir)
    # Token already in env (or set by caller); listen opens TCP when configured.
    if (os.environ.get("RSI_AGENT_GATE_LISTEN") or "").strip():
        host.start_agent_gate()
    _HOST_KEEPALIVE.append(host)
    return host.host_compute()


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
    p.add_argument(
        "--gate-token",
        default=None,
        help="AgentGate token (falls back to RSI_AGENT_GATE_TOKEN)",
    )
    p.add_argument("--advertise-host", default=None)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Host run directory (required for real non-dry-run launch)",
    )
    p.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="optional host dir to stage into worker workdir",
    )
    p.add_argument(
        "--backend",
        default="rjob",
        choices=("rjob", "local"),
        help="compute backend (local = LocalProcessBackend smoke; default rjob)",
    )
    p.add_argument(
        "--dry-run-launch",
        action="store_true",
        help="after checks, print planned run_agent_cpu_worker kwargs; do not call compute",
    )
    p.add_argument(
        "--evidence-dir",
        type=Path,
        default=None,
        help="Host dir for worker_live_env + exec stdout/stderr on live_env miss "
        "(default: <run-dir>/artifacts when --run-dir set)",
    )
    p.add_argument(
        "--require-live-env",
        action="store_true",
        default=True,
        help="fail-loud if worker_live_env.json missing after exec (default on)",
    )
    p.add_argument(
        "--no-require-live-env",
        action="store_false",
        dest="require_live_env",
        help="disable live_env fail-loud (debug only)",
    )
    return p


def _require_worker_env(worker_env: Mapping[str, str]) -> str | None:
    model = (worker_env.get("RSI_CODEX_MODEL") or worker_env.get("OPENAI_MODEL") or "").strip()
    key = (
        worker_env.get("RSI_LLM_API_KEY") or worker_env.get("OPENAI_API_KEY") or ""
    ).strip()
    if not model:
        return (
            "worker env missing model id: set RSI_CODEX_MODEL or OPENAI_MODEL "
            "on the Host process before launch"
        )
    if not key:
        return (
            "worker env missing API key: set RSI_LLM_API_KEY or OPENAI_API_KEY "
            "on the Host process before launch"
        )
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    refused = refuse_host_mode(args.mode)
    if refused:
        return _fail(refused)
    mode = str(args.mode).strip().lower().replace("-", "_")
    if mode not in {"agent_cpu", "worker_resident"}:
        return _fail(
            f"unsupported --mode {args.mode!r}; only agent_cpu / worker_resident "
            "(Host wrapper must ONLY call run_agent_cpu_worker)"
        )

    try:
        assert_proxy_policy()
    except ProxyPolicyError as exc:
        return _fail(str(exc))

    if args.check or args.dry_run_launch:
        errors = check_contracts(package=Path(args.package))
        if errors:
            for e in errors:
                print(f"FAIL: {e}", file=sys.stderr)
            return 2
        if args.check and not args.dry_run_launch:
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
            return 0

    if args.dry_run_launch:
        plan = build_launch_plan(args)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    if args.check:
        return 0

    # Real launch path — Host ComputeClient + run_agent_cpu_worker.
    from rsiplat.agent_cpu import AGENT_RUNNER_IMAGE, run_agent_cpu_worker

    if not args.gate_endpoint:
        return _fail("real launch requires --gate-endpoint tcp://… (or use --check / --dry-run-launch)")
    if not str(args.gate_endpoint).strip().lower().startswith("tcp://"):
        return _fail("real launch requires --gate-endpoint tcp://…")

    token = resolve_gate_token(args)
    if not token:
        return _fail(
            "real launch requires --gate-token or RSI_AGENT_GATE_TOKEN in the Host env"
        )
    if not args.advertise_host:
        return _fail("real launch requires --advertise-host (dialable Host address)")
    if args.run_dir is None:
        return _fail("real launch requires --run-dir")

    worker_env = collect_worker_env()
    missing = _require_worker_env(worker_env)
    if missing:
        return _fail(missing)

    # Ensure gate token is in process env before optional start_agent_gate TCP.
    os.environ.setdefault("RSI_AGENT_GATE_TOKEN", token)

    try:
        compute = open_host_compute(
            package=Path(args.package),
            run_dir=Path(args.run_dir),
            backend=str(args.backend),
        )
    except Exception as exc:  # noqa: BLE001 — surface clearly to operators
        return _fail(f"open_host_compute failed: {exc}")

    evid = args.evidence_dir
    if evid is None and args.run_dir is not None:
        evid = Path(args.run_dir) / "artifacts"
    result = run_agent_cpu_worker(
        compute,
        prompt=args.prompt,
        timeout_s=args.timeout,
        harness=args.harness,
        workdir=args.workdir,
        image=AGENT_RUNNER_IMAGE,
        env=worker_env,
        gate_endpoint=args.gate_endpoint,
        gate_token=token,
        advertise_host=args.advertise_host,
        stage_dir=args.stage_dir,
        evidence_dir=evid,
        require_live_env=bool(args.require_live_env),
    )

    env_public = redact_env_for_plan(worker_env)
    exit_code = int(getattr(result, "exit_code", 1))
    summary = {
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "harness": args.harness,
        "model_id": env_public.get("model_id") or "",
        "api_key_set": env_public.get("api_key_set"),
        "fn": "run_agent_cpu_worker",
        "image": AGENT_RUNNER_IMAGE,
        "backend": args.backend,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
