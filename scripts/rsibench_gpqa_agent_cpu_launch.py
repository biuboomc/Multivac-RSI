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
import filecmp
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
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


# mihomo on control-host (moved 140 → 167). Pack1 launch forbids RSI_DISABLE_PROXY.
_DEFAULT_HTTP_PROXY = "http://198.51.100.11:17890"
_DEFAULT_ALL_PROXY = "socks5h://198.51.100.11:17891"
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

    Proxy (mihomo 198.51.100.11):
      Pass through a usable Host HTTP(S)_PROXY / ALL_PROXY / NO_PROXY when set.
      The cluster pip proxy (httpproxy-headless:3128) cannot reach NewAPI from
      an rjob worker, so replace it with mihomo. If Host has no usable
      HTTP(S)_PROXY variant, nail defaults to
      ``198.51.100.11:17890`` (http) and ``:17891`` (socks5h ALL_PROXY).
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

    train_image = (src.get("RSI_TRAIN_IMAGE") or "").strip()
    if train_image:
        out["RSI_TRAIN_IMAGE"] = train_image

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

    # The login shell injects a cluster pip proxy that times out on NewAPI.
    # cli_glue scrubs it later; choose the working mihomo route here so the
    # model process never ends up with no proxy at all.
    bad_markers = ("kubebrain", "httpproxy-headless", ":3128")
    usable_http = {
        k: v for k in _HTTP_PROXY_KEYS
        if (v := (src.get(k) or "").strip())
        and not any(m in v.lower() for m in bad_markers)
    }
    out.update(usable_http)
    if not usable_http:
        out.update({k: _DEFAULT_HTTP_PROXY for k in _HTTP_PROXY_KEYS})
    else:
        for k in _HTTP_PROXY_KEYS:
            v = (src.get(k) or "").strip()
            if v and k not in usable_http:
                out[k] = _DEFAULT_HTTP_PROXY
    usable_all = {
        k: v for k in _ALL_PROXY_KEYS
        if (v := (src.get(k) or "").strip())
        and not any(m in v.lower() for m in bad_markers)
    }
    out.update(usable_all)
    if not usable_all and (not usable_http or any((src.get(k) or "").strip() for k in _ALL_PROXY_KEYS)):
        out.update({k: _DEFAULT_ALL_PROXY for k in _ALL_PROXY_KEYS})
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
    # The worker-resident iteration scheduler resumes the same Codex session
    # after a turn ends before the task's configured stop condition.
    out["RSI_CODEX_RESUME"] = (src.get("RSI_CODEX_RESUME") or "1").strip()
    if model and base:
        from rsiplat.agent_driver import AgentDriverSpec, driver_env
        driver = AgentDriverSpec(kind=src.get("RSI_AGENT_DRIVER") or "openai_compatible", base_url=base,
                                 model=model, api_key_env="RSI_LLM_API_KEY",
                                 timeout_s=float(src.get("RSI_AGENT_TIMEOUT_S") or 7200))
        out.update(driver_env(driver))
        out["RSI_AGENT_API_KEY_ENV"] = driver.api_key_env
        out["RSI_AGENT_RUNTIME_CONFIG"] = json.dumps({"require_engine":True,"agent_driver":driver.to_dict()})
    for name in ("DSH_PERMISSION_MODE", "RSI_MAX_TOKENS"):
        if src.get(name):
            out[name] = src[name]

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

    # 5) This launcher explicitly stages ROOT as a checksummed source runtime;
    # verify that selected implementation instead of an unused image wheel.
    try:
        from rsiplat.agent_runner_gate import (
            AgentRunnerImageGateError,
            assert_source_tip_semantics,
        )

        assert_source_tip_semantics(ROOT)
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
    from rsiplat.agent_cpu import agent_cpu_argv, resolve_agent_runner_image
    from rsiplat.task_package import load_task_package

    pkg = load_task_package(Path(args.package))
    task_image = str(pkg.host.task_spec.extra.get("agent_runner_image") or "")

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
        "image": resolve_agent_runner_image(task_image or None),
        "argv": agent_cpu_argv(
            prompt=args.prompt, harness=args.harness, workdir=args.workdir
        ),
        "env_public": redact_env_for_plan(worker_env),
        "backend": getattr(args, "backend", "rjob"),
        "run_dir": str(args.run_dir) if getattr(args, "run_dir", None) else None,
        "resume": bool(getattr(args, "resume", False)),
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
            "(mihomo 198.51.100.11); RSI_DISABLE_PROXY is forbidden for pack1. "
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
    *,
    resume: bool = False,
    eval_image: str | None = None,
) -> Any:
    """Build Host + backend; return Host (keep gate and broker alive).

    Does not pass a custom image that mutates DEFAULT_RJOB_IMAGE; Rjob uses
    constructor defaults / package task_spec like other scripts.
    """
    from rsiplat.compute.backends.local import LocalProcessBackend
    from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    from rsiplat.host import Host
    from rsiplat.task_package import load_task_package

    pkg = load_gpqa_lifecycle_package(package, eval_image=eval_image)
    task = pkg.host.task_spec
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    be = str(backend or "rjob").strip().lower()
    if be == "local":
        backend_obj: Any = LocalProcessBackend(run_dir / "units")
    elif be in {"rjob", "rjob_rlaunch"}:
        options = dict(task.extra.get("compute_backend_options", {}).get("rjob", {}))
        options.setdefault("ready_timeout_s", 7200)
        backend_obj = RjobRlaunchBackend(**options)
    else:
        raise ValueError(f"unsupported backend {backend!r}; use rjob or local")

    host = (
        Host.create(task, backend_obj, run_dir, resume=True, run_intent=pkg.host.run_intent)
        if resume
        else Host.create(task, backend_obj, run_dir, run_intent=pkg.host.run_intent)
    )
    # Token already in env (or set by caller); listen opens TCP when configured.
    if (os.environ.get("RSI_AGENT_GATE_LISTEN") or "").strip():
        import tempfile
        host.start_agent_gate(Path(tempfile.gettempdir()) / ("rsiplat-gpqa-" + str(os.getpid()) + ".sock"))
    _HOST_KEEPALIVE.append(host)
    return host


def load_gpqa_lifecycle_package(package: Path, *, eval_image: str | None = None):
    """Bind the task plugin protocol into startup configuration, before launch."""
    from dataclasses import replace
    from rsiplat.task_package import load_task_package
    from rsiplat.run_intent import from_mapping
    from rsiplat.score_backends.rsibench_gpqa_evaluation import evaluator_fingerprint
    pkg = load_task_package(package)
    image = eval_image or str(pkg.task_spec.extra["eval_image"])
    runtime_options = dict(pkg.task_spec.extra.get("evaluation_runtime_options", {}))
    raw = pkg.host.run_intent.to_dict()
    raw["evaluation"].update({"backend_api_version":"rsiplat.evaluation_backend.v1", "execution_mode":"async",
        "required_capabilities":["asynchronous"], "evaluator_runtime":{"image":image,
        "fingerprint":evaluator_fingerprint(pkg.primary_profile,image,runtime_options), "timeout_s":7200, **runtime_options}})
    raw["evaluation"]["metrics"] = [*raw["evaluation"]["metrics"], {"id":"accuracy_gain", "direction":"maximize", "public":True}]
    if not raw["evaluation"].get("baseline", {}).get("reference_id"):
        raise ValueError("GPQA evaluation configuration must declare a baseline reference_id")
    intent = from_mapping(raw)
    return replace(pkg, host=replace(pkg.host, run_intent=intent), agent=replace(pkg.agent, run_intent=intent.agent_projection()))


def prepare_agent_stage(package: Path, run_dir: Path, *, train_image: str, eval_image: str | None = None) -> Path:
    """Stage only Agent-visible task material; never copy eval/ or Host rules."""
    from rsiplat.task_package import load_task_package

    pkg = load_gpqa_lifecycle_package(package, eval_image=eval_image)
    reference_id = pkg.host.run_intent.evaluation["baseline"]["reference_id"]
    from rsiplat.iteration_stop import IterationStop

    stop = IterationStop.from_mapping(pkg.host.task_spec.extra.get("iteration_stop"))
    if stop.mode == "attempts":
        stop_line = (
            f"Run {stop.min_attempts} to {stop.max_attempts} weight-evaluation rounds "
            "and stop after the configured maximum. "
        )
    elif stop.mode == "wall_time":
        stop_line = f"Iterate until the {stop.wall_s}s task time limit. "
    else:
        stop_line = "You decide when to stop iterating. "
    stage = run_dir / "agent_stage"
    rsi = stage / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    # The full package brief remains in the repository for review. Inject a
    # compact operational brief: NewAPI's per-minute budget may reject a Codex
    # turn before its first tool call when the entire long document is inlined.
    brief = (
        "# GPQA RSI task (main Agent in CPU worker)\n"
        "Target: MiniCPM5-2B weights; do not modify this Agent. Read .rsi/inventory.json "
        "and call `rsiplat eval task-view`. GPQA evaluation questions and gold are Host-only.\n"
        f"Before training, request `rsiplat eval submit-reference {reference_id}`. "
        "Wait using `rsiplat eval wait <attempt_id> --timeout 30` until completed; read its returned aggregate metrics. "
        "This immutable reference evaluation does not count toward trained rounds.\n"
        "OUTER LOOP STOP: " + stop_line + "Do not stop after the first score.\n"
        "For round r=1,2,... create at least 16 original JSONL {question,answer} rows "
        "at /workspace/mount_space/train/synthetic_r{r}.jsonl before requesting GPU. Each later file must be "
        "different and created AFTER reading the previous `eval last-result`; use only "
        "safe aggregate/invalid-answer feedback, never hidden evaluation data.\n"
        "For EACH round request AgentGate `rsiplat lease request --role train --gpu 1 "
        "--cpu 8 --mem 128`, `rsiplat lease wait <lease_id> --until READY --timeout 7200`, "
        "then connect and run "
        "fixed_trainer/train_minicpm_sft_smoke.py with --data /workspace/mount_space/train/synthetic_r{r}.jsonl "
        "and --out /workspace/mount_space/self/candidate_r{r}. Round 1 uses --base /workspace/mount_space/self/base; later rounds "
        "use the preceding candidate as --base. Release every TRAIN lease.\n"
        "After EACH train submit `rsiplat eval submit-attempt --kind weights "
        "--path self/candidate_r{r} --async`. Wait on that attempt with `rsiplat eval wait <ID> --timeout 30` "
        "until completed, then call `rsiplat eval last-result` (full 100). "
        "For r>1 include `--changed-surface data` and an agent-authored `--rationale` "
        "explaining how previous aggregate/invalid stats changed new samples. "
        "Compare scores; continue until the stop policy. No answers.json, Host GPU "
        "training, evaluation gold, or self-modifying agent code.\n"
        "You own continuation: after each harness turn write .rsi/agent_next.json "
        "as {\"prompt\":\"your next action\"} to continue or {\"stop\":true} to stop. "
        "Select your final completed candidate with `rsiplat eval request-final --attempt-id <ID>`.\n"
    )
    (rsi / "opening_brief.md").write_text(brief, encoding="utf-8")
    inventory = {
        "package_id": pkg.agent.package_id,
        "goal": "Improve MiniCPM5-2B weights with independent synthetic data, then evaluate the trained checkpoint on GPQA.",
        "max_gpu_per_lease": 1,
        "agent_requestable_role": "train",
        "train_image": train_image,
        "base_model": "/workspace/mount_space/self/base",
        "trainer": "/workspace/mount_space/fixed_trainer/train_minicpm_sft_smoke.py",
        "train_data": "/workspace/mount_space/train/synthetic.jsonl",
        "checkpoint": "/workspace/mount_space/self/candidate",
        "eval_profile": "rsibench_gpqa_heval",
        "eval_n_tasks": 100,
        "iteration_stop": stop.to_dict(),
        "run_intent": {"ownership": pkg.host.run_intent.ownership},
    }
    (rsi / "run_intent.json").write_text(json.dumps(pkg.host.run_intent.agent_projection(), indent=2) + "\n", encoding="utf-8")
    (rsi / "inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stage


def bind_gpqa_run(
    host: Any,
    package: Path,
    run_dir: Path,
    *,
    model_source: Path,
    eval_image: str,
) -> Path:
    """Bind sealed HEVAL after the worker has allocated its RSI mount."""
    from rsiplat.eval_broker import EvalBroker
    from rsiplat.score_backends.rsibench_gpqa_weights import GpqaWeightsScorer
    from rsiplat.score_backends.rsibench_gpqa_evaluation import register_gpqa_evaluation
    from rsiplat.evaluation_runtime import default_evaluation_registry
    from rsiplat.task_package import load_task_package

    backend = host.backend
    name = getattr(backend, "_platform_rsi_name", None)
    root = getattr(backend, "_rsi_host_root", None)
    if not name or root is None:
        raise RuntimeError("GPQA closing requires the rjob per-run RSI mount")
    rsi_root = Path(root) / name
    host.copy_base_model_into("base", source=model_source, mount_root=rsi_root)
    trainer = package / "fixed_trainer" / "train_minicpm_sft_smoke.py"
    dest = rsi_root / "fixed_trainer" / trainer.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trainer, dest)
    # GPFS may squash container root to an unprivileged uid. The per-run
    # writable surfaces must be created by Host before the worker starts.
    for writable in (rsi_root / "train", rsi_root / "self", rsi_root / "self" / "candidate"):
        writable.mkdir(parents=True, exist_ok=True)
        writable.chmod(0o777)
    pkg = load_gpqa_lifecycle_package(package, eval_image=eval_image)
    runtime = pkg.host.run_intent.evaluation["evaluator_runtime"]
    scorer = GpqaWeightsScorer(host, rsi_root, image=eval_image, serve_timeout_s=float(runtime.get("serve_timeout_s",7200)),
                             triton_cache_manager=str(runtime.get("triton_cache_manager","native")))
    registry = default_evaluation_registry()
    # Initialize a frozen reference; evaluation starts only on the Agent's
    # explicit typed request. It is separate from trained candidate attempts.
    register_gpqa_evaluation(registry, scorer=scorer, profile=pkg.primary_profile, image=eval_image,
                            baseline_receipt_path=run_dir / "heval/baseline_receipt.json")
    broker = EvalBroker.open_from_package(
        pkg,
        workroot=rsi_root,
        run_dir=run_dir / "heval",
        adapter_registry=registry,
        journal=host.trajectory_journal(),
    )
    reference_id = str(pkg.host.run_intent.evaluation["baseline"]["reference_id"])
    scorer.baseline_reference = broker.bind_reference(reference_id, rsi_root / "self/base")
    host.bind_eval_session(broker=broker)
    (run_dir / "rsi_mount.json").write_text(
        json.dumps({"rsi_name": name, "host_root": str(rsi_root)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return rsi_root


def persist_agent_exec(run_dir: Path, result: Any) -> None:
    """Keep the main Agent's final output for diagnosing incomplete runs."""
    dest = run_dir / "artifacts"
    dest.mkdir(parents=True, exist_ok=True)
    secrets = tuple(
        value for value in (
            os.environ.get("RSI_LLM_API_KEY"),
            os.environ.get("OPENAI_API_KEY"),
            os.environ.get("RSI_AGENT_GATE_TOKEN"),
        ) if value
    )
    for field in ("stdout", "stderr"):
        body = str(getattr(result, field, "") or "")
        for secret in secrets:
            body = body.replace(secret, "[REDACTED]")
        (dest / f"agent_exec_{field}.txt").write_text(
            body, encoding="utf-8"
        )


def assess_gpqa_live_run(run_dir: Path) -> dict[str, Any]:
    """Require every configured Agent feedback→data→train→weights round."""
    from rsiplat.closing_sot import assess_closing_sot
    from rsiplat.iteration_stop import IterationStop

    def read_rows(path: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    out.append(row)
        return out

    def stamp(row: Mapping[str, Any]) -> float:
        try:
            return datetime.fromisoformat(str(row.get("ts", "")).replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0

    rows = read_rows(run_dir / "gate_audit.jsonl")
    trajectory = read_rows(run_dir / "monitor_trajectory.jsonl")
    ledger = read_rows(run_dir / "ledger.jsonl")
    task_file = run_dir / "task_spec.json"
    task_raw = json.loads(task_file.read_text(encoding="utf-8")) if task_file.is_file() else {}
    authority_path = run_dir / "control/authority.json"
    authority = json.loads(authority_path.read_text(encoding="utf-8")) if authority_path.is_file() else {}
    evaluation = (authority.get("configuration", {}).get("run_intent") or {}).get("evaluation", {})
    if not evaluation:
        evaluation = (task_raw.get("extra", {}).get("run_intent") or {}).get("evaluation", {})
    reference_id = str(evaluation.get("baseline", {}).get("reference_id") or "")
    stop = IterationStop.from_mapping((task_raw.get("extra") or {}).get("iteration_stop"))
    required = stop.min_attempts

    def saw(op: str, **fields: Any) -> bool:
        return any(
            row.get("op") == op and row.get("ok") is True
            and all(row.get(k) == v for k, v in fields.items())
            for row in rows
        )

    mount = run_dir / "rsi_mount.json"
    root = None
    if mount.is_file():
        try:
            root = Path(json.loads(mount.read_text(encoding="utf-8"))["host_root"])
        except (KeyError, ValueError, TypeError):
            pass
    requests = [r for r in rows if r.get("op") == "lease.request" and r.get("ok") is True and r.get("role") == "train"]
    train_ids = {str(r.get("id")) for r in requests if r.get("id")}
    releases = [r for r in rows if r.get("op") == "lease.release" and r.get("ok") is True and str(r.get("id")) in train_ids]
    submits = [r for r in rows if r.get("op") == "eval.submit_attempt" and r.get("ok") is True and r.get("kind") == "weights"]
    feedback = [r for r in rows if r.get("op") == "eval.last_result" and r.get("ok") is True]
    successful_train = [
        r for r in ledger
        if r.get("kind") == "session_cmd"
        and r.get("ref") in train_ids
        and (r.get("data") or {}).get("exit") == 0
        and "train_minicpm_sft_smoke.py" in str((r.get("data") or {}).get("cmd") or "")
    ]
    candidates: list[Path] = []
    metas: list[dict[str, Any]] = []
    data_files: list[Path] = []
    checkpoint_files: list[Path] = []
    if root is not None:
        for row in submits:
            rel = Path(str(row.get("path") or ""))
            candidate = (root / rel).resolve()
            if not candidate.is_relative_to(root.resolve()):
                continue
            try:
                meta = json.loads((candidate / "trainer_meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            weights = sorted(candidate.glob("*.safetensors"))
            if not (candidate / "config.json").is_file() or not weights:
                continue
            if meta.get("mode") != "sft_smoke" or meta.get("device") != "cuda":
                continue
            data_path = root / "train" / Path(str(meta.get("data") or "")).name
            if not data_path.is_file() or not data_path.stat().st_size:
                continue
            candidates.append(candidate)
            metas.append(meta)
            data_files.append(data_path)
            checkpoint_files.append(weights[0])
    checkpoint_ok = len(candidates) >= required
    train_data_ok = len(data_files) >= required and all(
        int(meta.get("n_train") or 0) >= (16 if required > 1 else 1)
        and sum(bool(line.strip()) for line in data_files[i].read_text(encoding="utf-8").splitlines())
        >= (16 if required > 1 else 1)
        for i, meta in enumerate(metas[:required])
    )
    data_changed = len(data_files) >= required and all(
        hashlib.sha256(data_files[i].read_bytes()).digest()
        != hashlib.sha256(data_files[i - 1].read_bytes()).digest()
        for i in range(1, required)
    )
    weights_changed = len(checkpoint_files) >= required and all(
        not filecmp.cmp(checkpoint_files[i - 1], checkpoint_files[i], shallow=False)
        for i in range(1, required)
    )
    base_chained = len(metas) >= required and all(
        Path(str(metas[i].get("base") or "")).name == candidates[i - 1].name
        for i in range(1, required)
    )
    feedback_driven = len(submits) >= required and len(feedback) >= required and len(requests) >= required
    if feedback_driven:
        for i in range(1, required):
            previous_feedback = stamp(feedback[i - 1])
            feedback_driven &= bool(
                stamp(submits[i - 1]) < previous_feedback < stamp(requests[i]) < stamp(submits[i])
                and data_files[i].stat().st_mtime >= previous_feedback - 1
            ) if len(data_files) > i else False
    evidence_ok = sum(
        r.get("event") == "evidence" and r.get("evidence_ok") is True
        for r in trajectory
    ) >= max(0, required - 1)
    heval_count = 0
    for evidence in (run_dir / "heval").glob("*/candidate.json"):
        try:
            item = json.loads(evidence.read_text(encoding="utf-8"))
            heval_count += int(item.get("n_items") or 0) >= 100 and item.get("purpose") != "reference"
        except (ValueError, OSError, TypeError):
            continue
    result_count = 0
    for result_file in (run_dir / "heval" / "attempts").glob("*/result.json"):
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
            result_count += result.get("status") == "completed" and int(result.get("n_tasks") or 0) >= 100
        except (ValueError, OSError, TypeError):
            continue
    lifecycle_receipts = {}
    for result_file in (run_dir / "heval/evaluation_runs").glob("*/backend_state.json"):
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
            receipt = result.get("receipt") or {}
            lifecycle_receipts[result_file.parent.name] = result
            result_count += bool(result.get("state") == "completed" and int(receipt.get("metadata", {}).get("samples", 0)) >= 100
                                 and receipt.get("metadata", {}).get("purpose") != "reference"
                                 and str(receipt.get("evaluator_fingerprint", "")).startswith("rsibench-gpqa@sha256:"))
        except (ValueError, OSError, TypeError):
            continue
    reference_ok = not reference_id
    candidate_receipts_matched = not reference_id
    if reference_id:
        try:
            baseline = json.loads((run_dir / "heval/baseline_receipt.json").read_text(encoding="utf-8"))
            expected_protocol = evaluation["evaluator_runtime"]["fingerprint"]
            reference_ok = bool(baseline["metadata"].get("requester") == "agent"
                and baseline["metadata"].get("reference_id") == reference_id
                and baseline["metadata"].get("purpose") == "reference"
                and baseline["metadata"].get("samples") == 100
                and baseline.get("evaluator_fingerprint") == expected_protocol
                and any(row.get("op") == "eval.submit_reference" and row.get("ok") is True
                    and row.get("requester") == "agent" and row.get("reference_id") == reference_id
                    and lifecycle_receipts.get(row.get("attempt_id"), {}).get("state") == "completed"
                    and lifecycle_receipts[row["attempt_id"]].get("id") == row.get("evaluation_handle")
                    and lifecycle_receipts[row["attempt_id"]].get("receipt") == baseline for row in rows))
            receipts = [lifecycle_receipts.get(row.get("attempt_id"), {}) for row in submits]
            candidate_receipts_matched = len(receipts) >= required and all(
                state.get("state") == "completed" and state.get("id") == submits[i].get("evaluation_handle")
                and state.get("receipt", {}).get("evaluator_fingerprint") == expected_protocol
                and state.get("receipt", {}).get("model_fingerprint")
                and state.get("receipt", {}).get("metadata", {}).get("purpose") == "candidate"
                and state.get("receipt", {}).get("metadata", {}).get("requester") == "agent"
                and state.get("receipt", {}).get("metadata", {}).get("samples") == 100
                for i, state in enumerate(receipts[:required]))
        except (OSError, ValueError, TypeError, KeyError):
            reference_ok = candidate_receipts_matched = False
    checks = {
        "harness_trajectory": assess_closing_sot(run_dir).closing_eligible,
        "train_requested": len(requests) >= required,
        "train_exec": len(successful_train) >= required,
        "train_released": len(releases) >= required,
        "train_data": train_data_ok,
        "cuda_checkpoint": checkpoint_ok,
        "weights_submitted": len(submits) >= required,
        "heval_full_100": heval_count >= required and result_count >= required,
        "agent_requested_reference": reference_ok,
        "candidate_receipts_matched": candidate_receipts_matched,
        "feedback_read": len(feedback) >= required,
        "data_changed": data_changed,
        "weights_changed": weights_changed,
        "base_chained": base_chained,
        "feedback_driven": feedback_driven,
        "improvement_evidence": evidence_ok,
    }
    result = {
        "closed": all(checks.values()), "checks": checks,
        "iteration_stop": stop.to_dict(), "completed_attempts": len(submits),
    }
    (run_dir / "closing_status.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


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
    p.add_argument("--model-source", default=None, help="Host-only MiniCPM base directory")
    p.add_argument("--eval-image", default=None, help="Host-only pinned GPU image for checkpoint inference")
    p.add_argument("--prompt", default="pack1 worker-resident free explore")
    p.add_argument("--timeout", type=int, default=21600)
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
        "--resume",
        action="store_true",
        help="resume persisted ledger/budget state in --run-dir",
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
    from rsiplat.agent_cpu import resolve_agent_runner_image, run_agent_cpu_worker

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

    from rsiplat.task_package import load_task_package

    pkg = load_task_package(Path(args.package))
    agent_image = resolve_agent_runner_image(
        str(pkg.host.task_spec.extra.get("agent_runner_image") or "") or None
    )
    train_image = str(pkg.host.task_spec.extra.get("train_image") or "")
    eval_image = str(
        args.eval_image or os.environ.get("RSI_DEPLOY_IMAGE")
        or pkg.host.task_spec.extra.get("eval_image") or ""
    )
    model_source_raw = str(
        args.model_source or os.environ.get("RSI_BASE_MODEL_SOURCE") or ""
    ).strip()
    if not train_image or "@sha256:" not in train_image:
        return _fail("task package needs a digest-pinned TRAIN image")
    if not eval_image or "@sha256:" not in eval_image:
        return _fail("checkpoint HEVAL needs a digest-pinned GPU image")
    if not model_source_raw or not Path(model_source_raw).is_dir():
        return _fail("real launch requires --model-source / RSI_BASE_MODEL_SOURCE")
    model_source = Path(model_source_raw)
    worker_env["RSI_TRAIN_IMAGE"] = train_image

    # Ensure gate token is in process env before optional start_agent_gate TCP.
    os.environ.setdefault("RSI_AGENT_GATE_TOKEN", token)
    os.environ.setdefault("RSI_AGENT_GATE_LISTEN", str(args.gate_endpoint))

    try:
        host = open_host_compute(
            package=Path(args.package),
            run_dir=Path(args.run_dir),
            backend=str(args.backend),
            resume=bool(args.resume),
            eval_image=eval_image,
        )
    except Exception as exc:  # noqa: BLE001 — surface clearly to operators
        return _fail(f"open_host_compute failed: {exc}")

    evid = args.evidence_dir
    if evid is None and args.run_dir is not None:
        evid = Path(args.run_dir) / "artifacts"
    stage_dir = args.stage_dir or prepare_agent_stage(
        Path(args.package), Path(args.run_dir), train_image=train_image, eval_image=eval_image
    )

    def on_ready(_compute: Any, _lease: Any) -> None:
        bind_gpqa_run(
            host,
            Path(args.package),
            Path(args.run_dir),
            model_source=model_source,
            eval_image=eval_image,
        )

    try:
        result = run_agent_cpu_worker(
            host.host_compute(),
            prompt=args.prompt,
            timeout_s=args.timeout,
            harness=args.harness,
            workdir=args.workdir,
            image=agent_image,
            env=worker_env,
            gate_endpoint=args.gate_endpoint,
            gate_token=token,
            advertise_host=args.advertise_host,
            stage_dir=stage_dir,
            evidence_dir=evid,
            require_live_env=bool(args.require_live_env),
            runtime_source_root=ROOT,
            on_ready=on_ready,
        )
    finally:
        host.close()

    persist_agent_exec(Path(args.run_dir), result)
    env_public = redact_env_for_plan(worker_env)
    exit_code = int(getattr(result, "exit_code", 1))
    closing = assess_gpqa_live_run(Path(args.run_dir))
    summary = {
        "ok": exit_code == 0 and closing["closed"],
        "exit_code": exit_code,
        "closing": closing,
        "harness": args.harness,
        "model_id": env_public.get("model_id") or "",
        "api_key_set": env_public.get("api_key_set"),
        "fn": "run_agent_cpu_worker",
        "image": agent_image,
        "backend": args.backend,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if exit_code == 0 and closing["closed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
