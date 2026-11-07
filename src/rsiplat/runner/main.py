"""Container entrypoint for the rsiplat agent runner image."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from rsiplat.generation import PLATFORM_MOUNT_ROOT
from rsiplat.runner import ensure_all_surfaces, list_harnesses, load_harness


def select_loop_mode(inventory: dict | None, *, configured_ownership: str | None = None) -> str:
    """Select the loop from declared ownership, without task-specific logic."""
    if configured_ownership is not None:
        if configured_ownership != "agent_owned":
            raise ValueError("configured runtime requires agent_owned loop")
        return configured_ownership
    raw = inventory if isinstance(inventory, dict) else {}
    intent = raw.get("run_intent", {})
    declared = intent.get("ownership") if isinstance(intent, dict) else None
    if declared not in (None, "agent_owned"):
        raise ValueError("runtime supports only agent_owned loop")
    return "agent_owned"


def owned_progress_from_gate() -> dict:
    """Worker uses Host state; reading status does not consume Agent feedback.

    The read changes nothing, so a gate connection that ends before replying
    is retried up to ``RSI_GATE_STATUS_RETRIES`` times (default 0), waiting
    ``RSI_GATE_STATUS_BACKOFF_S`` seconds times the retry number, at most a
    minute. A reply that refuses the read is never retried.
    """
    from rsiplat.agent_gate import GateNoReply, call_gate, gate_endpoint_from_env

    retries = _retry_bound("RSI_GATE_STATUS_RETRIES")
    backoff_s = _seconds("RSI_GATE_STATUS_BACKOFF_S", 5)
    for retry in range(retries + 1):
        try:
            response = call_gate(gate_endpoint_from_env(), {"op": "eval.status"})
            break
        except (GateNoReply, OSError) as error:
            if retry == retries:
                raise
            print(f"[rsiplat] eval.status retry {retry + 1}/{retries} after {type(error).__name__}: {error}",
                  file=sys.stderr, flush=True)
            time.sleep(min(60.0, backoff_s * (retry + 1)))
    if not response.get("ok") or not isinstance(response.get("result"), dict):
        raise RuntimeError("cannot read authoritative evaluation progress from AgentGate")
    return response["result"]


def dump_worker_live_env(workdir: Path) -> tuple[Path, dict]:
    """Write redacted live-env evidence under ``workdir/.rsi/worker_live_env.json``.

    Post-run collect (pack1): copy from worker workdir
    ``.rsi/worker_live_env.json`` (or ``artifacts/worker_live_env.json`` fallback).
    Never writes secret values — only present/absent + public nail strings.
    """
    from rsiplat.runner.cli_glue import CliHarnessGlue

    turn_raw = (os.environ.get("RSI_TURN_TIMEOUT_S") or "").strip()
    hint_raw = (os.environ.get("RSI_CODEX_COMPUTE_HINT") or "").strip()
    gate = (os.environ.get("RSI_AGENT_GATE") or "").strip()
    model_id = (
        os.environ.get("RSI_CODEX_MODEL") or os.environ.get("OPENAI_MODEL") or ""
    ).strip()
    api_key_set = bool(
        (os.environ.get(os.environ.get("RSI_AGENT_API_KEY_ENV", "")) or os.environ.get("RSI_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    )
    resolved = CliHarnessGlue().turn_timeout_s()
    try:
        import rsiplat as _rp

        rsiplat_file = str(getattr(_rp, "__file__", "") or "")
        rsiplat_version = str(getattr(_rp, "__version__", "") or "")
    except Exception:  # noqa: BLE001 — evidence must not crash runner
        rsiplat_file = ""
        rsiplat_version = ""
    payload = {
        "RSI_TURN_TIMEOUT_S": turn_raw,
        "RSI_CODEX_COMPUTE_HINT": hint_raw,
        "RSI_AGENT_GATE_present": bool(gate),
        "model_id": model_id,
        "api_key_set": api_key_set,
        "resolved_turn_timeout_s": resolved,
        "rsiplat_file": rsiplat_file,
        "rsiplat_version": rsiplat_version,
        "platform_source_sha256": os.environ.get("RSI_PLATFORM_SOURCE_SHA256") or None,
        "sys_path_0": str(sys.path[0]) if sys.path else "",
    }
    rsi = workdir / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    out = rsi / "worker_live_env.json"
    blob = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    out.write_text(blob, encoding="utf-8")
    # Optional mirror when artifacts/ already exists (Host collect convenience).
    art = workdir / "artifacts"
    if art.is_dir():
        try:
            (art / "worker_live_env.json").write_text(blob, encoding="utf-8")
        except OSError:
            pass
    return out, payload


def live_env_stdout_line(payload: dict) -> str:
    """Single stdout line Host can scrape from exec_result even after RELEASE."""
    return "WORKER_LIVE_ENV_JSON=" + json.dumps(payload, ensure_ascii=False)


def assert_timeout_nail_matches_glue() -> None:
    """Fail closed when nail says no-kill but glue still returns a positive wall.

    Detects a stale agent-runner wheel (pre-tip cli_glue) under a Host that
    already nails ``RSI_TURN_TIMEOUT_S=0``.
    """
    from rsiplat.runner.cli_glue import CliHarnessGlue

    raw = (os.environ.get("RSI_TURN_TIMEOUT_S") or "").strip()
    if not raw:
        return
    try:
        n = int(raw)
    except ValueError:
        return
    if n > 0:
        return
    resolved = CliHarnessGlue().turn_timeout_s()
    if resolved is not None:
        raise RuntimeError(
            "ENV_NAIL fail-closed: RSI_TURN_TIMEOUT_S=%r nails no turn kill but "
            "CliHarnessGlue.turn_timeout_s() returned %r (stale rsiplat wheel / "
            "pre-tip cli_glue under nail). Rebuild agent-runner image with tip "
            "wheel; see docs/AGENT_RUNNER_IMAGE.md. Evidence: "
            ".rsi/worker_live_env.json" % (raw, resolved)
        )


def assert_pack1_nails_effective() -> None:
    """Fail closed for pack1 TIMEOUT=0 + GATE when HINT missing or four-step still injects.

    db8fd42-r1: Host nails reached worker but stale wheel ignored HINT skip and
    crushed TIMEOUT=0→1s. Also catches nails dropping from worker os.environ
    while GATE still arrives (HINT defaults to \"1\" → four-step).
    """
    assert_timeout_nail_matches_glue()
    turn_raw = (os.environ.get("RSI_TURN_TIMEOUT_S") or "").strip()
    if not turn_raw:
        return
    try:
        turn_n = int(turn_raw)
    except ValueError:
        return
    if turn_n > 0:
        return
    gate = (os.environ.get("RSI_AGENT_GATE") or "").strip()
    if not gate:
        return
    hint = (os.environ.get("RSI_CODEX_COMPUTE_HINT") or "").strip().lower()
    if hint not in {"0", "false", "no", "off"}:
        raise RuntimeError(
            "ENV_NAIL fail-closed: RSI_TURN_TIMEOUT_S=0 + RSI_AGENT_GATE set but "
            "RSI_CODEX_COMPUTE_HINT=%r (want 0/false/no/off). Missing HINT "
            "defaults to four-step env-lease probe. Evidence: "
            ".rsi/worker_live_env.json / WORKER_LIVE_ENV_JSON stdout" % (hint,)
        )
    from rsiplat.runner.engines import CodexHarness

    out = CodexHarness()._augment_prompt("nail-probe")
    if "FIRST tool actions" in out or "[rsiplat-compute]" in out:
        raise RuntimeError(
            "ENV_NAIL fail-closed: RSI_CODEX_COMPUTE_HINT=0 but CodexHarness "
            "still injects env-lease FIRST four-step (stale engines in image "
            "wheel). Rebuild root_v2 with --no-cache tip wheel; see "
            "docs/AGENT_RUNNER_IMAGE.md."
        )


def _retry_bound(name: str) -> int:
    """Configured retry bound from ``name`` (default 0: strict stop)."""
    raw = os.environ.get(name, "0").strip() or "0"
    if not raw.isdigit() or int(raw) > 100:
        raise ValueError(f"{name} must be an integer between 0 and 100")
    return int(raw)


def _at_rest_hooks(harness, *, session_id: str, workdir, evidence, sensitive):
    """What a session does whenever its native trace is quiet.

    Two unrelated jobs share the one moment: a heartbeat line keeps the
    session's own ssh channel from being closed under it (see
    runner.session_liveness for the run that lost one), and a trace snapshot
    leaves the newest evidence where the Host can pull it. Neither can fail the
    session.
    """
    from rsiplat.runner.session_liveness import at_rest, heartbeat_writer
    from rsiplat.runner.trace_evidence import snapshot_writer
    return at_rest(
        heartbeat_writer(session_id=session_id,
                         interval_s=int(_seconds("RSI_SESSION_HEARTBEAT_S", 60))),
        snapshot_writer(harness, session_id=session_id, workdir=workdir,
                        spec=evidence, secrets=sensitive),
    )


def _seconds(name: str, default: float) -> float:
    """Configured pause from ``name``, between zero and one hour."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number of seconds") from None
    if not math.isfinite(value) or not 0 <= value <= 3600:
        raise ValueError(f"{name} must be between 0 and 3600 seconds")
    return value


def _session_deadline_at() -> float | None:
    """Wall-clock time before the Host's exec limit, set by the Agent transport."""
    raw = os.environ.get("RSI_SESSION_DEADLINE_AT", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("RSI_SESSION_DEADLINE_AT must be a wall-clock timestamp") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError("RSI_SESSION_DEADLINE_AT must be a wall-clock timestamp")
    return value


def _provider_refusal_retries() -> int:
    return _retry_bound("RSI_PROVIDER_REFUSAL_RETRIES")


def _score_stop_retries() -> int:
    """Consecutive early stops a score policy answers; defaults to the continuation bound."""
    configured = os.environ.get("RSI_SCORE_STOP_RETRIES", "").strip()
    return _retry_bound("RSI_SCORE_STOP_RETRIES" if configured else "RSI_AGENT_CONTINUATION_RETRIES")


def _gate_call(call_gate, endpoint, request):
    try:
        return call_gate(endpoint, request, timeout_s=120)
    except (RuntimeError, OSError) as error:
        return {"ok": False, "error": {"type": type(error).__name__}}


def _layer_hold(sleep=time.sleep):
    """For a base task run in a layer stack: hold after a finished round until the layers above release it.

    Returns None outside a stack (the gate reports no layer configured).
    """
    from rsiplat.agent_gate import call_gate, gate_endpoint_from_env
    try:
        endpoint = gate_endpoint_from_env()
        described = call_gate(endpoint, {"op": "layer.describe"}, timeout_s=60)
    except (RuntimeError, OSError):
        return None
    if not described.get("ok") or (described.get("result") or {}).get("role") != "base":
        return None

    def call(request):
        while True:
            try:
                return call_gate(endpoint, request, timeout_s=120)
            except (RuntimeError, OSError):
                sleep(10)

    def hold():
        ended = call({"op": "layer.turn_end"})
        if not ended.get("ok") or not ended["result"].get("hold"):
            return None
        round_ = ended["result"]["round"]
        while True:
            response = call({"op": "layer.resume", "round": round_, "timeout": 45})
            if response.get("ok") and response["result"].get("released"):
                return response["result"].get("notice") or None
            if not response.get("ok"):
                sleep(10)
    return hold


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rsi-agent-runner", description="RSI agent runner (pluggable open-source harness)")
    p.add_argument("--harness", default=os.environ.get("RSI_HARNESS"),
                   help="open-source harness adapter id (default: RSI_HARNESS)")
    p.add_argument("--workdir", default=os.environ.get("RSI_WORKDIR", "/workspace"),
                   help="agent work directory inside the container")
    p.add_argument("--prompt", default=None, help="optional one-shot prompt for smoke tests")
    p.add_argument("--session-id", default="smoke")
    p.add_argument("--health", action="store_true", help="print harness capabilities as JSON and exit")
    p.add_argument("--list", action="store_true", help="list known open-source harness ids")
    p.add_argument("--init-surfaces", action="store_true",
                   help="create a harness/<engine>/ tree for every registered engine and exit")
    args = p.parse_args(argv)

    if args.list:
        print(json.dumps({"harnesses": list_harnesses()}, ensure_ascii=False))
        return 0

    workdir = Path(args.workdir)
    if args.init_surfaces:
        from rsiplat.harness_engine import harness_engine_names

        surfaces = ensure_all_surfaces(workdir, harness_engine_names())
        print(json.dumps({
            "ok": True,
            "workdir": str(workdir),
            "engines": {k: s.list_files() for k, s in surfaces.items()},
        }, ensure_ascii=False))
        return 0

    if args.health:
        harness = load_harness(args.harness)
        caps = harness.capabilities()
        print(json.dumps({
            "ok": True,
            "harness": caps.name,
            "open_source": caps.open_source,
            "sessions": caps.sessions,
            "tools": caps.tools,
            "subagents": caps.subagents,
            "notes": list(caps.notes),
            "known": list_harnesses(),
        }, ensure_ascii=False))
        return 0

    # A: live env evidence first — unlocks Host post-run classification even on
    # early harness failure. C: fail-closed when nail=0 but glue still kills /
    # HINT missing under GATE (four-step). Stdout line survives RELEASE.
    try:
        _live_path, live_payload = dump_worker_live_env(workdir)
    except OSError as e:
        print(json.dumps({"ok": False, "error": f"worker_live_env dump failed: {e}"}), file=sys.stderr)
        return 2
    print(live_env_stdout_line(live_payload), flush=True)
    try:
        assert_pack1_nails_effective()
    except RuntimeError as e:
        print(json.dumps({"ok": False, "error": str(e)}), file=sys.stderr)
        return 2

    from rsiplat.gate_relay import worker_tool_gate_transport
    from rsiplat.runner.trace_evidence import AgentEvidenceSpec, CONFIG_ENV, credential_values
    from contextlib import ExitStack
    try:
        evidence = AgentEvidenceSpec.from_mapping(json.loads(os.environ.get(CONFIG_ENV, '{"native_trace":"disabled"}')))
    except (TypeError, ValueError):
        print(json.dumps({"ok": False, "stop": "evidence_configuration_error"}))
        return 2
    sensitive = credential_values(os.environ)  # Before the relay removes the upstream token.
    with ExitStack() as resources:
        try:
            resources.enter_context(worker_tool_gate_transport(os.environ.get("RSI_AGENT_TOOL_GATE_TRANSPORT", "direct")))
        except (ValueError, RuntimeError, OSError):
            print(json.dumps({"ok": False, "stop": "gate_transport_error", "error_kind": "infrastructure",
                              "harness": args.harness, "error": "worker tool Gate transport could not initialize"}))
            return 2
        return _run_harness(args, workdir, evidence=evidence, sensitive=sensitive)


def _run_harness(args, workdir, *, evidence=None, sensitive=()):
    harness = load_harness(args.harness)
    caps = harness.capabilities()
    from rsiplat.runner.trace_evidence import AgentEvidenceSpec
    evidence = evidence or AgentEvidenceSpec(native_trace="disabled")
    if evidence.native_trace == "required" and not getattr(caps, "native_trace_export", False):
        print(json.dumps({"ok": False, "stop": "evidence_capability_error", "harness": caps.name}))
        return 2
    if evidence.native_checkpoint == 'required' and caps.name != 'dsh':
        print(json.dumps({'ok':False,'stop':'checkpoint_capability_error','harness':caps.name}))
        return 2
    from rsiplat.runner.harness import accepted_proprietary_harnesses, require_open_source
    try:
        require_open_source(caps, accepted=accepted_proprietary_harnesses(os.environ))
    except ValueError:
        print(json.dumps({"ok": False, "error": "harness not open source", "name": caps.name}), file=sys.stderr)
        return 2

    gate = os.environ.get("RSI_AGENT_GATE")
    # Production default mount root. If absent, HarnessSurface falls back to workdir/harness.
    # Unit tests omit mount_root so they never accidentally follow a host /workspace/mount_space.
    start_cfg: dict = {"harness": args.harness, "mount_root": str(PLATFORM_MOUNT_ROOT)}
    runtime_raw = os.environ.get("RSI_AGENT_RUNTIME_CONFIG")
    if runtime_raw:
        runtime = json.loads(runtime_raw)
        if not isinstance(runtime, dict):
            raise ValueError("RSI_AGENT_RUNTIME_CONFIG must be an object")
        start_cfg.update(runtime)
    if gate:
        start_cfg["agent_gate"] = gate
    driver_base = (os.environ.get("RSI_AGENT_BASE_URL") or "").strip()
    if "agent_driver" in start_cfg:
        from rsiplat.agent_driver import AgentDriverSpec
        # Startup configuration is the selected contract. Compatibility aliases
        # must not rebuild a subset or override its declared protocol.
        start_cfg["agent_driver"] = AgentDriverSpec(**start_cfg["agent_driver"]).to_dict()
    elif driver_base:
        from rsiplat.agent_driver import AgentDriverSpec
        driver_env = {**os.environ, "RSI_AGENT_TIMEOUT_S": os.environ.get("RSI_AGENT_TIMEOUT_S", "7200")}
        start_cfg["agent_driver"] = AgentDriverSpec.from_env(driver_env).to_dict()
    harness.start(workdir=workdir, config=start_cfg)
    try:
        from rsiplat.initialization import load_opening_brief, prepare_turn_prompt, write_opening_brief

        # Product hard step: always materialize + inject opening brief as first
        # user content for this runner process (names .rsi/inventory.json).
        # A task package may stage a scoped opening brief before the harness
        # starts. Keep it; the generic brief is only a fallback.
        if load_opening_brief(workdir) is None:
            write_opening_brief(workdir, engine_id=args.harness)
        raw_prompt = args.prompt if args.prompt is not None else os.environ.get("RSI_PROMPT")
        if start_cfg.get('native_session_restore') is not None:
            prompt=start_cfg.get('native_resume_input')
            if not isinstance(prompt,str) or not prompt.strip():raise ValueError('native continuation requires its original recorded input')
        else:
            prompt = prepare_turn_prompt(workdir, raw_prompt, engine_id=args.harness)
        inventory_path = workdir / ".rsi" / "inventory.json"
        inventory = {}
        if inventory_path.is_file():
            try:
                inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                inventory = {}
        iteration_raw = start_cfg.get("iteration_stop", inventory.get("iteration_stop") if isinstance(inventory, dict) else None)
        layer_role = (inventory.get("layer") or {}).get("role") if isinstance(inventory, dict) else None
        if layer_role == "layer":
            from rsiplat.agent_gate import call_gate, gate_endpoint_from_env
            from rsiplat.runner.own_loop import run_layer_session
            endpoint = gate_endpoint_from_env()
            report = run_layer_session(
                harness, prompt=prompt, workdir=workdir, session_id=args.session_id,
                call=lambda request: _gate_call(call_gate, endpoint, request),
                session_deadline_at=_session_deadline_at(),
                after_turn=_at_rest_hooks(harness, session_id=args.session_id,
                                          workdir=workdir, evidence=evidence,
                                          sensitive=sensitive),
                driver_retries=_retry_bound("RSI_DRIVER_RETRIES"),
                driver_backoff_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_S", 5),
                driver_backoff_cap_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_CAP_S", 60),
                driver_stall_activations=_retry_bound("RSI_DRIVER_STALL_ACTIVATIONS"),
            )
            ok = report.get("stop") == "lower_finished"
            print(json.dumps({"ok": ok, "harness": caps.name, **report}, ensure_ascii=False))
            return 0 if ok else 1
        if iteration_raw:
            from rsiplat.iteration_stop import IterationStop

            stop = IterationStop.from_mapping(iteration_raw)
            select_loop_mode(inventory, configured_ownership=start_cfg.get("loop_ownership"))
            from rsiplat.runner.own_loop import run_owned_session
            _trace_snapshot = _at_rest_hooks(harness, session_id=args.session_id,
                                             workdir=workdir, evidence=evidence,
                                             sensitive=sensitive)

            report = run_owned_session(
                harness, prompt=prompt, workdir=workdir,
                session_id=args.session_id, stop=stop,
                progress_reader=owned_progress_from_gate,
                deadline_at=start_cfg.get('iteration_deadline_at'),
                budget_deadline_at=start_cfg.get('run_deadline_at'),
                session_deadline_at=_session_deadline_at(),
                provider_refusal_retries=_provider_refusal_retries(),
                continuation_retries=_retry_bound("RSI_AGENT_CONTINUATION_RETRIES"),
                score_stop_retries=_score_stop_retries(),
                driver_retries=_retry_bound("RSI_DRIVER_RETRIES"),
                driver_backoff_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_S", 5),
                driver_backoff_cap_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_CAP_S", 60),
                layer_hold=_layer_hold(),
                after_turn=_trace_snapshot,
            )
            ok = (
                report.get("stop") in {"selected", "attempts", "wall_time", "score", "session_time", "agent"}
                and int(report.get("completed_attempts") or 0) >= stop.min_attempts
            )
            if ok:
                # A configured deadline may end research, but cannot choose
                # a candidate or turn an unfinished session into acceptance.
                try:
                    selected = owned_progress_from_gate().get("selected_attempt_id")
                except Exception:
                    report = {**report, "session_stop": report["stop"], "stop": "progress_error"}
                    ok = False
                else:
                    if not isinstance(selected, str) or not selected:
                        report = {**report, "session_stop": report["stop"], "stop": "selection_missing"}
                        ok = False
            print(json.dumps({"ok": ok, "harness": caps.name, **report}, ensure_ascii=False))
            return 0 if ok else 1
        result = harness.run_turn(prompt, session_id=args.session_id)
        print(json.dumps({
            "ok": result.status == "ok",
            "status": result.status,
            "error": result.error,
            "error_kind": getattr(result,"error_kind",None),
            "harness": caps.name,
            "messages": [
                {"role": m.role, "content": m.content, "meta": dict(m.meta or {})}
                for m in result.messages
            ],
        }, ensure_ascii=False))
        return 0 if result.status == "ok" else 1
    finally:
        pending_exception = sys.exc_info()[0] is not None
        harness.stop()
        checkpoint_failed = False
        if evidence.native_checkpoint != 'disabled':
            from rsiplat.runner.native_checkpoint import ARCHIVE_REL as CHECKPOINT_ARCHIVE, RECEIPT_REL as CHECKPOINT_RECEIPT, export_native_checkpoint
            try:
                checkpoint = export_native_checkpoint(harness, session_id=args.session_id,
                    destination=workdir/CHECKPOINT_ARCHIVE,max_bytes=evidence.max_bytes,secrets=sensitive)
            except Exception as error:
                checkpoint = {'ok':False,'engine':caps.name,'session_id':args.session_id,
                    'error_type':type(error).__name__,'reason':'native checkpoint export failed'}
            path=workdir/CHECKPOINT_RECEIPT;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',encoding='utf-8') as output:
                os.chmod(path,0o600);json.dump(checkpoint,output);output.write('\n')
            checkpoint_failed = not checkpoint['ok'] and evidence.native_checkpoint == 'required'
        if evidence.native_trace != "disabled":
            from rsiplat.runner.trace_evidence import ARCHIVE_REL, RECEIPT_REL, TraceEvidenceError, export_native_trace
            try:
                receipt = export_native_trace(harness, session_id=args.session_id, destination=workdir / ARCHIVE_REL,
                                              spec=evidence, secrets=sensitive)
            except Exception as error:
                receipt = {"ok": False, "engine": caps.name, "session_id": args.session_id,
                           "error_type": type(error).__name__, "reason": "native session export failed"}
                if isinstance(error, TraceEvidenceError):
                    # Its messages are fixed text naming the failed check, never values.
                    receipt["error"] = str(error)
            path = workdir / RECEIPT_REL
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as stream:
                os.chmod(path, 0o600)
                json.dump(receipt, stream)
                stream.write("\n")
            if not receipt["ok"] and evidence.native_trace == "required":
                print(json.dumps({"ok": False, "stop": "evidence_capture_error", "harness": caps.name,
                                  "error_kind": "evidence", "error": "required native trace was not exported"}))
                if not pending_exception:
                    return 2
        if checkpoint_failed:
            print(json.dumps({'ok':False,'stop':'checkpoint_capture_error','harness':caps.name,
                             'error_kind':'evidence','error':'required native checkpoint was not exported'}))
            if not pending_exception:return 2


if __name__ == "__main__":
    raise SystemExit(main())
