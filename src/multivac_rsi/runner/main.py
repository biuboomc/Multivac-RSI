"""Container entrypoint for the multivac_rsi agent runner image."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from multivac_rsi.generation import PLATFORM_MOUNT_ROOT
from multivac_rsi.runner import ensure_all_surfaces, list_harnesses, load_harness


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

    The retries end at the session deadline (:class:`RunnerGate`): in
    tasr26idlesmoke-20261129n2-pass2 twenty of them ran ~2130 s past the last
    turn and ~14 min past the deadline. Made after the deadline -- the report's
    own read once the session is over -- it is one attempt of at most 30 s.
    """
    from multivac_rsi.runner.gate_wait import RunnerGate

    response = RunnerGate().call({"op": "eval.status"}, wait_s=60.0,
                                 retries=_retry_bound("RSI_GATE_STATUS_RETRIES"),
                                 backoff_s=_seconds("RSI_GATE_STATUS_BACKOFF_S", 5),
                                 past_deadline="once", label="eval.status")
    if not response.get("ok") or not isinstance(response.get("result"), dict):
        raise RuntimeError("cannot read authoritative evaluation progress from AgentGate")
    return response["result"]


def dump_worker_live_env(workdir: Path) -> tuple[Path, dict]:
    """Write redacted live-env evidence under ``workdir/.rsi/worker_live_env.json``.

    Post-run collect (pack1): copy from worker workdir
    ``.rsi/worker_live_env.json`` (or ``artifacts/worker_live_env.json`` fallback).
    Never writes secret values — only present/absent + public nail strings.
    """
    from multivac_rsi.runner.cli_glue import CliHarnessGlue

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
        import multivac_rsi as _rp

        multivac_rsi_file = str(getattr(_rp, "__file__", "") or "")
        multivac_rsi_version = str(getattr(_rp, "__version__", "") or "")
    except Exception:  # noqa: BLE001 — evidence must not crash runner
        multivac_rsi_file = ""
        multivac_rsi_version = ""
    payload = {
        "RSI_TURN_TIMEOUT_S": turn_raw,
        "RSI_CODEX_COMPUTE_HINT": hint_raw,
        "RSI_AGENT_GATE_present": bool(gate),
        "model_id": model_id,
        "api_key_set": api_key_set,
        "resolved_turn_timeout_s": resolved,
        "multivac_rsi_file": multivac_rsi_file,
        "multivac_rsi_version": multivac_rsi_version,
        # Where the command the Agent is told to type resolves in this image ("" = nowhere).
        "agent_command": shutil.which(AGENT_COMMAND) or "",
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
    from multivac_rsi.runner.cli_glue import CliHarnessGlue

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
            "CliHarnessGlue.turn_timeout_s() returned %r (stale multivac_rsi wheel / "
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
    from multivac_rsi.runner.engines import CodexHarness

    out = CodexHarness()._augment_prompt("nail-probe")
    if "FIRST tool actions" in out or "[multivac-rsi-compute]" in out:
        raise RuntimeError(
            "ENV_NAIL fail-closed: RSI_CODEX_COMPUTE_HINT=0 but CodexHarness "
            "still injects env-lease FIRST four-step (stale engines in image "
            "wheel). Rebuild root_v2 with --no-cache tip wheel; see "
            "docs/AGENT_RUNNER_IMAGE.md."
        )


#: The command the prompt and the skills tell the Agent to type.
AGENT_COMMAND = "multivac-rsi"
IMAGE_PREDATES_RENAME = (
    "this agent-runner image predates the rename: it has no `" + AGENT_COMMAND + "` command, so the Agent "
    "could not lease compute or call an evaluation (and whatever older command the image still has "
    "would run the code it was built with, not this checkout's). Rebuild the agent-runner image with "
    "this repository's wheel -- docker/agent-runner/wheels/multivac_rsi-*.whl, see "
    "docs/AGENT_RUNNER_IMAGE.md -- and name the new digest in the site profile.")
#: Set by the Host on the one transport that does not start this runner in an
#: image: ``agent.transport: local_process`` (multivac_rsi.agent_process). Absent
#: means an image -- every other launcher runs the runner inside a lease.
PLACEMENT_ENV = "RSI_AGENT_PLACEMENT"
LOCAL_PROCESS = "local_process"
LOCAL_PATH_LACKS_COMMAND = (
    "this session runs as a local process (agent.transport local_process), not in an image, and `"
    + AGENT_COMMAND + "` is not on the PATH it was started with, so the Agent could not lease compute or "
    "call an evaluation. Install this repository's wheel -- docker/agent-runner/wheels/multivac_rsi-*.whl -- "
    "into a virtual environment and name that environment's bin directory in agent.env.PATH. The launching "
    "shell's PATH is not enough when the site's controller_profile sets PATH again before the controller starts.")


def missing_agent_command(environ=None) -> tuple[str, str]:
    """What a session without the Agent's command is told: (the reason, the one-line stop error).

    The remedy depends on where the session runs: an image is rebuilt with this
    repository's wheel; a local process is given a PATH that has the command.
    Telling a local session to rebuild an image it does not have sends its
    operator to the wrong place.
    """
    placement = ((environ if environ is not None else os.environ).get(PLACEMENT_ENV) or "").strip()
    if placement == LOCAL_PROCESS:
        return LOCAL_PATH_LACKS_COMMAND, (AGENT_COMMAND + " is not on this local session's PATH; name the bin "
                                          "directory of a virtual environment that has this repository's wheel "
                                          "in agent.env.PATH")
    return IMAGE_PREDATES_RENAME, ("the agent-runner image predates the rename and has no " + AGENT_COMMAND
                                   + " command; rebuild it with this repository's wheel")


def assert_image_carries_the_agent_command() -> None:
    """Fail closed when a session with a gate runs in an image without the Agent's command.

    This runner comes from the runtime the Host stages ahead of the image's
    site-packages, so it starts in any image, however old. The command the
    Agent types does not: it is the console script of the wheel installed in
    the image. Nothing compared the two. An image built before the package was
    renamed has the old command and not this one, so the Agent's every lease
    and evaluation call fails with "command not found" -- loud to the Agent,
    invisible to the platform, which would record an ordinary session that
    happened to use no compute. A session without a gate has no such command
    to call and is not judged. A local process (no image at all) is held to
    the same command and told what applies to it (:func:`missing_agent_command`).
    """
    if not (os.environ.get("RSI_AGENT_GATE") or "").strip():
        return
    if shutil.which(AGENT_COMMAND) is None:
        raise RuntimeError("ENV_NAIL fail-closed: " + missing_agent_command()[0])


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
    from multivac_rsi.runner.session_liveness import at_rest, heartbeat_writer
    from multivac_rsi.runner.trace_evidence import snapshot_writer
    from multivac_rsi.runner.native_checkpoint import checkpoint_snapshot_writer
    snapshots = snapshot_writer(harness, session_id=session_id, workdir=workdir,
                                spec=evidence, secrets=sensitive)
    hook = at_rest(
        heartbeat_writer(session_id=session_id,
                         interval_s=int(_seconds("RSI_SESSION_HEARTBEAT_S", 60))),
        snapshots,
        checkpoint_snapshot_writer(harness, session_id=session_id, workdir=workdir,
                                   spec=evidence, secrets=sensitive),
    )
    # ``at_rest`` discards each hook's answer -- it has to, since one raising
    # must not stop the next -- so the snapshot writer's own counts are read
    # from here instead and travel in the session report.
    if hook is not None:
        hook.snapshot_stats = getattr(snapshots, "stats", None)
    return hook


#: ``runner.identity.runner_identity`` measured at startup; on every session report.
_RUNNER_IDENTITY: dict | None = None


def _forget_runner_identity():
    global _RUNNER_IDENTITY
    _RUNNER_IDENTITY = None


def _with_snapshot_counts(report, hook, *, live=None, harness=None):
    """Put the periodic snapshot's own counts on the session report.

    A failing snapshot is not a failing session, so this changes no ``stop``
    and no ``ok``; it only means the Host record can say that evidence was
    being collected and was not arriving. The live chunks' counts
    (runner.live_stream) and DSH's events-file rewrites (runner.dsh_live_events)
    travel the same way, for the same reason.
    """
    report = dict(report)
    if _RUNNER_IDENTITY is not None:
        report.setdefault("runner_identity", dict(_RUNNER_IDENTITY))
    stats = getattr(hook, "snapshot_stats", None)
    if isinstance(stats, dict) and stats.get("requested"):
        report["trace_snapshots"] = dict(stats)
    if live is not None and live.stats.get("requested"):
        report["live_stream"] = dict(live.stats)
    rewrites = getattr(harness, "harness_events_rewrites", None) if harness is not None else None
    if isinstance(rewrites, dict):
        report["harness_events_rewrites"] = dict(rewrites)
    return report


def _live_stream(harness, *, session_id, workdir, evidence, sensitive, engine):
    """The session's live chunks (runner.live_stream), started; one that cannot start is counted, not raised."""
    from multivac_rsi.runner.live_stream import LiveStream
    return LiveStream(harness, session_id=session_id, workdir=workdir, spec=evidence,
                      secrets=sensitive, engine=engine).start()


def _optional_seconds(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number of seconds") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number of seconds")
    return value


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


def _pending_job_policy(raw: object = None) -> str:
    """How the runner handles pending background jobs between turns: 'async' or 'wait'."""
    value = raw if raw is not None else os.environ.get("RSI_PENDING_JOB_POLICY", "").strip()
    if value is None or (isinstance(value, str) and not value.strip()):
        return "async"
    if not isinstance(value, str) or value.strip().lower() not in {"async", "wait"}:
        raise ValueError("pending_job_policy / RSI_PENDING_JOB_POLICY must be 'async' or 'wait'")
    return value.strip().lower()


def _max_inflight_jobs(raw: object = None) -> int | None:
    """Optional concurrency cap on in-flight background jobs/evals before zero-token auto-park."""
    value = raw if raw is not None else os.environ.get("RSI_MAX_INFLIGHT_JOBS", "").strip()
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError("max_inflight_jobs / RSI_MAX_INFLIGHT_JOBS must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_inflight_jobs / RSI_MAX_INFLIGHT_JOBS must be a positive integer") from exc
    if parsed < 1:
        raise ValueError("max_inflight_jobs / RSI_MAX_INFLIGHT_JOBS must be a positive integer")
    return parsed



def _runner_memory_core_reader(*, gate=None):
    """Build a harness-agnostic RunnerGate-backed reader for compact core memory re-injection (#9)."""
    from multivac_rsi.runner.gate_wait import RunnerGate, gate_configured
    if gate is None and not gate_configured():
        return None
    active_gate = gate or RunnerGate()
    from multivac_rsi.agent_gate import PROBE_FIELD

    def read_core() -> str:
        try:
            resp = active_gate.call({"op": "mem.core", PROBE_FIELD: True}, wait_s=10.0, label="mem.core")
        except Exception:
            return ""
        if isinstance(resp, dict) and resp.get("ok"):
            res = resp.get("result")
            if isinstance(res, dict):
                return str(res.get("core_block") or "")
        return ""

    return read_core


def _runner_handle_probe(*, gate=None):
    """Build a RunnerGate-backed handle status probe for zero-token waits."""
    from multivac_rsi.runner.gate_wait import RunnerGate, gate_configured
    if gate is None and not gate_configured():
        return None
    active_gate = gate or RunnerGate()

    from multivac_rsi.agent_gate import PROBE_FIELD

    def probe(kind: str, identifier: str) -> dict:
        if kind == "eval":
            req = {"op": "eval.attempt_status", "attempt_id": identifier, PROBE_FIELD: True}
        elif kind == "train":
            req = {"op": "train.status", "job_id": identifier, PROBE_FIELD: True}
        elif kind == "infer":
            req = {"op": "infer.status", "job_id": identifier, PROBE_FIELD: True}
        elif kind == "lease":
            req = {"op": "lease.state", "id": identifier, PROBE_FIELD: True}
        else:
            return {"ok": False, "error": {"type": "ValueError", "code": "invalid", "message": f"unsupported handle kind: {kind}"}}
        try:
            return active_gate.call(req, wait_s=30.0, label=req["op"])
        except (RuntimeError, OSError) as error:
            return {"ok": False, "error": {"type": type(error).__name__, "code": "transient", "message": str(error)}}

    return probe


def _gate_call(request, gate=None):
    """One runner call on the gate; a lost connection is an answer, the session deadline is not."""
    from multivac_rsi.runner.gate_wait import RunnerGate
    try:
        return (gate or RunnerGate()).call(request, wait_s=120.0, label=str(request.get("op")))
    except (RuntimeError, OSError) as error:
        return {"ok": False, "error": {"type": type(error).__name__}}


def _layer_hold(sleep=time.sleep, *, session_deadline_at: float | None = None, clock=time.time):
    """For a base task run in a layer stack: hold after a finished round until the layers above release it.

    Returns None outside a stack (the gate reports no layer configured).
    """
    from multivac_rsi.runner.gate_wait import RunnerGate, SessionDeadline
    gate = RunnerGate(sleep=sleep)
    try:
        described = gate.call({"op": "layer.describe"}, wait_s=60.0, past_deadline="once")
    except (RuntimeError, OSError):
        return None
    if not described.get("ok") or (described.get("result") or {}).get("role") != "base":
        return None

    def call(request):
        # A lost connection is retried, as before -- but no longer forever: the
        # session deadline ends it (SessionDeadline), which ends the session.
        return gate.call(request, wait_s=120.0, retries=None, backoff_s=10.0, backoff_cap_s=10.0,
                         label=str(request.get("op")))

    def hold(stated=None):
        deadline = session_deadline_at if session_deadline_at is not None else _session_deadline_at()
        if deadline is not None and clock() >= deadline:
            raise SessionDeadline("session deadline passed before layer.turn_end")
        ended = call({"op": "layer.turn_end", **({"stated": stated} if stated else {})})
        if ended.get("ok") and ended["result"].get("end"):
            # The base run's idle bound is spent (``multivac_rsi.idle_boundary``).
            return {"stop": ended["result"]["end"], "idle": ended["result"].get("idle")}
        if not ended.get("ok"):
            return None
        result = ended["result"]
        if not result.get("hold"):
            if result.get("reset_session"):
                return {"notice": result.get("notice") or "", "reset_session": True}
            notice = result.get("notice") or ""
            return notice if str(notice).strip() else None
        round_, seq = ended["result"]["round"], ended["result"].get("seq")
        while True:
            if deadline is not None and clock() >= deadline:
                raise SessionDeadline("session deadline passed while waiting for layer release")
            response = call({"op": "layer.resume", "round": round_, "timeout": 45,
                             **({"seq": seq} if seq is not None else {})})
            if response.get("ok") and response["result"].get("released"):
                result = response["result"]
                if result.get("reset_session"):
                    return {"notice": result.get("notice") or "", "reset_session": True}
                return result.get("notice") or None
            if not response.get("ok"):
                if deadline is not None:
                    left = deadline - clock()
                    if left <= 0:
                        raise SessionDeadline("session deadline passed while waiting for layer release")
                    sleep(min(10.0, left))
                else:
                    sleep(10)
    return hold


def _loop_positions():
    """Mixed mode: a gate call when this run's configured loop hands the session positions.

    Returns None when the gate reports no such loop (every run without one).
    """
    from multivac_rsi.runner.gate_wait import RunnerGate
    gate = RunnerGate()
    try:
        described = gate.call({"op": "loop.describe"}, wait_s=60.0, past_deadline="once")
    except (RuntimeError, OSError):
        return None
    result = described.get("result") or {}
    if not described.get("ok") or result.get("mode") != "session_positions":
        return None
    call_fn = lambda request: _gate_call(request, gate)
    call_fn.opening_sent = bool(result.get("opening_sent"))
    return call_fn


def _write_private_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream)
        stream.write("\n")


def _startup_exit(workdir: Path, *, session_id: str, harness: str | None, stop: str,
                  error: str, **fields) -> int:
    """End a runner whose harness session never started, with the cause on record.

    Four runs (epfl6-single-20261104j among them) ended in the runner before
    any session existed -- "unknown harness 'claude-code'" from a wheel without
    entry points, "harness not open source", a settings file that would not
    parse. Those exits returned before the evidence ``finally`` and wrote no
    receipt, so the Host got FileNotFoundError fetching it and the run was
    recorded as an evidence failure. Here the cause is printed as the session's
    report and both evidence receipts are written saying no native session
    ever existed, so the Host keeps the startup error as the stop.
    """
    print(json.dumps({"ok": False, "stop": stop, "harness": harness, "error_kind": "startup",
                      "error": error, **fields}, ensure_ascii=False), flush=True)
    from multivac_rsi.runner.native_checkpoint import RECEIPT_REL as CHECKPOINT_RECEIPT
    from multivac_rsi.runner.trace_evidence import RECEIPT_REL
    receipt = {"ok": False, "engine": harness, "session_id": session_id, "native_session": False,
               "startup_stop": stop, "reason": "runner ended before the harness session started"}
    for relative in (RECEIPT_REL, CHECKPOINT_RECEIPT):
        try:
            _write_private_json(workdir / relative, receipt)
        except OSError:
            pass
    return 2


def _native_sources(harness, session_id: str):
    """The harness's native sources for this session; None when they cannot be listed."""
    try:
        return tuple(harness.trace_sources(session_id))
    except Exception:
        return None


def _redacted(text: str, secrets) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text[:300]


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
    p.add_argument("--export-native-trace", action="store_true",
                   help="export the running session's native trace beside it and exit (controller stop)")
    p.add_argument("--resume-checkpoint", default=os.environ.get("RSI_RESUME_CHECKPOINT"),
                   help="path to a validated native checkpoint tar.gz archive to restore before start")
    args = p.parse_args(argv)
    if args.harness:
        # The engine this process resolved to, back where everything that is
        # not handed it explicitly looks for it. ``--harness`` already defaults
        # *from* this variable, so the only case this changes is the one that
        # was wrong: an engine selected on the command line while the
        # environment named another or named none, where
        # ``generation_limits.resolve_max_tokens`` would then read another
        # engine's allowance name or fall back to the platform's.
        os.environ["RSI_HARNESS"] = args.harness

    if args.list:
        print(json.dumps({"harnesses": list_harnesses()}, ensure_ascii=False))
        return 0

    workdir = Path(args.workdir)
    if args.export_native_trace:
        return _export_native_trace_only(args, workdir)
    if args.init_surfaces:
        from multivac_rsi.harness_engine import harness_engine_names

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
        return _startup_exit(workdir, session_id=args.session_id, harness=args.harness,
                             stop="configuration_error", error="worker live environment could not be recorded")
    print(live_env_stdout_line(live_payload), flush=True)
    try:
        assert_pack1_nails_effective()
    except RuntimeError as e:
        print(json.dumps({"ok": False, "error": str(e)}), file=sys.stderr)
        return _startup_exit(workdir, session_id=args.session_id, harness=args.harness,
                             stop="configuration_error", error="worker policy nails are not effective")
    try:
        assert_image_carries_the_agent_command()
    except RuntimeError as e:
        print(json.dumps({"ok": False, "error": str(e)}), file=sys.stderr)
        return _startup_exit(workdir, session_id=args.session_id, harness=args.harness,
                             stop="configuration_error", error=missing_agent_command()[1])

    from multivac_rsi.gate_relay import worker_tool_gate_transport
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, credential_values
    from contextlib import ExitStack
    try:
        evidence = AgentEvidenceSpec.from_worker_env(os.environ)
    except (TypeError, ValueError):
        return _startup_exit(workdir, session_id=args.session_id, harness=args.harness,
                             stop="evidence_configuration_error", error="evidence configuration is invalid")
    sensitive = credential_values(os.environ)  # Before the relay removes the upstream token.
    with ExitStack() as resources:
        transport = os.environ.get("RSI_AGENT_TOOL_GATE_TRANSPORT", "direct")
        try:
            resources.enter_context(worker_tool_gate_transport(transport))
        except (ValueError, RuntimeError, OSError):
            return _startup_exit(workdir, session_id=args.session_id, harness=args.harness,
                                 stop="gate_transport_error", error="worker tool Gate transport could not initialize",
                                 error_kind="infrastructure")
        # Whether the Gate can tell this runner's calls from the Agent's
        # (runner.identity); measured once the token is out of the env.
        global _RUNNER_IDENTITY
        try:
            from multivac_rsi.runner.identity import runner_identity
            _RUNNER_IDENTITY = runner_identity(transport)
        except Exception as error:  # noqa: BLE001 - unmeasured is not protected
            _RUNNER_IDENTITY = {"runner_identity": "unmeasured", "error_type": type(error).__name__}
        # This session's measurement only: cleared when the session's resources close.
        resources.callback(_forget_runner_identity)
        return _run_harness(args, workdir, evidence=evidence, sensitive=sensitive)


def _run_harness(args, workdir, *, evidence=None, sensitive=()):
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
    evidence = evidence or AgentEvidenceSpec(native_trace="disabled")
    session_id = getattr(args, "session_id", None)

    def startup_exit(stop, error, name=args.harness, **fields):
        return _startup_exit(Path(workdir), session_id=session_id, harness=name, stop=stop,
                             error=error, **fields)

    try:
        harness = load_harness(args.harness)
        caps = harness.capabilities()
    except Exception as error:
        return startup_exit("configuration_error", _redacted(str(error), sensitive),
                            error_type=type(error).__name__)
    if evidence.native_trace == "required" and not getattr(caps, "native_trace_export", False):
        return startup_exit("evidence_capability_error", "harness does not declare native trace export", caps.name)
    if evidence.native_checkpoint == 'required' and not getattr(caps, "native_checkpoint_export", False):
        return startup_exit("checkpoint_capability_error", "harness has no native checkpoint", caps.name)
    from multivac_rsi.runner.harness import accepted_proprietary_harnesses, require_open_source
    try:
        require_open_source(caps, accepted=accepted_proprietary_harnesses(os.environ))
    except ValueError:
        print(json.dumps({"ok": False, "error": "harness not open source", "name": caps.name}), file=sys.stderr)
        return startup_exit("configuration_error", "harness not open source", caps.name)
    try:
        start_cfg = _start_config(args, workdir=workdir)
    except Exception as error:
        return startup_exit("configuration_error", _redacted(str(error), sensitive), caps.name,
                            error_type=type(error).__name__)
    if start_cfg.get("resume_checkpoint"):
        try:
            from multivac_rsi.runner.native_checkpoint import restore_native_checkpoint
            from multivac_rsi.runner.workspace import HarnessSurface
            restore_env = dict(os.environ)
            if caps.name == "dsh" and "RSI_HARNESS_PROFILE" not in restore_env:
                restore_env["RSI_HARNESS_PROFILE"] = str(
                    HarnessSurface(Path(workdir), "dsh", mount_root=start_cfg.get("mount_root")).paths.profile
                )
            restored = restore_native_checkpoint(
                Path(str(start_cfg["resume_checkpoint"])),
                harness=harness,
                workdir=Path(workdir),
                session_id=session_id,
                env=restore_env,
                max_bytes=evidence.max_bytes,
                secrets=sensitive,
                overwrite=True,
            )
            if "native_session_restore" not in start_cfg and isinstance(restored.get("binding"), dict):
                start_cfg["native_session_restore"] = dict(restored["binding"])
            start_cfg["_restored_from_checkpoint"] = True
        except Exception as error:
            return startup_exit("checkpoint_restore_error", _redacted(str(error), sensitive), caps.name,
                                error_type=type(error).__name__)
    try:
        harness.start(workdir=workdir, config=start_cfg)
    except Exception as error:
        try:
            harness.stop()
        except Exception:
            pass
        return startup_exit("harness_start_error", _redacted(str(error), sensitive), caps.name,
                            error_type=type(error).__name__)
    return _run_started(harness, caps, args, workdir, start_cfg, evidence=evidence, sensitive=sensitive)


def _start_config(args, *, workdir: Path | None = None) -> dict:
    """The harness start configuration from the runner's environment."""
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
        from multivac_rsi.agent_driver import AgentDriverSpec
        # Startup configuration is the selected contract. Compatibility aliases
        # must not rebuild a subset or override its declared protocol.
        start_cfg["agent_driver"] = AgentDriverSpec(**start_cfg["agent_driver"]).to_dict()
    elif driver_base:
        from multivac_rsi.agent_driver import AgentDriverSpec
        driver_env = {**os.environ, "RSI_AGENT_TIMEOUT_S": os.environ.get("RSI_AGENT_TIMEOUT_S", "7200")}
        start_cfg["agent_driver"] = AgentDriverSpec.from_env(driver_env).to_dict()
    if workdir is not None:
        rsi_dir = Path(workdir) / ".rsi"
        if rsi_dir.is_symlink():
            raise ValueError("staged .rsi directory cannot be a symlink")
        staged_start = rsi_dir / "start.json"
        if staged_start.is_symlink():
            raise ValueError("staged .rsi/start.json cannot be a symlink")
        if staged_start.is_file():
            staged_doc = json.loads(staged_start.read_text(encoding="utf-8"))
            if not isinstance(staged_doc, dict):
                raise ValueError("staged .rsi/start.json must be an object")
            if (
                "opening_sent" in staged_doc
                and "opening_sent" not in start_cfg
                and not start_cfg.get("native_resume_input")
            ):
                start_cfg["opening_sent"] = bool(staged_doc["opening_sent"])
            if staged_doc.get("native_session_restore") is not None and "native_session_restore" not in start_cfg:
                start_cfg["native_session_restore"] = staged_doc["native_session_restore"]
            if (
                "fresh_session" in staged_doc
                and "fresh_session" not in start_cfg
                and not start_cfg.get("native_session_restore")
            ):
                start_cfg["fresh_session"] = bool(staged_doc["fresh_session"])
            if (
                staged_doc.get("fresh_session_recovery") is not None
                and "fresh_session_recovery" not in start_cfg
                and start_cfg.get("fresh_session")
            ):
                if not isinstance(staged_doc["fresh_session_recovery"], dict):
                    raise ValueError("staged .rsi/start.json fresh_session_recovery must be an object")
                start_cfg["fresh_session_recovery"] = staged_doc["fresh_session_recovery"]
            if (
                staged_doc.get("resume_checkpoint") is not None
                and "resume_checkpoint" not in start_cfg
                and not start_cfg.get("fresh_session")
            ):
                start_cfg["resume_checkpoint"] = str(staged_doc["resume_checkpoint"])
            if staged_doc.get("pending_job_policy") is not None and "pending_job_policy" not in start_cfg:
                start_cfg["pending_job_policy"] = staged_doc["pending_job_policy"]
            if staged_doc.get("max_inflight_jobs") is not None and "max_inflight_jobs" not in start_cfg:
                start_cfg["max_inflight_jobs"] = staged_doc["max_inflight_jobs"]
    cli_resume_ckpt = getattr(args, "resume_checkpoint", None) or os.environ.get("RSI_RESUME_CHECKPOINT")
    if cli_resume_ckpt and "resume_checkpoint" not in start_cfg and not start_cfg.get("fresh_session"):
        start_cfg["resume_checkpoint"] = str(cli_resume_ckpt)
    elif (
        workdir is not None
        and "resume_checkpoint" not in start_cfg
        and "native_session_restore" not in start_cfg
        and not start_cfg.get("fresh_session")
    ):
        staged_ckpt = Path(workdir) / ".rsi" / "resume_checkpoint.tar.gz"
        if staged_ckpt.is_file() and not staged_ckpt.is_symlink():
            start_cfg["resume_checkpoint"] = str(staged_ckpt)
    return start_cfg


def _run_started(harness, caps, args, workdir, start_cfg, *, evidence, sensitive):
    # Prepare fresh native session before wrapping with turn_watch so the
    # harness rotates/resets prior state before turn 0 begins.
    if start_cfg.get("fresh_session") and start_cfg.get("native_session_restore") is None:
        prep = getattr(harness, "prepare_fresh_session", None)
        if callable(prep):
            try:
                prep(args.session_id)
            except Exception as error:
                try:
                    harness.stop()
                except Exception:
                    pass
                return _startup_exit(
                    Path(workdir),
                    session_id=getattr(args, "session_id", None),
                    harness=caps.name,
                    stop="harness_start_error",
                    error=_redacted(str(error), sensitive),
                    error_type=type(error).__name__,
                )
    # Every turn runs under the configured turn bound (multivac_rsi.runner.turn_watch):
    # a turn whose processes go silent ends with a report instead of holding
    # the lease until the wall, as v02acc-g2-pi-epfl6-20261112a did for ten hours.
    from multivac_rsi.runner.session_liveness import heartbeat_writer
    from multivac_rsi.runner.turn_watch import watched
    harness = watched(harness, beat=heartbeat_writer(
        session_id=args.session_id, interval_s=int(_seconds("RSI_SESSION_HEARTBEAT_S", 60))))
    live = _live_stream(harness, session_id=args.session_id, workdir=workdir, evidence=evidence,
                        sensitive=sensitive, engine=caps.name)
    try:
        from multivac_rsi.initialization import load_opening_brief, prepare_turn_prompt, write_opening_brief

        # Product hard step: always materialize + inject opening brief as first
        # user content for this runner process (names .rsi/inventory.json).
        # A task package may stage a scoped opening brief before the harness
        # starts. Keep it; the generic brief is only a fallback.
        if load_opening_brief(workdir) is None:
            write_opening_brief(workdir, engine_id=args.harness)
        raw_prompt = args.prompt if args.prompt is not None else os.environ.get("RSI_PROMPT")
        inventory_path = workdir / ".rsi" / "inventory.json"
        inventory = {}
        if inventory_path.is_file():
            try:
                inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                inventory = {}
        iteration_raw = start_cfg.get("iteration_stop", inventory.get("iteration_stop") if isinstance(inventory, dict) else None)
        layer_role = (inventory.get("layer") or {}).get("role") if isinstance(inventory, dict) else None
        layer_opening_sent = bool(start_cfg.get("opening_sent", False))
        if start_cfg.get('native_session_restore') is not None:
            prompt = start_cfg.get('native_resume_input')
            if not isinstance(prompt, str) or not prompt.strip():
                if layer_role == "layer" and layer_opening_sent:
                    prompt = ""
                elif start_cfg.get("_restored_from_checkpoint"):
                    prompt = (
                        "Session restored from attempt checkpoint. Inspect your workspace and "
                        "current evaluation status, then continue research from this point."
                    )
                else:
                    raise ValueError('native continuation requires its original recorded input')
        else:
            prompt = prepare_turn_prompt(workdir, raw_prompt, engine_id=args.harness)
            recovery_ctx = start_cfg.get("fresh_session_recovery")
            if (
                start_cfg.get("fresh_session")
                and isinstance(recovery_ctx, dict)
                and recovery_ctx.get("kind") == "leaf_worker_lease_lost"
            ):
                attempt_no = recovery_ctx.get("attempt", 1)
                recovery_note = (
                    f"[Worker Lease Recovery #{attempt_no}] Your previous worker container was reclaimed "
                    "by the cluster scheduler and replaced on the same retained workspace. All prior "
                    "workspace files/edits, evaluation history, and any in-flight training or evaluation "
                    "jobs have been preserved. First check eval.status, train.status, and your workspace "
                    "files, then continue optimizing without repeating finished work."
                )
                prompt = (recovery_note + "\n\n" + prompt) if prompt else recovery_note
        pending_job_policy = _pending_job_policy(
            start_cfg.get(
                "pending_job_policy",
                inventory.get("pending_job_policy") if isinstance(inventory, dict) else None,
            )
        )
        max_inflight_jobs = _max_inflight_jobs(
            start_cfg.get(
                "max_inflight_jobs",
                inventory.get("max_inflight_jobs") if isinstance(inventory, dict) else None,
            )
        )
        if pending_job_policy == "wait" and layer_role != "layer":
            serial_notice = (
                "[platform notice] Strict serial wait mode (pending_job_policy=wait) is active. "
                "After submitting a train, infer, or async eval job, do NOT poll wait/status in a "
                "shell loop inside your turn. Immediately write .rsi/agent_next.json with "
                '{"wait_for": ["train:<job_id>"], "prompt": "<your next step>"} '
                "(or eval:<attempt_id> / infer:<job_id> / lease:<lease_id>) and end your turn "
                "so the runner waits at zero token cost until the job finishes."
            )
            prompt = (prompt + "\n\n" + serial_notice) if prompt else serial_notice
        if layer_role == "layer":
            from multivac_rsi.runner.own_loop import (
                layer_fresh_session_recovery_notice,
                run_layer_session,
            )
            if start_cfg.get("native_session_restore") is None and start_cfg.get("fresh_session"):
                notice = layer_fresh_session_recovery_notice(start_cfg.get("fresh_session_recovery"))
                prompt = f"{prompt}\n\n{notice}" if prompt else notice
            _layer_snapshot = _at_rest_hooks(harness, session_id=args.session_id,
                                             workdir=workdir, evidence=evidence,
                                             sensitive=sensitive)
            report = run_layer_session(
                harness, prompt=prompt, workdir=workdir, session_id=args.session_id,
                call=_gate_call,
                session_deadline_at=_session_deadline_at(),
                after_turn=_layer_snapshot,
                provider_refusal_retries=_provider_refusal_retries(),
                driver_retries=_retry_bound("RSI_DRIVER_RETRIES"),
                driver_backoff_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_S", 5),
                driver_backoff_cap_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_CAP_S", 60),
                driver_stall_activations=_retry_bound("RSI_DRIVER_STALL_ACTIVATIONS"),
                driver_retry_max_wall_s=_optional_seconds("RSI_LAYER_DRIVER_RETRY_WALL_S"),
                opening_sent=layer_opening_sent,
            )
            ok = report.get("stop") == "lower_finished"
            report = _with_snapshot_counts(report, _layer_snapshot, live=live, harness=harness)
            print(json.dumps({"ok": ok, "harness": caps.name, **report}, ensure_ascii=False))
            return 0 if ok else 1
        if iteration_raw:
            from multivac_rsi.iteration_stop import IterationStop

            stop = IterationStop.from_mapping(iteration_raw)
            select_loop_mode(inventory, configured_ownership=start_cfg.get("loop_ownership"))
            from multivac_rsi.runner.own_loop import (LOOP_FINISHED_NOTICE, empty_turn_backoff_for,
                                                 run_owned_session, run_position_session)
            _trace_snapshot = _at_rest_hooks(harness, session_id=args.session_id,
                                             workdir=workdir, evidence=evidence,
                                             sensitive=sensitive)
            positions = _loop_positions()
            loop_part = None
            if positions is not None:
                loop_part = run_position_session(
                    harness, prompt=prompt, workdir=workdir, session_id=args.session_id,
                    call=positions, session_deadline_at=_session_deadline_at(),
                    after_turn=_trace_snapshot,
                    driver_retries=_retry_bound("RSI_DRIVER_RETRIES"),
                    driver_backoff_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_S", 5),
                    driver_backoff_cap_s=_seconds("RSI_DRIVER_RETRY_BACKOFF_CAP_S", 60),
                    opening_sent=bool(getattr(positions, "opening_sent", False)),
                )
                if loop_part.get("opening_delivered"):
                    prompt = LOOP_FINISHED_NOTICE
                else:
                    prompt = prompt + "\n\n" + LOOP_FINISHED_NOTICE
            if loop_part is not None and (loop_part.get("stop") != "loop_finished"
                                          or loop_part.get("selected")):
                # The session ended inside the loop, or the loop selected: no
                # free research follows.
                report = {**loop_part, "stop": ("selected" if loop_part.get("stop") == "loop_finished"
                                                else loop_part["stop"]),
                          "loop_positions": dict(loop_part)}
                try:
                    report["completed_attempts"] = int(owned_progress_from_gate().get("completed_attempts") or 0)
                except Exception:
                    report["completed_attempts"] = None
            else:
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
                    layer_hold=_layer_hold(session_deadline_at=_session_deadline_at()),
                    after_turn=_trace_snapshot,
                    empty_turn_backoff=empty_turn_backoff_for(stop),
                    handle_probe=_runner_handle_probe(),
                    handle_poll_s=_seconds("RSI_HANDLE_POLL_S", 15.0) or 15.0,
                    pending_job_policy=pending_job_policy,
                    max_inflight_jobs=max_inflight_jobs,
                    memory_core_reader=_runner_memory_core_reader(),
                )
                if loop_part is not None:
                    report = {**report, "loop_positions": dict(loop_part)}
                if report.get("stop") == "session_time" and "completed_attempts" not in report:
                    # Ended inside a runner wait on the gate (runner.gate_wait): the
                    # count is read once more, after the session.
                    try:
                        report["completed_attempts"] = int(
                            owned_progress_from_gate().get("completed_attempts") or 0)
                    except Exception:
                        report["completed_attempts"] = None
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
            report = _with_snapshot_counts(report, _trace_snapshot, live=live, harness=harness)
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
        live.stop()
        harness.stop()
        checkpoint_failed = False
        # A session that never produced native data has nothing to export, and
        # failing it for that replaced its own stop: nine runs (for example
        # layered2-loop-epfl6-20261109b, a layer whose lower run failed before
        # its first turn, stop "lower_finished") were recorded as
        # "checkpoint_capture_error". The receipts say so instead, and the
        # session's own report stays the last report line.
        sources = _native_sources(harness, args.session_id) if evidence.native_trace != "disabled" or evidence.native_checkpoint != "disabled" else None
        if evidence.native_checkpoint != 'disabled':
            from multivac_rsi.runner.native_checkpoint import ARCHIVE_REL as CHECKPOINT_ARCHIVE, RECEIPT_REL as CHECKPOINT_RECEIPT, export_native_checkpoint
            try:
                if not getattr(caps, "native_checkpoint_export", False):
                    # Declared: this engine has no native checkpoint. Not attempted, not failed.
                    checkpoint = {'ok': True, 'status': 'not_applicable', 'engine': caps.name,
                                  'session_id': args.session_id,
                                  'reason': 'engine does not export native checkpoints'}
                else:
                    checkpoint = export_native_checkpoint(harness, session_id=args.session_id,
                        destination=workdir/CHECKPOINT_ARCHIVE,max_bytes=evidence.max_bytes,secrets=sensitive)
            except Exception as error:
                checkpoint = {'ok':False,'engine':caps.name,'session_id':args.session_id,
                    'error_type':type(error).__name__,'reason':'native checkpoint export failed'}
                if _os_error_text(error):
                    checkpoint['error'] = _os_error_text(error)
                if sources is not None and not any(source.kind == 'native_jsonl' for source in sources):
                    checkpoint['native_session'] = False
            path=workdir/CHECKPOINT_RECEIPT;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',encoding='utf-8') as output:
                os.chmod(path,0o600);json.dump(checkpoint,output);output.write('\n')
            checkpoint_failed = (not checkpoint['ok'] and evidence.native_checkpoint == 'required'
                                 and checkpoint.get('native_session') is not False)
        if evidence.native_trace != "disabled":
            receipt = _write_native_trace(harness, caps, session_id=args.session_id, workdir=workdir,
                                          evidence=evidence, sensitive=sensitive, sources=sources)
            if not receipt["ok"] and evidence.native_trace == "required" and receipt.get("native_session") is not False:
                print(json.dumps({"ok": False, "stop": "evidence_capture_error", "harness": caps.name,
                                  "error_kind": "evidence", "error": "required native trace was not exported"}))
                if not pending_exception:
                    return 2
        if checkpoint_failed:
            print(json.dumps({'ok':False,'stop':'checkpoint_capture_error','harness':caps.name,
                             'error_kind':'evidence','error':'required native checkpoint was not exported'}))
            if not pending_exception:return 2


def _write_native_trace(harness, caps, *, session_id, workdir, evidence, sensitive, sources) -> dict:
    """Export the session's native trace and write its receipt; never raises for an export failure."""
    from multivac_rsi.runner.trace_evidence import ARCHIVE_REL, RECEIPT_REL, TraceEvidenceError, export_native_trace
    try:
        receipt = export_native_trace(harness, session_id=session_id, destination=Path(workdir) / ARCHIVE_REL,
                                      spec=evidence, secrets=sensitive)
    except Exception as error:
        receipt = {"ok": False, "engine": caps.name, "session_id": session_id,
                   "error_type": type(error).__name__, "reason": "native session export failed"}
        if isinstance(error, TraceEvidenceError):
            # Its messages are fixed text naming the failed check, never values.
            receipt["error"] = str(error)
        elif _os_error_text(error):
            # aisle-pka-smoke-20261117b failed here with a bare
            # PermissionError; the errno says which access failed.
            receipt["error"] = _os_error_text(error)
        if sources == ():
            receipt["native_session"] = False
    path = Path(workdir) / RECEIPT_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        json.dump(receipt, stream)
        stream.write("\n")
    return receipt


def _export_native_trace_only(args, workdir) -> int:
    """Export a session's native trace while that session's runner is still running.

    The controller runs this beside the session when an operator stops the run
    (``agent_cpu``): the session's own end-of-session export would only run
    after the lease is gone. It reads the session's append-only files and
    starts nothing -- no harness, no Gate, no model. It writes the same
    archive and receipt the session end does, so the same retention reads them.
    """
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, credential_values
    try:
        evidence = AgentEvidenceSpec.from_worker_env(os.environ)
        harness = load_harness(args.harness)
        caps = harness.capabilities()
        if evidence.native_trace == "disabled" or not getattr(caps, "native_trace_export", False):
            print(json.dumps({"ok": False, "export": "native_trace", "stop": "not_applicable"}))
            return 1
        harness.attach_for_export(workdir=workdir, config=_start_config(args))
    except Exception as error:
        print(json.dumps({"ok": False, "export": "native_trace", "stop": "export_configuration_error",
                          "error_type": type(error).__name__}))
        return 2
    receipt = _write_native_trace(harness, caps, session_id=args.session_id, workdir=workdir, evidence=evidence,
                                  sensitive=credential_values(os.environ),
                                  sources=_native_sources(harness, args.session_id))
    print(json.dumps({"ok": bool(receipt.get("ok")), "export": "native_trace", "harness": caps.name}))
    return 0 if receipt.get("ok") else 1


def _os_error_text(error):
    """An OS error's errno name and text, without its paths; None for anything else."""
    import errno as errno_names
    if not isinstance(error, OSError) or not isinstance(error.errno, int):
        return None
    name = errno_names.errorcode.get(error.errno, "errno %d" % error.errno)
    return "%s: %s while exporting the native session" % (name, error.strerror or "")


if __name__ == "__main__":
    raise SystemExit(main())
