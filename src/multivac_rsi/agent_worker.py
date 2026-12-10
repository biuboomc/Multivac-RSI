"""Configured Compute transport: one worker session, no Host research loop."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import secrets
import tempfile
import uuid

from multivac_rsi.agent_cpu import (container_gate_endpoint, failure_stage, finalize_context_of,
                                    run_agent_cpu_worker, session_failure_stop)
from multivac_rsi.agent_process import AgentProcessSpec, DRIVER_CREDENTIAL_ENV, bind_agent_runtime_authority, configured_agent_env, finish_session, session_report
from multivac_rsi.compute.lease import Role
from multivac_rsi.compute.backend import NetworkMode


def compute_worker_engine_env(harness, env):
    """``env`` with the selected engine's Compute-worker defaults under it; explicit values win.

    The defaults are the engine's own declaration
    (:func:`multivac_rsi.harness_engine.compute_worker_env`), not a table here.
    """
    from multivac_rsi.harness_engine import compute_worker_env
    return {**compute_worker_env(str(harness)), **dict(env)}


def run_configured_worker(host, spec: AgentProcessSpec, worker, *, stage_dir: Path, on_ready=None,
                          on_reacquired=None, on_replacing=None, on_session_replacing=None,
                          on_recovery_exhausted=None, recovery_clock=None,
                          session_recovery_window_limit=None, session_recovery_window_s=None,
                          session_recovery_max_total=None, session_activation_max_retries=None,
                          continuation=None, finalize_context=None, opening_sent: bool = False,
                          unresponsive_timeout_s=None, is_worker_live=None, fast_fail_probe=None):
    from multivac_rsi.driver_transport import configured_driver_transport
    with configured_driver_transport(host,spec,worker=worker) as binding:
        return _run_configured_worker(host,binding.spec,worker,stage_dir=stage_dir,on_ready=on_ready,
            on_reacquired=on_reacquired,on_replacing=on_replacing,on_session_replacing=on_session_replacing,
            on_recovery_exhausted=on_recovery_exhausted,recovery_clock=recovery_clock,
            session_recovery_window_limit=session_recovery_window_limit,
            session_recovery_window_s=session_recovery_window_s,
            session_recovery_max_total=session_recovery_max_total,
            session_activation_max_retries=session_activation_max_retries,
            finalize_context=finalize_context,continuation=continuation,credential_override=binding.credential,
            opening_sent=opening_sent,unresponsive_timeout_s=unresponsive_timeout_s,
            is_worker_live=is_worker_live, fast_fail_probe=fast_fail_probe)


def _run_configured_worker(host, spec: AgentProcessSpec, worker, *, stage_dir: Path,on_ready=None,
                           on_reacquired=None,on_replacing=None,on_session_replacing=None,
                           on_recovery_exhausted=None,recovery_clock=None,
                           session_recovery_window_limit=None,session_recovery_window_s=None,
                           session_recovery_max_total=None,session_activation_max_retries=None,
                           continuation=None,credential_override=None,finalize_context=None,
                           opening_sent: bool = False,unresponsive_timeout_s=None,is_worker_live=None,fast_fail_probe=None):
    if continuation is not None:
        # An explicit recovery episode must retain its successor state too.
        spec=replace(spec,evidence=replace(spec.evidence,native_checkpoint='required'))
    lease_role = Role(worker.get("role", "agent"))
    if lease_role not in {Role.AGENT, Role.WORKER}:
        raise ValueError("configured Agent runtime role must be agent or worker")
    if host.gateway.task.roles[lease_role].network is not NetworkMode.OPEN:
        raise ValueError("configured driver and TCP Gate require a connected runtime role")
    env = configured_agent_env(spec,credential_override=credential_override)
    env = compute_worker_engine_env(spec.harness, env)
    bind_agent_runtime_authority(host, env)
    if continuation is not None:
        runtime=json.loads(env['RSI_AGENT_RUNTIME_CONFIG'])
        runtime['native_session_restore']=continuation['binding']
        runtime['native_resume_input']=continuation['prompt']
        runtime['opening_sent']=False
        env['RSI_AGENT_RUNTIME_CONFIG']=json.dumps(runtime)
    elif opening_sent:
        runtime=json.loads(env['RSI_AGENT_RUNTIME_CONFIG'])
        runtime['opening_sent']=True
        env['RSI_AGENT_RUNTIME_CONFIG']=json.dumps(runtime)
    env["RSI_AGENT_TOOL_GATE_TRANSPORT"] = worker.get("tool_gate_transport", "unix_relay")
    token = secrets.token_urlsafe(32)
    socket_path = Path(tempfile.gettempdir()) / ("multivac-rsi-" + uuid.uuid4().hex + ".sock")
    if (env.get("RSI_PENDING_JOB_POLICY") or "").strip():
        host.bind_pending_job_policy(env["RSI_PENDING_JOB_POLICY"])
    if (env.get("RSI_MAX_INFLIGHT_JOBS") or "").strip():
        host.bind_max_inflight_jobs(env["RSI_MAX_INFLIGHT_JOBS"])
    host.start_agent_gate(socket_path, listen_tcp=worker["gate"]["listen"], token=token, unix_socket=False)
    endpoint = container_gate_endpoint(host._agent_gate.tcp_endpoint,
                                      advertise_host=worker["gate"]["advertise_host"])
    evidence = (Path(continuation['episode'])/'agent_process') if continuation is not None else host.run_dir/'agent_process'
    evidence.mkdir(exist_ok=True)
    journal = host.trajectory_journal()
    # The image is recorded here because this is what knows it. A session that
    # ends "harness_not_installed" says which engine and which binaries it
    # looked for and cannot say what it was running on; the two facts are one
    # event apart under the same session_id. local_process has no image to name
    # and names none (agent_process: "the runner's refusals name a PATH to fix").
    journal.append("agent_session_start", session_id=spec.session_id, harness=spec.harness,
                   driver_model=spec.driver.model, initiator="platform", research_owner="agent",
                   transport="compute_worker", image=worker["image"])
    if continuation is not None:
        journal.append('agent_runtime_recreated',session_id=spec.session_id,
            checkpoint_sha256=continuation['checkpoint_sha256'],episode=Path(continuation['episode']).name,
            live_reattachment=False)
    journal.append("agent_runtime_role", session_id=spec.session_id, role=lease_role.value,
                   network="open", initiator="configured_transport")
    try:
        continuation_args={'stage_metadata_only':True} if continuation is not None else {}
        result = run_agent_cpu_worker(
            host.host_compute(), prompt="Read .rsi/opening_brief.md and pursue the configured task.",
            timeout_s=spec.timeout_s, harness=spec.harness, python=spec.python,
            session_id=spec.session_id, workdir=worker["workdir"], image=worker["image"],
            env=env, gate_endpoint=endpoint, gate_token=token, stage_dir=stage_dir,
            evidence_dir=evidence, require_live_env=True,
            runtime_source_root=continuation['runtime_source_root'] if continuation is not None else worker.get("runtime_source_root"), on_ready=on_ready,
            native_evidence=spec.evidence, artifacts_resolve=getattr(getattr(host, "artifacts", None), "resolve", None),
            lease_role=lease_role, session_grace_s=spec.session_grace_s,
            session_inactivity_timeout_s=spec.session_inactivity_s or 0,
            inactivity_required=spec.inactivity_timeout_s is not None,
            on_session_deadline=host._agent_gate.set_session_deadline,
            # A worker lost between the task setup and the session is replaced
            # once, and only when these two say the run can take a fresh lease
            # (agent_cpu._ReadyOnce).
            on_reacquired=on_reacquired, on_replacing=on_replacing,
            on_session_replacing=on_session_replacing,
            **({'on_recovery_exhausted': on_recovery_exhausted} if on_recovery_exhausted is not None else {}),
            **({'recovery_clock': recovery_clock} if recovery_clock is not None else {}),
            **({'session_recovery_window_limit': session_recovery_window_limit} if session_recovery_window_limit is not None else {}),
            **({'session_recovery_window_s': session_recovery_window_s} if session_recovery_window_s is not None else {}),
            **({'session_recovery_max_total': session_recovery_max_total} if session_recovery_max_total is not None else {}),
            **({'session_activation_max_retries': session_activation_max_retries} if session_activation_max_retries is not None else {}),
            finalize_context=finalize_context,
            unresponsive_timeout_s=unresponsive_timeout_s,
            is_worker_live=is_worker_live,
            fast_fail_probe=fast_fail_probe,
            **continuation_args,
            **worker["resources"],
        )
    except Exception as error:
        # Named for the stage it escaped from (agent_cpu.SESSION_FAILURE_STOPS);
        # only a failure of the session's own exec stays "transport_error".
        journal.append("agent_session_end", session_id=spec.session_id, ok=False,
                       stop_reason=session_failure_stop(error), failure_stage=failure_stage(error),
                       error_type=type(error).__name__,
                       # What the laps had already measured, where the session
                       # that was to select among them could not be staged.
                       **(finalize_context_of(error) or {}))
        raise
    except BaseException:
        from multivac_rsi.controller_stop import stop_requested
        if stop_requested():
            # An operator stop unwinds through here: still leave the Agent's
            # record (aisle-pka-smoke-20261117c left none at all).
            finish_stopped_session(journal, evidence, spec)
        raise
    # Tokens and driver credentials are never retained in exec output.
    sensitive = [token]
    if spec.driver.api_key_env:
        sensitive.append(env[DRIVER_CREDENTIAL_ENV])
    def redact(value):
        for secret in sensitive:
            value = value.replace(secret, "[REDACTED]")
        return value
    stdout, stderr = redact(result.stdout), redact(result.stderr)
    (evidence / "stdout.log").write_text(stdout, encoding="utf-8")
    (evidence / "stderr.log").write_text(stderr, encoding="utf-8")
    report = session_report(stdout, result.exit_code, session_id=spec.session_id, timed_out=result.timed_out)
    # agent_cpu retrieved the evidence before releasing the lease; its receipts are here.
    native, snapshot, checkpoint = retained_evidence(evidence, spec)
    effective_spec = spec
    if (
        report.get("host_authored") is True
        and report.get("ok") is True
        and report.get("stop") in ("upper_graceful_finish", "upper_degraded")
    ):
        ev = spec.evidence
        effective_spec = replace(
            spec,
            evidence=replace(
                ev,
                native_trace="optional" if ev.native_trace == "required" else ev.native_trace,
                native_checkpoint="optional" if ev.native_checkpoint == "required" else ev.native_checkpoint,
            ),
        )
    return finish_session(journal, evidence, effective_spec, report, trace=native, snapshot=snapshot, checkpoint=checkpoint)


def retained_evidence(evidence: Path, spec: AgentProcessSpec):
    """The trace receipt, an accepted snapshot when the trace was not retained, and the checkpoint receipt."""
    native = snapshot = checkpoint = None
    if spec.evidence.native_trace != "disabled":
        retained = evidence / "native_trace/retention_receipt.json"
        native = json.loads(retained.read_text()) if retained.is_file() else None
        if (native or {}).get("retained") is not True:
            from multivac_rsi.trace_retention import accepted_native_trace_snapshot
            snapshot = accepted_native_trace_snapshot(evidence / "native_trace")
    if spec.evidence.native_checkpoint != 'disabled':
        path = evidence / 'native_checkpoint/retention_receipt.json'
        checkpoint = json.loads(path.read_text()) if path.is_file() else None
    return native, snapshot, checkpoint


#: The stop a session ends with when the controller was stopped while it ran.
CONTROLLER_STOP = "controller_stop"


def finish_stopped_session(journal, evidence: Path, spec: AgentProcessSpec):
    """Write the record of a session the controller was stopped under; never raises.

    The runner is still going in the lease, so its own report and output are
    not here: ``stdout.log`` holds one host-authored line saying so, and the
    trace is what ``agent_cpu.retain_native_trace_on_stop`` kept.
    """
    try:
        report = {"ok": False, "stop": CONTROLLER_STOP, "session_id": spec.session_id, "harness": spec.harness,
                  "host_authored": True,
                  "reason": "the controller was stopped while the session ran; the runner's own report and "
                            "output stayed in the released lease"}
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "stdout.log").write_text(json.dumps(report) + "\n", encoding="utf-8")
        (evidence / "stderr.log").write_text("", encoding="utf-8")
        native, snapshot, checkpoint = retained_evidence(evidence, spec)
        return finish_session(journal, evidence, spec, report, trace=native, snapshot=snapshot,
                              checkpoint=checkpoint)
    except Exception:
        return None
