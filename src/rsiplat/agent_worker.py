"""Configured Compute transport: one worker session, no Host research loop."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import secrets
import tempfile
import uuid

from rsiplat.agent_cpu import container_gate_endpoint, failure_stage, run_agent_cpu_worker, session_failure_stop
from rsiplat.agent_process import AgentProcessSpec, DRIVER_CREDENTIAL_ENV, bind_agent_runtime_authority, configured_agent_env, finish_session, session_report
from rsiplat.compute.lease import Role
from rsiplat.compute.backend import NetworkMode


#: Engine settings a configured Compute worker needs unless the run says otherwise.
#: Codex's own default sandbox (workspace-write) wraps every command in bubblewrap,
#: which needs a user namespace the worker lease does not grant: in
#: v02bfix-b3-20261112a every command, including ``true``, failed with
#: "bwrap: setting up uid map: Operation not permitted", so the Agent could not
#: even write .rsi/agent_next.json and the session ended continuation_missing.
#: The lease is the sandbox here, as it is for DSH's danger-full-access, and every
#: shipped Codex configuration that worked already said so explicitly.
COMPUTE_WORKER_ENGINE_DEFAULTS = {
    "codex": {"RSI_CODEX_SANDBOX": "danger-full-access"},
}


def compute_worker_engine_env(harness, env):
    """``env`` with the selected engine's Compute-worker defaults under it; explicit values win."""
    return {**COMPUTE_WORKER_ENGINE_DEFAULTS.get(str(harness), {}), **dict(env)}


def run_configured_worker(host, spec: AgentProcessSpec, worker, *, stage_dir: Path, on_ready=None,continuation=None):
    from rsiplat.driver_transport import configured_driver_transport
    with configured_driver_transport(host,spec,worker=worker) as binding:
        return _run_configured_worker(host,binding.spec,worker,stage_dir=stage_dir,on_ready=on_ready,
            continuation=continuation,credential_override=binding.credential)


def _run_configured_worker(host, spec: AgentProcessSpec, worker, *, stage_dir: Path,on_ready=None,continuation=None,credential_override=None):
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
        env['RSI_AGENT_RUNTIME_CONFIG']=json.dumps(runtime)
    env["RSI_AGENT_TOOL_GATE_TRANSPORT"] = worker.get("tool_gate_transport", "unix_relay")
    token = secrets.token_urlsafe(32)
    socket_path = Path(tempfile.gettempdir()) / ("rsiplat-" + uuid.uuid4().hex + ".sock")
    host.start_agent_gate(socket_path, listen_tcp=worker["gate"]["listen"], token=token, unix_socket=False)
    endpoint = container_gate_endpoint(host._agent_gate.tcp_endpoint,
                                      advertise_host=worker["gate"]["advertise_host"])
    evidence = (Path(continuation['episode'])/'agent_process') if continuation is not None else host.run_dir/'agent_process'
    evidence.mkdir(exist_ok=True)
    journal = host.trajectory_journal()
    journal.append("agent_session_start", session_id=spec.session_id, harness=spec.harness,
                   driver_model=spec.driver.model, initiator="platform", research_owner="agent",
                   transport="compute_worker")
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
            **continuation_args,
            **worker["resources"],
        )
    except Exception as error:
        # Named for the stage it escaped from (agent_cpu.SESSION_FAILURE_STOPS);
        # only a failure of the session's own exec stays "transport_error".
        journal.append("agent_session_end", session_id=spec.session_id, ok=False,
                       stop_reason=session_failure_stop(error), failure_stage=failure_stage(error),
                       error_type=type(error).__name__)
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
    native = snapshot = checkpoint = None
    if spec.evidence.native_trace != "disabled":
        retained = evidence / "native_trace/retention_receipt.json"
        native = json.loads(retained.read_text()) if retained.is_file() else None
        if (native or {}).get("retained") is not True:
            from rsiplat.trace_retention import accepted_native_trace_snapshot
            snapshot = accepted_native_trace_snapshot(evidence / "native_trace")
    if spec.evidence.native_checkpoint != 'disabled':
        path = evidence / 'native_checkpoint/retention_receipt.json'
        checkpoint = json.loads(path.read_text()) if path.is_file() else None
    return finish_session(journal, evidence, spec, report, trace=native, snapshot=snapshot, checkpoint=checkpoint)
