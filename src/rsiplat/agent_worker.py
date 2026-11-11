"""Configured Compute transport: one worker session, no Host research loop."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import secrets
import tempfile
import uuid

from rsiplat.agent_cpu import container_gate_endpoint, failure_stage, run_agent_cpu_worker, session_failure_stop
from rsiplat.agent_process import AgentProcessSpec, DRIVER_CREDENTIAL_ENV, bind_agent_runtime_authority, configured_agent_env, session_report
from rsiplat.compute.lease import Role
from rsiplat.compute.backend import NetworkMode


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
            session_inactivity_timeout_s=spec.inactivity_timeout_s or 0,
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
    if spec.evidence.native_trace != "disabled":
        retained = evidence / "native_trace/retention_receipt.json"
        native = json.loads(retained.read_text()) if retained.is_file() else {"ok": False, "retained": False}
        # A snapshot pulled while the session ran is a complete, validated
        # archive of a *prefix* of the session, so a transport that dies at the
        # end costs the tail rather than the whole. agent_cpu already declines
        # to fail the session over that; this layer has to agree, or accepting
        # one there changes nothing here.
        from rsiplat.trace_retention import accepted_native_trace_snapshot
        snapshot = (None if native.get("retained") is True
                    else accepted_native_trace_snapshot(evidence / "native_trace"))
        if spec.evidence.native_trace == "required" and native.get("retained") is not True and snapshot is None:
            # Keep the session's own stop next to the evidence failure.
            # epfl6-layered-20261102b read agent_session_end stop_reason
            # "evidence_capture_error" at every level, and the real cause --
            # a layer whose image had no claude, so "driver_unavailable" --
            # was only in the agent process stdout, four files away. An
            # evidence failure is a second fact about the session, not a
            # replacement for the first.
            original = report.get("agent_report", report)
            report = {**report, "ok": False, "stop": "evidence_capture_error", "agent_report": original,
                      "agent_stop": report.get("agent_stop") or report.get("stop")}
        # A run saved by a snapshot has to say so where a person will read it.
        # ok alone cannot carry the distinction: the trace is a prefix of the
        # session, not the session's own export, and no console shows evidence
        # completeness (runs.py and run_facts.py have no such field).
        report["native_evidence"] = native if snapshot is None else {**native, "snapshot": snapshot}
        journal.append("native_trace_retained", session_id=spec.session_id, engine=spec.harness,
            ok=native.get("retained") is True or snapshot is not None,
            archive_sha256=native.get("archive_sha256"),
            native_records=native.get("native_records"), artifact_id=native.get("artifact_id"),
            from_snapshot=snapshot is not None,
            snapshot_is_prefix_of_session=bool(snapshot and snapshot.get("is_prefix_of_session")),
            snapshot_archive_sha256=(snapshot or {}).get("archive_sha256"),
            snapshot_pulled_at=(snapshot or {}).get("pulled_at"))
    if spec.evidence.native_checkpoint != 'disabled':
        path=evidence/'native_checkpoint/retention_receipt.json'
        checkpoint=json.loads(path.read_text()) if path.is_file() else {'ok':False,'retained':False}
        if spec.evidence.native_checkpoint=='required' and checkpoint.get('retained') is not True:
            report={**report,'ok':False,'stop':'checkpoint_capture_error','agent_report':report.get('agent_report',dict(report)),
                'agent_stop':report.get('agent_stop') or report.get('stop')}
        report['native_checkpoint']={key:checkpoint[key] for key in ('ok','retained','archive_sha256','session_sha256','minimum_seq') if key in checkpoint}
        journal.append('native_checkpoint_retained',session_id=spec.session_id,engine=spec.harness,
            ok=checkpoint.get('retained') is True,archive_sha256=checkpoint.get('archive_sha256'),minimum_seq=checkpoint.get('minimum_seq'))
    # An evidence failure replaces the session's own stop in "stop", and the
    # cause it displaced is kept in "agent_stop" just above. Carry that onto
    # the row too: a reader of the trajectory alone saw only
    # "evidence_capture_error" and had to find the cause in report.json.
    displaced = report.get("agent_stop")
    journal.append("agent_session_end", session_id=spec.session_id, ok=report["ok"],
        stop_reason=report["stop"], **({"agent_stop": displaced} if displaced else {}))
    (evidence / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
