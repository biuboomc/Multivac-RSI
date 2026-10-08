"""Configured Compute transport: one worker session, no Host research loop."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import tempfile
import uuid

from rsiplat.agent_cpu import container_gate_endpoint, run_agent_cpu_worker
from rsiplat.agent_process import AgentProcessSpec, configured_agent_env, session_report


def run_configured_worker(host, spec: AgentProcessSpec, worker, *, stage_dir: Path, on_ready=None):
    env = configured_agent_env(spec)  # Missing keys fail before opening the port or allocating.
    env["RSI_AGENT_TOOL_GATE_TRANSPORT"] = worker.get("tool_gate_transport", "unix_relay")
    token = secrets.token_urlsafe(32)
    socket_path = Path(tempfile.gettempdir()) / ("rsiplat-" + uuid.uuid4().hex + ".sock")
    host.start_agent_gate(socket_path, listen_tcp=worker["gate"]["listen"], token=token, unix_socket=False)
    endpoint = container_gate_endpoint(host._agent_gate.tcp_endpoint,
                                      advertise_host=worker["gate"]["advertise_host"])
    evidence = host.run_dir / "agent_process"
    evidence.mkdir(exist_ok=True)
    journal = host.trajectory_journal()
    journal.append("agent_session_start", session_id=spec.session_id, harness=spec.harness,
                   driver_model=spec.driver.model, initiator="platform", research_owner="agent",
                   transport="compute_worker")
    try:
        result = run_agent_cpu_worker(
            host.host_compute(), prompt="Read .rsi/opening_brief.md and pursue the configured task.",
            timeout_s=spec.timeout_s, harness=spec.harness, python=spec.python,
            session_id=spec.session_id, workdir=worker["workdir"], image=worker["image"],
            env=env, gate_endpoint=endpoint, gate_token=token, stage_dir=stage_dir,
            evidence_dir=evidence, require_live_env=True,
            runtime_source_root=worker.get("runtime_source_root"), on_ready=on_ready,
            **worker["resources"],
        )
    except Exception:
        journal.append("agent_session_end", session_id=spec.session_id, ok=False, stop_reason="transport_error")
        raise
    # Tokens and driver credentials are never retained in exec output.
    sensitive = [token]
    if spec.driver.api_key_env:
        sensitive.append(env[spec.driver.api_key_env])
    def redact(value):
        for secret in sensitive:
            value = value.replace(secret, "[REDACTED]")
        return value
    stdout, stderr = redact(result.stdout), redact(result.stderr)
    (evidence / "stdout.log").write_text(stdout, encoding="utf-8")
    (evidence / "stderr.log").write_text(stderr, encoding="utf-8")
    report = session_report(stdout, result.exit_code, session_id=spec.session_id, timed_out=result.timed_out)
    journal.append("agent_session_end", session_id=spec.session_id, ok=report["ok"], stop_reason=report["stop"])
    (evidence / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
