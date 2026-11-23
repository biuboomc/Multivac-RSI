"""Process transport tests are wiring evidence, not model-autonomy evidence."""
import json
import sys
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, run_agent_process
from multivac_rsi.runner.engines import CodexHarness
from test_eval_broker_adapter import _external_package
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host


def test_missing_engine_cannot_succeed_as_a_surface_diagnostic(tmp_path, monkeypatch):
    harness = CodexHarness()
    monkeypatch.setattr(harness, "resolve_binary", lambda: None)
    harness.start(workdir=tmp_path, config={})
    result = harness.run_turn("do research")
    assert result.status == "error"
    assert "not installed" in result.error


def test_driver_configuration_error_does_not_fall_back_to_ambient_provider(tmp_path):
    with pytest.raises(ValueError, match="invalid agent driver"):
        CodexHarness().start(workdir=tmp_path, config={"agent_driver": {"base_url": ""}})


@pytest.mark.parametrize("kind", ["local_serve", "openai_compatible"])
def test_dsh_uses_selected_driver_and_named_credential(tmp_path, monkeypatch, kind):
    import types
    from multivac_rsi.runner.engines import DshHarness
    captured = {}
    class SDK:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, prompt, session_id=None):
            return SimpleNamespace(final_response="agent response", finish_reason="stop")
    module = types.ModuleType("deepseek_harness")
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", module)
    monkeypatch.setenv("DSH_MODEL", "ambient-model")
    monkeypatch.setenv("DSH_BASE_URL", "http://ambient/v1")
    monkeypatch.setenv("DSH_API_KEY", "ambient-key")
    monkeypatch.setenv("CONTROLLER_KEY", "selected-key")
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={"agent_driver": {
        "kind": kind, "base_url": "http://selected/v1", "model": "selected-model",
        "api_key_env": "CONTROLLER_KEY", "timeout_s": 7200}})
    assert harness.run_turn("goal").status == "ok"
    assert captured["model"] == "selected-model"
    assert captured["base_url"] == "http://selected/v1"
    assert captured["api_key"] == "selected-key"
    assert captured["env"]["RSI_AGENT_BASE_URL"] == "http://selected/v1"
    assert captured["request_timeout_seconds"] == 7200


def test_process_launches_once_with_declared_driver_and_records_worker_report(tmp_path, monkeypatch):
    from dataclasses import replace
    target = {"adapter": "command", "backend_api_version": "multivac_rsi.evaluation_backend.v1",
              "modality": "llm", "suite": "test", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"fingerprint": "test@sha256:x", "command": ["never-run", "{receipt}"]}}
    package = _external_package(target)
    package = replace(package, host=replace(package.host, run_intent=replace(package.host.run_intent, ownership="agent_owned")))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    monkeypatch.setattr(host, "start_agent_gate", lambda path=None, **kwargs: tmp_path / "gate.sock")
    calls = []
    monkeypatch.setenv("CONTROLLER_KEY", "selected-secret")
    def run(argv, **kwargs):
        calls.append((argv, kwargs["env"]))
        kwargs["stdout"].write(json.dumps({"ok": True, "stop": "agent", "turns": 2, "completed_attempts": 2}) + "\n")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr("multivac_rsi.agent_process.subprocess.run", run)
    spec = AgentProcessSpec("dsh", AgentDriverSpec(kind="openai_compatible", base_url="http://selected/v1", model="driver",
                                                  api_key_env="CONTROLLER_KEY", timeout_s=7200))
    try:
        report = run_agent_process(host, spec)
        assert report["ok"] is True
        assert len(calls) == 1
        argv, env = calls[0]
        assert "multivac_rsi.runner.main" in argv
        assert "--prompt" not in argv  # Worker loads the initial configured brief.
        # The runner is told it is not in an image, so a missing command is reported as a PATH to fix.
        from multivac_rsi.runner.main import LOCAL_PROCESS, PLACEMENT_ENV
        assert env[PLACEMENT_ENV] == LOCAL_PROCESS
        assert env["OPENAI_API_KEY"] == "selected-secret"
        assert "require_engine" not in json.loads(env["RSI_AGENT_RUNTIME_CONFIG"])
        assert "selected-secret" not in (host.run_dir / "agent_process/report.json").read_text()
        assert "selected-secret" not in host.trajectory_journal().path.read_text()
    finally:
        host.close()


def test_dsh_records_actual_sdk_error_and_redacts_driver_key(tmp_path, monkeypatch):
    import types
    from multivac_rsi.runner.engines import DshHarness
    class SDK:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, prompt, session_id=None):
            return SimpleNamespace(final_response="", finish_reason="error", events=[
                {"type": "turn/end", "data": {"reason": {"error": {"message": "transport error selected-secret"}}}}])
    module = types.ModuleType("deepseek_harness")
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", module)
    monkeypatch.setenv("CONTROLLER_KEY", "selected-secret")
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={"agent_driver": {"kind": "openai_compatible", "base_url": "http://selected/v1",
                                                          "model": "driver", "api_key_env": "CONTROLLER_KEY"}})
    result = harness.run_turn("goal", session_id="real-session-shape")
    assert result.status == "error"
    assert result.error == "transport error [REDACTED]"
    trace = (tmp_path / ".rsi/harness_trajectory.jsonl").read_text()
    assert "selected-secret" not in trace
    assert '"type": "turn/end"' in trace


@pytest.mark.parametrize('code,expected',[('budget_exhausted','budget_exhausted'),('usage_unresolved','driver_usage_unresolved')])
def test_scoped_max_tokens_driver_uses_adapter_that_preserves_error_envelope(tmp_path,monkeypatch,code,expected):
    import types
    from multivac_rsi.runner.engines import DshHarness
    captured={}
    body={'error':{'type':'platform_driver_error','scope_id':'scope-diagnostic','code':code}}
    class SDK:
        def __init__(self,**kwargs):captured.update(kwargs)
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def run(self,prompt,session_id=None):
            return SimpleNamespace(final_response='',finish_reason='error',events=[
                {'type':'turn/end','data':{'reason':{'error':{'code':'PI_AI_ERROR','message':json.dumps(body)}}}}])
    module=types.ModuleType('deepseek_harness');module.DeepSeekHarness=SDK
    monkeypatch.setitem(sys.modules,'deepseek_harness',module)
    monkeypatch.setenv('RSI_DRIVER_PROXY_SCOPE_ID','scope-diagnostic')
    monkeypatch.setenv('RSI_MAX_TOKENS','128000')
    harness=DshHarness()
    harness.start(workdir=tmp_path,config={'agent_driver':{'kind':'local_serve','base_url':'http://127.0.0.1:9999/v1',
        'model':'selected-model','api_protocol':'chat_completions','output_limit_parameter':'max_tokens'}})
    result=harness.run_turn('diagnostic')
    assert captured['provider']=='multivac-rsi-compatible'
    assert captured['max_tokens']==128000
    assert result.error_kind==expected


def test_a_startup_failure_is_not_reported_as_an_evidence_failure(gpu_host, tmp_path, monkeypatch):
    """The Host's evidence marker must not become the whole session report.

    epfl6-single-20261104j: the worker image had no engine registered for the
    configured harness, "ValueError: unknown harness 'claude-code'", so the
    process died before it could report anything. The Host then appended its own
    evidence marker to the worker's stdout, and that marker was the only report
    line there, so it became the report: stop "evidence_capture_error",
    error_kind "evidence", and an agent_report that was a copy of itself. A full
    debugging cycle went to trace retention. The marker now carries the
    session's own report and stop, so "missing_session_report" -- the process,
    not the evidence subsystem -- is what the report points at.
    """
    import multivac_rsi.trace_retention as trace_retention
    from fakes import TEST_RUNNER_IMAGE
    from multivac_rsi.agent_cpu import run_agent_cpu_worker
    from multivac_rsi.agent_process import session_report
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, TraceEvidenceError

    def refuse(*args, **kwargs):
        raise TraceEvidenceError("native trace retrieval or verification failed")

    monkeypatch.setattr(trace_retention, "retain_worker_native_trace", refuse)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    result = run_agent_cpu_worker(gpu_host.host_compute(), prompt="x", harness="claude-code",
        timeout_s=60, session_id="claude-code-agent", evidence_dir=evidence, image=TEST_RUNNER_IMAGE,
        native_evidence=AgentEvidenceSpec(native_trace="required", native_checkpoint="disabled"))
    # The fake worker, like the real one, printed no session report of its own.
    report = session_report(result.stdout, result.exit_code, session_id="claude-code-agent")
    assert report["stop"] == "evidence_capture_error" and report["error_kind"] == "evidence"
    assert report["agent_stop"] == "missing_session_report"
    assert report["agent_report"]["stop"] == "missing_session_report"


def test_an_evidence_failure_keeps_the_session_own_stop_reason():
    """"evidence_capture_error" must not be the only stop a session reports.

    Every level of epfl6-layered-20261102b read stop_reason
    "evidence_capture_error". The real cause -- a layer worker image with no
    claude binary, so "harness_not_installed" -- was only in the agent process
    stdout, four files away from the session end. An evidence failure is a
    second fact about the session, not a replacement for the first.
    """
    from multivac_rsi.agent_process import session_report
    stdout = "\n".join([
        json.dumps({"ok": False, "stop": "harness_not_installed", "turns": 1, "activations": 1,
                    "error": "claude-code engine is not installed"}),
        json.dumps({"ok": False, "stop": "evidence_capture_error"}),
    ])
    report = session_report(stdout, 0, session_id="claude-code-layer")
    assert report["stop"] == "evidence_capture_error"
    assert report["agent_stop"] == "harness_not_installed"
    assert report["agent_report"]["error"] == "claude-code engine is not installed"


def test_the_session_end_row_names_the_stop_the_evidence_failure_displaced(tmp_path, monkeypatch):
    """The trajectory alone has to say what ended the session.

    The two tests above assert that the *report* keeps the displaced stop. The
    row did not: ac001-val-ai4ai-single-20261105a and -20261105b both read
    stop_reason "evidence_capture_error" and nothing else, and the causes --
    "harness not open source" for one, a malformed RSI_HARNESS_SETTINGS for the
    other -- were in agent_process/stderr.log, which a trajectory reader has no
    reason to open.
    """
    from dataclasses import replace
    import multivac_rsi.trace_retention as trace_retention
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, TraceEvidenceError

    target = {"adapter": "command", "backend_api_version": "multivac_rsi.evaluation_backend.v1",
              "modality": "llm", "suite": "test", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"fingerprint": "test@sha256:x", "command": ["never-run", "{receipt}"]}}
    package = _external_package(target)
    package = replace(package, host=replace(package.host, run_intent=replace(package.host.run_intent, ownership="agent_owned")))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    monkeypatch.setattr(host, "start_agent_gate", lambda path=None, **kwargs: tmp_path / "gate.sock")
    monkeypatch.setenv("CONTROLLER_KEY", "selected-secret")

    def run(argv, **kwargs):
        kwargs["stdout"].write(json.dumps(
            {"ok": False, "stop": "harness_not_installed", "error": "claude-code engine is not installed"}) + "\n")
        return SimpleNamespace(returncode=1)

    def refuse(workspace, *, destination, **kwargs):
        # The real retention writes its receipt and then raises.
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "retention_receipt.json").write_text(
            json.dumps({"ok": False, "retained": False}), encoding="utf-8")
        raise TraceEvidenceError("native trace retrieval or verification failed")

    monkeypatch.setattr("multivac_rsi.agent_process.subprocess.run", run)
    monkeypatch.setattr(trace_retention, "retain_local_native_trace", refuse)
    spec = AgentProcessSpec("dsh", AgentDriverSpec(kind="openai_compatible", base_url="http://selected/v1",
                                                  model="driver", api_key_env="CONTROLLER_KEY", timeout_s=7200))
    spec = replace(spec, evidence=AgentEvidenceSpec(native_trace="required", native_checkpoint="disabled"))
    try:
        report = run_agent_process(host, spec)
        assert report["stop"] == "evidence_capture_error"
        assert report["agent_stop"] == "harness_not_installed"
        rows = [json.loads(line) for line in
                host.trajectory_journal().path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ends = [row for row in rows if row.get("event") == "agent_session_end"]
        assert len(ends) == 1
        assert ends[0]["stop_reason"] == "evidence_capture_error"
        assert ends[0]["agent_stop"] == "harness_not_installed"
    finally:
        host.close()


def test_the_session_end_row_carries_no_displaced_stop_when_nothing_was_displaced(tmp_path, monkeypatch):
    """A healthy session must not grow an empty "agent_stop" field."""
    from dataclasses import replace
    target = {"adapter": "command", "backend_api_version": "multivac_rsi.evaluation_backend.v1",
              "modality": "llm", "suite": "test", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"fingerprint": "test@sha256:x", "command": ["never-run", "{receipt}"]}}
    package = _external_package(target)
    package = replace(package, host=replace(package.host, run_intent=replace(package.host.run_intent, ownership="agent_owned")))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    monkeypatch.setattr(host, "start_agent_gate", lambda path=None, **kwargs: tmp_path / "gate.sock")
    monkeypatch.setenv("CONTROLLER_KEY", "selected-secret")

    def run(argv, **kwargs):
        kwargs["stdout"].write(json.dumps({"ok": True, "stop": "agent", "turns": 2}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("multivac_rsi.agent_process.subprocess.run", run)
    spec = AgentProcessSpec("dsh", AgentDriverSpec(kind="openai_compatible", base_url="http://selected/v1",
                                                  model="driver", api_key_env="CONTROLLER_KEY", timeout_s=7200))
    try:
        run_agent_process(host, spec)
        rows = [json.loads(line) for line in
                host.trajectory_journal().path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ends = [row for row in rows if row.get("event") == "agent_session_end"]
        assert len(ends) == 1 and ends[0]["stop_reason"] == "agent"
        assert "agent_stop" not in ends[0]
    finally:
        host.close()
