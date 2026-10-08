"""Process transport tests are wiring evidence, not model-autonomy evidence."""
import json
import sys
from types import SimpleNamespace

import pytest

from rsiplat.agent_driver import AgentDriverSpec
from rsiplat.agent_process import AgentProcessSpec, run_agent_process
from rsiplat.runner.cli_glue import CliHarnessGlue
from test_eval_broker_adapter import _external_package
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host


def test_required_engine_cannot_succeed_as_a_surface_diagnostic(tmp_path, monkeypatch):
    harness = CliHarnessGlue()
    monkeypatch.setattr(harness, "resolve_binary", lambda: None)
    harness.start(workdir=tmp_path, config={"require_engine": True})
    result = harness.run_turn("do research")
    assert result.status == "error"
    assert "not installed" in result.error


def test_driver_configuration_error_does_not_fall_back_to_ambient_provider(tmp_path):
    with pytest.raises(ValueError, match="invalid agent driver"):
        CliHarnessGlue().start(workdir=tmp_path, config={"agent_driver": {"base_url": ""}})


@pytest.mark.parametrize("kind", ["local_serve", "openai_compatible"])
def test_dsh_uses_selected_driver_and_named_credential(tmp_path, monkeypatch, kind):
    import types
    from rsiplat.runner.engines import DshHarness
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
    harness.start(workdir=tmp_path, config={"require_engine": True, "agent_driver": {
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
    target = {"adapter": "command", "backend_api_version": "rsiplat.evaluation_backend.v1",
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
    monkeypatch.setattr("rsiplat.agent_process.subprocess.run", run)
    spec = AgentProcessSpec("dsh", AgentDriverSpec(kind="openai_compatible", base_url="http://selected/v1", model="driver",
                                                  api_key_env="CONTROLLER_KEY", timeout_s=7200))
    try:
        report = run_agent_process(host, spec)
        assert report["ok"] is True
        assert len(calls) == 1
        argv, env = calls[0]
        assert "rsiplat.runner.main" in argv
        assert "--prompt" not in argv  # Worker loads the initial configured brief.
        assert env["OPENAI_API_KEY"] == "selected-secret"
        assert json.loads(env["RSI_AGENT_RUNTIME_CONFIG"])["require_engine"] is True
        assert "selected-secret" not in (host.run_dir / "agent_process/report.json").read_text()
        assert "selected-secret" not in host.trajectory_journal().path.read_text()
    finally:
        host.close()


def test_dsh_records_actual_sdk_error_and_redacts_driver_key(tmp_path, monkeypatch):
    import types
    from rsiplat.runner.engines import DshHarness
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
