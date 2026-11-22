"""Kernel ↔ harness executor wiring and real observe/improve cycle semantics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import ExecResult, LeaseRejected, LeaseSpec, Role
from multivac_rsi.host import Host
from multivac_rsi.initialization import InitializationResult
from multivac_rsi.kernel import ThreeBlockKernel
from multivac_rsi.runner import CheckSpec, HarnessExecutor, ImprovementPlan, Observation, WorkspaceObserver, load_harness
from multivac_rsi.runner.harness import HarnessMessage, HarnessTurnResult
from multivac_rsi.runner.loop_exec import PassThroughObserver

from conftest import make_task


class Reflector:
    def reflect_improve(self, ctx, observation):
        return observation


def _host(tmp_path: Path) -> Host:
    return Host.create(make_task(strict=False), LocalProcessBackend(tmp_path / "u"), tmp_path / "r")


def test_harness_executor_uses_adapter_run_turn(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    ex = HarnessExecutor("double")
    result = ex.execute(ctx, "ping-loop")
    assert result.status == "ok"
    assert "ping-loop" in result.messages[-1].content
    ex.stop()
    host.close()


def test_three_block_kernel_execute_is_harness_turn(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    kernel = ThreeBlockKernel(HarnessExecutor("double"), PassThroughObserver(), Reflector())
    cycle = kernel.run_once(ctx, "do-work")
    assert cycle.execution.status == "ok"
    assert cycle.observation is cycle.execution
    host.close()




def test_unknown_harness_still_rejected():
    try:
        load_harness("closed-source-thing")
        raise AssertionError("should have rejected")
    except ValueError as e:
        assert "unknown harness" in str(e)




def test_workspace_checks_capture_success_and_failure(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    ws = ctx.workspace
    rsi = ws / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    (rsi / "checks.json").write_text(
        json.dumps(
            [
                {"name": "ok-check", "argv": ["python", "-c", "print('pass')"]},
                {"name": "fail-check", "argv": ["python", "-c", "raise SystemExit(2)"]},
            ]
        ),
        encoding="utf-8",
    )
    observer = WorkspaceObserver()  # discovers .rsi/checks.json
    fake_exec = HarnessTurnResult(
        messages=(HarnessMessage(role="assistant", content="did work"),),
        status="ok",
    )
    obs = observer.test_observe(ctx, fake_exec)
    assert isinstance(obs, Observation)
    assert obs.execution is fake_exec
    assert len(obs.checks) == 2
    by_name = {c.name: c for c in obs.checks}
    assert by_name["ok-check"].ok and by_name["ok-check"].exit_code == 0
    assert not by_name["fail-check"].ok and by_name["fail-check"].exit_code == 2
    assert obs.ok is False
    assert "fail-check" in obs.summary
    host.close()










def test_explicit_check_specs_override_discovery(tmp_path: Path):
    host = _host(tmp_path)
    ctx = host.agent_context()
    (ctx.workspace / ".rsi").mkdir(parents=True, exist_ok=True)
    (ctx.workspace / ".rsi" / "checks.json").write_text(
        json.dumps([{"name": "from-file", "argv": ["python", "-c", "print('file')"]}]),
        encoding="utf-8",
    )
    observer = WorkspaceObserver(
        checks=[CheckSpec(name="injected", argv=("python", "-c", "print('inj')"))],
    )
    obs = observer.test_observe(ctx, HarnessTurnResult(messages=(), status="ok"))
    assert [c.name for c in obs.checks] == ["injected"]
    assert obs.checks[0].ok
    host.close()


def _init_work(host: Host) -> None:
    class Init:
        def initialize(self, ctx, work):
            assert work.ready
            return InitializationResult(ready=True)

    host.initialize_agent(Init())


def test_inprocess_path_when_no_work_container(tmp_path: Path):
    """Regression: without ctx.work, execute stays in-process (no work.exec)."""
    host = _host(tmp_path)
    ctx = host.agent_context()
    assert ctx.work is None
    ex = HarnessExecutor("double")
    result = ex.execute(ctx, "inprocess-only")
    assert result.status == "ok"
    assert "inprocess-only" in result.messages[-1].content
    assert ex._mode == "inprocess"
    ex.stop()
    host.close()


def test_default_stays_inprocess_even_with_work_container(tmp_path: Path, monkeypatch):
    """Option A: same-workspace harness session; work.exec is opt-in."""
    monkeypatch.delenv("RSI_HARNESS_IN_WORK", raising=False)
    host = _host(tmp_path)
    _init_work(host)
    ctx = host.agent_context()
    assert ctx.work is not None and ctx.work.ready
    ex = HarnessExecutor("double")
    result = ex.execute(ctx, "same-workspace")
    assert result.status == "ok"
    assert "same-workspace" in result.messages[-1].content
    assert ex._mode == "inprocess"
    ex.stop()
    host.close()


def test_execute_uses_work_exec_when_container_present(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RSI_HARNESS_IN_WORK", "1")
    host = _host(tmp_path)
    _init_work(host)
    ctx = host.agent_context()
    assert ctx.work is not None and ctx.work.ready

    calls: list[list[str]] = []

    def spy(argv, *, timeout_s=None, env=None):
        calls.append(list(argv))
        # Gate path may be injected; host secrets must not appear.
        if env:
            assert "OPENAI_API_KEY" not in env
        reply = {"status": "ok", "messages": [{"role": "assistant", "content": "[double] " + argv[-1]}]}
        return ExecResult(exit_code=0, stdout=json.dumps(reply), stderr="", duration_s=0.0)

    ctx.work.exec = spy  # type: ignore[method-assign]

    ex = HarnessExecutor("double")
    result = ex.execute(ctx, "via-container")
    assert result.status == "ok"
    assert "[double]" in result.messages[-1].content
    assert calls, "expected work.exec to be invoked"
    argv = calls[0]
    assert argv[:3] == ["python", "-m", "multivac_rsi.runner.main"]
    assert "--harness" in argv and "double" in argv
    assert "--prompt" in argv and any("via-container" in a for a in argv)
    assert ex._mode == "work"
    ex.stop()
    host.close()




def test_work_exec_exception_maps_to_executor_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RSI_HARNESS_IN_WORK", "1")
    host = _host(tmp_path)
    _init_work(host)
    ctx = host.agent_context()

    def boom(argv, *, timeout_s=None, env=None):
        raise RuntimeError("exec pipe broken")

    ctx.work.exec = boom  # type: ignore[method-assign]
    result = HarnessExecutor("double").execute(ctx, "x")
    assert result.status == "error"
    assert "exec pipe broken" in (result.error or "")
    host.close()


def test_observe_checks_via_work_exec(tmp_path: Path):
    host = _host(tmp_path)
    _init_work(host)
    ctx = host.agent_context()
    calls: list[list[str]] = []
    real_exec = ctx.work.exec

    def spy(argv, *, timeout_s=None, env=None):
        calls.append(list(argv))
        return real_exec(argv, timeout_s=timeout_s, env=env)

    ctx.work.exec = spy  # type: ignore[method-assign]
    observer = WorkspaceObserver(
        checks=[CheckSpec(name="in-box", argv=("python", "-c", "print('box-ok')"))],
    )
    fake_exec = HarnessTurnResult(
        messages=(HarnessMessage(role="assistant", content="done"),),
        status="ok",
    )
    obs = observer.test_observe(ctx, fake_exec)
    assert obs.ok
    assert obs.meta.get("check_source") == "work-container"
    assert obs.checks[0].ok
    assert any(c[:1] == ["python"] and "-c" in c for c in calls)
    host.close()
