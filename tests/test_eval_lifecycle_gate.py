"""Configured lifecycle backend through the actual Broker and AgentGate handler."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from conftest import make_task
from test_eval_broker_adapter import _external_package
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.host import Host


def _target(script):
    return {"adapter": "command", "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "execution_mode": "async", "modality": "llm", "suite": "external", "candidate_kind": "code",
            "metrics": [{"id": "score"}], "feedback": "aggregate",
            "evaluator_runtime": {"command": [sys.executable, str(script), "{candidate}", "{receipt}"], "fingerprint": "eval@sha256:test"}}


def _script(tmp_path, held=True):
    script = tmp_path / "eval.py"
    script.write_text(
        "import pathlib,json,sys,time\n"
        "run=pathlib.Path(sys.argv[2]).parent\n"
        "(run/'started').touch()\n" +
        ("while not (run/'release').exists(): time.sleep(0.01)\n" if held else "") +
        "json.dump({'metrics': {'score': float(pathlib.Path(sys.argv[1]).read_text())}},open(sys.argv[2],'w'))\n",
        encoding="utf-8",
    )
    return script


def _wait_file(path):
    deadline = time.monotonic() + 5
    while not path.is_file():
        if time.monotonic() > deadline:
            pytest.fail("evaluator did not start")
        time.sleep(0.01)


def test_async_submit_status_wait_and_final_select_use_one_frozen_candidate(tmp_path):
    script = _script(tmp_path)
    candidate = tmp_path / "solver.py"
    candidate.write_text("0.75", encoding="utf-8")
    broker = EvalBroker.open_from_package(_external_package(_target(script)), workroot=tmp_path, run_dir=tmp_path / "heval")
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"), tmp_path / "host")
    handler = AgentGateHandler(host.agent_context().compute, eval_broker=broker, gateway=host.gateway)
    run = None
    try:
        assert getattr(broker, "evaluation_backend", None) is not None
        reply = handler.handle({"op": "eval.submit_attempt", "kind": "code", "path": "solver.py", "rationale": "candidate", "changed_surface": "solver"})
        assert reply["ok"] is True
        ack = reply["result"]
        aid = ack["attempt_id"]
        assert ack["status"] in {"queued", "running"}
        assert "run_dir" not in ack["evaluation_handle"]
        run = tmp_path / "heval" / "evaluation_runs" / aid
        _wait_file(run / "started")
        candidate.write_text("0.1", encoding="utf-8")
        state = handler.handle({"op": "eval.attempt_status", "attempt_id": aid})
        assert state["result"]["status"] == "running"
        assert broker.iteration_status()["completed_attempts"] == 0
        timed = handler.handle({"op": "eval.wait", "attempt_id": aid, "timeout_s": 0.01})
        assert timed["ok"] is True and timed["result"]["status"] == "running"
        assert timed["result"]["observation_timed_out"] is True
        denied = handler.handle({"op": "eval.request_final", "attempt_id": aid})
        assert denied["ok"] is False
        (run / "release").touch()
        done = handler.handle({"op": "eval.wait", "attempt_id": aid, "timeout_s": 5})
        assert done["result"]["status"] == "completed"
        assert broker.iteration_status()["completed_attempts"] == 1
        assert broker.iteration_status()["feedback_read"] is False
        # Polling a completed handle is idempotent and does not consume feedback.
        handler.handle({"op": "eval.attempt_status", "attempt_id": aid})
        assert broker.iteration_status()["completed_attempts"] == 1
        result = handler.handle({"op": "eval.last_result"})
        assert result["result"]["metrics"] == {"score": 0.75}
        selected = handler.handle({"op": "eval.request_final", "attempt_id": aid})
        assert selected["result"]["selected"] is True
        assert broker.selected_payload_path().read_text(encoding="utf-8") == "0.75"
    finally:
        if run is not None:
            (run / "release").touch()
        if hasattr(broker, "close"):
            broker.close()
        host.close()


def test_synchronous_mode_uses_the_same_configured_lifecycle_backend(tmp_path):
    target = _target(_script(tmp_path, held=False))
    target["execution_mode"] = "sync"
    (tmp_path / "solver.py").write_text("0.8", encoding="utf-8")
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    try:
        assert getattr(broker, "evaluation_backend", None) is not None
        ack = broker.submit_attempt({"kind": "code", "path": "solver.py", "rationale": "candidate", "changed_surface": "solver"})
        assert ack["accepted"] is True
        assert broker.last_result()["aggregate"] == 0.8
        assert broker.evaluation_backend is not None
    finally:
        if hasattr(broker, "close"):
            broker.close()


def test_missing_lifecycle_capability_fails_during_configured_startup(tmp_path):
    target = _target(_script(tmp_path, held=False))
    target["required_capabilities"] = ["resume_running"]
    with pytest.raises(Exception, match="resume_running"):
        EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    assert not (tmp_path / "heval" / "evaluation_runs").exists()


def test_agent_cli_exposes_lifecycle_operations(tmp_path, monkeypatch, capsys):
    from multivac_rsi.agent_cli import main
    target = _target(_script(tmp_path, held=False))
    (tmp_path / "solver.py").write_text("0.9", encoding="utf-8")
    broker = EvalBroker.open_from_package(_external_package(target), workroot=tmp_path, run_dir=tmp_path / "heval")
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"), tmp_path / "host")
    handler = AgentGateHandler(host.agent_context().compute, eval_broker=broker, gateway=host.gateway)
    monkeypatch.setattr("multivac_rsi.agent_cli._call", lambda op, payload, **kw: handler.handle({"op": op, **payload}))
    try:
        assert main(["eval", "submit-attempt", "--kind", "code", "--path", "solver.py", "--async", "--rationale", "candidate", "--changed-surface", "solver"]) == 0
        aid = json.loads(capsys.readouterr().out)["attempt_id"]
        assert main(["eval", "wait", aid, "--timeout", "5"]) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "completed"
        assert main(["eval", "attempt-status", aid]) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "completed"
        assert main(["eval", "status"]) == 0
        assert json.loads(capsys.readouterr().out)["completed_attempts"] == 1
    finally:
        broker.close()
        host.close()
