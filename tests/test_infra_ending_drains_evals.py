"""_infrastructure_ending drains in-flight evaluations before handover finalization."""
from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.adapters import AdapterRegistry, EvaluationReceipt
from multivac_rsi.agent_cpu import SESSION_LEASE_EXPIRED, WORKER_LEASE_LOST
from multivac_rsi.agent_gate import call_gate
from multivac_rsi.compute.lease import LeaseRejected, Requester
from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig, _infrastructure_ending, run_from_config
from multivac_rsi.task_setup import DefaultTaskSetup
from test_run_config import setup_config


def _lease_detail(kind: str, lease_state: str) -> dict:
    return {
        "kind": kind,
        "stage": "session",
        "role": "agent_session",
        "lease_id": "lease-session-drain",
        "lease_state": lease_state,
        "retryable": False,
        "error_type": "LeaseRejected",
    }


@pytest.mark.parametrize(
    "kind, lease_state, expected_stop",
    [
        (SESSION_LEASE_EXPIRED, "TIMEOUT", "session_time"),
        (WORKER_LEASE_LOST, "FAILED", "infrastructure_failure"),
    ],
)
def test_infrastructure_ending_drains_before_finalize_for_lease_termination(
    kind: str, lease_state: str, expected_stop: str
):
    events: list[str] = []
    noted: list[tuple[str, dict]] = []
    state = {"completed": 0, "best": None}

    def drain():
        events.append("drain")
        state["completed"] = 1
        state["best"] = {"attempt_id": "att-inflight", "score": 0.88}
        return 0

    host = SimpleNamespace(
        stop_unstarted_research=drain,
        trajectory_journal=lambda: SimpleNamespace(
            append=lambda event, **fields: noted.append((event, fields))
        ),
    )

    class Setup:
        def __init__(self):
            self.broker = SimpleNamespace(
                completed_attempt_count=lambda: state["completed"],
                best_scored_attempt=lambda: state["best"],
            )
            self.finalized: list[dict] = []

        def hands_over(self, trigger: str) -> bool:
            return trigger == expected_stop

        def finalize(self, _host, _package, report: dict) -> dict:
            events.append("finalize")
            self.finalized.append(dict(report))
            best = self.broker.best_scored_attempt()
            return {"ok": best is not None, "selected_attempt_id": best["attempt_id"] if best else None}

    setup = Setup()
    report = _infrastructure_ending(
        host,
        setup,
        None,
        _lease_detail(kind, lease_state),
        failure_stage="session",
        monitor_observer=None,
    )

    assert events == ["drain", "finalize"]
    assert report["ok"] is False
    assert report["stop"] == expected_stop
    assert report["completed_attempts"] == 1
    assert setup.finalized[0]["completed_attempts"] == 1
    assert report["task_finalization"] == {"ok": True, "selected_attempt_id": "att-inflight"}


@pytest.mark.parametrize(
    "kind, lease_state, expected_stop",
    [
        (SESSION_LEASE_EXPIRED, "TIMEOUT", "session_time"),
        (WORKER_LEASE_LOST, "FAILED", "infrastructure_failure"),
    ],
)
def test_run_from_config_lease_loss_drains_inflight_eval_ends_gate_and_hands_over(
    tmp_path: Path, monkeypatch, kind: str, lease_state: str, expected_stop: str
):
    path, raw = setup_config(tmp_path)
    raw["task_setup"] = {"plugin": "handover-resources", "options": {}}
    path.write_text(json.dumps(raw), encoding="utf-8")

    started = threading.Event()
    release = threading.Event()
    state: dict = {
        "resource_alive": True,
        "events": [],
        "gate_refused_after_end": None,
        "gate_sock": None,
    }

    class Setup(DefaultTaskSetup):
        def hands_over(self, trigger: str) -> bool:
            return trigger in {"session_time", "infrastructure_failure"}

        def finalize(self, host, package, report):
            state["events"].append("finalize")
            best = host._eval_broker.best_scored_attempt()
            if best is None:
                return {"ok": False, "reason": "no scored attempt"}
            return {
                "ok": True,
                "selected_by": "host_fallback",
                "selected_attempt_id": best["attempt_id"],
                "completed_attempts": report.get("completed_attempts"),
            }

        def close(self, host):
            state["resource_alive"] = False
            state["events"].append("task_resources_closed")

    entry = SimpleNamespace(name="handover-resources", load=lambda: Setup)
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.task_setups": [entry]},
    )

    class Evaluator:
        def score(self, candidate, target, *, run_dir):
            started.set()
            assert release.wait(5), "drain never released in-flight evaluation"
            if not state["resource_alive"]:
                raise RuntimeError("evaluator resource closed before drain settled")
            state["events"].append("scored")
            return EvaluationReceipt(
                "command",
                "test@sha256:command",
                target["execution_context"]["candidate_sha256"],
                {"score": 0.91},
            )

    registry = AdapterRegistry()
    registry.register(
        "evaluation_backend",
        "command",
        lambda target: ThreadedEvaluationBackend(
            lambda t: Evaluator(),
            EvaluationCapabilities(
                name="command",
                modalities=frozenset({"agent"}),
                candidate_kinds=frozenset({"code"}),
            ),
        ),
    )

    with tempfile.TemporaryDirectory(prefix="idg-") as sock_dir:
        sock_path = Path(sock_dir) / "g.sock"

        def launch(host, spec):
            gate_path = host.start_agent_gate(sock_path, listen_tcp="")
            state["gate_sock"] = gate_path
            host._agent_gate.set_session_deadline(time.time() + 3600)
            (host.workspace / "policy.txt").write_text("candidate policy", encoding="utf-8")
            ack = call_gate(
                gate_path,
                {"op": "eval.submit_attempt", "kind": "code", "path": "policy.txt", "async": True},
                timeout_s=10,
            )
            assert ack["ok"] is True, ack
            assert started.wait(5), "async evaluation did not start"
            error = LeaseRejected("execution lease is terminal", "state")
            error.infrastructure_failure = _lease_detail(kind, lease_state)
            error.rsi_failure_stage = "session"
            raise error

        monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", launch)

        original_stop = Host.stop_unstarted_research

        def drain_and_check(self, *args, **kwargs):
            state["events"].append("drain_start")
            release.set()
            killed = original_stop(self, *args, poll_s=0.05, **kwargs)
            # Gate.end_session() was called during drain so no new submissions succeed.
            state["gate_refused_after_end"] = call_gate(
                state["gate_sock"],
                {"op": "eval.submit_attempt", "kind": "code", "path": "policy.txt", "async": True},
                timeout_s=10,
            )
            state["events"].append("drain_done")
            return killed

        monkeypatch.setattr(Host, "stop_unstarted_research", drain_and_check)

        try:
            with pytest.raises(LeaseRejected):
                run_from_config(RunConfig.load(path), adapter_registry=registry)
        finally:
            release.set()

    assert state["events"] == [
        "drain_start",
        "scored",
        "drain_done",
        "finalize",
        "task_resources_closed",
    ]
    assert state["gate_refused_after_end"] is not None
    assert state["gate_refused_after_end"]["ok"] is False
    assert state["gate_refused_after_end"]["error"]["code"] == "session_over"

    result = json.loads((tmp_path / "run/control/monitor_result.json").read_text(encoding="utf-8"))
    assert result["ok"] is False
    assert result["stop"] == expected_stop
    assert result["agent_session"]["completed_attempts"] == 1
    assert result["task_finalization"]["ok"] is True
    assert result["task_finalization"]["selected_by"] == "host_fallback"
    assert result["task_finalization"]["completed_attempts"] == 1


def test_infrastructure_ending_survives_drain_exception_and_still_finalizes():
    noted: list[tuple[str, dict]] = []
    events: list[str] = []

    def broken_drain():
        events.append("drain_attempted")
        raise RuntimeError("drain boom")

    host = SimpleNamespace(
        stop_unstarted_research=broken_drain,
        trajectory_journal=lambda: SimpleNamespace(
            append=lambda event, **fields: noted.append((event, fields))
        ),
    )

    class Setup:
        def __init__(self):
            self.broker = SimpleNamespace(completed_attempt_count=lambda: 2)
            self.finalized: list[dict] = []

        def hands_over(self, trigger: str) -> bool:
            return trigger == "infrastructure_failure"

        def finalize(self, _host, _package, report: dict) -> dict:
            events.append("finalize")
            self.finalized.append(dict(report))
            return {"ok": True, "selected_by": "host_fallback"}

    setup = Setup()
    report = _infrastructure_ending(
        host,
        setup,
        None,
        _lease_detail(WORKER_LEASE_LOST, "FAILED"),
        failure_stage="session",
        monitor_observer=None,
    )

    assert events == ["drain_attempted", "finalize"]
    assert report["completed_attempts"] == 2
    assert report["task_finalization"] == {"ok": True, "selected_by": "host_fallback"}
    assert ("unstarted_research_stop_failed", {"error_type": "RuntimeError"}) in noted


def test_run_from_config_survives_drain_exception_and_cleans_up_host(tmp_path: Path, monkeypatch):
    path, raw = setup_config(tmp_path)
    raw["task_setup"] = {"plugin": "handover-prior", "options": {}}
    path.write_text(json.dumps(raw), encoding="utf-8")

    events: list[str] = []

    class Setup(DefaultTaskSetup):
        def hands_over(self, trigger: str) -> bool:
            return trigger == "infrastructure_failure"

        def finalize(self, host, package, report):
            events.append("finalize")
            best = host._eval_broker.best_scored_attempt()
            return {"ok": best is not None, "selected_attempt_id": best["attempt_id"] if best else None}

        def close(self, host):
            events.append("setup_close")

    entry = SimpleNamespace(name="handover-prior", load=lambda: Setup)
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.task_setups": [entry]},
    )

    class Evaluator:
        def score(self, candidate, target, *, run_dir):
            return EvaluationReceipt(
                "command",
                "test@sha256:command",
                target["execution_context"]["candidate_sha256"],
                {"score": 0.75},
            )

    registry = AdapterRegistry()
    registry.register(
        "evaluation_backend",
        "command",
        lambda target: ThreadedEvaluationBackend(
            lambda t: Evaluator(),
            EvaluationCapabilities(
                name="command",
                modalities=frozenset({"agent"}),
                candidate_kinds=frozenset({"code"}),
            ),
        ),
    )

    def launch(host, spec):
        (host.workspace / "prior.txt").write_text("prior candidate", encoding="utf-8")
        res = host._eval_broker.submit_attempt(
            {"kind": "code", "path": "prior.txt", "async": False},
            requester=Requester.AGENT,
        )
        assert res["accepted"] is True and host._eval_broker.completed_attempt_count() == 1
        error = LeaseRejected("execution lease is terminal", "state")
        error.infrastructure_failure = _lease_detail(WORKER_LEASE_LOST, "FAILED")
        error.rsi_failure_stage = "session"
        raise error

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", launch)

    def broken_stop(self, *args, **kwargs):
        events.append("drain_failed")
        raise RuntimeError("drain boom")

    monkeypatch.setattr(Host, "stop_unstarted_research", broken_stop)

    original_close = Host.close

    def tracked_close(self):
        events.append("host_close")
        return original_close(self)

    monkeypatch.setattr(Host, "close", tracked_close)

    with pytest.raises(LeaseRejected):
        run_from_config(RunConfig.load(path), adapter_registry=registry)

    assert events == ["drain_failed", "finalize", "host_close", "setup_close"]
    result = json.loads((tmp_path / "run/control/monitor_result.json").read_text(encoding="utf-8"))
    assert result["task_finalization"]["ok"] is True
    assert result["agent_session"]["completed_attempts"] == 1


def test_infrastructure_ending_without_handover_does_not_drain_or_finalize():
    events: list[str] = []
    host = SimpleNamespace(
        stop_unstarted_research=lambda: events.append("drain"),
        trajectory_journal=lambda: SimpleNamespace(append=lambda event, **fields: None),
    )

    class Setup:
        broker = SimpleNamespace(completed_attempt_count=lambda: 1)

        def hands_over(self, trigger: str) -> bool:
            events.append("hands_over")
            return False

        def finalize(self, _host, _package, _report: dict) -> dict:
            events.append("finalize")
            return {"ok": True}

    report = _infrastructure_ending(
        host,
        Setup(),
        None,
        _lease_detail(WORKER_LEASE_LOST, "FAILED"),
        failure_stage="session",
        monitor_observer=None,
    )

    assert events == ["hands_over"]
    assert report["ok"] is False
    assert report["stop"] == "infrastructure_failure"
    assert (report["agent_stop"], report["session_stop"]) == ("aborted", "infrastructure_failure")
    assert report["completed_attempts"] == 1
    assert "task_finalization" not in report
