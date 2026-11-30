"""An evaluation submitted before the Agent session ended is waited for and counted.

Written from the Q8 smoke of 2026-11-30 (TASR26, L0 deadline 2400 s). Two
runs had an evaluation in flight at the deadline, and neither was handed over:

* ``q8s-ht``: the drain saw no active evaluation and finalization wrote
  ``session_handover_skipped "no scored attempt"``. In the same second the
  attempt's ``submit`` row was written with aggregate 0.0465. The backend had
  finished; the Broker had not yet settled the result, and
  ``active_evaluations`` counted only what the backend still ran.
* ``q8s-pw``: the evaluation was running when the session ended. Its next
  evaluator lease was refused "the Agent session has ended", it failed as an
  infrastructure failure, and the hand-over again found no scored attempt.

Closing research compute at the session's end is for compute the Agent asked
for (training, inference, environments, workers). An evaluation's own leases
are the measurement of what the Agent already submitted, bounded by
``evaluation_drain_timeout_s``, and are not closed.
"""
from __future__ import annotations

import time

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Role
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationHandle, EvaluationStatus
from multivac_rsi.monitor import TrajectoryJournal

TARGET = {
    "adapter": "unit-eval", "candidate_kind": "code", "feedback": "aggregate",
    "metrics": [{"id": "overall_score", "direction": "maximize", "public": True}],
    "evaluator_runtime": {"fingerprint": "fixed-protocol"},
}


class Backend:
    """An evaluation that runs until ``state`` is set to ``completed``."""

    def __init__(self):
        self.state = "running"
        self.targets: dict[str, dict] = {}

    def capabilities(self):
        return EvaluationCapabilities(name="unit-eval", candidate_kinds=frozenset({"code"}),
                                      feedback_modes=frozenset({"aggregate", "none"}), cancel_pending=False)

    def cancel(self, handle):
        raise NotImplementedError

    def usage(self, handle):
        return {"wall_s": None}

    def evaluate(self, candidate, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        handle = EvaluationHandle("eval-%d" % (len(self.targets) + 1), "unit-eval", run_dir)
        self.targets[handle.id] = target
        return handle

    def status(self, handle):
        now = time.time()
        done = self.state == "completed"
        return EvaluationStatus(handle, self.state, now, started_at=now, ended_at=now if done else None)

    def wait(self, handle, **kwargs):
        return self.status(handle)

    def resume(self, handle):
        return handle

    def receipt(self, handle):
        context = self.targets[handle.id]["execution_context"]
        return EvaluationReceipt("unit-eval", "fixed-protocol", context["candidate_sha256"],
                                 {"overall_score": 0.0465}, metadata={})


def test_an_evaluation_the_backend_finished_is_settled_before_the_drain_reads_zero(tmp_path):
    backend = Backend()
    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    broker = EvalBroker.open(
        None, workroot=tmp_path / "work", run_dir=tmp_path / "eval", journal=journal,
        evaluation_backend=backend, evaluation_target=dict(TARGET),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    try:
        (broker.workroot / "candidate.txt").write_text("candidate", encoding="utf-8")
        ack = broker.submit_attempt({"kind": "code", "path": "candidate.txt", "async": True})
        assert broker.active_evaluations() == 1
        backend.state = "completed"  # the backend is done; nobody has asked the Broker since
        assert broker.active_evaluations() == 0
        best = broker.best_scored_attempt()
        assert best is not None and best["attempt_id"] == ack["attempt_id"]
        assert best["score"] == pytest.approx(0.0465)
    finally:
        broker.close()


def _waiting(host, monkeypatch, role):
    monkeypatch.setattr(host.gateway.backend, "status", lambda handle: BackendState.PENDING)
    lid = host.host_compute().request(LeaseSpec(role=role, image="img", timeout_s=60, gpu=0))
    assert host.gateway.state(lid) == LeaseState.PROVISIONING
    monkeypatch.undo()
    return lid


def test_closing_research_leaves_an_evaluations_leases_alone(gpu_host, monkeypatch):
    compute = gpu_host.host_compute()
    evaluation = _waiting(gpu_host, monkeypatch, Role.HEVAL)
    training = _waiting(gpu_host, monkeypatch, Role.TRAIN)
    assert gpu_host.gateway.close_research("the Agent session has ended") == 1
    assert gpu_host.gateway.state(training) == LeaseState.KILLED
    assert gpu_host.gateway.state(evaluation) != LeaseState.KILLED
    # A running evaluation's next lease (a checker after its solver, the next shard) is admitted.
    assert gpu_host.gateway.state(compute.request(LeaseSpec(role=Role.HEVAL, image="img", timeout_s=60, gpu=0))) \
        == LeaseState.READY
    with pytest.raises(LeaseRejected, match="Agent session has ended"):
        compute.request(LeaseSpec(role=Role.TRAIN, image="img", timeout_s=60, gpu=0))
    gpu_host.gateway.close_research(None)


from multivac_rsi.compute.gateway import _OPEN_AFTER_THE_SESSION


@pytest.mark.parametrize("role", sorted(set(Role) - _OPEN_AFTER_THE_SESSION, key=lambda r: r.value))
def test_every_research_role_is_closed_at_the_session_end(gpu_host, monkeypatch, role):
    compute = gpu_host.host_compute()
    waiting = _waiting(gpu_host, monkeypatch, role)
    assert gpu_host.gateway.close_research("the Agent session has ended") == 1
    assert gpu_host.gateway.state(waiting) == LeaseState.KILLED
    with pytest.raises(LeaseRejected, match="Agent session has ended"):
        compute.request(LeaseSpec(role=role, image="img", timeout_s=60, gpu=0))
    gpu_host.gateway.close_research(None)


@pytest.mark.parametrize("role", [Role.HEVAL, Role.JUDGE])
def test_every_measurement_role_stays_open_at_the_session_end(gpu_host, monkeypatch, role):
    compute = gpu_host.host_compute()
    waiting = _waiting(gpu_host, monkeypatch, role)
    assert gpu_host.gateway.close_research("the Agent session has ended") == 0
    assert gpu_host.gateway.state(waiting) != LeaseState.KILLED
    assert gpu_host.gateway.state(compute.request(LeaseSpec(role=role, image="img", timeout_s=60, gpu=0))) \
        == LeaseState.READY
    gpu_host.gateway.close_research(None)


def test_a_settle_that_fails_counts_as_running_and_is_said(tmp_path, monkeypatch):
    backend = Backend()
    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    broker = EvalBroker.open(
        None, workroot=tmp_path / "work", run_dir=tmp_path / "eval", journal=journal,
        evaluation_backend=backend, evaluation_target=dict(TARGET),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    try:
        (broker.workroot / "candidate.txt").write_text("candidate", encoding="utf-8")
        ack = broker.submit_attempt({"kind": "code", "path": "candidate.txt", "async": True})
        backend.state = "completed"

        def broken(req):
            raise OSError("disk full")
        monkeypatch.setattr(broker, "attempt_status", broken)
        assert broker.active_evaluations() == 1
        assert "evaluation_settle_failed" in journal.path.read_text()
        monkeypatch.undo()
        assert broker.active_evaluations() == 0
        assert broker.best_scored_attempt()["attempt_id"] == ack["attempt_id"]
    finally:
        broker.close()


def test_the_host_ends_the_agents_session_before_it_closes_compute(gpu_host, monkeypatch):
    from types import SimpleNamespace
    order = []
    monkeypatch.setattr(gpu_host, "_agent_gate", SimpleNamespace(end_session=lambda: order.append("gate")),
                        raising=False)
    import multivac_rsi.compute.gateway as gateway_module
    real = gateway_module.close_research_leases

    def close(reason):
        order.append("close" if reason else "reopen")
        return real(reason)
    monkeypatch.setattr(gateway_module, "close_research_leases", close)
    monkeypatch.setattr(gpu_host, "_eval_broker", SimpleNamespace(active_evaluations=lambda: 0, close=lambda: None))
    gpu_host.stop_unstarted_research(poll_s=0)
    assert order[0] == "gate" and order[1] == "close"
