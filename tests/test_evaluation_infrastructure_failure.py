"""An evaluation whose lease dies before READY is an infrastructure failure, and ends legibly.

v02cpu-flashrsi-20261114c, unbilled probe ``probe-a60c93c8f8/6``: two of its
four solver shards were refused at rjob submission (the admission webhook
timed out), ``backend_state.json`` recorded ``failure: {kind: unknown,
retryable: false}``, the run died 13 evaluations in with ``stop: null``,
``failure_stage: task_setup`` and no ``agent_session`` record, and the root
ledger held no row for any of its 126 evaluator leases -- they were all in
``evaluator_host/ledger.jsonl``, which nothing pointed at.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.lease import LeaseNotReady
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError, EvaluationInfrastructureError
from multivac_rsi.evaluation_backend import (EvaluationCapabilities, EvaluationExecutionError,
                                        EvaluationFailure, ThreadedEvaluationBackend,
                                        classify_failure)

LEASE = "lease-d8dae0410d59"


def not_ready(**extra):
    error = LeaseNotReady(f"lease {LEASE} reached terminal state FAILED before READY", lease_id=LEASE,
                          state="FAILED", reason="failed calling webhook (InternalError)")
    for name, value in extra.items():
        setattr(error, name, value)
    return error


class _Raising:
    def __init__(self, error):
        self.error = error

    def score(self, candidate, target, *, run_dir):
        raise self.error


def _backend(error):
    return ThreadedEvaluationBackend(lambda target: _Raising(error), EvaluationCapabilities(
        name="fake", modalities=frozenset({"program"}), candidate_kinds=frozenset({"solver_program"})))


def _target():
    return {"adapter": "fake", "modality": "program", "candidate_kind": "solver_program",
            "feedback": "aggregate", "metrics": [{"id": "score"}]}


def _failed(tmp_path, error):
    backend = _backend(error)
    candidate = tmp_path / "solver"
    candidate.mkdir(exist_ok=True)
    handle = backend.evaluate(candidate, _target(), run_dir=tmp_path / "eval")
    return backend, handle, backend.wait(handle, timeout_s=10)


# ------------------------------------------------------- classification


def test_a_lease_that_died_before_ready_is_infrastructure_and_retryable(tmp_path):
    backend, handle, status = _failed(tmp_path, not_ready(attempts=3, failed_leases=["a", "b", LEASE]))
    assert status.state == "failed"
    assert status.failure == EvaluationFailure("infrastructure", True)
    assert status.failure.agent_projection() == {"kind": "infrastructure", "retryable": True}
    state = json.loads((tmp_path / "eval/backend_state.json").read_text())
    assert state["failure"] == {"kind": "infrastructure", "retryable": True}
    # Which lease, job and node -- none here: the scheduler never created one.
    assert state["infrastructure"] == {"lease_id": LEASE, "lease_state": "FAILED", "handle": None,
                                       "node": None, "attempts": 3, "failed_leases": ["a", "b", LEASE]}
    assert "webhook" not in json.dumps(state["infrastructure"])


def test_the_lease_failure_is_found_behind_a_wrapping_error():
    try:
        try:
            raise not_ready()
        except LeaseNotReady as inner:
            raise ValueError("shard failed") from inner
    except ValueError as outer:
        failure = classify_failure(outer)
    assert (failure.kind, failure.retryable, failure.detail["lease_id"]) == ("infrastructure", True, LEASE)


def test_any_other_error_is_still_unknown_and_an_adapters_declaration_still_wins(tmp_path):
    assert classify_failure(RuntimeError("boom")) == EvaluationFailure("unknown")
    declared = EvaluationExecutionError("bad solver", kind="candidate")
    assert classify_failure(declared) == EvaluationFailure("candidate")
    _backend_, _handle, status = _failed(tmp_path, RuntimeError("boom"))
    assert status.failure == EvaluationFailure("unknown")
    assert "infrastructure" not in json.loads((tmp_path / "eval/backend_state.json").read_text())


# ------------------------------------------------------- the broker


def _probe_broker(tmp_path, backend):
    broker = EvalBroker.__new__(EvalBroker)
    broker.evaluation_adapter = None
    broker.evaluation_backend = backend
    broker._evaluation_capabilities = backend.capabilities()
    broker.evaluation_target = _target()
    broker._state_path = None
    broker.workroot = tmp_path
    level = SimpleNamespace(name="probe", receipt_dir=lambda root: Path(root) / "probe_evaluation")
    return broker, level


def test_an_unbilled_probe_on_failed_infrastructure_raises_its_identity(tmp_path):
    from multivac_rsi.compute.lease import Requester
    broker, level = _probe_broker(tmp_path, _backend(not_ready(attempts=3)))
    (tmp_path / "solver").mkdir()
    with pytest.raises(EvaluationInfrastructureError) as raised:
        broker._probe_score_here(level, "probe-a60c93c8f8/6", tmp_path / "solver", "0" * 64,
                                 Requester.HOST)
    assert isinstance(raised.value, EvalBrokerError)
    detail = raised.value.infrastructure_failure
    assert detail["stage"] == "evaluation" and detail["kind"] == "infrastructure"
    assert detail["attempt_id"] == "probe-a60c93c8f8/6" and detail["purpose"] == "unbilled"
    assert detail["level"] == "probe" and detail["lease_id"] == LEASE and detail["attempts"] == 3
    assert detail["evaluation_handle"].startswith("eval-")


def test_an_unbilled_probe_that_failed_on_the_candidate_is_not_infrastructure(tmp_path):
    from multivac_rsi.compute.lease import Requester
    broker, level = _probe_broker(tmp_path, _backend(EvaluationExecutionError("bad", kind="candidate")))
    (tmp_path / "solver").mkdir()
    with pytest.raises(EvalBrokerError) as raised:
        broker._probe_score_here(level, "probe-x/0", tmp_path / "solver", "0" * 64, Requester.HOST)
    assert not isinstance(raised.value, EvaluationInfrastructureError)


# ------------------------------------------------------- the run's ending


def test_the_failure_detail_is_found_through_the_exception_chain():
    from multivac_rsi.run_config import _infrastructure_failure_of
    error = EvaluationInfrastructureError("x", detail={"lease_id": LEASE})
    try:
        try:
            raise error
        except EvaluationInfrastructureError as inner:
            raise RuntimeError("operation failed") from inner
    except RuntimeError as outer:
        assert _infrastructure_failure_of(outer) == {"lease_id": LEASE}
    assert _infrastructure_failure_of(RuntimeError("x")) is None


class _Setup:
    def __init__(self, hands_over=True, completed=13):
        self.broker = SimpleNamespace(completed_attempt_count=lambda: completed)
        self._hands_over = hands_over
        self.finalized = []

    def hands_over(self, trigger):
        return self._hands_over and trigger == "infrastructure_failure"

    def finalize(self, host, package, report):
        self.finalized.append(dict(report))
        return {"ok": True, "selected_by": "host_fallback", "metrics": {"selected": {"m": 1.0}}}


def _host(noted):
    return SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(
        append=lambda event, **fields: noted.append((event, fields))))


def test_an_infrastructure_abort_ends_with_a_stop_its_identity_and_the_session_record():
    from multivac_rsi.run_config import _infrastructure_ending
    noted, setup = [], _Setup()
    detail = {"stage": "evaluation", "lease_id": LEASE, "attempt_id": "probe-a60c93c8f8/6"}
    report = _infrastructure_ending(_host(noted), setup, None, detail,
                                    failure_stage="configured_loop", monitor_observer=None)
    assert report["ok"] is False and report["stop"] == "infrastructure_failure"
    assert report["infrastructure_failure"] == {**detail, "failure_stage": "configured_loop"}
    # The loop runs before the Agent session, so the session never started.
    assert (report["agent_stop"], report["session_stop"]) == ("not_started", "not_started")
    assert report["completed_attempts"] == 13
    # The run's handover_triggers allowed it: the gate's best went to the final
    # protocol, and the run is still not ok -- this is not a configured ending.
    assert setup.finalized and setup.finalized[0]["stop"] == "infrastructure_failure"
    assert report["task_finalization"]["selected_by"] == "host_fallback"
    assert noted[0][0] == "infrastructure_failure" and noted[0][1]["lease_id"] == LEASE


def test_without_the_trigger_there_is_no_hand_over():
    from multivac_rsi.run_config import _infrastructure_ending
    setup = _Setup(hands_over=False)
    report = _infrastructure_ending(_host([]), setup, None, {"lease_id": LEASE},
                                    failure_stage="session", monitor_observer=None)
    assert setup.finalized == [] and "task_finalization" not in report
    assert (report["agent_stop"], report["session_stop"]) == ("aborted", "infrastructure_failure")


def test_the_monitor_result_carries_the_stop_the_failure_and_the_session(tmp_path):
    from multivac_rsi.monitoring.runtime import RuntimeObserver, agent_session_record
    report = {"ok": False, "stop": "infrastructure_failure", "agent_stop": "not_started",
              "session_stop": "not_started", "completed_attempts": 0,
              "infrastructure_failure": {"lease_id": LEASE, "failure_stage": "configured_loop"}}
    assert agent_session_record(report) == {"agent_stop": "not_started", "session_stop": "not_started",
                                            "completed_attempts": 0}
    # Constructed, not hand-built. This was a ``__new__`` with the four
    # attributes ``close`` happened to read, and it then needed a fifth, a
    # sixth and a seventh as the writer learned to check ownership -- each time
    # failing with an AttributeError that said nothing about this test's
    # subject, which is the report. The constructor needs nothing but a stand-in
    # Host, and the periodic tick is harmless with ``_write`` stubbed out.
    from types import SimpleNamespace
    (tmp_path / "control").mkdir(exist_ok=True)  # a real run has one before it observes
    observer = RuntimeObserver(SimpleNamespace(run_dir=tmp_path, monitor_resources=lambda: [],
                                               budget=SimpleNamespace(token_accounting=lambda: {})),
                               interval_s=60)
    observer._write = lambda **kwargs: None
    observer._thread.start()
    observer.close(report=report, failed=True, failure_stage="configured_loop")
    result = json.loads((tmp_path / "control/monitor_result.json").read_text())
    assert result["stop"] == "infrastructure_failure" and result["ok"] is False
    assert result["failure_stage"] == "configured_loop"
    assert result["agent_session"]["session_stop"] == "not_started"
    assert result["infrastructure_failure"]["lease_id"] == LEASE


# ------------------------------------------------------- hand-over


def test_finalize_hands_over_on_an_infrastructure_failure_by_default(tmp_path, monkeypatch):
    from test_session_time_handover import BEST, HELD_OUT, _Final, _setup
    session = _Final()
    import multivac_rsi.eval_broker as broker_module
    import multivac_rsi.evaluation_runtime as runtime_module
    monkeypatch.setattr(broker_module.EvalBroker, "open_final", classmethod(lambda cls, *a, **k: session))
    monkeypatch.setattr(runtime_module, "evaluation_backend_from_config", lambda target, registry=None: None)
    setup, host, package, noted = _setup(tmp_path)
    assert setup.hands_over("infrastructure_failure") is True
    report = {"ok": False, "stop": "infrastructure_failure", "agent_stop": "not_started",
              "infrastructure_failure": {"lease_id": LEASE}}
    result = setup.finalize(host, package, report)
    assert setup.broker.designated == [BEST["attempt_id"]]
    assert result["metrics"] == {"selected": {"mean_lut_ratio": HELD_OUT}}
    assert result["fallback"]["trigger"] == "infrastructure_failure"
    assert result["fallback"]["infrastructure_failure"] == {"lease_id": LEASE}
    assert noted[0][0] == "infrastructure_handover_designated"


def test_finalize_without_the_trigger_reports_what_was_measured(tmp_path, monkeypatch):
    from test_session_time_handover import BEST, _setup
    setup, host, package, noted = _setup(tmp_path, {"handover_triggers": ["session_time"]})
    assert setup.hands_over("infrastructure_failure") is False
    result = setup.finalize(host, package, {"ok": False, "stop": "infrastructure_failure"})
    assert result["ok"] is False and result["best_scored_attempt"] == BEST
    assert setup.broker.designated == []


@pytest.mark.parametrize("value", [-1, 11, 1.0, "2", True])
def test_lease_ready_retries_override_is_checked_before_the_run(value):
    from multivac_rsi.task_setups import configured
    configured._check_limits({"lease_ready_retries": 2})
    with pytest.raises(ValueError, match="lease_ready_retries"):
        configured._check_limits({"lease_ready_retries": value})


# ------------------------------------------------------- failure stage


def test_a_failure_in_the_configured_loop_is_named_for_it_not_for_task_setup(gpu_host, tmp_path):
    from fakes import TEST_RUNNER_IMAGE
    from multivac_rsi.agent_cpu import mark_failure_stage, run_agent_cpu_worker, session_failure_stop

    def on_ready(compute, lease):
        raise mark_failure_stage(EvaluationInfrastructureError("x", detail={}), "configured_loop")
    with pytest.raises(EvaluationInfrastructureError) as raised:
        run_agent_cpu_worker(gpu_host.host_compute(), harness="dsh", prompt="task", image=TEST_RUNNER_IMAGE,
                             evidence_dir=tmp_path / "evidence", on_ready=on_ready)
    assert raised.value.rsi_failure_stage == "configured_loop"
    assert session_failure_stop(raised.value) == "configured_loop_error"


# ------------------------------------------------------- the root ledger


def test_the_root_ledger_points_at_a_separately_accounted_evaluator_host(tmp_path):
    from conftest import make_task
    from fakes import FakeGpuBackend
    from multivac_rsi.budget import LedgerKind
    from multivac_rsi.execution_accounting import PRIVATE_SCOPE_NOTE, record_private_scope
    from multivac_rsi.host import Host
    root = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run")
    scope = Host.create(make_task(strict=False), FakeGpuBackend(), tmp_path / "run/evaluator_host")
    try:
        data = record_private_scope(root, scope, purpose="evaluator_host")
        [note] = [entry for entry in root.ledger.of_kind(LedgerKind.NOTE) if entry.note == PRIVATE_SCOPE_NOTE]
        assert note.ref == "evaluator_host" and note.charged is False and note.data == data
        assert data["ledger"].endswith("evaluator_host/ledger.jsonl")
        assert data["compute_device"].endswith("evaluator_host/compute_device.jsonl")
        # A stand-in root without a ledger records nothing and does not fail.
        assert record_private_scope(SimpleNamespace(run_dir=tmp_path), scope, purpose="x") is None
    finally:
        scope.close()
        root.close()


# ------------------------------------------------------- end to end


def test_a_configured_loops_probe_on_failed_infrastructure_is_unmeasured_not_the_run_ended(
        tmp_path, monkeypatch):
    """The shape of v02cpu-flashrsi-20261114c through ``run_from_config``: a
    worker-transport run whose loop probes unbilled inside ``on_ready``, and
    whose probe fails on evaluator infrastructure.

    This test said the run *ended* here, legibly (``stop:
    infrastructure_failure``), until 2026-11-27. acc11o-1126a showed what that
    costs: one evaluation's lease that never came up ended a run at 8 of its
    30 attempts with no final. One evaluation failing on infrastructure is now
    that candidate unmeasured (``eval_broker._unmeasured_probe_row``), and what
    ends a loop that measures nothing is ``loop_host.UNMEASURED_LAPS_CAP``
    (test_one_evaluation_lease_failure.py).
    """
    from test_loop_host import OPS, PROBE_LEVEL, probe_loop, total
    from test_run_config import setup_config, worker_settings
    from multivac_rsi.run_config import RunConfig, run_from_config

    path, raw = setup_config(tmp_path)
    (tmp_path / "package" / "ops.py").write_text(OPS, encoding="utf-8")
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    loop = probe_loop()
    loop["positions"] = total(loop["positions"])
    loop["rounds"] = 2   # so the record shows whether a lap followed the failure
    raw.update(invocation_levels=[PROBE_LEVEL], loop=loop)
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    config = RunConfig.load(path)
    detail = {"stage": "evaluation", "kind": "infrastructure", "retryable": True, "lease_id": LEASE,
              "lease_state": "FAILED", "handle": None, "node": None, "attempts": 3,
              "attempt_id": "probe-a60c93c8f8/6", "purpose": "unbilled", "level": "probe",
              "evaluation_handle": "eval-a60c93c8f8"}
    scored = []

    def probe(self, level, label, path, digest, requester):
        scored.append(label)
        raise EvaluationInfrastructureError("unbilled evaluation failed on evaluator infrastructure",
                                            detail=detail)
    monkeypatch.setattr(EvalBroker, "_probe_score_here", probe)
    started = []

    def launch(host, spec, worker, *, stage_dir, on_ready, finalize_context=None):
        on_ready(host.host_compute(), "lease-loop")
        started.append(True)  # the Agent session would start here
        return {"ok": True, "stop": "agent"}
    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", launch)

    report = run_from_config(config)

    # Both declared rounds ran -- the second one after the first's probe failed
    # -- and the loop ended on its own round count, not on a failure and not on
    # the unmeasured-laps bound (two laps are below its three).
    loop = report["loop"]
    assert loop["rounds_run"] == 2 and loop["stopped"] == ""
    assert [lap["refused"] for lap in loop["laps"]] == [False, False]
    assert [lap["steps"] for lap in loop["laps"]] == [["round/1/observe/0"], ["round/2/observe/0"]]
    rows = [json.loads(line) for line in
            (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    unmeasured = [row for row in rows if row["event"] == "loop_lap_unmeasured"]
    assert [(row["round"], row["in_a_row"]) for row in unmeasured] == [(1, 1), (2, 2)]
    # And the run went on to the Agent session, as a run whose loop finished does.
    assert started == [True]
    assert report["ok"] is True and report["stop"] == "agent"
    assert not (config.run_dir / "control/runtime_failure.json").exists()
    # Each lap's sweep offered 66 candidates; the first one's leases failed, so
    # the other 65 were recorded unmeasured without a lease each.
    assert len(scored) == 2
    log = config.run_dir / "heval/probe_evaluation/calls.jsonl"
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [call["unmeasured"] for call in calls] == [66, 66]
    assert all(call["infrastructure_failure"]["lease_id"] == LEASE for call in calls)


def test_an_operations_own_billed_evaluation_on_failed_infrastructure_still_ends_the_run(
        tmp_path, monkeypatch):
    """What still ends a run with ``stop: infrastructure_failure``, end to end.

    After 2026-11-27 an evaluation whose leases failed is that evaluation
    unmeasured on the two paths the platform owns: an unbilled probe
    (``EvalBroker.evaluate_unbilled``) and the framework-owned gate
    (``loop_host``). An operation that calls ``call["evaluate"](path=...)``
    with no level submits to the billed gate itself, synchronously, and the
    ``EvaluationInfrastructureError`` comes out of *the operation*: whether an
    operation's own evaluation is one candidate or the end of its algorithm is
    the operation's to say, so the loop records ``loop_operation_failed`` and
    ``run_config`` ends the run legibly, as before. rsihub, gepa and declared
    call ``evaluate`` this way when they are given the billed level.

    The Agent-driven gate does not end a run here: ``agent_gate`` answers every
    exception to the Agent. The fixed final set raises a plain
    ``EvalBrokerError``, not this one.
    """
    from test_loop_host import OPS, total
    from test_one_evaluation_lease_failure import LEASE as FIELD_LEASE, stuck_lease
    from test_run_config import setup_config, worker_settings
    from multivac_rsi.run_config import RunConfig, run_from_config

    ops = OPS + '''

def evaluate_myself(call):
    (call["workspace"] / "own.txt").write_text("STUCK own candidate", encoding="utf-8")
    out = call["evaluate"](path="own.txt", changed_surface="solver")
    return {"observation": {"attempt": out.get("attempt_id")}}
'''
    # The transport #11 ran on: the loop runs inside the worker's on_ready.
    path, raw = setup_config(tmp_path)
    (tmp_path / "package" / "ops.py").write_text(ops, encoding="utf-8")
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    raw["loop"] = {"schema_version": "multivac_rsi.loop_structure.v1", "rounds": 2,
                   "positions": total({"observe": [{
                       "name": "own", "plugin": "own = package:ops.py:evaluate_myself",
                       "outputs": ["observation"]}]})}
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    config = RunConfig.load(path)
    stuck_lease(monkeypatch)
    started = []

    def launch(host, spec, worker, *, stage_dir, on_ready, finalize_context=None):
        on_ready(host.host_compute(), "lease-loop")
        started.append(True)
        return {"ok": True, "stop": "agent"}
    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", launch)

    with pytest.raises(EvaluationInfrastructureError):
        run_from_config(config)

    failure = json.loads((config.run_dir / "control/runtime_failure.json").read_text())
    assert failure["stop"] == "infrastructure_failure"
    assert failure["failure_stage"] == "configured_loop"
    assert failure["infrastructure_failure"]["lease_id"] == FIELD_LEASE
    assert failure["infrastructure_failure"]["purpose"] == "candidate"
    assert started == []
    summary = json.loads((config.run_dir / "loop/summary.json").read_text())
    assert summary["stopped"] == "operation_failed" and summary["rounds_run"] == 0
