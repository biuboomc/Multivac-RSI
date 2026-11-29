"""A reference evaluation that keeps failing is spaced, and a deterministic one ends the session.

pkasmoke08-20261129c: the lower Agent asked for the ``generation_harness``
reference 595 times, once a minute for 14 h. Each was refused in about a
second, before any lease, because its harness evaluation could not find the
Driver it was served. The broker told it every time to "request it again with
retry_failed", and nothing counted.

fix-aa's bound did not see this. ``loop_host.UNMEASURED_LAPS_CAP`` counts the
laps of a *configured loop* whose candidate evaluations measured nothing; a
free Agent session has no laps, and a reference evaluation is not a candidate
lap. The bound here sits where every reference retry goes through, the broker,
keyed on the failure's class (kind, retryable, code), never its text:

* every failure spaces the next retry (1, 2, 4, 8, then 15 min); an earlier
  retry is refused with when it may come, and not counted;
* a deterministic failure (not retryable, e.g. ``driver_admission_refused``)
  at :data:`REFERENCE_FAILURE_CAP` in a row ends the session, which finalization
  hands over through the run's ``infrastructure_failure`` trigger;
* a retryable failure never ends the session by count: the session's clock does.
"""
from __future__ import annotations

import ast
import json
import time
from types import SimpleNamespace
from pathlib import Path

import pytest

from multivac_rsi import event_outcome, run_resume
from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import (REFERENCE_FAILED_STOP, REFERENCE_FAILURE_CAP, REFERENCE_RETRY_SPACING_S,
                                      EvalBroker, EvalBrokerError)
from multivac_rsi.evaluation_backend import (EvaluationCapabilities, EvaluationExecutionError, EvaluationFailure,
                                             EvaluationHandle, EvaluationStatus, classify_failure)
from multivac_rsi.monitor import TrajectoryJournal
from multivac_rsi.task_setups.configured import INFRASTRUCTURE_STOP
from test_operator_finish import BEST, _own_loop, _setup, final_session  # noqa: F401 (a fixture)

SRC = Path(__file__).resolve().parents[1] / "src/multivac_rsi"
ADMISSION = EvaluationFailure("infrastructure", False, code="driver_admission_refused")
TRANSIENT = EvaluationFailure("infrastructure", True)


def target() -> dict:
    return {"adapter": "fail-eval", "candidate_kind": "code", "feedback": "aggregate",
            "metrics": [{"id": "score", "direction": "maximize", "public": True}],
            "evaluator_runtime": {"fingerprint": "fixed-protocol"},
            "baseline": {"reference_id": "base", "metric": "score", "required": False,
                         "comparison": "matched_reference"}}


class FailingBackend:
    """Every evaluation fails at once; ``failures`` says with what, in order (then the last again)."""

    def __init__(self, *failures):
        self.failures = list(failures) or [ADMISSION]
        self.evaluations = 0
        self.failed: dict[str, EvaluationFailure] = {}
        self.clock = time.time
        self.ended: dict[str, float] = {}

    def capabilities(self):
        return EvaluationCapabilities(name="fail-eval", candidate_kinds=frozenset({"code"}),
                                      feedback_modes=frozenset({"aggregate", "none"}), cancel_pending=False)

    def cancel(self, handle):
        raise NotImplementedError

    def usage(self, handle):
        return {"wall_s": None}

    def evaluate(self, candidate, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.evaluations += 1
        handle = EvaluationHandle("eval-%d" % self.evaluations, "fail-eval", run_dir)
        failure = self.failures.pop(0) if len(self.failures) > 1 else self.failures[0]
        self.failed[handle.id] = failure
        self.ended[handle.id] = self.clock()
        return handle

    def status(self, handle):
        now = self.ended[handle.id]
        # The text differs every time, as an infrastructure message's ids and times do.
        return EvaluationStatus(handle, "failed", now, started_at=now, ended_at=now,
                                error="refused at %f for %s" % (now, handle.id), failure=self.failed[handle.id])

    def wait(self, handle, **kwargs):
        return self.status(handle)

    def resume(self, handle):
        return handle

    def receipt(self, handle):
        raise AssertionError("a failed evaluation has no receipt")


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def session(tmp_path, backend):
    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    broker = EvalBroker.open(
        None, workroot=tmp_path / "work", run_dir=tmp_path / "eval", journal=journal,
        evaluation_backend=backend, evaluation_target=target(),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    broker._clock = backend.clock = clock = Clock()
    candidate = broker.workroot / "candidate.txt"
    candidate.write_text("candidate", encoding="utf-8")
    broker.bind_reference("base", candidate)
    return broker, journal, clock


def events(journal, name):
    rows = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines() if line]
    return [row for row in rows if row.get("event") == name]


def retry(broker):
    return broker.submit_reference({"reference_id": "base", "retry_failed": True})


def test_the_bound_and_its_stop_have_names():
    assert REFERENCE_FAILURE_CAP == 5
    assert REFERENCE_FAILED_STOP == "reference_failed_repeatedly"
    assert REFERENCE_RETRY_SPACING_S == (60.0, 120.0, 240.0, 480.0, 900.0)


def test_a_deterministic_refusal_ends_the_session_at_the_fifth_in_a_row(tmp_path):
    backend = FailingBackend(ADMISSION)
    broker, journal, clock = session(tmp_path, backend)
    try:
        broker.submit_reference({"reference_id": "base"})
        for _ in range(REFERENCE_FAILURE_CAP - 1):
            clock.now += 3600
            retry(broker)
        assert backend.evaluations == REFERENCE_FAILURE_CAP
        clock.now += 3600
        with pytest.raises(EvalBrokerError, match=REFERENCE_FAILED_STOP) as caught:
            retry(broker)
        assert caught.value.code == "budget"
        assert backend.evaluations == REFERENCE_FAILURE_CAP, "five evaluations paid for, never a sixth"
        stopped = broker.iteration_status()["research_stopped"]
        assert stopped == {"stop": REFERENCE_FAILED_STOP, "reference_id": "base", "failures": 5,
                           "failure": "infrastructure", "code": "driver_admission_refused"}
        assert "refused at" not in json.dumps(broker.iteration_status()), "never the evaluator's text"
        [noted] = events(journal, REFERENCE_FAILED_STOP)
        assert noted["failures"] == 5 and noted["code"] == "driver_admission_refused"
        clock.now += 3600
        with pytest.raises(EvalBrokerError, match=REFERENCE_FAILED_STOP):
            retry(broker)
        assert backend.evaluations == REFERENCE_FAILURE_CAP
    finally:
        broker.close()


def test_an_early_retry_is_told_when_and_is_not_counted(tmp_path):
    backend = FailingBackend(ADMISSION)
    broker, _, clock = session(tmp_path, backend)
    try:
        broker.submit_reference({"reference_id": "base"})
        failed_at = clock.now
        for _ in range(10):
            with pytest.raises(EvalBrokerError, match="wait until") as caught:
                retry(broker)
            assert caught.value.code == "policy"
            assert caught.value.retry_after_s == pytest.approx(failed_at + REFERENCE_RETRY_SPACING_S[0] - clock.now)
            clock.now += 5
        assert backend.evaluations == 1
        assert broker._reference_failures["base"]["count"] == 1, "refusals for coming early are not failures"
        clock.now += REFERENCE_RETRY_SPACING_S[0]
        retry(broker)
        assert backend.evaluations == 2
    finally:
        broker.close()


def test_the_spacing_grows_then_holds_at_fifteen_minutes(tmp_path):
    backend = FailingBackend(TRANSIENT)
    broker, _, clock = session(tmp_path, backend)
    try:
        broker.submit_reference({"reference_id": "base"})
        for spacing in (60, 120, 240, 480, 900, 900, 900):
            clock.now += spacing - 1
            with pytest.raises(EvalBrokerError, match="wait until"):
                retry(broker)
            clock.now += 1
            retry(broker)
        assert backend.evaluations == 8
    finally:
        broker.close()


def test_a_retryable_failure_never_ends_the_session_by_count(tmp_path):
    backend = FailingBackend(TRANSIENT)
    broker, _, clock = session(tmp_path, backend)
    try:
        broker.submit_reference({"reference_id": "base"})
        for _ in range(4 * REFERENCE_FAILURE_CAP):
            clock.now += 3600
            retry(broker)
        assert backend.evaluations == 4 * REFERENCE_FAILURE_CAP + 1
        assert broker.iteration_status()["research_stopped"] is None
    finally:
        broker.close()


def test_another_failure_class_starts_the_count_again(tmp_path):
    other = EvaluationFailure("evaluator", False)
    backend = FailingBackend(ADMISSION, ADMISSION, ADMISSION, ADMISSION, other, ADMISSION, ADMISSION, ADMISSION,
                             ADMISSION)
    broker, _, clock = session(tmp_path, backend)
    try:
        broker.submit_reference({"reference_id": "base"})
        for _ in range(8):
            clock.now += 3600
            retry(broker)
        assert backend.evaluations == 9
        assert broker.iteration_status()["research_stopped"] is None
        assert broker._reference_failures["base"]["count"] == 3
    finally:
        broker.close()


def test_asking_without_retry_does_not_count(tmp_path):
    backend = FailingBackend(ADMISSION)
    broker, _, _ = session(tmp_path, backend)
    try:
        broker.submit_reference({"reference_id": "base"})
        for _ in range(3 * REFERENCE_FAILURE_CAP):
            assert broker.submit_reference({"reference_id": "base"})["status"] == "failed"
        assert backend.evaluations == 1 and broker.iteration_status()["research_stopped"] is None
    finally:
        broker.close()


def test_the_count_is_saved_state(tmp_path):
    backend = FailingBackend(ADMISSION)
    broker, _, clock = session(tmp_path, backend)
    try:
        broker.submit_reference({"reference_id": "base"})
        for _ in range(2):
            clock.now += 3600
            retry(broker)
        saved = broker._state_payload()
    finally:
        broker.close()
    tally = saved["reference_failures"]["base"]
    assert tally["count"] == 2 and tally["key"] == ["infrastructure", False, "driver_admission_refused"]
    assert saved["research_stopped"] is None


def test_the_failure_code_survives_classification_and_the_backend_record():
    error = EvaluationExecutionError("refused", kind="infrastructure", retryable=False,
                                     code="driver_admission_refused")
    failure = classify_failure(error)
    assert (failure.kind, failure.retryable, failure.code) == ("infrastructure", False, "driver_admission_refused")
    assert failure.agent_projection() == {"kind": "infrastructure", "retryable": False}
    with pytest.raises(ValueError, match="code-set identifier"):
        EvaluationFailure("infrastructure", code="Not A Code")


# -- the session ends on it ------------------------------------------------------------------------

def test_the_owned_session_ends_on_the_stop_at_the_turn_end(tmp_path):
    stopped = {"stop": REFERENCE_FAILED_STOP, "reference_id": "base", "failures": 5, "failure": "evaluator"}
    report, harness = _own_loop(tmp_path, [{"completed_attempts": 2, "research_stopped": stopped}] * 3)
    assert report["stop"] == REFERENCE_FAILED_STOP and report["completed_attempts"] == 2
    assert report["infrastructure_failure"] == {"stage": "evaluation", "kind": "evaluator",
                                                "reference_id": "base", "failures": 5}
    assert len(harness.prompts) == 1, "the turn that saw the stop is the last"


def test_finalization_hands_over_through_the_infrastructure_trigger(tmp_path, final_session):
    setup, host, package, noted = _setup(tmp_path)
    report = {"ok": False, "stop": REFERENCE_FAILED_STOP, "turns": 40, "completed_attempts": 3,
              "infrastructure_failure": {"stage": "evaluation", "reference_id": "base", "failures": 5}}
    result = setup.finalize(host, package, report)
    assert setup.broker.designated == [BEST["attempt_id"]]
    assert result["fallback"]["trigger"] == INFRASTRUCTURE_STOP
    assert noted[0][0] == "infrastructure_handover_designated"


def test_a_run_that_turned_the_trigger_off_hands_nothing_over(tmp_path, final_session):
    setup, host, package, _ = _setup(tmp_path, {"handover_triggers": ["session_time"]})
    result = setup.finalize(host, package, {"ok": False, "stop": REFERENCE_FAILED_STOP})
    assert setup.broker.designated == [] and result["ok"] is False


# -- every reader that branches on how a session ended ----------------------------------------------

def test_every_reader_classifies_the_stop():
    assert event_outcome.stop_outcome(REFERENCE_FAILED_STOP) == event_outcome.FAILED
    assert REFERENCE_FAILED_STOP in event_outcome.STOPS_FAILED
    # A native continuation would only be refused again: the count is in the saved state.
    assert REFERENCE_FAILED_STOP in run_resume.DELIBERATE_ENDINGS


def test_the_runner_writes_the_same_word_the_broker_defines():
    tree = ast.parse((SRC / "runner/own_loop.py").read_text(encoding="utf-8"))
    written = {node.value for node in ast.walk(tree)
               if isinstance(node, ast.Constant) and node.value == REFERENCE_FAILED_STOP}
    assert written == {REFERENCE_FAILED_STOP}


# -- what counts as deterministic: a refusal at admission, before any lease -----------------------

def _adapter(error):
    from multivac_rsi_evals_solvers.plan_harness_backend import PlanHarnessAdapter
    adapter = PlanHarnessAdapter.__new__(PlanHarnessAdapter)
    adapter.prepare = lambda target, *, run_dir: run_dir
    adapter._validate_candidate = lambda candidate, target: None
    adapter._candidate_digest = lambda candidate: "same"

    def scorer(candidate, *, split, run_dir):
        raise error
    adapter.scorer = scorer
    return adapter


def test_a_driver_refused_at_admission_fails_the_evaluation_not_retryable(tmp_path):
    from multivac_rsi_evals_solvers.plan_harness_backend import DRIVER_ADMISSION_REFUSED, DriverAdmissionRefused
    refused = DriverAdmissionRefused("harness evaluation requires the bound managed Driver service")
    with pytest.raises(EvaluationExecutionError) as caught:
        _adapter(refused).score(tmp_path / "c", {"split": "s"}, run_dir=tmp_path)
    failure = classify_failure(caught.value)
    assert (failure.kind, failure.retryable, failure.code) == ("infrastructure", False, DRIVER_ADMISSION_REFUSED)


def test_any_other_backend_error_stays_retryable_with_no_code(tmp_path):
    from multivac_rsi.compute.backend import BackendError
    with pytest.raises(EvaluationExecutionError) as caught:
        _adapter(BackendError("lease lost")).score(tmp_path / "c", {"split": "s"}, run_dir=tmp_path)
    failure = classify_failure(caught.value)
    assert (failure.kind, failure.retryable, failure.code) == ("infrastructure", True, None)


def test_the_scorer_names_a_missing_binding_a_refusal_at_admission(tmp_path):
    from multivac_rsi_evals_solvers.plan_harness_backend import DriverAdmissionRefused, PlanHarnessScorer
    scorer = PlanHarnessScorer.__new__(PlanHarnessScorer)
    scorer.host = SimpleNamespace(run_dir=tmp_path, gateway=SimpleNamespace(_live={}), _managed_driver_spec=None)
    scorer.session = {"service": "configured-driver"}
    with pytest.raises(DriverAdmissionRefused):
        scorer._managed_transport()



# -- the Host's own baseline retries wait the spacing out --------------------------------------------

def _baseline_setup(broker, clock, wall_s):
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.broker, setup.baseline_before_agent = broker, True
    setup.reference_paths = {"base": broker.workroot / "candidate.txt"}
    setup.slept = []

    def sleep(seconds):
        setup.slept.append(seconds)
        clock.now += seconds
    setup._sleep = sleep
    package = SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(
        evaluation={"baseline": {"reference_id": "base"}})))
    host = SimpleNamespace(budget=SimpleNamespace(remaining=lambda: SimpleNamespace(wall_s=wall_s)),
                           trajectory_journal=lambda: _Rows())
    return setup, package, host


class _Rows:
    def append(self, *args, **kwargs):
        pass


def test_a_failing_baseline_uses_its_retries_with_the_spacing_waited_out(tmp_path):
    """Before spacing this loop retried at once; with it, the first retry was refused and the run ended."""
    from multivac_rsi.task_setups.configured import BASELINE_RETRIES
    backend = FailingBackend(TRANSIENT)
    broker, _, clock = session(tmp_path, backend)
    try:
        setup, package, host = _baseline_setup(broker, clock, wall_s=86400)
        with pytest.raises(ValueError, match="did not complete before the Agent started"):
            setup.before_agent(host, package)
        assert backend.evaluations == 1 + BASELINE_RETRIES
        assert setup.slept == [pytest.approx(60.0), pytest.approx(120.0)]
    finally:
        broker.close()


def test_a_baseline_retry_the_wall_budget_cannot_wait_for_ends_the_run(tmp_path):
    broker, _, clock = session(tmp_path, FailingBackend(TRANSIENT))
    try:
        setup, package, host = _baseline_setup(broker, clock, wall_s=30)
        with pytest.raises(ValueError, match="wall budget ends before the baseline"):
            setup.before_agent(host, package)
        assert setup.slept == []
    finally:
        broker.close()


def test_a_served_model_mismatch_fails_not_retryable_under_its_own_code(tmp_path):
    from multivac_rsi_evals_solvers.plan_harness_backend import SERVED_MODEL_MISMATCH, DriverAdmissionRefused
    with pytest.raises(EvaluationExecutionError) as caught:
        _adapter(DriverAdmissionRefused("lists another model", SERVED_MODEL_MISMATCH)).score(
            tmp_path / "c", {"split": "s"}, run_dir=tmp_path)
    failure = classify_failure(caught.value)
    assert (failure.kind, failure.retryable, failure.code) == ("infrastructure", False, SERVED_MODEL_MISMATCH)
