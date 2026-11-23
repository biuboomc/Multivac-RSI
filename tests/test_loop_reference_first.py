"""The gate's configured reference is completed before a candidate is gated.

A task may declare a baseline the gate depends on. epfl6 declares
``baseline-solver``, the unmodified reference program, and ``EvalBroker``
refuses a candidate with *request and complete the configured reference
evaluation first* until it has a completed attempt for it.

In an agent-driven run the Agent does that, because its brief tells it to. In a
configured loop nobody did -- so a lap ran its whole observe and change block,
a real model call, a real unbilled probe and a staged candidate, and lost all
of it at the gate. That is what the first RSIHub run on epfl6 did: six of nine
operations completed, then ``framework evaluation refused``.

It is not an algorithm's decision. Every run on such a task needs the reference
whatever algorithm is driving, and the framework already owns the evaluation at
EXPERIMENT, so it owns the precondition too.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import json

from multivac_rsi.loop_host import candidate_evaluated, reference_evaluated
from multivac_rsi.loop_runner import StopLap


class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append({"event": event, **fields})


class Broker:
    """Answers submit_reference/wait_attempt from a scripted status sequence."""

    def __init__(self, baseline, statuses):
        self.evaluation_target = {"baseline": baseline} if baseline is not None else {}
        self.statuses = list(statuses)
        self.submits = []
        self.waits = []

    def submit_reference(self, req, *, requester=None):
        self.submits.append({"req": dict(req), "requester": requester})
        return self.statuses.pop(0)

    def wait_attempt(self, req):
        self.waits.append(dict(req))
        return self.statuses.pop(0)


REQUIRED = {"reference_id": "baseline-solver", "required": True}


def test_a_task_with_no_required_reference_submits_nothing():
    broker = Broker({"reference_id": "baseline-solver", "required": False}, [])
    journal = Journal()
    assert reference_evaluated(broker, journal, timeout_s=10) is None
    assert broker.submits == [] and journal.rows == []


def test_a_task_with_no_baseline_at_all_submits_nothing():
    broker = Broker(None, [])
    journal = Journal()
    assert reference_evaluated(broker, journal, timeout_s=10) is None
    assert broker.submits == []


def test_an_already_completed_reference_is_left_alone():
    """submit_reference returns the existing attempt, so nothing is re-spent."""
    broker = Broker(REQUIRED, [{"attempt_id": "ref-1", "status": "completed"}])
    journal = Journal()
    status = reference_evaluated(broker, journal, timeout_s=10)
    assert status["status"] == "completed"
    assert broker.waits == [], "a completed reference was waited on anyway"
    assert journal.rows[-1]["event"] == "loop_reference_evaluation"
    assert journal.rows[-1]["ok"] is True


def test_a_pending_reference_is_waited_for_until_it_completes():
    broker = Broker(REQUIRED, [
        {"attempt_id": "ref-1", "status": "queued"},
        {"attempt_id": "ref-1", "status": "running"},
        {"attempt_id": "ref-1", "status": "completed"},
    ])
    journal = Journal()
    status = reference_evaluated(broker, journal, timeout_s=10)
    assert status["status"] == "completed"
    assert [row["attempt_id"] for row in broker.waits] == ["ref-1", "ref-1"]
    assert broker.submits[0]["req"] == {"reference_id": "baseline-solver"}


def test_the_reference_is_requested_as_the_host_not_the_agent():
    """The framework owns this submission; an Agent requester would be a lie."""
    from multivac_rsi.compute.lease import Requester

    broker = Broker(REQUIRED, [{"attempt_id": "ref-1", "status": "completed"}])
    reference_evaluated(broker, Journal(), timeout_s=10)
    assert broker.submits[0]["requester"] is Requester.HOST


@pytest.mark.parametrize("ended", ["failed", "cancelled"])
def test_a_reference_that_ends_badly_stops_the_lap(ended):
    broker = Broker(REQUIRED, [{"attempt_id": "ref-1", "status": ended}])
    journal = Journal()
    with pytest.raises(StopLap, match="must complete before a candidate"):
        reference_evaluated(broker, journal, timeout_s=10)
    # Journaled before raising, so the run's record says what happened.
    assert journal.rows[-1]["status"] == ended
    assert journal.rows[-1]["ok"] is False


def test_the_deadline_is_named_when_it_expires():
    """A slow reference must not look like a broken one."""
    broker = Broker(REQUIRED, [{"attempt_id": "ref-1", "status": "queued"}])
    with pytest.raises(StopLap, match="loop.reference_timeout_s"):
        reference_evaluated(broker, Journal(), timeout_s=0)


def test_a_reference_with_no_attempt_to_wait_on_is_refused():
    broker = Broker(REQUIRED, [{"status": "queued"}])
    with pytest.raises(StopLap, match="no attempt to wait on"):
        reference_evaluated(broker, Journal(), timeout_s=10)


def test_the_timeout_is_configuration_with_a_default(tmp_path, monkeypatch):
    """A deadline shorter than the measurement turns slow into stopped, so a
    task states its own; an hour is the default, not a cap."""
    from test_loop_host import launch_config

    noop = {"name": "noop", "plugin": "noop = package:ops.py:noop"}
    # setup_config creates <root>/package without parents, so each root exists first.
    for name in ("stated", "unstated"):
        (tmp_path / name).mkdir()
    stated = launch_config(tmp_path / "stated", monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "reference_timeout_s": 7200,
        "positions": {"change": [dict(noop)]}}})
    assert stated.loop_reference_timeout_s() == 7200.0
    # It is the loop's configuration, not part of its structure.
    assert "reference_timeout_s" not in stated.loop_structure().to_dict()

    unstated = launch_config(tmp_path / "unstated", monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": {"change": [dict(noop)]}}})
    assert unstated.loop_reference_timeout_s() == 3600.0


def test_the_gate_wait_has_its_own_key_and_falls_back_to_the_references(tmp_path, monkeypatch):
    """One key named for the reference bounded every gate evaluation too.

    A gate that overran it stopped the lap, and a stopped lap ends the loop, so
    a task whose candidates take longer to score than its single reference
    measurement had no way to say so: raising the bound to fit the gate also
    bought a broken reference that much silence. The gate's wait is
    ``loop.gate_timeout_s``, and a loop that does not declare one gets exactly
    what every run so far got -- the reference's number.
    """
    from test_loop_host import launch_config

    noop = {"name": "noop", "plugin": "noop = package:ops.py:noop"}
    # setup_config creates <root>/package without parents, so each root exists first.
    for name in ("undeclared", "declared"):
        (tmp_path / name).mkdir()
    config = launch_config(tmp_path / "undeclared", monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "reference_timeout_s": 7200,
        "positions": {"change": [dict(noop)]}}})
    assert config.loop_gate_timeout_s() == 7200.0, "undeclared: the reference's number"

    declared = launch_config(tmp_path / "declared", monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "reference_timeout_s": 7200, "gate_timeout_s": 900,
        "positions": {"change": [dict(noop)]}}})
    assert declared.loop_gate_timeout_s() == 900.0
    assert declared.loop_reference_timeout_s() == 7200.0, "the two are separate numbers now"
    # It is the loop's configuration, not part of its structure.
    assert "gate_timeout_s" not in declared.loop_structure().to_dict()


def test_the_gate_names_its_own_deadline_rather_than_the_references():
    """The expiry message sent a reader to the key that did not set it."""
    broker = Broker(REQUIRED, [{"attempt_id": "att-1", "status": "queued"}])
    with pytest.raises(StopLap, match=r"loop\.gate_timeout_s"):
        candidate_evaluated(broker, Journal(), {"attempt_id": "att-1"},
                            step_id="round/1/experiment/0", timeout_s=0)


def test_the_run_record_says_what_bounded_each_wait(tmp_path, monkeypatch):
    """Which number bounded the gate was not written down anywhere.

    ``--check`` is where this belongs as well, and that line is in
    ``RunConfig.check`` -- another batch's file. The loop's own record is this
    batch's, and it now carries both resolved waits and which key the gate's
    came from.
    """
    from multivac_rsi.run_config import run_from_config
    from test_loop_host import launch_config

    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "reference_timeout_s": 7200,
        "positions": {"change": [{"name": "mutate",
                                  "plugin": "mutate = package:ops.py:mutate",
                                  "outputs": ["candidate"]}]}}})
    assert run_from_config(config)["ok"] is True
    rows = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    started = [row for row in rows if row["event"] == "loop_started"]
    assert len(started) == 1
    assert started[0]["reference_timeout_s"] == 7200.0
    assert started[0]["gate_timeout_s"] == 7200.0
    assert started[0]["gate_timeout_from"] == "loop.reference_timeout_s"


def test_check_says_what_each_wait_took_and_what_is_declared_but_not_run(
        tmp_path, monkeypatch, capsys):
    """``--check`` is where a run owner reads both, before anything is leased.

    The gate's wait was the reference's number under the reference's name, and
    nothing said so; two evaluator products are declared by the levels this
    build ships and performed by nothing, and nothing said that either. Neither
    is an error, so both are printed rather than refused.
    """
    from test_loop_host import launch_config

    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "reference_timeout_s": 7200, "gate_timeout_s": 900,
        "positions": {"change": [{"name": "mutate",
                                  "plugin": "mutate = package:ops.py:mutate",
                                  "outputs": ["candidate"]}]}}})
    config.check()
    printed = [json.loads(line) for line in capsys.readouterr().err.splitlines()
               if line.startswith("{")]

    waits = [row for row in printed if row.get("note") == "loop_waits"]
    assert len(waits) == 1, printed
    assert waits[0]["reference_timeout_s"] == 7200.0
    assert waits[0]["gate_timeout_s"] == 900.0
    assert waits[0]["gate_timeout_from"] == "loop.gate_timeout_s"

    not_run = [row for row in printed if row.get("warning") == "evaluation_product_not_executed"]
    assert {(row["level"], row["product"]) for row in not_run} == {
        ("gate", "refuse_cross_mode"), ("sealed", "overlap_screen"),
        ("sealed", "refuse_cross_mode")}
    assert all(row["executed"] is False and row["reason"] for row in not_run)


def test_a_run_that_declares_the_gate_wait_hands_it_to_the_gate(tmp_path, monkeypatch):
    """Declared in the configuration, in a real run, at the real call site.

    The unit answer is not the claim: what matters is that the number a loop
    declares is the number the framework-owned evaluation is given, and that a
    reader of the run can tell which key it came from.
    """
    from multivac_rsi import loop_host
    from multivac_rsi.run_config import run_from_config
    from test_loop_host import launch_config

    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "reference_timeout_s": 7200, "gate_timeout_s": 900,
        "positions": {"change": [{"name": "mutate",
                                  "plugin": "mutate = package:ops.py:mutate",
                                  "outputs": ["candidate"]}]}}})
    waits = []
    waited = loop_host.candidate_evaluated

    def watch(broker, journal, submission, *, step_id, timeout_s):
        waits.append(timeout_s)
        return waited(broker, journal, submission, step_id=step_id, timeout_s=timeout_s)

    monkeypatch.setattr(loop_host, "candidate_evaluated", watch)
    assert run_from_config(config)["ok"] is True
    assert waits == [900.0], "the gate waited on %s" % waits

    rows = [json.loads(line) for line in (config.run_dir / "monitor_trajectory.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    started = [row for row in rows if row["event"] == "loop_started"]
    assert started[0]["gate_timeout_s"] == 900.0
    assert started[0]["reference_timeout_s"] == 7200.0
    assert started[0]["gate_timeout_from"] == "loop.gate_timeout_s"


@pytest.mark.parametrize("bad", [0, -1, True, "900"])
def test_a_bad_gate_timeout_is_refused_when_the_config_loads(tmp_path, monkeypatch, bad):
    from test_loop_host import launch_config

    with pytest.raises(ValueError, match="loop.gate_timeout_s"):
        launch_config(tmp_path, monkeypatch, {"loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "gate_timeout_s": bad,
            "positions": {"change": [{"name": "noop",
                                      "plugin": "noop = package:ops.py:noop"}]}}})


@pytest.mark.parametrize("bad", [0, -1, True, "7200"])
def test_a_bad_timeout_is_refused_when_the_config_loads(tmp_path, monkeypatch, bad):
    from test_loop_host import launch_config

    with pytest.raises(ValueError, match="loop.reference_timeout_s"):
        launch_config(tmp_path, monkeypatch, {"loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "reference_timeout_s": bad,
            "positions": {"change": [{"name": "noop",
                                      "plugin": "noop = package:ops.py:noop"}]}}})
