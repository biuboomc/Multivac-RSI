"""Every abort ends legibly, not only an infrastructure one.

v02cpu-d3-rsihub-tasr26-20261115a died in 43 s: its configured loop's first
operation, ``rsihub.select``, raised ``PartEditRefused`` at
``part_edit.declaration_of`` because the run declared no improvement object.
``monitor_result.json`` then said ``stop: null`` with ``failure_stage:
configured_loop`` and no ``agent_session`` record -- the gap run 114c showed
for evaluator lease failures, which was closed for infrastructure aborts only
(tests/test_evaluation_infrastructure_failure.py). Now any abort ends with a
stop naming its stage, the error's type, and the session record or an explicit
``not_started``; the agent lease it held is still on the root ledger.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from multivac_rsi.loop_operations.part_edit import PartEditRefused


def _host(noted):
    return SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(
        append=lambda event, **fields: noted.append((event, fields))))


def _setup(completed=0):
    return SimpleNamespace(broker=SimpleNamespace(completed_attempt_count=lambda: completed))


# ------------------------------------------------------------- the ending


def test_an_abort_in_the_configured_loop_ends_with_its_stop_type_and_no_session():
    from multivac_rsi.run_config import _abort_ending
    noted = []
    report = _abort_ending(_host(noted), _setup(), None, error_type="PartEditRefused",
                           failure_stage="configured_loop")
    assert report["ok"] is False and report["stop"] == "configured_loop_error"
    assert report["abort"] == {"failure_stage": "configured_loop", "error_type": "PartEditRefused",
                               "session_started": False}
    # The loop runs before the Agent session, so the session never started.
    assert (report["agent_stop"], report["session_stop"]) == ("not_started", "not_started")
    assert report["completed_attempts"] == 0
    assert noted == [("run_aborted", {"stop": "configured_loop_error", "failure_stage": "configured_loop",
                                      "error_type": "PartEditRefused", "session_started": False,
                                      "agent_stop": "not_started"})]


def _stages_before_the_session():
    """Every failure stage that is not one of the three the session ran in.

    Enumerated from the producer -- ``agent_cpu.SESSION_FAILURE_STOPS`` is the
    whole universe of stages a worker session can fail in -- rather than
    listed here, because a hand-written list is exactly what went stale: this
    one named four stages while the producer had nine, so the stage added by
    5f28c896 was never asked what it says about the session.
    """
    from multivac_rsi.agent_cpu import SESSION_FAILURE_STOPS
    from multivac_rsi.run_config import _SESSION_STARTED_STAGES
    return sorted(set(SESSION_FAILURE_STOPS) - set(_SESSION_STARTED_STAGES))


@pytest.mark.parametrize("stage", _stages_before_the_session())
def test_every_stage_before_the_session_says_the_session_never_started(stage):
    from multivac_rsi.agent_cpu import SESSION_FAILURE_STOPS
    from multivac_rsi.run_config import _abort_ending
    report = _abort_ending(_host([]), _setup(), None, error_type="ValueError", failure_stage=stage)
    assert report["stop"] == SESSION_FAILURE_STOPS[stage] and report["abort"]["failure_stage"] == stage
    assert report["agent_stop"] == "not_started" and report["abort"]["session_started"] is False


def test_every_failure_stage_is_on_exactly_one_side_of_the_session():
    """The two sets _abort_ending reads must cover the producer exactly.

    A stage in neither falls to the last branch, whose own comment says it is
    for "no stage was named and no session report came back" -- so a named
    stage reported ``session_started: null``, which is less than the stage
    itself knows. ``finalize_staging`` was in neither for one commit.
    """
    from multivac_rsi.agent_cpu import SESSION_FAILURE_STOPS
    from multivac_rsi.run_config import _SESSION_NOT_STARTED_STAGES, _SESSION_STARTED_STAGES
    universe = set(SESSION_FAILURE_STOPS)
    assert set(_SESSION_STARTED_STAGES) & set(_SESSION_NOT_STARTED_STAGES) == set()
    assert set(_SESSION_STARTED_STAGES) | set(_SESSION_NOT_STARTED_STAGES) == universe


@pytest.mark.parametrize("stage, stop", [("session", "transport_error"),
                                         ("evidence", "evidence_retrieval_error"),
                                         ("release", "release_error")])
def test_an_abort_during_or_after_the_session_says_it_was_cut_off(stage, stop):
    from multivac_rsi.run_config import _abort_ending
    report = _abort_ending(_host([]), _setup(3), None, error_type="OSError", failure_stage=stage)
    assert report["stop"] == stop
    assert (report["agent_stop"], report["session_stop"]) == ("aborted", stop)
    assert report["abort"]["session_started"] is True and report["completed_attempts"] == 3


def test_an_abort_after_the_session_reported_keeps_how_the_session_ended():
    """The session returned and the controller's own work after it failed
    (the final protocol, say): the run stop names that, and the session's own
    stop survives as agent_stop rather than being reported as the run's."""
    from multivac_rsi.run_config import _abort_ending
    prior = {"ok": True, "stop": "selected", "completed_attempts": 5, "turns": 12}
    report = _abort_ending(_host([]), _setup(9), prior, error_type="TypeError", failure_stage=None)
    assert report["ok"] is False and report["stop"] == "post_session_error"
    assert report["abort"] == {"failure_stage": "after_session", "error_type": "TypeError",
                               "session_started": True}
    assert (report["agent_stop"], report["session_stop"]) == ("selected", "selected")
    # What the session reported is kept, not overwritten by the broker's count.
    assert report["completed_attempts"] == 5 and report["turns"] == 12


def test_an_abort_with_no_stage_and_no_report_says_unknown_rather_than_guessing():
    from multivac_rsi.run_config import _abort_ending
    report = _abort_ending(_host([]), _setup(), None, error_type="RuntimeError", failure_stage=None)
    assert report["stop"] == "unclassified_error"
    assert report["abort"] == {"failure_stage": None, "error_type": "RuntimeError", "session_started": None}
    assert (report["agent_stop"], report["session_stop"]) == ("unknown", "unknown")


def test_an_abort_before_there_is_a_host_never_started_a_session():
    from multivac_rsi.run_config import _abort_ending
    report = _abort_ending(None, None, None, error_type="ValueError", failure_stage=None)
    assert report["stop"] == "unclassified_error" and report["agent_stop"] == "not_started"
    assert "completed_attempts" not in report


def test_the_monitor_result_carries_the_stop_the_abort_and_the_session(tmp_path):
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    from multivac_rsi.run_config import _abort_ending
    report = _abort_ending(_host([]), _setup(), None, error_type="PartEditRefused",
                           failure_stage="configured_loop")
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
    assert result["ok"] is False and result["stop"] == "configured_loop_error"
    assert result["failure_stage"] == "configured_loop"
    assert result["abort"]["error_type"] == "PartEditRefused"
    assert result["agent_session"] == {"agent_stop": "not_started", "session_stop": "not_started",
                                       "completed_attempts": 0}


# ------------------------------------------------------- the agent lease


def test_the_agent_lease_held_through_a_configured_loop_abort_is_on_the_ledger(gpu_host, tmp_path):
    """The lease a worker session held when its loop aborted is released and
    accounted on the root ledger, like any other lease."""
    from fakes import TEST_RUNNER_IMAGE
    from multivac_rsi.agent_cpu import mark_failure_stage, run_agent_cpu_worker
    from multivac_rsi.budget import LedgerKind

    held = []

    def on_ready(compute, lease):
        held.append(str(lease))
        raise mark_failure_stage(PartEditRefused("this run declared no improvement object"),
                                 "configured_loop")
    with pytest.raises(PartEditRefused):
        run_agent_cpu_worker(gpu_host.host_compute(), harness="dsh", prompt="task", image=TEST_RUNNER_IMAGE,
                             evidence_dir=tmp_path / "evidence", on_ready=on_ready)
    rows = [entry for entry in gpu_host.ledger.of_kind(LedgerKind.LEASE) if entry.ref == held[0]]
    assert rows and all("state=RELEASED" in entry.note for entry in rows)


# ------------------------------------------------------- end to end


RSIHUB_LOOP = {
    "schema_version": "multivac_rsi.loop_structure.v1",
    "positions": {"observe": [{"name": "select", "plugin": "rsihub.select",
                               "outputs": ["parent"]}]},
}


def test_a_part_edit_refusal_in_the_configured_loop_ends_legibly(tmp_path, monkeypatch):
    """The shape of v02cpu-d3-rsihub-tasr26-20261115a through ``run_from_config``:
    a worker-transport run whose loop's first operation is ``rsihub.select``
    on a package that declares no improvement object."""
    from test_loop_host import total
    from test_run_config import setup_config, worker_settings
    from multivac_rsi.run_config import RunConfig, run_from_config
    from multivac_rsi.run_facts import verdict

    path, raw = setup_config(tmp_path)
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    loop = json.loads(json.dumps(RSIHUB_LOOP))
    loop["positions"] = total(loop["positions"])
    raw.update(loop=loop)
    path.write_text(json.dumps(raw), encoding="utf-8")
    from importlib import metadata as _meta
    _real_eps = _meta.entry_points()
    _loop_eps = list(_real_eps.select(group="multivac_rsi.loop_operations"))
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.loop_operations": _loop_eps},
    )
    config = RunConfig.load(path)
    started = []

    def launch(host, spec, worker, *, stage_dir, on_ready, finalize_context=None):
        on_ready(host.host_compute(), "lease-loop")
        started.append(True)  # the Agent session would start here
        return {"ok": True, "stop": "agent"}
    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", launch)

    with pytest.raises(PartEditRefused, match="declared no improvement object"):
        run_from_config(config)
    assert started == []
    failure = json.loads((config.run_dir / "control/runtime_failure.json").read_text())
    assert failure["error_type"] == "PartEditRefused"
    assert failure["failure_stage"] == "configured_loop"
    assert failure["stop"] == "configured_loop_error"
    assert failure["abort"] == {"failure_stage": "configured_loop", "error_type": "PartEditRefused",
                                "session_started": False,
                                # The refusal's own text, which platform code wrote (multivac_rsi.failure_text).
                                "error": "this run declared no improvement object, so there is no part to "
                                         "read or change; declare one in the run's improvement objects",
                                "error_raised_in": "multivac_rsi.loop_operations.part_edit"}
    # rsihub.select lives in plugin multivac_rsi_algo_rsihub, so _platform_module filters to platform frames:
    assert [frame["function"] for frame in failure["failure_frames"]][-2:] == ["_perform_single", "declaration_of"]
    result = json.loads((config.run_dir / "control/monitor_result.json").read_text())
    assert result["ok"] is False and result["stop"] == "configured_loop_error"
    assert result["failure_stage"] == "configured_loop"
    assert result["abort"]["error_type"] == "PartEditRefused"
    assert result["agent_session"] == {"agent_stop": "not_started", "session_stop": "not_started",
                                       "completed_attempts": 0}
    # What a console shows: a named stop, not "stop -".
    shown = verdict(config.run_dir)
    assert shown["ok"] is False and shown["stop"] == "configured_loop_error"
    assert "PartEditRefused" in shown["reason"]
    events = [json.loads(line) for line in
              (config.run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event.get("event") == "run_aborted" or event.get("kind") == "run_aborted" for event in events)
