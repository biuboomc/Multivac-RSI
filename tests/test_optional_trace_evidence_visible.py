"""An attempted native trace that retained nothing has to be visible under ``optional``.

``agent.evidence.native_trace`` has three values. The export is attempted
whenever the setting is not ``disabled``, but only ``required`` turned a
missing retained trace into a failed run, so under ``optional`` a silent
failure to keep the Agent's own trajectory was not reported anywhere a reader
would find it: the run completed, ``report.json`` held a private receipt, and
``result.json`` said nothing at all. This is the same shape as the retention
of *evaluated session* traces, which was attempted, unverified and silently
empty in every real run until it was fixed.

aisle-color4targets-smoke-20261118a and aisle-color001-gen5cont-20261118a both
ran on ``optional``, and one of them claims the Agent fitted a model to
measurements from its own earlier attempts -- a claim whose only possible
evidence is that trajectory.

These tests hold the three policies apart: ``optional`` reports and continues,
``required`` still fails the run, ``disabled`` says nothing at all.
"""

import json

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, finish_session
from multivac_rsi.run_result import derive_result
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec


class Journal:
    """Only what ``finish_session`` uses of a trajectory journal."""

    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append({"event": event, **fields})

    def of(self, event):
        return [row for row in self.rows if row["event"] == event]


#: What the Host writes beside a session whose worker exported nothing it could
#: verify (``trace_retention.retain_worker_native_trace``'s failure receipt).
LOST = {"ok": False, "retained": False, "mode": "optional", "engine": "dsh",
        "session_id": "run-agent", "error_type": "TraceEvidenceError",
        "reason": "native trace retrieval or verification failed"}


def _spec(native_trace):
    return AgentProcessSpec(
        harness="dsh", python="python", timeout_s=60, session_id="run-agent",
        evidence=AgentEvidenceSpec(native_trace=native_trace, native_checkpoint="disabled"),
        driver=AgentDriverSpec(kind="local_serve", base_url="http://model.internal:8000/v1",
                              model="controller", api_key_env="SELECTED_KEY", timeout_s=60))


def _finish(tmp_path, native_trace, trace):
    """One ended session, the way every transport ends one."""
    evidence = tmp_path / "agent_process"
    evidence.mkdir()
    journal = Journal()
    report = finish_session(journal, evidence, _spec(native_trace),
                            {"ok": True, "stop": "agent", "session_id": "run-agent"}, trace=trace)
    return journal, report, evidence


def _run_dir(tmp_path, native_evidence, name="run-id"):
    """A run directory holding one ended Agent session and a monitor verdict."""
    run = tmp_path / name
    (run / "control").mkdir(parents=True)
    (run / "control" / "monitor_result.json").write_text(json.dumps({"ok": True, "stop": "selected"}))
    (run / "agent_process").mkdir()
    report = {"ok": True, "stop": "agent", "session_id": "run-agent", "harness": "dsh"}
    if native_evidence is not None:
        report["native_evidence"] = dict(native_evidence)
    (run / "agent_process" / "report.json").write_text(json.dumps(report))
    return run


# ---- optional: reported, and still not fatal --------------------------------
def test_an_optional_trace_that_retained_nothing_is_journalled_without_failing_the_run(tmp_path):
    journal, report, evidence = _finish(tmp_path, "optional", LOST)
    assert report["ok"] is True and report["stop"] == "agent"
    row = journal.of("native_trace_retained")[-1]
    assert row["ok"] is False
    # Which policy the session ran under, so an operator reading the trajectory
    # knows the run was allowed to continue rather than that it ignored a failure.
    assert row["mode"] == "optional"
    # Why, as the type: the message stays in the Host-side record.
    assert row["error_type"] == "TraceEvidenceError"
    assert row["reason"] == LOST["reason"]
    recorded = json.loads((evidence / "report.json").read_text())
    assert recorded["native_evidence"]["retained"] is False
    assert recorded["native_evidence"]["mode"] == "optional"


def test_a_session_with_no_retention_receipt_at_all_still_names_its_policy(tmp_path):
    """Nothing was written beside the session -- not even a failure receipt."""
    journal, report, evidence = _finish(tmp_path, "optional", None)
    row = journal.of("native_trace_retained")[-1]
    assert row["ok"] is False and row["mode"] == "optional"
    recorded = json.loads((evidence / "report.json").read_text())
    assert recorded["native_evidence"] == {"mode": "optional", "ok": False, "retained": False,
                                           "reason": "no native trace retention receipt was written"}


def test_a_reader_of_result_json_alone_can_tell_the_trajectory_is_missing(tmp_path):
    result = derive_result(_run_dir(tmp_path, LOST))
    trace = result["evidence"]["native_trace"]
    assert trace["retained"] is False
    assert trace["sessions_missing_trace"] == ["agent_process"]
    [session] = trace["sessions"]
    assert session["mode"] == "optional" and session["from_snapshot"] is False
    assert session["session_id"] == "run-agent" and session["engine"] == "dsh"
    assert session["error_type"] == "TraceEvidenceError"
    assert session["archive_sha256"] is None
    assert "agent_process/report.json" in result["sources"]


def test_a_retained_trajectory_reads_as_present(tmp_path):
    """Evidence-present and evidence-absent have to be two readable answers."""
    kept = {"ok": True, "retained": True, "mode": "optional", "engine": "dsh",
            "session_id": "run-agent", "archive_sha256": "a" * 64, "native_records": 41}
    trace = derive_result(_run_dir(tmp_path, kept))["evidence"]["native_trace"]
    assert trace["retained"] is True and trace["sessions_missing_trace"] == []
    [session] = trace["sessions"]
    assert session["archive_sha256"] == "a" * 64 and session["native_records"] == 41
    assert "error_type" not in session


def test_a_mid_session_snapshot_counts_and_says_it_is_only_a_prefix(tmp_path):
    """The one case where ``retained: false`` is still evidence."""
    saved = {**LOST, "snapshot": {"is_prefix_of_session": True, "archive_sha256": "f" * 64,
                                  "pulled_at": 1700.5}}
    trace = derive_result(_run_dir(tmp_path, saved))["evidence"]["native_trace"]
    [session] = trace["sessions"]
    assert trace["retained"] is True and session["from_snapshot"] is True
    assert session["snapshot_is_prefix_of_session"] is True
    assert session["archive_sha256"] == "f" * 64


# ---- required: unchanged ----------------------------------------------------
def test_required_still_fails_the_run(tmp_path):
    journal, report, _ = _finish(tmp_path, "required", {**LOST, "mode": "required"})
    assert report["ok"] is False and report["stop"] == "evidence_capture_error"
    assert report["agent_stop"] == "agent"
    row = journal.of("native_trace_retained")[-1]
    assert row["ok"] is False and row["mode"] == "required"


# ---- disabled: silent -------------------------------------------------------
def test_disabled_writes_neither_a_journal_row_nor_a_result_field(tmp_path):
    journal, report, evidence = _finish(tmp_path, "disabled", None)
    assert journal.of("native_trace_retained") == []
    assert "native_evidence" not in report
    assert "native_evidence" not in json.loads((evidence / "report.json").read_text())
    # And a run whose session kept no trajectory on purpose keeps the result
    # shape it had: no evidence field to read as a failure.
    assert "evidence" not in derive_result(_run_dir(tmp_path, None))


# ---- the default ------------------------------------------------------------
def _agent_config(harness, **evidence):
    config = {"harness": harness, "session_id": "agent",
              "driver": {"kind": "local_serve", "base_url": "http://model.internal:8000/v1",
                         "model": "controller", "api_key_env": "SELECTED_KEY"}}
    if evidence:
        config["evidence"] = dict(evidence)
    return config


def test_an_unstated_policy_follows_the_engine_capability_declaration():
    """The default is the declaration, not a blanket value.

    A platform whose product is evidence should not finish a run quietly
    without the Agent's own trajectory when the engine could have exported
    one. But ``required`` on an engine that declares no export is refused
    before the research session starts (``multivac_rsi.runner.main``), so a blanket
    ``required`` default would refuse to run such an engine at all. The
    unstated default therefore follows ``native_trace_export``.
    """
    from multivac_rsi.harness_engine import exports_native_trace

    assert exports_native_trace("dsh") is True
    assert AgentProcessSpec.from_mapping(_agent_config("dsh")).evidence.native_trace == "required"
    assert exports_native_trace("double") is False
    assert AgentProcessSpec.from_mapping(_agent_config("double")).evidence.native_trace == "optional"
    # A name no engine is registered under cannot export either.
    assert exports_native_trace("no-such-engine") is False


def test_every_shipped_engine_declares_the_trace_export_so_every_one_gets_required():
    """What the capability-following default actually resolves to today.

    ``native_checkpoint_export`` genuinely differs by engine -- only DSH
    declares one -- and the trace was expected to differ the same way. It does
    not: all five shipped engines export a native trace, so none of them is a
    reason to keep a weaker default.
    """
    from multivac_rsi.harness_engine import BUILTIN_ENGINES, exports_native_trace

    assert set(BUILTIN_ENGINES) == {"dsh", "codex", "opencode", "pi", "claude-code"}
    assert all(exports_native_trace(name) for name in BUILTIN_ENGINES)


@pytest.mark.parametrize("stated", ["disabled", "optional", "required"])
def test_a_stated_policy_is_never_overridden_by_the_capability(stated):
    spec = AgentProcessSpec.from_mapping(_agent_config("dsh", native_trace=stated, max_bytes=1024))
    assert spec.evidence.native_trace == stated and spec.evidence.max_bytes == 1024


def test_the_dataclass_default_stays_the_neutral_value():
    """``AgentEvidenceSpec()`` is also built in code with no engine in hand.

    The policy of a configured run is resolved where the engine is known
    (``AgentProcessSpec.from_mapping``). A spec constructed without one keeps
    ``optional``: it attempts the export and now reports what it got, rather
    than failing a session whose caller never asked about a trajectory.
    """
    assert AgentEvidenceSpec().native_trace == "optional"


# ---- every session the result covers ----------------------------------------
def test_a_resumed_runs_episodes_are_reported_beside_the_runs_own_session(tmp_path):
    """A run that was recreated from a checkpoint has one session per episode.

    Each episode writes its own ``agent_process/report.json`` under
    ``control/resumes/`` (``multivac_rsi.run_resume``), and a trajectory lost in one
    of them is a trajectory lost: the run is only as evidenced as its weakest
    session.
    """
    kept = {"ok": True, "retained": True, "mode": "optional", "engine": "dsh",
            "session_id": "run-agent", "archive_sha256": "a" * 64, "native_records": 41}
    run = _run_dir(tmp_path, kept)
    episode = run / "control" / "resumes" / ("b" * 64) / "retry-0001" / "agent_process"
    episode.mkdir(parents=True)
    (episode / "report.json").write_text(json.dumps(
        {"ok": True, "stop": "agent", "session_id": "run-agent-2", "harness": "dsh",
         "native_evidence": LOST}))
    trace = derive_result(run)["evidence"]["native_trace"]
    assert [item["session"] for item in trace["sessions"]] == [
        "agent_process", "control/resumes/%s/retry-0001/agent_process" % ("b" * 64)]
    assert trace["retained"] is False
    assert trace["sessions_missing_trace"] == [
        "control/resumes/%s/retry-0001/agent_process" % ("b" * 64)]


def test_a_layer_stack_reports_the_session_of_every_layer(tmp_path):
    """The result of a stack is the L0 candidate, but the Agents are at every layer.

    An upper layer that changed the algorithm below it did so in its own
    session, so a reader asking how the strategy was reached needs that
    layers trajectory and not only L0s.
    """
    kept = {"ok": True, "retained": True, "mode": "required", "engine": "dsh",
            "session_id": "top", "archive_sha256": "a" * 64, "native_records": 7}
    top = _run_dir(tmp_path, kept, name="stack")
    (top / "control" / "layer").mkdir()
    lower = top / "children" / "l0"
    lower.mkdir(parents=True)
    (lower / "child.json").write_text(json.dumps(
        {"purpose": "layer", "started_at": 1.0, "schema_version": "multivac_rsi.child_run.v1"}))
    _run_dir(lower, LOST, name="run")
    trace = derive_result(top)["evidence"]["native_trace"]
    assert [item["session"] for item in trace["sessions"]] == [
        "agent_process", "children/l0/run/agent_process"]
    assert [item["mode"] for item in trace["sessions"]] == ["required", "optional"]
    assert trace["retained"] is False
    assert trace["sessions_missing_trace"] == ["children/l0/run/agent_process"]
