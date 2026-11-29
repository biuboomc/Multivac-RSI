"""What came of a recorded event: done, failed, nothing yet, waiting, stopped or skipped.

A trajectory event (``monitor_trajectory.jsonl``) and a gate audit line (``gate_audit.jsonl``) carry a bool
``ok``. Readers took ``ok: false`` as a failure, and so read as failures things that were not: a question
asked before there was an answer ("no eval result in this session"), optional evidence that was never
produced because the session never started, a run an operator stopped. :func:`classify` says which it was,
once, when the event is written; it is stored beside ``ok`` as ``outcome`` (``ok`` stays as it was, for the
readers that depend on it). Readers show the stored ``outcome`` and never classify again: a value made up
while reading would not be what the writer knew.

This is not :mod:`multivac_rsi.outcome_classes`, which classes the items of one evaluation.

The six values and the boundary between ``failed`` and ``skipped`` are documented in docs/ACTIVITY.md; the
words a view shows for them are :data:`WORDS`, and only there.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

OK, FAILED, NONE, WAITING, STOPPED, SKIPPED = "ok", "failed", "none", "waiting", "stopped", "skipped"
VALUES = (OK, FAILED, NONE, WAITING, STOPPED, SKIPPED)

#: The words a view shows; web and terminal both take them from here (through the row's ``outcome_word``).
WORDS = {OK: "done", FAILED: "failed", NONE: "not yet", WAITING: "waiting", SKIPPED: "not kept (optional)"}
STOPPED_BY_OPERATOR, STOPPED_AT_LIMIT = "stopped (operator)", "stopped (limit)"
#: A refusal by the gate of an operation that is the Host's: an outcome of ``failed`` the gate itself chose.
REFUSED_WORD = "refused"
#: An event written before ``outcome`` existed, with ``ok: false``: shown as this, with its own error text,
#: never as a failure -- what it was is not on record.
UNCLASSIFIED_WORD = "unclassified (old record)"

#: The answer to a question asked before there is anything to answer (the eval broker's ``last_result``).
NO_EVAL_RESULT = "no eval result in this session"
#: Why a retention event says a piece of evidence is not there because it was never produced: no receipt
#: was written, so no session wrote one (``agent_process``).
NEVER_PRODUCED = ("no native trace retention receipt was written",
                  "no native checkpoint retention receipt was written")
#: The events that say whether a piece of the session's evidence was kept.
RETENTION_EVENTS = ("native_trace_retained", "native_checkpoint_retained")
#: Gate error codes that say a part of the platform is not configured for this run: nothing to answer.
NOT_CONFIGURED_CODES = ("not_configured",)
#: Events that use ``ok`` as a flag on a notice, not as a result: they have no outcome.
#: ``agent_iteration_budget`` says ``ok: false`` when the run narrowed the package's declared budget.
NOTICE_EVENTS = ("agent_iteration_budget",)
#: Statuses a result reports for something still under way.
UNDER_WAY = ("pending", "queued", "running", "starting")

#: How each way a session can end is classed when the session's end is recorded with ``ok: false``.
#: Every stop a producer writes must be here; tests/test_event_outcome.py enumerates them from the
#: producers (the runner, the session wrapper, the controller), not from this table.
#: ``operator_finish`` is the one of these that still reports a result: the
#: operator closed the research (``run_control.finish``) and the Agent did not
#: choose in its grace, so finalization hands over the gate's best scored
#: attempt and the final protocol measures it. It is classed with the stops
#: because a person ended the session, not a limit and not the Agent.
STOPS_BY_OPERATOR = ("controller_stop", "operator_stop", "controller_signal", "operator_finish")
#: ``plateau`` is the session's idle bound spent (``multivac_rsi.idle_boundary``): a limit the
#: platform applies, after which finalization hands over and measures the gate's best, as for
#: ``operator_finish``. Recorded ``ok: false`` because the Agent selected nothing; never a failure.
STOPS_AT_LIMIT = ("max_turns", "session_time", "wall_time", "budget_exhausted", "process_timeout", "plateau")
#: Endings of the session's own: recorded with ``ok: true``; a ``false`` beside one is unexplained, so failed.
STOPS_OF_ITS_OWN = ("selected", "agent", "attempts", "score", "loop_finished", "lower_finished")
STOPS_SKIPPED = ("not_applicable",)
#: The session, the driver, the harness, the evidence or the platform went wrong.
STOPS_FAILED = (
    # agent_cpu.SESSION_FAILURE_STOPS and the stop of an exception from an unknown stage
    "configuration_error", "provisioning_error", "task_setup_error", "configured_loop_error", "staging_error",
    # Staging the session that would have selected from a closed loop's laps:
    # the run failed, and the measurements it failed after are on disk.
    "finalize_staging_error",
    "transport_error", "evidence_retrieval_error", "release_error", "unclassified_error",
    # agent_process: the session wrapper, its startup and evidence stops
    "missing_session_report", "transport_lost", "evidence_capture_error", "checkpoint_capture_error",
    "harness_start_error", "evidence_capability_error", "checkpoint_capability_error",
    "evidence_configuration_error", "gate_transport_error", "export_configuration_error",
    # runner: the turn loop
    "progress_error", "selection_missing", "provider_refusal", "driver_usage_unresolved",
    "driver_service_unavailable", "driver_request_already_sent", "driver_upstream_failed", "turn_inactive",
    "turn_error", "continuation_missing", "continuation_invalid", "driver_unavailable",
    "harness_not_installed",
    # eval_broker.REFERENCE_FAILED_STOP: one reference failed the same way at the cap; the
    # evaluator went wrong, and finalization hands over through ``infrastructure_failure``
    "reference_failed_repeatedly",
)
STOP_OUTCOMES: dict[str, str] = {
    **{stop: STOPPED for stop in STOPS_BY_OPERATOR + STOPS_AT_LIMIT},
    **{stop: FAILED for stop in STOPS_OF_ITS_OWN + STOPS_FAILED},
    **{stop: SKIPPED for stop in STOPS_SKIPPED},
}


def stop_outcome(stop: str) -> str:
    """The outcome of a session that ended with ``stop`` and was recorded with ``ok: false``; a stop not in
    :data:`STOP_OUTCOMES` (which the test forbids) is a failure."""
    return STOP_OUTCOMES.get(stop, FAILED)


def stopped_word(stop: str | None) -> str:
    return STOPPED_BY_OPERATOR if stop in STOPS_BY_OPERATOR else STOPPED_AT_LIMIT


def classify(event: str, fields: Mapping[str, Any]) -> str | None:
    """The outcome of event ``event`` with ``fields`` as written, or None when it is not a result (no ``ok``).

    ``fields`` are the event's own: ``ok``, and where there are any ``error``, ``code``, ``status``,
    ``observation_timed_out``, ``timed_out``, ``stop_reason``, ``mode`` and ``reason``.
    """
    ok = fields.get("ok")
    if not isinstance(ok, bool) or event in NOTICE_EVENTS:
        return None
    if ok:
        status = str(fields.get("status") or "").lower()
        if fields.get("observation_timed_out") is True or fields.get("timed_out") is True or status in UNDER_WAY:
            return WAITING
        return OK
    stop = fields.get("stop_reason")
    if isinstance(stop, str) and stop:
        return stop_outcome(stop)
    if event in RETENTION_EVENTS:
        if fields.get("mode") == "optional" and fields.get("reason") in NEVER_PRODUCED:
            return SKIPPED
        return FAILED
    if str(fields.get("code") or "") in NOT_CONFIGURED_CODES:
        return NONE
    if str(fields.get("error") or "").startswith(NO_EVAL_RESULT):
        return NONE
    return FAILED


def word(row: Mapping[str, Any], *, refused: bool = False) -> str | None:
    """The word a view shows for what came of ``row`` (a trajectory event, an audit line or an activity row).

    ``row["outcome"]`` when it was written; for a row written before there was one, ``done`` for ``ok: true``
    and :data:`UNCLASSIFIED_WORD` for ``ok: false``. None when the row is not a result.
    """
    outcome = row.get("outcome")
    if outcome == FAILED and refused:
        return REFUSED_WORD
    if outcome == STOPPED:
        return stopped_word(row.get("stop_reason"))
    if outcome in WORDS:
        return WORDS[outcome]
    ok = row.get("ok")
    if ok is True:
        return WORDS[OK]
    if ok is False:
        return REFUSED_WORD if refused else UNCLASSIFIED_WORD
    return None


__all__ = ["FAILED", "NEVER_PRODUCED", "NONE", "NO_EVAL_RESULT", "OK", "REFUSED_WORD", "SKIPPED", "STOPPED",
           "STOP_OUTCOMES", "UNCLASSIFIED_WORD", "VALUES", "WAITING", "WORDS", "classify", "stop_outcome", "word"]
