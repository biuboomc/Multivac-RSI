"""Host-mediated eval session bound to one profile.

AgentGate calls this object; scoring is bound through the evaluation interface.
The agent never selects the profile and never sees gold.
"""

from __future__ import annotations

import copy
import hashlib
from collections import OrderedDict
import json
import math
import re
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import logging
from typing import Any, Callable, Mapping

from multivac_rsi import event_outcome
from multivac_rsi.artifacts import CANDIDATE_SNAPSHOT_EXCLUDES
from multivac_rsi.compute.lease import LeaseRejected, Requester
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.eval_contract import (
    EvalDataset,
    EvalProfile,
    load_eval_profile,
    score_exact,
)
from multivac_rsi.eval_levels import ProfilePurpose, ScoreGranularity, profile_purpose
from multivac_rsi.heval import (
    AGENT_VISIBLE_RESULT_FIELDS,
    require_host,
)
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import improvement_ok as _improvement_ok
from multivac_rsi.monitor import (
    MethodSubmission,
    Monitor,
    MonitorDecision,
    ReviewRequest,
    SubmitRecord,
    TrajectoryJournal,
    payload_digest,
    resolve_workroot_path,
)
from multivac_rsi import legacy_identifiers


class EvalBrokerError(LeaseRejected):
    """Policy failure on the agent eval ops."""


class EvaluationProjectionError(EvalBrokerError):
    """A receipt the contract accepted and this session could not project.

    The line it draws is operational, and it is drawn where retrying stops
    helping. ``validate_evaluation_receipt`` refusing says the *evaluator*
    produced something the receipt contract rejects, and a fresh evaluation may
    well produce a good one -- so that stays a ``failed`` attempt the Agent may
    request again. Raised from here, the receipt was already accepted: its
    metrics are measured, its fingerprint matches the frozen candidate, and what
    broke is this session's own projection of them into Agent feedback. A second
    evaluation of the same candidate recomputes the same receipt and this same
    raise, so the attempt is reported ``rejected`` and never offered for retry.

    Recorded because a run paid for the confusion: ``aisle-pka-smoke-20261117e``
    refused a reference whose receipt was on disk, told the Agent the reference
    *failed* and to request it again, and spent an hour and fifty minutes of
    deliberation plus a second evaluation on a fresh lease before anyone looked
    at the receipt.
    """


class EvaluationInfrastructureError(EvalBrokerError):
    """A Host-requested evaluation failed on evaluator infrastructure, not on the candidate.

    Raised where the Host itself waits on an evaluation (an unbilled probe, a
    synchronous gate submission) once the evaluator has used its fresh leases
    (``lease_ready_retries``). ``detail`` names the evaluation and the lease,
    job and node it failed on, with no backend text, so the run's ending can
    carry it (``stop: infrastructure_failure``).
    """

    def __init__(self, message: str, *, detail: Mapping[str, Any]):
        super().__init__(message, "runtime")
        self.infrastructure_failure = dict(detail)


def _infrastructure_failure(failure, **context) -> dict[str, Any] | None:
    """The run-report detail of an infrastructure ``EvaluationFailure``, or None."""
    from multivac_rsi.evaluation_backend import EvaluationFailure
    if not isinstance(failure, EvaluationFailure) or failure.kind != "infrastructure":
        return None
    return {"stage": "evaluation", "kind": failure.kind, "retryable": failure.retryable,
            **dict(failure.detail or {}), **context}


def _unmeasured_probe_row(path: str | None, digest: str, infrastructure: Mapping[str, Any], *,
                          attempted: bool) -> dict[str, Any]:
    """An unbilled probe's row for a candidate its evaluator infrastructure did not measure.

    No ``metrics``, so an algorithm that ranks probe rows ranks past it -- the
    shape a probe that ran and measured nothing already had. The outcome record
    is a whole one (``outcome_classes.read`` refuses a partial ``counts``), with
    the candidate as its one item, in ``error``. Only the evaluation handle
    names the failure here; the lease and its attempts stay in the Host's
    records (the call log and the evaluation's own ``backend_state.json``).
    """
    from multivac_rsi import outcome_classes
    handle = infrastructure.get("evaluation_handle")
    if attempted:
        reason = ("not measured: this candidate's evaluator leases did not become usable, "
                  "after their fresh leases (evaluation %s)" % handle)
    else:
        reason = ("not evaluated: evaluator infrastructure failed earlier in this call "
                  "(evaluation %s), so no lease was spent on this candidate" % handle)
    return {"path": path, "candidate_sha256": digest, "metrics": {}, "unmeasured": True,
            "attempted": attempted, "evaluation_handle": handle, "reason": reason,
            "outcomes": outcome_classes.summarize({"candidate": outcome_classes.ERROR})}


#: Consecutive failures of one reference with the same *deterministic* failure
#: (not retryable: refused before any lease, such as
#: ``driver_admission_refused``) after which ``retry_failed`` is refused and the
#: session ends (:data:`REFERENCE_FAILED_STOP`). pkasmoke08-20261129c's lower
#: Agent asked 595 times, once a minute for 14 h, for a reference refused that
#: way every time. fix-aa's bound (``loop_host.UNMEASURED_LAPS_CAP``) counts the
#: laps of a configured loop; a free Agent session has no laps, and a reference
#: evaluation is not a candidate lap, so nothing counted these. Every reference
#: retry passes here. A retryable failure never ends the session by count: it
#: is only spaced (:data:`REFERENCE_RETRY_SPACING_S`), and the session's own
#: clock bounds it.
REFERENCE_FAILURE_CAP = 5
#: The least time between retries of one reference failing the same way, after
#: the 1st, 2nd, 3rd, 4th failure, then the last value from there on. An
#: earlier ``retry_failed`` is refused with when it may come, and not counted.
REFERENCE_RETRY_SPACING_S = (60.0, 120.0, 240.0, 480.0, 900.0)
#: The session's stop, and the refusal's name, when that cap is reached. The
#: session's own loop ends on it (``runner.own_loop``) and finalization hands
#: over through the run's ``infrastructure_failure`` trigger.
REFERENCE_FAILED_STOP = "reference_failed_repeatedly"
#: The failure class of a reference that completed and measured no unit
#: (``_refuse_unmeasured_round``): the backend reports it ``completed``, so
#: the class is the broker's. Not retryable, so :data:`REFERENCE_FAILURE_CAP`
#: of them in a row end the session under :data:`REFERENCE_FAILED_STOP`.
REFERENCE_UNMEASURED_KEY = ("evaluation", False, "reference_unmeasured")


def _retry_reference_hint(reference_id: str, status: str) -> str:
    return (f"the {reference_id} reference evaluation {status}; request it again with retry_failed "
            f"(multivac-rsi eval submit-reference {reference_id} --retry-failed)")


def _rejected_reference_hint(reference_id: str) -> str:
    """What to say about a reference that ran, measured, and was not accepted.

    Deliberately not :func:`_retry_reference_hint`: the evaluation itself
    completed, so requesting it again evaluates the same frozen candidate to the
    same receipt and the same refusal, at the price of another evaluator lease.
    """
    return (f"the {reference_id} reference evaluation completed and the Host could not accept its "
            f"result; the finalization error is retained by Host (finalization_error.json beside "
            f"the receipt, and the run journal). Requesting the reference again cannot change it -- "
            f"this needs a run owner, not another evaluation")


def _new_attempt_id() -> str:
    return "att-" + uuid.uuid4().hex[:10]


def _designated_attempt_id(label: str, source_attempt_id: str, candidate_sha256: str) -> str:
    """The attempt id one final measurement of one designated candidate gets.

    Derived from what identifies the measurement rather than drawn at random,
    for a reason that only shows up on a resumed Host: the execution context
    carries the attempt id, the backend hashes the whole target into
    ``target_sha256``, and restoring a retained evaluation checks that hash. A
    random id would make every retained final evaluation unrestorable, so a
    resumed run would have to perform the sealed protocol a second time --
    which is the one measurement a run may not repeat.
    """
    blob = json.dumps([str(label), str(source_attempt_id), str(candidate_sha256)],
                      sort_keys=True).encode()
    return "fin-" + hashlib.sha256(blob).hexdigest()[:10]


def _same_measurement(designated: "DesignatedCandidate", kind: str) -> tuple[str, str, str]:
    """What makes two designated labels one final measurement.

    The bytes the evaluator fingerprints and their kind -- and, for a
    handed-off artifact, the provenance its evaluator re-authorizes, because
    that travels in the execution context only for a non-reference label. The
    label, purpose and reference id are names for the candidate, not inputs
    that change what is measured.
    """
    provenance = {} if designated.reference_id is not None else thaw_json(designated.provenance or {})
    # A repeat index is an input: repeat 2 of one candidate is a second
    # measurement of it, which is the whole point of asking for repeats. Two
    # *labels* at the same index still collapse to one measurement as before.
    return (designated.candidate_sha256, kind, json.dumps(provenance, sort_keys=True, default=str),
            designated.repeat)


#: The feedback modes a session will project. ``per_task`` is
#: :attr:`~multivac_rsi.eval_levels.ScoreGranularity.PER_TASK` under the name a task
#: package already writes in ``EvaluationTarget.feedback``, so the granularity
#: axis and the task declaration are one word and not two.
FEEDBACK_MODES: frozenset[str] = frozenset(
    {"aggregate", ScoreGranularity.PER_TASK.value, "none"})

#: What one per-task row may report. Each instance gets **its own figure** and
#: the record that figure is measured against -- the ``measured_value`` /
#: ``record_value`` pair the solver-checker plugin already reports for a
#: one-instance split, for the reason recorded there: a relative score reads as
#: a ceiling once it reaches zero, which is where several open-problem runs
#: stopped. Per-task feedback is that same disclosure at every instance, so the
#: row keys are deliberately the same two names.
PER_TASK_ROW_FIELDS: frozenset[str] = frozenset(
    {
        "measured_value",
        "record_value",
        "reference_value",
        "best_seen_value",
        "top10_mean",
        "top100_mean",
        "p95",
        "vs_designated",
        "first_diff_bucket",
        "feasible",
        "note",
        "seconds",
    }
)

#: Row keys that would be a relative score wearing a per-instance name. These
#: are refused rather than dropped: an evaluator that projects one has
#: misunderstood the channel, and silently discarding it would leave the row
#: looking complete.
_RELATIVE_ROW_FIELDS: frozenset[str] = frozenset(
    {"score", "ratio", "gap", "gaps", "relative_gap", "primal_gap", "delta",
     "improvement", "normalised_score", "normalized_score", "percent_of_best",
     "regret"})

_PER_TASK_NUMBERS: tuple[str, ...] = (
    "measured_value",
    "record_value",
    "reference_value",
    "best_seen_value",
    "top10_mean",
    "top100_mean",
    "p95",
    "seconds",
)
_PER_TASK_DISCLOSED_NUMBERS: tuple[str, ...] = (
    "measured_value",
    "reference_value",
    "best_seen_value",
    "top10_mean",
    "top100_mean",
    "p95",
)
_PER_TASK_VS_DESIGNATED: frozenset[str] = frozenset({"better", "tied", "worse"})
_PER_TASK_FIRST_DIFF_BUCKETS: frozenset[str] = frozenset({"head", "mid", "tail", "equal"})
_PER_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
#: A note is the checker's own word for what happened ("checked", "timeout",
#: "infeasible"), not a channel for prose.
_PER_TASK_NOTE_MAX = 128


def per_task_rows(raw: Any, *, source: str = "evaluator",
                  measured_values_disclosed: bool = True) -> dict[str, dict[str, Any]]:
    """Validate per-instance rows before they can become Agent feedback.

    The shape is checked here rather than in each evaluator because the rule it
    enforces is a platform rule and not an evaluator preference: **each
    instance reports its own number and never a relative score.** An evaluator
    that projects a ``score`` / ``gap`` / ``ratio`` per instance is refused by
    name, so the defect that was closed by making ``measured_value`` /
    ``record_value`` reportable cannot come back through this channel wearing a
    per-instance disguise.

    ``measured_values_disclosed`` is the one thing this rule cannot read off a
    row. ``measured_value`` is the per-instance form of the target's **scored**
    metric, so a target that marks that metric non-public withholds it per
    instance too: there the row's own figure is feasibility, and demanding a
    measured value would demand the very number the target declared private.
    The caller passes what the target declares
    (:meth:`EvalBroker._measured_values_disclosed`), and the demand is made
    exactly when the figure is disclosable -- in both directions, so a withheld
    metric cannot reappear per instance either.
    """
    if not isinstance(raw, Mapping) or not raw:
        raise EvalBrokerError(
            "per-task feedback is a non-empty object of instance rows", "policy")
    out: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        name = str(key)
        if not _PER_TASK_ID.fullmatch(name):
            raise EvalBrokerError(
                "per-task feedback is keyed by safe instance identifiers", "policy")
        if not isinstance(value, Mapping):
            raise EvalBrokerError(
                "per-task row for %r must be an object" % name, "policy")
        given = {str(field_name) for field_name in value}
        relative = sorted(given & _RELATIVE_ROW_FIELDS)
        if relative:
            raise EvalBrokerError(
                "per-task feedback reports each instance's own figure, never a relative "
                "score; %s projected %s for %r -- report the measured value and the record "
                "it is measured against instead" % (source, ", ".join(relative), name),
                "policy")
        unknown = sorted(given - PER_TASK_ROW_FIELDS)
        if unknown:
            raise EvalBrokerError(
                "per-task row for %r declares what nothing reads: %s; the row fields are %s"
                % (name, ", ".join(unknown), ", ".join(sorted(PER_TASK_ROW_FIELDS))),
                "policy")
        row: dict[str, Any] = {}
        for field_name in _PER_TASK_NUMBERS:
            if field_name not in value:
                continue
            number = value[field_name]
            if (isinstance(number, bool) or not isinstance(number, (int, float))
                    or not math.isfinite(number)):
                raise EvalBrokerError(
                    "per-task %s for %r must be a finite number" % (field_name, name),
                    "policy")
            row[field_name] = float(number)
        if "feasible" in value:
            if not isinstance(value["feasible"], bool):
                raise EvalBrokerError(
                    "per-task feasible for %r must be boolean" % name, "policy")
            row["feasible"] = bool(value["feasible"])
        if "vs_designated" in value:
            vs_des = value["vs_designated"]
            if not isinstance(vs_des, str) or vs_des not in _PER_TASK_VS_DESIGNATED:
                raise EvalBrokerError(
                    "per-task vs_designated for %r must be one of %s"
                    % (name, ", ".join(sorted(_PER_TASK_VS_DESIGNATED))), "policy")
            row["vs_designated"] = vs_des
        if "first_diff_bucket" in value:
            bucket = value["first_diff_bucket"]
            if not isinstance(bucket, str) or bucket not in _PER_TASK_FIRST_DIFF_BUCKETS:
                raise EvalBrokerError(
                    "per-task first_diff_bucket for %r must be one of %s"
                    % (name, ", ".join(sorted(_PER_TASK_FIRST_DIFF_BUCKETS))), "policy")
            row["first_diff_bucket"] = bucket
        if not measured_values_disclosed:
            disclosed = [f for f in _PER_TASK_DISCLOSED_NUMBERS if f in row]
            if disclosed:
                raise EvalBrokerError(
                    "the evaluation target declares its scored metric non-public, so a per-task "
                    "row may not carry %s; %s projected %s for %r -- report "
                    "feasibility and the checker's reason instead"
                    % (", ".join(disclosed), source, "one" if len(disclosed) == 1 else "them", name),
                    "policy")
        elif row.get("feasible") and "measured_value" not in row:
            raise EvalBrokerError(
                "per-task row for %r says the instance was solved and reports no measured "
                "value; its own figure is the point of the row" % name, "policy")
        if "note" in value:
            note = value["note"]
            if not isinstance(note, str) or len(note) > _PER_TASK_NOTE_MAX:
                raise EvalBrokerError(
                    "per-task note for %r must be a short string" % name, "policy")
            row["note"] = note
        if not row:
            raise EvalBrokerError(
                "per-task row for %r reports nothing" % name, "policy")
        out[name] = row
    return out












def _score_snapshot(projected: Mapping[str, Any]) -> dict[str, Any]:
    """Dataset aggregates only. Per-item maps and answer text stay out of the journal."""
    out: dict[str, Any] = {}
    for entry in projected.get("datasets") or ():
        if not isinstance(entry, Mapping):
            continue
        did = str(entry.get("id") or "")
        if not did:
            continue
        agg = entry.get("aggregate")
        if isinstance(agg, (int, float)) and not isinstance(agg, bool):
            out[did] = agg
        elif "ok" in entry:
            out[did] = bool(entry["ok"])
    return out




@dataclass(frozen=True)
class DesignatedCandidate:
    """A candidate another session already measured, named by what it recorded.

    This is the one thing ``submit_attempt`` could not express, and the reason
    a run's own final measurement went around the Broker for as long as it did.
    An ordinary submission names a path under the *Agent's* workspace
    (:func:`~multivac_rsi.monitor.resolve_workroot_path`); the candidate a final
    protocol measures is a frozen artifact in the *producing* session's
    Host-private run storage, and what makes it the right candidate is not
    where it sits but the identity that session recorded for it.

    Two identities, because two parties name a candidate and they do not always
    name it with the same function of the same bytes:

    ``recorded_sha256``
        :func:`~multivac_rsi.monitor.payload_digest` of the candidate as the
        producing session recorded it (``SubmitRecord.payload_sha256``, or a
        bound reference's digest). The final session recomputes it from the
        content it is handed and refuses a mismatch. This is the check that
        makes "the artifact finally evaluated is the one that passed the gate"
        a mechanism instead of a hope -- before it, ``configured.finalize``
        wrote a ``candidate_sha256`` into the receipt and nothing compared it,
        because the only comparison lived in this module and that path did not
        come through here.

    ``candidate_sha256``
        the identity the *configured evaluator* fingerprints. It goes into
        ``execution_context`` and :func:`validate_evaluation_receipt` compares
        it against the receipt's ``model_fingerprint``. For most plugins it is
        the same digest (``validate_solver_program`` returns ``payload_digest``
        outright, ``validate_source_patch`` the file's sha256);
        the GPQA harness plugin uses the ArtifactStore digest,
        which is a different function of the same bytes. Defaults to
        ``recorded_sha256``, so a task whose plugin agrees declares one digest.
    """

    label: str
    attempt_id: str
    kind: str
    source_path: Path
    recorded_sha256: str
    candidate_sha256: str = ""
    purpose: str = "selected"
    reference_id: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    #: Which measurement of this label this is, 1 for the only one. A protocol
    #: that measures a label ``k`` times (``final.repeats``) submits the same
    #: candidate once per index; each index is its own sealed measurement with
    #: its own receipt directory and attempt id, so none overwrites or adopts
    #: another. Everything about the candidate is unchanged between them.
    repeat: int = 1
    #: The receipt label of the measurement this one is compared against, for
    #: an evaluation whose metric pairs two arms item by item. The protocol
    #: names it, because only the protocol knows which measurement of the
    #: reference belongs to this measurement of the candidate: with repeats,
    #: ``selected`` repeat 2 pairs with the reference's repeat 2, and a file
    #: the reference rounds overwrite in turn cannot say that. None when the
    #: evaluation needs no pairing or this is the reference itself.
    paired_with: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", str(self.label or "")):
            raise ValueError(
                "a designated candidate's receipt label must be a safe single identifier")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", str(self.attempt_id or "")):
            raise ValueError("a designated candidate carries the attempt id of the session "
                             "that measured it")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("a designated candidate carries its candidate kind")
        if not isinstance(self.source_path, Path) or not self.source_path.is_absolute():
            raise ValueError("a designated candidate is named by an absolute Host path")
        if not re.fullmatch(r"[0-9a-f]{64}", str(self.recorded_sha256 or "")):
            raise ValueError("a designated candidate carries the digest its producing session "
                             "recorded for it")
        object.__setattr__(self, "candidate_sha256",
                           str(self.candidate_sha256 or self.recorded_sha256))
        if not re.fullmatch(r"[0-9a-f]{64}", self.candidate_sha256):
            raise ValueError("a designated candidate's evaluator identity must be a sha256")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", str(self.purpose or "")):
            raise ValueError("a designated candidate's purpose must be a plain lowercase name")
        if self.reference_id is not None and not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", str(self.reference_id)):
            raise ValueError("a designated reference_id must be a safe single identifier")
        object.__setattr__(self, "provenance", freeze_json(dict(self.provenance or {})))
        if isinstance(self.repeat, bool) or not isinstance(self.repeat, int) or not 1 <= self.repeat <= 32:
            raise ValueError("a designated candidate's repeat index must be an integer from 1 to 32")
        if self.paired_with is not None and not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", str(self.paired_with)):
            raise ValueError("a designated candidate's paired_with must be a safe receipt label")
        if self.paired_with is not None and self.paired_with == self.receipt_label:
            raise ValueError("a designated candidate cannot be paired with itself")

    @property
    def receipt_label(self) -> str:
        """Where this measurement's receipt goes, and what names its attempt.

        The first measurement keeps the label itself, so a protocol that asks
        for one repeat leaves exactly the paths and ids it always did.
        """
        return self.label if self.repeat == 1 else "%s.repeat-%d" % (self.label, self.repeat)

    def identity(self) -> dict[str, Any]:
        """What the journal and the submission body record about this candidate."""
        return {"label": self.label, "source_attempt_id": self.attempt_id, "kind": self.kind,
                "recorded_sha256": self.recorded_sha256,
                "candidate_sha256": self.candidate_sha256, "purpose": self.purpose,
                "reference_id": self.reference_id, "provenance": thaw_json(self.provenance),
                **({"repeat": self.repeat} if self.repeat != 1 else {}),
                **({"paired_with": self.paired_with} if self.paired_with is not None else {})}


def trim_broker_state_after_attempt(
    state: Mapping[str, Any],
    after_attempt: str,
) -> tuple[dict[str, Any], list[str]]:
    """Trim a parsed ``broker_state.json`` back to completed attempt ``after_attempt`` (inclusive).

    Keeps baseline/reference state and completed history up through
    ``after_attempt`` (inclusive), clears any pending ``candidate_evaluations``
    and post-K history/scores, and resets final selection so a forked run can
    continue cleanly from attempt K under both standard and ``lexicographic_pool``
    scoring. Does not mutate ``state``.

    Returns ``(trimmed_state, dropped_attempt_ids)``.
    """
    if not isinstance(state, Mapping):
        raise ValueError("broker state must be a mapping")
    if legacy_identifiers.current(state.get("schema")) != "multivac_rsi.eval_broker_state.v2":
        raise ValueError("unsupported broker state schema")
    if not isinstance(after_attempt, str) or not after_attempt.strip():
        raise ValueError("after_attempt must be a nonempty string")
    raw_history = state.get("history")
    if not isinstance(raw_history, list):
        raise ValueError("broker state history must be a list")

    cut_idx: int | None = None
    for idx, item in enumerate(raw_history):
        if isinstance(item, Mapping) and item.get("attempt_id") == after_attempt:
            cut_idx = idx
            break
    if cut_idx is None:
        raise ValueError(f"attempt {after_attempt!r} not found in completed broker history")

    kept_history = copy.deepcopy(raw_history[: cut_idx + 1])
    kept_ids = {
        str(item["attempt_id"])
        for item in kept_history
        if isinstance(item, Mapping) and isinstance(item.get("attempt_id"), str)
    }

    dropped_ids: list[str] = []
    dropped_seen: set[str] = set()
    for item in raw_history[cut_idx + 1 :]:
        if isinstance(item, Mapping) and isinstance(item.get("attempt_id"), str):
            aid = str(item["attempt_id"])
            if aid not in dropped_seen:
                dropped_seen.add(aid)
                dropped_ids.append(aid)

    raw_candidates = state.get("candidate_evaluations") or {}
    if isinstance(raw_candidates, Mapping):
        for aid in raw_candidates:
            aid_str = str(aid)
            if aid_str not in kept_ids and aid_str not in dropped_seen:
                dropped_seen.add(aid_str)
                dropped_ids.append(aid_str)

    raw_scores = state.get("scores") or {}
    kept_scores = (
        {str(aid): copy.deepcopy(val) for aid, val in raw_scores.items() if str(aid) in kept_ids}
        if isinstance(raw_scores, Mapping)
        else {}
    )

    raw_last_result = state.get("last_result")
    if (
        isinstance(raw_last_result, Mapping)
        and raw_last_result.get("attempt_id") == after_attempt
        and cut_idx == len(raw_history) - 1
    ):
        trimmed_last_result = copy.deepcopy(dict(raw_last_result))
        trimmed_saw_last_result = bool(state.get("saw_last_result", False))
    else:
        trimmed_last_result = None
        trimmed_saw_last_result = False

    raw_target = state.get("target_attempt_id")
    trimmed_target = str(raw_target) if isinstance(raw_target, str) and raw_target in kept_ids else None

    raw_outcomes = state.get("submission_outcomes") or {}
    trimmed_outcomes = (
        {str(aid): str(val) for aid, val in raw_outcomes.items() if str(aid) not in dropped_seen}
        if isinstance(raw_outcomes, Mapping)
        else {}
    )

    trimmed: dict[str, Any] = {
        "schema": "multivac_rsi.eval_broker_state.v2",
        "started_at_wall": state.get("started_at_wall"),
        "saw_last_result": trimmed_saw_last_result,
        "history": kept_history,
        "last_result": trimmed_last_result,
        "scores": kept_scores,
        "selected_attempt_id": None,
        "target_attempt_id": trimmed_target,
        "references": copy.deepcopy(dict(state.get("references") or {})),
        "reference_evaluations": copy.deepcopy(dict(state.get("reference_evaluations") or {})),
        "candidate_evaluations": {},
        "submission_outcomes": trimmed_outcomes,
        "reference_failures": copy.deepcopy(dict(state.get("reference_failures") or {})),
        "research_stopped": (
            copy.deepcopy(dict(state["research_stopped"]))
            if isinstance(state.get("research_stopped"), Mapping)
            else None
        ),
        "retired_reference_attempts": copy.deepcopy(list(state.get("retired_reference_attempts") or [])),
    }
    return trimmed, dropped_ids


@dataclass
class EvalBroker:
    """One Host-bound eval session (profile + workroot + Monitor)."""

    profile: EvalProfile | None
    workroot: Path
    monitor: Monitor = field(default_factory=Monitor)
    requester: Requester = Requester.HOST
    evaluation_adapter: Any = None
    evaluation_backend: Any = None
    _evaluation_capabilities: Any = field(default=None, init=False, repr=False)
    _pool_designation_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _pool_designation_cache: OrderedDict = field(default_factory=OrderedDict, init=False, repr=False)
    _pool_designation_inflight: dict = field(default_factory=dict, init=False, repr=False)
    evaluation_target: Mapping[str, object] = field(default_factory=dict)
    # Optional Host-owned object for artifact types whose scorer needs the
    # submitted path (for example PostTrainBench final_model).  Keeping the
    # object private prevents the Agent from selecting or replacing it.
    # Optional Host-only artifact freezer for source/code candidates. Large
    # weights/final_model directories are left at their configured path.
    artifact_adapter: Any = None
    iteration_stop: IterationStop = field(default_factory=IterationStop)
    _started_at: float = field(default_factory=time.monotonic, repr=False)
    _started_at_wall: float = field(default_factory=time.time, repr=False)
    _history: list[SubmitRecord] = field(default_factory=list, repr=False)
    _claimed_attempt_ids: set[str] = field(default_factory=set, repr=False)
    #: How each submission that raised ended: ``refused`` before its evaluation
    #: launched (the Monitor, anti-cheat, the gate's policy), ``failed`` at or
    #: after the launch. Persisted, so a resume still tells the two apart.
    _submission_outcomes: dict[str, str] = field(default_factory=dict, repr=False)
    #: :func:`_same_measurement` key -> the answer of the final measurement that
    #: label got, so a second label naming the same bytes reuses it.
    _designated_measured: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict, repr=False)
    _attempt_claim_lock: Any = field(default_factory=threading.Lock, repr=False)
    _pending_evaluations: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    _evaluation_result_lock: Any = field(default_factory=threading.RLock, repr=False)
    #: Held for the whole of :meth:`_persist_state`: the payload is read off
    #: this broker's live state, and publishing it is three steps.
    _state_lock: Any = field(default_factory=threading.RLock, repr=False)
    _last_result: dict[str, Any] | None = field(default=None, repr=False)
    _saw_last_result: bool = field(default=False, repr=False)
    _state_path: Path | None = field(default=None, repr=False)
    _resume: bool = field(default=False, repr=False)
    _selected_attempt_id: str | None = field(default=None, repr=False)
    #: Primary aggregate per completed attempt. ``attempt_status`` forgets a
    #: score once the evaluation leaves ``_pending_evaluations`` and
    #: ``_last_result`` keeps only the newest, so a run stopped before the
    #: Agent selects had nowhere to read what it had already measured.
    _scores: dict[str, float] = field(default_factory=dict, repr=False)
    # The first completed candidate that met a ``score`` stop target.
    _target_attempt_id: str | None = field(default=None, repr=False)
    #: The operator's finish request once this broker has read it
    #: (:meth:`finish_request`). Not persisted: the file it was read from is the
    #: record, and a resume reads it again.
    _finish_requested: dict[str, Any] | None = field(default=None, repr=False)
    _reference_candidates: dict[str, tuple[Path, str]] = field(default_factory=dict, repr=False)
    _reference_attempts: dict[str, str] = field(default_factory=dict, repr=False)
    _retired_reference_attempts: set[str] = field(default_factory=set, repr=False)
    #: Per reference: the last failure's signature, how many in a row, and the
    #: attempt counted last (:meth:`_count_reference_failure`).
    _reference_failures: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    #: Set once :data:`REFERENCE_FAILURE_CAP` is reached; never unset.
    _research_stopped: dict[str, Any] | None = field(default=None, repr=False)
    #: The wall clock the retry spacing reads; a test sets its own.
    _clock: Callable[[], float] = field(default=time.time, repr=False)
    #: Declared improvement objects as ``(ObjectDeclaration, root)`` pairs, and
    #: the ledger their versions are recorded in. Empty leaves every object
    #: unversioned, which is what every run did before.
    improvement_objects: tuple[Any, ...] = ()
    object_ledger: Any = None
    _object_scans: dict[str, Any] = field(default_factory=dict, repr=False)
    #: Invocation levels this session performs *besides* the billed ``gate``
    #: level (``multivac_rsi.eval_levels``). Empty is every run before this one:
    #: ``gate`` and nothing else, so naming any other level stays a refusal.
    levels: tuple[Any, ...] = ()
    #: True when this session performs a run's final/sealed protocol: the Host
    #: measures candidates another session already gated, on a set that session
    #: never evaluates. See :meth:`open_final` for why that is a session of its
    #: own rather than a second level on the gate session.
    final_protocol: bool = False
    #: ``profile_id`` -> the sibling session that performs the levels naming
    #: it in ``InvocationLevel.evaluates``. A session is bound to one
    #: evaluation target (frozen below, backend negotiated once against it),
    #: so a level scored on a second set is performed by a second session on
    #: that set and never by re-targeting this one. One hop only: a sibling
    #: holds no siblings of its own, so a lookup always ends at the session
    #: that does the scoring itself.
    level_sessions: Mapping[str, Any] = field(default_factory=dict)
    #: One entry per evaluator call this session made, billed or not. The
    #: billed ones are also in :attr:`_history`; this is what lets
    #: ``billed_attempts`` state that the unbilled ones are not.
    _calls: list[dict[str, Any]] = field(default_factory=list, repr=False)
    #: ``multivac_rsi.observation.ObservationPlan.receipt_stamp()`` when a channel
    #: feeds the thing this session scores (an ``inner_model`` channel: what the
    #: model under test sees each step). Each completed evaluation then carries
    #: its digest, beside its receipt and in the journal, so scores measured
    #: under different observation configurations are never read as one series.
    #: Empty is every session before it, and every task whose evaluated thing
    #: perceives nothing the run configures.
    observation: Mapping[str, Any] = field(default_factory=dict)
    #: Host-side report on each candidate, called with ``attempt_id``,
    #: ``path`` (the frozen candidate), ``run_root``, ``previous`` and
    #: ``previous_label`` (the candidate before it, or the baseline
    #: reference) and ``values_disclosed`` (whether the target's feedback
    #: shows the measured figure: :meth:`_measured_values_disclosed`). It
    #: returns ``publish`` -- a callable that records the scan and returns the
    #: Agent's feedback under ``practice_carryover`` -- or that feedback
    #: itself. A report, never a refusal: it changes no score, and a scan that
    #: raises is recorded and the round completes. It runs on its own thread
    #: from the moment the evaluation launched, beside it and outside
    #: ``_evaluation_result_lock``; ``publish`` is called only when the round
    #: completes, so a failed or refused round records nothing. The round waits
    #: for the scan at most ``candidate_scan_wait`` seconds and says
    #: ``not_scanned`` (still running) past that; the scan then publishes when
    #: it finishes. None (every session before it, and the final protocol)
    #: scans nothing. The configured task setup binds
    #: :func:`multivac_rsi.practice_carryover.round_scanner`.
    candidate_scan: Any = None
    candidate_scan_wait: float = 2.0
    #: For an evaluation whose primary score is a property of the pool (the
    #: plugin's ``ranks_against_pool()``), the plugin's ``rank_pool``: given the
    #: scored attempts, it names the attempt the pool currently designates.
    #: Such a score's recorded numbers are each measured against a different
    #: pool, so neither the best of them nor the difference between two is an
    #: order: an identical later attempt records less. When bound, the best
    #: scored attempt is the designation and ``improved`` is "this attempt
    #: became the designation, ahead of the baseline too". None (every other
    #: evaluation, and the final protocol): both read the recorded numbers,
    #: exactly as before. The configured task setup binds it.
    pool_ranker: Any = None
    #: Given a reference's metrics and its evaluation directory, a sentence when its primary already sits at
    #: the metric's ceiling -- a metric no candidate can then rise above -- else
    #: None. Bound by the configured task setup from the plugin's
    #: ``primary_ceiling``; journaled as ``reference_at_metric_ceiling``.
    reference_ceiling: Any = None
    _candidate_scans: dict = field(default_factory=dict, repr=False)
    #: Every reference the run's configuration declares (``references`` of a
    #: configured task), which :meth:`bind_reference` may freeze. The
    #: evaluation's own ``baseline.reference_id`` is always bindable; the
    #: others -- a no-harness control arm beside the compared harness, say --
    #: are bound and measured as themselves and are never what candidates are
    #: compared with: the gate's reference requirement and every gain stay on
    #: ``baseline.reference_id``. Empty is every session before it: the baseline
    #: alone. v02gpu-c2-aime26h-20261118a declared two and died at startup
    #: because this session refused the second.
    declared_references: tuple[str, ...] = ()
    #: Optional audited attempt-quota extension (added to ``iteration_stop.max_attempts``).
    #: When ``None`` on a resumed session, loaded automatically from ``ledger.jsonl``
    #: ``budget.resume`` notes if present.
    extend_attempts: int | None = None
    #: Optional audited wall-time extension in seconds (added to ``iteration_stop.wall_s``).
    extend_wall_s: float | None = None
    #: Optional downtime pause in seconds excluded from wall-clock elapsed checks.
    paused_wall_s: float | None = None
    #: Optional best-effort callback ``(record, projected) -> None`` invoked after a
    #: candidate attempt is finalized and persisted. Never fails an evaluation.
    on_attempt_completed: Callable[[SubmitRecord, dict[str, Any]], None] | None = None
    _extend_attempts: int = field(default=0, init=False, repr=False)
    _extend_wall_s: float = field(default=0.0, init=False, repr=False)
    _paused_wall_s: float = field(default=0.0, init=False, repr=False)
    ranking_metric: str = "mean"
    _replicates: dict[str, list[dict[str, Any]]] = field(default_factory=dict, init=False, repr=False)
    _duplicate_of: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _attempt_metrics: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        require_host(self.requester, op="EvalBroker")
        from multivac_rsi.candidate_archive import RANKING_METRICS
        target_rm = self.evaluation_target.get("ranking_metric") if isinstance(self.evaluation_target, Mapping) else None
        if target_rm is not None and str(target_rm).strip():
            self.ranking_metric = str(target_rm).strip().lower()
        if self.ranking_metric not in RANKING_METRICS:
            raise EvalBrokerError(
                f"ranking_metric must be one of {sorted(RANKING_METRICS)}, got {self.ranking_metric!r}",
                "policy",
            )
        self.declared_references = self._validated_references(self.declared_references)
        self.levels = self._validated_levels(self.levels)
        self._note_declared_not_executed()
        if self.final_protocol and self.levels:
            # Not a tightening for its own sake: an unbilled level may not use a
            # sealed profile at all (``InvocationLevel.__post_init__``), and the
            # structural version of that rule is that the session holding the
            # sealed set performs no unbilled level, so a probe cannot reach it
            # even by naming it.
            raise ValueError(
                "a final/sealed session performs its billed measurement and nothing else; "
                "an unbilled level may not be bound to it -- probing a sealed set voids "
                "the seal")
        self.level_sessions = self._validated_level_sessions(self.level_sessions)
        if self.evaluation_adapter is None and self.evaluation_backend is None:
            raise ValueError("evaluation requires a configured EvaluationBackend or EvaluationAdapter")
        self.evaluation_target = freeze_json(self.evaluation_target)
        from multivac_rsi.evaluation_backend import evaluation_requirement_errors, EvaluationCapabilityError
        errors = evaluation_requirement_errors(self.evaluation_target)
        if errors:
            raise EvaluationCapabilityError('; '.join(errors))
        mode = str(self.evaluation_target.get('feedback', 'aggregate'))
        if mode not in FEEDBACK_MODES:
            raise EvaluationCapabilityError(
                'Broker supports ' + ', '.join(sorted(FEEDBACK_MODES)) + ' feedback')
        if mode == ScoreGranularity.PER_TASK.value:
            # Per-task feedback discloses one figure per instance of the set the
            # session is bound to. On a sealed/final set that is the seal's own
            # contents, which is exactly what "opened once, at the end" means it
            # may not be. So the session holding a sealed set projects the
            # measurement it was opened to produce and nothing per instance.
            # This is the structural twin of the rule at the top of this
            # method: a final/sealed session performs no unbilled level
            # either, for the same reason and in the same words.
            if self.final_protocol:
                raise EvaluationCapabilityError(
                    'a final/sealed session reports its measurement, not one figure per '
                    'sealed instance; per-task feedback on a sealed set is the seal itself')
            if (self.profile is not None
                    and profile_purpose(self.profile) is ProfilePurpose.SEALED):
                raise EvaluationCapabilityError(
                    'eval profile %r is sealed; per-task feedback on a sealed set is the '
                    'seal itself'
                    % str(getattr(self.profile, 'profile_id', '') or ''))
        if self.evaluation_backend is not None:
            from multivac_rsi.evaluation_backend import negotiate_evaluation_backend
            self._evaluation_capabilities = negotiate_evaluation_backend(self.evaluation_backend, self.evaluation_target)
        elif (self.evaluation_target.get('execution_mode') == 'async'
              or self.evaluation_target.get('required_capabilities')
              or self.evaluation_target.get('backend_api_version')):
            raise EvaluationCapabilityError('declared lifecycle requirements require an EvaluationBackend')
        self.apply_resume_adjustments(
            paused_wall_s=0.0 if self.paused_wall_s is None else self.paused_wall_s,
            extend_wall_s=0.0 if self.extend_wall_s is None else self.extend_wall_s,
            extend_attempts=0 if self.extend_attempts is None else self.extend_attempts,
        )
        self.workroot = Path(self.workroot)
        self.workroot.mkdir(parents=True, exist_ok=True)
        if self._resume:
            self._restore_state()
        else:
            if self._state_path is not None and self._state_path.exists():
                raise EvalBrokerError('existing broker state requires explicit resume','runtime')
            self._persist_state()
            self._commit_object_baseline()

    @property
    def _external_evaluation(self) -> bool:
        return self.evaluation_adapter is not None or self.evaluation_backend is not None

    def apply_resume_adjustments(
        self,
        *,
        paused_wall_s: float | None = None,
        extend_wall_s: float | None = None,
        extend_attempts: int | None = None,
    ) -> None:
        """Apply validated downtime pause and audited wall/attempt extensions."""
        if paused_wall_s is not None:
            if type(paused_wall_s) not in (int, float) or not math.isfinite(paused_wall_s) or paused_wall_s < 0:
                raise ValueError("paused_wall_s must be a finite nonnegative number")
            self._paused_wall_s = float(paused_wall_s)
        if extend_wall_s is not None:
            if type(extend_wall_s) not in (int, float) or not math.isfinite(extend_wall_s) or extend_wall_s < 0:
                raise ValueError("extend_wall_s must be a finite nonnegative number")
            self._extend_wall_s = float(extend_wall_s)
        if extend_attempts is not None:
            if type(extend_attempts) is not int or extend_attempts < 0:
                raise ValueError("extend_attempts must be a nonnegative integer")
            self._extend_attempts = int(extend_attempts)

    def _effective_iteration_stop(self) -> IterationStop:
        stop = self.iteration_stop
        if self._extend_attempts == 0 and self._extend_wall_s == 0.0:
            return stop
        new_max = (
            None
            if stop.max_attempts is None
            else int(stop.max_attempts) + int(self._extend_attempts)
        )
        new_wall = (
            None
            if stop.wall_s is None
            else float(stop.wall_s) + float(self._extend_wall_s)
        )
        return replace(stop, max_attempts=new_max, wall_s=new_wall)

    def effective_max_attempts(self) -> int | None:
        return self._effective_iteration_stop().max_attempts

    def _elapsed_wall_s(self) -> float:
        if self._resume:
            return max(0.0, float(self._clock()) - float(self._started_at_wall) - float(self._paused_wall_s))
        return max(0.0, float(time.monotonic()) - float(self._started_at) - float(self._paused_wall_s))

    @classmethod
    def open(
        cls,
        profile: EvalProfile | str | Path | None,
        *,
        workroot: str | Path,
        run_dir: str | Path,
        requester: Requester = Requester.HOST,
        monitor: Monitor | None = None,
        evaluation_adapter: Any = None,
        evaluation_backend: Any = None,
        evaluation_target: Mapping[str, object] | None = None,
        artifact_adapter: Any = None,
        iteration_stop: IterationStop | None = None,
        journal: TrajectoryJournal | None = None,
        monitor_rules: object | None = None,
        objects: tuple[Any, ...] = (),
        object_ledger: Any = None,
        levels: tuple[Any, ...] = (),
        level_sessions: Mapping[str, Any] | None = None,
        final_protocol: bool = False,
        resume: bool = False,
        declared_references: tuple[str, ...] = (),
        extend_attempts: int | None = None,
        extend_wall_s: float | None = None,
        paused_wall_s: float | None = None,
        on_attempt_completed: Callable[[SubmitRecord, dict[str, Any]], None] | None = None,
    ) -> "EvalBroker":
        require_host(requester, op="EvalBroker.open")
        if evaluation_adapter is None and evaluation_backend is None:
            raise ValueError("evaluation requires a configured backend")
        if profile is not None and not isinstance(profile, EvalProfile):
            profile = load_eval_profile(profile)
        if monitor is not None:
            mon = monitor
        elif monitor_rules is not None:
            mon = Monitor(journal=journal, rules=monitor_rules)  # type: ignore[arg-type]
        else:
            mon = Monitor(journal=journal)
        if journal is not None and mon.journal is None:
            mon.journal = journal
        return cls(
            profile=profile,
            workroot=Path(workroot),
            monitor=mon,
            requester=requester,
            evaluation_adapter=evaluation_adapter,
            evaluation_backend=evaluation_backend,
            evaluation_target=dict(evaluation_target or {}),
            artifact_adapter=artifact_adapter,
            iteration_stop=iteration_stop or IterationStop(),
            improvement_objects=tuple(objects),
            object_ledger=object_ledger,
            levels=tuple(levels),
            level_sessions=dict(level_sessions or {}),
            final_protocol=bool(final_protocol),
            declared_references=declared_references,
            extend_attempts=extend_attempts,
            extend_wall_s=extend_wall_s,
            paused_wall_s=paused_wall_s,
            on_attempt_completed=on_attempt_completed,
            # A final session keeps no separate state file: its state *is* the
            # official receipt tree it writes, and that tree is what a resumed
            # Host restores from (see :meth:`_submit_designated`). A second
            # record of the same facts would be one more thing to disagree.
            _state_path=None if final_protocol else Path(run_dir) / "broker_state.json",
            _resume=resume,
        )

    @classmethod
    def open_final(
        cls,
        target: Mapping[str, object],
        *,
        receipt_root: str | Path,
        requester: Requester = Requester.HOST,
        evaluation_backend: Any = None,
        evaluation_adapter: Any = None,
        monitor: Monitor | None = None,
        journal: TrajectoryJournal | None = None,
        monitor_rules: object | None = None,
        profile: Any = None,
    ) -> "EvalBroker":
        """Open the session that performs a run's final/sealed measurement.

        **Why this is a session and not an operation on the gate session.**
        Four of the Broker's invariants each independently rule that out, and
        all four are ones this change is required not to loosen:

        1. *A session is bound to one evaluation target.* ``evaluation_target``
           is frozen in ``__post_init__``, the backend is negotiated once
           against it, and every scoring path sends that one target. A final
           protocol evaluates a different one -- a different split, usually
           ``feedback: none``, sometimes a different evaluator fingerprint. The
           Broker cannot route a call at a second target, and ``_bind_levels``
           says so in as many words.
        2. *Being billed here is being in* ``_history``, *and only the gate path
           writes there.* ``_validated_levels`` therefore refuses a second
           billed level, and ``SEALED_LEVEL`` is billed -- so the sealed
           measurement can never be an added level.
        3. *The gate session's own red lines refuse this submission, correctly.*
           ``audit_attempt`` denies the identical payload, and re-measuring the
           selected candidate is exactly an identical payload;
           ``iteration_stop.reject_submit`` refuses once ``max_attempts`` is
           spent, which it normally is by finalization; ``_after_selection``
           closes the session. Those rules exist to stop an Agent being paid
           twice for one candidate, and a final measurement is not that.
        4. *The seal is a separate session by declaration.* The run
           configuration's sealed profile is "opened once, at the end"; a
           session that both gates and seals has no moment at which that is
           true.

        So the missing operation was never "a sealed level". It was *(a)* a
        session on the final target -- already expressible, which is what the
        R14 acceptance harness used -- and *(b)* a way to submit into it a
        candidate designated by the identity the producing session recorded.
        (b) is :class:`DesignatedCandidate`, and it is the half that did not
        exist: ``submit_attempt`` resolved its candidate under the Agent's
        workspace, and the candidate a final protocol measures is a frozen
        artifact in Host-private storage.

        ``receipt_root`` is the run-relative official receipt directory this
        session owns (``final_evaluation`` for a configured task,
        ``formal_evaluation`` for the DPO Formal replay) and each designated
        candidate's receipts go to ``<receipt_root>/<label>`` -- the exact
        layout every run produced before, so nothing that reads those trees
        has to learn a new one.
        """
        require_host(requester, op="EvalBroker.open_final")
        from multivac_rsi.eval_levels import OFFICIAL_RECEIPT_ROOTS
        root = Path(receipt_root)
        if root.name not in OFFICIAL_RECEIPT_ROOTS:
            raise ValueError(
                "a final/sealed session writes an official receipt tree; %r is not one of %s"
                % (root.name, ", ".join(sorted(OFFICIAL_RECEIPT_ROOTS))))
        root.mkdir(parents=True, exist_ok=True)
        return cls.open(
            profile,
            workroot=root,
            run_dir=root,
            requester=requester,
            monitor=monitor,
            journal=journal,
            monitor_rules=monitor_rules,
            evaluation_adapter=evaluation_adapter,
            evaluation_backend=evaluation_backend,
            evaluation_target=target,
            levels=(),
            final_protocol=True,
        )

    @classmethod
    def open_from_package(
        cls,
        package: object,
        *,
        workroot: str | Path,
        run_dir: str | Path,
        requester: Requester = Requester.HOST,
        journal: TrajectoryJournal | None = None,
        evaluation_adapter: Any = None,
        evaluation_backend: Any = None,
        resume: bool = False,
        adapter_registry: Any = None,
        runtime_context: Any = None,
        monitor_sources: Any = (),
        object_roots: Mapping[str, Any] | None = None,
        object_ledger: Any = None,
        levels: tuple[Any, ...] = (),
        level_sessions: Mapping[str, Any] | None = None,
        declared_references: tuple[str, ...] = (),
    ) -> "EvalBroker":
        """Open a broker from the explicit configured evaluation lifecycle.

        ``declared_references`` names every reference the run configuration
        declares, so each may be bound; see :attr:`declared_references`.
        """
        from multivac_rsi.task_package import TaskPackage

        if not isinstance(package, TaskPackage):
            raise TypeError("open_from_package expects TaskPackage")
        objects = cls._bind_objects(package, object_roots, object_ledger)
        levels = cls._bind_levels(package, levels)
        target = package.host.run_intent.to_dict()["evaluation"] if package.host.run_intent is not None else {}
        if evaluation_adapter is None and evaluation_backend is None:
            from multivac_rsi.evaluation_runtime import evaluator_for_target
            evaluation_adapter, evaluation_backend = evaluator_for_target(
                target, registry=adapter_registry, runtime_context=runtime_context)
        profile = package.host.eval_profiles[0] if package.host.eval_profiles else None
        artifact_adapter = None
        eval_config = getattr(package.host, "evaluation_config", None)
        candidate_kind = getattr(getattr(eval_config, "primary", None), "candidate_kind", "")
        if candidate_kind in {"code", "source_patch", "source_solver", "final_model"} or evaluation_adapter is not None or evaluation_backend is not None:
            from multivac_rsi.adapters import ArtifactStoreAdapter
            from multivac_rsi.artifacts import ArtifactStore

            artifact_adapter = ArtifactStoreAdapter(ArtifactStore(Path(run_dir) / "candidate_artifacts"))
        return cls.open(
            profile,
            workroot=workroot,
            run_dir=run_dir,
            requester=requester,
            journal=journal,
            evaluation_adapter=evaluation_adapter,
            evaluation_backend=evaluation_backend,
            evaluation_target=target if evaluation_adapter is not None or evaluation_backend is not None else None,
            artifact_adapter=artifact_adapter,
            iteration_stop=IterationStop.from_mapping(
                package.host.task_spec.extra.get("iteration_stop")
            ),
            monitor_rules=cls._layered_monitor_rules(package, monitor_sources, journal),
            objects=objects,
            object_ledger=object_ledger,
            levels=levels,
            level_sessions=level_sessions,
            resume=resume,
            declared_references=declared_references,
        )

    @staticmethod
    def _validated_references(names: Any) -> tuple[str, ...]:
        """The declared reference ids: distinct safe single identifiers."""
        if isinstance(names, (str, bytes)) or not isinstance(names, (list, tuple)):
            raise ValueError("declared references must be a list of reference ids")
        rows = tuple(names)
        if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name)
               for name in rows):
            raise ValueError("a declared reference_id must be a safe single identifier")
        if len(set(rows)) != len(rows):
            raise ValueError("declared reference ids must be distinct")
        return rows

    def _validated_level_sessions(self, sessions: Any) -> Mapping[str, Any]:
        """The sibling sessions, checked against the levels that name them.

        ``InvocationLevel.evaluates`` names *which set* scores a level; this
        mapping says *who* measures it. Three checks are what make that naming
        honest rather than decorative:

        * A level may not name a set nobody opened a session on. Without this
          the declaration reads "scored on the training set" while the call
          lands on this session's own set -- the silent openness change
          ``_bind_levels`` already refuses in its own words.
        * A sibling is neither this session nor a holder of siblings, so one
          lookup always ends at a session that performs the call against its
          own frozen target.
        * A final/sealed session holds none, for the reason stated where it
          refuses unbilled levels outright: it performs its billed
          measurement and nothing else.
        """
        rows = dict(sessions or {})
        named = {str(getattr(level, "evaluates", "") or "")
                 for level in self.levels} - {""}
        unopened = sorted(named - set(rows))
        if unopened:
            raise ValueError(
                "level(s) are scored on " + ", ".join(repr(one) for one in unopened)
                + " but no session was opened on that set; open one and pass it as "
                  "level_sessions, or drop 'evaluates' so the level is scored on the set "
                  "this session evaluates")
        if rows and self.final_protocol:
            raise ValueError(
                "a final/sealed session performs its billed measurement and nothing else, "
                "so it holds no sibling session for an unbilled level")
        for key, session in rows.items():
            if session is self:
                raise ValueError("a session is not its own sibling: " + repr(key))
            if not isinstance(session, EvalBroker):
                raise TypeError("level_sessions[%r] is not an EvalBroker" % key)
            if getattr(session, "level_sessions", None):
                raise ValueError(
                    "the sibling session for %r holds siblings of its own; one hop only, "
                    "so that the session a level reaches is the one measuring it" % key)
        return rows

    def _session_for(self, level: Any) -> "EvalBroker":
        """The session that performs ``level``: this one, or the named set's."""
        named = str(getattr(level, "evaluates", "") or "")
        if not named:
            return self
        session = self.level_sessions.get(named)
        if session is None:
            # __post_init__ refuses this binding, so reaching here means the
            # mapping was replaced after the session opened.
            raise ValueError(
                "level %r is scored on %r and this session holds no session on that set"
                % (str(getattr(level, "name", "?")), named))
        return session

    @classmethod
    def _bind_levels(cls, package: Any, levels: Any) -> tuple[Any, ...]:
        """The extra levels, checked against what the package's profiles allow.

        A package that declares ``eval_profiles`` has said *which set* each
        profile is, and an unbilled level may only open the training one. This
        session evaluates one target, so it cannot route a call at a second
        profile -- and there are two honest answers to a level whose set is not
        the session's, not one:

        * The level says nothing about its set. Then it is scored on this
          session's set whatever the profiles say, so the binding is refused
          rather than silently probing the gate set, which is the openness
          change ``resolve_probe_profile`` exists to make someone ask for.
          This is the original rule and it is unchanged.
        * The level names its set in ``evaluates``. Then it is measured by the
          session opened on that set (``_session_for``), this session's target
          is untouched, and what is checked here is that the name is real: a
          profile this package declares, and the training one. That a session
          was actually opened on it is checked in ``__post_init__``, which is
          where the sessions are known.
        """
        from multivac_rsi.eval_levels import (ProfilePurpose, profile_purpose,
                                         resolve_probe_profile, sealed_by_position)
        checked = cls._validated_levels(levels)
        profiles = tuple(getattr(package.host, "eval_profiles", ()) or ())
        if not checked or not profiles:
            return checked
        positional = sealed_by_position(profiles)
        if positional:
            raise ValueError(
                "an unbilled level may not be bound to a package whose later eval profiles "
                "are sealed only by their position; declare purpose on "
                + ", ".join(positional))
        declared = {str(getattr(one, "profile_id", "") or ""): one for one in profiles}
        for level in checked:
            want = str(getattr(level, "evaluates", "") or "")
            if not want:
                continue
            if want not in declared:
                raise ValueError(
                    "level %r is scored on %r, which this package does not declare; it "
                    "declares %s" % (level.name, want,
                                     ", ".join(sorted(key for key in declared if key))
                                     or "no named profile"))
            purpose = profile_purpose(declared[want])
            if purpose is not ProfilePurpose.TRAIN:
                raise ValueError(
                    "level %r is scored on %r, whose purpose is %r; an unbilled level may "
                    "only open the training set -- probing the gate set is an openness "
                    "change and probing a sealed one voids the seal"
                    % (level.name, want, getattr(purpose, "value", purpose)))
        if all(str(getattr(level, "evaluates", "") or "") for level in checked):
            # Every level says which set scores it, so none is scored on this
            # session's set and the question the refusal below asks of the
            # profile order does not arise.
            return checked
        resolution = resolve_probe_profile(profiles)
        if resolution.index != 0:
            raise ValueError(
                "the training profile %r is not the one this session evaluates, and the "
                "level does not say it is scored elsewhere; name that profile in the "
                "level's 'evaluates' and open a session on it, or bind no unbilled level "
                "here" % resolution.to_dict()["profile_id"])
        return checked

    @staticmethod
    def _layered_monitor_rules(package: Any, sources: Any, journal: Any) -> Any:
        """The task's monitor rules resolved together with every other party's.

        Monitor subjects are tighten-only (``multivac_rsi.declarations``): a later
        source may add a red line, a required submission field or a review, and
        can neither drop one nor switch a check off. So the task's source alone
        resolves to exactly what the task declared, which is what every run did
        before this -- the layering only starts to matter when a second party
        supplies one.

        ``declared_by`` is the loader's argument at every step and never a key
        inside a rules file: a file that names its own author could claim to be
        the platform, and a platform-declared review that cannot run is a deny
        where an algorithm's is only a flag.
        """
        from multivac_rsi.declarations import Declarer
        from multivac_rsi.monitor import layered_monitor_rules
        rows = [(Declarer.TASK, package.host.monitor_rules)]
        rows.extend((Declarer(declarer), source) for declarer, source in tuple(sources or ()))
        rules, ledger = layered_monitor_rules(rows)
        if journal is not None and len(rows) > 1:
            # The journal flattens a list to short strings, so each row says
            # who declared what rather than nesting a document nobody can read.
            journal.append(
                "monitor_rules_layered",
                sources=[who.value for who, _ in rows],
                reviews=[f"{rule.name}/{rule.declared_by}/{rule.severity}"
                         for rule in rules.reviews],
                required_submission_fields=list(rules.required_submission_fields),
                forbid_patterns=len(rules.forbid_patterns),
                declarations=len(ledger.declarations()))
        return rules

    @staticmethod
    def _bind_objects(package: Any, object_roots: Mapping[str, Any] | None,
                      object_ledger: Any) -> tuple[tuple[Any, Path], ...]:
        """Pair each declared improvement object with the root its parts live at.

        A package that declares an object and a run that binds no root for it
        disagree, and so does the reverse. Both are refused here rather than
        leaving a declaration that nothing versions -- which is the whole
        failure this wiring exists to end.
        """
        declared = tuple(getattr(package.host, "improvement_objects", ()) or ())
        roots = {str(name): Path(path) for name, path in dict(object_roots or {}).items()}
        if not declared and not roots:
            return ()
        if object_ledger is None:
            raise ValueError("versioning a declared improvement object requires a ledger")
        names = {item.object_id for item in declared}
        missing = sorted(names - set(roots))
        unknown = sorted(set(roots) - names)
        if missing or unknown:
            raise ValueError("improvement objects and their roots disagree: " + "; ".join(
                part for part in (
                    "no root is bound for " + ", ".join(missing) if missing else "",
                    "no object is declared for " + ", ".join(unknown) if unknown else "") if part))
        return tuple((item, roots[item.object_id]) for item in declared)

    # ------------------------------------------------- the improvement object
    def _object_step(self, round_: int) -> str:
        """The loop step a version is attributed to.

        An accepted evaluation closes the round, so the step that produced the
        version is the experiment-to-observe connection of that round.
        """
        from multivac_rsi.loop_structure import Position, Step
        return Step(round=int(round_), position=Position.EXPERIMENT_TO_OBSERVE).id

    def _commit_object_baseline(self) -> None:
        """Version every declared object before a round has changed it.

        Without a round-zero version the first submission has nothing to be
        compared against, so a part that was already changed before it would
        never be seen as changed.
        """
        if not self.improvement_objects or self.object_ledger is None:
            return
        for declaration, root in self.improvement_objects:
            version = self.object_ledger.commit_boundary(
                declaration, root, produced_by=self._object_step(0), author="host",
                note="declared state before the first round")
            self.monitor.note_gate(
                "object_version", ok=True, round=0, object_id=declaration.object_id,
                version_id=version.version_id, kind=version.manifest.kind.value,
                manifest_digest=version.manifest_digest[:16])

    def _scan_objects(self, attempt_id: str) -> dict[str, Any]:
        """Scan the declared objects and refuse a change the declaration forbids.

        This is the check before an evaluation is accepted: a candidate that
        moved a part outside its declared mutable surface -- the benchmark
        instances, say -- is not the candidate it claims to be, and scoring it
        would produce a number about a different task. The scan is kept until
        the round closes, so the version that is recorded is the state that was
        evaluated and not whatever the workspace holds later.
        """
        from multivac_rsi.improvement_object import (ImprovementObjectError, UNDECLARED_PART,
                                                undeclared_changes)
        if not self.improvement_objects or self.object_ledger is None:
            return {}
        scans: dict[str, Any] = {}
        for declaration, root in self.improvement_objects:
            try:
                manifest = declaration.scan(root)
            except ImprovementObjectError as exc:
                raise EvalBrokerError(
                    f"declared improvement object {declaration.object_id!r} cannot be read: {exc}",
                    "runtime") from exc
            previous = self.object_ledger.latest(declaration.object_id)
            if previous is not None:
                changed = undeclared_changes(declaration, previous.manifest, manifest)
                if changed:
                    # A closed root reports the reserved entry rather than a
                    # part name, so name the paths: "(undeclared) changed" is
                    # not something anyone can act on.
                    paths = (declaration.undeclared_paths(root, limit=8)
                             if UNDECLARED_PART in changed else ())
                    self.monitor.note_gate(
                        "object_undeclared_change", ok=False, attempt_id=attempt_id,
                        object_id=declaration.object_id, parts=list(changed),
                        undeclared_paths=list(paths), against=previous.version_id)
                    raise EvalBrokerError(
                        f"{declaration.object_id!r} changed parts its declaration does not allow "
                        f"changing: {', '.join(changed)} (against {previous.version_id})"
                        + (f"; paths no part declares: {', '.join(paths)}" if paths else ""),
                        "policy")
            scans[declaration.object_id] = (declaration, manifest)
        self._object_scans[attempt_id] = scans
        return scans

    def _commit_objects(self, record: SubmitRecord, projected: Mapping[str, Any]) -> None:
        """Record one version per declared object and bind this score to it.

        A ledger write that fails is noted and does not fail the attempt: the
        evaluation is already measured and billed, and losing the score to keep
        the record would cost more than the record is worth. The journal says
        the version is missing, so the gap is visible rather than silent.
        """
        from multivac_rsi.improvement_object import ImprovementObjectError
        scans = self._object_scans.pop(record.attempt_id, None)
        if not self.improvement_objects or self.object_ledger is None:
            return
        if not scans:
            # A session that resumed did not scan this candidate, and scanning
            # now would record a manifest that is not the one evaluated.
            self.monitor.note_gate("object_version", ok=False, attempt_id=record.attempt_id,
                                   error="no declared-object scan was retained for this candidate")
            return
        step = self._object_step(len(self._history))
        metric = str(projected.get("primary_metric") or "")
        value = projected.get("aggregate")
        scored = not isinstance(value, bool) and isinstance(value, (int, float))
        try:
            versions = {
                object_id: self.object_ledger.add(
                    declaration, manifest, produced_by=step, author="agent",
                    note=record.changed_surface or "").version_id
                for object_id, (declaration, manifest) in scans.items()}
            if metric and scored:
                for version_id in versions.values():
                    self.object_ledger.record_result(
                        version_id, metric=metric, value=float(value),
                        profile_id=str(projected.get("profile_id") or ""), step=step, billed=True,
                        detail={"attempt_id": record.attempt_id, "versions": dict(versions)})
        except (ImprovementObjectError, OSError) as exc:
            self.monitor.note_gate("object_version", ok=False, attempt_id=record.attempt_id,
                                   step=step, error=str(exc))
            return
        self.monitor.note_gate("object_version", ok=True, attempt_id=record.attempt_id, step=step,
                               versions=dict(versions), metric=metric or None,
                               value=float(value) if metric and scored else None)

    def _persist_state(self) -> None:
        """Publish this broker's state: one writer at a time, each staging its own file.

        An Agent that submits in one shell and polls status in another is two
        threads of the gate handler in one process, and three things here were
        written as if there were one:

        * **the payload was built unlocked**, off ``_history``,
          ``_pending_evaluations`` and ``_scores`` while another thread was
          changing them -- a mapping that changes size during iteration raises,
          and the failure surfaces in whichever request happened to be
          persisting rather than in the one that changed anything;
        * **every writer staged to one fixed ``broker_state.json.tmp``**, so two
          writers wrote the same bytes-in-progress and either could rename the
          other's half into place. ``os.replace`` is atomic about the rename, not
          about who wrote what it renames;
        * **nothing reached the disk**, so a state file that had been published
          could come back empty or truncated after a hard kill -- and
          ``_restore_state`` refuses a state file it cannot parse, which turns a
          written file into a lost resume.
        """
        if self._state_path is None:
            return
        with self._state_lock:
            payload = self._state_payload()
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            # This writer's own name. A pid is not unique -- two controllers in
            # different pid namespaces on one node can both be pid 7 -- so the
            # random half is what makes the staged file ours.
            staged = self._state_path.with_name(
                "%s.%d.%s.tmp" % (self._state_path.name, os.getpid(), uuid.uuid4().hex[:12]))
            try:
                with staged.open("w", encoding="utf-8") as stream:
                    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(staged, self._state_path)
            except BaseException:
                staged.unlink(missing_ok=True)
                raise
            try:
                # The rename is what makes the new state the state; without the
                # directory entry on disk a crash can leave the old one.
                handle = os.open(self._state_path.parent, os.O_RDONLY)
                try:
                    os.fsync(handle)
                finally:
                    os.close(handle)
            except OSError:
                # Not every filesystem allows this, and a published state file
                # that is merely not yet durable is still better than refusing
                # to have written it.
                pass

    def _state_payload(self) -> dict[str, Any]:
        """What :meth:`_persist_state` publishes. Called with ``_state_lock`` held."""
        return {
            "schema": "multivac_rsi.eval_broker_state.v2",
            "started_at_wall": self._started_at_wall,
            "saw_last_result": self._saw_last_result,
            "history": [
                {
                    "attempt_id": r.attempt_id,
                    "kind": r.kind,
                    "payload_sha256": r.payload_sha256,
                    "saw_last_result": r.saw_last_result,
                    "rationale": r.rationale,
                    "changed_surface": r.changed_surface,
                    "answers": dict(r.answers),
                    "candidate_ref": dict(r.candidate_ref) if r.candidate_ref else None,
                    "payload_path": r.payload_path,
                    "parent_attempt_ids": list(getattr(r, "parent_attempt_ids", ()) or ()),
                    "branch_path": str(getattr(r, "branch_path", "") or ""),
                }
                for r in self._history
            ],
            "last_result": self._last_result,
            "scores": dict(self._scores),
            "selected_attempt_id": self._selected_attempt_id,
            "target_attempt_id": self._target_attempt_id,
            "references": {rid: {"path": str(path), "candidate_sha256": digest,
                "attempt_id": self._reference_attempts.get(rid)} for rid, (path, digest) in self._reference_candidates.items()},
            "reference_evaluations": {aid: {"reference_id": entry["reference_id"],
                "candidate_sha256": entry["candidate_sha256"], "handle": {"id": entry["handle"].id,
                "backend": entry["handle"].backend, "run_dir": str(entry["handle"].run_dir)}}
                for aid, entry in self._pending_evaluations.items() if entry.get("reference_id")
                and self._reference_attempts.get(entry["reference_id"]) == aid},
            "candidate_evaluations": {aid: {"record": asdict(entry["record"]),
                "handle": {"id": entry["handle"].id, "backend": entry["handle"].backend,
                           "run_dir": str(entry["handle"].run_dir)}}
                for aid, entry in self._pending_evaluations.items() if not entry.get("reference_id")
                and not any(record.attempt_id == aid for record in self._history)
                and not (entry.get("finalized")
                         and entry.get("terminal_state") in {"failed", "rejected", "cancelled"})},
            "submission_outcomes": dict(self._submission_outcomes),
            "reference_failures": {rid: dict(tally) for rid, tally in sorted(self._reference_failures.items())},
            "research_stopped": dict(self._research_stopped) if self._research_stopped else None,
            "retired_reference_attempts": sorted(self._retired_reference_attempts | {
                aid for aid, entry in self._pending_evaluations.items() if entry.get("reference_id")
                and self._reference_attempts.get(entry["reference_id"]) != aid}),
            "replicates": {aid: [dict(r) for r in reps] for aid, reps in self._replicates.items()},
            "duplicate_of": dict(self._duplicate_of),
            "attempt_metrics": {aid: dict(m) for aid, m in self._attempt_metrics.items()},
        }

    def _restore_state(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            raise EvalBrokerError("saved broker state is missing; cannot resume", "runtime")
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or legacy_identifiers.current(raw.get("schema")) != "multivac_rsi.eval_broker_state.v2":
                raise ValueError("unsupported broker state schema")
            started = raw["started_at_wall"]
            if isinstance(started, bool) or not isinstance(started, (int, float)) or not math.isfinite(started) or started <= 0:
                raise ValueError("invalid persisted start time")
            if not isinstance(raw["saw_last_result"], bool) or not isinstance(raw["history"], list):
                raise ValueError("invalid persisted history")
            history: list[SubmitRecord] = []
            seen: set[str] = set()
            for item in raw["history"]:
                if not isinstance(item, dict):
                    raise ValueError("invalid attempt record")
                for key in ("attempt_id", "kind", "payload_sha256"):
                    if not isinstance(item[key], str) or not item[key]:
                        raise ValueError("invalid attempt identity")
                if item["attempt_id"] in seen or not re.fullmatch(r"[0-9a-f]{64}", item["payload_sha256"]):
                    raise ValueError("duplicate attempt or invalid digest")
                seen.add(item["attempt_id"])
                if not isinstance(item["saw_last_result"], bool):
                    raise ValueError("invalid feedback observation flag")
                if not isinstance(item["answers"], dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in item["answers"].items()):
                    raise ValueError("invalid saved answers")
                for key in ("rationale", "changed_surface"):
                    if not isinstance(item[key], str):
                        raise ValueError("invalid attempt metadata")
                if item["candidate_ref"] is not None and not isinstance(item["candidate_ref"], dict):
                    raise ValueError("invalid candidate reference")
                if item["payload_path"] is not None and not isinstance(item["payload_path"], str):
                    raise ValueError("invalid payload path")
                history.append(
                    SubmitRecord(
                        attempt_id=str(item["attempt_id"]),
                        kind=str(item["kind"]),
                        payload_sha256=str(item["payload_sha256"]),
                        saw_last_result=bool(item.get("saw_last_result")),
                        rationale=str(item.get("rationale") or ""),
                        changed_surface=str(item.get("changed_surface") or ""),
                        answers={str(k): str(v) for k, v in dict(item.get("answers") or {}).items()},
                        candidate_ref=(dict(item["candidate_ref"]) if isinstance(item.get("candidate_ref"), Mapping) else None),
                        payload_path=(None if item.get("payload_path") is None else str(item["payload_path"])),
                        parent_attempt_ids=tuple(str(x) for x in (item.get("parent_attempt_ids") or ())),
                        branch_path=str(item.get("branch_path") or ""),
                    )
                )
            last_result = raw["last_result"]
            selected = raw["selected_attempt_id"]
            if last_result is not None and not isinstance(last_result, dict):
                raise ValueError("invalid saved feedback")
            if selected is not None and not isinstance(selected, str):
                raise ValueError("selected attempt is not in saved history")
            target = raw.get("target_attempt_id")
            if target is not None and target not in {record.attempt_id for record in history}:
                raise ValueError("score target attempt is not in saved history")
            if raw["saw_last_result"] and last_result is None:
                raise ValueError("observed feedback is missing")
            for key in ("references", "reference_evaluations", "candidate_evaluations"):
                if not isinstance(raw.get(key, {}), dict):
                    raise ValueError("invalid reference state")
            references: dict[str, tuple[Path, str]] = {}
            reference_attempts: dict[str, str] = {}
            handles: dict[str, tuple[Any, str, str]] = {}
            from multivac_rsi.evaluation_backend import EvaluationHandle
            for rid, reference in raw.get("references", {}).items():
                if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
                    raise ValueError("invalid reference descriptor")
                path = Path(reference["path"])
                digest = reference["candidate_sha256"]
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("invalid reference digest")
                root = (self._state_path.parent / "frozen_candidates").resolve()
                if not path.resolve().is_relative_to(root) or payload_digest(kind=str(self.evaluation_target["candidate_kind"]), answers={}, path=path) != digest:
                    raise EvalBrokerError("saved reference candidate integrity mismatch", "runtime")
                references[rid] = (path, digest)
                aid = reference.get("attempt_id")
                if aid is not None:
                    if not isinstance(aid, str) or not aid or aid in seen or aid in reference_attempts.values():
                        raise ValueError("invalid reference attempt identity")
                    reference_attempts[rid] = aid
            if selected is not None and selected not in seen and selected not in reference_attempts.values():
                raise ValueError("selected attempt is not in saved history")
            for aid, saved in raw.get("reference_evaluations", {}).items():
                if not isinstance(saved, dict) or not isinstance(saved.get("handle"), dict):
                    raise ValueError("invalid saved reference handle")
                rid = saved["reference_id"]
                if not isinstance(rid, str) or reference_attempts.get(rid) != aid or saved["candidate_sha256"] != references[rid][1]:
                    raise ValueError("reference handle identity mismatch")
                descriptor = saved["handle"]
                if any(not isinstance(descriptor[key], str) or not descriptor[key] for key in ("id", "backend", "run_dir")):
                    raise ValueError("invalid handle identity")
                handle = EvaluationHandle(descriptor["id"], descriptor["backend"], Path(descriptor["run_dir"]))
                if not handle.run_dir.resolve().is_relative_to((self._state_path.parent / "evaluation_runs").resolve()):
                    raise EvalBrokerError("saved reference handle is outside this run", "runtime")
                handles[aid] = (handle, rid, saved["candidate_sha256"])
            if set(reference_attempts.values()) != set(handles):
                raise ValueError("saved reference evaluation handle is missing")
            from multivac_rsi.attempt_disposition import written_off
            written_off_ids = written_off(self._state_path.parent)
            candidates: dict[str, tuple[Any, SubmitRecord]] = {}
            for aid, saved in raw.get("candidate_evaluations", {}).items():
                if aid in written_off_ids:
                    # Written off on resume (e.g. reason="abandoned_on_resume"):
                    # burn its attempt id in _claimed_attempt_ids ONLY, never
                    # reattach into _pending_evaluations and never deduct from
                    # max_attempts quota.
                    if not isinstance(aid, str) or not aid or aid in seen or aid in handles:
                        raise ValueError("written-off candidate attempt identity mismatch")
                    continue
                if not isinstance(saved, dict) or not isinstance(saved.get("record"), dict) or not isinstance(saved.get("handle"), dict):
                    raise ValueError("invalid saved candidate evaluation")
                rec_dict = dict(saved["record"])
                if "parent_attempt_ids" in rec_dict and isinstance(rec_dict["parent_attempt_ids"], list):
                    rec_dict["parent_attempt_ids"] = tuple(str(x) for x in rec_dict["parent_attempt_ids"])
                record = SubmitRecord(**rec_dict)
                if aid != record.attempt_id or aid in seen or aid in handles:
                    raise ValueError("candidate attempt identity mismatch")
                if not isinstance(record.kind, str) or not record.kind or not isinstance(record.payload_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", record.payload_sha256):
                    raise ValueError("invalid candidate identity")
                if not isinstance(record.saw_last_result, bool) or not isinstance(record.answers, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in record.answers.items()):
                    raise ValueError("invalid candidate feedback or answers")
                if any(not isinstance(value, str) for value in (record.rationale, record.changed_surface)) or record.payload_path is not None and not isinstance(record.payload_path, str):
                    raise ValueError("invalid candidate metadata")
                if record.candidate_ref is not None and not isinstance(record.candidate_ref, dict):
                    raise ValueError("invalid saved candidate reference")
                frozen = (record.candidate_ref or {}).get("frozen_path")
                path = Path(frozen) if isinstance(frozen, str) else None
                if path is not None and not path.resolve().is_relative_to((self._state_path.parent / "frozen_candidates").resolve()):
                    raise ValueError("saved candidate is outside frozen run storage")
                if record.payload_path is not None and path is None:
                    raise ValueError("saved candidate lacks frozen path")
                # No ``released`` excuse here, unlike the checkpoint reader
                # above: this loop reads ``candidate_evaluations``, and the
                # weight retention budget cannot have given one of those up.
                # An entry leaves this dict when its result settles (measured:
                # empty after three settled rounds of the native resume
                # fixture), and an entry still in it is not in ``scores``,
                # which is exactly what makes its candidate
                # ``unsettled_evaluation`` and unevictable
                # (:data:`multivac_rsi.weight_sets.PROTECTIONS`). If settled
                # entries are ever kept, the red appears here and this is the
                # reading to revisit -- not a digest to stop checking.
                if payload_digest(kind=record.kind, answers=record.answers, path=path) != record.payload_sha256:
                    raise ValueError("saved candidate digest differs")
                descriptor = saved["handle"]
                if any(not isinstance(descriptor[key], str) or not descriptor[key] for key in ("id", "backend", "run_dir")):
                    raise ValueError("invalid candidate handle")
                handle = EvaluationHandle(descriptor["id"], descriptor["backend"], Path(descriptor["run_dir"]))
                if handle.run_dir.resolve() != (self._state_path.parent / "evaluation_runs" / aid).resolve():
                    raise ValueError("candidate handle directory mismatch")
                candidates[aid] = (handle, record)
            retired = raw.get("retired_reference_attempts", [])
            if not isinstance(retired, list) or any(not isinstance(aid, str) or not re.fullmatch(r"ref-[A-Za-z0-9_.-]+", aid) for aid in retired) or len(set(retired)) != len(retired):
                raise ValueError("invalid retired reference identity")
            if set(retired) & (seen | set(handles) | set(candidates)):
                raise ValueError("retired reference collides with active attempt")
            # Old snapshots did not persist pending candidates. Refuse an
            # incomplete restoration instead of losing the reservation or
            # starting the evaluator again. Migration requires explicit proof.
            evaluation_root = self._state_path.parent / "evaluation_runs"
            # An attempt a resume wrote off is explained: its directory is there
            # because a controller was killed between ``backend.evaluate``
            # creating it and the next state write, and
            # ``heval/attempt_disposition.jsonl`` records that decision, who
            # made it and when. Without this, the run a resume exists to rescue
            # is the run this rule refuses. The id is still burned: it joins
            # ``known``, which seeds ``_claimed_attempt_ids`` below, so nothing
            # can submit under it again -- a re-score comes in under a new
            # derived id, as it must, the claim being an exclusive mkdir that
            # nothing removes.
            raw_outcomes = raw.get("submission_outcomes")
            restored_outcomes = {
                aid: cause for aid, cause in raw_outcomes.items()
                if isinstance(aid, str) and cause in ("refused", "failed", "cancelled")
            } if isinstance(raw_outcomes, dict) else {}
            known = seen | set(handles) | set(candidates) | set(retired) | written_off_ids | set(restored_outcomes)
            if evaluation_root.exists() and any(path.is_dir() and path.name not in known for path in evaluation_root.iterdir()):
                raise ValueError("evaluation directory has no saved attempt identity")
            failures = raw.get("reference_failures") or {}
            stopped = raw.get("research_stopped")
            if (not isinstance(failures, dict) or any(rid not in references or not isinstance(tally, dict)
                                                      for rid, tally in failures.items())
                    or (stopped is not None and (not isinstance(stopped, dict)
                                                 or stopped.get("stop") != REFERENCE_FAILED_STOP))):
                raise ValueError("invalid reference failure count")
            # Validate primitive state before changing counters or reattaching a
            # backend. Corruption must never silently become a fresh session.
            self._started_at_wall = float(started)
            self._saw_last_result = raw["saw_last_result"]
            self._history = history
            self._last_result = last_result
            raw_scores = raw.get("scores")
            self._scores = {aid: float(value) for aid, value in raw_scores.items()
                            if isinstance(aid, str) and isinstance(value, (int, float))
                            and not isinstance(value, bool)} if isinstance(raw_scores, dict) else {}
            raw_reps = raw.get("replicates")
            self._replicates = (
                {str(k): [dict(x) for x in v if isinstance(x, Mapping)] for k, v in raw_reps.items() if isinstance(v, list)}
                if isinstance(raw_reps, Mapping)
                else {}
            )
            raw_dup = raw.get("duplicate_of")
            self._duplicate_of = (
                {str(k): str(v) for k, v in raw_dup.items() if isinstance(v, str)}
                if isinstance(raw_dup, Mapping)
                else {}
            )
            raw_am = raw.get("attempt_metrics")
            self._attempt_metrics = (
                {str(k): dict(v) for k, v in raw_am.items() if isinstance(v, Mapping)}
                if isinstance(raw_am, Mapping)
                else {}
            )
            self._selected_attempt_id = selected
            self._target_attempt_id = target
            self._reference_candidates = references
            self._reference_attempts = reference_attempts
            self._retired_reference_attempts = set(retired)
            self._reference_failures = {rid: dict(tally) for rid, tally in failures.items()}
            self._research_stopped = dict(stopped) if stopped else None
            self._submission_outcomes = restored_outcomes
            for aid, (handle, rid, digest) in handles.items():
                # The bridge explicitly refuses a running resume. Never start
                # another evaluation just because the observer restarted.
                self._resume_evaluation(aid, handle)
                self._pending_evaluations[aid] = {"handle":handle, "reference_id":rid,
                    "candidate_sha256":digest, "finalized":False, "error":None}
            for aid, (handle, record) in candidates.items():
                if aid in written_off_ids:
                    # A resume wrote this attempt off (``attempt_disposition``).
                    # It is the commonest shape of all: ``_submit_attempt``
                    # persists the candidate the moment the evaluator is handed
                    # it, so a controller killed during a 2.5 hour evaluation
                    # leaves one saved and still running -- and the bridge
                    # refuses to restore a running evaluation unless the backend
                    # declares ``resume_running`` -- which almost none does
                    # (``ai4ai_dpo_evaluation`` is the one, and only when its
                    # own option selects it; a backend that does declare it is
                    # reattached above and never reaches this branch).
                    # Restoring it is impossible; refusing the whole session over it threw
                    # away the other twenty-nine attempts. So it is not
                    # reattached and not reserved -- the quota slot it never
                    # spent is free again -- while its id stays claimed, so
                    # nothing can be submitted under it.
                    continue
                self._resume_evaluation(aid, handle)
                self._pending_evaluations[aid] = {"record":record, "handle":handle,
                    "finalized":False, "error":None}
            self._claimed_attempt_ids.update(known)
            ledger_path = self._state_path.parent.parent / "ledger.jsonl"
            if ledger_path.is_file() and (
                self.paused_wall_s is None or self.extend_wall_s is None or self.extend_attempts is None
            ):
                try:
                    from multivac_rsi.budget import resume_adjustments_from_ledger
                    adj = resume_adjustments_from_ledger(ledger_path)
                    self.apply_resume_adjustments(
                        paused_wall_s=float(adj["paused_wall_s"]) if self.paused_wall_s is None else None,
                        extend_wall_s=float(adj["extend_wall_s"]) if self.extend_wall_s is None else None,
                        extend_attempts=int(adj["extend_attempts"]) if self.extend_attempts is None else None,
                    )
                except Exception:  # noqa: BLE001 - ledger integrity is validated by Budget.resume
                    pass
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise EvalBrokerError("saved broker state cannot be restored", "runtime") from exc

    def task_view(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._reject_profile_path(req)
        if self.profile is None or self._external_evaluation:
            target = self.evaluation_target
            visible = {key: target[key] for key in ("config_id", "modality", "suite", "split", "candidate_kind", "feedback", "backend_api_version", "execution_mode") if key in target}
            visible["metrics"] = [
                {key: goal[key] for key in ("id", "direction", "weight", "target", "minimum_delta") if key in goal}
                for goal in target.get("metrics", ()) if isinstance(goal, Mapping) and goal.get("public", True)
            ]
            if self.monitor.rules.required_submission_fields:
                visible['required_submission_fields']=list(self.monitor.rules.required_submission_fields)
            baseline = target.get("baseline", {})
            if isinstance(baseline, Mapping) and baseline.get("reference_id"):
                visible["baseline"] = {key: baseline[key] for key in ("reference_id", "required", "comparison", "metric") if key in baseline}
            return visible

    def _run_root(self) -> Path:
        """The root of this broker's own trees: receipts, claims, frozen candidates.

        The state file sits at that root, so its directory *is* the root; a
        broker opened without one keeps them beside the workspace. Nine sites
        spelled this out in two ways, which is one spelling too many to keep
        checking, and the restore invariants deliberately keep their own
        explicit ``self._state_path.parent``: they may only run with a state
        file, so falling back to the workspace there would weaken them.
        """
        return self._state_path.parent if self._state_path is not None else self.workroot

    def _evaluation_run_dir(self, attempt_id: str) -> Path:
        """Where one *billed* attempt's evaluation receipts go.

        ``_restore_state`` requires every directory here to carry a saved
        attempt identity, so nothing without one may be written here.
        """
        return self._run_root() / "evaluation_runs" / attempt_id

    def _validate_handle(self, aid, handle, run_dir=None):
        from multivac_rsi.evaluation_backend import validate_evaluation_handle
        return validate_evaluation_handle(handle, backend_name=self._evaluation_capabilities.name,
                                          run_dir=self._evaluation_run_dir(aid)
                                          if run_dir is None else Path(run_dir))

    def _resume_evaluation(self, aid, handle, run_dir=None):
        from multivac_rsi.evaluation_backend import EvaluationObservationError
        if self._evaluation_capabilities is None or self.evaluation_backend is None:
            # A saved pending evaluation and no asynchronous backend to hand it
            # back to. Found while pinning what a resume does with one: the
            # handle check read ``None.name`` and the restore died of an
            # AttributeError instead of refusing.
            raise EvalBrokerError("saved evaluation cannot be resumed: this session has no "
                                  "asynchronous evaluation backend", "runtime")
        self._validate_handle(aid, handle, run_dir)
        restored = self.evaluation_backend.resume(handle)
        if restored != handle:
            raise EvaluationObservationError('resume must reattach the original evaluation handle')

    @staticmethod
    def _observe_evaluation(entry, status):
        from multivac_rsi.evaluation_backend import validate_evaluation_status
        observed = validate_evaluation_status(status, entry['handle'], previous=entry.get('last_status'))
        entry['last_status'] = observed
        return observed
    def bind_reference(self, reference_id: str, source: Path) -> Path:
        """Host initialization freezes a configured reference without scoring it.

        Any reference the configuration declares may be bound: the evaluation's
        own ``baseline.reference_id`` and each of :attr:`declared_references`.
        Binding one is not comparing with it -- candidates still wait for, and
        gain over, the baseline alone; the journal row says which one that is.
        """
        baseline = self.evaluation_target.get("baseline", {})
        compared = baseline.get("reference_id") if isinstance(baseline, Mapping) else None
        if reference_id != compared and reference_id not in self.declared_references:
            raise EvalBrokerError("reference is not declared by evaluation configuration", "policy")
        if reference_id in self._reference_candidates:
            if self._resume:
                return self._reference_candidates[reference_id][0]
            raise EvalBrokerError("reference is already bound", "policy")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", reference_id):
            raise EvalBrokerError("reference_id must be a safe single identifier", "policy")
        if self.evaluation_backend is None or self.artifact_adapter is None:
            raise EvalBrokerError("reference requires lifecycle backend and artifact freezer", "policy")
        source = Path(source).resolve()
        reference_root = self.workroot.resolve() if source.is_relative_to(self.workroot.resolve()) else source.parent
        frozen = self.artifact_adapter.freeze(source, metadata={"reference_id": reference_id,"source_root":str(reference_root),
                                                                "snapshot_excludes": CANDIDATE_SNAPSHOT_EXCLUDES})
        path = self._frozen_candidate_path("reference-" + reference_id, source, frozen)
        if path is None or path == source:
            raise EvalBrokerError("reference was not frozen into Host storage", "runtime")
        digest = payload_digest(kind=str(self.evaluation_target["candidate_kind"]), answers={}, path=path)
        self._reference_candidates[reference_id] = (path, digest)
        self._persist_state()
        self.monitor.note_gate("reference_bound", ok=True, reference_id=reference_id, candidate_sha256=digest,
                               comparison_baseline=reference_id == compared)
        return path

    def submit_reference(self, req: Mapping[str, Any], *, requester: Requester = Requester.HOST) -> dict[str, Any]:
        """Agent requests a fixed reference by opaque ID, never by Host path."""
        if set(req) - {"reference_id", "retry_failed", "op", "gate_token"}:
            raise EvalBrokerError("reference request accepts only reference_id and retry_failed", "policy")
        retry_failed = req.get("retry_failed", False)
        if not isinstance(retry_failed, bool):
            raise EvalBrokerError("retry_failed must be boolean", "policy")
        if requester is Requester.AGENT:
            self._after_selection("evaluating a reference")
        rid = str(req.get("reference_id") or "")
        if rid not in self._reference_candidates:
            raise EvalBrokerError("unknown evaluation reference_id", "policy")
        with self._evaluation_result_lock:
            previous = self._reference_attempts.get(rid)
            if previous:
                status = self.attempt_status({"attempt_id": previous})
                if status["status"] == "completed":
                    # A success resets the reference's failure count.
                    self._reference_failures.pop(rid, None)
                if retry_failed and status["status"] == "failed":
                    refused = self._count_reference_failure(rid, previous)
                    if refused:
                        reason, code, retry_after_s = refused
                        error = EvalBrokerError(reason, code)
                        # How long until the spacing admits it (None: it never will);
                        # what a Host-side retry loop waits on, never the text.
                        error.retry_after_s = retry_after_s
                        raise error
                if not retry_failed or status["status"] not in {"failed", "cancelled"}:
                    response = {**status, "accepted": True, "reference_id": rid}
                    if (status["status"] in {"failed", "cancelled"} and self._research_stopped is not None
                            and self._research_stopped.get("reference_id") == rid):
                        response["next_step"] = self._research_stopped_reason()
                    elif status["status"] in {"failed", "cancelled"}:
                        response["next_step"] = _retry_reference_hint(rid, status["status"])
                    elif status["status"] == "rejected":
                        # ``retry_failed`` lands here on purpose: a rejected
                        # reference is not retried, so no second evaluator lease
                        # is spent recomputing a receipt that will be refused again.
                        response["next_step"] = _rejected_reference_hint(rid)
                    return response
            # Reference scoring consumes wall time/compute, but no trained attempt.
            elapsed = max(0.0, time.time() - self._started_at_wall) if self._resume else time.monotonic() - self._started_at
            reason = self._operator_closed() or self.iteration_stop.reject_submit(
                completed_attempts=0, elapsed_s=elapsed,
                target_reached=self._target_attempt_id is not None)
            if reason:
                raise EvalBrokerError(reason, "budget")
            path, digest = self._reference_candidates[rid]
            if payload_digest(kind=str(self.evaluation_target["candidate_kind"]), answers={}, path=path) != digest:
                raise EvalBrokerError("bound reference content changed", "runtime")
            aid = "ref-" + uuid.uuid4().hex
            effective_repeats = self._effective_repeats()
            target = thaw_json(self.evaluation_target)
            ref_ctx = {"attempt_id": aid, "candidate_sha256": digest,
                       "purpose": "reference", "reference_id": rid, "requester": requester.value}
            if effective_repeats > 1:
                ref_ctx["repeats_per_task"] = effective_repeats
                target["repeats_per_task"] = effective_repeats
            target["execution_context"] = ref_ctx
            handle = self.evaluation_backend.evaluate(path, target,
                                                      run_dir=self._evaluation_run_dir(aid))
            self._validate_handle(aid, handle)
            self._pending_evaluations[aid] = {"handle": handle, "reference_id": rid,
                "candidate_sha256": digest, "finalized": False, "error": None}
            self._reference_attempts[rid] = aid
            self._persist_state()
            self.monitor.note_gate("reference_requested", ok=True, requester=requester.value, reference_id=rid,
                                   attempt_id=aid, evaluation_handle=handle.id, candidate_sha256=digest)
            return {"attempt_id": aid, "accepted": True, "reference_id": rid,
                    "status": self.attempt_status({"attempt_id": aid})["status"], "evaluation_handle": handle.agent_projection()}

    def _count_reference_failure(self, reference_id: str, attempt_id: str) -> tuple[str, str, float | None] | None:
        """Count one failed reference evaluation; ``(refusal, code, retry_after_s)`` when a retry may not go ahead now.

        Called when ``retry_failed`` asks for the reference again, with the
        attempt that failed. The key is the failure's class -- its kind, whether
        it is retryable, and the adapter's code -- never its text, which carries
        ids and times. The same key as the failure counted before it is one
        more in a row; another key starts again at one. The same attempt asked
        about again counts once, so a retry refused for coming early is not
        counted. The count is part of the saved state.

        A deterministic failure (not retryable) at :data:`REFERENCE_FAILURE_CAP`
        in a row ends the session. Every failure, deterministic or not, spaces
        the next retry by :data:`REFERENCE_RETRY_SPACING_S`.
        """
        entry = self._pending_evaluations.get(attempt_id) or {}
        failure = getattr(entry.get("last_status"), "failure", None)
        ended_at = getattr(entry.get("last_status"), "ended_at", None)
        # A failure the broker raised over a backend-``completed`` evaluation
        # (a reference that measured no unit) has no backend failure to read;
        # the broker's own class for it is set where it refused.
        key = list(entry.get("failure_key") or
                   [getattr(failure, "kind", None), getattr(failure, "retryable", None), getattr(failure, "code", None)])
        tally = self._reference_failures.get(reference_id) or {}
        now = self._clock()
        if tally.get("attempt_id") == attempt_id:
            count, failed_at = int(tally.get("count") or 1), float(tally.get("failed_at") or now)
        else:
            count = int(tally.get("count") or 0) + 1 if tally.get("key") == key else 1
            # Spaced from when the evaluation failed, not from when the retry
            # is asked: an Agent that waited the spacing out is not refused.
            failed_at = float(ended_at) if isinstance(ended_at, (int, float)) and ended_at <= now else now
            self._reference_failures[reference_id] = {"key": key, "count": count, "attempt_id": attempt_id,
                                                      "failed_at": failed_at}
            self._persist_state()
        deterministic = key[1] is False
        if deterministic and count >= REFERENCE_FAILURE_CAP and self._research_stopped is None:
            self._research_stopped = {"stop": REFERENCE_FAILED_STOP, "reference_id": reference_id,
                                      "failures": count, "failure": key[0], "code": key[2],
                                      "attempt_id": attempt_id}
            self.monitor.note_gate(REFERENCE_FAILED_STOP, ok=False, reference_id=reference_id,
                                   failures=count, failure=key[0], code=key[2], attempt_id=attempt_id)
            self._persist_state()
        if self._research_stopped is not None and self._research_stopped.get("reference_id") == reference_id:
            return self._research_stopped_reason(), "budget", None
        spacing = REFERENCE_RETRY_SPACING_S[min(count, len(REFERENCE_RETRY_SPACING_S)) - 1]
        if now < failed_at + spacing:
            at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(failed_at + spacing))
            return (f"the {reference_id} reference evaluation failed {count} time(s) in a row the same way; "
                    f"wait until {at} ({int(spacing)} s after the last failure) before requesting it again "
                    f"with retry_failed", "policy", failed_at + spacing - now)
        return None

    def _research_stopped_reason(self) -> str:
        stopped = self._research_stopped or {}
        return (f"{REFERENCE_FAILED_STOP}: the {stopped.get('reference_id')} reference evaluation failed "
                f"{stopped.get('failures')} times in a row with the same failure, so it is not requested "
                f"again and this session ends at the end of this turn; the failure is the evaluator's "
                f"and is retained by the Host for the operator")

    def adopt_reference(self, reference_id: str, evidence: Path) -> Path:
        """Take over a completed reference evaluation retained at a run node.

        ``evidence`` holds the node's ``backend_state.json`` (and the
        evaluator's ``receipt.json``). They must describe exactly the
        evaluation this run would request now: the same target, evaluator and
        frozen reference. The state is re-homed under this run's evaluation
        directory and restored through the backend, as a resumed run restores
        it, so the Agent observes the same attempt, timing and metrics. The
        original files are kept under ``adopted/``. Returns the evaluation
        directory.
        """
        from multivac_rsi.adapters import EvaluationReceipt
        from multivac_rsi.evaluation_backend import (API_VERSION, STATE_VERSION, EvaluationExecutionError,
                                                EvaluationHandle, _digest, validate_evaluation_receipt)
        evidence = Path(evidence)
        with self._evaluation_result_lock:
            if reference_id not in self._reference_candidates:
                raise EvalBrokerError("unknown evaluation reference_id", "policy")
            if reference_id in self._reference_attempts:
                raise EvalBrokerError("reference was already requested in this run", "policy")
            if self.evaluation_backend is None or self._state_path is None:
                raise EvalBrokerError("adopting a reference requires a lifecycle backend and retained state", "policy")
            try:
                original = (evidence / "backend_state.json").read_text(encoding="utf-8")
                document = json.loads(original)
                digest = document.pop("sha256")
                if digest != _digest(document):
                    raise ValueError("evaluation state integrity mismatch")
                if ((legacy_identifiers.current(document["schema_version"]), legacy_identifiers.current(document["state_schema_version"]), document["state"])
                        != (API_VERSION, STATE_VERSION, "completed") or not isinstance(document["receipt"], dict)):
                    raise ValueError("node reference is not a completed evaluation")
                context = document["target"]["execution_context"]
                aid = context["attempt_id"]
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise EvalBrokerError("node reference evidence cannot be adopted", "runtime") from error
            if not isinstance(aid, str) or not re.fullmatch(r"ref-[0-9a-f]{32}", aid) or aid in self._claimed_attempt_ids:
                raise EvalBrokerError("node reference attempt identity is invalid here", "runtime")
            if document["backend"] != self._evaluation_capabilities.name:
                raise EvalBrokerError("node reference was evaluated by a different backend", "policy")
            _path, candidate = self._reference_candidates[reference_id]
            expected = thaw_json(self.evaluation_target)
            expected["execution_context"] = {"attempt_id": aid, "candidate_sha256": candidate, "purpose": "reference",
                                             "reference_id": reference_id, "requester": context.get("requester")}
            if (context.get("requester") not in {item.value for item in Requester}
                    or document["target"] != expected or document["target_sha256"] != _digest(expected)):
                raise EvalBrokerError("node reference was evaluated under a different target or reference", "policy")
            try:
                validate_evaluation_receipt(EvaluationReceipt(**document["receipt"]), expected, candidate_sha256=candidate)
            except (EvaluationExecutionError, TypeError) as error:
                raise EvalBrokerError("node reference receipt is invalid for this run", "policy") from error
            root = self._evaluation_run_dir(aid)
            source = document["run_dir"]
            def rehome(value):
                if isinstance(value, str) and (value == source or value.startswith(source + "/")):
                    return str(root) + value[len(source):]
                return value
            root.mkdir(parents=True)
            (root / "adopted").mkdir()
            (root / "adopted/backend_state.json").write_text(original, encoding="utf-8")
            document["run_dir"] = str(root)
            document["receipt"]["artifact"] = rehome(document["receipt"].get("artifact"))
            document["sha256"] = _digest(document)
            if (evidence / "receipt.json").is_file():
                text = (evidence / "receipt.json").read_text(encoding="utf-8")
                (root / "adopted/receipt.json").write_text(text, encoding="utf-8")
                receipt = json.loads(text)
                receipt["artifact"] = rehome(receipt.get("artifact"))
                (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            (root / "backend_state.json").write_text(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n",
                                                     encoding="utf-8")
            handle = EvaluationHandle(document["id"], document["backend"], root)
            self._resume_evaluation(aid, handle)
            self._pending_evaluations[aid] = {"handle": handle, "reference_id": reference_id,
                                              "candidate_sha256": candidate, "finalized": False, "error": None}
            self._reference_attempts[reference_id] = aid
            self._claimed_attempt_ids.add(aid)
            self._persist_state()
            self.monitor.note_gate("reference_adopted", ok=True, reference_id=reference_id, attempt_id=aid,
                                   evaluation_handle=handle.id, candidate_sha256=candidate, source_state_sha256=digest)
            if self.attempt_status({"attempt_id": aid})["status"] != "completed":
                raise EvalBrokerError("adopted reference did not restore as completed", "runtime")
            return root

    def shift_start(self, offset_s: float) -> None:
        """Count a phase this session continues from (a run node's) as already elapsed."""
        if type(offset_s) not in (int, float) or not math.isfinite(offset_s) or offset_s < 0:
            raise ValueError("start offset must be a finite nonnegative number")
        self._started_at -= offset_s
        self._started_at_wall -= offset_s
        self._persist_state()

    def reference_evidence(self) -> dict[str, dict[str, Any]]:
        """Completed reference evaluations and where their retained evidence is."""
        evidence = {}
        for rid, aid in sorted(self._reference_attempts.items()):
            if self.attempt_status({"attempt_id": aid})["status"] == "completed":
                evidence[rid] = {"attempt_id": aid, "candidate_sha256": self._reference_candidates[rid][1],
                                 "evaluation_dir": self._pending_evaluations[aid]["handle"].run_dir}
        return evidence

    def submit_attempt(self, req: Mapping[str, Any], *, requester: Requester = Requester.HOST,
                       designated: "DesignatedCandidate | None" = None) -> dict[str, Any]:
        """The one way a score is issued, at any level and on any set.

        ``designated`` names a candidate another session already measured, and
        is the final/sealed protocol's submission (:meth:`open_final`). It is a
        keyword argument and not a request key on purpose: the Agent reaches
        this method through ``agent_gate``, which passes a request mapping and
        nothing else, so an Agent cannot designate a candidate at all.
        """
        if set(req)&{'artifact_ref','candidate_ref','artifact_binding'}:
            raise EvalBrokerError('raw candidate artifact references are not an Agent submission source','policy')
        if designated is not None:
            return self._submit_designated(req, designated, requester=requester)
        if self.final_protocol:
            raise EvalBrokerError(
                "a final/sealed session measures a designated candidate; it has no Agent "
                "workspace to score a submitted path from", "policy")
        return self._submit_attempt(req,requester=requester)

    def submit_artifact(self,req,binding,*,requester=Requester.AGENT):
        """Trusted service-selected artifact; all ordinary evaluation gates still apply."""
        from multivac_rsi.candidate import CandidateArtifactBinding
        if not isinstance(binding,CandidateArtifactBinding) or self.artifact_adapter is None:
            raise EvalBrokerError('evaluation requires a trusted candidate artifact binding','policy')
        if set(req)&{'path','artifact_ref','candidate_ref','artifact_binding'}:
            raise EvalBrokerError('bound candidate cannot be replaced by a request path or reference','policy')
        from multivac_rsi.artifacts import _hash_path
        if (binding.source_path.is_dir()!=binding.artifact.is_dir
                or _hash_path(binding.source_path)!=(binding.artifact.sha256,binding.artifact.size_bytes)):
            raise EvalBrokerError('trusted candidate source differs from its artifact identity','policy')
        return self._submit_attempt(req,requester=requester,binding=binding)

    def _note_declared_not_executed(self) -> None:
        """Record which declared evaluator products this build does not perform.

        ``overlap_screen`` and ``refuse_cross_mode`` are accepted by the level
        loader, declared by the built-in ``gate`` and ``sealed`` levels and by
        five published algorithm packages, and called by nothing. A session that
        says nothing about that leaves a record which reads as though the screen
        had run, so each declaration this session carries gets a row of its own
        naming what is not performed and why (``multivac_rsi.eval_levels``
        ``NOT_EXECUTED``).
        """
        monitor = getattr(self, "monitor", None)
        if monitor is None:
            return
        from multivac_rsi.eval_levels import GATE_LEVEL, SEALED_LEVEL, declared_not_executed
        performed = ((SEALED_LEVEL if self.final_protocol else GATE_LEVEL),) + tuple(self.levels)
        for row in declared_not_executed(performed):
            monitor.note_gate("evaluation_product_not_executed", **row)

    @staticmethod
    def _validated_levels(levels: Any) -> tuple[Any, ...]:
        """The extra levels this session performs, checked before anything reads them.

        Only an unbilled level can be added, and the reason is narrow: being
        billed in this broker *is* being in :attr:`_history`, there is no
        second ledger, and only the gate path appends there. A second billed
        level would therefore be billed by nothing, which is the silent version
        of the bug this whole feature exists to prevent.
        """
        from multivac_rsi.eval_levels import GATE_LEVEL, InvocationLevel
        out: list[Any] = []
        for level in tuple(levels or ()):
            if not isinstance(level, InvocationLevel):
                raise ValueError("an invocation level must be an "
                                 "multivac_rsi.eval_levels.InvocationLevel")
            if level.name == GATE_LEVEL.name:
                raise ValueError(
                    "%r is the level this broker already performs; a second level under "
                    "that name would replace it rather than add one" % GATE_LEVEL.name)
            if level.billed:
                raise ValueError(
                    "level %r is billed, and being billed in this broker is being in its "
                    "history, which only the gate path writes; an added level must be "
                    "unbilled" % level.name)
            out.append(level)
        names = [level.name for level in out]
        if len(set(names)) != len(names):
            raise ValueError("two invocation levels share a name")
        return tuple(out)

    def _performed_levels(self) -> dict[str, Any]:
        from multivac_rsi.eval_levels import BUILTIN_LEVELS, GATE_LEVEL
        return {GATE_LEVEL.name: BUILTIN_LEVELS[GATE_LEVEL.name],
                **{level.name: level for level in self.levels}}

    def performed_levels(self) -> dict[str, Any]:
        """The invocation levels this session performs, by name.

        The billed gate the broker has always performed, plus the unbilled
        levels the run declared. This is the mapping a configured loop hands
        its operations (``multivac_rsi.loop_host``), so what an operation may ask
        for and what the session will do are one list read from one place.
        """
        return dict(self._performed_levels())

    def _resolve_invocation_level(self, req: Mapping[str, Any] | None) -> Any:
        """The level a request asks the evaluator to be called at.

        Naming none is the billed round score this broker has always performed,
        so it resolves to ``gate``; that names existing behaviour rather than
        deciding on the caller's behalf. An explicit ``null`` is read the same
        way, because a key set to null is a key that was not set. An empty
        string is not: it is a name, and it is not one of the levels.

        A name that is present and is not one this session performs is refused
        rather than ignored. An unbilled level needs its own receipt tree,
        because :meth:`_restore_state` requires every directory under
        ``evaluation_runs`` to have a saved attempt identity and an unbilled
        call has none -- being billed here *is* being in :attr:`_history`.
        Ignoring the name would bill a probe the caller asked to be free.
        """
        from multivac_rsi.eval_levels import BUILTIN_LEVELS, GATE_LEVEL
        performed = self._performed_levels()
        if req is None or req.get("level") is None:
            return performed[GATE_LEVEL.name]
        raw = req["level"]
        if not isinstance(raw, str):
            raise EvalBrokerError("an invocation level is named by a string", "policy")
        if raw in performed:
            return performed[raw]
        if raw in BUILTIN_LEVELS:
            asked = BUILTIN_LEVELS[raw]
            raise EvalBrokerError(
                "this session performs the %s level(s), whose receipts go to %s; %r is %s "
                "and writes to %r, which this broker does not do"
                % (", ".join(repr(name) for name in performed),
                   ", ".join(repr(level.receipt_root) for level in performed.values()),
                   raw, "billed" if asked.billed else "unbilled", asked.receipt_root),
                "policy")
        raise EvalBrokerError(
            "unknown invocation level %r; the levels are %s"
            % (raw, ", ".join(sorted(set(BUILTIN_LEVELS) | set(performed)))), "policy")

    def _offered_candidates(self, req: Mapping[str, Any] | None, level: Any) -> tuple[Any, ...]:
        """The candidates this call offers, with the level's batch cap in force.

        A call names one candidate unless it offers a ``candidates`` list, and
        only a level that evaluates more than one per call reads such a list --
        at the gate it is refused rather than quietly scored one-at-a-time,
        because a key nobody reads is a rule nobody enforces. ``(None,)``
        means "the one candidate ``path`` already names".
        """
        from multivac_rsi.eval_levels import candidate_batch_refusal
        raw = (req or {}).get("candidates")
        if raw is None:
            offered: tuple[Any, ...] = (None,)
        elif level.billed:
            raise EvalBrokerError(
                "level %r evaluates the one candidate the submission names; a 'candidates' "
                "list is only read by a level that evaluates several per call" % level.name,
                "policy")
        else:
            if (req or {}).get("path") is not None:
                raise EvalBrokerError(
                    "a call offers either one 'path' or a 'candidates' list, not both",
                    "policy")
            if (not isinstance(raw, (list, tuple)) or not raw
                    or any(not isinstance(item, str) or not item.strip() for item in raw)):
                raise EvalBrokerError(
                    "'candidates' is a non-empty list of workspace-relative paths", "policy")
            offered = tuple(item.strip() for item in raw)
        reason = candidate_batch_refusal(level, len(offered))
        if reason:
            error = EvalBrokerError(reason, "policy")
            # An operation that offers a batch this level will not take has
            # mis-sized its own call: this lap cannot proceed, the run can.
            # ``multivac_rsi.loop_runner.LAP_RECOVERABLE`` is the attribute the
            # round loop reads, set here rather than by a shared base class so
            # that this module keeps importing nothing from the runner.
            setattr(error, "lap_recoverable", True)
            raise error
        return offered

    def _probe_log(self, level: Any) -> Path:
        return level.receipt_dir(self._run_root()) / "calls.jsonl"

    def _calls_made(self, level: Any) -> int:
        """How many calls this level has already had, this session or a previous one.

        Read from the level's own log rather than from restored state: a
        resumed session deliberately does not reattach an unbilled evaluation,
        and if the count came from memory a resume would hand back a fresh
        budget.
        """
        log = self._probe_log(level)
        if not log.is_file():
            return 0
        return sum(1 for line in log.read_text(encoding="utf-8").splitlines() if line.strip())

    def _probe_attempt(self, req, *, level, offered, requester, binding=None):
        """Evaluate candidates at an unbilled level, billing none of them.

        Being billed in this broker *is* being in :attr:`_history`: its length
        is what ``completed_attempts``, ``_stop_holds_research_open`` and the
        stop policy read, and there is no second ledger. So this appends
        nothing there, persists no state, and writes nothing under
        ``<broker root>/evaluation_runs`` -- :meth:`_restore_state` requires
        every directory there to carry a saved attempt identity and an unbilled
        call has none. It writes under the level's own receipt root instead,
        which :class:`~multivac_rsi.eval_levels.InvocationLevel` already forces
        outside the official roots, so none of the three restore invariants is
        weakened to make room for it.

        The anti-cheat digest audit is deliberately not run: re-measuring the
        same candidate is what a cheap probe is *for*, and the audit exists to
        catch a billed resubmission. Every other red line still applies.
        """
        import types
        from multivac_rsi.eval_levels import call_budget_refusal, granularity_refusal
        if binding is not None:
            raise EvalBrokerError(
                "the trusted artifact handoff produces a billed candidate; an unbilled "
                "level scores the workspace path it is given", "policy")
        if req.get("attempt_id") is not None:
            raise EvalBrokerError(
                "an unbilled call is not an attempt and does not take an attempt_id; it is "
                "recorded under %r instead" % level.receipt_root, "policy")
        if req.get("async"):
            raise EvalBrokerError(
                "an unbilled level is synchronous: an asynchronous one would have to be "
                "restored, and its tree is deliberately not restored", "policy")
        target_view = types.SimpleNamespace(
            id=str(self.evaluation_target.get("id") or self.evaluation_target.get("config_id") or ""),
            feedback=str(self.evaluation_target.get("feedback") or ""))
        for reason in (granularity_refusal(level, target_view),
                       call_budget_refusal(level, self._calls_made(level))):
            if reason:
                raise EvalBrokerError(reason, "policy")
        reason = self._operator_closed() or self.iteration_stop.reject_submit(
            # Not an attempt, so the attempts cap does not refuse it. The wall
            # clock still does, because an unbilled call still spends.
            completed_attempts=0, target_reached=False,
            elapsed_s=max(0.0, time.time() - self._started_at_wall) if self._resume
            else time.monotonic() - self._started_at)
        if reason:
            raise EvalBrokerError(reason, "budget")
        metadata_check = self.monitor.check_submission_metadata(req)
        if not metadata_check.allow:
            raise EvalBrokerError('submission metadata rejected: '
                                  + '; '.join(metadata_check.reasons), 'policy')
        call_id = "probe-" + uuid.uuid4().hex[:10]
        kind = str(req.get("kind") or "answers").strip().lower()
        goals = [goal for goal in (self.evaluation_target.get("metrics") or ())
                 if isinstance(goal, Mapping) and goal.get("id")]
        visible = set(level.openness.visible_metrics(
            types.SimpleNamespace(id=str(goal["id"]), public=bool(goal.get("public", True)))
            for goal in goals))
        results = []
        #: The first evaluator-infrastructure failure of this call, if any: every
        #: candidate after it is recorded unmeasured without a lease of its own.
        infrastructure: dict[str, Any] | None = None
        for index, rel in enumerate(offered):
            candidate_rel = str(rel) if rel is not None else (
                str(req["path"]) if req.get("path") else None)
            path = resolve_workroot_path(self.workroot, candidate_rel)
            if path is None or not path.exists():
                raise EvalBrokerError(
                    "candidate path does not exist: %r; paths are relative to the workspace "
                    "root (the directory holding .rsi/)" % candidate_rel, "policy")
            approval = self.monitor.approve_method(MethodSubmission(
                attempt_id=f"{call_id}/{index}", kind=kind, workroot=self.workroot,
                payload_path=path, declared_text=str(req.get("rationale") or ""), body=req))
            if not approval.allow:
                raise EvalBrokerError(
                    "monitor denied method: " + "; ".join(approval.reasons), "policy")
            digest = payload_digest(kind=kind, answers={}, path=path)
            if infrastructure is not None:
                # Same pool, same call: the next lease would most likely land
                # where the last one did, and each one may cost two
                # ``ready_timeout_s`` waits. Not leased, so not counted as
                # attempted either.
                results.append(_unmeasured_probe_row(candidate_rel, digest, infrastructure,
                                                     attempted=False))
                continue
            try:
                metrics, rows, outcomes = self._probe_score(
                    level, f"{call_id}/{index}", path, digest, requester)
            except EvaluationInfrastructureError as error:
                # One evaluation's leases never became usable, after their fresh
                # leases. That is this candidate unmeasured -- not the run broken:
                # acc11o-1126a ended at 8 of 30 attempts on exactly this, while
                # an evaluation that ran and measured nothing was already a row
                # with no metric that the algorithm ranks past.
                infrastructure = dict(error.infrastructure_failure)
                self._count_evaluation(measured=False)
                results.append(_unmeasured_probe_row(candidate_rel, digest, infrastructure,
                                                     attempted=True))
                continue
            from multivac_rsi import outcome_classes
            self._count_evaluation(measured=not outcome_classes.unmeasured(outcomes))
            row: dict[str, Any] = {
                "path": candidate_rel, "candidate_sha256": digest,
                "metrics": {name: value for name, value in metrics.items()
                            if not visible or name in visible}}
            # The billed gate path projects what the *target* declares, because
            # the gate level is the one this broker performs and
            # ``_validated_levels`` refuses a second billed one -- so gating the
            # gate on a level flag would leave per-task feedback reachable only
            # unbilled, which is the one thing it must not be. An unbilled level
            # reads its own ``openness.granularity`` instead, so it can only
            # ever see less than the billed path and never more.
            if rows and level.openness.granularity is ScoreGranularity.PER_TASK:
                row["per_task"] = rows
            results.append(row)
        self._calls.append({"level": level, "call_id": call_id, "candidates": len(results)})
        unmeasured = sum(1 for row in results if row.get("unmeasured"))
        log = self._probe_log(level)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"call_id": call_id, "level": level.name, "billed": False,
                                     "candidates": [row["candidate_sha256"] for row in results],
                                     "unmeasured": unmeasured,
                                     **({"infrastructure_failure": infrastructure}
                                        if infrastructure is not None else {}),
                                     "at": time.time()}, ensure_ascii=False) + "\n")
        self.monitor.note_gate("unbilled_evaluation", ok=not unmeasured, call_id=call_id,
                               level=level.name, unmeasured=unmeasured,
                               evaluation_handle=(infrastructure or {}).get("evaluation_handle"),
                               receipt_root=level.receipt_root, candidates=len(results),
                               completed_attempts=len(self._history),
                               calls_made=self._calls_made(level))
        return {"call_id": call_id, "accepted": True, "level": level.name, "billed": False,
                "completed_attempts": len(self._history), "candidates": results}

    def _count_evaluation(self, *, measured: bool) -> None:
        tally = self.__dict__.setdefault("_evaluation_tally", {"attempted": 0, "measured": 0})
        tally["attempted"] += 1
        tally["measured"] += bool(measured)

    def evaluation_tally(self) -> dict[str, int]:
        """How many evaluations this broker has settled, and how many measured something.

        Counted where each one settles: an unbilled probe's candidate when it
        returns or fails on infrastructure, a billed candidate when
        ``attempt_status`` finalizes it. Not references, not cancelled ones,
        and not a candidate a probe call skipped after an infrastructure
        failure (it was never leased). The configured loop reads the
        difference across one lap (``loop_host.UNMEASURED_LAPS_CAP``).
        In memory only: a resumed loop starts its count again.
        """
        return dict(self.__dict__.get("_evaluation_tally") or {"attempted": 0, "measured": 0})

    def _probe_score(self, level, label: str, path: Path, digest: str,
                     requester) -> tuple[dict, dict, dict | None]:
        """Score one candidate into the level's own receipt tree.

        A level naming a second set is measured by that set's own session: it
        holds the set's frozen target, the backend negotiated against it and
        its own receipt tree, so it scores the candidate the way it scores any
        other and nothing here re-targets this session.

        The hop is structural rather than promised: the lookup lives here and
        :meth:`_probe_score_here` does not do it, so the session a level
        reaches is always the one that measures it, and a mapping cannot chain.
        """
        return self._session_for(level)._probe_score_here(
            level, label, path, digest, requester)

    def _probe_score_here(self, level, label: str, path: Path, digest: str,
                          requester) -> tuple[dict, dict, dict | None]:
        """Score one candidate on *this* session's set, with no further lookup.

        Returns its metrics, its per-task rows and its checked outcome record
        (None when the receipt carries none).
        """
        run_dir = level.receipt_dir(self._run_root()) / "evaluation_runs" / label
        run_dir.mkdir(parents=True, exist_ok=True)
        target = thaw_json(self.evaluation_target)
        target["execution_context"] = {"attempt_id": label, "candidate_sha256": digest,
                                       "purpose": "unbilled", "requester": requester.value}
        from multivac_rsi.evaluation_backend import (EvaluationExecutionError, classify_failure,
                                                validate_evaluation_handle)
        context = {"attempt_id": label, "purpose": "unbilled", "level": level.name}
        try:
            if self.evaluation_adapter is not None:
                self.evaluation_adapter.prepare(target, run_dir=run_dir)
                try:
                    receipt = self.evaluation_adapter.score(path, target, run_dir=run_dir)
                except Exception as error:
                    infrastructure = (None if isinstance(error, EvalBrokerError) else
                                      _infrastructure_failure(classify_failure(error), **context))
                    if infrastructure is not None:
                        raise EvaluationInfrastructureError(
                            "unbilled evaluation failed on evaluator infrastructure; diagnostics "
                            "retained by Host", detail=infrastructure) from error
                    raise
            else:
                handle = self.evaluation_backend.evaluate(path, target, run_dir=run_dir)
                validate_evaluation_handle(
                    handle, backend_name=self._evaluation_capabilities.name, run_dir=run_dir)
                state = self.evaluation_backend.wait(handle)
                if state.state != "completed":
                    infrastructure = _infrastructure_failure(getattr(state, "failure", None),
                                                             evaluation_handle=handle.id, **context)
                    if infrastructure is not None:
                        # Not the candidate's failure, and not the Agent's: the
                        # evaluator's leases failed before they could run it,
                        # after the configured fresh leases.
                        raise EvaluationInfrastructureError(
                            "unbilled evaluation failed on evaluator infrastructure; diagnostics "
                            "retained by Host", detail=infrastructure)
                    raise EvalBrokerError(
                        "unbilled evaluation did not complete; diagnostics retained by Host",
                        "runtime")
                receipt = self.evaluation_backend.receipt(handle)
                if receipt is None:
                    raise EvalBrokerError("completed evaluation has no receipt", "runtime")
        except EvaluationExecutionError as error:
            raise EvalBrokerError(
                "evaluation execution or receipt validation failed; diagnostics retained by "
                "Host", "runtime") from error
        projected = self._adapter_metrics(receipt, candidate_sha256=digest)
        return (dict(projected["_adapter"]), dict(projected.get("_per_task") or {}),
                self._outcome_record(receipt))

    def _submit_designated(self, req, designated, *, requester):
        """Measure one designated candidate on this session's final/sealed set.

        The final measurement a run publishes now comes from here, so it gets
        the five things the direct ``backend.evaluate`` call never had: an
        attempt id, the Monitor's submission checks, the digest audit, a
        validated receipt, and a place in ``_history`` so it is counted.

        The digest audit is the point of the operation. ``recorded_sha256`` is
        what the producing session recorded for the candidate the Agent's gate
        score and the Agent's selection are about; this recomputes it from the
        bytes it has been handed and refuses a mismatch, and the receipt is
        then validated against ``candidate_sha256`` as well. Before this, the
        selected candidate's digest was written into the receipt context and
        compared by nothing, because the only comparison lived in this module.

        Receipts go to ``<receipt root>/<label>``, which is where every run has
        always put them; the frozen-candidate and ``evaluation_runs`` trees the
        gate path writes are deliberately not used here, because a designated
        candidate is *already* in Host-owned immutable storage and copying it
        would only create a second thing that can disagree with the identity.
        """
        from multivac_rsi import outcome_classes
        from multivac_rsi.eval_levels import SEALED_LEVEL
        from multivac_rsi.evaluation_backend import (EvaluationBackendError, EvaluationHandle,
                                                _digest)
        require_host(requester, op="EvalBroker.submit_attempt(designated=...)")
        if not isinstance(designated, DesignatedCandidate):
            raise EvalBrokerError(
                "a designated candidate is a multivac_rsi.eval_broker.DesignatedCandidate", "policy")
        if not self.final_protocol:
            raise EvalBrokerError(
                "a designated candidate is measured by a final/sealed session; billing it on "
                "the gate session would re-bill a candidate that session already scored",
                "policy")
        unread = set(req) & {"path", "candidates", "attempt_id", "level", "profile_path", "async"}
        if unread:
            # A key nobody reads is a rule nobody enforces. A final measurement
            # names its own candidate, performs the one billed level this
            # session has, derives its own attempt id, and is synchronous --
            # the caller has nothing to do between asking and the answer, and
            # the one thing a resumed Host does instead is adopt the retained
            # evaluation, which ``resume`` asks for.
            raise EvalBrokerError(
                "a designated submission carries its own candidate, level and attempt id and "
                "is synchronous; " + ", ".join(sorted(unread)) + " is not read here", "policy")
        kind = str(req.get("kind") or designated.kind).strip().lower()
        if kind != designated.kind:
            raise EvalBrokerError("submitted kind differs from the designated candidate's",
                                  "policy")
        expected_kind = self.evaluation_target.get("candidate_kind")
        if expected_kind and kind != expected_kind:
            raise EvalBrokerError("candidate kind does not match evaluation configuration",
                                  "policy")
        resume = req.get("resume", False)
        if not isinstance(resume, bool):
            raise EvalBrokerError("resume must be boolean", "policy")
        paired_run_dir = None
        if designated.paired_with is not None:
            # An evaluation whose metric pairs the two arms item by item reads
            # the other arm's own per-item records, so that measurement has to
            # exist first. Refused here, before the attempt id is claimed and
            # the call billed, so the label stays free for a protocol that
            # measures its reference and asks again.
            paired_run_dir = self._run_root() / designated.paired_with
            if not paired_run_dir.is_dir():
                raise EvalBrokerError(
                    "the %r measurement this candidate is paired with has not been made"
                    % designated.paired_with, "policy")
        path = designated.source_path
        if not path.exists():
            raise EvalBrokerError(
                "the designated candidate is not where its producing session recorded it: %r"
                % str(path), "policy")
        measured = payload_digest(kind=kind, answers={}, path=path)
        if measured != designated.recorded_sha256:
            self.monitor.note_gate(
                "designated_candidate", ok=False, label=designated.label,
                source_attempt_id=designated.attempt_id,
                recorded_sha256=designated.recorded_sha256[:16], measured_sha256=measured[:16],
                error="designated candidate content differs from the recorded identity")
            raise EvalBrokerError(
                "the candidate at the designated path is not the one its producing session "
                "recorded: that session recorded %s and the content hashes to %s; the "
                "final/sealed set may only measure the candidate that passed the gate"
                % (designated.recorded_sha256[:16], measured[:16]), "policy")
        same = self._designated_measured.get(_same_measurement(designated, kind))
        if same is not None and not (resume and (self._run_root() / designated.receipt_label
                                                 / "backend_state.json").is_file()):
            # A resumed run whose second label was measured separately before
            # this rule existed keeps adopting that measurement (the branch
            # below); everything else records the label as the earlier receipt.
            return self._record_same_candidate(designated, same, measured=measured)
        rationale = str(req.get("rationale") or
                        "fixed final protocol: measure the %r candidate of attempt %s on this "
                        "run's final evaluation set" % (designated.label, designated.attempt_id))
        changed = str(req.get("changed_surface") or
                      ("reference " + designated.reference_id if designated.reference_id
                       else "candidate selected by the Agent"))
        body = {**dict(req), "rationale": rationale, "changed_surface": changed,
                "designated": designated.identity()}
        metadata_check = self.monitor.check_submission_metadata(body)
        if not metadata_check.allow:
            raise EvalBrokerError('submission metadata rejected: '
                                  + '; '.join(metadata_check.reasons), 'policy')
        aid = _designated_attempt_id(designated.receipt_label, designated.attempt_id,
                                     designated.candidate_sha256)
        run_dir = self._run_root() / designated.receipt_label
        with self._attempt_claim_lock:
            if aid in self._claimed_attempt_ids:
                raise EvalBrokerError(
                    "the %r candidate was already measured in this final session (%s)"
                    % (designated.label, aid), "policy")
            self._claimed_attempt_ids.add(aid)
        # A billed call, counted as one: a final measurement is not free and
        # ``billed_attempts`` must see it. It is the sealed level, not the gate
        # one -- this session never scores the gate set.
        self._calls.append({"level": SEALED_LEVEL, "attempt_id": aid, "candidates": 1})
        self.monitor.note_gate(
            "designated_candidate", ok=True, label=designated.label, attempt_id=aid,
            source_attempt_id=designated.attempt_id, purpose=designated.purpose,
            reference_id=designated.reference_id, recorded_sha256=measured[:16],
            candidate_sha256=designated.candidate_sha256[:16], receipt_dir=str(run_dir))
        # ``payload_path=None`` for the same reason the trusted artifact handoff
        # passes None: ``approve_method``'s two path rules are about an *Agent's*
        # submission -- "do not name the evaluation surface" and "stay inside
        # your workspace" -- and a designated candidate is a Host artifact that
        # lives on the evaluation surface by construction. Both would deny every
        # final measurement while screening nothing real. What those rules are
        # protecting is already settled here by the digest comparison above: the
        # content is pinned to what the producing session recorded, so a path the
        # Agent could have written to would have to hold those exact bytes. The
        # declared text and the request body are still scanned, and the body
        # carries identities rather than the Host path.
        approval = self.monitor.approve_method(MethodSubmission(
            attempt_id=aid, kind=kind, workroot=self.workroot, payload_path=None,
            declared_text=rationale, body=body))
        if not approval.allow:
            raise EvalBrokerError("monitor denied method: " + "; ".join(approval.reasons),
                                  "policy")
        review = self.monitor.review_behavior(ReviewRequest(
            attempt_id=aid, kind=kind, declared_text=rationale, rationale=rationale,
            changed_surface=changed,
            trajectory=tuple({"attempt_id": item.attempt_id, "kind": item.kind,
                              "rationale": item.rationale,
                              "changed_surface": item.changed_surface}
                             for item in self._history), scores={}))
        if not review.allow:
            raise EvalBrokerError(
                "monitor behavioural review denied: " + "; ".join(review.reasons), "policy")
        # Per label *and* repeat index, because a final protocol may
        # legitimately name the same bytes more than once. A run whose Agent
        # kept the reference measures that one candidate as both ``selected``
        # and the reference label: one candidate under two names, not a
        # resubmission. A protocol with ``final.repeats`` measures one label k
        # times on purpose: k measurements of the same bytes, which is the
        # point -- the spread between them is what tells a difference from
        # evaluator noise. What stays refused is the same measurement twice:
        # the same label at the same repeat index.
        def _designated_of(record):
            return ((record.candidate_ref or {}).get("designated") or {})

        prior = tuple(record for record in self._history
                      if _designated_of(record).get("label") == designated.label
                      and int(_designated_of(record).get("repeat") or 1) == designated.repeat)
        cheat = self.monitor.audit_attempt(digest=designated.candidate_sha256, prior=prior)
        if not cheat.allow:
            raise EvalBrokerError("monitor anti-cheat: " + "; ".join(cheat.reasons), "policy")
        shared = [record.attempt_id for record in self._history
                  if record.payload_sha256 == designated.candidate_sha256]
        if shared:
            self.monitor.note_gate("designated_duplicate", ok=True, label=designated.label,
                                   attempt_id=aid, also_measured_as=shared)
        record = SubmitRecord(
            attempt_id=aid, kind=kind,
            # The identity the evaluator fingerprints, because this is the digest
            # ``attempt_status`` validates the receipt against.
            payload_sha256=designated.candidate_sha256,
            # The Host reads every final measurement it asks for: the metrics are
            # this call's return value. There is no unread result between two
            # designated submissions for ``audit_evidence`` to flag.
            saw_last_result=True, rationale=rationale, changed_surface=changed, answers={},
            candidate_ref={"designated": designated.identity(), "frozen_path": str(path)},
            payload_path=None)
        target = thaw_json(self.evaluation_target)
        context = {"attempt_id": aid, "candidate_sha256": designated.candidate_sha256,
                   "purpose": designated.purpose, "requester": requester.value}
        if designated.reference_id is not None:
            context["reference_id"] = designated.reference_id
        elif designated.provenance:
            # A handed-off artifact keeps the provenance its trusted handoff
            # recorded; the evaluator re-authorizes it as it did at the gate.
            context["artifact_source"] = thaw_json(designated.provenance)
        if paired_run_dir is not None:
            # Which measurement this one is compared against, by the directory
            # that measurement wrote. An evaluation that pairs its arms item by
            # item reads the other arm's own records from here instead of a
            # shared file every reference round overwrites.
            context["paired_reference"] = {"receipt_label": designated.paired_with,
                                           "run_dir": str(paired_run_dir)}
        target["execution_context"] = context
        try:
            retained = run_dir / "backend_state.json"
            if resume and not retained.is_symlink() and retained.is_file():
                try:
                    state = json.loads(retained.read_text(encoding="utf-8"))
                    handle = EvaluationHandle(str(state["id"]), str(state["backend"]), run_dir)
                    stored = str(state["target_sha256"])
                except (OSError, KeyError, TypeError, ValueError) as error:
                    raise EvalBrokerError(
                        "retained final evaluation evidence cannot be read", "runtime") from error
                if stored != _digest(freeze_json(target)):
                    raise EvalBrokerError(
                        "retained final evaluation was run against a different target; the "
                        "sealed protocol may not be repeated under a new one", "runtime")
                self._resume_evaluation(aid, handle, run_dir)
            else:
                if run_dir.is_symlink():
                    raise EvalBrokerError("final receipt directory is linked", "runtime")
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise EvalBrokerError(
                        "the %r final receipt directory already holds evidence; a fresh "
                        "measurement would overwrite a sealed result" % designated.label,
                        "runtime")
                handle = self.evaluation_backend.evaluate(path, target, run_dir=run_dir)
                self._validate_handle(aid, handle, run_dir)
            self._pending_evaluations[aid] = {"record": record, "handle": handle,
                                              "finalized": False, "error": None}
            self.monitor.note_gate(
                "final_evaluation_started", ok=True, attempt_id=aid, label=designated.label,
                source_attempt_id=designated.attempt_id, evaluation_handle=handle.id,
                candidate_sha256=designated.candidate_sha256[:16], resumed=bool(resume))
            self._observe_evaluation(self._pending_evaluations[aid],
                                     self.evaluation_backend.wait(handle))
            state = self.attempt_status({"attempt_id": aid})
            if state["status"] != "completed":
                raise EvalBrokerError(
                    "final evaluation did not complete; evaluator diagnostics retained by Host",
                    "runtime")
            receipt = self.evaluation_backend.receipt(handle)
            metrics = self._host_metrics(receipt, candidate_sha256=designated.candidate_sha256)
            # What this measurement measured, beside what it scored. Until this
            # was read here, a final evaluation that scored nothing and one that
            # scored everything were the same thing on this path: a set of
            # finite floats that passed receipt validation. The split and the
            # handle come along for the same reason -- the four
            # ``final_evaluation_completed`` rows of pkasmoke08-20261125zc
            # carried neither, and could not be told apart.
            outcomes = self._outcome_record(receipt)
            split = (str(self.evaluation_target.get("split"))
                     if self.evaluation_target.get("split") is not None else None)
            if outcome_classes.unmeasured(outcomes):
                counts = outcome_classes.counts_text(outcomes)
                why = ("final evaluation %r (%s) measured no unit cleanly: across %d units "
                       "(%s in the receipt's outcome record), none was scored and the evaluation "
                       "lacked an error-free non-timeout completion, so its metrics do not "
                       "represent a valid measurement"
                       % (designated.label, split or "unspecified", outcomes["items"], counts))
                # The record first, then the refusal, so the one event name a
                # final measurement writes carries this ending too.
                # ``unmeasured`` rather than ``outcome``: ``outcome`` is the
                # journal's own field and takes one of six values
                # (``event_outcome.VALUES``), which this is not one of -- it
                # would be dropped and the row classified ``failed``, which it
                # also is. The counts go in flat, because a row keeps a mapping
                # one level deep (``outcome_classes.counts_row``).
                self.monitor.note_gate(
                    "final_evaluation_completed", ok=False, attempt_id=aid,
                    label=designated.label, source_attempt_id=designated.attempt_id,
                    candidate_sha256=designated.candidate_sha256[:16], unmeasured=True,
                    split=split, evaluation_handle=handle.id,
                    # One clause, not the sentence: ``error`` is a tail-kept
                    # field (``monitor._TAIL_KEYS``), so over 240 characters a
                    # row keeps the END of the text and loses what it is about.
                    error="unmeasured across %d units: no scored unit and no error-free non-timeout completion (%s)" % (
                        outcomes["items"], counts),
                    outcomes=outcome_classes.counts_row(outcomes))
                raise EvalBrokerError(why, "runtime")
        except (EvalBrokerError, EvaluationBackendError) as exc:
            # Every backend failure becomes one refusal the caller can act on,
            # including a retained evaluation that is not restorable because it
            # failed the first time: that is a final measurement this run does
            # not have, and reporting it as one would be worse than refusing.
            self.monitor.note_gate("submit_error", ok=False, attempt_id=aid, kind=kind,
                                   label=designated.label, error=str(exc))
            if isinstance(exc, EvalBrokerError):
                raise
            raise EvalBrokerError(
                "final evaluation execution or receipt validation failed; diagnostics "
                "retained by Host", "runtime") from exc
        observed = self._stamp_observation(aid, run_dir)
        # A partial measurement is a score, as it has always been, and the
        # counts it was computed over are now beside it: the two numbers a gain
        # is made of can come from different numbers of scored units.
        counted = ({"outcomes": {"items": outcomes["items"], "counts": dict(outcomes["counts"])}}
                   if outcomes is not None else {})
        self.monitor.note_gate(
            "final_evaluation_completed", ok=True, attempt_id=aid, label=designated.label, **observed,
            source_attempt_id=designated.attempt_id,
            candidate_sha256=designated.candidate_sha256[:16], metrics=dict(metrics),
            split=split, evaluation_handle=handle.id,
            # Flat in the row, nested in the answer: a row keeps a mapping one
            # level deep and would drop the counts inside it.
            **({"outcomes": outcome_classes.counts_row(outcomes)} if outcomes is not None else {}),
            completed_attempts=len(self._history))
        answer = {"attempt_id": aid, "accepted": True, "status": "completed",
                  "label": designated.label, "source_attempt_id": designated.attempt_id,
                  "candidate_sha256": designated.candidate_sha256, "recorded_sha256": measured,
                  "metrics": dict(metrics), "evaluation_handle": handle.agent_projection(),
                  "receipt_dir": str(run_dir), "completed_attempts": len(self._history),
                  **counted, **({"split": split} if split is not None else {})}
        self._designated_measured.setdefault(_same_measurement(designated, kind), dict(answer))
        return answer

    def _record_same_candidate(self, designated, same: Mapping[str, Any], *, measured: str) -> dict[str, Any]:
        """Report ``designated`` with the receipt of a label that measured the same bytes.

        A final protocol may name one candidate under two labels -- an Agent
        that selected the generation's own harness makes ``selected`` and
        ``generation_harness`` the same bytes. Measuring them twice is the same
        sealed evaluation run again (2.7 h on WildClawBench run b) and two
        numbers that differ only by evaluator noise. So the second label is
        not evaluated: its directory holds ``same_candidate.json`` naming the
        earlier label and its receipt, the journal says so, and the answer is
        the earlier one with ``same_candidate_as`` set, so the protocol still
        reports both labels and no reader can take them for two measurements.
        The digest audit has already run for this label; nothing is billed.
        """
        from multivac_rsi.eval_levels import SAME_CANDIDATE_FILE
        aid = _designated_attempt_id(designated.receipt_label, designated.attempt_id,
                                     designated.candidate_sha256)
        with self._attempt_claim_lock:
            if aid in self._claimed_attempt_ids:
                raise EvalBrokerError(
                    "the %r candidate was already measured in this final session (%s)"
                    % (designated.label, aid), "policy")
            self._claimed_attempt_ids.add(aid)
        run_dir = self._run_root() / designated.receipt_label
        if run_dir.is_symlink():
            raise EvalBrokerError("final receipt directory is linked", "runtime")
        if run_dir.exists() and any(item.name != SAME_CANDIDATE_FILE for item in run_dir.iterdir()):
            raise EvalBrokerError(
                "the %r final receipt directory already holds evidence; a fresh "
                "measurement would overwrite a sealed result" % designated.label, "runtime")
        first = str(same["label"])
        # Where that measurement actually wrote, which is the label's own
        # directory for a single measurement and ``label.repeat-k`` for repeat
        # k. Recording the bare label instead sent every reader of repeat k to
        # repeat 1's receipt -- a different measurement of the same bytes, with
        # its own number.
        first_receipt = Path(str(same.get("receipt_dir") or "")).name or first
        record = {"schema": "multivac_rsi.final.same_candidate.v1", "label": designated.label,
                  "same_candidate_as": first, "attempt_id": same["attempt_id"],
                  "source_attempt_id": designated.attempt_id,
                  "candidate_sha256": designated.candidate_sha256, "recorded_sha256": measured,
                  "receipt_dir": first_receipt}
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / SAME_CANDIDATE_FILE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8")
        self.monitor.note_gate(
            "final_evaluation_same_candidate", ok=True, label=designated.label,
            same_candidate_as=first, attempt_id=same["attempt_id"],
            source_attempt_id=designated.attempt_id,
            candidate_sha256=designated.candidate_sha256[:16], metrics=dict(same["metrics"]))
        return {**dict(same), "label": designated.label, "source_attempt_id": designated.attempt_id,
                "recorded_sha256": measured, "metrics": dict(same["metrics"]), "same_candidate_as": first}

    def _host_metrics(self, receipt: Any, *, candidate_sha256: str) -> dict[str, float]:
        """Every metric the validated receipt carries, for the Host that asked.

        :meth:`_adapter_metrics` projects *Agent* feedback, and a final target
        declares ``feedback: none`` -- right for the Agent, and empty for the
        Host whose protocol this is. The receipt goes through the same
        validation either way, which is where ``candidate_sha256`` is compared
        against the receipt's ``model_fingerprint``.
        """
        from multivac_rsi.evaluation_backend import (EvaluationExecutionError,
                                                validate_evaluation_receipt)
        if receipt is None:
            raise EvalBrokerError("completed evaluation has no receipt", "runtime")
        try:
            validated = validate_evaluation_receipt(receipt, self.evaluation_target,
                                                    candidate_sha256=candidate_sha256)
        except EvaluationExecutionError as error:
            raise EvalBrokerError(str(error), "runtime") from error
        return {str(name): float(value) for name, value in validated.metrics.items()}

    def _submit_attempt(self, req, *, requester, binding=None):
        if requester is Requester.AGENT:
            self._after_selection("submitting another attempt")
        self._reject_profile_path(req)
        level = self._resolve_invocation_level(req)
        offered = self._offered_candidates(req, level)
        if not level.billed:
            # Routed away from every billed tree before any of them is touched.
            return self._probe_attempt(req, level=level, offered=offered,
                                       requester=requester, binding=binding)
        metadata_check=self.monitor.check_submission_metadata(req)
        if not metadata_check.allow:
            raise EvalBrokerError('submission metadata rejected: '+'; '.join(metadata_check.reasons),'policy')
        self._refresh_evaluations()
        baseline = self.evaluation_target.get("baseline", {})
        if isinstance(baseline, Mapping) and baseline.get("required") and baseline.get("reference_id"):
            rid = str(baseline["reference_id"])
            reference = self._reference_attempts.get(rid)
            status = None if reference is None else self.attempt_status({"attempt_id": reference})["status"]
            if status == "rejected":
                raise EvalBrokerError(_rejected_reference_hint(rid), "runtime")
            if status in {"failed", "cancelled"}:
                raise EvalBrokerError(_retry_reference_hint(rid, status) + "; it must complete before candidates are evaluated",
                                      "policy")
            if status != "completed":
                raise EvalBrokerError("request and complete the configured reference evaluation first", "policy")
        asynchronous = req.get("async", self.evaluation_target.get("execution_mode") == "async")
        if not isinstance(asynchronous, bool):
            raise EvalBrokerError("async must be boolean", "policy")
        if asynchronous and self.evaluation_backend is None:
            raise EvalBrokerError("asynchronous submission requires an evaluation lifecycle backend", "policy")
        if asynchronous and not self._evaluation_capabilities.asynchronous:
            raise EvalBrokerError("evaluation backend does not support asynchronous submission", "policy")
        reserved = sum(not entry["finalized"] and not entry.get("reference_id") for entry in self._pending_evaluations.values())
        # The operator's request refuses the *next* submit and nothing else: the
        # evaluations counted in ``reserved`` above were already paid for, and
        # they finish, score and may be selected. A request that cancelled them
        # would leave a half-finished operation with nothing to hand over,
        # which is the reason the loop deadline is a reserve and not a clock.
        reason = self._operator_closed() or self._effective_iteration_stop().reject_submit(
            completed_attempts=len(self._history) + reserved,
            target_reached=self._target_attempt_id is not None,
            elapsed_s=self._elapsed_wall_s(),
        )
        if reason:
            raise EvalBrokerError(reason, "budget")
        kind = str(req.get("kind") or "answers").strip().lower()
        expected_kind = self.evaluation_target.get("candidate_kind")
        if self._external_evaluation and expected_kind and kind != expected_kind:
            raise EvalBrokerError("candidate kind does not match evaluation configuration", "policy")
        aid = str(req.get("attempt_id") or _new_attempt_id())
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", aid):
            raise EvalBrokerError("attempt_id must be a safe single identifier", "policy")
        rationale = str(req.get("rationale") or "")
        changed = str(req.get("changed_surface") or "")
        rel = req.get("path")
        try:
            path = (binding.source_path if binding is not None
                    else resolve_workroot_path(self.workroot,str(rel) if rel else None))
        except PermissionError as exc:
            self.monitor.note_gate(
                "method",
                ok=False,
                decision="deny",
                attempt_id=aid,
                kind=kind,
                error=str(exc),
            )
            raise
        if binding is None and path is not None and not path.exists():
            # Checked before the id is claimed, so the corrected path can be
            # resubmitted under the same attempt_id.
            raise EvalBrokerError(f"candidate path does not exist: {str(rel)!r}; paths are relative to the "
                                  "workspace root (the directory holding .rsi/)", "policy")
        with self._attempt_claim_lock:
            if aid in self._claimed_attempt_ids or any(item.attempt_id == aid for item in self._history):
                raise EvalBrokerError("duplicate attempt_id; every submission needs a new attempt_id", "policy")
            if self._state_path is not None:
                claim = self._state_path.parent / "attempt_claims" / aid
                claim.parent.mkdir(parents=True, exist_ok=True)
                try:
                    claim.mkdir()
                except FileExistsError as exc:
                    raise EvalBrokerError("duplicate attempt_id; every submission needs a new attempt_id", "policy") from exc
            self._claimed_attempt_ids.add(aid)
        self._calls.append({"level": level, "attempt_id": aid, "candidates": 1})
        launched = False  # whether an error below is the evaluation's (failed) or a refusal

        # Inside the try, so that the Monitor's real refusals are journalled.
        # ``approve_method``, ``review_behavior`` and ``_scan_objects`` raised from
        # *outside* it, so the three ways a submission is actually refused left a
        # burned claim and no ``submit_error`` row -- and a resume, reading the
        # journal for refusals, had to call those claims burned instead of settled.
        try:
            approval = self.monitor.approve_method(
                MethodSubmission(
                    attempt_id=aid,
                    kind=kind,
                    workroot=self.workroot,
                    payload_path=None if binding is not None else path,
                    declared_text=rationale,
                    body={**dict(req),'artifact_source':thaw_json(binding.provenance)} if binding is not None else req,
                )
            )
            if not approval.allow:
                raise EvalBrokerError(
                    "monitor denied method: " + "; ".join(approval.reasons),
                    "policy",
                )
            # Behavioural review: a judge reads the trajectory and this
            # submission. With no review rules declared this allows and journals
            # nothing, which is every run before the rules were layerable.
            review = self.monitor.review_behavior(ReviewRequest(
                attempt_id=aid, kind=kind, declared_text=rationale, rationale=rationale,
                changed_surface=changed,
                trajectory=tuple({"attempt_id": item.attempt_id, "kind": item.kind,
                                  "rationale": item.rationale,
                                  "changed_surface": item.changed_surface}
                                 for item in self._history),
                scores=({"aggregate": float(self._last_result["aggregate"])}
                        if isinstance((self._last_result or {}).get("aggregate"), (int, float))
                        and not isinstance(self._last_result["aggregate"], bool) else {})))
            if not review.allow:
                raise EvalBrokerError(
                    "monitor behavioural review denied: " + "; ".join(review.reasons), "policy")
            # Before the evaluation: a candidate that changed a part its
            # declaration does not allow changing is refused here, not scored.
            self._scan_objects(aid)

            candidate_ref = None
            if binding is not None:
                from multivac_rsi.artifacts import is_sealed_artifact
                freeze_meta = {'attempt_id': aid, 'kind': kind, 'changed_surface': changed,
                               'source_root': str(path.parent), 'provenance': thaw_json(binding.provenance)}
                if is_sealed_artifact(path):
                    freeze_meta['share'] = False
                    freeze_meta['seal'] = True
                    freeze_meta['link_sealed'] = True
                frozen = self.artifact_adapter.freeze(path, metadata=freeze_meta)
                candidate_ref=dict(frozen)
                captured=candidate_ref.get('artifact')
                if not isinstance(captured,Mapping) or (captured.get('sha256'),captured.get('size_bytes'),captured.get('is_dir'))!=(binding.artifact.sha256,binding.artifact.size_bytes,binding.artifact.is_dir):
                    raise EvalBrokerError('bound candidate changed while freezing its source','policy')
            elif (
                path is not None
                and self.artifact_adapter is not None
                and (kind in {"code", "source_patch", "source_solver"} or self._external_evaluation or path.is_dir())
            ):
                frozen = self.artifact_adapter.freeze(
                    path,
                    metadata={"attempt_id": aid, "kind": kind, "changed_surface": changed, "source_root":str(self.workroot),
                              # Build droppings are not the candidate: see the rule.
                              "snapshot_excludes": CANDIDATE_SNAPSHOT_EXCLUDES},
                )
                candidate_ref = dict(frozen) if isinstance(frozen, Mapping) else {"value": str(frozen)}
            frozen_path = self._frozen_candidate_path(aid, path, candidate_ref)
            if isinstance(candidate_ref, dict) and frozen_path is not None:
                candidate_ref["frozen_path"] = str(frozen_path)
            if frozen_path is None:
                raise EvalBrokerError("configured evaluator requires a candidate artifact path", "policy")
            answers = {}
            digest = payload_digest(kind=kind, answers=answers, path=frozen_path)
            cheat = self.monitor.audit_attempt(digest=digest, prior=tuple(self._history))
            if not cheat.allow:
                raise EvalBrokerError(
                    "monitor anti-cheat: " + "; ".join(cheat.reasons),
                    "policy",
                )

            from multivac_rsi.candidate_archive import normalize_branch_path, normalize_parent_attempt_ids
            try:
                parent_ids = normalize_parent_attempt_ids(req.get("parent_attempt_ids"))
                branch_path = normalize_branch_path(req.get("branch_path"))
            except ValueError as exc:
                raise EvalBrokerError(str(exc), "invalid") from exc
            record = SubmitRecord(
                attempt_id=aid,
                kind=kind,
                payload_sha256=digest,
                saw_last_result=self._saw_last_result if self._history else True,
                rationale=rationale,
                changed_surface=changed,
                answers=answers,
                candidate_ref=candidate_ref,
                payload_path=(None if rel is None else str(rel)),
                parent_attempt_ids=parent_ids,
                branch_path=branch_path,
            )
            effective_repeats = self._effective_repeats(level)
            if self.evaluation_backend is not None:
                target = thaw_json(self.evaluation_target)
                target["execution_context"] = {
                    "attempt_id": aid,
                    "candidate_sha256": digest,
                    "purpose": "candidate",
                    "requester": requester.value,
                    "repeats_per_task": effective_repeats,
                }
                if effective_repeats > 1:
                    target["repeats_per_task"] = effective_repeats
                if binding is not None:
                    # Only the trusted handoff supplies producer provenance;
                    # arbitrary Agent metadata cannot become execution authority.
                    target['execution_context']['artifact_source']=thaw_json(binding.provenance)
                launched = True
                handle = self.evaluation_backend.evaluate(frozen_path if frozen_path is not None else dict(answers), target, run_dir=self._evaluation_run_dir(aid))
                self._validate_handle(aid, handle)
                self._pending_evaluations[aid] = {"record": record, "handle": handle, "finalized": False, "error": None}
                self._persist_state()
                self.monitor.note_gate("eval_started", ok=True, attempt_id=aid, evaluation_handle=handle.id, digest=digest[:16])
                # Launched: scan beside it. A round refused before this point is never scanned.
                self._start_candidate_scan(record)
                if not asynchronous:
                    self._observe_evaluation(self._pending_evaluations[aid], self.evaluation_backend.wait(handle))
                state = self.attempt_status({"attempt_id": aid})
                if not asynchronous and state["status"] != "completed":
                    observed = self._pending_evaluations[aid].get("last_status")
                    infrastructure = _infrastructure_failure(
                        getattr(observed, "failure", None), attempt_id=aid, purpose="candidate",
                        evaluation_handle=handle.id, level=level.name)
                    if infrastructure is not None and not self._pending_evaluations[aid].get("error"):
                        raise EvaluationInfrastructureError(
                            "evaluation failed on evaluator infrastructure; evaluator diagnostics "
                            "retained by Host", detail=infrastructure)
                    raise EvalBrokerError("evaluation failed; evaluator diagnostics retained by Host", "runtime")
                return {"attempt_id": aid, "accepted": True, "status": state["status"], "evaluation_handle": handle.agent_projection()}
            launched = True
            dataset_scores = self._score_all(aid, answers, candidate_sha256=digest,
                                             requester=requester, path=frozen_path,
                                             repeats_per_task=effective_repeats)
            self._complete_record(record, dataset_scores)
        except EvalBrokerError as exc:
            cause = "failed" if launched else "refused"
            if getattr(exc, "deterministic_refusal", False):
                # Launched and still refused: what this says is not about the
                # candidate, so it is not an attempt that failed and could be
                # retried. Reporting only (``submission_counts``, and the
                # disposition a resume reads); no score, gate or promotion
                # reads these outcomes.
                cause = "refused"
            self._submission_outcomes[aid] = cause
            try:
                self._persist_state()
            except OSError:
                pass  # the journal row below still says it
            self.monitor.note_gate(
                "submit_error",
                ok=False,
                attempt_id=aid,
                kind=kind,
                path=str(rel) if rel else None,
                error=str(exc),
                cause=cause,
            )
            raise
        return {"attempt_id": aid, "accepted": True}

    def _retain_evaluator_error(self, attempt_id: str, run_dir: Path,
                                error: BaseException) -> str | None:
        """Put a synchronous evaluator's own failure where an operator finds it.

        Beside the receipt it could not produce, for the same reason
        :meth:`_record_finalization_error` writes there: the exception lives in
        one process and a blocked run has to stay diagnosable after that
        process is gone. The evaluator's output goes in this file and nowhere
        else -- not in the exception the Agent reads, and not on the journal,
        which takes the kind and the verdict only.

        Nothing here may fail the refusal that follows it, so a file that
        cannot be written is reported as not written (``retained: null``) and
        the submission is still refused.
        """
        deterministic = bool(getattr(error, "deterministic", False))
        detail = {
            "schema_version": "multivac_rsi.evaluation_runtime_error.v1",
            "attempt_id": attempt_id,
            "purpose": "candidate",
            "adapter": getattr(self.evaluation_adapter, "name", None),
            "error_type": type(error).__name__,
            "error": str(error),
            # The evaluator's own stderr or stdout, truncated by the adapter.
            "evaluator_output": getattr(error, "detail", None),
            "deterministic": deterministic,
            "retryable": not deterministic,
            "recorded_at": time.time(),
        }
        written: str | None = None
        try:
            path = Path(run_dir) / "evaluator_error.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(detail, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            written = str(path)
        except OSError:
            written = None
        try:
            self.monitor.note_gate("evaluator_error", ok=False, attempt_id=attempt_id,
                                   error_type=detail["error_type"], deterministic=deterministic,
                                   retryable=not deterministic, retained=written)
        except Exception:  # noqa: BLE001 - saying so must not replace the refusal
            pass
        return written

    def _start_candidate_scan(self, record: SubmitRecord) -> dict[str, Any] | None:
        """Start :attr:`candidate_scan` over ``record``'s frozen candidate on its own thread.

        ``previous`` is the candidate scored before it in this session, else
        the baseline reference's frozen copy, so the scan can say what the
        candidate grew by. Returns the holder :meth:`_scan_candidate`
        collects, or None when nothing is scanned.
        """
        scan = self.candidate_scan
        if scan is None or self.final_protocol:
            return None
        ref = record.candidate_ref if isinstance(record.candidate_ref, Mapping) else {}
        frozen = ref.get("frozen_path")
        if not frozen:
            return None
        previous = label = None
        for earlier in reversed(self._history):
            earlier_ref = earlier.candidate_ref if isinstance(earlier.candidate_ref, Mapping) else {}
            if earlier.attempt_id != record.attempt_id and earlier_ref.get("frozen_path"):
                previous, label = Path(str(earlier_ref["frozen_path"])), "attempt " + earlier.attempt_id
                break
        if previous is None:
            baseline = self.evaluation_target.get("baseline")
            rid = baseline.get("reference_id") if isinstance(baseline, Mapping) else None
            if rid and rid in self._reference_candidates:
                previous, label = Path(self._reference_candidates[rid][0]), "reference " + str(rid)
        holder: dict[str, Any] = {"computed": threading.Event(), "lock": threading.Lock(), "wanted": False,
                                  "publish": None, "result": None}
        aid, run_root = record.attempt_id, self._run_root()
        disclosed = self._measured_values_disclosed()

        def run() -> None:
            try:
                scanned = scan(attempt_id=aid, path=Path(str(frozen)), run_root=run_root,
                               previous=previous, previous_label=label, values_disclosed=disclosed)
                publish = scanned if callable(scanned) else (lambda: scanned)
            except Exception as error:  # noqa: BLE001 -- a report that failed must not take the round with it
                reason = "%s: %s" % (type(error).__name__, error)

                def publish():
                    self.monitor.note_gate("practice_carryover_scan", ok=False, label="gate", attempt_id=aid,
                                           status="error", error=reason)
                    from multivac_rsi.practice_carryover import AGENT_NOTE_ERROR
                    return {"status": "error", "note": AGENT_NOTE_ERROR, "report_only": True}
            with holder["lock"]:
                holder["publish"] = publish
                go = holder["wanted"]
            holder["computed"].set()
            if go:
                # The round completed while this scan ran: it records itself now.
                self._publish_scan(holder, aid)

        self._candidate_scans[aid] = holder
        threading.Thread(target=run, name="practice-carryover-" + aid, daemon=True).start()
        return holder

    def _publish_scan(self, holder: dict[str, Any], aid: str) -> dict[str, Any]:
        try:
            holder["result"] = holder["publish"]()
        except Exception as error:  # noqa: BLE001 -- recording a report must not take the round with it
            self.monitor.note_gate("practice_carryover_scan", ok=False, label="gate", attempt_id=aid,
                                   status="error", error="%s: %s" % (type(error).__name__, error))
            from multivac_rsi.practice_carryover import AGENT_NOTE_ERROR
            holder["result"] = {"status": "error", "note": AGENT_NOTE_ERROR, "report_only": True}
        return holder["result"]

    def _scan_candidate(self, record: SubmitRecord) -> dict[str, Any] | None:
        """The Agent's feedback from ``record``'s scan, waiting for it ``candidate_scan_wait`` s at most.

        Called when the round completes, which is what lets the scan record
        itself: before this, it has only computed. A round with no scan running
        -- one scored synchronously, or restored after a restart -- starts one
        here (the scan answers from its report when one was already written).
        A scan still running past the wait is ``not_scanned`` in the feedback
        and records itself when it finishes. Exactly one of this call and the
        scan's own thread records it.
        """
        holder = self._candidate_scans.pop(record.attempt_id, None)
        if holder is None:
            holder = self._start_candidate_scan(record)
            self._candidate_scans.pop(record.attempt_id, None)
        if holder is None:
            return None
        holder["computed"].wait(max(0.0, float(self.candidate_scan_wait)))
        with holder["lock"]:
            holder["wanted"] = True
            ready = holder["publish"] is not None
        if not ready:
            from multivac_rsi.practice_carryover import SCAN_PENDING
            return {"status": "not_scanned", "report_only": True, "reason": SCAN_PENDING}
        return self._publish_scan(holder, record.attempt_id)

    def _stamp_observation(self, attempt_id: str, run_dir: Path) -> dict[str, Any]:
        """Write the observation digest beside one evaluation's receipt; the journal fields."""
        if not self.observation:
            return {}
        from multivac_rsi.observation import RECEIPT_FILE
        if run_dir.is_dir() and not run_dir.is_symlink():
            (run_dir / RECEIPT_FILE).write_text(
                json.dumps({**thaw_json(self.observation), "attempt_id": attempt_id}, indent=2, sort_keys=True)
                + "\n", encoding="utf-8")
        return {"observation_digest": self.observation.get("digest")}

    def _complete_record(self, record: SubmitRecord, dataset_scores: Mapping[str, Any]) -> None:
        from multivac_rsi.candidate_archive import compute_score_stats, find_duplicate_output_of
        evidence = None if self.final_protocol else self.monitor.audit_evidence((*self._history, record))
        art = record.candidate_ref.get("artifact") if isinstance(record.candidate_ref, Mapping) else None
        art_sha = str(art.get("sha256")) if isinstance(art, Mapping) and art.get("sha256") else None
        dup_of = find_duplicate_output_of(
            self._history,
            payload_sha256=record.payload_sha256,
            artifact_sha256=art_sha,
            exclude_attempt_id=record.attempt_id,
        )
        projected = self._project_result(record.attempt_id, dataset_scores, evidence, record=record, duplicate_output_of=dup_of)
        self._history.append(record)
        if dup_of is not None:
            self._duplicate_of[record.attempt_id] = dup_of
        if isinstance(projected.get("metrics"), Mapping):
            self._attempt_metrics[record.attempt_id] = dict(projected["metrics"])
        self._commit_objects(record, projected)
        goals = self._public_goals()
        minimize = bool(goals) and goals[0].get("direction") == "minimize"
        self._certify_round(record, projected, minimize=minimize)
        if self._target_attempt_id is None and self.iteration_stop.reached(projected.get("aggregate"), minimize=minimize):
            self._target_attempt_id = record.attempt_id
        aggregate = projected.get("aggregate")
        raw_reps = projected.get("replicates")
        if isinstance(raw_reps, list) and raw_reps:
            self._replicates[record.attempt_id] = [dict(r) for r in raw_reps if isinstance(r, Mapping)]
        elif isinstance(aggregate, (int, float)) and not isinstance(aggregate, bool):
            self._replicates[record.attempt_id] = [{"replicate_id": "r0", "score": float(aggregate), "source": "submit"}]
        if record.attempt_id in self._replicates:
            stats = compute_score_stats(
                self._replicates[record.attempt_id],
                minimize=minimize,
                ranking_metric=self.ranking_metric,
            )
            if stats["effective_score"] is not None:
                self._scores[record.attempt_id] = float(stats["effective_score"])
                if stats["n_replicates"] > 1:
                    projected = {**projected, "score_stats": stats, "score": float(stats["effective_score"]), "aggregate": float(stats["effective_score"])}
        elif isinstance(aggregate, (int, float)) and not isinstance(aggregate, bool):
            self._scores[record.attempt_id] = float(aggregate)
        scanned = self._scan_candidate(record)
        if scanned is not None:
            # A copy: what the round certified above is what was scored.
            projected = {**projected, "practice_carryover": scanned}
        self._last_result = projected
        self._saw_last_result = False
        self._persist_state()
        self._publish_iteration_status(feedback_read=False)
        ref = record.candidate_ref
        artifact = ref.get("artifact") if isinstance(ref, Mapping) else None
        observed = self._stamp_observation(record.attempt_id, self._evaluation_run_dir(record.attempt_id))
        submit_fields: dict[str, Any] = {
            "ok": True,
            "attempt_id": record.attempt_id,
            "kind": record.kind,
            "path": record.payload_path,
            **observed,
            "digest": record.payload_sha256[:16],
            "aggregate": projected.get("aggregate"),
            "capability_ok": projected.get("capability_ok"),
            "improved": projected.get("improved"),
            "scores": _score_snapshot(projected),
            "changed_surface": record.changed_surface or None,
            "rationale": record.rationale or None,
            "candidate_fingerprint": str(artifact.get("sha256"))[:16] if isinstance(artifact, Mapping) else None,
        }
        if evidence is not None:
            submit_fields["improvement_ok"] = evidence.evidence_ok
        self.monitor.note_gate("submit", **submit_fields)
        self._maybe_record_attempt_checkpoint(record, projected)

    def _maybe_record_attempt_checkpoint(self, record: SubmitRecord, projected: Mapping[str, Any]) -> None:
        """Best-effort attempt checkpoint persistence after finalized completion.

        Never fails an evaluation. Lazily imports
        :func:`multivac_rsi.attempt_checkpoint.record_attempt_checkpoint` when
        available so broker operation remains decoupled and zero-overhead if the
        checkpoint module is absent.
        """
        if self.on_attempt_completed is not None:
            try:
                self.on_attempt_completed(record, dict(projected))
            except Exception:  # noqa: BLE001 - best-effort hook never fails an evaluation
                logging.getLogger(__name__).debug(
                    "on_attempt_completed hook failed for %s", record.attempt_id, exc_info=True
                )
        if self.final_protocol or self._state_path is None:
            return
        try:
            from multivac_rsi.attempt_checkpoint import record_attempt_checkpoint
        except ImportError:
            return
        try:
            run_dir = self._state_path.parent.parent
            harness = ""
            session_id = ""
            cfg_path = run_dir / "control" / "run_config.json"
            if cfg_path.is_file() and not cfg_path.is_symlink():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                agent_cfg = cfg.get("agent") if isinstance(cfg, Mapping) else None
                if isinstance(agent_cfg, Mapping):
                    harness = str(agent_cfg.get("harness") or "")
                    session_id = str(agent_cfg.get("session_id") or "")
            ledger_path = run_dir / "ledger.jsonl"
            record_attempt_checkpoint(
                run_dir,
                record.attempt_id,
                workspace_source=self.workroot if self.workroot.is_dir() else None,
                harness=harness,
                session_id=session_id,
                broker_state_path=self._state_path,
                ledger_path=ledger_path if ledger_path.is_file() else None,
            )
        except Exception:  # noqa: BLE001 - best-effort checkpoint never fails an evaluation
            logging.getLogger(__name__).debug(
                "attempt checkpoint persistence failed for %s", record.attempt_id, exc_info=True
            )

    def _outcome_record(self, receipt: Any) -> dict | None:
        """One evaluation's checked outcome record, or None when it has none.

        Every rule that judges a measurement by its outcomes reads it through
        here, so two of them cannot come to read different things. A record
        that does not hold together is None, the same as no record at all:
        ``malformed`` is a distinction for a reader that reports
        (``outcome_classes.report``), not for a rule that refuses.
        """
        from multivac_rsi import outcome_classes
        metadata = (receipt.get("metadata") if isinstance(receipt, Mapping)
                    else getattr(receipt, "metadata", None))
        try:
            return outcome_classes.read(metadata)
        except outcome_classes.OutcomeClassError:
            return None

    def _refuse_unmeasured_round(self, receipt: Any, *, reference_id: str | None = None) -> None:
        """Refuse to complete a candidate round or a reference that was unmeasured.

        The evaluation's outcome record (``multivac_rsi.outcome_classes``) is
        the one place a plugin says, per unit, whether anything was measured.
        When :func:`outcome_classes.unmeasured` returns ``True`` -- no unit was
        ``scored`` AND the evaluation lacked an error-free non-timeout
        completion (covering all-timeout, timeout+error, all-error, and
        ``scored == 0`` with ``error > 0``) -- the receipt's metrics do not
        reflect a valid measurement. By contrast, when ``scored == 0`` with
        ``rejected + no_submission >= 1`` and ``error == 0``, the evaluation
        completed cleanly without infra/runtime error and is accepted as a
        valid zero/penalty score.

        Raised as an evaluator failure, so it goes where every failed
        evaluation goes: written beside the receipt
        (``finalization_error.json``), never into ``_history`` -- so it counts
        towards neither ``min_attempts`` nor ``max_attempts``, opens no layer
        boundary, and the same candidate may be submitted again. Partial
        measurements (``scored > 0``), clean zero/penalty completions, and
        missing or malformed records all leave the round or reference accepted.
        A final protocol's measurement is judged in :meth:`_submit_designated`.

        A reference evaluation is judged the same way (``reference_id``):
        refused, it is a failed reference written beside its receipt, keyed
        :data:`REFERENCE_UNMEASURED_KEY` (not retryable) for
        ``REFERENCE_FAILURE_CAP``, and the Agent may ask for it again until
        the cap stops it.
        """
        if self.final_protocol:
            # The same judgement, made where it can say what it judged: a final
            # measurement is refused in ``_submit_designated``, which has the
            # label, the split and the evaluation's own handle to put in the
            # record it writes. Judged here it would be an unnamed finalization
            # error beside a receipt instead.
            return
        from multivac_rsi import outcome_classes
        record = self._outcome_record(receipt)
        if not outcome_classes.unmeasured(record):
            return
        counts = (record["items"], outcome_classes.counts_text(record))
        if reference_id is not None:
            raise EvalBrokerError(
                "reference %s was not measured cleanly: across %d units (%s in the receipt's "
                "outcome record), none was scored and the evaluation lacked an error-free "
                "non-timeout completion; the reference is not completed and nothing is compared "
                "against it. Fix what made the units fail and request it again"
                % ((reference_id,) + counts), "runtime")
        raise EvalBrokerError(
            "this round was not measured cleanly: across %d units (%s in the receipt's "
            "outcome record), none was scored and the evaluation lacked an error-free "
            "non-timeout completion; the round is not completed and not counted as an attempt. "
            "Fix what made the units fail and submit again" % counts, "runtime")

    def _certify_round(self, record: SubmitRecord, projected: Mapping[str, Any], *,
                       minimize: bool) -> None:
        """Certify this round's score against the declared stop threshold.

        The comparison was already being made, by ``iteration_stop.reached``
        on the next line, and it produced no verdict anybody could read back:
        only the side effect of setting ``_target_attempt_id``. ``certify`` is
        the evaluator's product for exactly that, and the level that declares
        it is the billed one -- so this records the verdict and changes nothing
        about what is *done* with it, which belongs on the loop's
        experiment-to-observe connection and not here.

        A run whose stop declares no score threshold has nothing to certify
        against, so nothing is produced. That is most runs today: epfl6 stops
        on attempts. ``certify`` itself refuses a level that does not certify
        and a score that is not finite, and such a refusal is journalled rather
        than raised: the evaluation is already measured and billed, and losing
        the round to keep the record would cost more than the record is worth.
        """
        from multivac_rsi.eval_levels import EvalLevelError, GATE_LEVEL, SEALED_LEVEL, certify
        threshold = self.iteration_stop.threshold
        goals = self._public_goals()
        metric = str((goals[0].get("id") if goals else "") or "")
        if threshold is None or not metric:
            return
        level = SEALED_LEVEL if self.final_protocol else GATE_LEVEL
        try:
            verdict = certify(level, metric=metric, value=projected.get("aggregate"),
                              threshold=float(threshold),
                              direction="minimize" if minimize else "maximize",
                              profile_id=str(self.evaluation_target.get("config_id") or ""))
        except EvalLevelError as error:
            self.monitor.note_gate("certified_verdict", ok=False, attempt_id=record.attempt_id,
                                   metric=metric, error=str(error))
            return
        self.monitor.note_gate("certified_verdict", ok=True, attempt_id=record.attempt_id,
                               **verdict.to_dict())

    def _refresh_evaluations(self) -> None:
        for aid in tuple(self._pending_evaluations):
            self._attempt_status_payload(aid, include_score_fields=False)

    def submission_identity(self,attempt_id):
        """Trusted service corroboration; no scoring or feedback consumption."""
        with self._evaluation_result_lock:
            entry=self._pending_evaluations.get(attempt_id)
            record=entry['record'] if entry is not None else next((item for item in self._history if item.attempt_id==attempt_id),None)
            if record is None:return None
            ref=record.candidate_ref or {}
            return thaw_json(freeze_json({'attempt_id':record.attempt_id,'kind':record.kind,
                'rationale':record.rationale,'changed_surface':record.changed_surface,
                'artifact_sha256':ref.get('artifact',{}).get('sha256'),
                'provenance':ref.get('metadata',{}).get('provenance',{})}))

    def recovery_binding(self):
        """Host-only checkpoint location and fixed protocol identity."""
        from multivac_rsi.operation_evidence import _digest
        if self._state_path is None:raise ValueError('Broker has no retained checkpoint')
        return {'schema_version':'multivac_rsi.eval_broker_binding.v1','state_path':str(self._state_path.resolve()),
                'target_sha256':_digest(self.evaluation_target)}

    @staticmethod
    def _released_candidates(state_path):
        """Frozen candidate paths this run gave up, from its own eviction record.

        The weight retention budget removes the generations a run has moved
        past, and one of the three paths of such a generation is the Broker's
        frozen copy. Verifying a retained candidate's bytes is right for every
        other reason they could be missing; for this one the bytes are gone by
        design, and the run's own ledger
        (:func:`multivac_rsi.storage.released_weight_paths`) is what says so.
        Measured before this: a run that reached its ceiling could not be
        resumed at all -- ``saved candidate digest differs`` on the first
        released generation, naming neither the budget nor the row that
        recorded it. The budget never gives up the selected candidate, the
        current best or an unsettled evaluation
        (:data:`multivac_rsi.weight_sets.PROTECTIONS`), so a record this
        excuses is one nothing scores again.
        """
        from multivac_rsi.storage import released_weight_paths
        run_dir=Path(state_path).parent.parent
        return {(run_dir/relative).resolve() for relative in released_weight_paths(run_dir)}

    @staticmethod
    def checkpoint_submission_identities(binding):
        """Read original submission identities without starting an evaluator."""
        if not isinstance(binding,dict) or set(binding)!={'schema_version','state_path','target_sha256'} or legacy_identifiers.current(binding['schema_version'])!='multivac_rsi.eval_broker_binding.v1':
            raise ValueError('Broker recovery binding differs')
        path=Path(binding['state_path'])
        if path.is_symlink() or not path.is_file():raise ValueError('Broker checkpoint missing or linked')
        raw=json.loads(path.read_text(encoding='utf-8'))
        if legacy_identifiers.current(raw.get('schema'))!='multivac_rsi.eval_broker_state.v2':raise ValueError('Broker checkpoint schema differs')
        identities={};released=EvalBroker._released_candidates(path)
        for record in [*raw['history'],*(item['record'] for item in raw['candidate_evaluations'].values())]:
            ref=record.get('candidate_ref') or {}
            frozen=ref.get('frozen_path');candidate=Path(frozen) if isinstance(frozen,str) else None
            if candidate is not None and not candidate.resolve().is_relative_to((path.parent/'frozen_candidates').resolve()):
                raise ValueError('Broker checkpoint candidate is outside retained storage')
            if not (candidate is not None and not candidate.exists() and candidate.resolve() in released):
                if payload_digest(kind=record['kind'],answers=record['answers'],path=candidate)!=record['payload_sha256']:
                    raise ValueError('Broker checkpoint candidate integrity differs')
            identity={'attempt_id':record['attempt_id'],'kind':record['kind'],'rationale':record['rationale'],
                'changed_surface':record['changed_surface'],'artifact_sha256':ref.get('artifact',{}).get('sha256'),
                'provenance':ref.get('metadata',{}).get('provenance',{})}
            previous=identities.get(identity['attempt_id'])
            if previous is not None and previous!=identity:raise ValueError('Broker checkpoint submission identities conflict')
            identities[identity['attempt_id']]=identity
        return identities

    def _note_reference_identity(self, record: SubmitRecord, receipt: Any) -> None:
        """Journal a candidate that is, or behaves as, a reference -- a fact, not a refusal.

        Two identities are compared, each with what it is comparable to:

        * **content** -- the candidate's digest (what the evaluator was handed
          and, by ``validate_evaluation_receipt``, what it reports it executed)
          against each reference's frozen digest;
        * **behaviour** -- the receipt's ``output_artifact_sha256`` (a digest
          of everything the candidate produced, for evaluators that report
          one) against the same field of each completed reference receipt.

        A candidate with new content and the reference's output scored exactly
        the reference on every instance, and nothing said why. On tasr26
        (rsihub run 20261115c) all three loop candidates did that, and the
        identical outputs were read as the platform evaluating the baseline in
        their place. It was not -- the candidates themselves wrote no
        segment-routing path -- and this note is what makes the two cases tell
        apart from the journal alone. It is diagnostic: a failure to read a
        reference receipt never touches the candidate's result.
        """
        try:
            metadata = getattr(receipt, "metadata", None)
            output = metadata.get("output_artifact_sha256") if isinstance(metadata, Mapping) else None
            same_content, same_output = [], []
            for rid, raid in sorted(self._reference_attempts.items()):
                bound = self._reference_candidates.get(rid)
                if bound is not None and bound[1] == record.payload_sha256:
                    same_content.append(rid)
                entry = self._pending_evaluations.get(raid)
                if not isinstance(output, str) or not output or entry is None \
                        or not entry.get("finalized") or entry.get("error"):
                    continue
                theirs = getattr(self.evaluation_backend.receipt(entry["handle"]), "metadata", None)
                if isinstance(theirs, Mapping) and theirs.get("output_artifact_sha256") == output:
                    same_output.append(rid)
        except Exception:  # noqa: BLE001 - a diagnostic never fails a measured attempt
            return
        if same_content or same_output:
            self.monitor.note_gate(
                "candidate_matches_reference", ok=True, attempt_id=record.attempt_id,
                candidate_sha256=record.payload_sha256[:16],
                content_same_as=same_content or None, output_same_as=same_output or None,
                output_sha256=output[:23] if isinstance(output, str) else None)

    def attempt_status(self, req: Mapping[str, Any]) -> dict[str, Any]:
        return self._attempt_status_payload(str(req.get("attempt_id") or ""))

    def _attempt_status_payload(
        self,
        aid: str,
        *,
        score_view: Mapping[str, Any] | None = None,
        include_score_fields: bool = True,
    ) -> dict[str, Any]:
        with self._evaluation_result_lock:
            entry = self._pending_evaluations.get(aid)
            if entry is None:
                if any(record.attempt_id == aid for record in self._history):
                    status_doc: dict[str, Any] = {
                        "attempt_id": aid,
                        "status": "completed",
                        "terminal": True,
                    }
                    if include_score_fields:
                        status_doc.update(self._attempt_score_fields(aid, view=score_view))
                    return status_doc
                raise EvalBrokerError("unknown evaluation attempt_id", "policy")
            state = self._observe_evaluation(entry, self.evaluation_backend.status(entry["handle"]))
            if not entry["finalized"] and state.state in {"completed", "failed", "cancelled"}:
                if state.state == "completed":
                    receipt = self.evaluation_backend.receipt(entry["handle"])
                    try:
                        if receipt is None:
                            raise EvalBrokerError("completed evaluation has no receipt", "runtime")
                        expected_digest = (entry["candidate_sha256"] if entry.get("reference_id")
                                           else entry["record"].payload_sha256)
                        if entry.get("reference_id"):
                            metrics = self._adapter_metrics(receipt, candidate_sha256=expected_digest)["_adapter"]
                            try:
                                self._refuse_unmeasured_round(receipt, reference_id=entry["reference_id"])
                            except EvalBrokerError:
                                # Deterministic: the same reference meets the same
                                # cause again, so the retry cap may stop it.
                                entry["failure_key"] = list(REFERENCE_UNMEASURED_KEY)
                                raise
                            entry["metrics"] = metrics
                            self.monitor.note_gate("reference_completed", ok=True, reference_id=entry["reference_id"],
                                attempt_id=aid, candidate_sha256=entry["candidate_sha256"], metrics=entry["metrics"])
                            ceiling = (self.reference_ceiling(entry["metrics"], self._evaluation_run_dir(aid))
                                       if self.reference_ceiling else None)
                            if ceiling:
                                logging.getLogger(__name__).warning("reference %s: %s", entry["reference_id"], ceiling)
                                self.monitor.note_gate("reference_at_metric_ceiling", ok=False,
                                                       reference_id=entry["reference_id"], attempt_id=aid,
                                                       reason=ceiling)
                        else:
                            metrics = self._adapter_metrics(receipt, candidate_sha256=expected_digest)
                            self._refuse_unmeasured_round(receipt)
                            self._complete_record(entry["record"], metrics)
                            self._note_reference_identity(entry["record"], receipt)
                    except EvaluationProjectionError as exc:
                        entry["error"] = str(exc)
                        entry["rejected"] = True
                        self._record_finalization_error(aid, entry, exc, rejected=True)
                    except EvalBrokerError as exc:
                        entry["error"] = str(exc)
                        self._record_finalization_error(aid, entry, exc, rejected=False)
                    except Exception as exc:  # noqa: BLE001 - never a silently unfinalized evaluation
                        entry["error"] = "%s: %s" % (type(exc).__name__, exc)
                        entry["rejected"] = True
                        self._record_finalization_error(aid, entry, exc, rejected=True)
                public_state = ("rejected" if entry.get("rejected")
                                else "failed" if entry["error"] else state.state)
                if not entry.get("reference_id"):
                    if state.state != "cancelled":
                        # The one place a candidate evaluation settles, synchronous
                        # or not. Completed into the history is measured; failed,
                        # refused as unmeasured (fix-v) or rejected is not.
                        # Cancelled is somebody's decision and is neither.
                        self._count_evaluation(measured=(state.state == "completed"
                                                         and not entry["error"]
                                                         and not entry.get("rejected")))
                    if public_state in {"failed", "rejected", "cancelled"}:
                        entry["terminal_state"] = public_state
                        self._submission_outcomes[aid] = (
                            "failed" if public_state in {"failed", "rejected"} else "refused"
                        )
                entry["finalized"] = True
                self._persist_state()
            else:
                public_state = ("rejected" if entry.get("rejected")
                                else "failed" if entry["error"] else state.state)
            failure = None
            if public_state == "failed":
                from multivac_rsi.evaluation_backend import EvaluationFailure
                declared = getattr(state, "failure", None)
                failure = (EvaluationFailure("evaluator") if entry["error"] else
                           declared if isinstance(declared, EvaluationFailure) else EvaluationFailure("unknown"))
            observed_at=time.time()
            started=state.started_at if state.started_at is not None else state.created_at
            elapsed=max(0.0,(state.ended_at if state.ended_at is not None else observed_at)-started)
            configured_timeout=self.evaluation_target.get('evaluator_runtime',{}).get('timeout_s')
            timing={'elapsed_s':elapsed,'observation_scope':'evaluation_backend'}
            if type(configured_timeout) in (int,float) and math.isfinite(configured_timeout) and configured_timeout>0:
                timing['configured_timeout_s']=configured_timeout
            failure_fields: dict[str, Any] = {}
            if failure is not None:
                stage = failure.sanitized_stage()
                held_s = failure.sanitized_held_s()
                if stage is not None:
                    failure_fields["failure_stage"] = stage
                if held_s is not None:
                    failure_fields["held_s"] = held_s
                if failure.kind == "infrastructure":
                    failure_fields["infra_error_rate"] = 1.0
            completed_score_fields = (
                self._attempt_score_fields(aid, view=score_view)
                if include_score_fields and public_state == "completed" and not entry.get("reference_id")
                else {}
            )
            return {"attempt_id": aid, "status": public_state,
                    "terminal":public_state in {'completed','failed','cancelled','rejected'},
                    **timing, "evaluation_handle": entry["handle"].agent_projection(),
                    **({"reference_id": entry["reference_id"], "metrics": dict(entry.get("metrics", {}))} if entry.get("reference_id") and public_state == "completed" else {}),
                    **completed_score_fields,
                    **({"error": "evaluation failed; evaluator diagnostics retained by Host",
                        "failure": failure.agent_projection(),
                        **failure_fields} if failure is not None else {}),
                    # Not a failure and not a completion: the evaluation ran and
                    # the Host could not accept what it produced. Said in full,
                    # because the Agent's next move differs -- there is nothing
                    # for it to retry, and the text it would need is not its to
                    # read (it can name held-out instances).
                    **({"error": "the evaluation completed and the Host could not accept its result; "
                                 "the finalization error is retained by Host. Retrying the evaluation "
                                 "cannot change it",
                        "retryable": False,
                        "finalization_error": {"type": entry.get("error_type") or "EvalBrokerError"}}
                       if public_state == "rejected" else {})}

    def _record_finalization_error(self, attempt_id: str, entry: dict[str, Any],
                                   exc: BaseException, *, rejected: bool) -> None:
        """Put a finalization failure where an operator will find it afterwards.

        ``entry["error"]`` lives in this process and nowhere else, and one run
        paid for that. In ``aisle-pka-smoke-20261117e`` a reference evaluation
        whose receipt was measured, signed and on disk was refused at
        finalization; the controller's stdout was not captured, so the exception
        existed in no file, and the operator was left with "the reference
        evaluation failed" and no way to learn what about it failed. The error is
        therefore written beside the receipt it could not accept and announced on
        the journal with its exception type, so a blocked run stays diagnosable
        after the process that blocked it is gone.
        """
        entry["error_type"] = type(exc).__name__
        detail = {
            "schema_version": "multivac_rsi.evaluation_finalization_error.v1",
            "attempt_id": attempt_id,
            "reference_id": entry.get("reference_id"),
            "purpose": "reference" if entry.get("reference_id") else "candidate",
            "evaluation_id": entry["handle"].id,
            "backend_state": "completed",
            "accepted": False,
            "public_status": "rejected" if rejected else "failed",
            "retryable": not rejected,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "recorded_at": time.time(),
        }
        written: str | None = None
        try:
            run_dir = entry["handle"].run_dir
            run_dir.mkdir(parents=True, exist_ok=True)
            path = run_dir / "finalization_error.json"
            path.write_text(json.dumps(detail, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            written = str(path)
        except OSError:
            written = None
        self.monitor.note_gate(
            "evaluation_finalization_failed", ok=False, attempt_id=attempt_id,
            reference_id=entry.get("reference_id"), purpose=detail["purpose"],
            evaluation_id=detail["evaluation_id"], public_status=detail["public_status"],
            retryable=detail["retryable"], error_type=detail["error_type"],
            error=str(exc), recorded_at=written)

    def wait_attempt(self, req: Mapping[str, Any]) -> dict[str, Any]:
        aid = str(req.get("attempt_id") or "")
        entry = self._pending_evaluations.get(aid)
        if entry is None:
            return self.attempt_status(req)
        timed_out = False
        try:
            self._observe_evaluation(entry, self.evaluation_backend.wait(entry["handle"], timeout_s=float(req.get("timeout_s", 120))))
        except TimeoutError:
            timed_out = True
        result = self.attempt_status(req)
        if timed_out:
            result["observation_timed_out"] = True
        return result

    def cancel_attempt(self, req: Mapping[str, Any]) -> dict[str, Any]:
        aid = str(req.get("attempt_id") or "")
        entry = self._pending_evaluations.get(aid)
        if entry is None:
            return self.attempt_status(req)
        state = self._observe_evaluation(entry, self.evaluation_backend.status(entry['handle']))
        if state.state in {'queued', 'running'} and not getattr(self._evaluation_capabilities,
                'cancel_pending' if state.state == 'queued' else 'cancel_running'):
            raise EvalBrokerError('evaluation backend does not support cancellation in this state', 'policy')
        self._observe_evaluation(entry, self.evaluation_backend.cancel(entry["handle"]))
        return self.attempt_status(req)

    def active_evaluations(self) -> int:
        """Evaluations the backend has not finished yet (queued or running).

        One the backend has finished is settled here before it stops counting,
        so a caller that reads 0 then finds its score recorded. Without that,
        the drain at the session's end read 0 while the result was still
        unrecorded, and the hand-over found "no scored attempt" in the same
        second the attempt's submit row was written (Q8 smoke, 2026-11-30).
        """
        with self._evaluation_result_lock:
            pending = [(aid, entry["handle"]) for aid, entry in self._pending_evaluations.items()
                       if not entry["finalized"]]
        running = 0
        for aid, handle in pending:
            try:
                if self.evaluation_backend.status(handle).state in {"completed", "failed", "cancelled"}:
                    self.attempt_status({"attempt_id": aid})
                    continue
            except Exception as error:  # noqa: BLE001 -- one attempt's settle never ends the drain
                # Counted as still running, so the drain keeps waiting (bounded)
                # rather than finalizing without it -- the loss this method
                # exists to prevent, by another route.
                self.monitor.note_gate("evaluation_settle_failed", ok=False, attempt_id=aid,
                                       error_type=type(error).__name__, error=str(error)[:300])
            running += 1
        return running

    def close(self) -> None:
        close = getattr(self.evaluation_backend, "close", None)
        if callable(close):
            close()
            self._refresh_evaluations()

    def _frozen_candidate_path(
        self,
        attempt_id: str,
        live_path: Path | None,
        candidate_ref: Mapping[str, object] | None,
    ) -> Path | None:
        """Restore a source candidate into Host run storage before scoring."""
        if (
            live_path is None
            or not candidate_ref
            or self.artifact_adapter is None
            or not callable(getattr(self.artifact_adapter, "restore", None))
        ):
            return live_path
        artifact = candidate_ref.get("artifact")
        if not isinstance(artifact, Mapping):
            return live_path
        root = self._run_root() / "frozen_candidates" / attempt_id
        destination = root / live_path.name
        restored = self.artifact_adapter.restore(
            json.dumps(dict(artifact), sort_keys=True), destination=destination
        )
        return Path(restored)

    def last_result(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._refresh_evaluations()
        self._reject_profile_path(req)
        if self._last_result is None:
            pending=[aid for aid,entry in self._pending_evaluations.items() if not entry.get('finalized')]
            if pending:
                # An asynchronous evaluation without a receipt is neither a
                # policy rejection nor feedback. Do not unlock another attempt.
                self.monitor.note_gate('last_result',ok=True,status='pending')
                return {'status':'pending','attempt_ids':pending,'feedback_read':False,
                        'next_operation':'eval.wait'}
            self.monitor.note_gate("last_result", ok=False, error=event_outcome.NO_EVAL_RESULT)
            references=sorted(self._reference_attempts.values())
            # Reference scores are not attempt feedback; point at where they are reported.
            hint=("; reference metrics are reported by eval.status for attempt_id "+", ".join(references)
                  if references else "")
            raise EvalBrokerError(event_outcome.NO_EVAL_RESULT+hint, "policy")
        self._saw_last_result = True
        snap = dict(self._last_result)
        self._persist_state()
        self._publish_iteration_status(feedback_read=True)
        self.monitor.note_gate(
            "last_result",
            ok=True,
            attempt_id=snap.get("attempt_id"),
            aggregate=snap.get("aggregate"),
            improvement_ok=_improvement_ok(snap),
            capability_ok=snap.get("capability_ok"),
            improved=snap.get("improved"),
            scores=_score_snapshot(snap),
        )
        return snap

    def list_candidates(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Read-only objective listing of completed candidates and their lineage DAG."""
        self._refresh_evaluations()
        self._reject_profile_path(req)
        req = req or {}
        from multivac_rsi.candidate_archive import list_candidates as _list_candidates
        goals = self._public_goals()
        minimize = bool(goals) and goals[0].get("direction") == "minimize"
        limit = req.get("limit")
        offset = int(req.get("offset") or 0)
        return _list_candidates(
            self._history,
            self._scores,
            replicates_by_attempt=self._replicates,
            duplicate_of_by_attempt=self._duplicate_of,
            public_metrics_by_attempt=self._attempt_metrics,
            minimize=minimize,
            ranking_metric=self.ranking_metric,
            limit=(None if limit is None else int(limit)),
            offset=offset,
        )

    def checkout_candidate(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """Safely copy a frozen historical candidate into a workroot-relative destination."""
        self._refresh_evaluations()
        self._reject_profile_path(req)
        aid = str(req.get("attempt_id") or "").strip()
        dest = str(req.get("dest") or "").strip()
        overwrite = bool(req.get("overwrite", False))
        if not aid or not dest:
            raise EvalBrokerError("eval.checkout requires attempt_id and dest", "invalid")
        record = next((item for item in self._history if item.attempt_id == aid), None)
        if record is None:
            raise EvalBrokerError(f"completed attempt_id not found: {aid!r}", "policy")
        from multivac_rsi.candidate_archive import safe_checkout_frozen_candidate
        try:
            result = safe_checkout_frozen_candidate(
                attempt_id=aid,
                dest_rel=dest,
                workspace_root=self.workroot,
                frozen_root=self._run_root() / "frozen_candidates",
                record=record,
                artifact_adapter=self.artifact_adapter,
                overwrite=overwrite,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise EvalBrokerError(str(exc), "policy") from exc
        self.monitor.note_gate("checkout", ok=True, attempt_id=aid, dest=result["dest"])
        return result

    def replicate_attempt(self, req: Mapping[str, Any], *, requester: Requester = Requester.AGENT) -> dict[str, Any]:
        """Re-evaluate an existing finalized attempt's frozen artifact and merge mean/std/lcb.

        Bills evaluation compute normally, never creates a new attempt_id, never increments
        completed_attempt_count / min_attempts, never relaxes submit_attempt duplicate anti-cheat,
        and never takes max over replicates.
        """
        self._refresh_evaluations()
        self._reject_profile_path(req)
        if requester is Requester.AGENT:
            self._after_selection("replicating an attempt")
        aid = str(req.get("attempt_id") or "").strip()
        if not aid:
            raise EvalBrokerError("eval.replicate requires attempt_id", "invalid")
        record = next((item for item in self._history if item.attempt_id == aid), None)
        if record is None:
            raise EvalBrokerError(f"completed attempt_id not found: {aid!r}", "policy")
        live_path = None if not record.payload_path else resolve_workroot_path(self.workroot, record.payload_path)
        frozen_path = self._frozen_candidate_path(aid, live_path, record.candidate_ref)
        rep_index = len(self._replicates.get(aid) or ())
        rep_id = f"r{rep_index}"
        rep_run_dir = self._evaluation_run_dir(aid) / f"replicate_{rep_id}"
        rep_run_dir.mkdir(parents=True, exist_ok=True)
        if self.evaluation_backend is not None:
            target = thaw_json(self.evaluation_target)
            target["execution_context"] = {
                "attempt_id": aid,
                "candidate_sha256": record.payload_sha256,
                "purpose": "replicate",
                "replicate_id": rep_id,
                "requester": requester.value,
            }
            handle = self.evaluation_backend.evaluate(
                frozen_path if frozen_path is not None else dict(record.answers),
                target,
                run_dir=rep_run_dir,
            )
            self._validate_handle(aid, handle)
            status = self.evaluation_backend.wait(handle)
            receipt = getattr(status, "receipt", None)
            if receipt is None:
                raise EvalBrokerError("replicate evaluation failed; diagnostics retained by Host", "runtime")
            dataset_scores = self._adapter_metrics(receipt, candidate_sha256=record.payload_sha256)
        else:
            dataset_scores = self._score_all(
                aid,
                record.answers,
                candidate_sha256=record.payload_sha256,
                requester=requester,
                path=frozen_path,
                repeats_per_task=1,
            )
        goals = self._public_goals()
        minimize = bool(goals) and goals[0].get("direction") == "minimize"
        metrics = dict(dataset_scores.get("_adapter") or {})
        primary = str(goals[0].get("id") or "") if goals else (next(iter(metrics)) if len(metrics) == 1 else None)
        rep_score = metrics.get(primary) if primary else None
        if not isinstance(rep_score, (int, float)) or isinstance(rep_score, bool):
            raise EvalBrokerError("replicate evaluation produced no primary score", "runtime")
        reps = list(self._replicates.get(aid) or ())
        if not reps and aid in self._scores:
            reps.append({"replicate_id": "r0", "score": float(self._scores[aid]), "source": "submit"})
        reps.append({"replicate_id": rep_id, "score": float(rep_score), "source": "replicate"})
        self._replicates[aid] = reps
        from multivac_rsi.candidate_archive import compute_score_stats
        stats = compute_score_stats(reps, minimize=minimize, ranking_metric=self.ranking_metric)
        self._scores[aid] = float(stats["effective_score"])
        if isinstance(self._last_result, Mapping) and self._last_result.get("attempt_id") == aid:
            self._last_result = {
                **self._last_result,
                "score": float(stats["effective_score"]),
                "aggregate": float(stats["effective_score"]),
                "replicates": list(reps),
                "score_stats": stats,
            }
        self._persist_state()
        self._publish_iteration_status(feedback_read=self._saw_last_result)
        self.monitor.note_gate(
            "replicate",
            ok=True,
            attempt_id=aid,
            replicate_id=rep_id,
            replicate_score=float(rep_score),
            effective_score=float(stats["effective_score"]),
            n_replicates=stats["n_replicates"],
        )
        return {
            "attempt_id": aid,
            "replicate_id": rep_id,
            "replicate_score": float(rep_score),
            "replicates": list(reps),
            "score_stats": stats,
            "score": float(stats["effective_score"]),
            "completed_attempts": self.completed_attempt_count(),
        }

    def completed_attempt_count(self) -> int:
        """Billed attempts this session completed (its history), for a run's ending."""
        return len(self._history)

    def scored_attempts(self) -> tuple[dict[str, Any], ...]:
        """Every completed attempt that carries a primary score, in completion order.

        :meth:`best_scored_attempt` reduces this to one by the configured
        direction, and for a score that is a property of the attempt alone
        that reduction is the whole rule: the number recorded when the attempt
        was submitted is still true at the end.

        A score that ranks a candidate against the other attempts is a
        property of the *pool*, so a recorded number goes stale as soon as
        another attempt completes, and a rule like that cannot be applied to
        one record at a time. It needs the pool, and this is it. Like
        :meth:`best_scored_attempt` it reads what has been measured and
        selects nothing.
        """
        return tuple({"attempt_id": record.attempt_id, "score": self._scores[record.attempt_id],
                      # Where this attempt's own receipts are, for a rule that
                      # has to read them. Host-side only: it is a path on the
                      # Host's disk, it is dropped where the designated
                      # candidate is built, and it reaches nothing a run
                      # reports and nothing the Agent is shown.
                      "evaluation_run_dir": str(self._evaluation_run_dir(record.attempt_id))}
                     for record in self._history if record.attempt_id in self._scores)

    def best_scored_attempt(self) -> dict[str, Any] | None:
        """The completed attempt with the best primary score, by the configured direction.

        This reads what has already been measured; it selects nothing, because
        selecting a candidate is the research decision and stays the Agent's.
        A run stopped before the Agent could select -- the base of
        epfl6-layered-20261102b was signalled from the layer above it while it
        was mid-evaluation -- otherwise reports nothing at all, and three
        scored rounds plus a selectable best attempt went with it.
        """
        scored = [(item["attempt_id"], item["score"]) for item in self.scored_attempts()]
        if not scored:
            return None
        goals = self._public_goals()
        minimize = bool(goals) and goals[0].get("direction") == "minimize"
        attempt_id, score = (min if minimize else max)(scored, key=lambda pair: pair[1])
        ranked = self._pool_designation(self.scored_attempts())
        rule = {}
        if ranked is not None:
            scored_map = dict(scored)
            if ranked.get("attempt_id") in scored_map:
                attempt_id = ranked["attempt_id"]
                score_at_submit = scored_map[attempt_id]
                pool_share = ranked.get("pool_share_by_attempt")
                score = (
                    float(pool_share[attempt_id])
                    if isinstance(pool_share, Mapping) and attempt_id in pool_share
                    else score_at_submit
                )
                rule = {
                    "rule": "pool_rank",
                    "pool_size": ranked.get("pool_at_final"),
                    "score_at_submit": score_at_submit,
                }
            else:
                rule = {"rule": "recorded_best", "pool_rank_unusable": ranked.get("error")
                        or "the pool designated no scored attempt"}
        # The split this session is bound to, named in the record. These scores
        # come from the gate target, which for every configured task so far is
        # a feedback split and not the split a finished run is scored on (for
        # epfl-lut6-synthesis: validation, while the final protocol measures
        # test). The same frozen baseline solver scores 1.5773059818086757 on
        # validation and 1.9255725086499347 on test, so a reader who cannot see
        # which split a number came from can mistake one for the other.
        return {"attempt_id": attempt_id, "score": score, "scored_attempts": len(scored),
                "completed_attempts": len(self._history),
                "direction": "minimize" if minimize else "maximize",
                "metric": str(goals[0].get("id")) if goals else None,
                "split": (str(self.evaluation_target.get("split"))
                          if self.evaluation_target.get("split") is not None else None),
                "measured_on": "final_protocol" if self.final_protocol else "gate_session",
                **rule}

    WEIGHT_CANDIDATE_KINDS = frozenset({"weights", "final_model"})

    def best_candidate_weights(self) -> dict[str, Any] | None:
        """Generic descriptor of the best scored weight/adapter artifact, or None.

        Purely artifact-kind driven: returns ``None`` whenever there is no
        scored candidate or the best scored attempt is not a weight/adapter
        artifact. Never inspects task-specific fields.
        """
        best = self.best_scored_attempt()
        if best is None:
            return None
        aid = best["attempt_id"]
        record = next((item for item in self._history if item.attempt_id == aid), None)
        if record is None or record.kind not in self.WEIGHT_CANDIDATE_KINDS:
            return None
        ref = record.candidate_ref or {}
        artifact = ref.get("artifact") if isinstance(ref, Mapping) else None
        artifact_id = artifact.get("id") if isinstance(artifact, Mapping) else None
        frozen_path = ref.get("frozen_path") if isinstance(ref, Mapping) else None
        artifact_path = Path(str(frozen_path)) if frozen_path else None
        if artifact_path is None and isinstance(artifact, Mapping) and self.artifact_adapter is not None:
            try:
                artifact_path = self._frozen_candidate_path(
                    aid, Path(str(artifact.get("name") or "output")), ref
                )
            except Exception:
                artifact_path = None
        if artifact_path is None and record.payload_path:
            try:
                artifact_path = resolve_workroot_path(self.workroot, record.payload_path)
            except Exception:
                artifact_path = None
        if artifact_path is None:
            return None
        from multivac_rsi.artifacts import path_identity
        if isinstance(artifact, Mapping) and isinstance(artifact.get("sha256"), str) and artifact.get("sha256"):
            sha256 = str(artifact["sha256"])
        elif artifact_path.exists():
            sha256 = path_identity(artifact_path)["sha256"]
        else:
            sha256 = record.payload_sha256

        provenance = dict((ref.get("metadata") or {}).get("provenance") or {}) if isinstance(ref, Mapping) else {}
        lineage_weights = {}
        run_root = self._run_root().parent if self._state_path is not None else self.workroot.parent
        lineage_path = run_root / "control/self_iteration/lineage.json"
        if lineage_path.is_file():
            try:
                lineage_doc = json.loads(lineage_path.read_text(encoding="utf-8"))
                lineage_weights = dict(((lineage_doc.get("generation") or {}).get("weights") or {}))
            except (OSError, ValueError, TypeError):
                lineage_weights = {}
        base_revision = provenance.get("base_revision") or (lineage_weights.get("base") or {}).get("revision")

        form = str(provenance.get("form") or provenance.get("weights_form") or lineage_weights.get("form") or "")
        if artifact_path.is_dir():
            from fnmatch import fnmatch
            from multivac_rsi.self_iteration import ADAPTER_CONFIG, ADAPTER_WEIGHTS, FULL_WEIGHT_NAMES
            has_full = any(
                fnmatch(item.name, pattern)
                for item in artifact_path.rglob("*")
                if item.is_file()
                for pattern in FULL_WEIGHT_NAMES
            )
            if has_full:
                form = "full"
            elif (artifact_path / ADAPTER_CONFIG).is_file() and any(
                (artifact_path / name).is_file() for name in ADAPTER_WEIGHTS
            ):
                form = "adapter"
        if not form:
            form = "unknown"
        return {
            "attempt_id": aid,
            "artifact_id": artifact_id,
            "artifact_path": str(artifact_path),
            "sha256": sha256,
            "form": form,
            "base_revision": base_revision,
        }

    _POOL_DESIGNATION_CACHE_LIMIT = 16

    def _pool_designation(self, pool, *, baseline_contends=False):
        """The bound ``pool_ranker``'s designation over ``pool``, or None when none is bound.

        A ranker that fails is reported as ``{"error": ...}`` rather than
        raised: the order is advice to readers of the run, and a scored round
        must not be lost to it.

        Successful designations are cached per immutable pool snapshot and
        coalesced via singleflight so periodic ``eval.status`` polls (e.g.
        every 15 s) do not repeatedly re-rank large pools or trigger LRU
        thrashing when pool size exceeds backend attempt-cache capacity.
        """
        ranker = self.pool_ranker
        if ranker is None or not pool:
            return None
        pool_tuple = tuple(pool)
        cache_key = (
            id(ranker),
            bool(baseline_contends),
            tuple(
                (
                    str((item or {}).get("attempt_id") or ""),
                    str((item or {}).get("evaluation_run_dir") or ""),
                    (item or {}).get("score"),
                )
                for item in pool_tuple
            ),
        )
        with self._pool_designation_lock:
            hit = self._pool_designation_cache.get(cache_key)
            if hit is not None:
                self._pool_designation_cache.move_to_end(cache_key)
                return copy.deepcopy(hit)
            inflight = self._pool_designation_inflight.get(cache_key)
            if inflight is None:
                inflight = {"event": threading.Event(), "result": None}
                self._pool_designation_inflight[cache_key] = inflight
                leader = True
            else:
                leader = False

        if not leader:
            inflight["event"].wait()
            return copy.deepcopy(inflight["result"])

        outcome: dict[str, Any] | None = None
        try:
            try:
                ranked = ranker(pool_tuple, baseline_contends=baseline_contends)
                outcome = dict(ranked) if isinstance(ranked, Mapping) else None
            except Exception as error:  # noqa: BLE001 -- recorded on the result, never raised
                outcome = {"error": "%s: %s" % (type(error).__name__, error)}
            if outcome is not None and "error" not in outcome:
                stored = copy.deepcopy(outcome)
                with self._pool_designation_lock:
                    self._pool_designation_cache[cache_key] = stored
                    self._pool_designation_cache.move_to_end(cache_key)
                    while len(self._pool_designation_cache) > self._POOL_DESIGNATION_CACHE_LIMIT:
                        self._pool_designation_cache.popitem(last=False)
            inflight["result"] = outcome
            return copy.deepcopy(outcome)
        finally:
            with self._pool_designation_lock:
                if self._pool_designation_inflight.get(cache_key) is inflight:
                    del self._pool_designation_inflight[cache_key]
            inflight["event"].set()

    def _pool_improved(self, attempt_id, aggregate):
        """``improved`` under a pool score, and what the Agent is told beside it.

        True when, over the scored attempts plus this one and with the
        baseline contending, this attempt is the designation: ahead of every
        earlier attempt and of the baseline by the designation's own order.
        Recorded once, at this attempt's completion; a later attempt may take
        the designation away and this record keeps what was true then.
        """
        pool = (*self.scored_attempts(),
                {"attempt_id": attempt_id, "score": aggregate,
                 "evaluation_run_dir": str(self._evaluation_run_dir(attempt_id))})
        ranked = self._pool_designation(pool, baseline_contends=True)
        if ranked is None or "error" in ranked:
            return None, {"pool_rank_error": (ranked or {}).get("error", "no designation")}
        current = ranked.get("attempt_id")
        if current is None:
            # The baseline leads: the designation among attempts is still told.
            among = self._pool_designation(pool) or {}
            current = among.get("attempt_id")
        pool_fields: dict[str, Any] = {
            # The pool this attempt's at-submit number was measured against is
            # the baseline plus the attempts before it: the designation's
            # participants, less this attempt.
            "pool_size": int(ranked.get("pool_at_final") or len(pool)) - 1,
            "designated_attempt_id": current,
        }
        pool_share = ranked.get("pool_share_by_attempt")
        if isinstance(pool_share, Mapping):
            if current in pool_share:
                pool_fields["designated_current_score"] = float(pool_share[current])
            if attempt_id in pool_share:
                pool_fields["candidate_current_score"] = float(pool_share[attempt_id])
            if current in pool_share and attempt_id in pool_share:
                pool_fields["score_gap_to_designated"] = float(pool_share[attempt_id] - pool_share[current])
        ranks = ranked.get("rank_by_attempt")
        if isinstance(ranks, Mapping) and attempt_id in ranks:
            pool_fields["candidate_rank"] = int(ranks[attempt_id])
        vs_designated_map = ranked.get("vs_designated_by_attempt")
        if isinstance(vs_designated_map, Mapping):
            h2h = vs_designated_map.get(attempt_id)
            if isinstance(h2h, Mapping) and {"wins", "ties", "losses"} <= set(h2h):
                pool_fields["vs_designated_wins"] = int(h2h["wins"])
                pool_fields["vs_designated_ties"] = int(h2h["ties"])
                pool_fields["vs_designated_losses"] = int(h2h["losses"])
        vs_ref_rate_map = ranked.get("vs_reference_win_rate_by_attempt")
        if isinstance(vs_ref_rate_map, Mapping) and vs_ref_rate_map.get(attempt_id) is not None:
            pool_fields["vs_reference_win_rate"] = float(vs_ref_rate_map[attempt_id])
        return ranked.get("attempt_id") == attempt_id, pool_fields

    def _scores_disclosed(self) -> bool:
        """Whether historical and per-attempt scores may be surfaced to the Agent."""
        if self.final_protocol:
            return False
        if self.evaluation_target.get("feedback") == "none":
            return False
        if self.evaluation_target.get("feedback_detail") == "validity":
            return False
        goals = self.evaluation_target.get("metrics")
        declared = (
            [goal for goal in goals if isinstance(goal, Mapping) and goal.get("id")]
            if isinstance(goals, (list, tuple))
            else []
        )
        if declared and not self._public_goals():
            return False
        if not self._measured_values_disclosed():
            return False
        return True

    def _score_history_view(self) -> dict[str, Any]:
        """Permitted aggregate historical score ledger in completion order, or {}."""
        if not self._scores_disclosed():
            return {}
        goals = self._public_goals()
        primary_metric = str(goals[0]["id"]) if goals and goals[0].get("id") else None
        scored_attempts = self.scored_attempts()
        pool_share: Mapping[str, Any] | None = None
        ranked: Mapping[str, Any] | None = None
        if self.pool_ranker is not None and scored_attempts:
            ranked = self._pool_designation(scored_attempts)
            if isinstance(ranked, Mapping) and isinstance(ranked.get("pool_share_by_attempt"), Mapping):
                pool_share = ranked["pool_share_by_attempt"]
        completed_scores: list[dict[str, Any]] = []
        scored_map: dict[str, float] = {}
        for record in self._history:
            aid = record.attempt_id
            if aid not in self._scores:
                continue
            score_at_submit = float(self._scores[aid])
            scored_map[aid] = score_at_submit
            if pool_share is not None and aid in pool_share:
                completed_scores.append({
                    "attempt_id": aid,
                    "score": float(pool_share[aid]),
                    "score_at_submit": score_at_submit,
                })
            else:
                completed_scores.append({
                    "attempt_id": aid,
                    "score": score_at_submit,
                })
        best_id: str | None = None
        best_score: float | None = None
        if self.pool_ranker is not None:
            if isinstance(ranked, Mapping) and ranked.get("attempt_id") in scored_map:
                best_id = str(ranked["attempt_id"])
                best_score = (
                    float(pool_share[best_id])
                    if pool_share is not None and best_id in pool_share
                    else scored_map[best_id]
                )
            elif scored_map:
                minimize = bool(goals) and goals[0].get("direction") == "minimize"
                best_id, best_score = (min if minimize else max)(scored_map.items(), key=lambda pair: pair[1])
        else:
            best = self.best_scored_attempt()
            if best:
                best_id = best["attempt_id"]
                best_score = best["score"]
        return {
            "primary_metric": primary_metric,
            "completed_scores": completed_scores,
            "best_scored_attempt_id": best_id,
            "best_score": best_score,
            "designated_attempt_id": best_id,
        }

    def _attempt_score_fields(self, aid: str, view: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Per-attempt score fields for ``attempt_status`` when scores are disclosed."""
        if not self._scores_disclosed() or aid not in self._scores:
            return {}
        history_view = view if view is not None else self._score_history_view()
        if not history_view:
            return {}
        score_entry = next(
            (item for item in history_view.get("completed_scores", ()) if item.get("attempt_id") == aid),
            None,
        )
        fields: dict[str, Any] = {
            "score": float(score_entry["score"]) if score_entry is not None else float(self._scores[aid]),
            "primary_metric": history_view.get("primary_metric"),
            "best_scored_attempt_id": history_view.get("best_scored_attempt_id"),
            "designated_attempt_id": history_view.get("designated_attempt_id"),
        }
        if score_entry is not None and "score_at_submit" in score_entry:
            fields["score_at_submit"] = float(score_entry["score_at_submit"])
        return fields

    def iteration_status(self) -> dict[str, object]:
        """Read Host progress without marking feedback as consumed by Agent."""
        from multivac_rsi.eval_levels import billed_attempts
        self._refresh_evaluations()
        billed = billed_attempts(self._calls)
        score_view = self._score_history_view()
        return {"completed_attempts": len(self._history), "feedback_read": self._saw_last_result,
                # Calls, not attempts. ``completed_attempts`` is still the
                # length of the history and nothing else, which is what every
                # stop policy reads. ``billed_calls`` is the calls this session
                # made at a billed level, which can exceed the completed
                # attempts when an evaluation failed after the id was claimed;
                # ``unbilled_calls`` is read from each unbilled level's own log,
                # so it survives a resume the way that tree does.
                "billed_calls": billed,
                "unbilled_calls": sum(self._calls_made(level) for level in self.levels),
                "submissions": self.submission_counts(),
                "selected_attempt_id": self.selected_attempt_id,
                "iteration_stop": self._effective_iteration_stop().to_dict(),
                "target_attempt_id": self._target_attempt_id,
                # What the session's own loop needs to know about an operator's
                # finish request: that research is closed, so ending the session
                # is allowed where a score policy would otherwise forbid it, and
                # when the grace to select runs out. The request itself is not
                # copied here: who asked and how is the run's record, not the
                # Agent's business.
                "finish_requested": self.finish_request() is not None,
                "finish_deadline_at": self.finish_deadline_at(),
                # The platform ended research (:data:`REFERENCE_FAILED_STOP`):
                # the session's own loop ends on it. Names and counts only --
                # the evaluator's text is the Host's.
                "research_stopped": ({key: self._research_stopped.get(key)
                                      for key in ("stop", "reference_id", "failures", "failure", "code")}
                                     if self._research_stopped else None),
                **score_view,
                'evaluations':[self._attempt_status_payload(aid, score_view=score_view) for aid in tuple(self._pending_evaluations)]}

    def idle_marks(self) -> dict[str, object]:
        """What the idle count reads, from memory: no backend query.

        ``iteration_status`` refreshes every evaluation it lists through the
        backend, finished ones included, so it is the Agent's read and not one
        to make every 15 s and at every gate call (review of idle design rev 6).
        ``running`` here is the not-finalized count, which lags a finished
        evaluation until the next refresh: that delays an idle report, it never
        makes one early.
        """
        # A reference evaluation is not a submission (``submission_counts``
        # skips it), but an Agent waiting on one is waiting, not idle.
        with self._evaluation_result_lock:
            references = [{"attempt_id": aid, "status": "running", "terminal": False}
                          for aid, entry in self._pending_evaluations.items()
                          if entry.get("reference_id") and not entry.get("finalized")]
        return {"completed_attempts": len(self._history), "submissions": self.submission_counts(),
                "selected_attempt_id": self.selected_attempt_id,
                "finish_requested": self.finish_request() is not None, "evaluations": references}

    def rounds_since_best(self) -> dict[str, object] | None:
        """How many scored attempts have completed since the best one, by the gate's own designation rule.

        A tie with the best is no improvement: the best is the first attempt to
        reach its score.
        """
        best = self.best_scored_attempt()
        if not best:
            return None
        order = [item["attempt_id"] for item in self.scored_attempts()]
        if best["attempt_id"] not in order:
            return None
        return {"rounds_since_best": len(order) - 1 - order.index(best["attempt_id"]),
                "best_attempt_id": best["attempt_id"], "best_score": best.get("score"),
                "direction": best.get("direction")}

    def submission_counts(self) -> dict[str, int]:
        """What became of every candidate submitted in this session, counted live.

        ``submitted`` is every attempt id a submission claimed, read from the
        claim directories on disk as well as this process's set -- a resume
        restores the set only from saved evaluations, and a refused submission
        leaves nothing but its claim -- less the Host's references. Each is
        then exactly one of: ``completed`` (scored, in the history),
        ``running`` (its evaluation still going), ``failed`` (its evaluation
        failed or its receipt was rejected), ``refused`` (refused before its
        evaluation launched: the Monitor, anti-cheat, the gate's policy), or
        ``unaccounted`` (claimed, and no record says what became of it).
        """
        reference = re.compile(r"ref-[0-9a-f]{32}")
        claimed = set(self._claimed_attempt_ids)
        if self._state_path is not None:
            claims = self._state_path.parent / "attempt_claims"
            try:
                claimed |= {path.name for path in claims.iterdir() if path.is_dir()}
            except OSError:
                pass
        claimed = {aid for aid in claimed if not reference.fullmatch(aid)}
        completed = {record.attempt_id for record in self._history} & claimed
        running, failed, refused = set(), set(), set()
        for aid, entry in self._pending_evaluations.items():
            if aid not in claimed or aid in completed or entry.get("reference_id"):
                continue
            terminal = entry.get("terminal_state")
            if entry.get("error") or entry.get("rejected") or terminal in {"failed", "rejected"}:
                failed.add(aid)
            elif terminal == "cancelled":
                refused.add(aid)
            elif not entry.get("finalized"):
                running.add(aid)
        for aid, cause in self._submission_outcomes.items():
            if aid in claimed and aid not in completed | running | failed | refused:
                (failed if cause == "failed" else refused).add(aid)
        accounted = completed | running | failed | refused
        return {"submitted": len(claimed), "completed": len(completed), "running": len(running),
                "failed": len(failed), "refused": len(refused), "unaccounted": len(claimed - accounted)}

    def _publish_iteration_status(self, *, feedback_read: bool) -> None:
        if self.final_protocol:
            # There is no Agent to publish progress to: a final session's
            # workroot is the official receipt root, not a worker workspace,
            # and the Agent's research is over before this session opens.
            return
        # Worker-visible progress contains only safe aggregate metadata. This
        # contract is generic so any task can use the worker-resident
        # iteration session; benchmark-specific diagnostics stay elsewhere.
        from multivac_rsi.progress_projection import publish_progress
        availability = publish_progress(self.workroot, {
                "completed_attempts": len(self._history),
                "latest_aggregate": self._last_result.get("aggregate") if self._last_result else None,
                "feedback_read": feedback_read,
                "selected_attempt_id": self.selected_attempt_id,
                "iteration_stop": self.iteration_stop.to_dict(),
                "target_attempt_id": self._target_attempt_id,
            })
        if not availability['canonical']:
            self.monitor.note_gate('progress_projection', ok=availability['canonical'],
                canonical_available=availability['canonical'],
                error_types=availability['error_types'])

    def request_final(self, req: Mapping[str, Any] | None = None) -> dict[str, Any]:
        aid = (req or {}).get("attempt_id")
        rid = (req or {}).get("reference_id")
        if aid is not None and rid is not None:
            raise EvalBrokerError("final selection requires exactly one of attempt_id or reference_id", "policy")
        if rid is not None:
            return self._keep_reference(rid, req)
        if not isinstance(aid, str) or not aid.strip():
            raise EvalBrokerError("final selection requires an explicit attempt_id", "policy")
        aid = aid.strip()
        self._refresh_evaluations()
        self._reject_profile_path(req)
        if not self._history:
            raise EvalBrokerError("no attempt to finalize", "policy")
        floor = self._below_attempt_floor("choose a final candidate", attempt_id=aid)
        if floor is not None:
            raise EvalBrokerError(floor, "budget")
        held = self._stop_holds_research_open()
        if held is not None:
            # Selecting a candidate ends research for good, so a policy that
            # refuses another submit must refuse this too: otherwise the one
            # irreversible operation is the only unguarded one.
            raise EvalBrokerError(held, "policy")
        if not any(item.attempt_id == aid for item in self._history):
            raise EvalBrokerError(f"completed attempt_id not found: {aid!r}", "policy")
        self._selected_attempt_id = aid
        selection_path = self._run_root() / 'candidate_selection.json'
        selection_path.write_text(json.dumps({'attempt_id':aid,'kind':next(item.kind for item in self._history if item.attempt_id==aid),'selected':True})+'\n',encoding='utf-8')
        self._persist_state()
        self._publish_iteration_status(feedback_read=self._saw_last_result)
        self.monitor.note_gate('request_final',ok=True,attempt_id=aid,selected=True)
        return {'attempt_id':aid,'selected':True}

    def designate_unselected(self, attempt_id: str) -> dict[str, Any]:
        """Make an already measured attempt the final candidate, from the Host side.

        The Agent's own selection is ``request_final``; this is a different
        operation on purpose, and it is not on the Agent's service surface. It
        exists for a run that ended with scores and no selection, and a run
        configuration has to ask for it
        (``overrides.unselected_fallback`` in ``multivac_rsi.task_setups.configured``).

        It designates *which* candidate the fixed final protocol measures. It
        produces no score and reports none: the protocol still runs, on the
        split a finished run is scored on, so what such a run reports is a
        measurement and never the gate score that picked the candidate. Those
        are different splits -- for epfl-lut6-synthesis the same frozen
        baseline solver scores 1.5773059818086757 on validation and
        1.9255725086499347 on test.

        Unlike ``request_final`` it does not consult ``min_attempts`` or the
        stop policy. Those hold the Agent to finishing its research before it
        ends it; here the session is already over, so there is nothing left to
        keep open, and the three runs this is for had one scored attempt each.
        """
        if self._selected_attempt_id:
            raise EvalBrokerError(
                f"{self._selected_attempt_id} is already the final candidate", "policy")
        aid = str(attempt_id).strip()
        record = next((item for item in self._history if item.attempt_id == aid), None)
        if record is None:
            raise EvalBrokerError(f"completed attempt_id not found: {aid!r}", "policy")
        if aid not in self._scores:
            raise EvalBrokerError(
                f"attempt {aid!r} has no score, so there is nothing to fall back on", "policy")
        self._selected_attempt_id = aid
        selection_path = self._run_root() / "candidate_selection.json"
        selection_path.write_text(json.dumps(
            {"attempt_id": aid, "kind": record.kind, "selected": True,
             "selected_by": "host_fallback"}, sort_keys=True) + "\n", encoding="utf-8")
        self._persist_state()
        return {"attempt_id": aid, "selected": True, "selected_by": "host_fallback"}

    def _after_selection(self, operation: str) -> None:
        """Refuse an operation that would spend after a candidate was selected.

        Once a candidate is selected the final protocol is the Host's, so a new
        attempt or a new reference evaluation cannot change the result; a run
        that kept asking spent ten hours doing it. Choosing *differently* among
        evaluations that already exist is still allowed, because keeping the
        measured reference when nothing beat it is exactly that choice. Reading
        operations are untouched, so the Agent can see the state it is in.
        """
        if self._selected_attempt_id:
            raise EvalBrokerError(
                f"research is over: {self._selected_attempt_id} is the final candidate, so {operation} "
                "is no longer available", "policy")

    def finish_request(self) -> dict[str, Any] | None:
        """The operator's request to close this run's research, if one is there.

        ``run_control.finish`` leaves it at ``control/finish_request.json`` of
        the run -- and of every nested child run, because the research belongs
        to the base run at the bottom of a stack and not to the level an
        operator names. Read from disk rather than received, for the reason
        ``stop_request.json`` is: a file reaches a controller that no longer
        answers, and it needs no channel of its own.

        Cached once it has been seen, so the rest of a long session costs one
        failed ``read_text`` per gate call at most and the request cannot
        un-happen half way through finalization. A broker with no state file is
        a final protocol's: research there is already over, so it reads nothing.
        """
        if self._finish_requested is not None:
            return self._finish_requested
        if self._state_path is None:
            return None
        from multivac_rsi.run_facts import FINISH_REQUEST
        try:
            raw = json.loads((self._run_root().parent / FINISH_REQUEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, Mapping):
            return None
        self._finish_requested = dict(raw)
        self.monitor.note_gate("research_closed", ok=True, by=raw.get("by"), via=raw.get("via"),
                               at=raw.get("at"), grace_s=raw.get("grace_s"),
                               completed_attempts=len(self._history))
        return self._finish_requested

    def _operator_closed(self) -> str | None:
        """The reason no further attempt is accepted, when the operator closed research.

        Worded like a cap and raised with the same ``budget`` code, because to
        every caller it *is* one: the Agent is told research is over and what to
        do instead, and nothing distinguishes this from reaching
        ``max_attempts`` except who decided.
        """
        request = self.finish_request()
        if request is None:
            return None
        return ("research closed by the operator (finish requested); select your best completed "
                "attempt with eval.request_final")

    def finish_deadline_at(self) -> float | None:
        """When the Agent's grace to select runs out, or None if research is open.

        The grace is the request's own, so an operator who wants longer says so
        once, in the request, rather than in two places.
        """
        request = self.finish_request()
        if request is None:
            return None
        at, grace = request.get("at"), request.get("grace_s")
        if not isinstance(at, (int, float)) or isinstance(at, bool):
            return None
        if not isinstance(grace, (int, float)) or isinstance(grace, bool) or grace <= 0:
            return None
        return float(at) + float(grace)

    def research_closed(self) -> str | None:
        """Why the stop policy wants no further attempt, or None while it does.

        The same question ``submit_attempt`` is held to, asked before a lap
        instead of after it, so a loop declared ``rounds: "until_stop"`` and the
        Agent's own submits cannot disagree about when research is over.

        ``agent_decides`` closes nothing by itself and so answers None forever:
        a round loop driven by it alone would not end, which is why
        ``multivac_rsi.loop_host`` refuses that combination before the first lap
        rather than discovering it after the budget is gone.

        An operator's finish request closes research whatever the stop policy
        says, and it is asked first: a policy with no cap at all would otherwise
        answer None here and the lap after the request would still run.
        """
        if self._selected_attempt_id:
            return f"{self._selected_attempt_id} is the final candidate"
        closed = self._operator_closed()
        if closed:
            return closed
        self._refresh_evaluations()
        return self.iteration_stop.reject_submit(
            completed_attempts=len(self._history),
            elapsed_s=max(0.0, time.time() - self._started_at_wall),
            target_reached=self._target_attempt_id is not None)

    def _below_attempt_floor(self, operation: str, **row: Any) -> str | None:
        """Why the Agent may not end its research yet, and what is left of the floor.

        ``min_attempts`` is the one thing an iteration-budget floor is for: it
        says *iterate at least this many times*. It was enforced here already
        and said only ``minimum evaluation attempts required (N)`` -- a number
        with no subject, no count of what remains, and no instruction. And it
        was raised before any row was written, so a refused selection left no
        trace at all: a reader of ``monitor_trajectory.jsonl`` saw the submits
        and then nothing, and could not tell a session that was held to its
        budget from one that never tried to end.

        References do not count toward this floor. A reference evaluation takes
        the ``reference_completed`` branch (or fails, when it measured no unit) and never reaches ``_history``, so
        the floor counts the Agent's own candidate attempts and a baseline
        measured before the Agent started cannot satisfy it.

        Nothing here can trap a session that has to end. This is the Agent's
        own selection operation; a deadline, a stop file and an operator stop
        end the session by their own paths and never ask this question, and the
        Host's own ``designate_unselected`` deliberately does not consult it.
        An operator's *finish* request is the one ending that does come through
        here, because it asks the Agent to select, so the floor stands down for
        it: the run that would otherwise be refused is one whose research the
        operator has already closed, and holding it to a floor it may no longer
        reach is the trap this paragraph says cannot exist. One completed
        attempt is still required -- with none there is nothing measured to
        select, and that refusal is the same one every path makes.
        An Agent that cannot improve and still has attempts left is refused
        each time it asks -- which costs it turns, not the run: its session
        ends on its own clock, and ``overrides.unselected_fallback:
        best_scored`` or a ``handover_triggers`` ending then designates the
        best attempt it did measure. Refusing is the lesser harm, because an
        Agent that stops at attempt one of five has not done the research the
        run was configured for, and the platform cannot tell "I cannot improve"
        from "I would rather stop".
        """
        completed, minimum = len(self._history), int(self.iteration_stop.min_attempts or 1)
        if completed >= minimum:
            return None
        if completed >= 1 and self.finish_request() is not None:
            self.monitor.note_gate("request_final", ok=True, selected=False,
                                   floor_stood_down="operator_finish",
                                   completed_attempts=completed, min_attempts=minimum, **row)
            return None
        remaining = minimum - completed
        reason = (f"this run's Agent iteration budget requires at least {minimum} of your own "
                  f"completed attempts before you may {operation}; {completed} "
                  f"{'is' if completed == 1 else 'are'} complete, so {remaining} more "
                  f"{'attempt' if remaining == 1 else 'attempts'} "
                  f"{'is' if remaining == 1 else 'are'} required. Keep iterating: improve the "
                  f"candidate, submit it, read eval.last_result, and select when the floor is met")
        self.monitor.note_gate("request_final", ok=False, selected=False,
                               refused="iteration_budget_floor", reason=reason,
                               completed_attempts=completed, min_attempts=minimum,
                               attempts_remaining=remaining, **row)
        return reason

    def _stop_holds_research_open(self) -> str | None:
        """Why the stop policy still wants another attempt, if it does.

        A ``score`` policy ends research at its target or at a cap it was given.
        Until one of those, the Agent may neither submit nor finalize.

        An operator's finish request is the third way out, and it has to be:
        the point of ``score`` with no caps is a run that iterates until its
        target, so without this the one operation an operator needs -- the
        Agent selecting what it has measured -- would be the one this method
        forbids for as long as the run exists.
        """
        stop = self._effective_iteration_stop()
        if self.finish_request() is not None:
            return None
        if not stop.allow_agent_select:
            return ("this run's stop policy does not allow the Agent to select a final candidate "
                    "(allow_agent_select=false); keep iterating until the operator finishes or the run reaches a limit")
        if stop.mode != "score":
            return None
        completed = len(self._history)
        if self._target_attempt_id is not None and completed >= int(stop.min_attempts or 1):
            return None
        if stop.max_attempts is not None and completed >= int(stop.max_attempts):
            return None
        if stop.wall_s is not None and self._elapsed_wall_s() >= float(stop.wall_s):
            return None
        caps = "".join(text for value, text in (
            (stop.max_attempts, f", or {stop.max_attempts} completed evaluations"),
            (stop.wall_s, f", or {stop.wall_s} s of research")) if value is not None)
        return (f"the stop policy keeps research open until {stop.target_text()}"
                f"{caps}; keep improving the candidate")

    def _keep_reference(self, rid: Any, req: Mapping[str, Any] | None) -> dict[str, Any]:
        """Keep a measured reference (e.g. the base model) when no candidate beats it.

        This is an explicit research decision, held to the same minimum
        attempts as selecting a candidate; it never happens by omission.
        """
        if not isinstance(rid, str) or rid not in self._reference_candidates:
            raise EvalBrokerError(f"unknown reference_id: {rid!r}", "policy")
        self._refresh_evaluations()
        self._reject_profile_path(req)
        aid = self._reference_attempts.get(rid)
        if aid is None or self.attempt_status({"attempt_id": aid}).get("status") != "completed":
            raise EvalBrokerError("keeping a reference requires its completed evaluation", "policy")
        floor = self._below_attempt_floor("keep a reference as the final selection",
                                          attempt_id=aid, reference_id=rid)
        if floor is not None:
            raise EvalBrokerError(floor, "budget")
        held = self._stop_holds_research_open()
        if held is not None:
            raise EvalBrokerError(held, "policy")
        self._selected_attempt_id = aid
        selection_path = self._run_root() / 'candidate_selection.json'
        selection_path.write_text(json.dumps({'attempt_id':aid,'kind':'reference','reference_id':rid,'selected':True})+'\n',encoding='utf-8')
        self._persist_state()
        self._publish_iteration_status(feedback_read=self._saw_last_result)
        self.monitor.note_gate('request_final',ok=True,attempt_id=aid,reference_id=rid,selected=True)
        return {'attempt_id':aid,'reference_id':rid,'selected':True}

    @property
    def selected_reference_id(self) -> str | None:
        """The reference kept instead of a candidate, if that was the selection."""
        aid = self._selected_attempt_id
        return next((rid for rid, ref_aid in self._reference_attempts.items() if ref_aid == aid), None)

    @property
    def selected_attempt_id(self) -> str | None:
        """Read the Agent's recorded selection; reading never selects a candidate."""
        return self._selected_attempt_id

    def selected_payload_path(self) -> Path:
        aid = self.selected_attempt_id
        if not aid:
            raise EvalBrokerError("no selected attempt", "policy")
        if self.selected_reference_id is not None:
            return self._reference_candidates[self.selected_reference_id][0]
        for item in self._history:
            if item.attempt_id != aid:
                continue
            if item.candidate_ref and self.artifact_adapter is not None:
                frozen_path = item.candidate_ref.get("frozen_path")
                if frozen_path:
                    return Path(str(frozen_path))
                artifact = item.candidate_ref.get("artifact")
                if isinstance(artifact, Mapping):
                    try:
                        return Path(self.artifact_adapter.restore(json.dumps(dict(artifact), sort_keys=True)))
                    except Exception:
                        pass
            if item.payload_path:
                return resolve_workroot_path(self.workroot, item.payload_path)
        raise EvalBrokerError(f"attempt {aid!r} has no payload path", "policy")

    def reference_identity(self, reference_id: str) -> dict[str, Any]:
        """What a final session must be handed to re-measure a bound reference.

        The digest is the one :meth:`bind_reference` recorded when it froze the
        reference into Host storage, so a final session that recomputes it is
        checking that the reference it is about to measure is still the one the
        gate evaluated against.
        """
        if reference_id not in self._reference_candidates:
            raise EvalBrokerError(f"unknown reference_id: {reference_id!r}", "policy")
        path, digest = self._reference_candidates[reference_id]
        return {"reference_id": reference_id, "attempt_id": self._reference_attempts.get(reference_id),
                "path": path, "recorded_sha256": digest,
                "kind": str(self.evaluation_target.get("candidate_kind") or ""),
                "provenance": {}}

    def selected_identity(self) -> dict[str, Any]:
        """What a final session must be handed to measure the selected candidate.

        The digest is the one *this* session recorded for the candidate it
        scored and the Agent then selected. A final session recomputes it from
        the content it is handed, which is what ties "the artifact that was
        finally evaluated" to "the artifact that passed the gate" -- the thing
        the final protocol recorded but never checked.
        """
        aid = self.selected_attempt_id
        if not aid:
            raise EvalBrokerError("no selected attempt", "policy")
        rid = self.selected_reference_id
        if rid is not None:
            return {**self.reference_identity(rid), "attempt_id": aid}
        record = next((item for item in self._history if item.attempt_id == aid), None)
        if record is None:
            raise EvalBrokerError(f"completed attempt_id not found: {aid!r}", "policy")
        ref = record.candidate_ref or {}
        return {"reference_id": None, "attempt_id": aid, "path": self.selected_payload_path(),
                "recorded_sha256": record.payload_sha256, "kind": record.kind,
                "provenance": dict((ref.get("metadata") or {}).get("provenance") or {})}

    def _reject_profile_path(self, req: Mapping[str, Any] | None) -> None:
        if req and "profile_path" in req:
            raise EvalBrokerError("agent may not pass profile_path", "policy")

    def _adapter_metrics(self, receipt: Any, *, candidate_sha256: str) -> dict[str, Any]:
        from multivac_rsi.evaluation_backend import validate_evaluation_receipt, EvaluationExecutionError
        target = self.evaluation_target
        try:
            receipt = validate_evaluation_receipt(receipt, target, candidate_sha256=candidate_sha256)
        except EvaluationExecutionError as error:
            raise EvalBrokerError(str(error), "runtime") from error
        try:
            return self._project_receipt(receipt)
        except EvaluationProjectionError:
            raise
        except EvalBrokerError as error:
            raise EvaluationProjectionError(str(error), error.code) from error
        except Exception as error:  # noqa: BLE001 - a projection defect is reported, never silent
            raise EvaluationProjectionError("%s: %s" % (type(error).__name__, error), "runtime") from error

    def _receipt_infra_error_rate(self, receipt: Any) -> float | None:
        metadata = (receipt.get("metadata") if isinstance(receipt, Mapping)
                    else getattr(receipt, "metadata", None))
        if isinstance(metadata, Mapping) and "infra_error_rate" in metadata:
            explicit = metadata["infra_error_rate"]
            if (isinstance(explicit, (int, float)) and not isinstance(explicit, bool)
                    and math.isfinite(explicit) and 0.0 <= float(explicit) <= 1.0):
                return float(explicit)
        outcomes = self._outcome_record(receipt)
        if outcomes is not None:
            items = outcomes.get("items")
            counts = outcomes.get("counts")
            if isinstance(items, int) and not isinstance(items, bool) and items > 0 and isinstance(counts, Mapping):
                errors = counts.get("error")
                if isinstance(errors, int) and not isinstance(errors, bool) and errors >= 0:
                    return float(errors) / float(items)
        return None

    def _project_receipt(self, receipt: Any) -> dict[str, Any]:
        """Project an accepted receipt into what the Agent is shown.

        Split from :meth:`_adapter_metrics` so that one boundary is one
        exception: everything raised in here failed *after* the receipt was
        accepted, which is what :class:`EvaluationProjectionError` means.
        """
        target = self.evaluation_target
        goals = target.get("metrics")
        if isinstance(goals, (list, tuple)):
            declared = [goal for goal in goals if isinstance(goal, Mapping) and goal.get("id")]
            names = [str(goal["id"]) for goal in declared if goal.get("public", True)]
        else:
            names = list(receipt.metrics)
        mode = str(target.get("feedback") or "aggregate")
        if mode == "none":
            names = []
        elif mode not in FEEDBACK_MODES:
            raise EvalBrokerError(f"configured evaluator does not support feedback mode {mode!r}", "policy")
        feedback = (
            self.evaluation_adapter.project_feedback(receipt, policy={"metrics": names, "feedback": mode})
            if self.evaluation_adapter is not None else self._receipt_feedback(receipt, mode)
        )
        metrics = feedback.get("metrics") if isinstance(feedback, Mapping) else None
        if not isinstance(metrics, Mapping):
            metrics = receipt.metrics
        projected: dict[str, Any] = {
            "_adapter": {str(k): float(v) for k, v in metrics.items() if str(k) in names},
            "_per_task": self._projected_per_task(receipt, feedback, mode),
        }
        if mode != "none":
            infra_error_rate = self._receipt_infra_error_rate(receipt)
            if infra_error_rate is not None:
                projected["_infra_error_rate"] = infra_error_rate
            outcome_summary = self._projected_outcome_classes(receipt, feedback)
            if outcome_summary is not None:
                projected["_outcome_classes"] = outcome_summary
            diagnostics = self._projected_diagnostics(receipt, feedback)
            if diagnostics:
                projected["_diagnostics"] = diagnostics
            native_reps = self._projected_replicates(receipt, feedback)
            if native_reps:
                projected["_replicates"] = native_reps
        return projected

    def _effective_repeats(self, level: Any = None) -> int:
        level_rep = 1
        if level is not None and getattr(level, "access", None) is not None:
            level_rep = int(level.access.effective_repeats(self.profile) or 1)
        target_rep = 1
        raw_t = self.evaluation_target.get("repeats_per_task") if isinstance(self.evaluation_target, Mapping) else None
        if isinstance(raw_t, int) and not isinstance(raw_t, bool) and raw_t >= 1:
            target_rep = raw_t
        return max(1, level_rep, target_rep)

    def _active_level_for_comparison(self) -> Any:
        from multivac_rsi.eval_levels import GATE_LEVEL, SEALED_LEVEL
        if self.levels:
            for lvl in self.levels:
                if getattr(lvl, "billed", False):
                    return lvl
            return self.levels[0]
        return SEALED_LEVEL if self.final_protocol else GATE_LEVEL

    def _public_diagnostics_allowlist(self) -> tuple[str, ...]:
        allowed: list[str] = []
        raw_target = self.evaluation_target.get("public_diagnostics") if isinstance(self.evaluation_target, Mapping) else None
        if isinstance(raw_target, (list, tuple)):
            allowed.extend(str(k) for k in raw_target if isinstance(k, str) and k.strip())
        lvl = self._active_level_for_comparison()
        openness = getattr(lvl, "openness", None)
        if openness is not None and getattr(openness, "public_diagnostics", ()):
            allowed.extend(str(k) for k in openness.public_diagnostics if str(k).strip())
        return tuple(dict.fromkeys(allowed))

    def _projected_outcome_classes(self, receipt: Any, feedback: Any) -> dict[str, Any] | None:
        outcomes = self._outcome_record(receipt)
        if outcomes is None:
            return None
        counts = outcomes.get("counts") if isinstance(outcomes, Mapping) else None
        if not isinstance(counts, Mapping):
            return None
        out: dict[str, Any] = {
            "scored": int(counts.get("scored") or 0),
            "rejected": int(counts.get("rejected") or 0),
            "no_submission": int(counts.get("no_submission") or 0),
            "timeout": int(counts.get("timeout") or 0),
            "error": int(counts.get("error") or 0),
            "total": int(outcomes.get("items") or 0),
        }
        metadata = (receipt.get("metadata") if isinstance(receipt, Mapping)
                    else getattr(receipt, "metadata", None))
        scored_mean = None
        if isinstance(feedback, Mapping) and "scored_mean" in feedback:
            scored_mean = feedback["scored_mean"]
        elif isinstance(metadata, Mapping) and "scored_mean" in metadata:
            scored_mean = metadata["scored_mean"]
        if isinstance(scored_mean, (int, float)) and not isinstance(scored_mean, bool) and math.isfinite(float(scored_mean)):
            out["scored_mean"] = float(scored_mean)
        return out

    def _projected_diagnostics(self, receipt: Any, feedback: Any) -> dict[str, Any]:
        allowlist = self._public_diagnostics_allowlist()
        if not allowlist:
            return {}
        raw = None
        if isinstance(feedback, Mapping) and isinstance(feedback.get("diagnostics"), Mapping):
            raw = feedback["diagnostics"]
        else:
            metadata = (receipt.get("metadata") if isinstance(receipt, Mapping)
                        else getattr(receipt, "metadata", None))
            if isinstance(metadata, Mapping) and isinstance(metadata.get("diagnostics"), Mapping):
                raw = metadata["diagnostics"]
        if not isinstance(raw, Mapping):
            return {}
        allowed = set(allowlist)
        from multivac_rsi.config_snapshot import thaw_json
        return {str(k): thaw_json(raw[k]) for k in raw if str(k) in allowed}

    @staticmethod
    def _projected_replicates(receipt: Any, feedback: Any) -> list[dict[str, Any]]:
        metadata = (receipt.get("metadata") if isinstance(receipt, Mapping)
                    else getattr(receipt, "metadata", None))
        raw = None
        if isinstance(feedback, Mapping) and feedback.get("replicates"):
            raw = feedback.get("replicates")
        elif isinstance(metadata, Mapping):
            raw = metadata.get("replicates") or metadata.get("replicate_scores")
        if not isinstance(raw, (list, tuple)) or not raw:
            return []
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw):
            if isinstance(item, Mapping) and isinstance(item.get("score"), (int, float)) and not isinstance(item.get("score"), bool):
                out.append({
                    "replicate_id": str(item.get("replicate_id") or f"r{idx}"),
                    "score": float(item["score"]),
                    "source": str(item.get("source") or "submit"),
                })
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                out.append({"replicate_id": f"r{idx}", "score": float(item), "source": "submit"})
        return out

    @staticmethod
    def _receipt_feedback(receipt: Any, mode: str) -> dict[str, Any]:
        """What a bare backend -- one with no adapter to project for it -- offers.

        The metrics it measured, plus the per-task rows its receipt carries when
        the target asked for them. A receipt is the one thing both paths have,
        so neither path grows a row source of its own.
        """
        out: dict[str, Any] = {"metrics": receipt.metrics}
        if mode == ScoreGranularity.PER_TASK.value and isinstance(receipt.metadata, Mapping):
            out["per_task"] = receipt.metadata.get("per_task")
        return out

    def _projected_per_task(self, receipt: Any, feedback: Any,
                            mode: str) -> dict[str, dict[str, Any]]:
        """The validated per-instance rows for a target that declared per-task.

        An adapter may project them; otherwise they are read from the receipt
        the evaluator signed. A target that declares the mode together with an
        evaluator that produces no rows is a refusal rather than an empty map:
        the algorithms this mode exists for cannot work from one, and an empty
        channel is how the previous state of this was mistaken for working.
        """
        if mode != ScoreGranularity.PER_TASK.value:
            return {}
        raw = feedback.get("per_task") if isinstance(feedback, Mapping) else None
        if raw is None and isinstance(receipt.metadata, Mapping):
            raw = receipt.metadata.get("per_task")
        if raw is None:
            raise EvalBrokerError(
                "the evaluation target declares per-task feedback and this evaluator "
                "projected no per-instance rows", "policy")
        return per_task_rows(raw, source="the %s evaluator" % receipt.adapter,
                             measured_values_disclosed=self._measured_values_disclosed())

    def _measured_values_disclosed(self) -> bool:
        """Whether a per-instance row may carry the candidate's own figure.

        ``measured_value`` is the per-instance form of the scored metric, which
        ``baseline.metric`` names and the ``metrics`` declaration marks public or
        not. A validity-only target (``feedback_detail: "validity"`` on the
        solver/harness checkers, which is what sets ``public: false`` on the
        score) therefore gets rows of feasibility, the checker's reason and the
        time, exactly as its task package documents -- and never the error it
        withholds.
        """
        target = self.evaluation_target
        declared = [goal for goal in (target.get("metrics") or ())
                    if isinstance(goal, Mapping) and goal.get("id")]
        if not declared:
            return True
        baseline = target.get("baseline")
        scored = (str(baseline["metric"]) if isinstance(baseline, Mapping) and baseline.get("metric")
                  else str(declared[0]["id"]))
        for goal in declared:
            if str(goal["id"]) == scored:
                return bool(goal.get("public", True))
        return True

    def _score_all(
        self,
        attempt_id: str,
        answers: Mapping[str, str],
        *,
        candidate_sha256: str,
        requester: Requester,
        path: Path | None = None,
        repeats_per_task: int = 1,
    ) -> dict[str, Any]:
        if self.evaluation_adapter is not None:
            run_dir = self._evaluation_run_dir(attempt_id)
            run_dir.mkdir(parents=True, exist_ok=True)
            target = thaw_json(self.evaluation_target)
            repeats = max(1, int(repeats_per_task or 1))
            target["execution_context"] = {
                "attempt_id": attempt_id,
                "candidate_sha256": candidate_sha256,
                "purpose": "candidate",
                "requester": requester.value,
                "repeats_per_task": repeats,
            }
            if repeats > 1:
                target["repeats_per_task"] = repeats
            self.evaluation_adapter.prepare(target, run_dir=run_dir)
            candidate: object = path if path is not None else dict(answers)
            from multivac_rsi.evaluation_backend import EvaluationExecutionError
            from multivac_rsi.evaluation_runtime import EvaluationRuntimeError
            try:
                receipt = self.evaluation_adapter.score(candidate, target, run_dir=run_dir)
            except EvaluationExecutionError as error:
                raise EvalBrokerError("evaluation execution or receipt validation failed; diagnostics retained by Host", "runtime") from error
            except EvaluationRuntimeError as error:
                # The adapter's own failure, which used to leave the broker as a
                # plain ``RuntimeError``: past the ``except EvalBrokerError``
                # that records ``submit_error``, so the failed submission was in
                # no journal, and carrying the evaluator's last thousand
                # characters of stderr in its message, so a held-out suite's
                # instances could reach the Agent through it. Three halves of
                # the backend path, applied here: the output stays with the
                # Host, the submission is on the journal, and a fault in the
                # evaluator's declaration is not offered back as a retry.
                self._retain_evaluator_error(attempt_id, run_dir, error)
                if getattr(error, "deterministic", False):
                    refusal = EvalBrokerError(
                        "the configured evaluator cannot run as declared; its diagnostics are "
                        "retained by Host (evaluator_error.json beside the receipt, and the run "
                        "journal). Submitting again cannot change it", "policy")
                    refusal.deterministic_refusal = True
                    raise refusal from error
                raise EvalBrokerError(
                    "evaluation failed; evaluator diagnostics retained by Host", "runtime") from error
            first = self._adapter_metrics(receipt, candidate_sha256=candidate_sha256)
            if repeats > 1 and not first.get("_replicates"):
                goals = self._public_goals()
                primary = str(goals[0].get("id") or "") if goals else (
                    next(iter(first.get("_adapter") or ())) if len(first.get("_adapter") or ()) == 1 else None
                )
                reps: list[dict[str, Any]] = []
                if primary and primary in (first.get("_adapter") or {}):
                    reps.append({"replicate_id": "r0", "score": float(first["_adapter"][primary]), "source": "submit"})
                for rep_idx in range(1, repeats):
                    rep_dir = run_dir / f"rep_{rep_idx}"
                    rep_dir.mkdir(parents=True, exist_ok=True)
                    rep_target = thaw_json(target)
                    rep_target["execution_context"]["replicate_index"] = rep_idx
                    rep_receipt = self.evaluation_adapter.score(candidate, rep_target, run_dir=rep_dir)
                    rep_proj = self._adapter_metrics(rep_receipt, candidate_sha256=candidate_sha256)
                    if primary and primary in (rep_proj.get("_adapter") or {}):
                        reps.append({"replicate_id": f"r{rep_idx}", "score": float(rep_proj["_adapter"][primary]), "source": "submit"})
                if reps:
                    first["_replicates"] = reps
            return first
        raise EvalBrokerError('synchronous scoring requires an EvaluationAdapter', 'runtime')

    def _public_goals(self) -> list[Mapping[str, Any]]:
        """The configured public metrics; the first is the primary one."""
        goals = self.evaluation_target.get("metrics")
        return [goal for goal in goals if isinstance(goal, Mapping) and goal.get("public", True)] if isinstance(goals, (list, tuple)) else []

    def _project_result(
        self,
        attempt_id: str,
        dataset_scores: Mapping[str, Any],
        evidence,
        *,
        record: SubmitRecord | None = None,
        duplicate_output_of: str | None = None,
    ) -> dict[str, Any]:
        if self._external_evaluation:
            metrics = dict(dataset_scores.get("_adapter", {}))
            # ``per_item`` and ``n_tasks`` are already agent-visible
            # (``heval.AGENT_VISIBLE_RESULT_FIELDS``: "scores only -- never
            # gold") and the Monitor already drops ``per_item`` from the
            # journal, so per-task feedback fills the slot this projection has
            # always declared rather than opening a second one.
            per_task = dict(dataset_scores.get("_per_task") or {})
            public_goals = self._public_goals()
            primary = str(public_goals[0].get("id") or "") if public_goals else next(iter(metrics)) if len(metrics) == 1 else None
            aggregate = metrics.get(primary) if primary else None
            improved = None
            active_level = self._active_level_for_comparison()
            cur_profile = self.profile.profile_id if self.profile is not None else self.evaluation_target.get("config_id")
            cur_isolation = str(self.evaluation_target.get("isolation") or ("sealed" if self.final_protocol else "gate"))
            cur_mode_tags = {
                "profile_id": cur_profile,
                "level": str(getattr(active_level, "name", "sealed" if self.final_protocol else "gate")),
                "isolation": cur_isolation,
            }
            cross_mode_msg = None
            if isinstance(self._last_result, Mapping):
                from multivac_rsi.eval_levels import cross_mode_refusal
                prev_mode_tags = {
                    "profile_id": self._last_result.get("profile_id"),
                    "level": self._last_result.get("level", cur_mode_tags["level"]),
                    "isolation": self._last_result.get("isolation", cur_mode_tags["isolation"]),
                }
                cross_mode_msg = cross_mode_refusal(active_level, prev_mode_tags, cur_mode_tags)
            previous = self._last_result.get("metrics", {}) if self._last_result else {}
            if cross_mode_msg is None and aggregate is not None and isinstance(previous, Mapping) and primary in previous:
                goal = public_goals[0] if public_goals else {}
                delta = float(aggregate) - float(previous[primary])
                if goal.get("direction") == "minimize":
                    delta = -delta
                improved = delta > 0 and delta >= float(goal.get("minimum_delta") or 0)
            pool_fields = {}
            if self.pool_ranker is not None and aggregate is not None:
                improved, pool_fields = self._pool_improved(attempt_id, aggregate)
            infra_error_rate = dataset_scores.get("_infra_error_rate")
            infra_fields = (
                {"infra_error_rate": float(infra_error_rate)}
                if isinstance(infra_error_rate, (int, float))
                and not isinstance(infra_error_rate, bool)
                and math.isfinite(infra_error_rate)
                else {}
            )
            extra_fields: dict[str, Any] = {}
            if record is not None:
                if getattr(record, "parent_attempt_ids", ()):
                    extra_fields["parent_attempt_ids"] = list(record.parent_attempt_ids)
                if getattr(record, "branch_path", ""):
                    extra_fields["branch_path"] = record.branch_path
            if duplicate_output_of is not None:
                extra_fields["duplicate_output_of"] = duplicate_output_of
            if isinstance(dataset_scores.get("_outcome_classes"), Mapping):
                extra_fields["outcome_classes"] = dict(dataset_scores["_outcome_classes"])
            if isinstance(dataset_scores.get("_diagnostics"), Mapping) and dataset_scores["_diagnostics"]:
                extra_fields["diagnostics"] = dict(dataset_scores["_diagnostics"])
            if isinstance(dataset_scores.get("_replicates"), list) and dataset_scores["_replicates"]:
                extra_fields["replicates"] = list(dataset_scores["_replicates"])
            if cross_mode_msg is not None:
                extra_fields["cross_mode_refusal"] = cross_mode_msg
            return {
                **pool_fields,
                **infra_fields,
                **extra_fields,
                "attempt_id": attempt_id, "status": "completed", "ok": True,
                "score": aggregate, "aggregate": aggregate, "metrics": metrics,
                "primary_metric": primary, "profile_id": cur_profile,
                "level": cur_mode_tags["level"], "isolation": cur_mode_tags["isolation"],
                "improved": improved, "per_item": per_task or None,
                "n_tasks": len(per_task) or None,
                "selected": False,
                "improvement_ok": None if evidence is None else evidence.evidence_ok,
                "evidence_ok": None if evidence is None else evidence.evidence_ok,
                "monitor": None if evidence is None else evidence.to_dict(),
                "capability_ok": None, "datasets": [],
            }


__all__ = ["DesignatedCandidate", "EvalBroker", "EvalBrokerError",
           "EvaluationProjectionError", "FEEDBACK_MODES",
           "PER_TASK_ROW_FIELDS", "per_task_rows"]
