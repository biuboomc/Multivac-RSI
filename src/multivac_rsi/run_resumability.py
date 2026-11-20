"""What of a run directory can be continued, and what has to be written off.

:mod:`multivac_rsi.run_takeover` answers whether the previous controller is really
gone. This module answers the next question, and answers it **per thing** rather
than for the whole run: a formal run is 39-93 hours and 30 evaluation attempts,
so "something in here is inconsistent, start again" throws away days of real
measurement.

It reads; it writes nothing and runs nothing. The acting is
``--resume-run``'s (layer 2), and what it decides about an attempt is made
durable by :mod:`multivac_rsi.attempt_disposition`.

Three things in the tree decide the shape of this:

* **A resume today is all-or-nothing and says nothing useful.** Every failure
  inside ``EvalBroker._restore_state`` becomes the one message "saved broker
  state cannot be restored", and ``Budget._load_existing`` refuses the whole
  ledger over one unparseable line. An operator cannot tell a torn last line
  from a tampered receipt, so they cannot tell what is safe to continue.
* **The orphan rule refuses the very case a resume is for.** Any directory under
  ``heval/evaluation_runs/`` without a saved attempt identity refuses the whole
  restore, and a controller killed between ``backend.evaluate`` and the next
  state write leaves precisely that.
* **The quota is counted off the Broker's history**, ``len(_history) +
  reserved``, not off claims and not off the ledger. So an attempt that died
  before it was scored never spent a quota slot, and re-scoring it needs no new
  quota machinery -- only a new attempt id, because a claim is an exclusive
  mkdir nothing ever removes.

A facet verdict is one of:

``ok``
    nothing to say.
``warn``
    true and worth printing, but it does not stop a resume.
``abandon``
    this *part* is lost; the run can continue without it.
``blocked``
    the run cannot be continued at all, and the reason names which file.
"""
from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from multivac_rsi.attempt_disposition import (BURNED, ORPHANED, RESUMABLE_RUNNING, SCORED, SETTLED,
                                         TRUSTED_RECEIPT, latest as latest_dispositions)
from multivac_rsi import legacy_identifiers

SCHEMA = "multivac_rsi.run_resumability.v1"

OK, WARN, ABANDON, BLOCKED = "ok", "warn", "abandon", "blocked"
_SEVERITY = {OK: 0, WARN: 1, ABANDON: 2, BLOCKED: 3}

#: Where the Broker keeps its own trees, relative to the run directory.
BROKER_ROOT = Path("heval")
EVALUATION_RUNS = "evaluation_runs"
ATTEMPT_CLAIMS = "attempt_claims"
BROKER_STATE = "broker_state.json"
BROKER_STATE_SCHEMA = "multivac_rsi.eval_broker_state.v2"
RECEIPT_STATE = "backend_state.json"

#: Where a run's sealed measurements write their receipt trees, relative to the
#: run directory -- *not* under :data:`BROKER_ROOT`. ``EvalBroker.open_final``
#: is given ``run_dir / "final_evaluation"`` and, for each ``final.report_targets``
#: entry, ``run_dir / "report_targets" / <name> / "final_evaluation"``;
#: ``eval_levels.SEALED_LEVEL`` writes ``formal_evaluation``. Looking for them
#: under ``heval`` found nothing, because nothing is ever written there.
SEALED_ROOTS = ("final_evaluation", "formal_evaluation")
REPORT_TARGETS = "report_targets"

#: What a human has to do about an interrupted sealed measurement. There is no
#: way through it from here: with its state retained the Broker reattaches the
#: handle and the bridge refuses a running evaluation unless that backend
#: declares ``resume_running`` -- which the sealed protocol's backends do not
#: (``ai4ai_dpo_evaluation`` is the one backend in the tree that declares it,
#: and only when its own option selects it), and without it the directory is non-empty, so
#: ``open_final`` refuses to measure into it -- "a fresh measurement would
#: overwrite a sealed result".
SEALED_MANUAL_STEP = ("move the named receipt directories aside and run the final protocol "
                      "again; neither reattaching nor re-measuring is possible while they "
                      "are there")

#: The Agent context ``Host.create(resume=True)`` refuses to continue without.
AGENT_CONTEXT = ("run_intent.json", "inventory.json", "opening_brief.md")


@dataclass(frozen=True)
class Facet:
    """One checked property of a run directory."""

    name: str
    verdict: str
    reason: str
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "verdict": self.verdict, "reason": self.reason,
                "detail": dict(self.detail)}


@dataclass(frozen=True)
class AttemptDisposition:
    """What one evaluation attempt is worth to a resume."""

    attempt_id: str
    disposition: str
    reason: str
    evaluation_dir: str | None = None
    candidate_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"attempt_id": self.attempt_id, "disposition": self.disposition,
                "reason": self.reason, "evaluation_dir": self.evaluation_dir,
                "candidate_sha256": self.candidate_sha256}


@dataclass(frozen=True)
class RunResumability:
    run_dir: str
    facets: tuple[Facet, ...]
    attempts: tuple[AttemptDisposition, ...]
    inspected_at_wall: float

    @property
    def blockers(self) -> tuple[Facet, ...]:
        return tuple(facet for facet in self.facets if facet.verdict == BLOCKED)

    @property
    def resumable(self) -> bool:
        return not self.blockers

    def facet(self, name: str) -> Facet | None:
        for facet in self.facets:
            if facet.name == name:
                return facet
        return None

    def attempt(self, attempt_id: str) -> AttemptDisposition | None:
        for item in self.attempts:
            if item.attempt_id == attempt_id:
                return item
        return None

    def of_disposition(self, disposition: str) -> tuple[AttemptDisposition, ...]:
        return tuple(item for item in self.attempts if item.disposition == disposition)

    @property
    def public_message(self) -> str:
        """Names, counts and reason codes only -- never a path's contents or a secret."""
        if self.resumable:
            head = "this run can be continued"
        else:
            head = "this run cannot be continued: " + "; ".join(
                "%s (%s)" % (facet.name, facet.reason) for facet in self.blockers)
        notes = ["%s (%s)" % (facet.name, facet.reason) for facet in self.facets
                 if facet.verdict in (WARN, ABANDON)]
        counts = {}
        for item in self.attempts:
            counts[item.disposition] = counts.get(item.disposition, 0) + 1
        parts = [head]
        if notes:
            parts.append("also: " + "; ".join(notes))
        if counts:
            parts.append("attempts: " + ", ".join("%s=%d" % pair for pair in sorted(counts.items())))
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "run_dir": self.run_dir, "resumable": self.resumable,
                "inspected_at_wall": self.inspected_at_wall,
                "facets": [facet.to_dict() for facet in self.facets],
                "attempts": [item.to_dict() for item in self.attempts]}


# --------------------------------------------------------------- run-level facets
def _ownership(run_dir: Path) -> Facet:
    """Whether anybody still holds this directory -- and whether that can be known at all."""
    from multivac_rsi.run_takeover import _owner_document, _owner_path, owner_verdict
    if _owner_path(run_dir).exists():
        try:
            # The same reading ``claim_ownership`` does, and for the same
            # reason: "no record" and "a record nobody could read" are not the
            # same answer, and taking the second for the first is how a live run
            # gets claimed out from under its controller. ``owner_record``
            # answers None to both.
            _owner_document(run_dir)
        except (OSError, ValueError) as error:
            return Facet("ownership", BLOCKED, "unreadable_ownership_record",
                         {"error_type": type(error).__name__})
    verdict = owner_verdict(run_dir)
    if verdict["reason"] == "no_owner":
        # A run with no ownership record is not a run nobody is running. Every
        # run started before this layer existed has none -- including the ones
        # on this host at the moment -- and from outside there is nothing to
        # tell a live one from an abandoned one: no heartbeat to be stale, and a
        # ledger whose last row was written an hour ago is equally consistent
        # with a long evaluation and with a dead controller. So it is a human's
        # call, except where the run wrote its own conclusion.
        try:
            age = max(0.0, time.time() - (run_dir / "ledger.jsonl").stat().st_mtime)
        except OSError:
            age = None
        detail = {"ledger_age_s": None if age is None else round(age, 1)}
        if (run_dir / "control" / "monitor_result.json").is_file():
            return Facet("ownership", WARN, "no_ownership_record_but_run_concluded", detail)
        return Facet("ownership", BLOCKED, "no_ownership_record", detail)
    if verdict["owned"]:
        return Facet("ownership", BLOCKED, verdict["reason"],
                     {"heartbeat_age_s": verdict.get("heartbeat_age_s"),
                      "same_host": verdict.get("same_host")})
    return Facet("ownership", OK, verdict["reason"], {"same_host": verdict.get("same_host")})


def _authority(run_dir: Path) -> Facet:
    """The authority is the only proof of what this run was; without it nothing else matters."""
    from multivac_rsi.run_authority import SCHEMA_VERSION, RunAuthority
    path = run_dir / "control" / "authority.json"
    if legacy_identifiers.run_predates_rename(run_dir):
        # Readable, and that is all: see legacy_identifiers.refuse_run_from_before_rename.
        return Facet("authority", BLOCKED, "predates_rename")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or legacy_identifiers.current(document.get("schema_version")) != SCHEMA_VERSION:
            return Facet("authority", BLOCKED, "invalid_schema")
        stored = RunAuthority(document["configuration"])
        if document.get("sha256") != stored.fingerprint:
            return Facet("authority", BLOCKED, "integrity_mismatch")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return Facet("authority", BLOCKED, "unreadable", {"error_type": type(error).__name__})
    intent = document["configuration"].get("run_intent") or {}
    return Facet("authority", OK, "verified",
                 {"run_id": intent.get("run_id"), "task_id": intent.get("task_id")})


def _run_configuration(run_dir: Path, config: Any) -> Facet:
    """A resume continues *this* run, so the configuration has to be the frozen one."""
    path = run_dir / "control" / "run_config.json"
    if not path.is_file():
        return Facet("run_config", WARN, "not_frozen")
    if config is None:
        return Facet("run_config", OK, "frozen_not_compared")
    try:
        frozen = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return Facet("run_config", BLOCKED, "unreadable", {"error_type": type(error).__name__})
    if frozen != config.to_dict():
        return Facet("run_config", BLOCKED, "differs_from_frozen_run")
    return Facet("run_config", OK, "matches_frozen_run")


def _budget_spec(run_dir: Path):
    """The run's own budget, from the authority, so the ledger can be replayed against it."""
    from multivac_rsi.spec import TaskSpec
    try:
        document = json.loads((run_dir / "control" / "authority.json").read_text(encoding="utf-8"))
        return TaskSpec.from_dict(document["configuration"]["task_spec"]).budget
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _ledger(run_dir: Path) -> Facet:
    """The replay the resume will actually do, done here for its error message.

    The ledger is the most durable file in a run directory (fsynced per row) and
    the most brittle (one unparseable line and ``Budget`` refuses to open it).
    Reporting the line number is the whole value: a torn *last* line is a
    controller killed mid-append, which is an operator decision about one row,
    while a bad line in the middle is something else entirely. Nothing here
    truncates anything -- a row that reached fsync is spent GPU time, and
    dropping it silently would under-charge the run.
    """
    from multivac_rsi.budget import Budget, Ledger, LedgerIntegrityError, LedgerKind
    path = run_dir / "ledger.jsonl"
    if not path.is_file():
        return Facet("ledger", BLOCKED, "missing")
    try:
        raw = path.read_bytes()
    except OSError as error:
        return Facet("ledger", BLOCKED, "unreadable", {"error_type": type(error).__name__})
    torn_tail = bool(raw) and not raw.endswith(b"\n")
    try:
        ledger = Ledger(path, load_existing=True)
    except LedgerIntegrityError as error:
        return Facet("ledger", BLOCKED, "torn_tail" if torn_tail else "invalid_entry",
                     {"detail": str(error), "rows": raw.count(b"\n") + (1 if torn_tail else 0)})
    rows = list(ledger)
    if not any(entry.ref == "budget.start" for entry in ledger.of_kind(LedgerKind.NOTE)):
        return Facet("ledger", BLOCKED, "no_budget_origin", {"rows": len(rows)})
    # Loading the rows is not the replay. ``Budget.resume`` recomputes the whole
    # of the spend from them, and it is where a charge identity that conflicts
    # with a persisted receipt, or a token reservation with no typed
    # settlement, is refused -- neither of which a parse can see. It writes
    # nothing: ``record_start=False``, and the ledger is already in memory.
    spec = _budget_spec(run_dir)
    if spec is None:
        return Facet("ledger", WARN, "loaded_but_not_replayed",
                     {"rows": len(rows), "detail": "the authority does not yield a budget"})
    try:
        Budget.resume(spec, ledger)
    except Exception as error:  # noqa: BLE001 - whatever it refuses, a resume refuses too
        return Facet("ledger", BLOCKED, "replay_refused",
                     {"rows": len(rows), "error_type": type(error).__name__, "detail": str(error)})
    if torn_tail:
        # Parsed, but the file does not end on a row boundary: the next append
        # would glue itself onto a partial line.
        return Facet("ledger", WARN, "torn_tail_parsed", {"rows": len(rows)})
    return Facet("ledger", OK, "replayed", {"rows": len(rows)})


def _storage(run_dir: Path) -> Facet:
    if (run_dir / "control" / "storage_release.json").is_file():
        return Facet("storage", BLOCKED, "released")
    return Facet("storage", OK, "retained")


def _agent_context(run_dir: Path) -> Facet:
    """``Host.create(resume=True)`` refuses without the Agent's retained context."""
    missing, linked = [], []
    for name in AGENT_CONTEXT:
        path = run_dir / "workspace" / ".rsi" / name
        if path.is_symlink():
            linked.append(name)
        elif not path.is_file():
            missing.append(name)
    if linked:
        return Facet("agent_context", BLOCKED, "symlinked", {"files": linked})
    if missing:
        return Facet("agent_context", BLOCKED, "missing", {"files": missing})
    return Facet("agent_context", OK, "retained")


def _held_leases(run_dir: Path) -> Facet:
    """Never blocking: it says what layer 2 has to account for before leasing more."""
    from multivac_rsi.compute.held_leases import HeldLeases, held_dir
    entries = HeldLeases(held_dir(run_dir)).entries()
    if not entries:
        return Facet("held_leases", OK, "none_held")
    gpu = sum(int(entry.get("gpu") or 0) for entry in entries)
    return Facet("held_leases", WARN, "held", {"leases": len(entries), "gpu": gpu,
                 "states": sorted({str(entry.get("state")) for entry in entries})})


def _verdict_record(run_dir: Path) -> Facet:
    """Whether the run's own conclusion was ever written.

    ``monitor_result.json`` is written by the dying controller's own ``close``,
    so a controller that vanished leaves none -- and ``run_facts.verdict`` then
    returns nothing at all, which reads exactly like a run still in progress.
    That absence is the normal state of a run worth resuming, so it is a note,
    not a fault. (The ownership record is the only thing that tells the two
    apart, and it is not in the event stream; layer 2's ``run_resumed`` event is
    where that gets fixed.)
    """
    if (run_dir / "control" / "monitor_result.json").is_file():
        return Facet("verdict_record", WARN, "already_concluded")
    return Facet("verdict_record", OK, "no_conclusion_written")


def _sealed(run_dir: Path, *, resume_running: bool) -> Facet:
    """A final, sealed measurement that died half-made has to be made again.

    A designated evaluation (``final_evaluation``, ``formal_evaluation``, a
    report target's own) keeps **no** broker state: its receipt tree *is* its
    state, and the Broker refuses to overwrite a sealed result. So one that was
    interrupted can be neither continued nor believed.

    That makes it ``blocked``, not ``abandon``: abandoning says "the run can go
    on without this part", and it cannot. ``open_final`` has exactly two paths
    and an interrupted measurement fails both -- with its state retained it
    reattaches the handle, and the bridge refuses a running evaluation; without
    it the directory is not empty, and measuring into one that holds evidence is
    refused outright. So nothing downstream can act on an ``abandon`` here. The
    facet names the step a human has to take instead
    (:data:`SEALED_MANUAL_STEP`).
    """
    roots = [run_dir / name for name in SEALED_ROOTS]
    targets = run_dir / REPORT_TARGETS
    if targets.is_dir():
        roots.extend(sorted(path / "final_evaluation" for path in targets.iterdir()
                            if path.is_dir()))
    sealed, incomplete = [], []
    for root in roots:
        if not root.is_dir():
            continue
        for state in sorted(root.rglob(RECEIPT_STATE)):
            label = state.parent.relative_to(run_dir).as_posix()
            sealed.append(label)
            disposition, reason, _candidate = _receipt_verdict(state.parent,
                                                               resume_running=resume_running)
            if disposition not in (TRUSTED_RECEIPT, RESUMABLE_RUNNING):
                incomplete.append({"label": label, "reason": reason})
    if not sealed:
        return Facet("sealed_evaluation", OK, "none")
    if incomplete:
        return Facet("sealed_evaluation", BLOCKED, "sealed_measurement_incomplete",
                     {"sealed": sealed, "incomplete": incomplete,
                      "manual_step": SEALED_MANUAL_STEP})
    return Facet("sealed_evaluation", OK, "every_sealed_measurement_complete", {"sealed": sealed})


def _evidence(run_dir: Path) -> Facet:
    """The files a crash leaves torn, none of which stops a resume.

    ``task_spec.json`` is rewritten whole on every start, including a resume, so
    a torn one is replaced; ``monitor_trajectory.md`` is re-rendered from the
    journal on the next row. They are reported because an operator reading the
    directory should not have to wonder.
    """
    torn = []
    spec = run_dir / "task_spec.json"
    if spec.is_file():
        try:
            json.loads(spec.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            torn.append("task_spec.json")
    journal = run_dir / "monitor_trajectory.jsonl"
    try:
        raw = journal.read_bytes()
    except OSError:
        raw = b""
    if raw and not raw.endswith(b"\n"):
        torn.append("monitor_trajectory.jsonl")
    if torn:
        return Facet("evidence", WARN, "torn", {"files": torn})
    return Facet("evidence", OK, "intact")


def _refused_at_submission(run_dir: Path) -> dict[str, str]:
    """Attempt ids the Monitor or the gate refused, from the trajectory journal.

    A refused submission has already had its answer: the claim is burned, but
    there is nothing to decide about it and nothing was lost. It is read from
    the journal because that is the only place a refusal before
    ``backend.evaluate`` is written down.
    """
    refused: dict[str, str] = {}
    try:
        lines = (run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return refused
    for line in lines:
        if '"submit_error"' not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a torn row; the journal is not fsynced
        if row.get("event") == "submit_error" and isinstance(row.get("attempt_id"), str):
            refused[row["attempt_id"]] = "refused_at_submission"
    return refused


def _chain(run_dir: Path) -> Facet:
    """A generation that started and never reported is legible in ``chain.json``."""
    path = run_dir / "control" / "self_iteration" / "chain.json"
    if not path.is_file():
        return Facet("chain", OK, "not_a_chain")
    try:
        chain = json.loads(path.read_text(encoding="utf-8"))
        generations = [entry for entry in chain["generations"] if isinstance(entry, Mapping)]
        if len(generations) != len(chain["generations"]):
            raise ValueError("generation entry is not an object")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return Facet("chain", BLOCKED, "unreadable", {"error_type": type(error).__name__})
    unfinished = [entry.get("generation_id") for entry in generations if "ok" not in entry]
    incumbent = (chain.get("incumbent") or {}).get("generation_index")
    if unfinished:
        return Facet("chain", ABANDON, "generation_never_reported",
                     {"generations": [str(name) for name in unfinished], "incumbent": incumbent})
    return Facet("chain", OK, "every_generation_reported",
                 {"generations": len(generations), "incumbent": incumbent})


# ------------------------------------------------------------------- the attempts
def _receipt_verdict(directory: Path, *, resume_running: bool) -> tuple[str, str, str | None]:
    """Read one evaluation's persisted state. Returns (disposition, reason, candidate digest).

    What is checked here is what can be checked without constructing the
    evaluation backend: the document against its own digest, the state schema,
    the retained target against its digest, and a receipt being present. The
    backend re-validates the receipt itself when it restores it
    (``validate_evaluation_receipt``), and an attempt that fails *there* falls
    back to ``orphaned`` -- this never scores anything, it only says what is
    worth trying.
    """
    from multivac_rsi.config_snapshot import freeze_json
    from multivac_rsi.evaluation_backend import (STATE_VERSION, evaluation_state_digest,
                                            evaluation_state_matches_digest)
    path = directory / RECEIPT_STATE
    if not path.is_file():
        return ORPHANED, "no_persisted_evaluation_state", None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("evaluation state is not an object")
    except (OSError, ValueError):
        return ORPHANED, "unreadable_evaluation_state", None
    target = document.get("target")
    context = target.get("execution_context") if isinstance(target, Mapping) else None
    candidate = context.get("candidate_sha256") if isinstance(context, Mapping) else None
    if not evaluation_state_matches_digest(document):
        return ORPHANED, "evaluation_state_integrity_mismatch", candidate
    if legacy_identifiers.current(document.get("state_schema_version")) != STATE_VERSION:
        return ORPHANED, "unsupported_evaluation_state_schema", candidate
    try:
        if document["target_sha256"] != evaluation_state_digest(freeze_json(document["target"])):
            return ORPHANED, "retained_evaluation_target_differs", candidate
    except (KeyError, TypeError, ValueError):
        return ORPHANED, "retained_evaluation_target_differs", candidate
    state = document.get("state")
    if state == "completed":
        if document.get("receipt") is None:
            return ORPHANED, "completed_without_receipt", candidate
        return TRUSTED_RECEIPT, "receipt_self_verified", candidate
    if state == "running":
        if not resume_running:
            return ORPHANED, "running_and_backend_cannot_resume_running", candidate
        if any(document.get(key) is not None for key in ("receipt", "failure", "ended_at")):
            return ORPHANED, "running_conflicts_with_terminal_evidence", candidate
        return RESUMABLE_RUNNING, "running_and_resumable", candidate
    return ORPHANED, "evaluation_state_%s" % (state if isinstance(state, str) else "unknown"), candidate


def _broker(run_dir: Path, *, resume_running: bool) -> tuple[Facet, list[AttemptDisposition]]:
    root = run_dir / BROKER_ROOT
    state_path = root / BROKER_STATE
    runs = root / EVALUATION_RUNS
    claims = root / ATTEMPT_CLAIMS
    if not state_path.is_file():
        if runs.exists() or claims.exists():
            return Facet("broker", BLOCKED, "state_missing_with_evaluation_evidence"), []
        return Facet("broker", OK, "no_evaluation_session"), []
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or legacy_identifiers.current(raw.get("schema")) != BROKER_STATE_SCHEMA:
            return Facet("broker", BLOCKED, "unsupported_state_schema"), []
        history = [str(entry["attempt_id"]) for entry in raw["history"]]
        scores = {str(aid): value for aid, value in (raw.get("scores") or {}).items()}
        candidates = {str(aid): saved for aid, saved in (raw.get("candidate_evaluations") or {}).items()}
        references = {str(aid) for aid in (raw.get("reference_evaluations") or {})}
        retired = {str(aid) for aid in (raw.get("retired_reference_attempts") or [])}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return Facet("broker", BLOCKED, "state_unreadable", {"error_type": type(error).__name__}), []

    decided = latest_dispositions(root)
    refused = _refused_at_submission(run_dir)
    attempts: list[AttemptDisposition] = []
    for attempt_id in history:
        attempts.append(AttemptDisposition(
            attempt_id, SCORED, "in_history_with_score" if attempt_id in scores else "in_history",
            str(runs / attempt_id) if (runs / attempt_id).is_dir() else None))
    for attempt_id, saved in sorted(candidates.items()):
        disposition, reason, candidate = _receipt_verdict(runs / attempt_id, resume_running=resume_running)
        record = saved.get("record") if isinstance(saved, Mapping) else None
        if candidate is None and isinstance(record, Mapping):
            candidate = record.get("payload_sha256")
        if (runs / attempt_id / "finalization_error.json").is_file() and disposition == TRUSTED_RECEIPT:
            # Finalization already refused this evaluation's result and said so
            # beside the receipt -- and that is *not* settled, because the
            # Broker does not persist ``finalized``: a resume reattaches this
            # candidate and finalizes it again. It reaches the same refusal, from
            # the same retained receipt, so nothing is lost and nothing is
            # scored; but calling it settled would say the Broker leaves it
            # alone, and the Broker does not. The disposition stays what the
            # receipt says -- believe it, never re-measure -- and the reason
            # names the refusal a resume will reach again.
            reason = "receipt_self_verified_and_finalization_already_refused"
        attempts.append(AttemptDisposition(attempt_id, disposition, reason,
                                           str(runs / attempt_id), candidate))
    # A reference evaluation that cannot be restored stops the whole session,
    # and no write-off may clear it: dropping a baseline would change what the
    # gate compares against. It is reported as a blocker instead -- continuing
    # needs a new reference binding, which is nobody's decision to take here.
    stuck_references = []
    for attempt_id in sorted(references):
        disposition, reason, _candidate = _receipt_verdict(runs / attempt_id,
                                                           resume_running=resume_running)
        if disposition not in (TRUSTED_RECEIPT, RESUMABLE_RUNNING):
            stuck_references.append({"attempt_id": attempt_id, "reason": reason})
    known = set(history) | set(candidates) | references | retired
    # A directory nobody saved an identity for: a controller killed between
    # ``backend.evaluate`` creating it and the next state write. This is the case
    # the Broker refuses the whole session over, so it is the case that matters.
    for directory in sorted(path for path in runs.iterdir() if path.is_dir()) if runs.is_dir() else []:
        attempt_id = directory.name
        if attempt_id in known:
            continue
        disposition, reason, candidate = _receipt_verdict(directory, resume_running=resume_running)
        if disposition == RESUMABLE_RUNNING:
            # Nothing is holding its handle any more: the Broker's own record of
            # it is what died, so there is no running job to take back.
            disposition, reason = ORPHANED, "running_without_a_saved_identity"
        elif disposition == TRUSTED_RECEIPT:
            # The receipt verifies, and it still cannot be used: the Broker has
            # no submission for this id -- no record, no candidate digest, no
            # score -- and inventing one would be scoring an attempt nobody
            # made. The evidence stays on disk for a reader; the attempt is
            # written off so the session can restore, and the id stays burned.
            disposition, reason = BURNED, "completed_receipt_without_saved_identity"
        attempts.append(AttemptDisposition(attempt_id, disposition, reason, str(directory), candidate))
    accounted = {item.attempt_id for item in attempts}
    for directory in sorted(path for path in claims.iterdir() if path.is_dir()) if claims.is_dir() else []:
        if directory.name in accounted or directory.name in retired:
            continue
        if directory.name in refused:
            # The submission was refused before the evaluator was asked, and the
            # refusal is in the journal. The id is spent; nothing is undecided.
            attempts.append(AttemptDisposition(directory.name, SETTLED, refused[directory.name]))
            continue
        # Claimed, and nothing was ever written under it: the submission died
        # before the evaluator was asked. There is nothing to re-score, and the
        # id itself can never be used again.
        attempts.append(AttemptDisposition(directory.name, BURNED, "claimed_without_evaluation"))

    unexplained = [item.attempt_id for item in attempts
                   if item.disposition in (ORPHANED, BURNED) and item.attempt_id not in decided]
    detail = {"history": len(history), "pending": len(candidates), "references": len(references),
              "already_recorded": sorted(set(decided) & {item.attempt_id for item in attempts})}
    if stuck_references:
        return Facet("broker", BLOCKED, "reference_evaluation_cannot_be_restored",
                     {**detail, "stuck_references": stuck_references}), attempts
    if unexplained:
        return Facet("broker", ABANDON, "attempts_to_write_off",
                     {**detail, "attempts": sorted(unexplained)}), attempts
    return Facet("broker", OK, "every_attempt_accounted", detail), attempts


def inspect_run(run_dir: str | Path, *, config: Any = None, resume_running: bool = False) -> RunResumability:
    """Decide what this run directory is still worth, without changing any of it.

    ``config`` is the configuration a resume would be started with; given one,
    the frozen ``control/run_config.json`` is compared against it.
    ``resume_running`` is the evaluation backend's own
    ``Capabilities.resume_running``: a running evaluation can only be taken back
    by a backend that says it can, and only the ai4ai DPO evaluation does.
    """
    root = Path(run_dir)
    broker, attempts = _broker(root, resume_running=resume_running)
    facets = [_ownership(root), _authority(root), _run_configuration(root, config), _ledger(root),
              _storage(root), _agent_context(root), _held_leases(root), _verdict_record(root),
              broker, _sealed(root, resume_running=resume_running), _evidence(root), _chain(root)]
    facets.sort(key=lambda facet: (-_SEVERITY[facet.verdict], facet.name))
    return RunResumability(str(root), tuple(facets), tuple(attempts), time.time())


__all__ = ["ABANDON", "BLOCKED", "OK", "SCHEMA", "WARN", "AttemptDisposition", "Facet",
           "RunResumability", "inspect_run"]
