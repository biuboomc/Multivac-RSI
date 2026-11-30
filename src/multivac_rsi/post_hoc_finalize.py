"""Admission for finalizing one run after the fact.

A run whose loop finished and whose selection and final measurement never
happened has almost everything the final protocol needs already on disk: the
gate's history, the frozen candidates, the configuration, and the ending it
recorded. What it does not have is a Host to perform them, because the run is
over. Three acceptance runs ended that way (the fix-x design note names them) -- 30 of 30 attempts billed, the loop closed on its own terms,
and then ``staging_error`` with ``candidate: null`` -- so the measurement is
paid for and the number the run was for was never published.

This module is the gate in front of that narrow path. It decides, read-only,
whether one particular run directory may be finalized after the fact, and
refuses by name when it may not.

It is a gate and nothing else: it opens no session, performs no lap, requests
no lease, and writes nothing at all -- not a journal row, not an ownership
claim -- so asking about a run costs that run nothing, and a caller may ask
about a run it will never touch. ``--dry-run`` is therefore this function and
a print.

The two refusals that guard the online paths are not weakened and not routed
around. ``run_config`` still refuses to resume a configured loop ("the loop's
laps have billed and recorded; replaying them against a restored session would
double every one of them") and still refuses to launch into a non-empty
``run_dir``. This path is neither: it replays no lap and starts no run. What it
does is perform the finalization the run already configured, once, on the
attempts the run already billed.

Why each condition is here -- every one of them is a way to spend money twice
or to publish a number for a run that did not happen:

* **The run must be over, and unowned.** A live controller is still writing the
  directory this would read. Liveness is not decided here: ``run_takeover``
  already weighs a readable pid against a heartbeat, and refuses a stale claim
  from another host rather than guessing across machines. This takes its
  verdict and its words. v1 does not accept ``force``: a post-hoc finalize is
  never urgent enough to overrule cross-machine arbitration.
* **The loop must have closed on its own terms.** ``loop/summary.json`` with no
  ``failure``, and a gate history that reaches the run's own attempt floor, is
  what says the measurement to be finalized is the one the run was configured
  to make. A loop that died mid-round measured a prefix -- one acceptance
  rerun stopped at 8 of 30 with ``stopped="operation_failed"`` -- and finalizing a
  prefix publishes a number for a run that never ran.
* **Nothing may already be recorded.** Every receipt directory the final
  protocol will write is computable from the configuration alone, before
  anything runs, by the same pure rule the online path uses
  (:func:`receipt_labels`). So "already finalized" is a path check rather than
  a guess, and asking twice is a named refusal instead of a second
  measurement.
* **The gate's state must restore.** Without it there is no attempt to
  designate and no scores to fall back on.
* **The protocol must be the run's own.** The configuration is read out of the
  run directory itself, so this path cannot be pointed at a different protocol
  than the one that produced the attempts -- which is a stronger guarantee than
  comparing two configurations and declaring them equal. What it does require
  is that the run recorded its authority, because that is what provenance has
  to name afterwards.
* **The money must be authorized on the command.** The original run's budget is
  spent and belongs to another accounting. This measurement is new money, so
  the operator states its three bounds explicitly and not one of them has a
  default.

The budget is checked first, before anything is read: it is the caller's own
input, and a missing bound is the caller's mistake rather than a fact about the
run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath

from multivac_rsi import legacy_identifiers, run_takeover
from multivac_rsi.run_resumability import BROKER_STATE_SCHEMA

#: Where a configured task's final protocol leaves its receipts, under the run
#: directory (``eval_levels.OFFICIAL_RECEIPT_ROOTS`` names it among the three
#: official roots).
FINAL_RECEIPT_ROOT = "final_evaluation"

#: Where the gate's own state is, relative to the run directory.
GATE_STATE_PATH = ("heval", "broker_state.json")

#: Where promotion records itself. ``self_iteration`` creates it with
#: ``open("x")``, so its presence is also the online path's own guard.
PROMOTION_PATH = ("control", "self_iteration", "promotion.json")

#: Every reason this gate may refuse. A refusal carries one of these and
#: nothing else, so a caller can act on the reason and an operator reading a
#: log is never told "it failed".
REFUSALS = (
    "post_hoc_budget_not_authorized",
    "run_is_not_ended",
    "run_is_still_owned",
    "gate_state_missing",
    "loop_did_not_close",
    "no_final_protocol",
    "finalize_already_recorded",
    "protocol_differs",
    "overlay_missing_input",
    "report_not_reconstructible",
    "gate_state_changed",
    "seed_needs_a_model_copy",
    "launch_would_not_start",
    "evaluation_target_names_the_run",
)

#: The refusals that say what a run *is*: nothing to designate, nothing to
#: measure with, already done, or a loop that never closed. A lower run refused
#: for one of these is simply not a candidate. Any other refusal says the run
#: could not be judged *now* -- still running, still owned, unreadable, changed
#: -- and a layer stack with such a run is refused whole, so that an
#: authorization meant for "the lower run" is never spent on a sibling instead.
NOT_A_CANDIDATE = ("gate_state_missing", "no_final_protocol", "finalize_already_recorded",
                   "loop_did_not_close")

_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


class PostHocRefused(Exception):
    """One named reason this run may not be finalized after the fact."""

    def __init__(self, reason: str, message: str, **detail):
        if reason not in REFUSALS:
            raise ValueError(
                "a post-hoc finalize refusal must be one of " + ", ".join(REFUSALS))
        super().__init__("%s: %s" % (reason, message))
        self.reason = reason
        self.detail = dict(detail)


@dataclass(frozen=True)
class PostHocBudget:
    """The three bounds an operator authorized for one post-hoc finalize.

    Not derived from the original run and not defaulted. The original run's
    budget records what that run was allowed to spend and most of these runs
    spent all of it; this is a new charge, made by an operator, after the fact,
    and the three numbers are what they put their name to.
    """

    evaluations: int
    wall_s: float
    card_hours: float

    @classmethod
    def authorized(cls, *, evaluations=None, wall_s=None, card_hours=None) -> "PostHocBudget":
        """The bounds the operator stated, or a refusal naming what they left out."""
        missing = [name for name, value in (("evaluations", evaluations),
                                            ("wall_s", wall_s),
                                            ("card_hours", card_hours)) if value is None]
        if missing:
            raise PostHocRefused(
                "post_hoc_budget_not_authorized",
                "a post-hoc finalize spends new money, so it has no default bounds: state "
                + ", ".join(missing) + " on the command",
                missing=missing)
        if isinstance(evaluations, bool) or not isinstance(evaluations, int) or evaluations < 1:
            raise PostHocRefused("post_hoc_budget_not_authorized",
                                 "the evaluation bound must be an integer of at least 1")
        for name, value, floor in (("wall_s", wall_s, 0.0), ("card_hours", card_hours, 0.0)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < floor:
                raise PostHocRefused(
                    "post_hoc_budget_not_authorized",
                    "the %s bound must be a number of at least %g" % (name, floor))
        if float(wall_s) <= 0.0:
            raise PostHocRefused("post_hoc_budget_not_authorized",
                                 "the wall_s bound must be greater than zero")
        if float(card_hours) != 0.0:
            # Not a preference: the one card bound this path can enforce is a
            # per-lease ceiling of 0 (written into the overlay's budget, refused
            # by the gateway at request time), and a ceiling says "none" or
            # "some", never "this many card-hours". Accepting a positive number
            # would be accepting a bound nothing compares against.
            raise PostHocRefused(
                "post_hoc_budget_not_authorized",
                "a post-hoc finalize is held to 0 cards and can be held to nothing in between: "
                "card-hours must be 0 (a finalize whose evaluation needs a card is not one this "
                "path performs)", card_hours=card_hours)
        return cls(evaluations=int(evaluations), wall_s=float(wall_s),
                   card_hours=float(card_hours))


@dataclass(frozen=True)
class Admission:
    """What the gate read, for the finalize that follows it and for provenance.

    Everything here came off disk read-only. ``labels`` is the full set of
    receipt directories the final protocol will write, which is what made
    "already finalized" decidable before anything ran; ``children`` is the
    lower runs a layered run holds, in the order its ``children`` directory
    records them, for the recursion that finalizes a stack bottom-up.
    """

    run_dir: Path
    budget: PostHocBudget
    verdict: dict
    acceptance: dict
    loop_stopped: str | None
    rounds_run: int
    gate_attempts: int
    attempt_floor: int | None
    labels: tuple[str, ...]
    layered: bool
    children: tuple[Path, ...]
    gate_state_sha256: str
    authority: dict
    ownership: dict


def receipt_labels(final_config) -> tuple[str, ...]:
    """Every receipt directory one final protocol will write, from configuration alone.

    The same pure rule the online path uses -- ``configured._receipt_label``
    and ``DesignatedCandidate.receipt_label``, which are kept equal to each
    other: the first measurement of a label keeps the label, and repeat *n*
    adds ``.repeat-<n>``. In the online order, repeat by repeat.

    This being a pure function of the configuration is the whole reason
    idempotence is free here: the set of paths a finalize would write is known
    before it writes one, so a second ask is a refusal rather than a second
    measurement.
    """
    if not isinstance(final_config, dict):
        raise PostHocRefused("no_final_protocol",
                             "the run configuration declares no final protocol")
    candidates = final_config.get("candidates")
    if (not isinstance(candidates, list) or not candidates
            or not all(isinstance(name, str) and _LABEL.fullmatch(name) for name in candidates)):
        raise PostHocRefused(
            "no_final_protocol",
            "final.candidates must name at least one candidate label")
    repeats = final_config.get("repeats", 1)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= 32:
        raise PostHocRefused("no_final_protocol",
                             "final.repeats must be an integer from 1 to 32")
    return tuple(label if step == 1 else "%s.repeat-%d" % (label, step)
                 for step in range(1, repeats + 1) for label in candidates)


def _read_json(path: Path, reason: str, what: str):
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise PostHocRefused(reason, "%s is not on disk" % what, path=str(path)) from None
    except OSError as error:
        raise PostHocRefused(reason, "%s could not be read (%s)" % (what, type(error).__name__),
                             path=str(path)) from error
    try:
        document = json.loads(raw)
    except ValueError as error:
        raise PostHocRefused(reason, "%s is not readable JSON" % what,
                             path=str(path)) from error
    if not isinstance(document, dict):
        raise PostHocRefused(reason, "%s is not an object" % what, path=str(path))
    return document, raw


def children_of(run_dir: Path) -> tuple[Path, ...]:
    """The lower runs a layered run holds, in the order its directory records them."""
    root = run_dir / "children"
    if not root.is_dir():
        return ()
    found = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        run = entry / "run"
        if entry.is_dir() and run.is_dir():
            found.append(run)
    return tuple(found)


def admit(run_dir, *, budget: PostHocBudget) -> Admission:
    """Whether this run may be finalized after the fact; read-only, refuses by name.

    Raises :class:`PostHocRefused` with one of :data:`REFUSALS`. Writes
    nothing: a refusal and an admission leave the run directory byte for byte
    as it was.
    """
    if not isinstance(budget, PostHocBudget):
        raise PostHocRefused(
            "post_hoc_budget_not_authorized",
            "a post-hoc finalize needs an authorized budget, not " + type(budget).__name__)
    run = Path(run_dir)

    # -- the run is over -------------------------------------------------
    result, _ = _read_json(run / "control" / "result.json", "run_is_not_ended",
                           "the run's own result")
    if result.get("ended") is not True:
        raise PostHocRefused("run_is_not_ended",
                             "this run has not recorded an ending (ended is %r)"
                             % (result.get("ended"),))
    verdict = result.get("run_verdict") or result.get("verdict") or {}
    if not isinstance(verdict, dict) or not verdict.get("recorded"):
        raise PostHocRefused("run_is_not_ended",
                             "the run recorded no verdict to reconstruct its ending from")
    acceptance = result.get("acceptance") if isinstance(result.get("acceptance"), dict) else {}

    # -- and nobody is still writing it ----------------------------------
    ownership = run_takeover.owner_verdict(run)
    if ownership.get("owned"):
        raise PostHocRefused(
            "run_is_still_owned",
            "a controller still holds this run (%s); finalizing it now would read a "
            "directory somebody is writing" % ownership.get("reason"),
            ownership=ownership.get("reason"))

    # -- the gate's history restores -------------------------------------
    state_path = run.joinpath(*GATE_STATE_PATH)
    state, state_raw = _read_json(state_path, "gate_state_missing", "the gate's own state")
    if legacy_identifiers.current(state.get("schema")) != BROKER_STATE_SCHEMA:
        raise PostHocRefused("gate_state_missing",
                             "the gate state is of another schema (%r)" % (state.get("schema"),))
    history = state.get("history")
    if not isinstance(history, list) or not history:
        raise PostHocRefused("gate_state_missing",
                             "the gate state carries no attempt history")
    gate_attempts = len(history)

    # -- the loop closed on its own terms --------------------------------
    summary, _ = _read_json(run / "loop" / "summary.json", "loop_did_not_close",
                            "the loop's summary")
    if summary.get("failure") is not None:
        failure = summary.get("failure")
        raise PostHocRefused(
            "loop_did_not_close",
            "the loop ended on a failure (%s), so its attempts are a prefix of the "
            "measurement this run was configured to make"
            % (failure.get("stage") if isinstance(failure, dict) else failure,),
            failure=failure if isinstance(failure, dict) else None)
    rounds_run = summary.get("rounds_run")
    if isinstance(rounds_run, bool) or not isinstance(rounds_run, int) or rounds_run < 1:
        raise PostHocRefused("loop_did_not_close",
                             "the loop ran no round it could be finalized on")
    # Two endings are legitimate and they look different on disk. A condition
    # that stopped the loop is a string ("evaluation attempt limit reached
    # (30)" for a run that billed all 30 of its attempts). A loop that simply ran out its declared
    # rounds is stopped by nothing, and the journal drops a field whose value
    # is None, so its summary carries no ``stopped`` at all -- that is the
    # cleanest ending there is, not a missing one. What may not pass is a loop
    # that recorded no ending *and* did not run out its rounds: an
    # ``until_stop`` loop has to say what stopped it.
    declared = summary.get("rounds_configured")
    ran_out = (isinstance(declared, int) and not isinstance(declared, bool)
               and rounds_run >= declared)
    # The loop writes ``stopped = ended or closed``, so "nothing stopped it"
    # reaches disk as the empty string, while the journal's own row drops the
    # field entirely. Both spellings mean the same thing and neither is an
    # error, so they are normalised to one.
    stopped = summary.get("stopped") or None
    if stopped is not None and not isinstance(stopped, str):
        raise PostHocRefused("loop_did_not_close",
                             "the loop's own ending is not readable (%r)" % (stopped,))
    if stopped is None and not ran_out:
        raise PostHocRefused(
            "loop_did_not_close",
            "the loop recorded no ending and did not run out its declared rounds "
            "(%r configured, %d run)" % (declared, rounds_run),
            rounds_configured=declared, rounds_run=rounds_run)
    floor = ((result.get("agent_iteration_budget") or {}).get("effective") or {}).get("min_attempts")
    attempt_floor = floor if isinstance(floor, int) and not isinstance(floor, bool) else None
    if attempt_floor is not None and gate_attempts < attempt_floor:
        raise PostHocRefused(
            "loop_did_not_close",
            "the gate billed %d attempts and this run's own floor is %d; finalizing a "
            "prefix publishes a number for a run that did not happen"
            % (gate_attempts, attempt_floor),
            gate_attempts=gate_attempts, attempt_floor=attempt_floor)

    # -- the protocol is on disk, and is this run's own -------------------
    config, _ = _read_json(run / "control" / "run_config.json", "no_final_protocol",
                           "the run's own configuration")
    options = ((config.get("task_setup") or {}).get("options") or {})
    labels = receipt_labels(options.get("final"))
    target = (options.get("final") or {}).get("target")
    if not isinstance(target, dict) or not isinstance(target.get("split"), str) or not target["split"]:
        raise PostHocRefused("no_final_protocol",
                             "the final protocol names no split to measure on")

    # -- nothing of the finalize is recorded yet --------------------------
    recorded = [label for label in labels
                if (run / FINAL_RECEIPT_ROOT / label).exists()]
    if recorded:
        raise PostHocRefused(
            "finalize_already_recorded",
            "the final protocol already has receipts here (%s); a second ask would be a "
            "second measurement" % ", ".join(recorded),
            labels=recorded)
    promotion = run.joinpath(*PROMOTION_PATH)
    if promotion.exists():
        raise PostHocRefused("finalize_already_recorded",
                             "this run already recorded a promotion")
    if acceptance.get("selection") is not None:
        raise PostHocRefused("finalize_already_recorded",
                             "this run already recorded a selection")
    if run.joinpath(*POINTER_PATH).exists():
        state = _pointer_state(run.joinpath(*POINTER_PATH))
        raise PostHocRefused("finalize_already_recorded",
                             "this run already records a post-hoc finalize (state: %s)%s"
                             % (state, _POINTER_STATE_ADVICE.get(state, "")),
                             pointer=str(run.joinpath(*POINTER_PATH)), state=state)

    # The authorized evaluation count is checked against the protocol after the run itself has
    # been cleared, so that a run which may not be finalized at all says so
    # rather than complaining about a number. Nothing has been spent either way. The final protocol
    # performs exactly one evaluation per receipt label, so an authorization
    # below that count would be spent through rather than held to: a budget
    # field nothing compares against is not a bound, and the wall and the
    # 0-card spec are the only two this path could otherwise enforce.
    if len(labels) > budget.evaluations:
        raise PostHocRefused(
            "post_hoc_budget_not_authorized",
            "this run's final protocol measures %d candidates (%s) and %d evaluation(s) "
            "were authorized" % (len(labels), ", ".join(labels), budget.evaluations),
            needed=len(labels), authorized=budget.evaluations, labels=list(labels))

    # A post-hoc finalize binds the gate through the same seeding a session
    # gets (`ConfiguredTaskSetup._seed_and_bind`), because an evaluation
    # plugin's `bind` may read what was seeded. A ``generation`` seed is the
    # exception that matters: it materializes a whole base model into the
    # lease's workspace (`Host.copy_base_model_into`, a byte copy by default),
    # for an Agent this path does not run -- inside the lease and after
    # staging, where it either fails on the model's source or spends the
    # authorized wall copying gigabytes. Whether a weights evaluation needs
    # that model is not something this path can decide, so it is decided
    # here, read-only, by refusing.
    seeds = (options.get("workspace") or {}).get("seed") or ()
    model_seeds = [seed.get("to") for seed in seeds
                   if isinstance(seed, dict) and seed.get("generation")]
    if model_seeds:
        raise PostHocRefused(
            "seed_needs_a_model_copy",
            "the run seeds a model generation into its workspace (%s); binding the gate "
            "would materialize it for an Agent that does not run, so this path does not "
            "finalize such a run" % ", ".join(str(to) for to in model_seeds),
            seeds=model_seeds)

    # -- the run named its authority, for provenance ----------------------
    authority, _ = _read_json(run / "control" / "authority.json", "protocol_differs",
                              "the run's recorded authority")
    if not isinstance(authority.get("sha256"), str) or not authority["sha256"]:
        raise PostHocRefused(
            "protocol_differs",
            "the run's authority record carries no identity, so a post-hoc finalize "
            "could not say afterwards which protocol it measured")

    return Admission(
        run_dir=run, budget=budget, verdict=dict(verdict), acceptance=dict(acceptance),
        loop_stopped=stopped, rounds_run=rounds_run, gate_attempts=gate_attempts,
        attempt_floor=attempt_floor, labels=labels,
        layered=bool(result.get("layered")), children=children_of(run),
        gate_state_sha256=hashlib.sha256(state_raw.encode("utf-8")).hexdigest(),
        authority=dict(authority), ownership=dict(ownership))



# --------------------------------------------------------------- the overlay

#: What this path's two documents are. New since the rename, so it has no old
#: spelling: it is listed in ``NEW_SINCE_RENAME`` in
#: ``tests/test_legacy_identifiers.py`` rather than in the table.
PROVENANCE_SCHEMA = "multivac_rsi.post_hoc_finalize.v1"

#: Where the overlays live, under the original run.
OVERLAY_ROOT = ("control", "finalize_after_the_fact")

#: The one file a post-hoc finalize adds to the original run directory. Its
#: presence is also what makes a second ask a refusal.
POINTER_PATH = ("control", "finalized_after_the_fact.json")

#: The name the overlay's configuration must have, and where it must sit.
#:
#: Not cosmetic, and not a choice. A launch refuses a run directory that holds
#: prior state (``_initial_run_dir_available``), and the one shape it does
#: allow beside an ownership claim is "``source_path`` is
#: ``run_dir/launch.json`` and every entry is one of ``launch.json``,
#: ``controller.stdout.log``, ``controller.stderr.log``, each a plain file". So
#: an overlay whose configuration sits at ``control/run_config.json`` is
#: refused by the online path -- measured: that shape returns False, and an
#: overlay holding only ``launch.json`` returns True. Naming it this way is how
#: this path *satisfies* that refusal instead of being excused from it.
LAUNCH_FILE = "launch.json"
#: What a post-hoc finalize writes into the overlay's ``overrides.budget``: the
#: one card bound the gateway enforces (`compute.gateway._enforce_resource_limits`).
CARD_CEILING = {"max_gpu_per_lease": 0}

#: What is copied into the overlay only *after* the launch check has passed,
#: because the check requires the overlay to hold nothing but
#: :data:`LAUNCH_FILE`: a directory such as ``heval/`` present at launch time
#: makes it return False (measured). The gate's state is here and not at
#: prepare time for exactly that reason, and the ordering is pinned by a test
#: that calls the real check.
#:
#: That this is a copy is the point rather than a precaution:
#: ``designate_unselected`` writes ``candidate_selection.json`` *and* rewrites
#: ``broker_state.json``, so a finalize pointed at the run's own file would
#: edit the evidence of the attempts it is selecting among.
#:
#: The list is not a guess about what the online code reads: it grows by
#: running the thing and being refused, which is why a missing path is
#: ``overlay_missing_input`` and never a read of the original directory.
STAGED_INPUTS = (
    ("heval", "broker_state.json"),
    # The frozen candidates, because the restored state is checked against its
    # own tree: a reference's path has to resolve under
    # ``<state>/../frozen_candidates`` or the Broker refuses with "saved
    # reference candidate integrity mismatch". Found by running it, which is
    # what this list is for -- and `control/references` is deliberately *not*
    # here: it was the first guess and it changed nothing, because that check
    # reads the frozen tree and not the reference directory.
    ("heval", "frozen_candidates"),
)

#: Staged when the run has them, refused by nothing when it does not. A task
#: that declares no reference has no ``control/references`` to copy; one whose
#: restored state names references and cannot find the frozen copy is refused
#: by the task setup itself ("retained reference is missing: <id>"), which is a
#: better refusal than one invented here.
STAGED_IF_PRESENT = (
    ("control", "references"),
    # Where a candidate is restored from when its frozen copy is not used
    # (`EvalBroker`'s artifact adapter is rooted at `<heval>/candidate_artifacts`).
    ("heval", "candidate_artifacts"),
    # Each round's carry-over scan, which the final scan reads beside its own.
    ("heval", "practice_carryover"),
    # Attempts a resume wrote off: the restore reads them as known identities.
    ("heval", "attempt_disposition.jsonl"),
)

#: The saved state's evaluations that were still unobserved when the run ended:
#: their backend folders are staged with them (:func:`_stage_pending_evaluations`).
PENDING_EVALUATION_KEYS = ("reference_evaluations", "candidate_evaluations")


@dataclass(frozen=True)
class Overlay:
    """A run directory of its own, inside the run it finalizes.

    The post-hoc Host is given :attr:`run_dir`, so everything the online code
    resolves against a run directory -- its trajectory journal, the final
    protocol's receipts, promotion, the result it writes -- lands here instead
    of in the finished run. Nothing has to be intercepted path by path, which
    is why this is an overlay and not a set of patches.
    """

    path: Path
    run_dir: Path
    launch: Path
    provenance: Path
    staged: tuple[Path, ...] = ()
    moved: dict | None = None


def _platform_identity() -> dict:
    """Which code is performing this finalize, for provenance.

    A post-hoc finalize is *expected* to run on newer code than the run did --
    that is the point when the fix the run needed landed afterwards -- so the
    record has to say which code it was. On this deployment a run executes from
    a ``platform-snapshot-<sha>`` tree, and that sha is the identity; off it,
    the version and the source root are what there is.
    """
    from multivac_rsi import __version__
    root = Path(__file__).resolve().parent
    sha = None
    for part in root.parts:
        if part.startswith("platform-snapshot-"):
            sha = part[len("platform-snapshot-"):]
            break
    return {"version": __version__, "source_root": str(root), "code_sha256": sha}


def _stamp_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


#: Values in a run's recorded configuration that name the original run, the
#: layer stack it belongs to, or the parent's scratch, and that the overlay keeps on
#: purpose. Each has its reason; everything else that names one of those places
#: is rewritten to the overlay (:func:`_rewrite_to_overlay`) or, if it is not
#: under the run, refused by :func:`launch_check`. The table this comes from is
#: §十 of the design note.
KEPT_REFERENCES = {
    "/child_control": "the parent link is never opened by a finalize "
                      "(run_config.parent_link_to_start); the section still marks the budget "
                      "as the parent's carve, which is what the run was recorded with",
    "/agent/harness_profile": "a read-only input RunConfig.check validates; a finalize installs "
                              "no harness and writes nothing there",
}


def kept_reference(pointer: str) -> str | None:
    """The :data:`KEPT_REFERENCES` key a JSON pointer falls under, or None."""
    for key in KEPT_REFERENCES:
        if pointer == key or pointer.startswith(key + "/"):
            return key
    return None


def _stack_root(run: Path) -> Path:
    """The top of the layer stack a lower run (``<upper>/children/<id>/run``) belongs to."""
    if run.name == "run" and run.parent.parent.name == "children":
        return _stack_root(run.parent.parent.parent)
    return run


def run_roots(run) -> tuple[Path, ...]:
    """Every spelling of the original run a recorded value may start with.

    The run as the operator named it (made absolute), the same resolved, and
    the ``run_dir`` the run's own configuration records -- which is what
    ``{run_dir}`` was expanded to when it launched, and which ``RunConfig.load``
    resolves -- with its resolved form. One list, for the configuration's
    rewrite, the reference scan and the staged state's move: before it, the
    first two compared against the operator's spelling and the third against
    the resolved one, so a symlinked or relative ``--run`` moved nothing and
    let #12's original failure back in after the claim.
    """
    given = Path(os.path.abspath(str(run)))
    roots = [given, given.resolve()]
    config = given / "control" / "run_config.json"
    try:
        recorded = json.loads(config.read_text(encoding="utf-8")).get("run_dir")
    except (OSError, ValueError):
        recorded = None
    if isinstance(recorded, str) and recorded:
        roots += [Path(recorded), Path(recorded).resolve()]
    unique = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return tuple(unique)


def _relative_in(value, roots) -> PurePath | None:
    """``value``'s path below the first root containing it, by path components, or None.

    Components, not string prefix: ``<run>-backup`` starts with the run's name
    and is not inside it.
    """
    if not isinstance(value, str):
        return None
    path = PurePath(value)
    if not path.is_absolute():
        return None
    for root in roots:
        if path.is_relative_to(root):
            return path.relative_to(root)
    return None


def _strings(value, pointer=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, pointer + "/" + str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, pointer + "/" + str(index))
    elif isinstance(value, str):
        yield pointer, value


def _in_overlay_root(relative: PurePath | None) -> bool:
    return relative is not None and relative.parts[:len(OVERLAY_ROOT)] == OVERLAY_ROOT


def original_run_references(document, run) -> list[tuple[str, str]]:
    """Every value naming the original run, its layer stack, or the parent's scratch.

    Returned as ``(json_pointer, kind)`` with kind ``run``, ``stack`` or
    ``parent_scratch``. The overlay itself and ``/run_dir`` are not references:
    they are where this finalize writes. The run is matched in every spelling
    :func:`run_roots` gives.
    """
    roots = run_roots(run)
    stacks = tuple(dict.fromkeys(_stack_root(root) for root in roots if _stack_root(root) != root))
    found = []
    for pointer, value in _strings(document):
        relative = _relative_in(value, roots)
        if pointer == "/run_dir" or _in_overlay_root(relative):
            continue
        if pointer == "/child_control/socket":
            # The parent's scratch by definition, wherever the parent put it
            # (`ChildRunService` makes the folder; #12's was under /var/tmp).
            found.append((pointer, "parent_scratch"))
        elif relative is not None:
            found.append((pointer, "run"))
        elif _relative_in(value, stacks) is not None:
            found.append((pointer, "stack"))
    # No rule on /tmp or /var/tmp by prefix: a package or a source may sit there
    # legitimately (the suite's own fixtures do), and a prefix cannot tell the
    # parent's scratch from an input. The parent's scratch is known by where it
    # is recorded, which is the first rule above.
    return found


def _rewrite_to_overlay(document, roots, overlay: Path) -> list[str]:
    """Move every value under the original run to the same place under the overlay.

    These are what a configuration writes as ``{run_dir}/...`` -- the lease
    mount roots and transfer roots of the compute backend, for the run's own
    compute and the evaluator's -- expanded to the original run when it was
    launched. ``{run_dir}`` means the run directory of the launch, and the
    launch is now the overlay. Left alone, #12's third finalize bound its lease
    workspace in the original run (``resolve_submission_workspace``: "must be a
    separate direct run child") and left an empty lease folder there.
    ``roots`` is :func:`run_roots`'s list.
    """
    moved = []

    def visit(value, pointer):
        if isinstance(value, dict):
            for key in list(value):
                value[key] = visit(value[key], pointer + "/" + str(key))
            return value
        if isinstance(value, list):
            return [visit(item, pointer + "/" + str(index)) for index, item in enumerate(value)]
        relative = _relative_in(value, roots) if pointer != "/run_dir" else None
        if relative is not None and not _in_overlay_root(relative) and kept_reference(pointer) is None:
            moved.append(pointer)
            return str(Path(overlay) / relative) if relative.parts else str(overlay)
        return value
    visit(document, "")
    return moved


def launch_document(admission: Admission, overlay: Path, *, rewritten: list | None = None) -> dict:
    """The configuration the overlay is launched with: the run's own, moved to the overlay.

    One function for :func:`prepare`, which writes it, and :func:`launch_check`,
    which checks it without writing anything in the run. ``rewritten``, when
    given, receives the JSON pointers of the values moved to the overlay.
    """
    source = admission.run_dir / "control" / "run_config.json"
    if not source.is_file():
        raise PostHocRefused("overlay_missing_input",
                             "the overlay cannot hold the run's configuration, and this path "
                             "does not read the original run instead",
                             path="control/run_config.json")
    document = json.loads(source.read_text(encoding="utf-8"))
    document["run_dir"] = str(overlay)
    moved = _rewrite_to_overlay(document, run_roots(admission.run_dir), overlay)
    if rewritten is not None:
        rewritten.extend(moved)
    # The card bound, enforced rather than recorded: the overlay's budget may
    # only tighten the run's, and a per-lease GPU ceiling of 0 makes the
    # gateway refuse, at request time and by name, any lease that asks for a
    # card -- the evaluation plugin's as well as this path's own. That is what
    # `card_hours = 0` means here; see `PostHocBudget.authorized`.
    options = document.setdefault("task_setup", {}).setdefault("options", {})
    overrides = options.setdefault("overrides", {})
    overrides.setdefault("budget", {}).update(CARD_CEILING)
    # `child_control` is kept (KEPT_REFERENCES): a post-hoc finalize opens no
    # link to the parent. What bounds this finalize is not the parent's budget --
    # there is no parent to charge -- but its own authorization: evaluations at
    # most the labels', 0 cards per lease, and the agent lease's wall.
    return document


#: What :func:`launch_check` cannot reach without writing, said rather than implied.
LAUNCH_CHECK_NOT_EXERCISED = (
    "task setup prepare_package and image checks",
    "Host construction in the overlay",
    "the agent CPU lease and its placement",
    "staging the gate state and binding the gate",
)


def launch_check(admission: Admission, overlay: Path) -> dict:
    """Check the launch a finalize would make, before anything is claimed.

    #12's finalize admitted, dry-ran clean, and failed three seconds into the
    real launch: admission reads the run's records (its ending, its gate, its
    protocol), and the dry run stopped there, so nothing had loaded the
    configuration the overlay launches with, let alone asked what that launch
    opens. This does both, on the same code the launch runs: the document is
    :func:`launch_document`'s, it is loaded by ``RunConfig.load`` and checked by
    ``RunConfig.check`` -- the first thing ``run_from_config`` does -- and the
    host-local link the launch would open is decided by
    ``run_config.parent_link_to_start``, the function the launch calls. Should
    that ever answer with a link again, its folder is looked for here and a
    missing one is refused by name.

    Nothing is written in the run; the document is loaded from a temporary file
    outside it, because ``RunConfig.load`` reads a path.
    """
    import tempfile
    from multivac_rsi import run_config
    rewritten = []
    document = launch_document(admission, overlay, rewritten=rewritten)
    references = original_run_references(document, admission.run_dir)
    left = [pointer for pointer, _kind in references if kept_reference(pointer) is None]
    if left:
        raise PostHocRefused("launch_would_not_start",
                             "the configuration this finalize launches with still names the "
                             "original run, its layer stack or the parent's scratch at %s"
                             % ", ".join(left),
                             references=left)
    with tempfile.TemporaryDirectory(prefix="post-hoc-launch-") as scratch:
        path = Path(scratch) / LAUNCH_FILE
        path.write_text(json.dumps(document), encoding="utf-8")
        try:
            config = run_config.RunConfig.load(path)
            config.check()
        except (ValueError, TypeError, KeyError, OSError) as error:
            raise PostHocRefused("launch_would_not_start",
                                 "the configuration this finalize launches with does not check: %s: %s"
                                 % (type(error).__name__, error)) from None
    link = run_config.parent_link_to_start(config, finalizing=True)
    if link:
        folder = Path(link["socket"]).parent
        if not folder.is_dir():
            raise PostHocRefused("launch_would_not_start",
                                 "the launch would open the parent link in %s, which is gone" % folder,
                                 path=str(folder))
    recorded = document.get("child_control") or {}
    return {"config_checked": True,
            "parent_link": dict(link) if link else None,
            "recorded_child_control": recorded.get("child_id"),
            "rewritten_to_overlay": rewritten,
            "kept_references": [pointer for pointer, _kind in references],
            "not_exercised": list(LAUNCH_CHECK_NOT_EXERCISED)}


def prepare(admission: Admission, *, stamp: str | None = None) -> Overlay:
    """Build the overlay this finalize will be launched into, and its provenance.

    The overlay is left holding exactly one entry, ``launch.json``: the run's
    own configuration with its ``run_dir`` rewritten to the overlay. That is
    what the online launch check allows, so this path goes through that check
    rather than around it -- the one thing it must not do is weaken it.

    Everything else waits. The gate's state is copied by :func:`stage` after
    the check, and provenance is written *beside* the overlay rather than in
    it, because either one present at launch time makes the check refuse
    (measured, and pinned by a test that calls the real function).
    """
    run = admission.run_dir
    pointer = run.joinpath(*POINTER_PATH)
    root = run.joinpath(*OVERLAY_ROOT)
    name = stamp or _stamp_now()
    overlay = root / name
    # The claim comes first, and it is the pointer itself, written with
    # open("x"). Admission is read-only by design and takes no ownership, so
    # two finalizes of one run started together would both admit; without a
    # claim here both would spend their evaluations and the second would only
    # be refused in `record`, after the money was gone. The run still gains
    # exactly one file: `record` rewrites this one to its final state.
    _write_pointer(pointer, {"schema_version": PROVENANCE_SCHEMA, "state": "pending",
                             "overlay": str(overlay), "prepared_at": name},
                   exclusive=True)
    # From here on the claim is held, and nothing has been spent. A refusal or
    # error before the overlay is handed back gives the claim up rather than
    # leaving it pending: a pending or failed pointer tells the next operator
    # that evaluations may have been spent, and none were.
    made = []
    try:
        provenance = root / (name + ".provenance.json")
        try:
            overlay.mkdir(parents=True)
            made.append(overlay)
        except FileExistsError:
            raise PostHocRefused(
                "finalize_already_recorded",
                "an overlay for this moment is already here (%s); a second one would measure "
                "the same protocol twice" % overlay.name, overlay=str(overlay)) from None
        rewritten = []
        document = launch_document(admission, overlay, rewritten=rewritten)
        launch = overlay / LAUNCH_FILE
        launch.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        made.append(launch)
        made.append(provenance)
        provenance.write_text(json.dumps({
            "schema_version": PROVENANCE_SCHEMA,
            "prepared_at": name,
            "run_dir": str(run),
            "overlay": str(overlay),
            "launch": str(launch),
            "budget_ceiling_written": dict(CARD_CEILING),
            "rewritten_to_overlay": rewritten,
            # The ending this finalize is performed against, reconstructed from the
            # run's own record rather than assumed.
            "original": {"ended": True, "ok": admission.verdict.get("ok"),
                         "stop": admission.verdict.get("stop"),
                         "agent_stop": admission.verdict.get("agent_stop"),
                         "failure_stage": admission.verdict.get("failure_stage"),
                         "loop_stopped": admission.loop_stopped},
            "gate": {"attempts": admission.gate_attempts,
                     "attempt_floor": admission.attempt_floor,
                     "state_sha256": admission.gate_state_sha256,
                     "selected_attempt_id": None},
            "authority_sha256": admission.authority.get("sha256"),
            "labels": list(admission.labels),
            "budget": {"evaluations": admission.budget.evaluations,
                       "wall_s": admission.budget.wall_s,
                       "card_hours": admission.budget.card_hours,
                       # Whose money this is. The original run's budget is spent and
                       # accounts for the attempts; this is an operator's new charge.
                       "spent_by": "post_hoc_finalize",
                       "charged_to_the_original_run": False},
            "platform": _platform_identity(),
            "ownership": admission.ownership.get("reason"),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return Overlay(path=overlay, run_dir=overlay, launch=launch, provenance=provenance)
    except BaseException:
        _release_claim(pointer, overlay, made)
        raise


def _moved_under(run: Path, overlay: Path):
    """A function moving one value from under the original run to under the overlay, or None.

    The same containment rule as the configuration's (:func:`run_roots`,
    :func:`_relative_in`); the destination is the overlay, resolved.
    """
    roots, there = run_roots(run), Path(overlay).resolve()

    def moved(value):
        relative = _relative_in(value, roots)
        if relative is None:
            return None
        return str(there / relative)
    return moved


def _move_strings(document, moved, counts, top=None, pointers=None, pointer=""):
    """Rewrite every string ``moved`` moves, counting by top-level key.

    ``pointers``, when given, receives the JSON pointer of each value moved.
    """
    if isinstance(document, dict):
        for key in list(document):
            document[key] = _move_strings(document[key], moved, counts, key if top is None else top,
                                          pointers, pointer + "/" + str(key))
        return document
    if isinstance(document, list):
        return [_move_strings(item, moved, counts, top, pointers, pointer + "/" + str(index))
                for index, item in enumerate(document)]
    destination = moved(document)
    if destination is None:
        return document
    counts[top] = counts.get(top, 0) + 1
    if pointers is not None:
        pointers.append(pointer)
    return destination


def _move_staged_paths(run: Path, overlay: Path) -> dict:
    """Point the staged state at the staged tree: every path under the run moves.

    A restored state is verified against its own tree: a reference's path must
    resolve under ``<state>/../frozen_candidates``, and a saved evaluation's
    handle under ``<state>/../evaluation_runs`` -- #12's fourth finalize was
    refused on that one ("saved reference handle is outside this run"), the
    first two having been the only fields moved. So the rule is the
    configuration's (``_rewrite_to_overlay``): every value under the original
    run names the same place under the overlay. Nothing else changes -- no
    digest, no identity -- so every integrity check still has to pass on the
    copied bytes. The count of what moved, per top-level key, is recorded.
    """
    state = overlay.joinpath(*GATE_STATE_PATH)
    document = json.loads(state.read_text(encoding="utf-8"))
    counts = {}
    _move_strings(document, _moved_under(run, overlay), counts)
    state.write_text(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n",
                     encoding="utf-8")
    return counts


def _stage_pending_evaluations(run: Path, overlay: Path) -> dict:
    """Stage the backend folders of the evaluations the run never observed.

    #12 ended with two: the baseline reference and the last round's candidate,
    both ``completed`` in their own ``backend_state.json`` and neither settled
    in the gate's state. Restoring the gate reattaches each one
    (``EvalBroker._resume_evaluation``), and the evaluation bridge reads its
    receipt back from ``<handle.run_dir>/backend_state.json`` -- it does not run
    it again (``resume_completed``). That document names its own ``run_dir``
    and receipt path, and is sealed with a digest over itself
    (``evaluation_state_matches_digest``). So each folder is copied, those paths
    move as everything else does, and the document is sealed again with the
    platform's own digest. What was resealed, and its digest before and after,
    is returned and recorded in ``staged.json``; the receipt's bytes and every
    other field are the original's.
    """
    from multivac_rsi.evaluation_backend import evaluation_state_digest, evaluation_state_matches_digest
    # The staged copy, whose bytes admission digested -- not the run's file again.
    original = json.loads(Path(overlay).joinpath(*GATE_STATE_PATH).read_text(encoding="utf-8"))
    moved = _moved_under(run, overlay)
    resealed = {}
    for key in PENDING_EVALUATION_KEYS:
        for aid in sorted(original.get(key) or {}):
            source = Path(run) / "heval" / "evaluation_runs" / aid
            if not source.is_dir():
                raise PostHocRefused("overlay_missing_input",
                                     "the gate's state names an unobserved evaluation whose folder "
                                     "is not in the run", path="heval/evaluation_runs/" + aid)
            destination = Path(overlay) / "heval" / "evaluation_runs" / aid
            shutil.copytree(source, destination, symlinks=False)
            state = destination / "backend_state.json"
            document = json.loads(state.read_text(encoding="utf-8"))
            if not evaluation_state_matches_digest(document):
                raise PostHocRefused("overlay_missing_input",
                                     "an unobserved evaluation's state does not match its own digest "
                                     "in the run, so it is not staged", path=str(state.relative_to(overlay)))
            before = document.pop("sha256")
            counts, pointers = {}, []
            _move_strings(document, moved, counts, pointers=pointers)
            touched = [pointer for pointer in pointers if pointer == "/target" or pointer.startswith("/target/")]
            if touched:
                # The target is the identity the receipt was measured under and
                # is compared, by digest, when it is restored ("retained
                # evaluation target differs"). A path in it naming the run would
                # have to move, and moving it would change what was measured.
                raise PostHocRefused("evaluation_target_names_the_run",
                                     "an unobserved evaluation's target names the original run at %s; "
                                     "moving it would change the identity the receipt was measured "
                                     "under" % ", ".join(touched), evaluation=aid, pointers=touched)
            document["sha256"] = evaluation_state_digest(document)
            state.write_text(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n",
                             encoding="utf-8")
            resealed[aid] = {"sha256_original": before, "sha256_staged": document["sha256"],
                             "moved_pointers": pointers}
    return resealed


def stage_tree(run: Path, overlay: Path, *, check_copied=None) -> tuple[list, dict]:
    """Copy the gate's tree into the overlay and point it at itself.

    The one implementation of staging, called by :func:`stage` and by the tests
    that bind a real gate on an overlay, so the two cannot drift. Copies
    :data:`STAGED_INPUTS` and :data:`STAGED_IF_PRESENT`, hands the copied
    state's digest to ``check_copied`` before anything in it moves, moves every
    path (:func:`_move_staged_paths`), stages the unobserved evaluations
    (:func:`_stage_pending_evaluations`) and writes ``staged.json``.
    """
    run, overlay = Path(run), Path(overlay)
    staged = []
    for relative in STAGED_INPUTS + STAGED_IF_PRESENT:
        source = run.joinpath(*relative)
        if not source.exists():
            if relative in STAGED_IF_PRESENT:
                continue
            raise PostHocRefused(
                "overlay_missing_input",
                "the overlay cannot hold %s, and this path does not read the original run "
                "instead" % "/".join(relative), path="/".join(relative))
        destination = overlay.joinpath(*relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, symlinks=False)
        else:
            destination.write_bytes(source.read_bytes())
        staged.append(destination)
    copied = hashlib.sha256(overlay.joinpath(*GATE_STATE_PATH).read_bytes()).hexdigest()
    if check_copied is not None:
        check_copied(copied)
    moved = _move_staged_paths(run, overlay)
    resealed = _stage_pending_evaluations(run, overlay)
    staged.extend(overlay / "heval" / "evaluation_runs" / aid for aid in resealed)
    (overlay / "staged.json").write_text(json.dumps({
        "schema_version": PROVENANCE_SCHEMA,
        "staged": [str(path.relative_to(overlay)) for path in staged],
        "moved_paths": moved,
        "pending_evaluations_resealed": resealed,
        "gate_state_sha256_copied": copied,
        "gate_state_sha256_original": hashlib.sha256(
            run.joinpath(*GATE_STATE_PATH).read_bytes()).hexdigest(),
        "gate_state_sha256_moved": hashlib.sha256(
            overlay.joinpath(*GATE_STATE_PATH).read_bytes()).hexdigest(),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return staged, moved


def stage(admission: Admission, overlay: Overlay) -> Overlay:
    """Copy the inputs that may only appear once the overlay is a run directory.

    Called from inside the narrow path, after the launch check has accepted the
    overlay *and* after the Host has been built on it -- both refuse a
    directory that already holds state, and ``Host.from_task_package`` refuses
    one whose ``control/`` holds more than an ownership claim. So this is not a
    stylistic split from :func:`prepare`: the order is what makes the narrow
    path legal.

    That these are copies is the point rather than a precaution:
    ``designate_unselected`` writes ``candidate_selection.json`` *and* rewrites
    ``broker_state.json``, so a finalize pointed at the run's own files would
    edit the evidence of the attempts it is selecting among.
    """
    def admitted_bytes(copied):
        # Admission read and digested the gate's state; this copied it, later.
        # Everything downstream -- the attempts, the designation, the receipts --
        # rests on that one document, so the copy has to be the bytes that were
        # admitted, not whatever is there now.
        if copied != admission.gate_state_sha256:
            raise PostHocRefused(
                "gate_state_changed",
                "the gate's state changed between admission and staging (admitted %s, copied %s); "
                "admit the run again" % (admission.gate_state_sha256[:16], copied[:16]),
                admitted=admission.gate_state_sha256, copied=copied)
    staged, moved = stage_tree(admission.run_dir, overlay.path, check_copied=admitted_bytes)
    return Overlay(path=overlay.path, run_dir=overlay.run_dir, launch=overlay.launch,
                   provenance=overlay.provenance, staged=tuple(staged), moved=moved)



def record(admission: Admission, overlay: Overlay, report) -> Path:
    """Add the one file the original run gets: where the finalize went, and what it said.

    Written with ``open("x")``: a second record is a refusal, not an overwrite,
    for the same reason promotion is written that way.
    """
    run = admission.run_dir
    pointer = run.joinpath(*POINTER_PATH)
    finalization = (report or {}).get("task_finalization") or {}
    document = {
        "schema_version": PROVENANCE_SCHEMA,
        "overlay": str(overlay.path),
        "provenance": str(overlay.provenance),
        # Whether the *finalize* did what it was asked. The run's own verdict is
        # beside it and unchanged: a measurement performed afterwards does not
        # turn a run that failed into one that did not.
        "ok": bool(finalization.get("ok")),
        "run_ok": bool((report or {}).get("ok")),
        "selected_attempt_id": finalization.get("selected_attempt_id"),
        # What the finalize measured, per label, where the report keeps it.
        # It read ``report["held_out"]`` -- a key this report never has (that
        # is run_result's summary field) -- so #12's and #14's pointers said
        # ``null`` beside a finalize that had measured both labels.
        "held_out": finalization.get("metrics") or None,
        "labels": list(admission.labels),
        "gate_attempts": admission.gate_attempts,
        "platform": _platform_identity(),
    }
    _own_pending_pointer(pointer, overlay)
    document["state"] = "finalized"
    _write_pointer(pointer, document, exclusive=False)
    return pointer


#: What an operator should do about a pointer in each state, said in the refusal.
_POINTER_STATE_ADVICE = {
    "pending": ("; another finalize of this run is in progress or died without saying so -- "
                "read its overlay before removing the pointer: it may have spent evaluations"),
    "failed": ("; it failed after it was prepared and may have spent evaluations -- read its "
               "overlay and the error recorded in the pointer before removing it"),
}


def _pointer_state(pointer: Path) -> str:
    try:
        state = json.loads(pointer.read_text(encoding="utf-8")).get("state")
    except (OSError, ValueError, AttributeError):
        return "unreadable"
    # A pointer written before there were states is a finished finalize.
    return state if isinstance(state, str) and state else "finalized"


def _write_pointer(pointer: Path, document: dict, *, exclusive: bool) -> None:
    pointer.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if exclusive:
        try:
            with pointer.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            state = _pointer_state(pointer)
            raise PostHocRefused("finalize_already_recorded",
                                 "this run already records a post-hoc finalize (state: %s)%s"
                                 % (state, _POINTER_STATE_ADVICE.get(state, "")),
                                 pointer=str(pointer), state=state) from None
        return
    staging = pointer.with_name(pointer.name + ".writing")
    staging.write_text(text, encoding="utf-8")
    os.replace(staging, pointer)


def _own_pending_pointer(pointer: Path, overlay) -> None:
    """Refuse unless the pointer is the pending claim this overlay's `prepare` wrote."""
    try:
        claim = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        claim = None
    if (not isinstance(claim, dict) or claim.get("state") != "pending"
            or claim.get("overlay") != str(overlay.path)):
        state = _pointer_state(pointer) if pointer.exists() else "absent"
        raise PostHocRefused("finalize_already_recorded",
                             "the run's pointer is not this finalize's pending claim (state: %s)"
                             % state, pointer=str(pointer), state=state)


def _release_claim(pointer: Path, overlay: Path, made) -> None:
    """Undo a claim `prepare` took and could not finish: nothing was spent yet.

    Only this prepare's own pending claim is removed, and only what this
    prepare made (files first, then the overlay directory if it is empty).
    """
    for path in reversed(made):
        try:
            path.rmdir() if path.is_dir() else path.unlink()
        except OSError:
            pass
    try:
        claim = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if (isinstance(claim, dict) and claim.get("state") == "pending"
            and claim.get("overlay") == str(overlay)):
        pointer.unlink()


def _mark_failed(admission: Admission, overlay, error: BaseException) -> None:
    """Leave a failed finalize's claim in place, saying so, so it keeps refusing."""
    pointer = admission.run_dir.joinpath(*POINTER_PATH)
    try:
        _own_pending_pointer(pointer, overlay)
    except PostHocRefused:
        return
    _write_pointer(pointer, {"schema_version": PROVENANCE_SCHEMA, "state": "failed",
                             "overlay": str(overlay.path),
                             "error": "%s: %s" % (type(error).__name__, str(error)[:2000])},
                   exclusive=False)


# ------------------------------------------------- the report it is handed

#: Where every key of the report the online finalization reads comes from.
#: There is no default in this table on purpose: a key that cannot be read is
#: :data:`REFUSALS`'s ``report_not_reconstructible`` with its own name.
REPORT_SOURCES = (
    ("ok", "control/result.json", "run_verdict.ok"),
    ("stop", "control/result.json", "run_verdict.stop"),
    ("agent_stop", "control/result.json", "run_verdict.agent_stop"),
    ("session_stop", "control/monitor_result.json", "agent_session.session_stop"),
    ("loop.stopped", "loop/summary.json", "stopped"),
)


def reconstructed_report(admission: Admission) -> dict:
    """The report the online finalization branches read, rebuilt from the run's record.

    ``configured.finalize`` and ``_finalized_report`` do not take "the run
    failed" for an answer: they branch on *how* it ended. ``report["stop"]``
    is compared against the infrastructure, operator-finish and budget stops,
    ``report["session_stop"]`` goes through the session wall clock,
    ``report["loop"]["stopped"]`` through the loop wall deadline, and the gate's
    own ``selected_attempt_id`` decides whether there is a selection to honour.

    Handing it ``{"ok": False, "stop": "staging_error"}`` and nothing else --
    which is what the first draft of this design proposed -- would send every
    post-hoc finalize down ``unselected_fallback``. That is the *fallback*, not
    this run's ending, and a finalize that always takes it is not performing the
    run's protocol, it is performing one.

    So every key comes from the run's own record (:data:`REPORT_SOURCES`) and a
    key that is not there refuses by name rather than taking a default. #11's
    first run reconstructs to ``ok: false`` / ``stop: staging_error`` /
    ``agent_stop: not_started`` / ``session_stop: not_started`` and a loop that
    stopped on "evaluation attempt limit reached (30)" -- which does land on the
    unselected fallback, because that is how it ended: the loop ran out its
    attempts, the session never started, and the Agent never selected.
    """
    run = admission.run_dir
    monitor, _ = _read_json(run / "control" / "monitor_result.json",
                            "report_not_reconstructible", "the run's monitor result")
    session = monitor.get("agent_session")
    session = session if isinstance(session, Mapping) else {}

    def required(key, value, *, kinds):
        if not isinstance(value, kinds) or (isinstance(value, str) and not value):
            where = next((f"{path} ({field})") for name, path, field in REPORT_SOURCES
                         if name == key)
            raise PostHocRefused(
                "report_not_reconstructible",
                "%s cannot be read from this run's record (%s), and this path does not "
                "default it: the finalization branches on it" % (key, where), key=key)
        return value

    report = {
        "ok": required("ok", admission.verdict.get("ok"), kinds=bool),
        "stop": required("stop", admission.verdict.get("stop"), kinds=str),
        "agent_stop": required("agent_stop", admission.verdict.get("agent_stop"), kinds=str),
        "session_stop": required("session_stop", session.get("session_stop"), kinds=str),
        # Not re-checked here: admission already refused an unreadable ending,
        # and None is what the online path itself carries for a loop that ran
        # out its declared rounds -- so this passes through what the loop
        # recorded rather than inventing a string for it.
        "loop": {"stopped": admission.loop_stopped,
                 "rounds_run": admission.rounds_run},
    }
    attempts = session.get("completed_attempts")
    if isinstance(attempts, int) and not isinstance(attempts, bool):
        # Not required: the online report carries it only on the paths that
        # could count, and the gate's own history is what this path counts by.
        report["completed_attempts"] = attempts
    return report



# ------------------------------------------------------------- the entry point

@dataclass(frozen=True)
class PostHocFinalize:
    """What the narrow path inside a run needs from this one, and nothing more.

    Passed to ``run_config.run_from_config(..., finalize_only=...)``. It is this
    small on purpose: the orchestration should not import this module to know
    how to stage an overlay or rebuild a report, and this module should not know
    the order of the run's own steps.
    """

    admission: Admission
    overlay: Overlay

    @property
    def budget(self) -> PostHocBudget:
        return self.admission.budget

    def before_binding(self) -> Overlay:
        """Stage what may only appear once the overlay is an accepted run directory."""
        return stage(self.admission, self.overlay)

    def report(self) -> dict:
        return reconstructed_report(self.admission)


def finalize_after_the_fact(run_dir, *, budget: PostHocBudget, stamp: str | None = None,
                            adapter_registry=None, dry_run: bool = False) -> dict:
    """Perform the finalize one finished run configured and never got.

    Admits the run (read-only, refusing by name), prepares the overlay it will
    write into, and then hands the overlay to the online path as an ordinary
    run directory with ``finalize_only`` set -- so the selection, the final
    protocol, promotion and the result are produced by the same code a session
    that ended normally goes through, not by a second implementation of it.

    ``dry_run`` stops after admission and :func:`launch_check` and says what
    would happen: the labels it would write, the ending it reconstructed, the
    bounds it was given, and what the launch check covered and did not. It
    spends nothing and writes nothing in the run, not even an overlay.
    """
    from multivac_rsi.run_config import RunConfig, run_from_config
    admission = admit(run_dir, budget=budget)
    # Where the receipts would go, which is the overlay and never the run's
    # own `final_evaluation`: naming the run's path here would describe the
    # one thing this design promises not to do. The stamp is the overlay
    # directory's name and is taken at `prepare` time, so it is shown as a
    # placeholder unless the operator named it.
    overlay_root = admission.run_dir.joinpath(*OVERLAY_ROOT) / (stamp or "<stamp>")
    # Before the claim, in both modes: a launch that cannot start is refused
    # while the run still has no pointer, and a dry run that passes has loaded
    # and checked what the real one launches.
    checked = launch_check(admission, overlay_root)
    if dry_run:
        return {"launch_check": checked, "ok": None, "dry_run": True, "run_dir": str(admission.run_dir),
                "labels": list(admission.labels), "report": reconstructed_report(admission),
                "gate_attempts": admission.gate_attempts,
                "budget": {"evaluations": budget.evaluations, "wall_s": budget.wall_s,
                           "card_hours": budget.card_hours},
                "overlay": str(overlay_root),
                "would_write": [str(overlay_root / FINAL_RECEIPT_ROOT / label)
                                for label in admission.labels]}
    overlay = prepare(admission, stamp=stamp)
    try:
        report = run_from_config(RunConfig.load(overlay.launch), adapter_registry=adapter_registry,
                                 finalize_only=PostHocFinalize(admission, overlay))
        record(admission, overlay, report)
    except BaseException as error:
        _mark_failed(admission, overlay, error)
        raise
    return dict(report)



def finalize_stack_after_the_fact(run_dir, *, budget: PostHocBudget, stamp=None,
                                  adapter_registry=None, dry_run: bool = False) -> dict:
    """Finalize a layered run: its lower runs, which are where the attempts are.

    A layer stack is one recursive loop, and a post-hoc finalize follows that
    shape -- but not by pretending the two levels are the same run. The lower
    run holds the gate, the attempts and the candidates, so it is what gets
    finalized. The upper layer bills no attempt of its own: its
    ``heval/broker_state.json`` carries no history, so :func:`admit` refuses it
    ``gate_state_missing``, and that is right rather than something to relax.

    What the upper layer *would* report is a different question and not this
    one. Its ``task_finalization`` was a decision made when the lower run had
    not finished (an ``accepted: base`` recorded then, in the case that prompted
    this), and whether a lower
    run finalized afterwards should change the stack's conclusion is a matter
    of what the number means, not of code. So this returns the upper layer's
    refusal instead of raising it, and the stack's own conclusion stays as the
    run recorded it until somebody decides otherwise.

    One authorization, one run: if more than one lower run could be finalized
    this refuses rather than spending the same authorized bounds several times
    over.
    """
    run = Path(run_dir)
    children = children_of(run)
    admissible, refused = [], {}
    for child in children:
        try:
            admit(child, budget=budget)
            admissible.append(child)
        except PostHocRefused as refusal:
            refused[str(child)] = refusal.reason
    undecided = {path: reason for path, reason in refused.items()
                 if reason not in NOT_A_CANDIDATE}
    if undecided:
        first = sorted(undecided.items())[0]
        raise PostHocRefused(
            first[1],
            "lower run %s could not be judged (%s), so this stack is refused whole rather than "
            "spending the authorization on whichever lower runs remain" % first,
            runs=dict(sorted(undecided.items())))
    if len(admissible) > 1:
        raise PostHocRefused(
            "post_hoc_budget_not_authorized",
            "this stack has %d lower runs that could be finalized and one authorization; "
            "authorize each run separately" % len(admissible),
            runs=[str(child) for child in admissible])
    performed = {}
    for child in admissible:
        performed[str(child)] = finalize_after_the_fact(
            child, budget=budget, stamp=stamp, adapter_registry=adapter_registry,
            dry_run=dry_run)
    try:
        admit(run, budget=budget)
        upper = {"attempted": False, "refused": None,
                 "reason": "conclusion_is_a_decision",
                 "note": "the upper layer admits; its conclusion is still a decision, "
                         "so this did not perform it"}
    except PostHocRefused as refusal:
        upper = {"attempted": False, "refused": refusal.reason, "reason": refusal.reason,
                 "note": str(refusal)}
    return {"run_dir": str(run), "children": {str(child): str(child) in performed
                                              for child in children},
            "finalized": performed, "refused": refused, "upper_layer": upper}


__all__ = ["Admission", "FINAL_RECEIPT_ROOT", "GATE_STATE_PATH", "LAUNCH_FILE",
           "NOT_A_CANDIDATE", "PostHocFinalize", "children_of", "finalize_after_the_fact",
           "finalize_stack_after_the_fact",
           "OVERLAY_ROOT", "Overlay", "POINTER_PATH", "PROMOTION_PATH", "PROVENANCE_SCHEMA",
           "PostHocBudget", "PostHocRefused", "REFUSALS", "STAGED_INPUTS", "admit", "prepare",
           "receipt_labels", "reconstructed_report", "record", "stage", "REPORT_SOURCES",
           "STAGED_IF_PRESENT"]
