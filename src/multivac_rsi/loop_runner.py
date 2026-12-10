"""Execute a :class:`~multivac_rsi.loop_structure.LoopStructure`: one lap, step by step.

``LoopStructure`` has said which operations sit at which of the six positions
for as long as it has existed, and nothing executed it. ``steps()`` was reached
only from ``step_ids()`` in its own module, which had no caller either, so a
configured loop was stored, serialised, validated and then ignored: the
positions were a description of a run rather than the run.

What was missing was not a loop over ``CYCLE_ORDER``. It was the **contract**:
nothing said what a loop-operation plugin is called with or what it must
return. There was no ABC, no result type, no file contract and no entry-point
group, so the one harness that did walk the positions
(``examples/algorithm_packages/run_algorithm.py``) had to invent all of it, and
wrote down what it invented in ``examples/algorithm_packages/PROTOCOL.md``.

This module makes that contract the platform's. It is deliberately the same
contract, key for key, because the harness's version was already executing real
algorithms against real operators: changing the key names would have been a
second invention rather than the adoption of the first. What it adds is
everything that made it a contract rather than a convention:

* :data:`OPERATION_GROUP` -- the entry-point group an operation is resolved in,
  declared in ``pyproject.toml``, so a selection no longer has to use the
  ``package:`` form only because the group it would name does not exist.
* :class:`OperationCall` -- what an operation receives, with the platform's own
  keys reserved (:data:`RESERVED_CALL_KEYS`) and the run's handles beside them.
* :class:`OperationOutcome` -- what one step produced, and whether it ran.
* :class:`LoopRunner` -- walks ``steps()``, which walks ``CYCLE_ORDER``.

Declared inputs are the part that was not a convention at all
---------------------------------------------------------------

``Operation.inputs`` and ``Operation.outputs`` were stored and never passed.
The harness handed every operator the whole accumulated bag of everything any
earlier step had returned, so an operation that declared ``inputs``
got its evidence by coincidence -- it was there because something had put it
there, under a name nothing checked. That is how a run whose ``analyze`` was
scheduled *before* the ``rollout`` it reads completed cleanly, exit 0, with an
empty observation in every round: the bag simply had no ``rollout`` key yet and
``.get()`` returned a default.

:meth:`LoopRunner.lap` hands over exactly the declared inputs, by name, and
raises :class:`LoopRunError` when one is not there. So the two halves meet:
:meth:`LoopStructure.unproduced_inputs` refuses such a loop before it runs, and
if one is built another way the runner stops at the step instead of observing
nothing. Only an operation's **declared** outputs enter the lap's pool, which
is what makes the static check and the runtime hand-over agree about what a
step produces.

The cycle really does close
---------------------------

``lap`` takes ``carried`` -- the names in hand when the lap begins, which is
what :attr:`LoopStructure.available` declares -- and returns the pool it ends
with, so the caller feeds one lap's end into the next lap's beginning. That is
``experiment->observe`` doing its job: the connection that closes the cycle is
not a special case in the runner, it is the last position in ``CYCLE_ORDER``.

A ``newloop`` operation is executed by running its own structure as a lap whose
``path`` is the outer step's id, so nesting is recursion in the runner exactly
as it is recursion in the declaration, and a nested step's id reads
``round/1/change/0/round/1/observe/0``.

A coarse-grained operation runs once and is credited per position
-----------------------------------------------------------------

An operation may cover several positions (:attr:`Operation.covers`), which is
how an algorithm that does observing, changing and experimenting inside one
unit of work says so. It is executed **once** -- covering is not "the same
operator at three positions", which would be three calls -- and
:class:`PositionCredit` records, per covered position, that position's own step
id and the output names the operation declared itself answerable for there. So
the thing a coarse-grained operation must not cost is not paid: a version
ledger can still say which position produced a change and on what evidence,
even though the platform cannot see inside the call. An operation that covers a
position without being accountable for anything there is refused when the
structure is built, not here.

What this runner still does not do
----------------------------------

* ``fanout`` above 1 is **refused** rather than quietly run once. ``Step.id``
  has no coordinate for the *n*-th sibling of a fanned-out operation, so eight
  siblings would record the same ``produced_by`` and be indistinguishable in
  the ledger. Refusing says so; running once said nothing.
* A step is run in this process unless it is a ``newloop`` declared
  ``placement: process``. That cycle is walked by another process, and the
  runner executes it only through a :class:`ProcessCycle` the host registered
  under the operation's name in the ``process_cycles`` service; without one the
  step is refused rather than walked inline.
* ``EXPERIMENT`` is :data:`~multivac_rsi.loop_structure.FRAMEWORK_OWNED_POSITION`.
  Evaluating the candidate is not an operator position in either framework this
  was built against, so the runner does not invent an operation for it; a host
  that evaluates between two positions does it in ``after_step``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping

from multivac_rsi.loop_operations import REGISTERED_OPERATIONS
from multivac_rsi.loop_structure import (
    CYCLE_ORDER,
    LoopStructure,
    Operation,
    Performer,
    Position,
    Step,
)

SCHEMA_VERSION = "multivac_rsi.loop_runner.v1"

#: The entry-point group a loop operation is resolved in. Declared in
#: ``pyproject.toml`` so that an installed distribution can offer operations the
#: way it already offers backends, task setups and evaluations. Until it
#: existed, every selection had to use ``plugin_reference``'s ``package:`` form,
#: because an entry point in a group nobody declares cannot be found.
OPERATION_GROUP = "multivac_rsi.loop_operations"

#: The keys the platform itself puts in the mapping an operation is called with.
#: A run's own handles go in beside them and may not take these names: a service
#: called ``inputs`` would shadow the hand-over that gap three is about.
RESERVED_CALL_KEYS: tuple[str, ...] = ("step", "position", "round", "options",
                                       "inputs", "run_dir")


class LoopRunError(RuntimeError):
    """A step the loop cannot execute as declared."""


#: The service a host registers its :class:`ProcessCycle` objects under, by
#: the name of the ``placement: process`` newloop each one executes.
PROCESS_CYCLES = "process_cycles"


class ProcessCycle:
    """A ``newloop`` whose cycle another operating-system process walks.

    The runner cannot walk it: its positions are being walked elsewhere, by
    another run. What this run does with that cycle is three things, and they
    are the hooks:

    * :meth:`start` -- bring the other process into being (spawn it, or adopt
      one that already runs) before the first lap; what it hands back is what
      the outer structure's ``available`` declares.
    * :meth:`lap` -- this lap's step: hand the cycle what the earlier steps
      decided and let it run its next round. Called with the step's call
      mapping, and returns the operation's declared outputs, exactly like a
      plugin.
    * :meth:`finish` -- the other process has ended; called with its record.
    """

    def start(self, adopt: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        """Spawn the other process, or with ``adopt`` (a child reference its
        owner handed out) drive one that already runs, without starting it."""
        raise NotImplementedError

    def lap(self, call: Mapping[str, Any]) -> Mapping[str, Any]:
        raise NotImplementedError

    def finish(self, record: Mapping[str, Any]) -> None:
        raise NotImplementedError


class _BaseParentLedger:
    """Proxy wrapping ``VersionLedger`` during ``fanout > 1`` so concurrent
    siblings default their first ``parent`` per object to the pre-fanout version
    while subsequent commits in the same branch chain onto that branch's prior version."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._base_parents: dict[str, str] = {}
        self._local = threading.local()
        versions_fn = getattr(inner, "versions", None)
        if callable(versions_fn):
            for ver in versions_fn():
                self._base_parents[ver.object_id] = ver.version_id

    def reset_branch(self) -> None:
        self._local.seen_objects = {}

    def _seen_objects(self) -> dict[str, str]:
        seen = getattr(self._local, "seen_objects", None)
        if seen is None:
            seen = {}
            self._local.seen_objects = seen
        return seen

    def add(self, declaration, manifest, *, produced_by: str, author: str = "",
            note: str = "", parent: str | None = None, reverts: str | None = None):
        seen = self._seen_objects()
        if parent is None:
            parent = seen.get(declaration.object_id, self._base_parents.get(declaration.object_id))
        version = self._inner.add(
            declaration, manifest, produced_by=produced_by, author=author,
            note=note, parent=parent, reverts=reverts)
        seen[declaration.object_id] = version.version_id
        return version

    def commit_boundary(self, declaration, root, *, produced_by: str,
                        author: str = "", note: str = "",
                        missing_ok: bool = False, parent: str | None = None,
                        reverts: str | None = None):
        seen = self._seen_objects()
        if parent is None:
            parent = seen.get(declaration.object_id, self._base_parents.get(declaration.object_id))
        version = self._inner.commit_boundary(
            declaration, root, produced_by=produced_by, author=author,
            note=note, missing_ok=missing_ok, parent=parent, reverts=reverts)
        seen[declaration.object_id] = version.version_id
        return version

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class StopLap(Exception):
    """Raised by a host, or by an operation, to end this lap now.

    Not an error: a guardrail that refuses a candidate before it is evaluated
    has settled the lap, and running the remaining positions would spend a
    budget on something already discarded. The lap is returned with the steps
    that did run and :attr:`LapOutcome.stopped` naming the reason, so a stopped
    lap is recorded rather than lost -- which is what distinguishes it from a
    raised :class:`LoopRunError`.
    """

    def __init__(self, reason: str = "") -> None:
        super().__init__(str(reason) or "the lap was stopped")
        self.reason = str(reason) or "the lap was stopped"


class CandidateRefused(StopLap):
    """This lap's candidate was not submitted, and the loop goes on.

    A :class:`StopLap` ends the lap *and* the round loop, because a loop that
    cannot evaluate has nothing left to spend a budget on. Refusing one
    candidate is a smaller fact: the operations ran, they produced something
    the framework declined to bill, and the next lap produces a different
    candidate. ``ac001-val-gepa-20261105a`` is why this distinction exists --
    a Pareto search answers a rejected child by trying another parent, so
    ending its run on the first rejection would have left it with no gate
    attempt at all.
    """


#: An exception may say that the lap it ends is recoverable: that it refuses the
#: inputs *this operation* was given -- its options, its target, the size of the
#: batch it offered -- and not the run's ability to go on. :meth:`LoopRunner.lap`
#: reads this attribute off the exception and ends the lap the way a
#: :class:`CandidateRefused` does, leaving the round loop to roll the structure
#: back and hand the refusal to whoever wrote the operation.
#:
#: It is an attribute rather than a base class because the same exception class
#: covers both kinds of refusal: ``PartEditRefused`` says both "set options.file
#: to one of design.py, run.sh" -- which the next lap can satisfy -- and "this
#: run declared no improvement object", which no lap can. The recoverable half
#: is a property of the raise site, so the raise site is what marks it. It is
#: also what lets a module below this one (``eval_broker``) mark its own refusal
#: without importing the runner.
#:
#: Measured, not supposed: ``acc12g-1124a`` 22:47:04Z, ``acc13h-1124a``
#: 22:53:32Z and ``acc14o-1124a`` 23:52:54Z each ended with one of the thirty
#: submissions they were given, on a refusal whose own text named the fix.
LAP_RECOVERABLE = "lap_recoverable"


def recoverable_refusal(error: BaseException) -> bool:
    """Whether ``error`` says the lap it ends is recoverable (see
    :data:`LAP_RECOVERABLE`)."""
    return bool(getattr(error, LAP_RECOVERABLE, False))


def selection_name(selection: str) -> str:
    """The name half of a plugin selection.

    ``"gate_hillclimb = package:library:absorb.hillclimb"`` resolves to an entry
    called ``gate_hillclimb``, and that is the key the resolved operations are
    held under, so the runner and :func:`resolve_operations` split the string
    through this one function rather than each in its own way.
    """
    text = str(selection)
    return text.partition("=")[0].strip() if "=" in text else text.strip()


def declared_selections(structure: LoopStructure) -> tuple[str, ...]:
    """Every plugin selection the structure names, at this level and below.

    Nested included, because a ``newloop``'s operations have to resolve before
    the outer lap commits anything: a run must not discover at its third
    position that the cycle nested under it names an operator nobody installed.
    Two positions may legitimately name the same operator, and ``resolve``
    refuses a group that selects one name twice, so each name appears once.
    """
    seen: dict[str, str] = {}
    for position in CYCLE_ORDER:
        for operation in structure.at(position):
            if operation.newloop is not None:
                for selection in declared_selections(operation.newloop):
                    seen.setdefault(selection_name(selection), selection)
            elif operation.performer is Performer.PLUGIN:
                seen.setdefault(selection_name(operation.plugin), operation.plugin)
    return tuple(seen.values())


def registered_forms(selections, group: str = OPERATION_GROUP) -> tuple[str, ...]:
    """Bare names the platform registers, spelled where their code is.

    A source snapshot has no distribution metadata, so a bare ``prompt_edit``
    would find no entry point there. A bare name that no installed
    distribution declares and :data:`multivac_rsi.loop_operations.REGISTERED_OPERATIONS`
    does is resolved as ``name = module:attr`` from that table; every other
    selection is passed through unchanged.
    """
    selections = tuple(selections)
    if group != OPERATION_GROUP:
        return selections
    from multivac_rsi.loop_operations import REGISTERED_OPERATIONS
    from multivac_rsi.plugin_reference import installed

    found = None
    out = []
    for selection in selections:
        text = str(selection)
        name = text.strip()
        if "=" not in text and name in REGISTERED_OPERATIONS:
            if found is None:
                found = {entry.name for entry in installed(group)}
            if name not in found:
                text = f"{name} = {REGISTERED_OPERATIONS[name]}"
        out.append(text)
    return tuple(out)


def resolve_operations(structure: LoopStructure, *, package_root: Path | str | None = None,
                       group: str = OPERATION_GROUP,
                       extra_operations: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve and load every operation the structure names.

    Resolved through :mod:`multivac_rsi.plugin_reference`, so a configuration may say
    where the code is -- an installed entry point in :data:`OPERATION_GROUP`, an
    importable attribute, or a file or directory the task package carries. A
    missing or ambiguous selection fails here, before any operator is imported
    and before a run has spent anything.
    """
    from multivac_rsi.plugin_reference import resolve

    extra = dict(extra_operations or {})
    if extra:
        from multivac_rsi.loop_operations import registered_operations
        reg_ops = registered_operations(group)
        for key in extra:
            if not isinstance(key, str) or not key.strip():
                raise LoopRunError(f"bridged operation key {key!r} must be a non-empty string")
            if "=" in key:
                raise LoopRunError(f"bridged operation key {key!r} must not contain =")
            if key in reg_ops or key.strip() in reg_ops:
                raise LoopRunError(
                    f"bridged operation {key!r} cannot shadow registered built-in operation"
                )
    loaded: dict[str, Any] = {}
    remaining: list[str] = []
    for selection in declared_selections(structure):
        name = selection_name(selection)
        if "=" not in selection and name in extra:
            operator = extra[name]
            if not callable(operator):
                raise LoopRunError(
                    f"bridged operation {name!r} is not callable; a loop "
                    "operation is one callable taking one mapping")
            loaded[name] = operator
        else:
            remaining.append(selection)
    selections = registered_forms(remaining, group)
    if not selections:
        return loaded
    entries = resolve(group, selections, package_root=package_root)
    for entry in entries:
        operator = entry.load()
        if not callable(operator):
            raise LoopRunError(
                f"{group}:{entry.name} loads but is not callable; a loop "
                "operation is one callable taking one mapping")
        loaded[entry.name] = operator
    return loaded


def resolve_one(selection: str, *, package_root: Path | str | None = None,
                group: str = OPERATION_GROUP) -> Any:
    """Resolve and load one operation that sits at no position.

    The loop's declared selection is the case: it is one operation, but not at
    one of the six positions, so :func:`declared_selections` does not see it. It
    is resolved and checked here the same way and at the same time -- before any
    operator is imported and before the run has spent anything.
    """
    from multivac_rsi.plugin_reference import resolve

    for entry in resolve(group, registered_forms((selection,), group), package_root=package_root):
        operator = entry.load()
        if not callable(operator):
            raise LoopRunError(
                f"{group}:{entry.name} loads but is not callable; a loop "
                "operation is one callable taking one mapping")
        return operator
    raise LoopRunError(f"{selection!r} resolved to nothing in {group}")


@dataclass(frozen=True)
class OperationCall:
    """What one operation is called with: one mapping, and what is in it.

    The platform owns :data:`RESERVED_CALL_KEYS` and nothing else. Everything a
    particular run has to offer -- an objective, the evaluation levels, the
    version ledger, the split names, a way to stage a candidate -- is in
    ``services`` and is passed through untouched, because the platform cannot
    know what an algorithm needs and must not become a list of what it has seen
    so far.
    """

    step: Step
    operation: Operation
    inputs: Mapping[str, Any] = field(default_factory=dict)
    run_dir: Path | None = None
    services: Mapping[str, Any] = field(default_factory=dict)

    def to_mapping(self) -> dict[str, Any]:
        clash = sorted(set(self.services) & set(RESERVED_CALL_KEYS))
        if clash:
            raise LoopRunError(
                "run services may not take the platform's own call keys: "
                + ", ".join(clash))
        out = {"step": self.step.id,
               "position": self.step.position.value,
               "round": int(self.step.round),
               "options": dict(self.operation.options),
               "inputs": dict(self.inputs),
               "run_dir": self.run_dir,
               **dict(self.services)}
        if self.step.sibling is not None:
            out["branch"] = self.step.sibling
            out["fanout"] = int(self.operation.fanout)
        return out


@dataclass(frozen=True)
class PositionCredit:
    """One position an operation satisfied, and the names it is answerable for.

    A coarse-grained operation runs once; this says what that one run settled.
    ``step`` is the covered position's **own** step id, which is what an
    improvement object records as ``produced_by``, so "position X was satisfied
    by operation Y through name Z" survives into the ledger rather than being
    an inference someone has to make from the configuration.
    """

    step: Step
    position: Position
    operation: str
    outputs: tuple[str, ...]
    anchored_at: Position | None = None

    @property
    def coarse(self) -> bool:
        """True when the operation that satisfied this sits somewhere else."""
        return self.anchored_at is not None and self.anchored_at is not self.position

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step.id, "position": self.position.value,
                "operation": self.operation, "outputs": list(self.outputs),
                "anchored_at": (None if self.anchored_at is None
                                else self.anchored_at.value),
                "coarse": self.coarse}


#: How much of one operation's stated outputs a step row carries. A lap record
#: is read long after the run, by someone who has only it -- so it holds what
#: the operation *said*, not only which names it said it under. The cap exists
#: because an output may be a whole candidate's text; it is announced when it
#: bites, unlike the trajectory journal's silent eight-item cut on list fields,
#: which made a nine-operation lap read as an eight-operation one.
STATED_CHARS = 4000


def stated_outputs(outputs: Mapping[str, Any]) -> dict[str, Any]:
    """The declared outputs as values, JSON-able and capped.

    Only the **declared** ones, never ``produced``: an operation's undeclared
    half is not part of what the loop promised anybody, and the pool already
    excludes it. Anything that will not serialise is reported by its type
    rather than dropped, so a reader can tell "this was a handle" from "this
    operation said nothing".

    Why this exists: a step row used to record ``outputs`` as a sorted list of
    names. When the question was whether ``mutate``'s retry had fired -- an
    operation's own statement about its own work -- the record could not answer
    it, and it had to be inferred from the monitor's refusal and from a digest
    being absent from a receipt. An operation's statements are the evidence a
    research record is for.
    """
    out: dict[str, Any] = {}
    for name, value in dict(outputs).items():
        try:
            rendered = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            out[str(name)] = {"unserialisable": type(value).__name__}
            continue
        if len(rendered) > STATED_CHARS:
            out[str(name)] = {"truncated_chars": len(rendered),
                              "head": rendered[:STATED_CHARS]}
        else:
            out[str(name)] = json.loads(rendered)
    return out


@dataclass(frozen=True)
class OperationOutcome:
    """One step, and what came back from it.

    ``outputs`` is the declared ones, which is what the next step may read.
    ``produced`` is everything the operation returned, which is what a host
    reacts to -- a candidate to stage, a verdict to record -- without the
    undeclared half leaking into the lap's pool.
    """

    step: Step
    operation: str
    position: Position
    performer: Performer
    outputs: Mapping[str, Any] = field(default_factory=dict)
    produced: Mapping[str, Any] = field(default_factory=dict)
    inputs: tuple[str, ...] = ()
    #: The positions this one execution settled. One row for the position the
    #: operation sits at, plus one for each further position it covers.
    satisfied: tuple["PositionCredit", ...] = ()
    seconds: float = 0.0
    performed: bool = True
    note: str = ""
    nested: tuple["OperationOutcome", ...] = ()
    outside: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "step": self.step.id,
                "operation": self.operation, "position": self.position.value,
                "performer": self.performer.value,
                "outputs": sorted(self.outputs), "inputs": list(self.inputs),
                "stated": stated_outputs(self.outputs),
                "satisfied": [row.to_dict() for row in self.satisfied],
                "seconds": round(float(self.seconds), 3),
                "performed": bool(self.performed), "note": self.note,
                "nested": [row.to_dict() for row in self.nested]}


@dataclass(frozen=True)
class LapOutcome:
    """One lap: its steps, and the names in hand when it ended.

    ``carried`` is what the next lap begins with, which is the whole of why
    ``experiment->observe`` is a position and not an epilogue.
    """

    round: int
    path: str
    steps: tuple[OperationOutcome, ...]
    carried: Mapping[str, Any] = field(default_factory=dict)
    #: Why the lap ended before its last position, or empty when it did not.
    stopped: str = ""
    #: True when :attr:`stopped` was a :class:`CandidateRefused`, so the round
    #: loop may run another lap instead of ending the run.
    refused: bool = False
    #: The class name of the exception by which an operation refused the inputs
    #: it was given, or empty when this lap did not end that way. The refusal's
    #: own text is in :attr:`stopped`, where a refused candidate's reason also
    #: is; this says which kind of refusal produced it, which is what tells the
    #: round loop to roll the structure back rather than to try another
    #: candidate on the same one.
    refusal_kind: str = ""

    @property
    def performed(self) -> tuple[OperationOutcome, ...]:
        return tuple(row for row in self.steps if row.performed)

    def satisfied(self) -> tuple[PositionCredit, ...]:
        """Every position this lap settled, in cycle order.

        A coarse-grained operation contributes one row per position it covers,
        so this is longer than :attr:`steps` exactly when the loop holds one.
        """
        rows = [credit for row in self.steps for credit in row.satisfied]
        return tuple(sorted(rows, key=lambda credit: CYCLE_ORDER.index(credit.position)))

    def free_positions(self) -> tuple[Position, ...]:
        """The positions this lap settled nothing at.

        An observation about one lap, not a reading of the declaration: a
        position the structure declared somebody's lands here too when the step
        stopped, refused or was not performed. It used to add "the agent's, if
        anyone's", which it cannot know -- who a position belongs to is
        :meth:`multivac_rsi.loop_structure.LoopStructure.agent_drives` and
        :meth:`multivac_rsi.loop_structure.LoopStructure.free_positions`, and the
        two answers differ exactly when a lap did not do what was declared.
        """
        settled = {credit.position for credit in self.satisfied()}
        return tuple(p for p in CYCLE_ORDER if p not in settled)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "round": int(self.round),
                "path": self.path, "carried": sorted(self.carried),
                "stopped": self.stopped, "refused": bool(self.refused),
                "refusal_kind": self.refusal_kind,
                "satisfied": [row.to_dict() for row in self.satisfied()],
                "free_positions": [p.value for p in self.free_positions()],
                "steps": [row.to_dict() for row in self.steps]}


class LoopRunner:
    """Walk a structure's steps and execute the operation at each one.

    One instance per structure. ``services`` and ``run_dir`` are the run's, not
    the step's, so they are given once here rather than per call.

    ``before_step`` is called with the step and operation about to run, which is
    how a host knows the step id a version produced inside that call should
    record -- an operation that stages a candidate of its own cannot be asked
    to pass the step back out.

    ``after_step`` is called with every :class:`OperationOutcome` as it is
    produced and may return a mapping of further names to add to the lap's pool.
    That is where a host puts the work no operator position owns -- the
    framework-owned evaluation at ``EXPERIMENT`` above all -- without the runner
    having to know what evaluating means.
    """

    def __init__(self, structure: LoopStructure, *,
                 package_root: Path | str | None = None,
                 run_dir: Path | str | None = None,
                 services: Mapping[str, Any] | None = None,
                 operations: Mapping[str, Any] | None = None,
                 extra_operations: Mapping[str, Any] | None = None,
                 group: str = OPERATION_GROUP,
                 before_step: Callable[[Step, Operation], None] | None = None,
                 after_step: Callable[[OperationOutcome], Mapping[str, Any] | None] | None = None,
                 outside_desk: Any = None,
                 outside_options: Mapping[str, Any] | None = None,
                 session: Any = None) -> None:
        self.structure = structure
        self.package_root = None if package_root is None else Path(package_root)
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.services = dict(services or {})
        self.group = group
        self.before_step = before_step
        self.after_step = after_step
        self.outside_desk = outside_desk
        self.outside_options = dict(outside_options or {})
        #: The run's live Agent session (``multivac_rsi.loop_session``), when the
        #: loop runs beside it: an Agent step is then handed to the session
        #: instead of to the desk. ``None`` is every runner before mixed mode.
        self.session = session
        self.extra_operations = dict(extra_operations or {})
        self.operations = ({**self.extra_operations, **dict(operations)} if operations is not None
                           else resolve_operations(structure,
                                                   package_root=self.package_root,
                                                   group=group,
                                                   extra_operations=self.extra_operations))

    # ---------------------------------------------------------------- one lap
    def lap(self, round_: int, *, path: str = "",
            carried: Mapping[str, Any] | None = None) -> LapOutcome:
        """Execute one lap of the cycle, in :data:`CYCLE_ORDER`.

        An empty structure yields no steps and so does nothing at all -- the
        agent-driven case is not a branch here, it is the absence of work.
        """
        pool: MutableMapping[str, Any] = dict(carried or {})
        rows: list[OperationOutcome] = []
        stopped = ""
        refused = False
        refusal_kind = ""
        for step in self.structure.steps(int(round_), path=path):
            operation = self.structure.operation_at(step.position, step.index)
            fanout = int(operation.fanout)
            try:
                outcomes = self.perform_branches(step, operation, pool)
            except StopLap as stop:
                stopped = stop.reason
                refused = isinstance(stop, CandidateRefused)
                break
            except Exception as error:
                # An operation that refuses the inputs it was given settles this
                # lap and nothing more: the round loop can roll the structure
                # back and hand the refusal to its author. Anything else is
                # still the run's end, and is re-raised untouched.
                if not recoverable_refusal(error):
                    raise
                stopped = str(error) or type(error).__name__
                refused = True
                refusal_kind = type(error).__name__
                break
            rows.extend(outcomes)
            if fanout == 1:
                pool.update(outcomes[0].outputs)
            else:
                for out_name in operation.outputs:
                    if all(out_name in outcome.outputs for outcome in outcomes):
                        pool[out_name] = [outcome.outputs[out_name] for outcome in outcomes]
            if self.after_step is None:
                continue
            try:
                if fanout == 1:
                    added = self.after_step(outcomes[0])
                    if added:
                        pool.update(dict(added))
                else:
                    added_list = [self.after_step(outcome) for outcome in outcomes]
                    keys = list(dict.fromkeys(
                        key for row in added_list if row for key in row
                    ))
                    for key in keys:
                        vals = [row[key] for row in added_list if row and key in row]
                        pool[key] = vals
            except StopLap as stop:
                stopped = stop.reason
                refused = isinstance(stop, CandidateRefused)
                break
            except Exception as error:
                if not recoverable_refusal(error):
                    raise
                stopped = str(error) or type(error).__name__
                refused = True
                refusal_kind = type(error).__name__
                break
        return LapOutcome(round=int(round_), path=path, steps=tuple(rows),
                          carried=dict(pool), stopped=stopped, refused=refused,
                          refusal_kind=refusal_kind)

    def laps(self, rounds: int, *, path: str = "",
             carried: Mapping[str, Any] | None = None) -> tuple[LapOutcome, ...]:
        """``rounds`` laps, each beginning with what the last one ended holding."""
        out: list[LapOutcome] = []
        pool = dict(carried or {})
        for index in range(1, int(rounds) + 1):
            lap = self.lap(index, path=path, carried=pool)
            pool = dict(lap.carried)
            out.append(lap)
        return tuple(out)

    def stop(self, reason: str) -> None:
        """Shorthand for ``raise StopLap(reason)`` from inside ``after_step``."""
        raise StopLap(reason)

    # --------------------------------------------------------------- one step
    def _validate_fanout(self, step: Step, operation: Operation) -> None:
        if int(operation.fanout) == 1:
            return
        if operation.performer is not Performer.PLUGIN:
            raise LoopRunError(
                f"{step.id} ({operation.name!r}) asks for fanout "
                f"{int(operation.fanout)} with performer {operation.performer.value}; "
                "fanout > 1 is supported only for plugin/declared/inline-newloop operations"
            )
        if operation.placement.value != "inline":
            cycles = self.services.get(PROCESS_CYCLES) or {}
            factory = self.services.get("process_cycle_factory")
            entry = cycles.get(operation.name)
            has_branch_multiplex = callable(factory) or callable(entry) or any(
                k.startswith(f"{operation.name}:") for k in cycles
            )
            if not has_branch_multiplex:
                raise LoopRunError(
                    f"{step.id} ({operation.name!r}) asks for fanout "
                    f"{int(operation.fanout)} with placement {operation.placement.value}; "
                    "fanout > 1 is not supported on placement=process operations"
                )

    def perform_branches(self, step: Step, operation: Operation,
                         pool: Mapping[str, Any]) -> tuple[OperationOutcome, ...]:
        fanout = int(operation.fanout)
        if fanout == 1:
            if self.before_step is not None:
                self.before_step(step, operation)
            return (self.perform(step, operation, pool),)
        self._validate_fanout(step, operation)
        inputs = self.hand_over(step, operation, pool)
        services = dict(self.services)
        ledger_proxy: _BaseParentLedger | None = None
        if "ledger" in services and services["ledger"] is not None:
            ledger_proxy = _BaseParentLedger(services["ledger"])
            services["ledger"] = ledger_proxy
            services.setdefault("base_versions", dict(ledger_proxy._base_parents))
        siblings = [
            Step(round=step.round, position=step.position, index=step.index,
                 operation=step.operation, performer=step.performer,
                 path=step.path, sibling=k)
            for k in range(fanout)
        ]
        if self.before_step is not None:
            for sibling_step in siblings:
                self.before_step(sibling_step, operation)

        pool = services.get("concurrency_pool")
        cancel_tree = services.get("cancel_tree")

        def run_branch(sibling_step: Step) -> OperationOutcome:
            if ledger_proxy is not None:
                ledger_proxy.reset_branch()
            if pool is not None and callable(getattr(pool, "slot", None)):
                cancel_ev = getattr(cancel_tree, "event", None)
                with pool.slot(cancel_event=cancel_ev):
                    return self._perform_single(sibling_step, operation, dict(inputs), services=services)
            return self._perform_single(sibling_step, operation, dict(inputs), services=services)

        outcomes: list[OperationOutcome | None] = [None] * fanout
        errors: list[BaseException | None] = [None] * fanout
        with ThreadPoolExecutor(max_workers=fanout) as executor:
            futures = [executor.submit(run_branch, sibling_step) for sibling_step in siblings]
            for k, fut in enumerate(futures):
                try:
                    outcomes[k] = fut.result()
                except BaseException as exc:  # noqa: BLE001 - drain all futures before raising
                    errors[k] = exc
        for err in errors:
            if err is not None:
                raise err
        return tuple(out for out in outcomes if out is not None)

    def _perform_single(self, step: Step, operation: Operation,
                        inputs: Mapping[str, Any],
                        *, services: Mapping[str, Any] | None = None) -> OperationOutcome:
        call_services = self.services if services is None else services
        cycle = None
        if operation.placement.value != "inline":
            cycles = call_services.get(PROCESS_CYCLES) or {}
            branch_key = f"{step.path}/b{step.sibling}" if step.path else f"b{step.sibling}"
            cycle = cycles.get(f"{operation.name}:{branch_key}")
            if cycle is None:
                candidate = cycles.get(operation.name)
                if callable(candidate):
                    cycle = candidate(step, operation, branch_key)
                else:
                    cycle = candidate
            if cycle is None and callable(call_services.get("process_cycle_factory")):
                cycle = call_services["process_cycle_factory"](step, operation, branch_key)
            if operation.newloop is None or cycle is None:
                raise LoopRunError(
                    f"{step.id} ({operation.name!r}) asks to run "
                    f"{operation.placement.value}, and this run registered no process cycle "
                    f"under that name in {PROCESS_CYCLES!r}; only inline runs without one, and "
                    "walking another process's cycle here would execute its lap in the wrong "
                    "process")
        started = time.monotonic()
        if cycle is not None:
            returned = cycle.lap(OperationCall(step=step, operation=operation, inputs=inputs,
                                               run_dir=self.run_dir,
                                               services=call_services).to_mapping())
            return self.finish(step, operation, inputs, returned, started)
        if operation.newloop is not None:
            return self.perform_newloop(step, operation, inputs, started, services=call_services)
        if operation.performer is Performer.AGENT and self.session is not None:
            return self.perform_in_session(step, operation, inputs, started)
        if operation.performer is not Performer.PLUGIN:
            return self.perform_outside(step, operation, inputs, started)
        name = selection_name(operation.plugin)
        try:
            operator = self.operations[name]
        except KeyError:
            raise LoopRunError(
                f"{step.id} ({operation.name!r}) selects {operation.plugin!r}, "
                f"which was not resolved in {self.group}") from None
        returned = operator(OperationCall(step=step, operation=operation,
                                          inputs=inputs, run_dir=self.run_dir,
                                          services=call_services).to_mapping())
        return self.finish(step, operation, inputs, returned, started)

    def perform(self, step: Step, operation: Operation,
                pool: Mapping[str, Any]) -> OperationOutcome:
        self._validate_fanout(step, operation)
        if int(operation.fanout) != 1:
            raise LoopRunError(
                f"{step.id} ({operation.name!r}) asks for fanout {int(operation.fanout)}; "
                "call lap() or perform_branches() to execute fanned-out branches"
            )
        inputs = self.hand_over(step, operation, pool)
        return self._perform_single(step, operation, inputs)

    def hand_over(self, step: Step, operation: Operation,
                  pool: Mapping[str, Any]) -> dict[str, Any]:
        """Exactly the inputs this operation declared, by name.

        Not the accumulated bag of everything produced so far: an operation that
        reads a name it did not declare is reading something the loop never
        promised it, and an operation that declared a name nobody produced must
        stop rather than fall back to a default and observe nothing.
        """
        missing = [name for name in operation.inputs if name not in pool]
        if missing:
            raise LoopRunError(
                f"{step.id} ({operation.name!r}) declares input(s) "
                + ", ".join(repr(name) for name in missing)
                + " and nothing in this lap has produced them. In hand here: "
                + (", ".join(repr(name) for name in sorted(pool)) or "nothing")
                + ". A name handed over from outside the loop, or left by the "
                  "previous lap, is declared in the structure's `available` and "
                  "passed to lap(carried=...); a step that consumes evidence it "
                  "has not been given would otherwise observe nothing")
        return {name: pool[name] for name in operation.inputs}

    def finish(self, step: Step, operation: Operation, inputs: Mapping[str, Any],
               returned: Any, started: float, **extra: Any) -> OperationOutcome:
        if not isinstance(returned, Mapping):
            raise LoopRunError(
                f"{step.id} ({operation.name!r}) returned "
                f"{type(returned).__name__}; a loop operation returns one "
                "mapping, whose keys include every name it declared as an output")
        missing = [name for name in operation.outputs if name not in returned]
        outside = extra.get("outside")
        if missing and outside is not None and not outside.outcome.carries_a_value:
            # A desk step that declined, or that nobody answered, has no number
            # to report, and ``perform_outside`` deliberately returns nothing
            # for it. Refusing the lap here would make every decline a crash,
            # which nothing noticed while no host passed a desk at all. The name
            # simply stays unproduced, so a later step that declares it as an
            # input is where this is refused -- by the rule above, which names
            # the step that actually needed it.
            missing = []
        if missing:
            raise LoopRunError(
                f"{step.id} ({operation.name!r}) declares output(s) "
                + ", ".join(repr(name) for name in missing)
                + " and returned " + (", ".join(repr(name) for name in sorted(returned))
                                      or "nothing")
                + "; a later step declaring one of them as an input would be "
                  "handed nothing")
        return OperationOutcome(
            step=step, operation=operation.name, position=step.position,
            performer=operation.performer,
            outputs={name: returned[name] for name in operation.outputs
                     if name in returned},
            produced=dict(returned), inputs=tuple(operation.inputs),
            satisfied=self.credits(step, operation),
            seconds=time.monotonic() - started, **extra)

    def credits(self, step: Step, operation: Operation) -> tuple[PositionCredit, ...]:
        """What this one execution settled, position by position.

        The position the operation sits at is always one row. A coarse-grained
        operation adds one row per further position it covers, each carrying
        that position's own step id -- index zero, because a covered position
        cannot also hold operations of its own -- so the credit is addressable
        the same way an executed step is.
        """
        covered = dict(operation.covers) or {step.position: tuple(operation.outputs)}
        rows: list[PositionCredit] = []
        for position, names in covered.items():
            at = (step if position is step.position
                  else Step(round=step.round, position=position, index=0,
                            operation=operation.name, performer=operation.performer,
                            path=step.path, sibling=step.sibling))
            rows.append(PositionCredit(step=at, position=position,
                                       operation=operation.name,
                                       outputs=tuple(names),
                                       anchored_at=step.position))
        return tuple(sorted(rows, key=lambda row: CYCLE_ORDER.index(row.position)))

    # ------------------------------------------------------------ recursion
    def perform_newloop(self, step: Step, operation: Operation,
                        inputs: Mapping[str, Any], started: float,
                        *, services: Mapping[str, Any] | None = None) -> OperationOutcome:
        """A ``newloop`` is another whole cycle, so it is another lap.

        Its ``path`` is this step's id, which is what makes a nested step
        identifiable rather than colliding with the outer one, and its outputs
        are the names its own steps produced -- so the outer operation's declared
        outputs are checked against the inner lap exactly as a plugin's are.
        """
        nested_services = dict(self.services if services is None else services)
        if step.sibling is not None:
            nested_services["branch"] = step.sibling
            nested_services["fanout"] = int(operation.fanout)
        nested = LoopRunner(operation.newloop, package_root=self.package_root,
                            run_dir=self.run_dir, services=nested_services,
                            operations=self.operations, group=self.group,
                            before_step=self.before_step, after_step=self.after_step,
                            outside_desk=self.outside_desk,
                            outside_options=self.outside_options,
                            session=self.session)
        lap = nested.lap(step.round, path=step.id, carried=inputs)
        if lap.stopped:
            # A nested cycle that stopped has not produced what the outer
            # operation declared, and the outer lap has no business continuing
            # as if it had.
            kind = CandidateRefused if lap.refused else StopLap
            raise kind(f"{step.id} ({operation.name!r}): {lap.stopped}")
        return self.finish(step, operation, inputs, dict(lap.carried), started,
                           nested=lap.steps)

    # ------------------------------------------- the performers that are not us
    def perform_in_session(self, step: Step, operation: Operation,
                           inputs: Mapping[str, Any], started: float) -> OperationOutcome:
        """An Agent step executed by the run's live Agent session (mixed mode).

        The session returns outputs the way a plugin does, so they are checked
        by :meth:`finish` against the declaration and enter the lap's pool. A
        step it did not return cannot hand a later step what it declared, so a
        declared-output step that came back empty refuses this lap's candidate
        (the next lap tries again), and one the session can no longer answer at
        all stops the loop.
        """
        answer = self.session.perform(step, operation, inputs)
        if not answer.performed:
            reason = f"{step.id} ({operation.name!r}) was not returned by the Agent session: {answer.note}"
            if answer.final:
                raise StopLap(reason)
            if operation.outputs:
                raise CandidateRefused(reason)
            return OperationOutcome(
                step=step, operation=operation.name, position=step.position,
                performer=operation.performer, inputs=tuple(operation.inputs),
                seconds=time.monotonic() - started, performed=False, note=answer.note)
        outcome = self.finish(step, operation, inputs, dict(answer.outputs), started)
        return replace(outcome, note=answer.note)

    def perform_outside(self, step: Step, operation: Operation,
                        inputs: Mapping[str, Any], started: float) -> OperationOutcome:
        """A position the platform does not drive: a person, or the Agent itself.

        With no desk this is recorded as not performed, which is honest: the
        runner reached the step and did nothing. With one, the step is opened
        where whoever performs it can reach it and waited for, through
        :mod:`multivac_rsi.human_step` -- the module that already executes this case
        and had no caller that found the step by walking the loop.

        **``outside_desk`` is wired on the host path.** ``aa992ca3`` made
        ``loop_host`` pass one, so an Agent-declared position is executed in a
        real run, answered by the loop's own driver -- these laps run before the
        run's Agent session exists, which is why ``loop.driver`` exists at all.
        This paragraph said the opposite for as long as the gap it described was
        already closed, and a brief written from it sent someone to re-wire what
        was wired; a docstring that records a gap has to be deleted with it.

        ``performed=False`` here now means what it says: no desk reached this
        runner. What that row means also changed earlier, and still holds:
        every unfilled position used to be "the agent's" by inference, so a
        not-performed row said neither that the Agent had been asked and no
        desk existed nor that nobody had ever declared the position at all. A
        step exists here only because a configuration declared the position,
        so the row says one thing and the note says which.
        """
        if self.outside_desk is None:
            whose = ("this position is the Agent's and no desk was passed to this runner"
                     if operation.performer is Performer.AGENT else
                     f"no desk for a {operation.performer.value} performer")
            return OperationOutcome(
                step=step, operation=operation.name, position=step.position,
                performer=operation.performer, inputs=tuple(operation.inputs),
                seconds=time.monotonic() - started, performed=False,
                note=f"{whose}; pass outside_desk= to execute it")
        from multivac_rsi.human_step import execute_outside_step

        result = execute_outside_step(operation, step, desk=self.outside_desk,
                                      **self.outside_options)
        if len(operation.outputs) > 1:
            raise LoopRunError(
                f"{step.id} ({operation.name!r}) declares "
                f"{len(operation.outputs)} outputs; an outside step reports one "
                "number, so it can fill at most one name")
        returned = ({operation.outputs[0]: result.value} if operation.outputs
                    and result.outcome.carries_a_value else {})
        outcome = self.finish(step, operation, inputs, returned, started,
                              outside=result)
        return replace(outcome, note=result.outcome.value,
                       performed=bool(result.outcome.carries_a_value))


__all__ = [
    "CandidateRefused",
    "LAP_RECOVERABLE",
    "recoverable_refusal",
    "LapOutcome",
    "LoopRunError",
    "LoopRunner",
    "OPERATION_GROUP",
    "OperationCall",
    "OperationOutcome",
    "PROCESS_CYCLES",
    "PositionCredit",
    "ProcessCycle",
    "RESERVED_CALL_KEYS",
    "SCHEMA_VERSION",
    "StopLap",
    "declared_selections",
    "resolve_one",
    "resolve_operations",
    "STATED_CHARS",
    "stated_outputs",
    "selection_name",
]
