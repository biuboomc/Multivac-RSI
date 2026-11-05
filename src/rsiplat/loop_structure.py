"""The improvement loop, divided into positions that can be defined.

Three blocks form a cycle: **observe -> change -> experiment -> observe**. One
lap is what the platform calls a round today.

The middle block is **change**, not "improve", for two reasons: what it
produces is a *candidate*, and whether that is an improvement is not known
until the experiment (FlashRSI calls it a proposal, RSIHub calls it mutate,
neither presumes); and the whole cycle is already called the improvement loop,
so naming one block the same thing collides.

Two kinds of position can be defined:

* **fill** -- which operations compose the inside of a block;
* **connection** -- operations done *between* blocks. There are three:
  observe->change, change->experiment, and experiment->observe, which closes
  the cycle.

Six positions in total, and :data:`CYCLE_ORDER` is one lap through them.

Two properties matter more than the division
--------------------------------------------

**Freedom is the absence of operations.** A block with no fill runs the agent.
All three blocks empty and all three connections empty is exactly today's
behaviour -- :meth:`LoopStructure.empty`, whose :attr:`is_agent_driven` is
true and whose :meth:`steps` is empty, so nothing is scheduled and the agent
still decides when to call ``eval.submit_attempt``. This is why the platform
needs no "the agent decides the order" operation, and why agent-driven staying
first-class is something to *verify* rather than special-case.

**The structure is recursive.** A ``newloop`` is another whole three-block
cycle whose observation object is the lower loop's trajectory and results. So
layering is not a special mechanism, it is this same structure applied to
another kind of object, and three layers is two nestings
(:attr:`LoopStructure.depth`). That is why ``loop`` has to be a kind of
improvement object (``rsiplat.improvement_object.ObjectKind.LOOP``).

Who performs a position
-----------------------

:class:`Performer` is closed -- ``AGENT``, ``PLUGIN``, ``HUMAN``. Work done
outside the platform needs no fourth value, it needs ``HUMAN``: the platform
controls neither when such a step returns nor whether what it reports is true,
and its cost is real-world rather than GPU-seconds, which is what ``HUMAN``
already means. A measure the agent sets for itself is ``AGENT``.
``rsiplat.human_step`` executes the ``HUMAN`` case -- it opens the request,
waits to a configurable deadline, and records ``returned``, ``declined`` or
``unreturned`` -- and ``rsiplat.evidence_kind`` marks whatever comes back, so
an observation from outside can never be pooled with a sealed measure.

That is not a claim that the three values are **sufficient**. They are not: the
platform itself performing an evaluation has no name here, which is the same
gap the stage table below leaves at EXPERIMENT. What stands is narrower and is
what the ``HUMAN`` path rests on -- an operation performed outside the platform
is ``HUMAN`` and does not need a performer of its own.

What an input is checked against
--------------------------------

``inputs`` and ``outputs`` used to be stored, serialised and never looked at.
Nothing compared a declared input against what any earlier step produces, so a
loop whose analysis ran *before* the evidence it consumes was accepted in
silence: it completes, exits zero, and observes nothing. That is not a
hypothetical -- it is how three wrong entries in the stage table below went
unnoticed through a whole run.

:meth:`LoopStructure.unproduced_inputs` walks :data:`CYCLE_ORDER`, which is the
order a lap runs in, and names every input that no earlier step produces.
:meth:`LoopStructure.__post_init__` refuses such a structure. A name that is
genuinely in hand when the lap begins -- handed over from outside the loop, or
left behind by the previous lap, since this is a cycle -- is declared in
:attr:`LoopStructure.available`, which is the difference between "this comes
from before" and "nobody noticed".

Fine-grained and coarse-grained are both designed for
----------------------------------------------------

The six positions exist for an algorithm that wants to control each phase
separately. That is one legitimate shape and not the only one: FlashRSI's OPRO
does its baseline evaluation, its re-ranking selection and its 1600 probe
evaluations **inside one** ``evolve()``, so it genuinely does observe and does
experiment, as one unit of work, anchored at the change fill.

Before :attr:`Operation.covers` existed, a loop could not say that. Listing the
same operator at three positions would have meant three executions, not one
execution covering three, so the only thing OPRO's configuration could do was
leave observe and experiment empty -- and then "empty" meant two opposite
things in one representation: *nobody is here, so the agent acts freely*, and
*an algorithm is already doing this work from somewhere else, so nobody else
should*. Those demand opposite behaviour from a runner.

``covers`` fixes the cause rather than labelling the symptom, so no third state
is needed: a position is accounted for by some operation -- possibly one
anchored elsewhere -- or it is free, and :meth:`LoopStructure.coverage` derives
which from what the operations declare. :meth:`LoopStructure.free_positions`
and :meth:`LoopStructure.agent_drives` are then the per-position answer that
:attr:`LoopStructure.is_agent_driven`, one boolean for the whole loop, cannot
give.

What ``covers`` must **not** become is one ``run()`` per algorithm, which would
be indistinguishable from not adapting the algorithm at all. So it is a mapping
from each covered position to the **outputs that account for it**, every one of
which has to be in the operation's own ``outputs``, and a covered position that
names nothing is refused. Covering three positions in one call is allowed;
being unaccountable for all three is not. After a coarse-grained operation
runs, ``rsiplat.loop_runner`` can therefore say which positions it satisfied,
by which names, and under which step id -- which is what a version ledger
records as ``produced_by``.

Layering is the same thing one level up. A layer is an operation that covers a
whole cycle and whose inside is another cycle (``newloop``), which is why it
needs no mechanism of its own.

"stage" is not a primitive
--------------------------

It is one naming convention for positions, and :data:`RSIHUB_STAGE_POSITIONS`
is where RSIHub's nine land: select, analyze and rollout in the observe fill;
mutate in the change fill; novelty and validate on change->experiment; reflect,
gate and record on experiment->observe. So there is no choice to make about
whose granularity to build on, and no stage names to adopt.

Two things about that table are worth more than the table. **It was first
written by reading the stage names, and three entries were wrong** -- rollout
at EXPERIMENT (it runs the parent and produces the evidence ``analyze`` and
``mutate`` consume, so at EXPERIMENT it ran after the mutation it was supposed
to inform), validate at EXPERIMENT (it is one phase with ``novelty``, on the
uncommitted diff before any evaluation), and reflect at OBSERVE (it comes after
the certified score, so at OBSERVE it was attributed to the wrong round). A run
with the wrong table exited zero with empty feedback in every round. The
corrections are from that run, not from another reading.

**And they land in four of the six.** Two positions no stage name fills, for
two different reasons, and the difference matters:

* **EXPERIMENT**, the middle block, is :data:`FRAMEWORK_OWNED_POSITION`.
  Nothing an operator declares fills it, because what happens there is
  "evaluate the candidate" -- framework-owned in both RSIHub and FlashRSI and
  a stage name in neither; the harness runs it. That is the finding and not an
  untidiness: three blocks hold the whole operator vocabulary, and the middle
  block is not an operator position. :class:`Performer` has the matching hole.
* **observe->change** is simply unnamed. No stage in the nine is the hand-off
  from having observed to deciding what to change, and an unfilled position is
  not a hole in the structure -- freedom is the absence of operations, so a
  vocabulary that does not name that connection leaves it to the agent. This
  one was already unfilled before the three corrections, and the claim that
  the nine landed "without remainder" was wrong about it from the start.

The cost is re-anchoring
------------------------

Today the only boundary is the round, and three things hang off it:
``loop_operations.layer``'s ``schedule`` and ``stalled`` both test only
``int(view["round"])``; ``control/layer/history.json`` is shaped
``rounds[].score``; and the layer boundary is ``layer_boundary_held`` /
``layer_boundary_released``. :func:`widen_boundary_view` does the part that can
be done additively -- the view handed over at a boundary carries score history,
cost and the last verdict beside the four keys it always had, so both existing
activations keep reading ``round`` unchanged.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "rsiplat.loop_structure.v1"


class LoopStructureError(ValueError):
    """An operation or position the loop cannot hold."""


class Block(str, enum.Enum):
    """The three blocks. Fixed: there is no fourth and no renaming."""

    OBSERVE = "observe"
    CHANGE = "change"
    EXPERIMENT = "experiment"


class Position(str, enum.Enum):
    """A place an operation can be defined: a block's fill, or a connection."""

    OBSERVE = "observe"
    CHANGE = "change"
    EXPERIMENT = "experiment"
    OBSERVE_TO_CHANGE = "observe->change"
    CHANGE_TO_EXPERIMENT = "change->experiment"
    EXPERIMENT_TO_OBSERVE = "experiment->observe"

    @property
    def is_fill(self) -> bool:
        return "->" not in self.value

    @property
    def is_connection(self) -> bool:
        return not self.is_fill

    @property
    def block(self) -> Block | None:
        """The block this fills, or None for a connection."""
        return Block(self.value) if self.is_fill else None


#: The three fills, in cycle order.
FILLS: tuple[Position, ...] = (Position.OBSERVE, Position.CHANGE, Position.EXPERIMENT)

#: The three connections. The last one closes the cycle.
CONNECTIONS: tuple[Position, ...] = (Position.OBSERVE_TO_CHANGE,
                                     Position.CHANGE_TO_EXPERIMENT,
                                     Position.EXPERIMENT_TO_OBSERVE)

#: One lap: each block, then the connection that leaves it.
CYCLE_ORDER: tuple[Position, ...] = (Position.OBSERVE, Position.OBSERVE_TO_CHANGE,
                                     Position.CHANGE, Position.CHANGE_TO_EXPERIMENT,
                                     Position.EXPERIMENT, Position.EXPERIMENT_TO_OBSERVE)

#: RSIHub's nine stages, as positions. They fill four of the six: nothing an
#: operator declares fills EXPERIMENT, because evaluating the candidate is
#: framework-owned there and is a stage name in neither RSIHub nor FlashRSI,
#: and nothing names observe->change at all.
#: Three of these entries were wrong until a run showed the consequence -- see
#: the module docstring; do not re-derive them by reading the names.
RSIHUB_STAGE_POSITIONS: Mapping[str, Position] = {
    # rollout runs the parent and produces the evidence analyze and mutate
    # consume, so it sits before them and not after the mutation.
    "select": Position.OBSERVE,
    "rollout": Position.OBSERVE,
    "analyze": Position.OBSERVE,
    "mutate": Position.CHANGE,
    # validate is one phase with novelty, on the uncommitted diff, before any
    # evaluation has happened.
    "novelty": Position.CHANGE_TO_EXPERIMENT,
    "validate": Position.CHANGE_TO_EXPERIMENT,
    # reflect comes after the certified score, so it closes the lap it belongs
    # to rather than opening the next one.
    "reflect": Position.EXPERIMENT_TO_OBSERVE,
    "gate": Position.EXPERIMENT_TO_OBSERVE,
    "record": Position.EXPERIMENT_TO_OBSERVE,
}

#: The position no stage name fills. Named so that "the table covers five
#: positions" is a fact in the code and not a thing someone has to re-notice.
FRAMEWORK_OWNED_POSITION: Position = Position.EXPERIMENT

#: The name the framework-owned evaluation leaves behind at
#: :data:`FRAMEWORK_OWNED_POSITION`.  It is produced *inside* the lap, by the
#: step no operator declares, which is why
#: :meth:`LoopStructure.unproduced_inputs` has to know it: an operation that
#: reads the verdict -- RSIHub's ``reflect``, ``gate`` and ``record`` all do --
#: would otherwise have to declare it in :attr:`LoopStructure.available`, whose
#: meaning is "in hand when the lap begins".  It is not; it arrives mid-lap.
#: Saying so was the only way to express this before, and it made the structure
#: state something false about where the name came from.
FRAMEWORK_OWNED_OUTPUT: str = "gate"


class Performer(str, enum.Enum):
    """Who carries an operation out. Three values, and not extensible.

    ``HUMAN`` is a position whose fill is a person -- one of the capabilities
    the division is for, and expressible only because positions exist. It is
    executed by :func:`rsiplat.human_step.execute_human_step`.

    An operation performed **outside** the platform needs no fourth value. An
    experiment deployed for real is ``HUMAN``: the platform decides neither
    when it returns nor whether what comes back is true, and it is paid for in
    the world rather than in GPU-seconds. A measure the agent sets for itself
    is ``AGENT``. Neither is a new kind of performer, and neither could be
    added as one: the coercions in :meth:`Operation.__post_init__` and
    :meth:`Step.__post_init__` refuse an unknown string,
    :meth:`Operation.from_dict` refuses a configured one, and there is no
    ``rsiplat.performers`` entry-point group.

    **These three are not a complete account of who acts.** The platform
    itself, evaluating a candidate, has no value here -- a harness that runs
    the evaluation from the driver is neither the agent, nor a registered
    plugin, nor a person. That is the same hole
    :data:`FRAMEWORK_OWNED_POSITION` marks, seen from the performer side, and
    it is open. Closing it is not a prerequisite for the ``HUMAN`` path, which
    is why the two are recorded separately rather than together.
    """

    AGENT = "agent"
    PLUGIN = "plugin"
    HUMAN = "human"


class Placement(str, enum.Enum):
    """Where an operation runs. A property of the step, not of the run.

    ``PROCESS`` is **declarable and implemented nowhere**. A configuration that
    asks for it is stored, serialised and parsed, and then
    :meth:`rsiplat.loop_runner.LoopRunner.perform` **refuses it** when the lap
    reaches that step -- it does *not* run inline like everything else, which is
    what this docstring used to claim. Refusing is the correct behaviour, since
    accepting it would claim a capability that exists nowhere; the cost is only
    that the refusal lands at the step rather than at configuration load, which
    is recorded in ``docs/KNOWN_ISSUES.md``.

    The runner reaches the placement as ``operation.placement.value`` and
    compares it to the string, so the name ``Placement`` still appears in no
    other module under ``src/rsiplat/``. That is a fact about one import, not
    about whether anything reads this enum, and
    ``tests/test_loop_structure.py`` now asserts the refusal as well, because
    the name count on its own gave a false assurance.

    Recorded here rather than removed, because removing it would silently
    change what an existing configuration deserialises to; what it must not do
    is read as a capability.
    """

    INLINE = "inline"
    PROCESS = "process"


def _covers(raw: Any, name: Any) -> dict[str, tuple[str, ...]]:
    """Read a ``covers`` table off a configuration."""
    if not isinstance(raw, Mapping):
        raise LoopStructureError(
            f"operation {name!r} states covers as something other than an object "
            "of position -> the outputs that account for it")
    out: dict[str, tuple[str, ...]] = {}
    for position, names in raw.items():
        if isinstance(names, str) or not isinstance(names, (list, tuple)):
            raise LoopStructureError(
                f"operation {name!r} covers {position!r} with something other "
                "than a list of output names")
        out[str(position)] = tuple(str(x) for x in names)
    return out


@dataclass(frozen=True)
class Operation:
    """One operation at one position.

    ``inputs`` and ``outputs`` are declared so a single step can be re-run
    without re-running a whole lap, and -- since they were stored and never
    looked at -- they are now checked: see
    :meth:`LoopStructure.unproduced_inputs`. ``fanout`` is "do this step once
    for each of N candidates", which is how concurrent siblings are expressed
    -- again only sayable because there is a step to say it about.
    """

    name: str
    performer: Performer = Performer.PLUGIN
    plugin: str = ""
    newloop: "LoopStructure | None" = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    #: The positions this one operation covers, and the outputs that account
    #: for each. Empty means it covers the position it sits at and nothing
    #: else, which is the fine-grained case. A coarse-grained operation -- one
    #: that does several phases inside one unit of work -- names them here and
    #: still runs **once**: this is not "the same operator at three positions",
    #: which would be three executions. Every name has to be one of
    #: :attr:`outputs`, and a covered position that accounts for nothing is
    #: refused, because an operation that covers a position without being
    #: answerable for anything there is a ``run()`` with extra words.
    covers: Mapping["Position", tuple[str, ...]] = field(default_factory=dict)
    fanout: int = 1
    placement: Placement = Placement.INLINE
    declared_by: str = "platform"
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise LoopStructureError("an operation needs a name")
        object.__setattr__(self, "performer", Performer(self.performer))
        object.__setattr__(self, "placement", Placement(self.placement))
        object.__setattr__(self, "inputs", tuple(str(x) for x in self.inputs))
        object.__setattr__(self, "outputs", tuple(str(x) for x in self.outputs))
        object.__setattr__(self, "options", dict(self.options))
        covers: dict[Position, tuple[str, ...]] = {}
        for raw_position, names in dict(self.covers).items():
            try:
                position = Position(raw_position)
            except ValueError as exc:
                raise LoopStructureError(
                    f"operation {self.name!r} covers unknown position "
                    f"{raw_position!r}; the six are "
                    + ", ".join(p.value for p in CYCLE_ORDER)) from exc
            accounted = tuple(str(x) for x in names)
            if not accounted:
                raise LoopStructureError(
                    f"operation {self.name!r} covers {position.value} and accounts "
                    "for nothing there; name the outputs that position produces, "
                    "or do not claim it -- an unaccountable covered position is "
                    "indistinguishable from not dividing the loop at all")
            unknown = [name for name in accounted if name not in self.outputs]
            if unknown:
                raise LoopStructureError(
                    f"operation {self.name!r} covers {position.value} with "
                    + ", ".join(repr(name) for name in unknown)
                    + ", which it does not declare as an output; an operation is "
                      "accountable for a position only through what it produces")
            covers[position] = accounted
        object.__setattr__(self, "covers",
                           {p: covers[p] for p in CYCLE_ORDER if p in covers})
        if int(self.fanout) < 1:
            raise LoopStructureError(f"operation {self.name!r} fanout must be at least 1")
        if self.performer is Performer.PLUGIN:
            if bool(self.plugin.strip()) == (self.newloop is not None):
                raise LoopStructureError(
                    f"operation {self.name!r} names either a plugin or a newloop, "
                    "not both and not neither")
        elif self.plugin.strip() or self.newloop is not None:
            raise LoopStructureError(
                f"operation {self.name!r} is performed by the {self.performer.value} "
                "and so names no plugin and no newloop")

    @property
    def is_newloop(self) -> bool:
        return self.newloop is not None

    @property
    def by_a_person(self) -> bool:
        """True when a person performs it.

        A runner needs to know this before it starts the lap rather than when
        it arrives at the step: a position performed by a person does not
        return on the platform's clock, so the lap holding it waits until a
        result is deposited or a deadline passes.
        """
        return self.performer is Performer.HUMAN

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "performer": self.performer.value}
        if self.plugin:
            out["plugin"] = self.plugin
        if self.newloop is not None:
            out["newloop"] = self.newloop.to_dict()
        if self.inputs:
            out["inputs"] = list(self.inputs)
        if self.outputs:
            out["outputs"] = list(self.outputs)
        if self.covers:
            out["covers"] = {p.value: list(names) for p, names in self.covers.items()}
        if self.fanout != 1:
            out["fanout"] = int(self.fanout)
        if self.placement is not Placement.INLINE:
            out["placement"] = self.placement.value
        if self.declared_by != "platform":
            out["declared_by"] = self.declared_by
        if self.options:
            out["options"] = dict(self.options)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Operation":
        known = {"name", "performer", "plugin", "newloop", "inputs", "outputs",
                 "covers", "fanout", "placement", "declared_by", "options"}
        unknown = set(raw) - known
        if unknown:
            raise LoopStructureError("operation declares what nothing reads: "
                                     + ", ".join(sorted(unknown)))
        nested = raw.get("newloop")
        return cls(name=str(raw.get("name") or ""),
                   performer=Performer(str(raw.get("performer") or "plugin")),
                   plugin=str(raw.get("plugin") or ""),
                   newloop=LoopStructure.from_dict(nested) if nested else None,
                   inputs=tuple(raw.get("inputs") or ()),
                   outputs=tuple(raw.get("outputs") or ()),
                   covers=_covers(raw.get("covers") or {}, raw.get("name")),
                   fanout=int(raw.get("fanout") or 1),
                   placement=Placement(str(raw.get("placement") or "inline")),
                   declared_by=str(raw.get("declared_by") or "platform"),
                   options=dict(raw.get("options") or {}))


def agent_operation(name: str = "agent", **kwargs: Any) -> Operation:
    """An operation the agent performs. Rarely needed: leaving a position empty
    already runs the agent, and an empty position is the default."""
    return Operation(name=name, performer=Performer.AGENT, **kwargs)


def human_operation(name: str, **kwargs: Any) -> Operation:
    """A step a person does."""
    return Operation(name=name, performer=Performer.HUMAN, **kwargs)


def newloop_operation(name: str, structure: "LoopStructure", **kwargs: Any) -> Operation:
    """An operation that is another whole cycle. This is what layering is.

    A layer is not a mechanism beside the loop: it is one coarse-grained
    operation whose inside is another lap, so it is declared, resolved, called,
    checked and credited through exactly the contract every other operation
    uses. Give it ``covers`` to say which positions of *this* cycle it does the
    work of -- a layer that observes the loop below, reconfigures it and lets it
    run covers observe, change and experiment as one unit.
    """
    return Operation(name=name, newloop=structure, **kwargs)


def layer_operation(name: str, structure: "LoopStructure", *,
                    outputs: Sequence[str], covers: Sequence[Any] = FILLS,
                    **kwargs: Any) -> Operation:
    """A ``newloop`` that covers whole positions of the cycle it sits in.

    The common shape, named so that "a layer is an operation" is a thing the
    code says rather than a thing a configuration has to re-derive: one nested
    cycle, accountable for every position it covers through the same outputs it
    declares. ``covers`` defaults to the three fills, which is the whole of what
    an agent layer above a running loop does.
    """
    names = tuple(str(x) for x in outputs)
    return Operation(name=name, newloop=structure, outputs=names,
                     covers={Position(position): names for position in covers},
                     **kwargs)


@dataclass(frozen=True)
class Step:
    """One identifiable step: a position, an index, and the lap it is in.

    :attr:`id` renders in the form ``rsiplat.improvement_object`` records as
    ``produced_by``, which is what makes a version traceable to a step rather
    than only to a round.
    """

    round: int
    position: Position
    index: int = 0
    operation: str = ""
    performer: Performer = Performer.AGENT
    path: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", Position(self.position))
        object.__setattr__(self, "performer", Performer(self.performer))

    @property
    def id(self) -> str:
        head = f"{self.path}/" if self.path else ""
        return f"{head}round/{int(self.round)}/{self.position.value}/{int(self.index)}"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "round": int(self.round), "position": self.position.value,
                "index": int(self.index), "operation": self.operation,
                "performer": self.performer.value, "path": self.path}


@dataclass(frozen=True)
class LoopStructure:
    """Which operations sit at which of the six positions.

    An empty structure is today's behaviour: the agent runs, unprompted, and
    decides for itself when to evaluate.
    """

    operations: Mapping[Position, tuple[Operation, ...]] = field(default_factory=dict)
    available: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "available", tuple(str(x) for x in self.available))
        cleaned: dict[Position, tuple[Operation, ...]] = {}
        for raw_position, ops in dict(self.operations).items():
            position = Position(raw_position)
            rows = tuple(ops)
            names = [op.name for op in rows]
            if len(set(names)) != len(names):
                raise LoopStructureError(
                    f"two operations at {position.value} share a name")
            if rows:
                cleaned[position] = rows
        object.__setattr__(self, "operations",
                           {p: cleaned[p] for p in CYCLE_ORDER if p in cleaned})
        claimed: dict[Position, tuple[Position, Operation]] = {}
        for position, ops in self.operations.items():
            for op in ops:
                if not op.covers:
                    continue
                if position not in op.covers:
                    raise LoopStructureError(
                        f"operation {op.name!r} at {position.value} covers "
                        + ", ".join(p.value for p in op.covers)
                        + " and not the position it sits at; an operation that "
                          "covers anything accounts for its own position too, so "
                          "that what it is answerable for is read in one place")
                for covered in op.covers:
                    if covered is position:
                        continue
                    if covered in self.operations:
                        held = self.operations[covered]
                        raise LoopStructureError(
                            f"operation {op.name!r} at {position.value} covers "
                            f"{covered.value}, which {held[0].name!r} already "
                            "fills; one position is the work of one operation, "
                            "and two claims on it cannot both be executed once")
                    if covered in claimed:
                        other = claimed[covered][1]
                        raise LoopStructureError(
                            f"operations {other.name!r} and {op.name!r} both cover "
                            f"{covered.value}; it would be satisfied twice and "
                            "credited to whichever was read last")
                    claimed[covered] = (position, op)
        unproduced = self.unproduced_inputs()
        if unproduced:
            raise LoopStructureError(
                "these steps consume what no earlier step produces: "
                + "; ".join(
                    f"{row['operation']!r} at {row['position']} wants "
                    f"{row['input']!r}, " + (
                        f"produced at {row['produced_at']} -- later in the same lap, "
                        "so the first lap has nothing for it"
                        if row["produced_at"] else "which nothing here produces")
                    for row in unproduced)
                + ". A name that is in hand when a lap begins -- handed over from "
                  "outside the loop, or left by the previous lap -- belongs in "
                  "`available`; a loop that consumes evidence it has not gathered "
                  "yet runs clean and observes nothing")

    # ---- the empty case, which is today
    @classmethod
    def empty(cls) -> "LoopStructure":
        return cls()

    @property
    def is_agent_driven(self) -> bool:
        """True when no position has an operation, at any depth.

        Freedom is the absence of operations, so this is the whole statement of
        "the agent still drives": nothing is scheduled in its place.
        """
        return not self.operations

    def agent_drives(self, position: Position | str) -> bool:
        """True when this one position is the agent's.

        The per-position form of :attr:`is_agent_driven`, which is one boolean
        for the whole loop and true only when nothing at all is scheduled. A
        position is the agent's when no operation is accountable for it --
        neither one anchored there nor a coarse-grained one anchored elsewhere.
        """
        return Position(position) not in self.coverage()

    def coverage(self) -> dict[Position, dict[str, Any]]:
        """Which positions are accounted for, by what, and through which names.

        One row per accounted position: the operation answerable for it, the
        position that operation sits at, and the outputs it accounts for there.
        A position whose own operations declare no ``covers`` is accounted for
        by them through everything they produce, so the fine-grained case needs
        no extra declaration; a coarse-grained operation's covered positions
        carry the names it named for each.

        This is the whole answer to what "empty" means. A position absent from
        this mapping is free and the agent acts there; a position present is
        somebody's, and a runner must not also run the agent for it.
        """
        out: dict[Position, dict[str, Any]] = {}
        for position, ops in self.operations.items():
            own: list[str] = []
            for op in ops:
                own.extend(op.covers.get(position, op.outputs))
            out[position] = {"operations": tuple(op.name for op in ops),
                             "anchor": position, "outputs": tuple(own),
                             "coarse": any(len(op.covers) > 1 for op in ops)}
        for position, ops in self.operations.items():
            for op in ops:
                for covered, names in op.covers.items():
                    if covered is position:
                        continue
                    out[covered] = {"operations": (op.name,), "anchor": position,
                                    "outputs": tuple(names), "coarse": True}
        return {p: out[p] for p in CYCLE_ORDER if p in out}

    def covered_positions(self) -> tuple[Position, ...]:
        """The positions an operation anchored somewhere else is answerable for."""
        rows = self.coverage()
        return tuple(p for p in CYCLE_ORDER
                     if p in rows and rows[p]["anchor"] is not p)

    def coarse_operations(self) -> tuple[tuple[Position, Operation], ...]:
        """The operations that cover more than the position they sit at."""
        return tuple((position, op) for position, ops in self.operations.items()
                     for op in ops if len(op.covers) > 1)

    def at(self, position: Position | str) -> tuple[Operation, ...]:
        return self.operations.get(Position(position), ())

    def filled(self) -> tuple[Position, ...]:
        return tuple(self.operations)

    def free_positions(self) -> tuple[Position, ...]:
        """The positions no operation is accountable for: where the agent acts.

        :attr:`is_agent_driven` is one boolean for the whole loop and is true
        only when nothing at all is scheduled, so it cannot answer the question
        a partly scheduled loop raises -- an algorithm that fills two of the six
        leaves four, and which four is the whole of what the agent is still free
        to decide.

        A position a coarse-grained operation covers is **not** free, even
        though no operation sits in it: the work there is already being done,
        and running the agent as well would do it twice. That distinction is
        what :meth:`coverage` exists to make, and it is why "empty" needed no
        new name.
        """
        return tuple(p for p in CYCLE_ORDER if p not in self.coverage())

    # ---- what a step consumes
    def unproduced_inputs(self) -> tuple[dict[str, Any], ...]:
        """Inputs that no earlier step in the lap produces and nothing hands over.

        Walked in :data:`CYCLE_ORDER`, because that is the order a lap runs in,
        so "earlier" means an earlier position or a lower index at the same one.
        ``produced_at`` is where the name *is* produced when it is produced
        somewhere, which separates the two mistakes: a name nothing produces,
        and a name produced too late to be read.
        """
        producer: dict[str, str] = {
            FRAMEWORK_OWNED_OUTPUT: f"{FRAMEWORK_OWNED_POSITION.value}/framework"}
        for position in CYCLE_ORDER:
            for index, op in enumerate(self.at(position)):
                for name in op.outputs:
                    producer.setdefault(name, f"{position.value}/{index}")
        in_hand = set(self.available)
        out: list[dict[str, Any]] = []
        for position in CYCLE_ORDER:
            for index, op in enumerate(self.at(position)):
                for name in op.inputs:
                    if name not in in_hand:
                        out.append({"position": position.value, "index": index,
                                    "operation": op.name, "input": name,
                                    "produced_at": producer.get(name)})
                in_hand.update(op.outputs)
            if position is FRAMEWORK_OWNED_POSITION:
                # The step no operator declares still produces a name, and it
                # is in hand for everything after this position -- which is
                # what the lap actually does. Before this, an operation that
                # read the verdict had to call it "available", meaning in hand
                # when the lap began.
                in_hand.add(FRAMEWORK_OWNED_OUTPUT)
        return tuple(out)

    def with_operations(self, position: Position | str,
                        operations: Iterable[Operation]) -> "LoopStructure":
        merged = dict(self.operations)
        rows = tuple(operations)
        if rows:
            merged[Position(position)] = rows
        else:
            merged.pop(Position(position), None)
        return LoopStructure(operations=merged, available=self.available,
                             note=self.note)

    # ---- recursion
    def newloops(self) -> tuple[tuple[Position, Operation], ...]:
        return tuple((position, op) for position, ops in self.operations.items()
                     for op in ops if op.is_newloop)

    @property
    def depth(self) -> int:
        """How many cycles are stacked here. Three layers is two nestings."""
        nested = [op.newloop.depth for _, op in self.newloops() if op.newloop is not None]
        return 1 + (max(nested) if nested else 0)

    # ---- the positions the platform does not drive
    def human_operations(self) -> tuple[tuple[Position, Operation], ...]:
        """The positions a person performs, at this level only.

        Same shape as :meth:`newloops`, and for the same reason: the caller
        needs the position as well as the operation, because what a step is
        waiting for depends on where in the cycle it sits.
        """
        return tuple((position, op) for position, ops in self.operations.items()
                     for op in ops if op.by_a_person)

    @property
    def waits_on_a_person(self) -> bool:
        """True when some position, at any depth, is performed by a person.

        Recursive where :meth:`human_operations` is not, because a nested cycle
        that waits on a person makes every cycle above it wait as well -- which
        is the one fact a runner has to have before it commits a lease.
        """
        if self.human_operations():
            return True
        return any(op.newloop.waits_on_a_person
                   for _, op in self.newloops() if op.newloop is not None)

    # ---- steps
    def steps(self, round_: int, *, path: str = "") -> tuple[Step, ...]:
        """The steps of one lap, in cycle order.

        An empty position contributes no step: there is nothing to name, and
        the agent is doing it. So an empty structure yields no steps at all,
        which is the verification that dividing the loop did not replace the
        agent with a fixed sequence.
        """
        out: list[Step] = []
        for position in CYCLE_ORDER:
            for index, op in enumerate(self.at(position)):
                out.append(Step(round=int(round_), position=position, index=index,
                                operation=op.name, performer=op.performer, path=path))
        return tuple(out)

    def step_ids(self, round_: int, *, path: str = "") -> tuple[str, ...]:
        return tuple(step.id for step in self.steps(round_, path=path))

    def operation_at(self, position: Position | str, index: int) -> Operation:
        rows = self.at(position)
        if not 0 <= int(index) < len(rows):
            raise LoopStructureError(
                f"no operation at {Position(position).value} index {index}")
        return rows[int(index)]

    # ---- serialisation
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema_version": SCHEMA_VERSION,
                               "positions": {p.value: [op.to_dict() for op in ops]
                                             for p, ops in self.operations.items()}}
        if self.available:
            out["available"] = list(self.available)
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LoopStructure":
        if not isinstance(raw, Mapping):
            raise LoopStructureError("a loop structure is a JSON object")
        unknown = set(raw) - {"schema_version", "positions", "available", "note"}
        if unknown:
            raise LoopStructureError("loop structure declares what nothing reads: "
                                     + ", ".join(sorted(unknown)))
        version = raw.get("schema_version")
        if version is not None and str(version) != SCHEMA_VERSION:
            raise LoopStructureError(f"unsupported loop schema_version: {version!r}")
        positions = raw.get("positions") or {}
        if not isinstance(positions, Mapping):
            raise LoopStructureError("loop structure positions must be an object")
        built: dict[Position, tuple[Operation, ...]] = {}
        for name, ops in positions.items():
            try:
                position = Position(str(name))
            except ValueError as exc:
                raise LoopStructureError(
                    f"unknown loop position {name!r}; the six are "
                    + ", ".join(p.value for p in CYCLE_ORDER)) from exc
            if not isinstance(ops, (list, tuple)):
                raise LoopStructureError(f"position {position.value} holds a list")
            built[position] = tuple(Operation.from_dict(op) for op in ops)
        return cls(operations=built, available=tuple(raw.get("available") or ()),
                   note=str(raw.get("note") or ""))


def stage_position(stage: str) -> Position:
    """The position one of RSIHub's nine stage names lands in."""
    try:
        return RSIHUB_STAGE_POSITIONS[str(stage).strip().lower()]
    except KeyError as exc:
        raise LoopStructureError(
            f"{stage!r} is not one of the nine stages; a stage is a naming "
            "convention for a position, so name the position instead") from exc


def from_stages(stages: Mapping[str, Operation | Sequence[Operation]], *,
                available: Sequence[str] = ()) -> LoopStructure:
    """Build a structure from stage-named operations, e.g. an RSIHub recipe.

    The point is that this is a *translation* and not a second mechanism: the
    recipe's nine slots are four positions wearing other names, and two
    positions no stage name fills.

    Operations at one position keep the order they are given in, because a
    recipe that names ``rollout`` and ``analyze`` in the same fill is saying
    which comes first, and :meth:`LoopStructure.unproduced_inputs` reads that
    order.
    """
    built: dict[Position, list[Operation]] = {}
    for stage, ops in stages.items():
        position = stage_position(stage)
        rows = [ops] if isinstance(ops, Operation) else list(ops)
        built.setdefault(position, []).extend(rows)
    return LoopStructure(operations={p: tuple(v) for p, v in built.items()},
                         available=tuple(available))


def parse_declared_loop(raw: Mapping[str, Any]) -> LoopStructure:
    """A loop as a configuration writes it: by position, or by stage name.

    ``positions`` is the structure's own serialisation. ``stages`` is the
    translation :func:`from_stages` performs, kept here so that the only way to
    use the stage vocabulary is still that one function. Naming both is
    refused: they would place the same operation twice, and which placement won
    would depend on the order this function read them in.
    """
    if not isinstance(raw, Mapping):
        raise LoopStructureError("a loop structure is a JSON object")
    if "stages" not in raw:
        return LoopStructure.from_dict(raw)
    if "positions" in raw:
        raise LoopStructureError(
            "a loop names its operations by position or by stage, not both")
    unknown = set(raw) - {"schema_version", "stages", "available", "note"}
    if unknown:
        raise LoopStructureError("loop structure declares what nothing reads: "
                                 + ", ".join(sorted(unknown)))
    version = raw.get("schema_version")
    if version is not None and str(version) != SCHEMA_VERSION:
        raise LoopStructureError(f"unsupported loop schema_version: {version!r}")
    stages = raw.get("stages") or {}
    if not isinstance(stages, Mapping):
        raise LoopStructureError("loop structure stages must be an object")
    built: dict[str, tuple[Operation, ...]] = {}
    for name, ops in stages.items():
        if not isinstance(ops, (list, tuple)):
            raise LoopStructureError(f"stage {name!r} holds a list")
        built[str(name)] = tuple(Operation.from_dict(op) for op in ops)
    translated = from_stages(built, available=tuple(raw.get("available") or ()))
    return LoopStructure(operations=translated.operations,
                         available=translated.available,
                         note=str(raw.get("note") or ""))


# --------------------------------------------------------- the boundary view
#: The keys the boundary view has always carried. Both built-in activations
#: read only from this set, so widening is additive by construction.
LEGACY_VIEW_KEYS: tuple[str, ...] = ("layer", "round", "rounds", "activations",
                                     "last_activation_round")


def widen_boundary_view(view: Mapping[str, Any], *, cost: Mapping[str, Any] | None = None,
                        last_verdict: Any = None,
                        step: str | None = None) -> dict[str, Any]:
    """Add score history, cost and the last verdict to a boundary view.

    Purely additive: every key the view already had is passed through
    untouched, so ``ScheduleActivation`` and ``StalledActivation`` -- which read
    ``round``, ``rounds`` and ``last_activation_round`` -- keep working. The
    view was too narrow to decide anything but "how many rounds have passed".
    """
    out = dict(view)
    rows = list(out.get("rounds") or ())
    scores = [float(row["score"]) for row in rows
              if isinstance(row, Mapping) and isinstance(row.get("score"), (int, float))
              and not isinstance(row.get("score"), bool)]
    out["score_history"] = scores
    out["last_score"] = scores[-1] if scores else None
    out["best_score"] = max(scores) if scores else None
    out["cost"] = dict(cost) if cost else {}
    if last_verdict is None and rows and isinstance(rows[-1], Mapping):
        last_verdict = rows[-1].get("verdict")
    out["last_verdict"] = last_verdict
    out["step"] = step
    return out


__all__ = [
    "Block",
    "CONNECTIONS",
    "CYCLE_ORDER",
    "FILLS",
    "FRAMEWORK_OWNED_OUTPUT",
    "FRAMEWORK_OWNED_POSITION",
    "LEGACY_VIEW_KEYS",
    "LoopStructure",
    "LoopStructureError",
    "Operation",
    "Performer",
    "Placement",
    "Position",
    "RSIHUB_STAGE_POSITIONS",
    "SCHEMA_VERSION",
    "Step",
    "agent_operation",
    "from_stages",
    "human_operation",
    "layer_operation",
    "newloop_operation",
    "parse_declared_loop",
    "stage_position",
    "widen_boundary_view",
]
