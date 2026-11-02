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

Who performs a position, and why three performers are enough
------------------------------------------------------------

:class:`Performer` is closed -- ``AGENT``, ``PLUGIN``, ``HUMAN`` -- and work
done outside the platform needs no fourth value, it needs ``HUMAN``: the
platform controls neither when such a step returns nor whether what it reports
is true, and its cost is real-world rather than GPU-seconds, which is what
``HUMAN`` already means. A measure the agent sets for itself is ``AGENT``.
``rsiplat.human_step`` executes the ``HUMAN`` case -- it opens the request,
waits to a configurable deadline, and records ``returned``, ``declined`` or
``unreturned`` -- and ``rsiplat.evidence_kind`` marks whatever comes back, so
an observation from outside can never be pooled with a sealed measure.

"stage" is not a primitive
--------------------------

It is one naming convention for positions. RSIHub's nine stages land in the
six positions without remainder (:data:`RSIHUB_STAGE_POSITIONS`): select,
analyze and reflect in the observe fill; mutate in the change fill; novelty on
change->experiment; rollout and validate in the experiment fill; gate and
record on experiment->observe. So there is no choice to make about whose
granularity to build on, and no stage names to adopt.

The cost is re-anchoring
------------------------

Today the only boundary is the round, and three things hang off it:
``layers.BUILTIN_ACTIVATIONS``' ``schedule`` and ``stalled`` both test only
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

#: RSIHub's nine stages, as positions. Evidence that three blocks suffice, and
#: the reason not to adopt anyone's stage names as primitives.
RSIHUB_STAGE_POSITIONS: Mapping[str, Position] = {
    "select": Position.OBSERVE,
    "analyze": Position.OBSERVE,
    "reflect": Position.OBSERVE,
    "mutate": Position.CHANGE,
    "novelty": Position.CHANGE_TO_EXPERIMENT,
    "rollout": Position.EXPERIMENT,
    "validate": Position.EXPERIMENT,
    "gate": Position.EXPERIMENT_TO_OBSERVE,
    "record": Position.EXPERIMENT_TO_OBSERVE,
}


class Performer(str, enum.Enum):
    """Who carries an operation out. Three values, and the set is closed.

    ``HUMAN`` is a position whose fill is a person -- one of the capabilities
    the division is for, and expressible only because positions exist. It is
    executed by :func:`rsiplat.human_step.execute_human_step`.

    The set being closed is deliberate, and it is why an operation performed
    outside the platform needs no fourth value. An experiment deployed for real
    is ``HUMAN``: the platform decides neither when it returns nor whether what
    comes back is true, and it is paid for in the world rather than in
    GPU-seconds. A measure the agent sets for itself is ``AGENT``. Neither is a
    new kind of performer, and neither can be added as one: the coercions in
    :meth:`Operation.__post_init__` and :meth:`Step.__post_init__` refuse an
    unknown string, :meth:`Operation.from_dict` refuses a configured one, and
    there is no ``rsiplat.performers`` entry-point group.
    """

    AGENT = "agent"
    PLUGIN = "plugin"
    HUMAN = "human"


class Placement(str, enum.Enum):
    """Where an operation runs. A property of the step, not of the run."""

    INLINE = "inline"
    PROCESS = "process"


@dataclass(frozen=True)
class Operation:
    """One operation at one position.

    ``inputs`` and ``outputs`` are declared so a single step can be re-run
    without re-running a whole lap. ``fanout`` is "do this step once for each
    of N candidates", which is how concurrent siblings are expressed -- again
    only sayable because there is a step to say it about.
    """

    name: str
    performer: Performer = Performer.PLUGIN
    plugin: str = ""
    newloop: "LoopStructure | None" = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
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
                 "fanout", "placement", "declared_by", "options"}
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
    """An operation that is another whole cycle. This is what layering is."""
    return Operation(name=name, newloop=structure, **kwargs)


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
    note: str = ""

    def __post_init__(self) -> None:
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

    def at(self, position: Position | str) -> tuple[Operation, ...]:
        return self.operations.get(Position(position), ())

    def filled(self) -> tuple[Position, ...]:
        return tuple(self.operations)

    def with_operations(self, position: Position | str,
                        operations: Iterable[Operation]) -> "LoopStructure":
        merged = dict(self.operations)
        rows = tuple(operations)
        if rows:
            merged[Position(position)] = rows
        else:
            merged.pop(Position(position), None)
        return LoopStructure(operations=merged, note=self.note)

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
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LoopStructure":
        if not isinstance(raw, Mapping):
            raise LoopStructureError("a loop structure is a JSON object")
        unknown = set(raw) - {"schema_version", "positions", "note"}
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
        return cls(operations=built, note=str(raw.get("note") or ""))


def stage_position(stage: str) -> Position:
    """The position one of RSIHub's nine stage names lands in."""
    try:
        return RSIHUB_STAGE_POSITIONS[str(stage).strip().lower()]
    except KeyError as exc:
        raise LoopStructureError(
            f"{stage!r} is not one of the nine stages; a stage is a naming "
            "convention for a position, so name the position instead") from exc


def from_stages(stages: Mapping[str, Operation | Sequence[Operation]]) -> LoopStructure:
    """Build a structure from stage-named operations, e.g. an RSIHub recipe.

    The point is that this is a *translation* and not a second mechanism: the
    recipe's nine slots are six positions wearing other names.
    """
    built: dict[Position, list[Operation]] = {}
    for stage, ops in stages.items():
        position = stage_position(stage)
        rows = [ops] if isinstance(ops, Operation) else list(ops)
        built.setdefault(position, []).extend(rows)
    return LoopStructure(operations={p: tuple(v) for p, v in built.items()})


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
    "newloop_operation",
    "stage_position",
    "widen_boundary_view",
]
