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

**A configured loop declares all six positions.** ``positions`` is a *total*
declaration: :func:`parse_declared_loop` refuses a configuration that leaves
any of the six unaccounted for, and names the ones it left out. Each position
takes one of three forms --

* a **list of operations**, which is the original form and unchanged;
* ``{"performer": "agent"}``, which says the Agent performs this position;
* ``{"nobody": "<reason>"}``, which says deliberately no one, and records why.

``experiment`` is :data:`FRAMEWORK_OWNED_POSITION`, so its spellings are
``{"framework": "<reason>"}``, a list, or coverage by a coarse operation
anchored elsewhere -- see :meth:`LoopStructure.from_dict` for which spellings
each position accepts and why.

This replaces "freedom is the absence of operations", which was one name for
three different intents: *the algorithm genuinely names nothing here*, *this
position is the Agent's*, and *the configuration forgot it*. A position with
no operations could be any of the three, and nothing could tell them apart --
so :meth:`LoopStructure.free_positions` claimed the agent acted at every
unfilled position while :meth:`multivac_rsi.loop_runner.LoopRunner.perform_outside`
had no desk to act through, and the Agent in fact acted *after* the loop
finished, outside the structure entirely. Now freedom is **declared**:
``free_positions`` is the positions declared ``nobody`` and nothing else, and
:meth:`LoopStructure.agent_drives` answers from the declaration rather than
from an absence.

An **undeclared** structure is still today's behaviour, and that is not the
same thing as a partial declaration: :meth:`LoopStructure.empty`, which
declares nothing at all, has :attr:`is_agent_driven` true and an empty
:meth:`steps`, so nothing is scheduled and the agent still decides when to
call ``eval.submit_attempt``. That is why the platform needs no "the agent
decides the order" operation. What is now refused is a *configuration* that
declares some positions and says nothing about the rest.

**The structure is recursive.** A ``newloop`` is another whole three-block
cycle whose observation object is the lower loop's trajectory and results. So
layering is not a special mechanism, it is this same structure applied to
another kind of object, and three layers is two nestings
(:attr:`LoopStructure.depth`). That is why ``loop`` has to be a kind of
improvement object (``multivac_rsi.improvement_object.ObjectKind.LOOP``).

Who performs a position
-----------------------

:class:`Performer` is closed -- ``AGENT``, ``PLUGIN``, ``HUMAN``. Work done
outside the platform needs no fourth value, it needs ``HUMAN``: the platform
controls neither when such a step returns nor whether what it reports is true,
and its cost is real-world rather than GPU-seconds, which is what ``HUMAN``
already means. A measure the agent sets for itself is ``AGENT``.
``multivac_rsi.human_step`` executes the ``HUMAN`` case -- it opens the request,
waits to a configurable deadline, and records ``returned``, ``declined`` or
``unreturned`` -- and ``multivac_rsi.evidence_kind`` marks whatever comes back, so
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

``covers`` fixes the cause rather than labelling the symptom: a position is
accounted for by some operation -- possibly one anchored elsewhere -- and
:meth:`LoopStructure.coverage` derives which from what the operations declare,
so a coarse-grained operation's positions need no declaration of their own.
What ``covers`` could not say is the other half: that a position **no**
operation accounts for is the Agent's, or is deliberately empty, or was
overlooked. That is what the three declaration forms above say, and
:meth:`LoopStructure.free_positions` and :meth:`LoopStructure.agent_drives`
read them -- the per-position answer that
:attr:`LoopStructure.is_agent_driven`, one boolean for the whole loop, cannot
give.

What ``covers`` must **not** become is one ``run()`` per algorithm, which would
be indistinguishable from not adapting the algorithm at all. So it is a mapping
from each covered position to the **outputs that account for it**, every one of
which has to be in the operation's own ``outputs``, and a covered position that
names nothing is refused. Covering three positions in one call is allowed;
being unaccountable for all three is not. After a coarse-grained operation
runs, ``multivac_rsi.loop_runner`` can therefore say which positions it satisfied,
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
  from having observed to deciding what to change: RSIHub's ``analyze``
  produces the analysis and ``mutate`` consumes it directly, with no step
  between them. That is not a hole in the structure, but it is no longer
  allowed to pass in silence either -- a configuration using the stage
  vocabulary says what happens there in the position vocabulary, because the
  nine stage names have no word for it. This one was already unfilled before
  the three corrections, and the claim that the nine landed "without
  remainder" was wrong about it from the start.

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
from multivac_rsi import legacy_identifiers

SCHEMA_VERSION = "multivac_rsi.loop_structure.v1"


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
STANDARD_STAGE_POSITIONS: Mapping[str, Position] = {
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
    executed by :func:`multivac_rsi.human_step.execute_human_step`.

    An operation performed **outside** the platform needs no fourth value. An
    experiment deployed for real is ``HUMAN``: the platform decides neither
    when it returns nor whether what comes back is true, and it is paid for in
    the world rather than in GPU-seconds. A measure the agent sets for itself
    is ``AGENT``. Neither is a new kind of performer, and neither could be
    added as one: the coercions in :meth:`Operation.__post_init__` and
    :meth:`Step.__post_init__` refuse an unknown string,
    :meth:`Operation.from_dict` refuses a configured one, and there is no
    ``multivac_rsi.performers`` entry-point group.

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
    PLATFORM = "platform"


#: Historical and current performer strings accepted on read for platform-owned steps.
_PLATFORM_PERFORMER_VALUES = frozenset({Performer.PLATFORM.value, "framework"})


def is_platform_performer(value) -> bool:
    """Return True when ``value`` names the platform performer (current or legacy ``framework``)."""
    if isinstance(value, Performer):
        return value is Performer.PLATFORM
    return str(value or "").strip() in _PLATFORM_PERFORMER_VALUES


class Placement(str, enum.Enum):
    """Where an operation runs. A property of the step, not of the run.

    ``INLINE`` is a step run in this process. ``PROCESS`` is a ``newloop``
    whose cycle another operating-system process walks -- a layer's lower
    run is the case that exists -- and it is declarable **only on a newloop**:
    a plugin cannot be "another process" without a cycle for that process to
    walk, so one that asks is refused when the structure is built.

    The runner executes a process newloop through a
    :class:`multivac_rsi.loop_runner.ProcessCycle` the host registered under the
    operation's name (its ``start`` / ``lap`` / ``finish`` hooks), and still
    **refuses it** at the step when no host registered one, rather than walking
    the nested cycle here as if it were inline: that would execute another
    process's lap in this one.
    """

    INLINE = "inline"
    PROCESS = "process"


class Vacancy(str, enum.Enum):
    """Why a position holds no operation. Both values carry a reason.

    ``NOBODY`` is the declaration that the algorithm genuinely does nothing at
    this position -- not that the Agent will, and not that the configuration
    forgot. ``FRAMEWORK`` is the one position where the work is real and no
    operator declares it: :data:`FRAMEWORK_OWNED_POSITION`, where the harness
    evaluates the candidate and deposits :data:`FRAMEWORK_OWNED_OUTPUT`.

    This is not a fourth :class:`Performer`. ``NOBODY`` names no performer at
    all, and ``FRAMEWORK`` names the hole :class:`Performer` already records
    having: a harness running the evaluation from the driver is neither the
    agent, nor a registered plugin, nor a person. Closing that hole is not this
    enum's job -- it exists so a configuration can *state* which of the two
    silences it means, which is the thing an empty position could not say.
    """

    NOBODY = "nobody"
    FRAMEWORK = "framework"


@dataclass(frozen=True)
class Unoccupied:
    """A position declared to hold no operation, and the reason recorded.

    The reason is required and is not decoration: the whole point of making
    ``positions`` total is that "nothing here" stops being one word for three
    intents, and a ``nobody`` with no reason is back to being one word. It is
    read by a human looking at why an algorithm arm measured what it measured,
    so it says what the algorithm does instead -- not that the position is
    empty, which the declaration already says.
    """

    vacancy: Vacancy
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "vacancy", Vacancy(self.vacancy))
        object.__setattr__(self, "reason", str(self.reason))
        if not self.reason.strip():
            raise LoopStructureError(
                f"a position declared {self.vacancy.value!r} records why; an "
                "unexplained empty position is the omission this declaration "
                "replaces, spelled with more characters")

    def to_dict(self) -> dict[str, str]:
        return {self.vacancy.value: self.reason}


#: The one key the ``{"performer": ...}`` declaration form accepts, and the
#: only performer it accepts there. A position is handed to the Agent without
#: naming an operation because what the Agent does there is the Agent's to
#: decide; a position performed by a **person** is not sayable this way,
#: because a person has to be asked for something in particular -- that is the
#: list form with ``performer: "human"``, which carries a name and outputs
#: for :func:`multivac_rsi.human_step.execute_outside_step` to open a request with.
AGENT_DECLARATION: Mapping[str, str] = {"performer": Performer.AGENT.value}

#: The name of the operation an agent-declared position runs. One name, so a
#: ``produced_by`` recorded at such a step reads the same in every run, and the
#: step id already says which position and which lap it was.
AGENT_POSITION_OPERATION: str = "agent"


#: The non-list declaration forms, spelled as a configuration writes them, so
#: that every refusal can name all of them rather than only the one it rejected.
_DECLARATION_FORMS: tuple[str, ...] = (
    '{"performer": "agent"}',
    '{"nobody": "<reason>"}',
    '{"framework": "<reason>"}')


def read_position(name: Any) -> Position:
    """One of the six, by name, with the six listed when it is not."""
    try:
        return Position(str(name))
    except ValueError as exc:
        raise LoopStructureError(
            f"unknown loop position {name!r}; the six are "
            + ", ".join(p.value for p in CYCLE_ORDER)) from exc


def read_agent_declaration(position: Position, raw: Mapping[str, Any]) -> Position:
    """Read ``{"performer": "agent"}``, and refuse the near misses.

    ``plugin`` and ``human`` are both real performers and neither is sayable
    this way: a plugin is named by its selection and a person has to be asked
    for something in particular, so both carry a name, inputs and outputs and
    are therefore the list form. The Agent is the one performer that needs no
    operation, because what it does at the position is what it decides to do.
    """
    unknown = set(raw) - {"performer"}
    if unknown:
        raise LoopStructureError(
            f"position {position.value} declares a performer and also "
            + ", ".join(sorted(repr(key) for key in unknown))
            + f"; the form is {AGENT_DECLARATION!r} exactly, and a position with "
              "work to name is a list of operations")
    performer = str(raw.get("performer"))
    if performer != Performer.AGENT.value:
        raise LoopStructureError(
            f"position {position.value} is declared performed by {performer!r}; "
            f"only {Performer.AGENT.value!r} is a performer a position names "
            "without naming an operation. A plugin is named by its selection "
            "and a person has to be asked for something in particular, so both "
            "are a list of operations carrying a name, inputs and outputs")
    return position


def read_vacancy(position: Position, raw: Mapping[str, Any]) -> Unoccupied:
    """Read ``{"nobody": reason}`` or ``{"framework": reason}``."""
    keys = set(raw)
    if len(keys) != 1 or not keys <= {v.value for v in Vacancy}:
        raise LoopStructureError(
            f"position {position.value} is declared "
            + (", ".join(sorted(repr(key) for key in keys)) or "with nothing")
            + "; a position is a list of operations or exactly one of "
            + ", ".join(_DECLARATION_FORMS))
    key, = keys
    reason = raw[key]
    if not isinstance(reason, str):
        raise LoopStructureError(
            f"position {position.value} declares {key!r} as a "
            f"{type(reason).__name__}; the value is the reason, as a string -- "
            "what the algorithm does instead, which is the thing an empty "
            "position could not say")
    return Unoccupied(vacancy=Vacancy(key), reason=reason)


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


#: Upper bound on ``Operation.fanout`` to prevent runaway thread creation.
MAX_FANOUT = 32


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
        if isinstance(self.fanout, bool) or not isinstance(self.fanout, int):
            raise LoopStructureError(f"operation {self.name!r} fanout must be an integer")
        if self.fanout < 1 or self.fanout > MAX_FANOUT:
            raise LoopStructureError(
                f"operation {self.name!r} fanout must be between 1 and {MAX_FANOUT}, "
                f"got {self.fanout}"
            )
        if self.placement is Placement.PROCESS and self.newloop is None:
            raise LoopStructureError(
                f"operation {self.name!r} asks for placement process, which only a newloop "
                "can have: it says another process walks that cycle, and a plugin has none")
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
        performer = Performer(str(raw.get("performer") or "plugin"))
        if performer is Performer.PLATFORM:
            raise LoopStructureError(
                "performer 'platform' is reserved for platform-synthesized gate steps "
                "at 'experiment' and cannot be declared in positions operation lists"
            )
        return cls(name=str(raw.get("name") or ""),
                   performer=performer,
                   plugin=str(raw.get("plugin") or ""),
                   newloop=LoopStructure.from_dict(nested) if nested else None,
                   inputs=tuple(raw.get("inputs") or ()),
                   outputs=tuple(raw.get("outputs") or ()),
                   covers=_covers(raw.get("covers") or {}, raw.get("name")),
                   fanout=(1 if raw.get("fanout") is None else raw.get("fanout")),
                   placement=Placement(str(raw.get("placement") or "inline")),
                   declared_by=str(raw.get("declared_by") or "platform"),
                   options=dict(raw.get("options") or {}))


def agent_operation(name: str = AGENT_POSITION_OPERATION, **kwargs: Any) -> Operation:
    """An operation the Agent performs.

    Two things reach for this. A position declared ``{"performer": "agent"}``
    is this with no arguments -- :meth:`LoopStructure.at` synthesises it, and
    it names nothing and produces nothing because what the Agent does there is
    the Agent's to decide. A configuration that wants the Agent to do something
    **named** -- a measure it takes for itself, with declared outputs a later
    step consumes -- writes the list form with ``performer: "agent"``, which is
    this with arguments.

    What it is no longer for is "the agent acts here anyway": leaving a
    position out of a configuration is refused, and an empty position says
    nothing rather than saying the Agent.
    """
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

    :attr:`id` renders in the form ``multivac_rsi.improvement_object`` records as
    ``produced_by``, which is what makes a version traceable to a step rather
    than only to a round.
    """

    round: int
    position: Position
    index: int = 0
    operation: str = ""
    performer: Performer = Performer.AGENT
    path: str = ""
    sibling: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", Position(self.position))
        object.__setattr__(self, "performer", Performer(self.performer))
        if self.sibling is not None:
            if isinstance(self.sibling, bool) or not isinstance(self.sibling, int) or self.sibling < 0:
                raise LoopStructureError(
                    f"step sibling must be a non-negative integer, got {self.sibling!r}"
                )
            object.__setattr__(self, "sibling", int(self.sibling))

    @property
    def id(self) -> str:
        head = f"{self.path}/" if self.path else ""
        base = f"{head}round/{int(self.round)}/{self.position.value}/{int(self.index)}"
        if self.sibling is not None:
            return f"{base}/branch/{int(self.sibling)}"
        return base

    def to_dict(self) -> dict[str, Any]:
        out = {"id": self.id, "round": int(self.round), "position": self.position.value,
               "index": int(self.index), "operation": self.operation,
               "performer": self.performer.value, "path": self.path}
        if self.sibling is not None:
            out["sibling"] = int(self.sibling)
        return out


@dataclass(frozen=True)
class LoopStructure:
    """What each of the six positions is declared to be.

    Three of the forms are held in three fields, because they are three
    different kinds of thing and not three spellings of one: :attr:`operations`
    is who does the work, :attr:`agent_positions` is where the Agent does it,
    and :attr:`unoccupied` is where nobody does and why. A position accounted
    for by a coarse-grained operation anchored elsewhere appears in none of
    them -- :meth:`coverage` already says it is somebody's, so declaring it
    again would be the second claim :meth:`__post_init__` refuses.

    A structure that declares **nothing** is today's behaviour: the agent runs,
    unprompted, and decides for itself when to evaluate. A *configuration*,
    however, declares all six -- :func:`parse_declared_loop` is where that is
    required, not here, because :meth:`with_operations` and
    :meth:`LoopStructure.empty` build partial structures on purpose and a
    dataclass that refused them could not express the undivided loop.
    """

    operations: Mapping[Position, tuple[Operation, ...]] = field(default_factory=dict)
    available: tuple[str, ...] = ()
    note: str = ""
    #: The positions declared ``{"performer": "agent"}``. They carry no
    #: operation: what the Agent does there is the Agent's to decide, and
    #: naming an operation for it would be the "the agent decides the order"
    #: operation the structure exists not to need. They still produce a
    #: :class:`Step`, so a runner reaches them and records what happened.
    agent_positions: tuple[Position, ...] = ()
    #: The positions declared ``nobody`` or ``framework``, each with its reason.
    unoccupied: Mapping[Position, Unoccupied] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "available", tuple(str(x) for x in self.available))
        cleaned: dict[Position, tuple[Operation, ...]] = {}
        for raw_position, ops in dict(self.operations).items():
            position = Position(raw_position)
            rows = tuple(ops)
            for op in rows:
                if op.performer is Performer.PLATFORM:
                    raise LoopStructureError(
                        f"operation {op.name!r} at {position.value} cannot declare "
                        "performer 'platform'; 'platform' is reserved for "
                        "platform-synthesized gate steps"
                    )
            names = [op.name for op in rows]
            if len(set(names)) != len(names):
                raise LoopStructureError(
                    f"two operations at {position.value} share a name")
            if rows:
                cleaned[position] = rows
        object.__setattr__(self, "operations",
                           {p: cleaned[p] for p in CYCLE_ORDER if p in cleaned})
        agents = {Position(p) for p in self.agent_positions}
        object.__setattr__(self, "agent_positions",
                           tuple(p for p in CYCLE_ORDER if p in agents))
        vacant = {Position(p): row if isinstance(row, Unoccupied)
                  else Unoccupied(*row)
                  for p, row in dict(self.unoccupied).items()}
        object.__setattr__(self, "unoccupied",
                           {p: vacant[p] for p in CYCLE_ORDER if p in vacant})
        for position in CYCLE_ORDER:
            held = [label for label, where in (("a list of operations", self.operations),
                                               ("the Agent's", agents),
                                               ("unoccupied", vacant))
                    if position in where]
            if len(held) > 1:
                raise LoopStructureError(
                    f"{position.value} is declared both " + " and ".join(held)
                    + "; one position is declared once, and two declarations of "
                      "it cannot both be what the loop does there")
        for position, row in self.unoccupied.items():
            if row.vacancy is Vacancy.FRAMEWORK and position is not FRAMEWORK_OWNED_POSITION:
                raise LoopStructureError(
                    f"{position.value} is declared {Vacancy.FRAMEWORK.value!r}, "
                    f"which is {FRAMEWORK_OWNED_POSITION.value}'s declaration "
                    "alone: that is the one position whose work the framework "
                    f"owns, where it evaluates the candidate and leaves "
                    f"{FRAMEWORK_OWNED_OUTPUT!r} behind. Nothing framework-owned "
                    f"happens at {position.value}, so say "
                    f"{Vacancy.NOBODY.value!r} there and give the reason")
            if row.vacancy is Vacancy.NOBODY and position is FRAMEWORK_OWNED_POSITION:
                raise LoopStructureError(
                    f"{FRAMEWORK_OWNED_POSITION.value} is declared "
                    f"{Vacancy.NOBODY.value!r}, which is not true of it: the "
                    "harness evaluates the candidate there in every lap and "
                    f"deposits {FRAMEWORK_OWNED_OUTPUT!r} for the steps after "
                    f"it. Declare it {Vacancy.FRAMEWORK.value!r} with the reason, "
                    "or let a coarse operation cover it")
        if FRAMEWORK_OWNED_POSITION in agents:
            raise LoopStructureError(
                f"{FRAMEWORK_OWNED_POSITION.value} is declared the Agent's, but "
                "the framework runs the billed evaluation there and the verdict "
                f"is its own; declare it {Vacancy.FRAMEWORK.value!r}, or -- for a "
                "measure the Agent takes for itself -- name an operation with "
                f"performer {Performer.AGENT.value!r}, which is a declared step "
                "and not a free hand")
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
        for position, (anchor, op) in claimed.items():
            if position in agents:
                raise LoopStructureError(
                    f"{position.value} is declared the Agent's, but "
                    f"{op.name!r} at {anchor.value} covers it; the work there is "
                    "already being done, and running the Agent as well would do "
                    "it twice")
            if position in vacant:
                raise LoopStructureError(
                    f"{position.value} is declared "
                    f"{vacant[position].vacancy.value!r} -- "
                    f"{vacant[position].reason!r} -- but {op.name!r} at "
                    f"{anchor.value} covers it; a position somebody is "
                    "accountable for is not empty, and only one of the two "
                    "statements can be true")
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

    # ---- the two things "empty" used to mean
    @classmethod
    def empty(cls) -> "LoopStructure":
        """The structural zero: nothing declared, and **nothing inferred**.

        Every position is :meth:`missing_positions`, :meth:`agent_drives` is
        false everywhere and :meth:`free_positions` is empty, because this
        object says nothing about who acts anywhere. It is not "the agent
        drives the loop" -- that is :meth:`all_free`, and conflating the two is
        the same confusion, one level up, that making ``positions`` total
        exists to remove.

        What it is for is a cycle whose content is **deliberately elided**.
        ``multivac_rsi.loop_operations.layer.own_level`` is the live case: a layer
        run executes its own level only, because the lap of the layer below is
        walked by that layer's own Agent in its own process, so the nested
        cycle is replaced by this. Saying "the Agent drives all six positions"
        of a cycle this process is not walking would be false, not merely
        uninformative.
        """
        return cls()

    @classmethod
    def all_free(cls) -> "LoopStructure":
        """Every operator position declared the Agent's: the undivided loop.

        This is what "the agent still drives" used to be *inferred* from an
        absence. Now it is an object that says so: the five operator positions
        are declared ``{"performer": "agent"}``, so :meth:`agent_drives` is
        true at each of them because the declaration says it and not because
        nothing else was written. A configuration with no ``loop`` block
        resolves to this -- 54 of the 58 committed run configurations have
        none, and a missing ``loop`` key is not an omission inside a
        declaration, so it is not refused; it *is* the declaration that the
        Agent drives.

        **Five, not six.** :data:`FRAMEWORK_OWNED_POSITION` is declared
        ``framework``, because it is framework-owned in an agent-driven run
        too: the Agent decides *when* to call ``eval.submit_attempt``, and the
        framework then runs the billed evaluation and reaches the verdict.
        Declaring that position the Agent's would say something false, and is
        refused by :meth:`__post_init__` for that reason. "Free at every
        position" was prose written before the framework's own position had a
        name; this is the same claim with that one position told apart.

        :attr:`is_agent_driven` is true here, because nothing holds a list of
        operations -- so a host still skips the loop runner exactly as it did
        for :meth:`empty`.
        """
        return cls(
            agent_positions=tuple(p for p in CYCLE_ORDER
                                  if p is not FRAMEWORK_OWNED_POSITION),
            unoccupied={FRAMEWORK_OWNED_POSITION: Unoccupied(
                vacancy=Vacancy.FRAMEWORK,
                reason="the framework runs the billed evaluation and reaches "
                       "the verdict in every run; an agent-driven Agent "
                       "decides when to submit, not what the score is")})

    @property
    def is_agent_driven(self) -> bool:
        """True when no position holds a list of operations.

        Deliberately still one question about :attr:`operations` alone, and not
        widened to the new declaration forms. What reads it -- ``loop_host``,
        which decides whether to run the loop at all, and ``run_config``, which
        decides whether to resolve operators -- is asking "is there scheduled
        work here", and a loop that declares positions ``nobody`` or the
        Agent's has none. What a host *does* with an agent-declared position is
        the desk, which ``loop_host`` now passes on the main path -- but only
        for a loop it runs at all. A loop whose only declarations are ``nobody``
        and the Agent's still answers True here, so the host skips it and those
        positions record nothing; that consequence is in ``KNOWN_ISSUES.md``.

        So this is not the per-position answer: :meth:`agent_drives` is, and
        :meth:`missing_positions` is the one this cannot give at all -- a
        structure with no operations is agent-driven whether it declared that
        or merely failed to mention it.
        """
        return not self.operations

    def agent_drives(self, position: Position | str) -> bool:
        """True when the declaration gives this one position to the Agent.

        It used to be ``position not in coverage()`` -- the absence of an
        operation -- which made it a second spelling of
        :meth:`free_positions` and said the Agent acted at every position an
        algorithm did not fill, including the ones it deliberately left empty
        and the ones a configuration had simply not mentioned. It now answers
        from what is declared, in two forms:

        * the position is declared ``{"performer": "agent"}``, which hands it
          to the Agent without naming an operation; or
        * every operation at it is performed by :attr:`Performer.AGENT`, which
          is the same statement with named work attached. A position holding
          both a plugin operation and an agent one is **not** wholly the
          Agent's, so this is false there, and :meth:`coverage` says who else
          is accountable.

        **Nothing is inferred from an absence, including by this method.** An
        earlier version of it answered true for a structure that declared
        nothing at all, on the grounds that the undivided loop is the Agent's.
        That was the same conflation this stage removes, moved one level up:
        "nothing is written here" cannot distinguish *the Agent drives* from
        *nobody has said*. The undivided loop is :meth:`all_free`, which
        declares those positions, and :meth:`empty` -- which declares nothing
        -- answers false everywhere and reports all six as
        :meth:`missing_positions`.
        """
        where = Position(position)
        if where in self.agent_positions:
            return True
        rows = self.operations.get(where, ())
        return bool(rows) and all(op.performer is Performer.AGENT for op in rows)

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
        """The operations at this position, in the order they run.

        A position declared ``{"performer": "agent"}`` answers with the one
        operation that declaration means -- performed by
        :attr:`Performer.AGENT`, naming no plugin, declaring no inputs and no
        outputs, because what the Agent does there is the Agent's to decide.
        It is synthesised here rather than stored in :attr:`operations` for two
        reasons: :attr:`is_agent_driven` and :meth:`coverage` both read
        ``operations`` and would then report an agent-declared position as
        scheduled work somebody is accountable for, and the declaration would
        round-trip through :meth:`to_dict` as a list rather than as itself.

        The consequence that matters is that :meth:`steps` yields a step for
        it, so a runner reaches the position and records what happened there
        instead of the Agent acting after the loop has finished, outside the
        structure.
        """
        where = Position(position)
        if where in self.agent_positions:
            return (agent_operation(AGENT_POSITION_OPERATION),)
        return self.operations.get(where, ())

    def filled(self) -> tuple[Position, ...]:
        """The positions holding a list of operations.

        Not the positions that are *accounted for*: that is
        :meth:`declared_positions`, which also counts the Agent's, the
        deliberately empty ones and the ones a coarse operation covers.
        """
        return tuple(self.operations)

    def free_positions(self) -> tuple[Position, ...]:
        """The positions declared ``nobody``: deliberately empty, with a reason.

        This does **not** say the agent acts there, and it used to. It was
        ``every position no operation is accountable for``, which is how one
        name came to cover three intents at once -- the algorithm names nothing
        here, the position is the Agent's, the configuration forgot it -- and
        the first of those is the only one it now reports. Where the Agent acts
        is :meth:`agent_drives`; what was never declared is
        :meth:`missing_positions`; the reason a position is free is
        :meth:`reason_for`.

        A position a coarse-grained operation covers is **not** free, even
        though no operation sits in it: the work there is already being done,
        and running the agent as well would do it twice. That distinction is
        what :meth:`coverage` exists to make, and it is why ``covers`` needed no
        third state -- a covered position cannot also be declared ``nobody``,
        which :meth:`__post_init__` refuses.

        :data:`FRAMEWORK_OWNED_POSITION` is never free however it is declared:
        the harness evaluates the candidate there, and ``framework`` names a
        performer rather than an absence.

        **A structure built through the constructor is not a configuration.**
        :meth:`empty` and the structures
        ``multivac_rsi.loop_operations.layer.level`` builds declare two positions or
        none, and the rest are neither ``nobody`` nor the Agent's -- they are
        simply undeclared, so they appear in :meth:`missing_positions` and in
        neither this nor :meth:`agent_drives`. The totality requirement does
        **not** apply to them: it lives in :func:`parse_declared_loop`, the
        entry a *configuration* comes through, so the in-code builders stay
        able to express a partial or elided cycle. What changes for a layered
        run is only what its records say -- four positions that used to be
        reported free are now reported undeclared, and nothing reads either in
        control flow.
        """
        return tuple(p for p in CYCLE_ORDER
                     if p in self.unoccupied
                     and self.unoccupied[p].vacancy is Vacancy.NOBODY)

    def reason_for(self, position: Position | str) -> str:
        """Why this position holds no operation, as the declaration recorded it.

        Empty for a position that holds operations, is the Agent's, is covered
        from elsewhere, or was never declared -- so a caller that wants to tell
        "no reason given" from "no reason needed" asks
        :meth:`missing_positions` as well.
        """
        row = self.unoccupied.get(Position(position))
        return row.reason if row is not None else ""

    def declared_positions(self) -> tuple[Position, ...]:
        """The positions this structure accounts for, in cycle order.

        Four things account for a position, and they are deliberately not four
        declaration forms: operations at it, the Agent declared at it, a
        recorded vacancy at it, and -- the one that is derived rather than
        written -- an operation anchored elsewhere whose ``covers`` includes it.
        The last is why FlashRSI's ``evolve`` configuration is total while
        naming one position: it is answerable for three.
        """
        accounted = (set(self.coverage()) | set(self.agent_positions)
                     | set(self.unoccupied))
        return tuple(p for p in CYCLE_ORDER if p in accounted)

    def missing_positions(self) -> tuple[Position, ...]:
        """The positions a total declaration has left unaccounted for.

        Empty is what :func:`parse_declared_loop` requires of a configuration.
        Non-empty is the state this stage exists to make visible rather than
        to let a runner guess at: the configuration says nothing about these,
        so nobody can say whether they are the Agent's or deliberately empty.
        """
        return tuple(p for p in CYCLE_ORDER if p not in self.declared_positions())

    @property
    def is_total(self) -> bool:
        """True when all six positions are accounted for."""
        return not self.missing_positions()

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
        """This structure with one position's operations replaced.

        Putting operations at a position replaces whatever was declared about
        it, including a vacancy or the Agent: two declarations of one position
        cannot both hold, and this is the in-code builder rather than a
        configuration, so it resolves the collision instead of refusing it.
        Passing no operations leaves the position **undeclared**, not declared
        ``nobody`` -- a reason is something a caller states, not something this
        can invent.
        """
        where = Position(position)
        merged = dict(self.operations)
        rows = tuple(operations)
        if rows:
            merged[where] = rows
        else:
            merged.pop(where, None)
        return LoopStructure(
            operations=merged, available=self.available, note=self.note,
            agent_positions=tuple(p for p in self.agent_positions
                                  if p is not where or not rows),
            unoccupied={p: row for p, row in self.unoccupied.items()
                        if p is not where or not rows})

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

        A position declared ``nobody``, a position a coarse operation covers,
        and a position nothing declares all contribute **no step**: there is
        nothing to perform at the first two and nothing anyone has said about
        the third. So a structure that declares nothing yields no steps at all,
        which is the verification that dividing the loop did not replace the
        agent with a fixed sequence.

        A position declared the **Agent's** does contribute one, through
        :meth:`at`. That is the difference the declaration buys: the runner
        reaches the position and records what happened there, rather than the
        Agent's work happening after the loop finished and outside the
        structure that was supposed to account for it.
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
        """The declaration as a configuration writes it.

        Each declared position renders in the form it was declared in, so a
        total declaration survives ``from_dict -> to_dict -> from_dict`` as the
        same statement rather than decaying into "these positions hold
        operations and the rest are unspoken" -- which is what it did when
        ``positions`` held only lists, and is why ``run_config``'s stored copy
        could not carry a reason.

        A position a coarse operation covers renders nothing, exactly as
        before: :meth:`coverage` derives it from the operation that covers it,
        and writing it out would be a second claim on it.
        """
        positions: dict[str, Any] = {}
        for position in CYCLE_ORDER:
            if position in self.operations:
                positions[position.value] = [op.to_dict()
                                             for op in self.operations[position]]
            elif position in self.agent_positions:
                positions[position.value] = dict(AGENT_DECLARATION)
            elif position in self.unoccupied:
                positions[position.value] = self.unoccupied[position].to_dict()
        out: dict[str, Any] = {"schema_version": SCHEMA_VERSION,
                               "positions": positions}
        if self.available:
            out["available"] = list(self.available)
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LoopStructure":
        """Read a declaration. Three forms per position, and which go where.

        * **a list of operations** -- the original form, unchanged. An *empty*
          list is refused: it is the omission this declaration replaces,
          written out. (:meth:`with_operations` still takes an empty list,
          because removing an operation in code leaves the position undeclared
          rather than declaring it empty.)
        * ``{"performer": "agent"}`` -- the Agent performs this position. Only
          ``agent`` is accepted here; a position performed by a **person**
          carries a name and outputs, so it is the list form with
          ``performer: "human"``, and ``plugin`` is the list form too.
        * ``{"nobody": "<reason>"}`` -- deliberately no one, and why.
        * ``{"framework": "<reason>"}`` -- accepted at
          :data:`FRAMEWORK_OWNED_POSITION` and nowhere else, because that is
          the one position whose work the framework owns: it evaluates the
          candidate and deposits :data:`FRAMEWORK_OWNED_OUTPUT`. The same fact
          is why ``nobody`` is refused *there* -- the harness runs in every
          lap, so "nobody" would be false -- and why the Agent cannot be
          declared there: the verdict is the framework's. A coarse operation
          whose ``covers`` includes ``experiment`` accounts for it instead, and
          then it is declared by that and not here.

        Totality is **not** checked here. This method reads nested ``newloop``
        structures as well as configured ones, and
        :func:`parse_declared_loop` -- the entry a configuration comes through
        -- is where all six are required, so that
        :meth:`multivac_rsi.run_config.RunConfig.loop_structure` can re-read a
        stored declaration without the check being a second gate that can
        disagree with the first.
        """
        if not isinstance(raw, Mapping):
            raise LoopStructureError("a loop structure is a JSON object")
        unknown = set(raw) - {"schema_version", "positions", "available", "note"}
        if unknown:
            raise LoopStructureError("loop structure declares what nothing reads: "
                                     + ", ".join(sorted(unknown)))
        version = raw.get("schema_version")
        if version is not None and legacy_identifiers.current(str(version)) != SCHEMA_VERSION:
            raise LoopStructureError(f"unsupported loop schema_version: {version!r}")
        positions = raw.get("positions") or {}
        if not isinstance(positions, Mapping):
            raise LoopStructureError("loop structure positions must be an object")
        built: dict[Position, tuple[Operation, ...]] = {}
        agents: list[Position] = []
        vacant: dict[Position, Unoccupied] = {}
        for name, declared in positions.items():
            position = read_position(name)
            if isinstance(declared, Mapping):
                if declared.get("performer") is not None:
                    agents.append(read_agent_declaration(position, declared))
                else:
                    vacant[position] = read_vacancy(position, declared)
                continue
            if not isinstance(declared, (list, tuple)):
                raise LoopStructureError(
                    f"position {position.value} holds a list of operations, "
                    + ", ".join(sorted(_DECLARATION_FORMS))
                    + f"; it holds a {type(declared).__name__}")
            if not declared:
                raise LoopStructureError(
                    f"position {position.value} holds an empty list, which says "
                    "nothing about it; the three forms are a list of operations, "
                    + ", ".join(sorted(_DECLARATION_FORMS))
                    + " -- an unexplained empty position is exactly the omission "
                      "a total declaration replaces")
            built[position] = tuple(Operation.from_dict(op) for op in declared)
        return cls(operations=built, available=tuple(raw.get("available") or ()),
                   note=str(raw.get("note") or ""),
                   agent_positions=tuple(agents), unoccupied=vacant)


def stage_position(stage: str, *, stage_positions: Mapping[str, Position] | None = None) -> Position:
    """The position one of the standard stage names lands in."""
    table = STANDARD_STAGE_POSITIONS if stage_positions is None else stage_positions
    try:
        return table[str(stage).strip().lower()]
    except KeyError as exc:
        raise LoopStructureError(
            f"{stage!r} is not one of the nine stages; a stage is a naming "
            "convention for a position, so name the position instead") from exc


def from_stages(stages: Mapping[str, Operation | Sequence[Operation]], *,
                available: Sequence[str] = (),
                stage_positions: Mapping[str, Position] | None = None) -> LoopStructure:
    """Build a structure from stage-named operations, e.g. an RSIHub recipe.

    The point is that this is a *translation* and not a second mechanism: the
    recipe's nine slots are four positions wearing other names, and two
    positions no stage name fills.

    Operations at one position keep the order they are given in, because a
    recipe that names ``rollout`` and ``analyze`` in the same fill is saying
    which comes first, and :meth:`LoopStructure.unproduced_inputs` reads that
    order.

    What comes out is **not** total, and cannot be: the nine stage names reach
    four of the six positions. A configuration using the stage vocabulary
    declares the rest in the position vocabulary beside it -- see
    :func:`parse_declared_loop`, which is the entry that requires it. This
    function is the translation and stays one.
    """
    built: dict[Position, list[Operation]] = {}
    for stage, ops in stages.items():
        position = stage_position(stage, stage_positions=stage_positions)
        rows = [ops] if isinstance(ops, Operation) else list(ops)
        built.setdefault(position, []).extend(rows)
    return LoopStructure(operations={p: tuple(v) for p, v in built.items()},
                         available=tuple(available))


def require_total(structure: LoopStructure, *, where: str = "loop") -> LoopStructure:
    """Refuse a declaration that leaves any of the six positions unspoken.

    Recursive into a ``newloop`` **this** cycle walks, because such a newloop is
    another whole lap of this run and the same three intents collide in it: a
    nested lap whose connections are unspoken is as unreadable as an outer one.

    It stops at a ``placement: process`` newloop, which no lap of this run
    walks: :meth:`LoopRunner.perform` refuses a non-inline operation unless the
    run registered a cycle for it, so what such a newloop holds is a **record of
    another run's cycle**, and that run's own structure is where the rule
    belongs. Carrying the record is what ``compile_stack`` does, and above the
    bottom layer the record is the lower layer's *declaration*
    (:func:`multivac_rsi.loop_operations.layer.level`): the nesting and that layer's
    settings, three of the six positions unspoken because framework steps fill
    them when the cycle is compiled. This vocabulary cannot say that --
    ``framework`` is :data:`FRAMEWORK_OWNED_POSITION`'s declaration alone and
    ``nobody`` would be false of them -- so the rule applied there refused an
    artifact that cannot satisfy it. Measured on 2026-11-28: it refused the
    executed cycle of **every layer above the bottom one**, and with it every
    patch and every whole cycle handed down to those layers, the three-layer
    run's own L3->L2 edit included. What the recursion protected there is true
    by construction anyway: each layer's own compiled cycle is total at its own
    level, which ``tests/test_layers.py`` now measures at three heights.
    """
    missing = structure.missing_positions()
    if missing:
        raise LoopStructureError(
            f"{where} does not declare " + ", ".join(p.value for p in missing)
            + f" ({len(missing)} of the six). Every position is declared: a list "
              "of operations, " + ", ".join(_DECLARATION_FORMS)
            + ", or covered by a coarse operation's `covers`. Leaving a position "
              "out used to mean three different things at once -- the algorithm "
              "does nothing here, the position is the Agent's, nobody noticed -- "
              "and a runner cannot tell them apart")
    for position, op in structure.newloops():
        if op.newloop is None:
            continue
        if op.placement is Placement.PROCESS:
            continue
        require_total(op.newloop,
                      where=f"{where}: the newloop of {op.name} "
                            f"at {position.value}")
    return structure


def parse_declared_loop(raw: Mapping[str, Any]) -> LoopStructure:
    """A loop as a configuration writes it, and all six positions declared.

    ``positions`` is the structure's own serialisation. ``stages`` is the
    translation :func:`from_stages` performs, kept here so that the only way to
    use the stage vocabulary is still that one function.

    **Both forms are total**, and the ``stages`` form needs ``positions``
    beside it to be so. That is not an exemption and not a third vocabulary:
    the nine stage names land in four of the six positions, and two of the
    remaining names *do not exist* in that vocabulary -- no stage is the
    hand-off from having observed to deciding what to change, and evaluating
    the candidate is a stage name in neither RSIHub nor FlashRSI. Inventing
    stage names for "the Agent" and "deliberately nobody" would add words to
    somebody else's convention in order to say something about ours. So a
    stage-named loop says what happens at the positions no stage fills in the
    one vocabulary that has names for all six.

    Naming both keys was refused before, and the reason was that they *would
    place the same operation twice*, with the winner depending on the order
    this function read them in. That reason is kept exactly: beside ``stages``,
    ``positions`` may hold only the non-list forms -- ``{"performer":
    "agent"}``, ``{"nobody": ...}``, ``{"framework": ...}`` -- none of which
    places an operation. A list there is still refused, with the same message.
    """
    if not isinstance(raw, Mapping):
        raise LoopStructureError("a loop structure is a JSON object")
    if "stages" not in raw:
        return require_total(LoopStructure.from_dict(raw))
    unknown = set(raw) - {"schema_version", "stages", "positions", "available", "note"}
    if unknown:
        raise LoopStructureError("loop structure declares what nothing reads: "
                                 + ", ".join(sorted(unknown)))
    version = raw.get("schema_version")
    if version is not None and legacy_identifiers.current(str(version)) != SCHEMA_VERSION:
        raise LoopStructureError(f"unsupported loop schema_version: {version!r}")
    stages = raw.get("stages") or {}
    if not isinstance(stages, Mapping):
        raise LoopStructureError("loop structure stages must be an object")
    beside = raw.get("positions") or {}
    if not isinstance(beside, Mapping):
        raise LoopStructureError("loop structure positions must be an object")
    for name, declared in beside.items():
        if isinstance(declared, (list, tuple)):
            raise LoopStructureError(
                "a loop names its operations by position or by stage, not both; "
                f"beside `stages`, `positions` says what happens at the "
                f"positions no stage name fills, so {str(name)!r} holds one of "
                + ", ".join(_DECLARATION_FORMS) + " and not a list of operations")
    unspoken = LoopStructure.from_dict({"positions": dict(beside)})
    built: dict[str, tuple[Operation, ...]] = {}
    for name, ops in stages.items():
        if not isinstance(ops, (list, tuple)):
            raise LoopStructureError(f"stage {name!r} holds a list")
        built[str(name)] = tuple(Operation.from_dict(op) for op in ops)
    translated = from_stages(built, available=tuple(raw.get("available") or ()))
    return require_total(LoopStructure(
        operations=translated.operations, available=translated.available,
        note=str(raw.get("note") or ""),
        agent_positions=unspoken.agent_positions, unoccupied=unspoken.unoccupied))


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
    "AGENT_DECLARATION",
    "AGENT_POSITION_OPERATION",
    "Block",
    "CONNECTIONS",
    "CYCLE_ORDER",
    "FILLS",
    "FRAMEWORK_OWNED_OUTPUT",
    "FRAMEWORK_OWNED_POSITION",
    "LEGACY_VIEW_KEYS",
    "LoopStructure",
    "LoopStructureError",
    "MAX_FANOUT",
    "Operation",
    "Performer",
    "Placement",
    "Position",
    "STANDARD_STAGE_POSITIONS",
    "SCHEMA_VERSION",
    "Step",
    "Unoccupied",
    "Vacancy",
    "agent_operation",
    "from_stages",
    "human_operation",
    "is_platform_performer",
    "layer_operation",
    "newloop_operation",
    "parse_declared_loop",
    "read_agent_declaration",
    "read_position",
    "read_vacancy",
    "require_total",
    "stage_position",
    "widen_boundary_view",
]
