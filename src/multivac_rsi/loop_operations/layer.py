"""Layering, as one registered loop-operations algorithm object.

A stack is one Agent per layer on **one** trajectory of the base task. L0 is
the base task run; its Agent works in rounds, and a round is one evaluation of
a candidate it submitted -- the only evaluation in the stack. Each layer above
improves the harness (``AGENTS.md`` and ``skills/*.md``) of the layer directly
below it, at L0's round boundaries, top down.

What this module is, and what it is not
---------------------------------------

It is **not** a component of the platform. ``multivac_rsi.loop_structure`` already
said what a layer is::

    Layering is the same thing one level up. A layer is an operation that
    covers a whole cycle and whose inside is another cycle (``newloop``),
    which is why it needs no mechanism of its own.

:func:`declare` is that sentence: it renders a configured stack as a
:class:`~multivac_rsi.loop_structure.LoopStructure` in which each upper layer Lk is

* one ``newloop`` operation at the **change** fill, whose nested cycle is
  L(k-1)'s own cycle and which **covers** change and experiment -- the lower
  run is what changes and what experiments, one level up; and
* one operation at **experiment->observe**, selecting this very algorithm
  object in :data:`~multivac_rsi.loop_runner.OPERATION_GROUP`. The round boundary
  *is* the experiment-to-observe connection, which is where a layer acts.

So ``depth`` is the number of layers, ``n`` layers are ``n - 1`` nestings, and
nothing about a layer is declared, resolved, called, checked or credited
differently from any other operation. The three connections and the observe
fill are left free, which is not an omission: freedom is the absence of
operations, and what the layer Agent does with the run below it -- read its
trajectory, its trace, its files -- is exactly the observing nobody scheduled.

The recursion is across processes, and that is why it is not one lap
--------------------------------------------------------------------

The innermost cycle here is :meth:`LoopStructure.empty`, and a nested lap over
it executes nothing. That is correct rather than a stub: **a layer stack is one
operating-system process per layer.** L(k-1) is a child run
(``multivac_rsi.child_runs``) with its own Agent, its own gate and its own
evaluation session; Lk's runner cannot walk its positions, because they are
being walked in another process by another Agent. What Lk gets back across that
boundary is the lower run's rounds and its result, which arrive as
``lower_rounds`` and ``lower_result`` -- declared in the structure's
``available``, because that is what ``available`` is for: a name in hand when a
lap begins rather than one this lap produced.

The crossing itself -- holding and releasing a boundary over the child-control
socket, installing a harness into the lower Agent's bound workspace, granting
ssh into its leases -- stayed in :mod:`multivac_rsi.layer_link`. It is a device and
lease concern, not an algorithm one, and moving it here would have made this
module the platform again.

One lap per boundary
--------------------

:class:`LayerCoordinator` follows its lower run and, at each held boundary,
executes **one lap** of its own cycle through
:class:`~multivac_rsi.loop_runner.LoopRunner`. That cycle is no longer
:func:`own_level`'s single ``layer`` operation beside an empty newloop: it is
:func:`multivac_rsi.loop_operations.stack.compile_stack`'s structure of registered
layer operations -- await the layer above, observe the run below, consult the
activation policy, open the Agent's activation, check its decision, run the
lower cycle as a ``placement: process`` newloop, record -- and the coordinator
is the ``stack`` service those operations are handed. The declaration
:func:`declare` makes is unchanged and is still what a run records. Each lap
lands in ``control/layer/laps.jsonl`` as a
:class:`~multivac_rsi.loop_runner.LapOutcome`, so what a boundary did is recorded in
the same shape every other configured loop records. :func:`layer` and the
``layer_engine`` service remain, deprecated, for one release.

Whether layering helps is a separate, open question that this structure does
not answer and does not presume on.
"""
from __future__ import annotations

import difflib
import json
import re
import os
from dataclasses import replace
from pathlib import Path, PurePosixPath
import shutil
import threading
import time
import uuid
from typing import Any, Callable, Literal, Mapping, Sequence

from multivac_rsi.improvement_object import (Decision, DecisionOutcome, ImprovementObjectError,
                                        ObjectDeclaration, ObjectKind, ObjectPart, PartRole,
                                        VersionLedger)
from multivac_rsi.child_runs import ChildRunError, find_unfinished_child, scrub
from multivac_rsi.layer_link import (LAYER_SCHEMA, NOTICE_HARNESS_CHARS, LayerError, harness_files,
                                round_scores)
from multivac_rsi.round_diff import recent_round_diff_stat
from multivac_rsi.loop_structure import (LoopStructure, Operation, Position, newloop_operation,
                                     widen_boundary_view)

#: The name this algorithm object is registered and selected under.
LAYER_OPERATION = "layer"

#: The activation plugins this algorithm resolves beside its two built-ins. It
#: is **this algorithm's** group, not one of the platform's selection points:
#: the platform's ``pyproject.toml`` has never declared it and does not now, so
#: it is read additively for a policy an installed distribution offers, exactly
#: as ``multivac_rsi.harness_engine`` reads its own.
ACTIVATION_GROUP = "multivac_rsi.layer_activations"

#: What a layer run holds when one of its laps begins: what the run below it
#: produced while that lap was not running. Declared in the structure's
#: ``available``, because the lower cycle executes in another process.
CARRIED: tuple[str, ...] = ("lower_rounds", "lower_result")

#: How long past one activation of the layer above an escalated idle report waits for it.
ESCALATION_MARGIN_S = 600.0
#: What :meth:`LayerCoordinator._escalate_idle` returns when the run below moved on by itself.
_MOOT = object()

#: The per-layer settings a declaration carries in its boundary operation's
#: ``options``. A layer's own algorithm settings and nothing else: the stack's
#: wiring (child-run budget, ssh, poll interval) is the run's, not the layer's.
UPPER_EXHAUSTED_POLICIES = ("graceful_finish", "degrade_continue", "abort")
DEFAULT_ON_UPPER_EXHAUSTED = "graceful_finish"

LAYER_SETTINGS = ("activation", "max_turns_per_activation", "activation_timeout_s",
                  "lower_object", "upper_write_gap", "see_upper", "configure_upper",
                  "on_upper_exhausted", "escalate_after_absorptions", "max_unproductive_wall_s")

#: Whether this layer may see a projection of the layer above it (§二 of the
#: layers design page). Declared per layer, default off, and off means nothing
#: is built, nothing is sent and nothing is recorded -- not "built and not
#: read", which would put the upper run's state in a run that may not see it.
#:
#: Read by the layer **above** out of its own copy of this layer's declaration:
#: ``level`` puts the settings in the boundary operation's options and
#: ``compile_stack`` carries the declaration down as the process newloop, so the
#: upper gets the configured value rather than one the lower run reports about
#: itself.
DEFAULT_SEE_UPPER = False

#: Whether this layer may propose an edit of the cycle the layer above it walks
#: (§2.3 of the layers design page). Declared per layer, default off. A proposal
#: is not a write: what it can reach is the two activation option sets
#: ``check_layer_structure`` allows, and those decide **when** the layer above
#: reviews this one and for how long -- so the layer above commits it or refuses
#: it, and nothing is applied by the proposing side.
#:
#: It requires ``see_upper``: a proposal is written against the digest of the
#: cycle above, and only the projection carries that digest.
DEFAULT_CONFIGURE_UPPER = False

#: What a layer below may see of the layer above it. A whitelist of keys, so a
#: field added later fails the projection's own test until someone names it.
UPPER_VIEW_FIELDS = ("level", "loop", "harness", "splits", "goal", "evaluation_of_me",
                     "withheld_option_keys", "cycle_version", "cycle_digest",
                     "proposal_answers")

#: What the projection puts where an option value is not given.
WITHHELD = "<withheld>"

#: Boundaries of this layer's own that the layer above may **not** overwrite the
#: cycle on, counted after one of its writes takes effect: a write at boundary
#: ``b`` closes ``b+1 … b+K``. 1 means the densest an upper layer can write is
#: every other boundary.
#:
#: Why there is a bound at all (§七②): an upper layer that writes at every
#: boundary leaves the lower run never walking a cycle of its own, which
#: reproduces the consequence we refused "upper wins, overwrite directly" for --
#: the lower run evaluated on an algorithm it did not choose, with its own
#: round's attribution gone.
#:
#: It is **not** in ``PATCHABLE``, so it lives in this layer's declaration and
#: the layer above cannot patch it. A bound the bounded party can raise is not
#: one.
DEFAULT_UPPER_WRITE_GAP = 1

DEFAULT_MAX_TURNS = 40
DEFAULT_ACTIVATION_TIMEOUT_S = 3600.0
_POLL_CAP_S = 50.0


def _now() -> float:
    return time.time()


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per writer: the coordinator thread and the Agent's decisions both write history.
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}-{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _append(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


# ------------------------------------------------------------ activation
#: The activation brief's line about derived observation channels for the layer below.
OBSERVATION_LINE = (
    "If `multivac-rsi layer status` shows an observation section, L{below}'s Agent has an observation plan, and you "
    "may end this activation by giving that Agent a derived observation channel instead: `multivac-rsi layer "
    "commit-patch -m \"<why>\" --patch <file.json>` with define_channel ops only, "
    "{{\"op\": \"define_channel\", \"channel\": {{...}}}}, whose base_version is observation.digest (the plan's, not "
    "the loop's) and whose channel reads only sources in observation.visible (observation.template and "
    "observation.protocol give the shape). Its script runs offline in its own CPU lease and its files reach "
    "that Agent under observations/<id>/; a channel for your own layer or one above is refused.")

class ScheduleActivation:
    """Active at round ``first_round`` and every ``every`` rounds after it."""

    def __init__(self, *, first_round: int = 1, every: int = 1, max_activations: int | None = None):
        for name, value in (("first_round", first_round), ("every", every)):
            if type(value) is not int or value < 1:
                raise ValueError("schedule " + name + " must be a positive integer")
        if max_activations is not None and (type(max_activations) is not int or max_activations < 1):
            raise ValueError("schedule max_activations must be a positive integer or null")
        self.first_round, self.every, self.max_activations = first_round, every, max_activations

    def active(self, view: Mapping[str, Any]) -> bool:
        round_ = int(view["round"])
        if round_ < self.first_round or (round_ - self.first_round) % self.every:
            return False
        return self.max_activations is None or len(view.get("activations", ())) < self.max_activations


class StalledActivation:
    """Active when the best base score has not improved for ``patience`` rounds.

    ``min_gap`` rounds must pass since this layer's last activation, so its last
    change is seen for at least that long before it acts again.
    """

    def __init__(self, *, patience: int = 2, first_round: int = 1, min_gap: int = 1):
        for name, value in (("patience", patience), ("first_round", first_round), ("min_gap", min_gap)):
            if type(value) is not int or value < 1:
                raise ValueError("stalled " + name + " must be a positive integer")
        self.patience, self.first_round, self.min_gap = patience, first_round, min_gap

    def active(self, view: Mapping[str, Any]) -> bool:
        round_ = int(view["round"])
        last = view.get("last_activation_round")
        if round_ < self.first_round or (last is not None and round_ - last < self.min_gap):
            return False
        scores = [row.get("score") for row in view.get("rounds", ())]
        scores = [float(value) for value in scores if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if len(scores) <= self.patience:
            return False
        return max(scores[-self.patience:]) <= max(scores[:-self.patience])


class NeverActivation:
    """Never active: a layer that only performs operations, with no Agent turn."""

    def active(self, view: Mapping[str, Any]) -> bool:
        return False


BUILTIN_ACTIVATIONS = {"schedule": ScheduleActivation, "stalled": StalledActivation,
                       "never": NeverActivation}


def load_activation(spec: Mapping | None):
    """``{"plugin": name, "options": {...}}``: a built-in policy or a registered one."""
    spec = dict(spec or {"plugin": "schedule"})
    if set(spec) - {"plugin", "options"} or not isinstance(spec.get("plugin"), str):
        raise ValueError("activation selects a plugin and its options")
    options = dict(spec.get("options") or {})
    factory = BUILTIN_ACTIVATIONS.get(spec["plugin"])
    if factory is None:
        from multivac_rsi.plugin_reference import resolve
        entry, = resolve(ACTIVATION_GROUP, (spec["plugin"],),
                         missing="layer activation plugin is not registered")
        factory = entry.load()
    policy = factory(**options)
    if not callable(getattr(policy, "active", None)):
        raise TypeError("a layer activation policy provides active(view)")
    return policy


def check_settings(settings: Mapping[str, Any], label: str) -> dict:
    """One layer's algorithm settings, checked where the layer is declared."""
    unknown = set(settings) - set(LAYER_SETTINGS)
    if unknown:
        raise ValueError(f"{label} has unknown fields: " + ", ".join(sorted(unknown)))
    load_activation(settings.get("activation"))
    gap = settings.get("upper_write_gap", DEFAULT_UPPER_WRITE_GAP)
    if type(gap) is not int or gap < 1:
        # Refused, never clamped to 0: at 0 the starvation bound exists in the
        # design page and nowhere else, and a run configured by hand is exactly
        # where that happens.
        raise ValueError("upper_write_gap is the number of this layer's boundaries the layer "
                         "above may not write on after one of its writes takes effect; it is a "
                         "positive integer (default %d), and %r would leave no bound at all"
                         % (DEFAULT_UPPER_WRITE_GAP, gap))
    configure = settings.get("configure_upper", DEFAULT_CONFIGURE_UPPER)
    if type(configure) is not bool:
        # By name rather than coerced, for the reason see_upper is: "no" is truthy.
        raise ValueError("configure_upper says whether this layer may propose an edit of the cycle "
                         "the layer above it walks; it is true or false (default %r), and %r is "
                         "neither" % (DEFAULT_CONFIGURE_UPPER, configure))
    if configure and not bool(settings.get("see_upper", DEFAULT_SEE_UPPER)):
        # Refused at the declaration, not at the first proposal: a proposal
        # carries the digest of the cycle above, which only the projection
        # names, so this pair could never produce a valid one and a launch is
        # where a configuration that cannot work should be said to not work.
        raise ValueError("configure_upper needs see_upper: a proposal is written against the digest "
                         "of the cycle above, and that digest is only in the projection see_upper "
                         "sends")
    see = settings.get("see_upper", DEFAULT_SEE_UPPER)
    if type(see) is not bool:
        # Refused by name rather than coerced: "see_upper": "no" is truthy, and
        # a run configured by hand is exactly where that is written.
        raise ValueError("see_upper says whether this layer may see a projection of the layer "
                         "above it; it is true or false (default %r), and %r is neither"
                         % (DEFAULT_SEE_UPPER, see))
    turns = settings.get("max_turns_per_activation", DEFAULT_MAX_TURNS)
    if type(turns) is not int or turns < 1:
        raise ValueError("max_turns_per_activation must be a positive integer")
    timeout = settings.get("activation_timeout_s", DEFAULT_ACTIVATION_TIMEOUT_S)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("activation_timeout_s must be positive")
    if "lower_object" in settings:
        # The layer naming the object of the cycle below it is the declaration
        # ``ObjectKind.LOOP`` asks of it; an empty one would be the mechanism
        # that kind exists to replace.
        name = settings.get("lower_object")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("lower_object names the improvement object of the cycle below "
                             "this layer, so it is a non-empty name")
    exhausted_policy = settings.get("on_upper_exhausted", DEFAULT_ON_UPPER_EXHAUSTED)
    if not isinstance(exhausted_policy, str) or exhausted_policy not in UPPER_EXHAUSTED_POLICIES:
        raise ValueError(
            "on_upper_exhausted must be one of %s, got %r"
            % (", ".join(UPPER_EXHAUSTED_POLICIES), exhausted_policy))
    esc_abs = settings.get("escalate_after_absorptions")
    if esc_abs is not None and (type(esc_abs) is not int or esc_abs < 1):
        raise ValueError("escalate_after_absorptions must be a positive integer or null")
    unprod_wall = settings.get("max_unproductive_wall_s")
    if unprod_wall is not None:
        import math
        if isinstance(unprod_wall, bool) or not isinstance(unprod_wall, (int, float)) or not math.isfinite(unprod_wall) or unprod_wall <= 0:
            raise ValueError("max_unproductive_wall_s must be a positive number or null")
    return dict(settings)


# ------------------------------------------------------- the declaration
def level(index: int, settings: Mapping[str, Any], below: LoopStructure) -> LoopStructure:
    """One layer's own cycle: the cycle below it, plus the boundary it acts at.

    ``below`` is L(index - 1)'s structure -- :meth:`LoopStructure.all_free` for
    the base task run, whose Agent drives every operator position. That is
    ``all_free`` and not ``empty``: the base run's Agent really does act at
    those positions, and ``empty`` now means only "nothing is declared here",
    which is what :func:`own_level` wants and this does not.
    """
    nested = newloop_operation(
        f"L{index - 1}", below, inputs=CARRIED, outputs=CARRIED,
        covers={Position.CHANGE: ("lower_rounds",), Position.EXPERIMENT: ("lower_result",)},
        declared_by="algorithm")
    boundary = Operation(
        name=f"L{index}", plugin=LAYER_OPERATION, inputs=("lower_rounds",),
        # Two, because a layer's improvement object is the cycle below it and a
        # cycle is not only its harness. One decision per activation, so each
        # round produces one of them and names which.
        outputs=("lower_harness", "lower_loop"), declared_by="algorithm",
        options=check_settings(settings, f"layers[{index - 1}] (L{index})"))
    return LoopStructure(
        operations={Position.CHANGE: (nested,), Position.EXPERIMENT_TO_OBSERVE: (boundary,)},
        available=CARRIED,
        note=(f"L{index} of a layer stack. Its lap is one round boundary of the base task: the "
              f"cycle of L{index - 1} is the newloop at its change fill, covering change and "
              "experiment, and the layer itself acts at experiment->observe. L"
              f"{index - 1} runs in its own process, so what it produced is handed over through "
              "`available` rather than produced by a step of this lap."))


def declare(layers: Sequence[Mapping[str, Any]]) -> LoopStructure:
    """The structure of the **top** layer of a stack: ``layers`` from L1 up.

    One nesting per upper layer, so ``declare(layers).depth`` is
    ``len(layers) + 1`` -- three layers is two nestings, which is what
    ``LoopStructure.depth`` has always meant.
    """
    if not isinstance(layers, (list, tuple)) or not layers or not all(
            isinstance(item, Mapping) for item in layers):
        raise ValueError("layers lists the upper layers from L1 up, one object each")
    structure = LoopStructure.all_free()
    for index, settings in enumerate(layers, 1):
        structure = level(index, settings, structure)
    return structure


def layer_operations(structure: LoopStructure, path: str = "") -> list[str]:
    """Where ``structure`` selects a layer operation, at any depth.

    The registered ``layer`` object, and the ``layer.*`` operations of a
    layer's own cycle (:mod:`multivac_rsi.loop_operations.stack`): none of them runs
    without the stack a layer run hands it.
    """
    found: list[str] = []
    for position, ops in structure.operations.items():
        for op in ops:
            plugin = str(op.plugin or "").strip()
            name = plugin.split("=", 1)[0].strip()
            target = plugin.split("=", 1)[-1].replace(" ", "")
            where = f"{path}{position.value}:{op.name}"
            if (name == "layer" or name.startswith("layer.")
                    or target.endswith("multivac_rsi.loop_operations.layer:layer")
                    or target.startswith("multivac_rsi.loop_operations.stack:")):
                found.append(where)
            if op.newloop is not None:
                found.extend(layer_operations(op.newloop, where + "/"))
    return found


def nested_cycle(structure: LoopStructure) -> LoopStructure:
    """The cycle of the layer below the one ``structure`` describes."""
    return _one(structure, Position.CHANGE).newloop


def own_level(structure: LoopStructure) -> LoopStructure:
    """This layer's level alone: the declaration with the cycle below elided.

    The declaration nests every layer, which is what makes ``depth`` the number
    of layers and is what a run records. A layer **run** executes only its own
    level: the lap of the layer below is walked in the layer below's own
    process, by its own Agent, so running the nested cycle here would execute
    somebody else's lap in the wrong process. It is therefore replaced by
    :meth:`LoopStructure.empty`, and what the lower run produced arrives
    through ``available`` -- which is the whole reason ``available`` exists.

    :meth:`LoopStructure.empty` and **not** :meth:`LoopStructure.all_free`, and
    the difference is the point: the elided cycle is not one whose Agent is
    free here, it is one this process says nothing about because somebody else
    is walking it. Declaring it the Agent's would be false rather than merely
    uninformative. :func:`declare` reaches for ``all_free`` for the base run's
    cycle for exactly the opposite reason -- that Agent does act there.

    Both come out of :func:`level`, so the declaration and what is executed
    cannot drift from each other.
    """
    nested = _one(structure, Position.CHANGE)
    return LoopStructure(
        operations={Position.CHANGE: (replace(nested, newloop=LoopStructure.empty()),),
                    Position.EXPERIMENT_TO_OBSERVE: (boundary_operation(structure),)},
        available=structure.available, note=structure.note)


def boundary_operation(structure: LoopStructure) -> Operation:
    """The operation a layer performs at its round boundary."""
    return _one(structure, Position.EXPERIMENT_TO_OBSERVE)


def _one(structure: LoopStructure, position: Position) -> Operation:
    rows = structure.at(position)
    if len(rows) != 1:
        raise ValueError("a layer's cycle holds exactly one operation at " + position.value
                         + "; build it with multivac_rsi.loop_operations.layer.declare")
    if position is Position.CHANGE and rows[0].newloop is None:
        raise ValueError("a layer's change fill holds the newloop of the cycle below it")
    return rows[0]


# ------------------------------------------------- the projection upward (see_upper)
def configure_upper_declared(settings: Mapping[str, Any]) -> bool:
    """Whether this layer may propose an edit of the cycle above it."""
    return bool(settings.get("configure_upper", DEFAULT_CONFIGURE_UPPER))


def proposal_refusal(ops: Sequence[Mapping[str, Any]], *,
                     withheld: Sequence[str] = ()) -> tuple[str, str] | None:
    """Why this proposal cannot be written at all, asked from the ops alone.

    The half of :func:`~multivac_rsi.loop_operations.stack.check_layer_structure` that
    needs no structure: clause one, which takes ``set_options`` at the two
    activation positions and refuses every other operation and address --
    "a layer never edits its own structure", and a proposal from below is not
    the exception to that (the exception is who may *commit* one). Asked here so
    an operation that could never be committed is refused in the author's own
    reply, at the author's own round, which is the discipline every other patch
    in :mod:`multivac_rsi.loop_patch` is held to.

    The other three clauses compare whole structures and are asked by the layer
    above, which has the cycle; the layer below holds a redacted projection and
    cannot apply a patch to it.

    ``withheld`` is the projection's own list of what it hid, and the rule is
    asked of the **top-level** keys of a merge, because that is the granularity
    at which a value is replaced: ``set_options`` does ``options[key] = value``,
    so naming ``activation`` replaces the whole selection and every sub-value
    inside it, including the ones the projection hid, which revert to whatever
    the factory defaults to. Checking only the paths the merge spells out would
    let exactly that through -- the same hole as a removal, from the other
    direction. So a merge key is refused when a withheld address is that key or
    anything under it.
    """
    from multivac_rsi.loop_operations.stack import ACTIVATION, AGENT_ACTIVATION
    from multivac_rsi.loop_structure import Position

    from multivac_rsi.loop_operations.stack import PATCHABLE

    positions = {f"{Position.OBSERVE_TO_CHANGE.value}:{ACTIVATION}": ACTIVATION,
                 f"{Position.CHANGE.value}:{AGENT_ACTIVATION}": AGENT_ACTIVATION}
    allowed = set(positions)
    hidden = set(withheld or ())
    for index, op in enumerate(ops or ()):
        if op.get("op") != "set_options" or op.get("at") not in allowed:
            return ("not_allowed",
                    f"op {index}: a proposal takes set_options at "
                    + " or ".join(sorted(allowed))
                    + f"; {op.get('op')} at {op.get('at')!r} would edit the cycle above rather than "
                      "its activation, and no author may do that")
        for key in dict(op.get("merge") or {}):
            prefix = f"{op.get('at')}/{key}"
            hit = next((address for address in sorted(hidden)
                        if address == prefix or address.startswith(prefix + ".")), None)
            if hit is not None:
                return ("withheld",
                        f"op {index}: setting {key} replaces it whole, and {hit} was withheld from "
                        "the projection you were shown -- the value you cannot read would be "
                        "replaced by whatever this layer's plugin defaults to. Propose a key whose "
                        "value you were shown")
        # The two static halves of clause four. ``set_options`` replaces an
        # option's value whole, so the merge carries complete values: the key
        # list is a table and the values load, both without the cycle.
        plugin = positions[op.get("at")]
        merge = dict(op.get("merge") or {})
        removes = {str(key) for key in op.get("remove") or ()}
        stray = removes - PATCHABLE[plugin]
        if stray:
            return ("not_allowed", f"op {index}: {plugin} takes "
                    + ", ".join(sorted(PATCHABLE[plugin])) + "; not " + ", ".join(sorted(stray)))
        if removes:
            # A removal's effect is not in the patch. The four clauses accept
            # one -- clause three strips both option sets before comparing and
            # clause four asks ``load_activation(None)``, which defaults to the
            # schedule policy at every round -- so removing is a silent reset to
            # a value this layer was never shown. What a proposal asks for has
            # to be readable in the proposal.
            return ("not_allowed", f"op {index}: a proposal sets a value and does not remove one. "
                    + "Removing " + ", ".join(sorted(removes)) + " leaves the platform's default "
                    "in place, which is a value you were not shown; propose the value you want "
                    "instead")
        unknown = set(merge) - PATCHABLE[plugin]
        if unknown:
            return ("not_allowed", f"op {index}: {plugin} takes "
                    + ", ".join(sorted(PATCHABLE[plugin])) + "; not " + ", ".join(sorted(unknown)))
        try:
            if plugin == ACTIVATION and "activation" in merge:
                load_activation(merge["activation"])
            elif plugin == AGENT_ACTIVATION:
                check_settings(merge, plugin)
        except (ValueError, TypeError) as error:
            return ("invalid", f"op {index}: {plugin}: {error}")
    return None


def see_upper_declared(settings: Mapping[str, Any]) -> bool:
    """Whether these layer settings ask for a projection of the layer above."""
    return bool(settings.get("see_upper", DEFAULT_SEE_UPPER))


def lower_wants_upper_view(declaration: LoopStructure) -> bool:
    """Whether the layer below the one ``declaration`` describes asked to see upward.

    Read from this layer's own declaration, which nests the layer below it: its
    boundary operation's options **are** that layer's settings
    (:func:`level` puts :func:`check_settings` there). So the upper gets the
    configured value and needs nothing on the wire from the run it would be
    describing.

    False for L1, whose nested cycle is the base run's: L0 is the agent-driven
    base task, not a layer, so it has no layer settings and no switch. What it
    receives from above is :func:`~multivac_rsi.layer_link.base_notice`, which this
    does not change.
    """
    try:
        below = nested_cycle(declaration)
        return see_upper_declared(boundary_operation(below).options or {})
    except (ValueError, AttributeError):
        return False


#: What a string must not look like to be given in a projection. A path and an
#: unexpanded ``{site:`` marker were the first rule; **they are not enough**, and
#: the review said why: most expanded site values are not paths. A URL, a
#: hostname, a domain or a registry address all answer False to
#: ``Path.is_absolute``, so a control endpoint written into an operator-supplied
#: option would have gone out verbatim -- which §2.1's "no control endpoints" is
#: exactly about.
_HOSTLIKE = re.compile(
    r"(://)"                                     # any scheme
    r"|(^[\w.-]+:\d{2,5}(/|$))"                   # host:port
    r"|(^\d{1,3}(\.\d{1,3}){3}$)"                 # a bare IPv4
    r"|(^[\w-]+(\.[\w-]+){1,}$)")                 # a dotted name (a domain or a host)


def _is_withheld(value: str, run_dir: Path | None) -> bool:
    """Whether a string is one the projection replaces rather than gives.

    A site value ``bind_values`` already expanded, a path, something shaped
    like an endpoint, or a string naming this run's own directory. The key
    whitelist is not load-bearing on its own because of this, and neither is
    this screen on its own: an operator-supplied option can carry any of them,
    so the projection applies both and omits what it cannot place.

    ``run_dir`` is this run's directory, and the name says so: it used to be
    called ``run_root`` and be ``run_dir.parent``, which for a layer child is
    ``children/<id>``, not the runs root -- the name and the value disagreed,
    and an absolute path was already refused by the clause above it, so the
    test was doing nothing. Now it means what it says.
    """
    text = str(value)
    if "{site:" in text:
        return True
    if _HOSTLIKE.search(text):
        return True
    try:
        if Path(text).is_absolute():
            return True
    except (OSError, ValueError):
        return True
    return run_dir is not None and str(run_dir) in text


def activation_parameters(spec) -> tuple[str, ...] | None:
    """The keywords the selected activation plugin declares, or None if unresolvable.

    ``load_activation`` hands an activation's options to the factory as
    keywords, so the factory's own signature is the list of parameters that
    selection has -- and anything else in the options is a key nobody declared.
    Read here so the projection can pass **only** declared parameters: the
    review's must-fix, because whitelisting the whole ``activation`` key let any
    operator-written keyword through and the value screen alone was never meant
    to carry that weight.

    None rather than an empty tuple when the plugin cannot be resolved: those
    are different, and the caller withholds every option for a plugin it cannot
    ask (fail closed), while a plugin that declares nothing has nothing to give.
    """
    import inspect
    spec = dict(spec or {})
    name = spec.get("plugin")
    if not isinstance(name, str) or not name:
        return None
    factory = BUILTIN_ACTIVATIONS.get(name)
    if factory is None:
        try:
            from multivac_rsi.plugin_reference import resolve
            entry, = resolve(ACTIVATION_GROUP, (name,),
                             missing="layer activation plugin is not registered")
            factory = entry.load()
        except Exception:  # noqa: BLE001 - unresolvable is "withhold", never a raise here
            return None
    try:
        parameters = inspect.signature(factory).parameters.values()
    except (TypeError, ValueError):
        return None
    return tuple(p.name for p in parameters
                 if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))


def _project_value(value, *, run_dir: Path | None, where: str, withheld: list, allowed=None):
    """One option value, with ``allowed`` naming the keys of a mapping that may pass.

    ``allowed`` None means every key of this mapping may pass (its values are
    still screened); a tuple means only those, and the rest are withheld by
    name. That is how an activation's options are held to the parameters its
    plugin declares.
    """
    if isinstance(value, str):
        if _is_withheld(value, run_dir):
            withheld.append(where)
            return WITHHELD
        return value
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if allowed is not None and str(key) not in allowed:
                withheld.append(f"{where}.{key}")
                out[str(key)] = WITHHELD
                continue
            out[str(key)] = _project_value(item, run_dir=run_dir, where=f"{where}.{key}",
                                           withheld=withheld)
        return out
    if isinstance(value, (list, tuple)):
        return [_project_value(item, run_dir=run_dir, where=f"{where}[{index}]",
                               withheld=withheld)
                for index, item in enumerate(value)]
    return value


def _project_activation(value, *, run_dir: Path | None, where: str, withheld: list):
    """An ``activation`` option: the selection name, and only declared parameters.

    The selection stays, because which policy reviews this run is the point of
    showing the cycle at all. Its options are held to
    :func:`activation_parameters`; a plugin that cannot be resolved has **all**
    of its options withheld, since the projection cannot tell what they are.
    """
    if not isinstance(value, Mapping):
        return _project_value(value, run_dir=run_dir, where=where, withheld=withheld)
    declared = activation_parameters(value)
    out = {}
    for key, item in value.items():
        if str(key) == "plugin":
            out["plugin"] = _project_value(item, run_dir=run_dir, where=f"{where}.plugin",
                                           withheld=withheld)
        elif str(key) == "options":
            out["options"] = _project_value(item, run_dir=run_dir, where=f"{where}.options",
                                            withheld=withheld, allowed=declared or ())
        else:
            withheld.append(f"{where}.{key}")
            out[str(key)] = WITHHELD
    return out


def project_structure(structure: LoopStructure, *, run_dir: Path | None = None) -> tuple[dict, list]:
    """The cycle as a layer below may see it, and what was withheld from it.

    Selections are kept **verbatim**: a ``package:library:...`` selection names
    a module inside a task package, not a file path, and reducing selections to
    bare names would leave a layer knowing that its reviewer runs an operator
    but not which one -- which is the whole of the design page's first row.

    Option values are another matter. ``to_dict`` carries every operation's
    options, and an activation plugin's options are whatever an operator wrote:
    :func:`load_activation` hands them to the factory as keywords and resolves
    an unregistered name through ``plugin_reference``, so a path or an expanded
    ``{site:...}`` value can appear there -- and that is also one of the two
    option sets the layer above may ``set_options`` into. So the rule **fails
    closed**: only the keys below are given, anything else is replaced with
    :data:`WITHHELD`, and a given value is replaced too when
    :func:`_is_withheld` says so.

    The withholding is **visible**: the second return value lists every place
    one happened, so a reader can tell "an option you may not see" from "no
    option" -- the distinction a silent drop destroys.

    One whole subtree is replaced rather than projected: a ``placement:
    process`` newloop, which carries the cycle of the run **below** the layer
    being projected. That is the reader's own level, its boundary operation's
    options are the reader's own settings handed back, and it says nothing
    about the reader's reviewer.
    """
    from multivac_rsi.loop_operations.stack import ACTIVATION, AGENT_ACTIVATION
    projected = {ACTIVATION: ("activation",),
                 AGENT_ACTIVATION: ("max_turns_per_activation", "activation_timeout_s")}
    withheld: list = []

    def walk(node: Mapping, path: str) -> dict:
        out = dict(node)
        positions = {}
        for position, rows in (node.get("positions") or {}).items():
            if isinstance(rows, Mapping):
                positions[position] = dict(rows)
                continue
            projected_rows = []
            for row in rows:
                row = dict(row)
                name = str(row.get("plugin") or row.get("name") or "")
                allowed = projected.get(name.split("=", 1)[0].strip(), ())
                options = {}
                for key, value in (row.get("options") or {}).items():
                    where = f"{path}{position}:{row.get('name')}/{key}"
                    if key not in allowed:
                        withheld.append(where)
                        options[key] = WITHHELD
                        continue
                    if key == "activation":
                        options[key] = _project_activation(value, run_dir=run_dir, where=where,
                                                           withheld=withheld)
                    else:
                        options[key] = _project_value(value, run_dir=run_dir, where=where,
                                                      withheld=withheld)
                if row.get("newloop") is not None and row.get("placement") == "process":
                    # The cycle of the run **below** the layer this projects --
                    # which is the reader's own level, and at depth 3 its own
                    # level and the one under that. It says nothing about the
                    # reader's reviewer, and its boundary operation's options
                    # are the reader's own settings handed back. So it is
                    # replaced rather than projected: a record of another run's
                    # cycle is exactly what `require_total` treats it as.
                    row["newloop"] = WITHHELD
                    if row.get("options"):
                        row["options"] = WITHHELD
                    projected_rows.append(row)
                    continue
                if row.get("options") is not None:
                    row["options"] = options
                if row.get("newloop") is not None:
                    row["newloop"] = walk(row["newloop"], f"{path}{row.get('name')}/")
                projected_rows.append(row)
            positions[position] = projected_rows
        out["positions"] = positions
        return out

    return walk(structure.to_dict(), ""), withheld


def _proposal_refused(code: str, reason: str) -> dict:
    """One shape for every reason a proposal is not held (§2.5 of the design page)."""
    return {"proposed": False, "code": code, "reason": reason}


def upper_projection(coordinator) -> dict:
    """What the layer below ``coordinator`` may see of it: a value, never a path.

    Built here, in the process that owns the data, because the only thing that
    travels upward today is :meth:`~multivac_rsi.layer_link.LayerLink.status` -- a
    layer has ``await`` and ``turn_end`` upward and nothing else -- so a
    projection cannot be pulled. It rides the release the upper performs
    anyway, which makes it as fresh as the **last boundary** rather than as
    fresh as the read: it is the state of the layer that reviewed this round.

    Never in it: a held-out value, an instance fingerprint, a private result,
    any file path, run dir or control endpoint, a split's members, or this
    layer's view of any other layer or attempt.
    """
    run_dir = None
    try:
        run_dir = Path(coordinator.host.run_dir)
    except (AttributeError, TypeError):
        pass
    from multivac_rsi.loop_patch import digest

    loop, withheld = project_structure(coordinator.executed, run_dir=run_dir)
    head = None
    chain = getattr(coordinator, "structure_chain", None)
    if chain is not None:
        try:
            head = chain.current()
        except OSError:  # a chain whose log cannot be read names no version
            head = None
    profile = coordinator.profile
    agents_md = None
    try:
        root = profile.root() / "harness" / profile.engine / "profile"
        agents_md = (root / "AGENTS.md").read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 - any unbound workspace or missing file is "not yet"
        agents_md = None
    config = getattr(coordinator.host, "run_config", None)
    goal = None
    if config is not None:
        try:
            from multivac_rsi.run_config import thaw_json
            goal = (thaw_json(config.agent).get("inventory") or {}).get("goal")
        except Exception:  # noqa: BLE001 - a config shape without a goal is not an error
            goal = None
    return {
        "level": getattr(coordinator, "level", coordinator.index),
        "loop": loop,
        # The harness is the apparatus that scores the run below, so it is
        # visible (§七 §2.3①) and not proposable. Its text goes out verbatim:
        # the rule that no held-out value is written into it is the operator's,
        # the same rule as for a goal. An upper layer's harness may have been
        # rewritten by the layer above it, so "operator-written" is not always
        # true of it; what makes that safe is that no layer can see a held-out
        # value either -- the Host holds them.
        "harness": {"engine": profile.engine, "version": profile.version,
                    "files": list(profile.files), "agents_md": agents_md},
        # None means "not readable in this process", which is below the design
        # page's ceiling of names and sizes and never above it: the member list
        # is itself part of the answer, and reading it needs the site profile,
        # which a layer run does not hold. Recording the sizes at launch is the
        # way to fill this in without lowering the ceiling.
        "splits": None,
        "goal": goal if isinstance(goal, str) else None,
        # A pointer, not a copy. The part already disclosed under the feedback
        # policy is already in this run's own updates, and copying it here would
        # be a second disclosure surface that can drift from the policy -- which
        # is what "see_upper is not a bypass of the feedback policy" forbids.
        "evaluation_of_me": {"where": "your own updates",
                             "note": "what the layer above has told you about your rounds is in the "
                                     "platform notices you already received; this projection adds "
                                     "nothing to it."},
        "withheld_option_keys": sorted(withheld),
        # The version and digest of the cycle this layer **walks**. The digest is
        # taken from that cycle and not from the chain head, which can differ:
        # a revived run walks what its configuration compiles and records only
        # an event saying so, so until the next chain row the head names a cycle
        # that is not in effect -- and a proposal written against it would be
        # refused as a conflict by the side that compares ``digest(executed)``.
        # Deliberately not the digest of ``loop`` above either: that one is
        # redacted -- values withheld, the process newloop replaced whole -- so
        # digesting it would name a structure nobody runs, and it cannot even be
        # parsed. A proposal's ``base_version`` is this digest, which is the
        # only reason it travels.
        "cycle_version": (head or {}).get("version"),
        "cycle_digest": digest(coordinator.executed),
        # Answers to what this layer below proposed, carried down on the channel
        # that already brings the projection: the second half of the receipt
        # pair, so the proposing run records the verdict in its own journal
        # rather than only this one.
        "proposal_answers": [dict(answer) for answer in getattr(coordinator, "proposal_answers", ())],
    }


# ----------------------------------------------------------- harness versions
def _read_harness(path: Path) -> dict[str, str]:
    return {name: (Path(path) / name).read_text(encoding="utf-8") for name in harness_files(path)}


def harness_diff(old: Path | None, new: Path, *, limit: int = 20000) -> str:
    before = _read_harness(old) if old is not None else {}
    after = _read_harness(new)
    lines: list[str] = []
    for name in sorted(set(before) | set(after)):
        lines += difflib.unified_diff(before.get(name, "").splitlines(), after.get(name, "").splitlines(),
                                      "a/" + name, "b/" + name, lineterm="")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit] + f"\n... [{len(text) - limit} more chars]"


def _assert_no_symlink_chain(base: Path, rel: PurePosixPath | str | None = None) -> Path:
    """Resolve ``base / rel`` while refusing any symlink along the chain."""
    cursor = Path(base)
    if cursor.is_symlink():
        raise ValueError(f"path cannot be a symlink: {cursor}")
    if rel is None:
        return cursor
    rel_path = PurePosixPath(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"invalid relative workdir: {rel}")
    for part in rel_path.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"path component cannot be a symlink: {cursor}")
    return cursor


class HarnessVersions:
    """Append-only versions of the harness this layer gives its lower layer."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.log = self.root / "versions.jsonl"
        self._lock = threading.Lock()

    def records(self) -> list[dict]:
        if not self.log.is_file():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def path(self, version: str) -> Path:
        if not isinstance(version, str) or not version.startswith("v") or not version[1:].isdigit():
            raise LayerError("a version is named like v003", "invalid")
        path = self.root / version
        if not path.is_dir():
            raise LayerError("unknown harness version: " + version, "invalid")
        return path

    def current(self) -> dict | None:
        records = self.records()
        return records[-1] if records else None

    def add(self, source: Path, *, round_: int, kind: str, note: str, author: str, reverts: str | None = None,
            apply: Callable[[Path, str], Any] | None = None) -> dict:
        """Record a version; ``apply(path, version)`` must succeed before it is logged."""
        from multivac_rsi.artifacts import path_identity
        harness_files(source)
        with self._lock:
            records = self.records()
            version = f"v{len(records):03d}"
            target = self.root / version
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                # A version whose application failed earlier keeps its files aside.
                target.rename(target.with_name(f"{version}.unapplied-{int(_now())}"))
            shutil.copytree(source, target, ignore=shutil.ignore_patterns(".*"))
            files = harness_files(target)
            if apply is not None:
                apply(target, version)
            record = {"schema_version": LAYER_SCHEMA, "version": version, "round": round_, "kind": kind,
                      "note": scrub(str(note))[:4000], "author": author, "files": files,
                      "sha256": path_identity(target)["sha256"], "parent": records[-1]["version"] if records else None,
                      "at": _now()}
            if reverts is not None:
                record["reverts"] = reverts
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


# ------------------------------------------------------------- the engine
def lower_is_another_layer(structure) -> bool:
    """Whether what runs below this layer is another layer, or the base task.

    Read from the declaration, which is the only thing that says: a layer's own
    run looks the same from below whichever walks it, so the nesting is what
    distinguishes "a layer is under me" from "the agent-driven base task is
    under me".

    One function because there were two algorithms. This one answered for a
    layer built from a configuration; ``_restack`` answered for a layer that had
    just rebuilt its declaration from an edited stack tree, by counting that
    tree's rows. The two agree -- for a root-is-top stack the rows are the
    layers plus the root, and for a platform-hosted one they are the layers
    below plus the root, and both come out at the declared depth -- but they
    agreed by arithmetic that holds in two host modes, not by construction. A
    third host mode, or a tree that counts a row the declaration does not, would
    have separated them silently, and the thing they disagree about decides
    whether a committed loop is applied or carried down and lost.
    """
    return not nested_cycle(structure).is_agent_driven


class LayerDriverSyncError(RuntimeError):
    """Unrecoverable managed-Driver sync or served-child refresh failure at a layer boundary."""


def _is_healthy_reload_error(error: BaseException) -> bool:
    healthy = getattr(error, "service_healthy", None)
    if healthy is not None:
        return bool(healthy)
    return isinstance(error, ValueError)


class LayerCoordinator:
    """One upper layer Lk, driving the declaration :func:`declare` produced.

    It starts the lower layer run once, follows its boundaries, waits for the
    layer above (when there is one) to release each boundary first, and then
    executes **one lap of its own cycle** through
    :class:`~multivac_rsi.loop_runner.LoopRunner`: the structure
    :func:`~multivac_rsi.loop_operations.stack.compile_stack` makes of the
    declaration, whose registered ``layer.*`` operations are handed this
    coordinator as the ``stack`` service (:data:`StackService`). The waiting
    for the layer above, the activation policy, the Agent's activation, the
    release of the lower run (a ``placement: process`` newloop) and the record
    are each one step of that lap.

    Everything about **this layer** comes out of ``structure``: the cycle below
    it, whether that cycle is another layer or the agent-driven base run, and
    its own algorithm settings. What is passed beside it is the run's wiring --
    the child-run service, the workspace, the Agent's harness profile, the link
    upwards, whether the lower run is open to ssh and how often to poll it.
    """

    def __init__(self, host, *, structure: LoopStructure, index: int, service, lower_harness: Path,
                 workspace: Path, profile, link, propagate_up: bool = True, lower_ssh: bool = True,
                 final_review: bool = True, poll_s: float = 10.0, lower_object: str = "",
                 level: int | None = None, origin: int = 0):
        self.host, self.index, self.service = host, index, service
        #: This layer's number under the declared origin, and that origin's own
        #: absolute index. The acceptance criterion reads **L0**, so the layer
        #: it reads is the one numbered 0 and everything below it is negative:
        #: a two-high stack accepted at its top is L0 over L-1. ``index`` stays
        #: absolute, because it is the stack's height -- what a nesting count
        #: and a configuration's ``layers`` array are counted in.
        self.level = index if level is None else int(level)
        self.origin = int(origin)
        self.structure = structure
        self.settings = dict(boundary_operation(structure).options)
        #: The improvement object of the cycle below, which ``ObjectKind.LOOP``
        #: requires in order to be a declaration rather than a mechanism. The
        #: layer's own settings are asked first, because naming it is the
        #: layer's statement about what it improves; the argument is what the
        #: task plugin could work out on its behalf. Empty when neither says,
        #: and then a loop cannot be committed at all.
        self.lower_object = str(self.settings.get("lower_object") or lower_object or "")
        self.lower_is_layer = lower_is_another_layer(structure)
        #: What the run below walks in its rounds, as that run itself reports it
        #: through ``LayerLink.status`` (``layer_link.CYCLE_KINDS``). Not
        #: readable from this layer's declaration: :func:`declare` gives the
        #: base cycle ``all_free`` whether an Agent session or the platform's
        #: loop runner walks it, which is the whole reason the lower run says.
        #: ``None`` until a status has been observed.
        self.lower_cycle: str | None = None
        #: The structure the configured loop below is walking, as its own
        #: status reports it: version, digest and the declaration. What a
        #: patch is written against; ``None`` until observed.
        self.lower_structure: dict | None = None
        self.policy = load_activation(self.settings.get("activation"))
        self.upper_write_gap = int(self.settings.get("upper_write_gap", DEFAULT_UPPER_WRITE_GAP))
        #: Consecutive boundaries of this layer's at which a write from the layer
        #: above took effect. Under a working bound this never exceeds
        #: ``upper_write_gap``; a larger value is the bound leaking, which is what
        #: this field is for. It is not the starvation reading -- see
        #: ``upper_overwrites`` / ``boundaries_held`` for that.
        self.upper_sourced_streak = 0
        #: This layer's boundaries overwritten from above, and how many it has
        #: had. Two flat scalars rather than a ratio, so neither is derived and
        #: both can be read against the bound.
        self.upper_overwrites = 0
        self.boundaries_held = 0
        self.max_turns = int(self.settings.get("max_turns_per_activation", DEFAULT_MAX_TURNS))
        self.activation_timeout_s = float(self.settings.get("activation_timeout_s",
                                                            DEFAULT_ACTIVATION_TIMEOUT_S))
        self.on_upper_exhausted = str(self.settings.get("on_upper_exhausted", DEFAULT_ON_UPPER_EXHAUSTED))
        self.escalate_after_absorptions: int | None = self.settings.get("escalate_after_absorptions")
        _raw_unprod = self.settings.get("max_unproductive_wall_s")
        self.max_unproductive_wall_s: float | None = None if _raw_unprod is None else float(_raw_unprod)
        self._idle_absorptions: list[dict[str, Any]] = []
        self._idle_absorption_anchor_submits: int | None = None
        self._last_progress_mono: float = time.monotonic()
        self._last_progress_rounds: int = 0
        self.lower_harness = Path(lower_harness)
        self.workspace, self.profile, self.link = Path(workspace), profile, link
        self.propagate_up, self.lower_ssh = propagate_up, lower_ssh
        self.final_review, self.poll_s = final_review, poll_s
        # How often an open activation looks up from its deadline to see
        # whether the run it is reviewing is still there. The lower run is
        # polled this often anyway, so this adds no work.
        self._watch_s = min(max(float(poll_s), 0.01), 30.0)
        self.root = host.run_dir / "control/layer"
        self.versions = HarnessVersions(self.root / "versions")
        # A decision is a first-class improvement object, so it is recorded in
        # the version ledger and not in a side file of its own. One read of
        # ``objects/decisions.jsonl`` answers whether a decision was actually
        # made; ``activations.jsonl`` could not, because a stall and a
        # deliberate pass were identical in it.
        self.ledger = VersionLedger(self.root / "objects")
        self.activations: list[dict] = []
        self.current: dict | None = None
        self.rounds: list[dict] = []
        self.handled_round = 0
        #: The last idle boundary of the run below this layer handled
        #: (``multivac_rsi.idle_boundary``), and the one being handled now: its
        #: facts, read by the activation's brief and the activation policy.
        self.handled_seq = 0
        self._idle: dict | None = None
        #: The base run's rounds since its best (``since_best`` in its link status).
        self.lower_since_best: dict | None = None
        self.lower_best_candidate_weights: dict | None = None
        self.lower_id: str | None = None
        self.lower_result: dict | None = None
        self.lower_resumed: bool = False
        self.resume_force_takeover: bool = False
        self.resume_extend_wall_hours: float | None = None
        self.resume_extend_attempts: int | None = None
        self.finished = False
        self.own_updates: list[dict] = []
        self.runner = None
        self._seen_propagations: set[str] = set()
        self._delivered: set[str] = set()
        self._failed_driver_syncs: set[tuple[int, str]] = set()
        self.fatal_error: BaseException | None = None
        self._cond = threading.Condition()
        #: Serialises taking a history snapshot with writing it (:meth:`_write_history`). Taken before
        #: ``_cond``, never while holding it.
        self._history_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        #: The cycle this layer executes at each boundary: registered layer
        #: operations around its lower run as a process newloop. Compiled from
        #: the declaration, versioned in ``loop/structures`` from the start.
        from multivac_rsi.loop_operations.stack import LowerRun, compile_stack
        self.executed = compile_stack(structure, index=index, propagate_up=propagate_up)
        self.lower_run = LowerRun(self)
        self.structure_chain = None
        #: A proposal from the layer below, collected at a boundary and waiting
        #: for this layer's Agent to commit or refuse it (``configure_upper``).
        self.pending_proposal = None
        #: Answers to proposals, until the next projection carries them down.
        self.proposal_answers = []
        #: Set by ``layer.await_above`` when the boundary was given up before
        #: the layer above released it: nothing is released or recorded then.
        self.abandoned = False
        self._released_round: int | None = None
        self._released_seq: int | None = None
        #: The driver lease on the run below (``child_runs``, "Owner and
        #: driver"): claimed at the first boundary; and the relay this layer
        #: lends it to, in the ``driver_relay`` fixture mode.
        self._claimed = False
        self.relay = None
        #: Executes ``insert_layer`` / ``remove_layer`` on this run's own lower
        #: run (``multivac_rsi.stack_host.StackEditor``); None where the run
        #: configuration declares no ``stack``.
        self.stack_editor = None
        #: The harness version each lower run this layer drove last ran.
        self._lower_versions: dict[str, str] = {}
        #: ``legacy`` (root-is-top: this layer is the top) or ``platform``
        #: (a stack host above the top layer, with no Agent).
        self.host_mode = "legacy"
        self._current_boundary_seq: int | None = None
        self._finish_interrupt = threading.Event()
        self._degraded = False
        self._degraded_reason: str | None = None
        self._checkpoint_pinner: Callable[[], dict[str, Any] | None] | None = None
        self._pre_activation_checkpoint: dict[str, Any] | None = None
        self._fresh_session_recovery: bool = False
        if link is not None:
            link.index = index
            link.rounds_source = lambda: list(self.rounds)

    def set_checkpoint_pinner(self, pinner: Callable[[], dict[str, Any] | None] | None) -> None:
        """Register the callback that pins and verifies the pre-activation native checkpoint."""
        with self._cond:
            self._checkpoint_pinner = pinner

    def set_fresh_session_recovery(self, enabled: bool) -> None:
        """Allow open uncommitted activations beyond the first to recover via a fresh session."""
        with self._cond:
            self._fresh_session_recovery = bool(enabled)

    @property
    def lower_has_loop_object(self) -> bool:
        """Whether the level below has a declared cycle this layer can write.

        **Refuse by whether the object exists, not by depth.** Three things can
        stand below a layer and only one of them has no cycle of its own:

        * a configured loop -- the structure the platform's loop runner walks;
        * another layer -- its own declared cycle, the same kind of structure,
          which is what "a layer improves the algorithm of the layer below it"
          means;
        * an Agent session working the base task -- nothing declared, so there
          is no loop object to write.

        So this is an ``or`` where it used to be ``not ... and``: a layer below
        was refused on the grounds that a committed loop would be carried down
        and never applied, and the uniform-edit design makes it applied
        instead.

        ``lower_cycle`` cannot tell the second case from the third by itself.
        ``layer_link.CYCLE_KINDS`` has two values, ``agent_session`` and
        ``configured_loop``, and a layer's own run reports ``agent_session``
        because a layer does have an Agent. What separates them is the
        declaration, which is what :attr:`lower_is_layer` reads -- so the
        declaration is load-bearing here and not a convenience.
        """
        return self.lower_is_layer or self.lower_cycle == "configured_loop"

    # ---- lifecycle
    def _runner(self, structure: LoopStructure):
        from multivac_rsi.loop_operations.stack import STACK_SERVICE, process_newloop
        from multivac_rsi.loop_runner import PROCESS_CYCLES, LoopRunner
        return LoopRunner(structure, run_dir=self.host.run_dir,
                          services={STACK_SERVICE: self, "layer_engine": self,
                                    PROCESS_CYCLES: {process_newloop(structure).name: self.lower_run}})

    def _restore_prior_history(self) -> None:
        """Restore recorded rounds/activations/handled_round when resuming an upper layer."""
        history_path = self.root / "history.json"
        if history_path.is_symlink() or not history_path.is_file():
            return
        try:
            saved = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(saved, dict):
            return
        if not self.rounds and isinstance(saved.get("rounds"), list):
            self.rounds = [dict(r) for r in saved["rounds"] if isinstance(r, Mapping)]
        if not self.activations and isinstance(saved.get("activations"), list):
            self.activations = [dict(a) for a in saved["activations"] if isinstance(a, Mapping)]
        handled = saved.get("handled_round")
        if isinstance(handled, int) and not isinstance(handled, bool) and handled > self.handled_round:
            self.handled_round = handled

    def start(
        self,
        adopt: Mapping[str, Any] | None = None,
        *,
        force_takeover: bool | None = None,
        extend_wall_hours: float | None = None,
        extend_attempts: int | None = None,
    ) -> "LayerCoordinator":
        # Resolved before the lower layer starts: an operation nobody installed
        # must fail before a stack has spent anything.
        host_opts = getattr(self.host, "resume_options", None)
        if isinstance(host_opts, Mapping):
            if force_takeover is None and "force_takeover" in host_opts:
                force_takeover = bool(host_opts["force_takeover"])
            if extend_wall_hours is None and host_opts.get("extend_wall_hours") is not None:
                extend_wall_hours = host_opts["extend_wall_hours"]
            if extend_attempts is None and host_opts.get("extend_attempts") is not None:
                extend_attempts = host_opts["extend_attempts"]
        if force_takeover is not None:
            self.resume_force_takeover = bool(force_takeover)
        if extend_wall_hours is not None:
            self.resume_extend_wall_hours = float(extend_wall_hours)
        if extend_attempts is not None:
            self.resume_extend_attempts = int(extend_attempts)

        self.runner = self._runner(self.executed)
        existing_version = self.versions.current()
        if existing_version is not None:
            initial = existing_version
            self._restore_prior_history()
        else:
            initial = self.versions.add(self.lower_harness, round_=0, kind="initial", note="initial harness of L"
                                        + str(self.index - 1), author="config")
        self._mirror(initial)
        self.lower_id = self.lower_run.start(adopt=adopt)["lower_id"]
        self.host.trajectory_journal().append("layer_started", index=self.index, level=self.level,
                                              origin=self.origin, lower=self.lower_id,
                                              lower_version=initial["version"],
                                              depth=self.structure.depth,
                                              operations=sorted(self.runner.operations),
                                              **({"resumed_lower": True} if self.lower_resumed else {}))
        self.open_structure_chain()
        self._write_history()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"layer-L{self.level}")
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self.relay is not None:
            self.relay.close()
        if self.stack_editor is not None:
            self.stack_editor.close()
        self.service.close()

    def lower_record(self) -> dict:
        """The lower run's record, read now when the watch loop never saw it end.

        :meth:`close` sets ``_stop`` before it closes the child-run service,
        and that service then waits out the child's *own* finalization -- for a
        task run, the held-out evaluation of the candidate its Agent selected.
        So the watch thread can exit hours before the lower run ends. In
        ``ac001-val-ai4ai-double-20261109b`` it exited at 2026-11-09T17:04:56Z
        and the child completed at 2026-11-10T04:01:39Z having recorded
        ``ok: true`` / ``stop: selected`` and its held-out score, and the layer
        still sealed ``ok: false`` with ``lower`` all nulls, because
        ``lower_result`` was never set.

        Keeping the watch thread alive across that window is the wrong fix:
        what it does with a finished child is open a **final review**, and one
        opened after the upper Agent's session has ended holds for
        ``activation_timeout_s`` with nobody to answer it --
        :meth:`_lower_finished` carries that run. The record is on disk either
        way, so the verdict is read from it rather than from whether a thread
        was still awake.
        """
        if self.lower_result is not None or self.lower_id is None:
            return self.lower_result or {}
        try:
            record = self.service.get(self.lower_id).record()
        except (ChildRunError, KeyError):
            return {}
        self.lower_result = {key: record.get(key)
                             for key in ("state", "returncode", "result", "usage", "run_dir")}
        try:
            self.host.trajectory_journal().append(
                "layer_lower_finished", index=self.index, state=str(record.get("state") or ""),
                ok=(record.get("result") or {}).get("ok"), read_at="finalization")
        except OSError:
            # The verdict is the point here; a row the journal can no longer
            # take is not worth losing it over.
            pass
        return self.lower_result

    def _run(self) -> None:
        while not self._stop.wait(self.poll_s):
            try:
                child = self.service.get(self.lower_id)
                if child.state != "running":
                    self.lower_run.finish(child.record())
                    return
                try:
                    status = self.service.control(self.lower_id).call("status").get("layer") or {}
                except ChildRunError:
                    continue
                self._observe(status)
                boundary = status.get("boundary") or {}
                if (boundary.get("state") == "held" and boundary.get("kind") == "idle"
                        and int(boundary.get("seq") or 0) > self.handled_seq):
                    self._current_boundary_seq = int(boundary.get("seq") or 0) or None
                    self._idle_boundary(boundary)
                elif boundary.get("state") == "held":
                    b_round = int(boundary.get("round") or 0)
                    if b_round > self.handled_round:
                        self._current_boundary_seq = int(boundary.get("seq") or 0) or None
                        self._boundary(b_round)
                    elif b_round > 0 and b_round <= self.handled_round:
                        self._claim_driver(b_round)
                        self.release_lower(b_round)
                else:
                    self._maybe_escalate_unproductive_wall()
            except LayerDriverSyncError as error:
                self._fail_closed(error)
                return
            except Exception as error:  # noqa: BLE001 - keep following the lower layer
                self.host.trajectory_journal().append("layer_coordinator_error", index=self.index,
                                                      error_type=type(error).__name__)

    def _observe(self, status: Mapping) -> None:
        rounds = status.get("rounds")
        if isinstance(rounds, list):
            self.rounds = rounds
            if len(rounds) > self._last_progress_rounds:
                self._last_progress_rounds = len(rounds)
                self._last_progress_mono = time.monotonic()
        since = status.get("since_best")
        self.lower_since_best = dict(since) if isinstance(since, Mapping) else None
        weights = status.get("best_candidate_weights")
        self.lower_best_candidate_weights = dict(weights) if isinstance(weights, Mapping) else None
        cycle = status.get("cycle")
        if isinstance(cycle, str) and cycle:
            self.lower_cycle = cycle
        structure = status.get("structure")
        if isinstance(structure, Mapping) and structure.get("digest"):
            self.lower_structure = dict(structure)
        if not (self.propagate_up and self.lower_is_layer):
            return
        for item in status.get("propagations") or ():
            key = f"{item.get('origin')}:{item.get('version')}"
            if key in self._seen_propagations:
                continue
            self._seen_propagations.add(key)
            path = Path(item["path"])
            # The lower layer already runs this harness: it is the lower harness this layer edits and reverts next.
            record = self.versions.add(path, round_=self.handled_round, kind="propagated",
                                       note=item.get("note", ""), author=f"L{item.get('origin')}")
            self._mirror(record)
            self._propagate(path, item["version"], item.get("note", ""), origin=item.get("origin"))

    def _propagate(self, path: Path, version: str, note: str, *, origin) -> None:
        """A layer harness change from below also becomes this layer's harness and moves up."""
        files = self.profile.install(path, f"{origin}:{version}")
        self.own_updates.append({"source": f"propagated from L{origin}'s change to L{int(origin) - 1}",
                                 "version": f"L{origin}:{version}", "note": scrub(str(note))[:4000], "files": files,
                                 "agents_md": (path / "AGENTS.md").read_text(encoding="utf-8")[:NOTICE_HARNESS_CHARS]})
        self.host.trajectory_journal().append("layer_harness_installed", version=version, origin=origin,
                                              files=files, source="propagation")
        if self.link is not None:
            self.link.propagations.append({"origin": origin, "version": version, "path": str(path),
                                           "note": scrub(str(note))[:4000]})

    # ---- boundaries
    def _lower_running(self) -> bool:
        """Whether the run this layer is reviewing is still running.

        Unreadable counts as running: a hiccup in the child-run service must
        not be read as the lower run having died, which would close a live
        activation as undecidable.
        """
        try:
            return self.service.get(self.lower_id).state == "running"
        except Exception:  # noqa: BLE001 - the deadline still governs
            return True

    @property
    def driver_label(self) -> str:
        return "host" if self.host_mode == "platform" else f"L{self.level}"

    def adopt_lower(self, ref) -> str:
        """``ProcessCycle.start(adopt=...)``: drive a lower run somebody else started.

        A ``token`` beside the reference is the one its owner already lent the
        lease to (an inserted layer, ``multivac_rsi.stack_host``).
        """
        ref = dict(ref)
        token = ref.pop("token", None)
        return self.service.adopt(ref, token=token) if token else self.service.adopt(ref)

    def _claim_driver(self, round_: int) -> None:
        """Open the driver lease on the run below, once, while its boundary is held."""
        if self._claimed or not callable(getattr(self.service, "claim", None)):
            return
        self._claimed = True
        if getattr(self.service.get(self.lower_id), "adopted", False):
            # Only the owner opens a lease; an adopter drives on the one lent to it.
            return
        try:
            self.service.claim(self.lower_id, holder=self.driver_label)
        except ChildRunError as error:
            # A lower run from before driver leases does not know the op and is
            # driven tokenless, as it always was.
            self.host.trajectory_journal().append("layer_driver_claim_failed", index=self.index,
                                                  round=round_, code=error.code)

    def spawn_lower(self) -> str:
        """Resume an unfinished child if present, otherwise start a fresh lower run."""
        unfinished = find_unfinished_child(self.host.run_dir)
        if unfinished is not None and callable(getattr(self.service, "resume_child", None)):
            resumed = self.service.resume_child(
                unfinished["child_id"],
                force_takeover=self.resume_force_takeover,
                extend_wall_hours=self.resume_extend_wall_hours,
                extend_attempts=self.resume_extend_attempts,
            )
            self.lower_resumed = True
            self._claimed = False
            if self.link is not None and callable(getattr(self.link, "reattach", None)):
                self.link.reattach(reset_driver=True, released_round=self.handled_round, sync_rounds=True)
            self.host.trajectory_journal().append(
                "layer_lower_resumed",
                index=self.index,
                level=self.level,
                child_id=unfinished["child_id"],
                run_dir=str(unfinished["run_dir"]),
                socket=resumed.get("socket"),
            )
            return str(resumed["child_id"])
        current = self.versions.current()
        return self.service.start(purpose="layer", harness=self.versions.path(current["version"]))

    def _idle_boundary(self, boundary: Mapping) -> None:
        """The run below has stopped making progress: wake this layer, then release.

        An idle boundary (``multivac_rsi.idle_boundary``) is reviewed by this
        layer alone. It is not passed to the layer above as a round -- no
        attempt finished, so there is no round for it to review -- and the layer
        above reads it in this layer's next view instead. The activation always
        opens, whatever the activation policy says about rounds: being woken is
        the point. Whatever is handed down is installed on the held boundary,
        as at a round; the release then carries it.
        """
        seq, round_ = int(boundary["seq"]), int(boundary.get("round") or 0)
        self._claim_driver(round_)
        if self._finish_requested() or self._degraded:
            from multivac_rsi.layer_link import PLATFORM_CONTINUE
            finish_req = self._finish_requested()
            self.host.trajectory_journal().append(
                "layer_idle_boundary", index=self.index, round=round_, seq=seq,
                idle=dict(boundary.get("idle") or {}),
                skipped=("finish_requested" if finish_req else "degraded"))
            self._release_idle(round_, seq, "operator finish" if finish_req else PLATFORM_CONTINUE)
            self.handled_seq = seq
            self._write_history()
            return
        self._idle = {"seq": seq, "facts": dict(boundary.get("idle") or {}),
                      "agent_stated_reason": boundary.get("agent_stated_reason")}
        self.host.trajectory_journal().append("layer_idle_boundary", index=self.index, round=round_, seq=seq,
                                              idle=self._idle["facts"])
        self.abandoned = False
        self._released_round = None
        self._released_seq = None
        before = len(self.activations)
        try:
            self._lap(round_)
            if self._finish_requested() or self._degraded:
                if self.handled_seq < seq:
                    from multivac_rsi.layer_link import PLATFORM_CONTINUE
                    self._release_idle(round_, seq, "operator finish" if self._finish_requested() else PLATFORM_CONTINUE)
            elif not self.abandoned:
                if self._released_seq != seq:
                    self.release_lower(round_)
                message = self._idle_answer(seq, before)
                self._release_idle(round_, seq, message)
        finally:
            self._idle = None
        self.handled_seq = seq
        self._write_history()

    def _idle_answer(self, seq: int, before: int) -> str | None:
        """What the run below is told at an idle boundary's release; None under ``end``.

        Answered is a hand-down of a different version, or a ``continue`` with
        a message. Anything else -- a pass, no decision, an empty message, the
        same version again -- goes to the layer above, and at the top the
        platform answers itself. The run below never ends from this path.
        """
        facts = (self._idle or {}).get("facts") or {}
        lower = facts.get("lower") if facts.get("escalated") else facts
        if (lower or {}).get("on_exhausted", "escalate") == "end":
            return None
        if self._lower_moved_on(seq):
            # The run below submitted while this layer reviewed it: the report
            # is answered by that, and nothing climbs (review of rev 6.1, E).
            self.host.trajectory_journal().append("idle_answer_moot", index=self.index, seq=seq)
            return None
        mine = [a for a in self.activations[before:] if (a.get("idle") or {}).get("seq") == seq]
        decision = (mine[-1].get("decision") if mine else None) or {}
        kind, note = str(decision.get("kind") or "none"), str(decision.get("note") or "")
        version = decision.get("version")
        absorbed = False
        local_answer: str | None = None
        if kind == "continue" and note.strip():
            absorbed = True
            local_answer = note
        elif kind not in {"pass", "no_decision", "continue", "none"} and version is not None and (
                not mine or str(version) != str(mine[-1].get("lower_version"))):
            absorbed = True
            local_answer = note or None
        if absorbed:
            if self.escalate_after_absorptions is None:
                return local_answer
            accepted_submits = int((lower or {}).get("accepted_submits") or 0)
            if (self._idle_absorption_anchor_submits is not None
                    and accepted_submits > self._idle_absorption_anchor_submits):
                self._idle_absorptions.clear()
            self._idle_absorption_anchor_submits = accepted_submits
            self._idle_absorptions.append({
                "seq": seq,
                "decision": kind,
                "version": version,
                "note": scrub(note)[:300],
            })
            if len(self._idle_absorptions) <= self.escalate_after_absorptions:
                return local_answer
            self.host.trajectory_journal().append(
                "layer_idle_absorption_escalated",
                index=self.index,
                seq=seq,
                absorptions=len(self._idle_absorptions),
                limit=self.escalate_after_absorptions,
                decision=kind,
            )
            above = self._escalate_idle(seq, kind, note, prior_absorptions=list(self._idle_absorptions))
            if above is _MOOT:
                self.host.trajectory_journal().append("idle_answer_moot", index=self.index, seq=seq)
                return None
            if above is not None:
                self._idle_absorptions.clear()
                return above
            return local_answer
        self.host.trajectory_journal().append("layer_idle_unanswered", index=self.index, seq=seq,
                                              decision=kind)
        above = self._escalate_idle(seq, kind, note)
        if above is _MOOT:
            self.host.trajectory_journal().append("idle_answer_moot", index=self.index, seq=seq)
            return None
        if above is not None:
            return above
        self.host.trajectory_journal().append("idle_unanswered_at_top", index=self.index, seq=seq,
                                              decision=kind)
        from multivac_rsi.layer_link import PLATFORM_CONTINUE
        return PLATFORM_CONTINUE

    def _lower_moved_on(self, seq: int) -> bool:
        """Whether the run below released idle boundary ``seq`` itself, by submitting."""
        try:
            boundary = (self.service.control(self.lower_id).call("status").get("layer") or {}).get("boundary") or {}
        except (ChildRunError, AttributeError):
            return False
        return (int(boundary.get("seq") or 0) == seq and boundary.get("state") == "released"
                and boundary.get("released_by") == "progress")

    def _escalate_idle(self, seq: int, kind: str, note: str, *,
                       prior_absorptions: list[dict[str, Any]] | None = None) -> str | None:
        """Hand an unanswered idle report to the layer above; its message, or None when it did not act.

        Opened on this layer's own link, as this run's idle boundary, so the
        layer above reviews it the way it reviews any idle boundary of the run
        below it. Only this coordinator's thread waits here; the layer above
        never waits on it, so the two holds cannot wait on each other.
        """
        if self.link is None:
            return None
        idle = self._idle or {}
        facts = {"escalated": True, "from_level": self.level - 1, "unanswered_by": f"L{self.level}",
                 "decision": kind, "note": scrub(note)[:600], "lower": dict(idle.get("facts") or {})}
        if prior_absorptions:
            facts["prior_absorptions"] = prior_absorptions
        boundary = self.link.open_idle_boundary(facts, idle.get("agent_stated_reason"))
        if boundary is None:
            return None
        self.host.trajectory_journal().append("layer_idle_escalated", index=self.index, seq=seq,
                                              upper_seq=boundary["seq"])
        # One activation of the layer above, and a margin: it answers in one,
        # or not at all (review of 01fb385b: 3 x 21600 s held the run below
        # longer than the stall this design is for).
        deadline = time.monotonic() + (getattr(self, "escalation_wait_s", None)
                                        or self.activation_timeout_s + ESCALATION_MARGIN_S)
        upper_seq = int(boundary["seq"])
        while True:
            if self._finish_requested() or self._degraded:
                self.link.withdraw_idle(upper_seq)
                return _MOOT
            left = max(0.05, min(getattr(self, "escalation_poll_s", 15.0), 0.5, deadline - time.monotonic()))
            released = self.link.wait_release(int(boundary.get("round") or 0), left, seq=upper_seq)
            if released is not None:
                break
            if self._finish_requested() or self._degraded:
                self.link.withdraw_idle(upper_seq)
                return _MOOT
            if self._lower_moved_on(seq):
                # The run below submitted: nothing to answer, and this thread
                # must be free for its next round boundary.
                self.link.withdraw_idle(upper_seq)
                return _MOOT
            if self._stop.is_set() or not self._lower_running():
                self.link.withdraw_idle(upper_seq)
                return None
            if time.monotonic() > deadline:
                # A layer above that never answers must not hold the run below
                # for ever: the top's answer is given instead -- unless its
                # release landed between the last wait and this withdraw.
                if not self.link.withdraw_idle(upper_seq):
                    released = self.link.wait_release(int(boundary.get("round") or 0), 0, seq=upper_seq)
                    if (released is not None and int(released.get("seq") or 0) == upper_seq
                            and released.get("released_by") != "withdrawn"):
                        break
                self.host.trajectory_journal().append("layer_idle_escalation_timed_out", index=self.index,
                                                      seq=seq, upper_seq=upper_seq)
                return None
        if released.get("harness"):
            self.own_updates.append({"source": f"L{self.level + 1} (the layer above you)", **released["harness"]})
        message = str(released.get("notice") or "").strip()
        if message:
            return message
        if released.get("harness") or released.get("loop"):
            return ("The layers above changed how the stack works in answer to your idle report. Make a new "
                    "attempt now, with a different approach, and submit it.")
        return None

    def _maybe_escalate_unproductive_wall(self) -> None:
        """Optional wall-clock watchdog: wake the layer above after max_unproductive_wall_s with no new round."""
        if (self.max_unproductive_wall_s is None or self.link is None
                or self._finish_requested() or self._degraded):
            return
        elapsed = time.monotonic() - self._last_progress_mono
        if elapsed < self.max_unproductive_wall_s:
            return
        facts = {
            "escalated": True,
            "watchdog": True,
            "from_level": self.level,
            "unproductive_wall_s": round(elapsed, 1),
            "max_unproductive_wall_s": self.max_unproductive_wall_s,
            "handled_round": self.handled_round,
            "lower_rounds": len(self.rounds),
        }
        boundary = self.link.open_idle_boundary(facts, None)
        if boundary is None:
            return
        upper_seq = int(boundary["seq"])
        self.host.trajectory_journal().append(
            "layer_unproductive_wall_escalated",
            index=self.index,
            upper_seq=upper_seq,
            unproductive_wall_s=round(elapsed, 1),
            limit_s=self.max_unproductive_wall_s,
        )
        deadline = time.monotonic() + (getattr(self, "escalation_wait_s", None)
                                       or self.activation_timeout_s + ESCALATION_MARGIN_S)
        released = None
        while True:
            if self._finish_requested() or self._degraded:
                self.link.withdraw_idle(upper_seq)
                break
            left = max(0.05, min(getattr(self, "escalation_poll_s", 15.0), 0.5, deadline - time.monotonic()))
            released = self.link.wait_release(int(boundary.get("round") or 0), left, seq=upper_seq)
            if released is not None:
                break
            if self._stop.is_set() or not self._lower_running():
                self.link.withdraw_idle(upper_seq)
                break
            try:
                l_status = self.service.control(self.lower_id).call("status").get("layer") or {}
                l_bnd = l_status.get("boundary") or {}
                if (l_bnd.get("state") == "held" and l_bnd.get("kind") != "idle"
                        and int(l_bnd.get("round") or 0) > self.handled_round):
                    self.link.withdraw_idle(upper_seq)
                    break
            except ChildRunError:
                pass
            if time.monotonic() > deadline:
                if not self.link.withdraw_idle(upper_seq):
                    released = self.link.wait_release(int(boundary.get("round") or 0), 0, seq=upper_seq)
                break
        self._last_progress_mono = time.monotonic()
        if isinstance(released, Mapping) and released.get("released_by") != "withdrawn":
            if released.get("harness"):
                self.own_updates.append({"source": f"L{self.level + 1} (the layer above you)", **released["harness"]})
            if released.get("notice"):
                self.own_updates.append({"source": f"L{self.level + 1} notice", "note": str(released["notice"])})
            if released.get("loop"):
                self._stage_from_above(int(released.get("round") or self.handled_round), released["loop"])

    def _release_idle(self, round_: int, seq: int, message: str | None) -> None:
        """Release the run below at an idle boundary, with the message it is to get."""
        self.send_upper_view(round_)
        try:
            self.service.control(self.lower_id).call("layer_release", round=round_, notice=message,
                                                     seq=seq)
        except ChildRunError as error:
            self.host.trajectory_journal().append("layer_release_unreachable", index=self.index,
                                                  round=round_, seq=seq, code=error.code)

    def _boundary(self, round_: int) -> None:
        """One held boundary of the run below: one lap of this layer's cycle.

        The lap releases the run below itself (its process newloop). If the lap
        failed before getting there the boundary is still released here: a
        layer that cannot decide must not wedge the run below it. A boundary
        given up while waiting for the layer above is neither released nor
        recorded, as before.
        """
        self._idle_absorptions.clear()
        self._idle_absorption_anchor_submits = None
        self._last_progress_mono = time.monotonic()
        self._last_progress_rounds = max(self._last_progress_rounds, round_)
        self._claim_driver(round_)
        relay = self.relay
        if relay is not None and relay.drives and round_ >= relay.return_round:
            # The lease comes back before this layer decides anything at this
            # boundary: what it commits is applied with its own token.
            try:
                relay.give_back(round_, to_token=self.service.token_of(self.lower_id), to=self.driver_label)
            except ChildRunError as error:
                self.host.trajectory_journal().append("layer_driver_return_failed", index=self.index,
                                                      round=round_, code=error.code)
        # The layer above's first, then the operator's, each against what is
        # current by then -- ``loop_host``'s own order, for its own reason: a
        # stale operator patch is refused rather than silently reversing the
        # layer above's change.
        applied = self._apply_from_above(round_)
        self._record_boundary_provenance(round_, applied)
        # 4c's order, extended by one writer rather than given a second rule:
        # what came from above is applied first, what this layer accepted from
        # below is applied next and returned with a reason if the boundary was
        # already taken, and only then is a new proposal collected -- against
        # the cycle as it stands after both.
        self._apply_from_below(round_, blocked=applied)
        self.collect_proposal(round_)
        if self._apply_operator_patches(round_):
            # The stack was edited at this boundary: the run that held it was
            # lent to a new layer or taken back from a removed one, and is not
            # released here. The boundary is handled for whichever run this
            # layer drives now, at its own next hold.
            self._write_history()
            return
        self._sync_driver_selection(round_)
        if self._finish_requested() or self._degraded:
            self.release_lower(round_)
            if self.handled_round != round_:
                self.handled_round = round_
                self._write_history()
            return
        self.abandoned = False
        self._released_round = None
        self._lap(round_)
        if self.abandoned:
            return
        if self._released_round != round_ and self.handled_round < round_:
            self.release_lower(round_)
        if self.handled_round != round_:
            self.handled_round = round_
            self._write_history()

    def await_above(self, round_: int) -> dict | None:
        """Hold for the layer above; what it released, ``{}`` at the top, None if given up."""
        if self.link is None:
            return {}
        opened = self.link.open_boundary(round_)
        while isinstance(opened, Mapping) and opened.get("kind") == "idle" and opened.get("state") == "held":
            if self._finish_requested():
                self.link.release_for_finish()
            while self.link.wait_release(int(opened.get("round") or 0), 30.0, seq=int(opened["seq"])) is None:
                if self._finish_requested():
                    self.link.release_for_finish()
                if self._stop.is_set() or self.service.get(self.lower_id).state != "running":
                    return None
            opened = self.link.open_boundary(round_)
        while True:
            if self._finish_requested():
                self.link.release_for_finish()
            released = self.link.wait_release(round_, 30.0)
            if released is not None:
                break
            if self._stop.is_set() or self.service.get(self.lower_id).state != "running":
                return None
        if released.get("harness"):
            harness = released["harness"]
            self.own_updates.append({"source": f"L{self.level + 1} (the layer above you)", **harness})
        if released.get("notice"):
            self.own_updates.append({"source": f"L{self.level + 1} notice", "note": released["notice"]})
        if released.get("loop"):
            self._stage_from_above(int(released.get("round") or round_), released["loop"])
        return {"round": released.get("round"),
                "harness_version": (released.get("harness") or {}).get("version"),
                "loop_version": (released.get("loop") or {}).get("version"),
                "notice": bool(released.get("notice"))}

    def _record_boundary_provenance(self, round_: int, applied: bool) -> None:
        """One trajectory row per boundary: whose cycle this run walks and the bound's state.

        Written here and not in ``consult`` (the ``layer.activation`` operation)
        for two reasons: ``_boundary`` runs every round even when the lap raises
        -- ``_lap`` journals ``layer_lap_error`` and returns, and ``laps.jsonl``
        is not written at all for that round -- and "did a write from above take
        effect here" is a fact about the boundary, not about the lap.

        Flat scalars only. A nested counts mapping is dropped silently on the way
        into a trajectory row.
        """
        self.boundaries_held += 1
        if applied:
            self.upper_overwrites += 1
            self.upper_sourced_streak += 1
        else:
            self.upper_sourced_streak = 0
        head = self.structure_chain.current() if self.structure_chain is not None else None
        self.host.trajectory_journal().append(
            "layer_boundary_provenance", index=self.index, round=round_,
            upper_write_applied=bool(applied),
            cycle_author=(head or {}).get("author"),
            cycle_version=(head or {}).get("version"),
            cycle_from_above_version=(head or {}).get("from_above_version"),
            upper_sourced_streak=self.upper_sourced_streak,
            upper_overwrites=self.upper_overwrites,
            boundaries_held=self.boundaries_held,
            upper_write_gap=self.upper_write_gap)

    def _last_upper_write_round(self) -> int | None:
        """The last boundary of this layer's at which a write from above took effect.

        Read from the chain rather than from an attribute, so it survives a
        restart: ``applied_at_lower_round`` is written by
        :meth:`_apply_from_above` and by nothing else.
        """
        from multivac_rsi.loop_patch import last_upper_write_round
        return last_upper_write_round(self.structure_chain)

    def _starvation_refusal(self, round_: int) -> str | None:
        """Why a write from above may not take effect at ``round_``, if it may not.

        The window itself is :func:`multivac_rsi.loop_patch.starvation_refusal`, which
        the gate the layer above commits through asks as well. This is the
        second of the two places it is enforced: the one that catches a payload
        the gate never saw -- staged before this run was revived, or released
        from a boundary earlier than the one applying it.
        """
        from multivac_rsi.loop_patch import starvation_refusal
        return starvation_refusal(self._last_upper_write_round(), self.upper_write_gap, round_)

    def _staged_path(self) -> Path:
        return Path(self.host.run_dir) / "loop" / "from_above.json"

    def _stage_from_above(self, round_: int, handed: Mapping[str, Any]) -> None:
        """Keep what the layer above handed down until the next boundary applies it.

        On disk, not on this instance. A release is consumed from the link when
        it is read (``LayerLink.release`` clears ``_pending_loop``), so a
        restart between this lap and the next boundary would lose a cycle the
        layer above has already committed and recorded a ledger version for.
        """
        path = self._staged_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"round": int(round_), "handed": dict(handed)}
        temporary = path.with_suffix(".json.writing")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                             encoding="utf-8")
        temporary.replace(path)
        self.host.trajectory_journal().append("layer_loop_staged_from_above", index=self.index,
                                              round=round_, version=handed.get("version"),
                                              kind=handed.get("kind"))

    def _apply_from_above(self, round_: int) -> bool:
        """The cycle the layer above handed down, applied to this layer's own loop.

        Returns whether this layer's structure changed. The chain row it writes
        carries ``from_above_version``: what the layer above called this commit,
        which is its ledger version for a whole replacement and its *own* next
        chain version for a patch -- ``commit_patch`` records a ledger version
        only after the install returns, so at install time there is none to
        carry. ``ledger_version`` is written beside it only for a replacement,
        where that is what the value is. One name over both would make a reader
        of this chain -- 4c's provenance, first -- believe the wrong one.

        **Checked again here, against the base current now.** A whole
        replacement carries no base digest -- ``LayerLink.apply_loop`` installs
        with ``check_base=False`` -- so the structure ``_install`` compared
        against can be stale by this boundary: a second commit in the same
        round, or a stack edit, moved it. A patch has the digest conflict check
        to fall back on **at commit** -- ``_install`` compares its
        ``base_version`` there, and nothing compares it again here -- while a
        replacement has nothing at either moment, which is why the rule runs
        twice rather than once.

        Idempotent across a restart: a staged payload whose ledger version is
        already in the chain is dropped rather than applied twice.
        """
        from multivac_rsi.loop_operations.stack import check_layer_structure
        from multivac_rsi.loop_patch import LoopPatchError, ops_text
        from multivac_rsi.loop_structure import LoopStructure

        path, chain = self._staged_path(), self.structure_chain
        if chain is None or not path.is_file():
            return False
        journal = self.host.trajectory_journal()
        try:
            staged = json.loads(path.read_text(encoding="utf-8"))
            handed = dict(staged.get("handed") or {})
        except (OSError, ValueError) as error:
            journal.append("loop_patch_refused", index=self.index, round=round_,
                           author="layer_above", kind="", op_index=None, code="invalid",
                           reason=scrub(str(error))[:600], source="layer_above")
            path.unlink(missing_ok=True)
            return False
        version = handed.get("version")
        if version is not None and any(row.get("from_above_version") == version
                                       for row in chain.records()):
            # Already applied before the restart that left this file behind.
            journal.append("layer_loop_from_above_already_applied", index=self.index,
                           round=round_, version=version)
            path.unlink(missing_ok=True)
            return False
        author = str(handed.get("author") or "layer_above")
        kind = str(handed.get("kind") or "replace")
        starved = self._starvation_refusal(round_)
        if starved is not None:
            journal.append("loop_patch_refused", index=self.index, round=round_, author=author,
                           kind=kind, op_index=None, code="starved",
                           reason=scrub(starved)[:600], source="layer_above")
            if self.link is not None:
                self.link.note_refusal(round_=round_, step="", operation="",
                                       error_type="UpperWriteStarvesLowerRun", text=starved)
            # Dropped, not held for b+K+1. Holding it would honour the arithmetic
            # and still give the layer above every boundary after the first gap,
            # which is the starvation the bound exists for.
            path.unlink(missing_ok=True)
            return False
        current = chain.current()
        base = chain.structure(current["version"]) if current else LoopStructure()
        try:
            structure = LoopStructure.from_dict(dict(handed["loop"]))
            check_layer_structure(base, structure, handed.get("ops") or ())
        except (LoopPatchError, KeyError, ValueError, TypeError) as error:
            reason = error.describe() if isinstance(error, LoopPatchError) else str(error)
            code = getattr(error, "code", "invalid")
            # The run keeps the structure it was walking, and the reason goes to
            # the layer that wrote it -- not only to this run's journal, which
            # that layer never reads.
            journal.append("loop_patch_refused", index=self.index, round=round_, author=author,
                           kind=kind, op_index=getattr(error, "op_index", None), code=code,
                           reason=scrub(reason)[:600], source="layer_above")
            if self.link is not None:
                self.link.note_refusal(round_=round_, step="", operation="",
                                       error_type="LayerStructureRefused", text=reason)
            path.unlink(missing_ok=True)
            return False
        row = chain.record(structure, kind=kind, author=author, round_=round_,
                           patch=handed.get("patch"), note=str(handed.get("note") or ""),
                           from_above_version=version,
                           ledger_version=version if kind != "patch" else None,
                           applied_at_lower_round=round_)
        self.executed = structure
        self.runner = self._runner(structure)
        path.unlink(missing_ok=True)
        event = "loop_structure_patched" if kind == "patch" else "loop_structure_replaced"
        journal.append(event, index=self.index, round=round_, version=row["version"],
                       parent=row["parent"], digest=row["digest"], author=author,
                       from_above_version=version, source="layer_above",
                       applied_at_lower_round=round_,
                       ops=ops_text(handed.get("ops") or ()))
        self.own_updates.append({
            "source": f"L{self.level + 1} (the layer above you)",
            "note": "the cycle you walk was changed by the layer above at round "
                    f"{round_}; its ledger version is {version}."})
        return True

    def upper_view(self) -> dict:
        """``layer.upper``: the projection of the layer above, or why there is none.

        Three answers, and they are deliberately distinguishable. The top of
        the stack is **not** an error -- the switch is declarable but inert, so
        a loop written for depth n runs unchanged when it is moved to the top --
        but it must not read the same as a run that simply has not reached its
        next boundary yet, which would tell a layer it is the top when it is
        not.
        """
        if not see_upper_declared(self.settings):
            return {"view": {}, "because": "see_upper is not declared for this layer"}
        if self.link is None:
            return {"view": {}, "because": "see_upper is declared and there is no layer above this run"}
        view = self.link.upper_view
        if view is None:
            return {"view": {}, "because": "no projection received yet; the layer above sends one "
                                           "when it releases the next boundary"}
        return {"view": dict(view), "because": ""}

    def _proposal_path(self) -> Path:
        return Path(self.host.run_dir) / "loop" / "from_below.json"

    def _check_proposal(self, proposal: Mapping[str, Any]):
        """The three clauses the proposing layer could not ask, and the digest.

        Asked where the cycle is. Returns ``(refusal, structure)``: the refusal
        is ``(code, reason)`` or None, and the structure is what the proposal
        would make of the cycle this layer walks **now** -- which is not the
        cycle its author saw unless the digests agree, and that is the first
        thing checked.
        """
        from multivac_rsi.loop_operations.stack import check_layer_structure
        from multivac_rsi.loop_patch import LoopPatchError, apply_patch, digest

        if self.structure_chain is None:
            return ("not_configured", "this layer has no structure chain to write against"), None
        patch = dict(proposal.get("patch") or {})
        base = self.executed
        current = digest(base)
        if patch.get("base_version") != current:
            return ("conflict", "this proposal was written against "
                    f"{patch.get('base_version')!r}; the cycle this layer walks is at {current!r}. "
                    "Read the projection again and propose against what is running now"), None
        try:
            result = apply_patch(base, patch)
            check_layer_structure(base, result.structure, patch.get("ops") or ())
        except (LoopPatchError, ValueError, TypeError) as error:
            reason = error.describe() if isinstance(error, LoopPatchError) else str(error)
            return (getattr(error, "code", "invalid"), reason), None
        return None, result.structure

    def _record_answer(self, proposal: Mapping[str, Any], *, accepted: bool, code: str,
                       reason: str, round_: int, by: str, version: str | None = None) -> None:
        """One receipt here, and one on its way down: both sides, one id.

        The design page asks for the pair by name. Without this layer's row
        there is no record of what it was asked for; without the proposing
        layer's there is none that it asked. The answer travels on the
        projection channel, which this layer already sends at every release, so
        no second channel carries it.
        """
        self.host.trajectory_journal().append(
            "configured_from_lower", index=self.index, round=round_,
            id=proposal.get("id"), proposer=proposal.get("proposer"), accepted=bool(accepted),
            code=code, reason=scrub(str(reason))[:600], answered_by=by,
            ops=proposal.get("ops"), version=version)
        self.proposal_answers.append(
            {"id": proposal.get("id"), "accepted": bool(accepted), "code": code,
             "reason": scrub(str(reason))[:600], "round": round_, "answered_by": by})

    def collect_proposal(self, round_: int) -> dict | None:
        """Take what the run below wrote for this layer, check it, hand it over.

        Taken rather than pushed, because the channel only runs this way: every
        ``child_runs`` driver operation dispatches inside the run being driven.
        Checked here because this is the side that has the cycle. Handed to this
        layer's Agent rather than applied, because what a proposal can reach is
        when this layer reviews the one below it -- applying it unasked would let
        the reviewed set the terms of the review.
        """
        if self.lower_id is None:
            return None
        journal = self.host.trajectory_journal()
        try:
            answer = self.service.control(self.lower_id).call("layer_proposal")
        except ChildRunError as error:
            journal.append("proposal_unreachable", index=self.index, round=round_, code=error.code)
            return None
        proposal = dict((answer or {}).get("proposal") or {})
        if not proposal.get("id"):
            return None
        refusal, _structure = self._check_proposal(proposal)
        if refusal is not None:
            # Refused here, by the platform's own rule rather than by this
            # layer's Agent, so the Agent is not asked about a proposal it could
            # not accept anyway.
            self._record_answer(proposal, accepted=False, code=refusal[0], reason=refusal[1],
                                round_=round_, by="the platform")
            return None
        waiting = self.pending_proposal
        if waiting and waiting.get("id") != proposal["id"]:
            # The Agent above never answered the last one and the layer below
            # has written another. The new one stands -- one is pending at a
            # time -- but the old one leaves a receipt on both sides rather than
            # vanishing with no record that it was ever asked.
            self._record_answer(waiting, accepted=False, code="superseded",
                                reason="the layer below proposed something else before this layer "
                                       "answered this one; propose it again if it still stands",
                                round_=round_, by="the platform")
        self.pending_proposal = {**proposal, "collected_at_round": int(round_)}
        journal.append("proposal_from_lower", index=self.index, round=round_, id=proposal["id"],
                       proposer=proposal.get("proposer"), ops=proposal.get("ops"),
                       note=str(proposal.get("note") or "")[:600])
        self.own_updates.append({
            "source": f"L{self.level - 1} (the layer below you)",
            "note": "it proposes a change to when you review it: "
                    + "; ".join(str(text) for text in proposal.get("ops") or ())
                    + f'. It said: "{str(proposal.get("note") or "")[:200]}". Answer it with '
                      f"layer answer_proposal --id {proposal['id']} (accept or refuse); "
                      "nothing changes until you do."})
        return self.pending_proposal

    def answer_proposal(self, id_: str, accept: bool, message: str = "") -> dict:
        """``layer.answer_proposal``: this layer's Agent commits or refuses it.

        An acceptance is staged, not applied: the answer is given inside this
        layer's own lap, and the cycle is installed at a boundary, so it takes
        effect at the next one -- the same one round of delay a write from above
        has, for the same reason.
        """
        pending = self.pending_proposal
        if not pending or pending.get("id") != str(id_ or ""):
            return {"answered": False, "accepted": False, "code": "invalid",
                    "reason": "no proposal with that id is waiting for this layer"}
        self.pending_proposal = None
        with self._cond:
            if self.current is not None and self.current.get("state") == "open":
                self.current["side_effect_mutated"] = True
        round_ = int(pending.get("collected_at_round") or 0)
        by = f"L{self.level} agent"
        if not accept:
            reason = str(message or "refused by the layer above")
            self._record_answer(pending, accepted=False, code="refused", reason=reason,
                                round_=round_, by=by)
            return {"answered": True, "accepted": False, "code": "refused", "reason": reason}
        refusal, structure = self._check_proposal(pending)
        if refusal is not None:
            self._record_answer(pending, accepted=False, code=refusal[0], reason=refusal[1],
                                round_=round_, by=by)
            return {"answered": True, "accepted": False, "code": refusal[0], "reason": refusal[1]}
        from multivac_rsi.loop_patch import atomic_write
        path = self._proposal_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, json.dumps({"proposal": dict(pending), "loop": structure.to_dict(),
                                       "approved_by": by, "message": str(message or ""),
                                       "approved_at_round": round_}, ensure_ascii=False) + "\n")
        return {"answered": True, "accepted": True, "code": "", "reason": str(message or ""),
                "effective_round": round_ + 1}

    def _apply_from_below(self, round_: int, *, blocked: bool = False) -> bool:
        """A proposal this layer's Agent accepted, applied to this layer's cycle.

        ``blocked`` is 4c's boundary rule rather than a second one: what comes
        from above is applied first, and a proposal that wanted the same
        boundary is **returned with its reason** so its author can propose it
        again. Dropped rather than held, for the reason a starved write from
        above is dropped: holding it would quietly take the next boundary too.
        """
        from multivac_rsi.loop_patch import ops_text

        path, chain = self._proposal_path(), self.structure_chain
        if chain is None or not path.is_file():
            return False
        journal = self.host.trajectory_journal()
        try:
            staged = json.loads(path.read_text(encoding="utf-8"))
            proposal = dict(staged.get("proposal") or {})
        except (OSError, ValueError) as error:
            journal.append("loop_patch_refused", index=self.index, round=round_, author="layer_below",
                           kind="lower_proposal", op_index=None, code="invalid",
                           reason=scrub(str(error))[:600], source="layer_below")
            path.unlink(missing_ok=True)
            return False
        if blocked:
            self._record_answer(proposal, accepted=False, code="boundary_taken",
                                reason="the layer above this one wrote the cycle at this boundary, "
                                       "so what you proposed was not applied; propose it again",
                                round_=round_, by="the platform")
            path.unlink(missing_ok=True)
            return False
        # Checked again against the base current now: between the acceptance and
        # this boundary the layer above or an operator may have moved it.
        refusal, structure = self._check_proposal(proposal)
        if refusal is not None:
            journal.append("loop_patch_refused", index=self.index, round=round_,
                           author="layer_below", kind="lower_proposal", op_index=None,
                           code=refusal[0], reason=scrub(refusal[1])[:600], source="layer_below")
            self._record_answer(proposal, accepted=False, code=refusal[0], reason=refusal[1],
                                round_=round_, by="the platform")
            path.unlink(missing_ok=True)
            return False
        # No ``applied_at_lower_round``: 4c's write gap reads the maximum of that
        # field to say when the layer **above** may write again, and a layer
        # must not be able to close its own upper's window by proposing.
        row = chain.record(structure, kind="lower_proposal",
                           author=f"L{self.level - 1} via {staged.get('approved_by') or 'this layer'}",
                           round_=round_, patch=proposal.get("patch"),
                           note=str(staged.get("message") or proposal.get("note") or ""),
                           proposer=proposal.get("proposer"),
                           approved_by=staged.get("approved_by"))
        self.executed = structure
        self.runner = self._runner(structure)
        path.unlink(missing_ok=True)
        journal.append("loop_structure_patched", index=self.index, round=round_,
                       version=row["version"], parent=row["parent"], digest=row["digest"],
                       author=row["author"], source="layer_below",
                       proposer=proposal.get("proposer"), approved_by=staged.get("approved_by"),
                       ops=ops_text((proposal.get("patch") or {}).get("ops") or ()))
        self._record_answer(proposal, accepted=True, code="", reason=str(staged.get("message") or ""),
                            round_=round_,
                            by=str(staged.get("approved_by") or f"L{self.level} agent"),
                            version=row["version"])
        self.own_updates.append({
            "source": "the platform",
            "note": f"the cycle you walk now carries what L{self.level - 1} proposed and you "
                    f"accepted; its version is {row['version']}."})
        return True

    def propose_upward(self, message: str, patch: Mapping[str, Any]) -> dict:
        """``layer.propose``: offer the layer above an edit of the cycle it walks.

        A proposal, not a write. It is held in this run's own link because there
        is no channel upward -- every ``child_runs`` driver operation dispatches
        inside the run being driven -- and the layer above takes it at its own
        next hold, checks it against the real cycle and either commits it or
        refuses it.

        Refusals share one shape with three (and more) reasons, for the same
        reason :meth:`upper_view` does: the top of the stack is a layer whose
        upper is empty, not a second kind of thing, so a loop written for depth
        n runs unchanged when it is moved up.

        One proposal is pending at a time. A second before the layer above
        looked replaces it: that is the author changing its mind, not a queue,
        and a queue would let a layer spend the boundary it is given on a
        backlog it wrote itself.
        """
        from multivac_rsi.loop_patch import LoopPatchError, ops_text, read_patch

        if not configure_upper_declared(self.settings):
            return _proposal_refused("not_configured",
                                     "configure_upper is not declared for this layer")
        if self.link is None:
            return _proposal_refused("no_upper", "configure_upper is declared and there is no "
                                                 "layer above this run")
        view = self.link.upper_view
        if view is None:
            return _proposal_refused("no_view", "no projection received yet; a proposal is written "
                                                "against the cycle the projection names, so there "
                                                "is nothing to write against until one arrives")
        try:
            read = read_patch(patch)
        except LoopPatchError as error:
            return _proposal_refused(error.code or "invalid", error.describe())
        if read.get("base_version") != view.get("cycle_digest"):
            return _proposal_refused("conflict", "this proposal was written against "
                                     f"{read.get('base_version')!r}; the cycle above is at "
                                     f"{view.get('cycle_digest')!r}. Read the projection again and "
                                     "write it against what is running now")
        refusal = proposal_refusal(read.get("ops") or (),
                                   withheld=view.get("withheld_option_keys") or ())
        if refusal is not None:
            return _proposal_refused(*refusal)
        proposal = {"id": uuid.uuid4().hex[:16], "proposer": f"L{self.level}",
                    "note": str(message or ""), "patch": read,
                    "base_version": read.get("base_version"),
                    "ops": ops_text(read.get("ops") or ())}
        self.mark_side_effect_mutated()
        self.link.hold_proposal(proposal)
        self.host.trajectory_journal().append(
            "proposed_to_upper", index=self.index, id=proposal["id"], to=f"L{self.level + 1}",
            ops=proposal["ops"], base_version=proposal["base_version"], note=proposal["note"],
            accepted=None, reason="")
        return {"proposed": True, "id": proposal["id"], "ops": proposal["ops"],
                "note": "held for the layer above, which commits or refuses it at its next "
                        "boundary; nothing has changed yet"}

    def send_upper_view(self, round_: int) -> bool:
        """Hand the run below a projection of this layer, when it asked to see one.

        Sent at the boundary this layer releases, on the channel that already
        carries a harness and a loop down. Nothing is built when the layer below
        did not declare ``see_upper``, so "off" is an absence rather than a
        reading rule.
        """
        if not lower_wants_upper_view(self.structure):
            return False
        try:
            self.service.control(self.lower_id).call("layer_upper_view",
                                                     view=upper_projection(self))
        except ChildRunError as error:
            self.host.trajectory_journal().append("layer_upper_view_unreachable", index=self.index,
                                                  round=round_, code=error.code)
            return False
        self.host.trajectory_journal().append("layer_upper_view_sent", index=self.index, round=round_)
        # Cleared only once they have gone: a send that failed above leaves them
        # for the next release, and a second send does not repeat them.
        self.proposal_answers = []
        return True

    def _fail_closed(self, error: BaseException) -> None:
        if self.fatal_error is None:
            self.fatal_error = error
        self._stop.set()
        with self._cond:
            self.finished = True
            self._cond.notify_all()
        close_fn = getattr(self.service, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:  # noqa: BLE001 - closing after fatal error
                pass

    def _served_consumer_children(self) -> list[tuple[Any, str]]:
        consumers = tuple(getattr(self.host, "shared_driver_consumers", ()) or ())
        targets: list[tuple[Any, str]] = []
        seen: set[str] = set()
        for consumer in consumers:
            for child_id in consumer.running_served_children():
                if child_id in seen:
                    continue
                seen.add(child_id)
                targets.append((consumer, child_id))
        if (self.lower_id is not None and self.lower_id not in seen
                and callable(getattr(self.service, "is_served", None))
                and self.service.is_served(self.lower_id)):
            targets.append((self.service, self.lower_id))
        return targets

    def _sync_driver_selection(self, round_: int) -> None:
        if not getattr(self.host, "_driver_service_follows_selection", False):
            return
        from multivac_rsi.managed_driver import sync_managed_driver_to_selection
        candidate = self.lower_best_candidate_weights
        target_sha = str((candidate or {}).get("sha256") or "")
        if (round_, target_sha) in self._failed_driver_syncs:
            return
        served_children = self._served_consumer_children()
        is_served = bool(served_children)
        try:
            result = sync_managed_driver_to_selection(
                self.host,
                candidate,
                allow_quiescent_shared=is_served,
            )
        except Exception as error:  # noqa: BLE001 - distinguish healthy deferral vs dead service
            if _is_healthy_reload_error(error):
                self._failed_driver_syncs.add((round_, target_sha))
                self.host.trajectory_journal().append(
                    "layer_driver_selection_sync_deferred",
                    index=self.index,
                    round=round_,
                    target_sha256=target_sha or None,
                    error_type=type(error).__name__,
                    service_healthy=True,
                )
                return
            self.fatal_error = error
            self.host.trajectory_journal().append(
                "layer_coordinator_fatal",
                index=self.index,
                round=round_,
                error_type=type(error).__name__,
                reason=str(error)[:600],
            )
            raise LayerDriverSyncError(str(error)) from error
        if result and result.get("reloaded") and served_children and getattr(self.host, "shared_driver", None):
            offer = dict(self.host.shared_driver)
            for consumer, child_id in served_children:
                try:
                    consumer.control(child_id).call("layer_served_driver", offer=offer)
                except ChildRunError as error:
                    self.fatal_error = error
                    self.host.trajectory_journal().append(
                        "layer_served_driver_refresh_failed",
                        index=self.index,
                        round=round_,
                        child_id=child_id,
                        code=error.code,
                    )
                    self.host.trajectory_journal().append(
                        "layer_coordinator_fatal",
                        index=self.index,
                        round=round_,
                        error_type=type(error).__name__,
                        reason=str(error)[:600],
                    )
                    raise LayerDriverSyncError(str(error)) from error

    def release_lower(self, round_: int) -> None:
        """Let the run below start its next round."""
        if self._idle is None and self._released_round == round_:
            return
        self._released_round = round_
        idle = self._idle
        if idle is not None:
            # An idle boundary carries the round already released: it is named
            # by its own number, and no relay takes it -- the relay's round is a
            # finished round, not this one. Released by :meth:`_idle_boundary`
            # once it knows whether this layer answered, with the message the
            # run below gets (idle design rev 6.1 §5-§6).
            self._released_seq = idle["seq"]
            idle["release_round"] = round_
            return
        relay = self.relay
        if relay is not None and round_ == relay.take_round and not relay.drives:
            # Fixture mode: lend the lease, and the relay's own lap releases.
            try:
                self.service.handoff(self.lower_id, to_token=relay.token, to=relay.label)
            except ChildRunError as error:
                self.host.trajectory_journal().append("layer_driver_handoff_failed", index=self.index,
                                                      round=round_, code=error.code)
            else:
                try:
                    relay.drive(round_)
                    # The relay holds the claim and releases in its own lap, so
                    # this coordinator's own control calls would be refused
                    # ``not_driver`` (``LayerLink.check_driver``). Said rather
                    # than skipped silently: the run below keeps the projection
                    # it already has, and the next boundary this layer drives
                    # sends one.
                    if lower_wants_upper_view(self.structure):
                        self.host.trajectory_journal().append(
                            "layer_upper_view_not_sent", index=self.index, round=round_,
                            because="the relay drives this boundary")
                    return
                except ChildRunError as error:
                    # The relay could not release: take the lease back and do it here.
                    self.host.trajectory_journal().append("layer_relay_release_failed", index=self.index,
                                                          round=round_, code=error.code)
                    relay.give_back(round_, to_token=self.service.token_of(self.lower_id),
                                    to=self.driver_label)
        # Sent from here, where this coordinator is about to release the lower run
        # itself: ``layer_upper_view`` is a driver operation, so it needs the
        # claim, and this is the one place in this method that holds it.
        self.send_upper_view(round_)
        try:
            self.service.control(self.lower_id).call("layer_release", round=round_, notice=None)
        except ChildRunError as error:
            # The lower run went away while this boundary was being decided.
            # Nothing is left to release, and this is not a coordinator fault.
            self.host.trajectory_journal().append("layer_release_unreachable", index=self.index,
                                                  round=round_, code=error.code)

    def handled(self, round_: int, decision: Mapping | None, lower_version) -> dict:
        """``layer.record``: the boundary is handled, and the history says so."""
        self.handled_round = round_
        self._write_history()
        decision = dict(decision or {})
        return {"round": round_, "decision": decision.get("kind"), "version": decision.get("version"),
                "lower_version": lower_version}

    def propagated_since(self, round_: int) -> int:
        """``layer.propagate_up``: how many harness changes have moved up so far."""
        return len(self.link.propagations) if self.link is not None else 0

    def retarget(self, child_id: str, round_: int, *, claimed: bool, harness: Path | None = None) -> None:
        """Drive ``child_id`` from now on, from its hold at ``round_`` (a stack edit).

        What this layer knows about its lower run is about that run, so it moves
        with it: what the run said it walks is observed again, and the harness
        version this layer holds is the one the new lower run runs -- the one
        it last ran when this layer drove it before (a removal hands it back),
        otherwise ``harness`` (the layer template's, for an inserted layer).
        """
        current = self.versions.current()
        if current is not None and self.lower_id is not None:
            self._lower_versions[self.lower_id] = current["version"]
        previous = self.lower_id
        self.lower_id = child_id
        self.handled_round = round_ - 1
        self._claimed = claimed
        self.lower_cycle = None
        self.lower_structure = None
        if child_id in self._lower_versions:
            source = self.versions.path(self._lower_versions[child_id])
            note = f"{child_id} drives on again with the harness it last ran under this layer"
        elif harness is not None:
            source, note = Path(harness), f"initial harness of {child_id}, inserted over {previous}"
        else:
            return
        record = self.versions.add(source, round_=round_, kind="stack_edit", note=note, author="stack")
        self._mirror(record)

    def _restack(self, round_: int, author: str, done: list) -> dict:
        """Recompile this run's own cycle from the edited tree, and renumber it."""
        from multivac_rsi.loop_operations.stack import compile_stack
        from multivac_rsi.loop_patch import digest
        # Which applied cycle this edit drops, asked before the declaration is
        # rebuilt. ``executed`` is recompiled from the declaration below, and
        # nothing ever writes an applied cycle into the declaration -- an
        # operator's patch and a cycle handed down both write ``executed`` only
        # -- so a cycle in effect that the declaration does not compile is
        # dropped by every edit. It is not carried across: the edit changes the
        # stack's shape (index, depth), and the dropped cycle was written
        # against the old one. It is put on the record instead, which until 4d
        # it was not.
        walking = digest(self.executed)
        head = self.structure_chain.current()
        declared = digest(compile_stack(self.structure, index=self.index, propagate_up=self.propagate_up))
        dropped = (head if head is not None and head.get("digest") == walking and walking != declared
                   else None)
        tree = self.stack_editor.tree
        layers = tree.settings_below_root()
        if self.host_mode == "legacy":
            layers.append(dict(self.settings))
        self.structure = declare(layers + ([dict(self.settings)] if self.host_mode == "platform" else []))
        # After the rebuilt declaration, never before: the rule reads the
        # declaration, so reading it earlier would answer for the stack as it
        # was before this edit.
        self.lower_is_layer = lower_is_another_layer(self.structure)
        self.index = len(layers) + (1 if self.host_mode == "platform" else 0)
        levels = tree.levels()
        self.origin = levels["origin"]
        self.level = self.index - self.origin
        if self.link is not None:
            self.link.index = self.index
        self.executed = compile_stack(self.structure, index=self.index, propagate_up=self.propagate_up)
        self.runner = self._runner(self.executed)
        row = self.structure_chain.record(self.executed, kind="stack_edit", author=author, round_=round_,
                                          note="; ".join(f"{item['event']} {item['label']}" for item in done),
                                          dropped_version=dropped.get("version") if dropped else None)
        journal = self.host.trajectory_journal()
        if dropped is not None:
            journal.append("layer_applied_cycle_dropped_on_restack", index=self.index, round=round_,
                           version=row["version"], dropped_version=dropped.get("version"),
                           dropped_author=dropped.get("author"),
                           dropped_from_above_version=dropped.get("from_above_version"))
            self.own_updates.append({
                "source": "the platform",
                "note": f"the stack edit recompiled your own cycle from the declaration; "
                        f"the cycle recorded as {dropped.get('version')} "
                        f"(from {dropped.get('author')}) is no longer in effect."})
            if self.link is not None and dropped.get("from_above_version"):
                # The layer above wrote it, so it is told, as for every other
                # cycle of its that stops being walked.
                self.link.note_refusal(
                    round_=round_, step="", operation="",
                    error_type="AppliedCycleDroppedOnRestack",
                    text=f"a stack edit recompiled the run below; {dropped.get('version')} "
                         "is recorded but no longer in effect")
        for item in done:
            journal.append(item["event"], **{key: value for key, value in item.items() if key != "event"},
                           height=tree.height, version=row["version"])
        journal.append("stack_levels_recomputed", round=round_, index=self.index, level=self.level,
                       origin=self.origin, height=tree.height, layers=levels["layers"],
                       paths=tree.paths())
        # The Agent's next brief is generated from the edited stack; this says
        # what changed, once, beside it.
        self.own_updates.append({"source": "the stack (an operator edit)", "note": "; ".join(
            f"{item['event'].replace('_', ' ')}: {item['label']} ({item['child_id']})" for item in done)
            + f". You are L{self.level} now and your lower run is {self.stack_below()}."})
        return row

    def open_structure_chain(self) -> None:
        """This layer's own structure chain, and its link told what it walks.

        Both together, in one place, because they answer one question: what the
        layer above writes is written against the structure this layer walks,
        so a chain nobody attached is a chain the layer above cannot name.
        ``LayerLink.attach_structure`` had exactly one caller -- ``loop_host``,
        for a configured loop -- which left a layer's link with
        ``structure_chain`` None: a patch from the layer above was refused
        "this run walks no configured loop", which is false of a layer (it
        walks its own compiled cycle), and a whole structure handed down was
        checked against an empty ``LoopStructure`` with no base to conflict
        against.

        ``check`` is the rule a layer's cycle obeys, and ``stacked`` says a
        layer will walk this, so ``check_committed`` does not refuse the
        ``layer`` operations such a cycle must have.
        """
        from multivac_rsi.loop_operations.stack import check_layer_structure
        from multivac_rsi.loop_patch import StructureChain, digest
        self.structure_chain = StructureChain(Path(self.host.run_dir) / "loop/structures")
        if self.link is not None:
            # The gate needs this layer's K: the compiled cycle carries the
            # activation and the Agent's options, not the layer's settings, so
            # the link is told rather than left to read it off the structure.
            self.link.set_write_gap(self.upper_write_gap)
        head = self.structure_chain.current()
        if head is None:
            # A fresh run: v0000 is the cycle its configuration declares.
            self.structure_chain.ensure_initial(self.executed, author="config")
        elif head.get("digest") != digest(self.executed):
            # A revive whose chain head is not what the configuration compiles:
            # a cycle was applied to this run before it stopped. Until 4d this
            # called ``ensure_initial`` regardless, which wrote the configured
            # cycle as a ``compile`` row *over* the applied one, and the run
            # walked the configured cycle -- the applied one was lost to a
            # restart, with the layer above holding a ledger row saying this run
            # walks what it committed.
            self._resume_head(head)
        if self.link is not None:
            self.link.attach_structure(self.structure_chain, check=check_layer_structure,
                                       stacked=True)

    def _resume_head(self, head: Mapping[str, Any]) -> None:
        """A revive walks its chain head: an applied cycle survives a restart.

        ``__init__`` compiles ``self.executed`` from the configuration, because
        that is all it has before the chain is open. The chain head is what this
        run actually walked last -- a cycle the layer above handed down, or an
        operator's patch -- so a revive adopts it, and writes no row: the head
        already says what it walks. Nothing goes to the layer above either; its
        ledger row ("the run below walks what I committed") is true again.

        Re-checked with this layer's own rule (``check_layer_structure``)
        against the configured cycle, and its file against its row's digest,
        before it is walked. The head was applied in this run and passed the
        rule then; what this guards against is a revive on code whose rule has
        since changed, or a torn structure file. Either way the run walks what
        its configuration compiles, and :meth:`_revert_on_revive` puts that on
        the record.
        """
        from multivac_rsi.loop_operations.stack import check_layer_structure
        from multivac_rsi.loop_patch import LoopPatchError, digest
        try:
            adopted = self.structure_chain.structure(str(head.get("version")))
            if digest(adopted) != head.get("digest"):
                raise ValueError(f"{head.get('version')}.json does not hold the structure "
                                 "its row's digest names")
            check_layer_structure(self.executed, adopted)
        except (LoopPatchError, OSError, ValueError, KeyError, TypeError) as error:
            self._revert_on_revive(head, error)
            return
        self.executed, self.runner = adopted, self._runner(adopted)
        self.host.trajectory_journal().append(
            "layer_applied_cycle_resumed_on_revive", index=self.index,
            version=head.get("version"), author=head.get("author"),
            from_above_version=head.get("from_above_version"), digest=head.get("digest"))

    def _revert_on_revive(self, head: Mapping[str, Any], refused: Exception) -> None:
        """The head could not be walked: the configured cycle, and the record of why.

        A row of its own, the L0 precedent's (``loop_host``'s rollback:
        ``kind="rollback"``, ``author="platform"``, ``rolled_back_from`` and
        ``rolled_back_to``), and not a ``compile`` row by ``config``: the chain
        is the record of what this run walked, and going back is one more thing
        it walked. ``rolled_back_to`` names the row that holds the configured
        cycle; it is left out only when no row does, which a chain compiled by
        code whose ``compile_stack`` has since changed could be.

        The chain write is its own step and fails as itself, as in the
        precedent: a full disk is journalled as ``layer_cycle_rollback_failed``
        and the revive goes on. The three announcements are 4c's, unchanged --
        the layer above has a ledger row saying this run walks what it
        committed, and 4c's provenance reads this chain, so both are told.
        """
        from multivac_rsi.loop_patch import digest
        journal = self.host.trajectory_journal()
        chain = self.structure_chain
        walking = digest(self.executed)
        to_version = next((row.get("version") for row in reversed(chain.records())
                           if row.get("digest") == walking), None)
        try:
            chain.record(self.executed, kind="rollback", author="platform",
                         round_=int(head.get("round") or 0),
                         note=(f"this run was revived and could not walk {head.get('version')} "
                               f"({type(refused).__name__}), so it walks the cycle its "
                               "configuration declares"),
                         rolled_back_from=head.get("version"), rolled_back_to=to_version,
                         because="revive")
        except (OSError, ValueError, KeyError) as error:
            journal.append("layer_cycle_rollback_failed", index=self.index, because="revive",
                           from_version=head.get("version"), to_version=to_version,
                           error_type=type(error).__name__)
        journal.append(
            "layer_applied_cycle_reverted_on_revive", index=self.index,
            reverted_version=head.get("version"), reverted_author=head.get("author"),
            reverted_from_above_version=head.get("from_above_version"),
            walking_digest=walking, refused_by=type(refused).__name__)
        self.own_updates.append({
            "source": "the platform",
            "note": "this run was revived and now walks the cycle its configuration "
                    f"declares; the cycle recorded as {head.get('version')} "
                    f"(from {head.get('author')}) is not in effect."})
        if self.link is not None and head.get("author") != "config":
            self.link.note_refusal(
                round_=int(head.get("round") or 0), step="", operation="",
                error_type="AppliedCycleRevertedOnRevive",
                text="the run below was revived and walks the cycle its configuration "
                     f"declares again; {head.get('version')} is recorded but not in effect")

    def stack_below(self) -> str:
        """The run below this layer, as the live stack names it."""
        tree = self.stack_editor.tree if self.stack_editor is not None else None
        if tree is None:
            return f"L{self.level - 1}"
        kind = "a layer" if len(tree.rows) > 1 else "the base run"
        return f"{tree.name(0)} ({kind}, run {self.lower_id})"

    def _apply_operator_patches(self, round_: int) -> bool:
        """The operator's queued patches of this layer's own structure.

        ``multivac-rsi run patch-loop <this run>`` queues them; they take effect at
        the next boundary, held to :func:`~multivac_rsi.loop_operations.stack.check_stack_patch`.
        A patch of ``insert_layer`` / ``remove_layer`` ops edits the stack
        instead (:class:`multivac_rsi.stack_host.StackEditor`); True when one did.
        """
        from multivac_rsi.loop_patch import (STACK_OPS, LoopPatchError, apply_patch, ops_text,
                                        pending_operator_patches, read_patch, settle_operator_patch)
        from multivac_rsi.loop_operations.stack import check_stack_patch
        chain = self.structure_chain
        if chain is None:
            return False
        edited = False
        loop_dir = Path(self.host.run_dir) / "loop"
        journal = self.host.trajectory_journal()
        for path in pending_operator_patches(loop_dir):
            author = "operator"
            try:
                queued = json.loads(path.read_text(encoding="utf-8"))
                author = str(queued.get("author") or "operator")
                patch = queued.get("patch")
                current = chain.current()
                base = chain.structure(current["version"])
                if not isinstance(patch, Mapping) or patch.get("base_version") != current["digest"]:
                    raise LoopPatchError(
                        f"written against {patch.get('base_version') if isinstance(patch, Mapping) else None}, "
                        f"and this layer walks {current['version']} ({current['digest']})", code="conflict")
                kinds = {op["op"] for op in read_patch(patch)["ops"]}
                if kinds & STACK_OPS:
                    if kinds - STACK_OPS:
                        raise LoopPatchError("a patch edits the stack or this layer's own cycle, not both")
                    if self.stack_editor is None:
                        raise LoopPatchError("this run declares no stack, so insert_layer and "
                                             "remove_layer have nothing to edit", code="not_allowed")
                    done = self.stack_editor.apply(self, round_, read_patch(patch)["ops"], author=author)
                    row = self._restack(round_, author, done)
                    settle_operator_patch(loop_dir, path, applied=True,
                                          detail={"version": row["version"], "round": round_,
                                                  "edits": done})
                    edited = True
                    continue
                result = apply_patch(base, patch)
                check_stack_patch(base, patch, result.structure)
                runner = self._runner(result.structure)
            except (LoopPatchError, ChildRunError, OSError, ValueError, TypeError) as error:
                code = getattr(error, "code", "invalid")
                reason = error.describe() if isinstance(error, LoopPatchError) else str(error)
                journal.append("loop_patch_refused", index=self.index, round=round_, author=author,
                               kind="patch", op_index=getattr(error, "op_index", None), code=code,
                               reason=scrub(reason)[:600], source="operator")
                settle_operator_patch(loop_dir, path, applied=False,
                                      detail={"code": code, "reason": reason, "round": round_})
                continue
            row = chain.record(result.structure, kind="patch", author=author, round_=round_,
                               patch=dict(patch), note=str(queued.get("note") or patch.get("note") or ""))
            self.executed, self.runner = result.structure, runner
            journal.append("loop_structure_patched", index=self.index, round=round_,
                           version=row["version"], parent=row["parent"], digest=row["digest"],
                           author=author, ops=ops_text(result.ops), source="operator")
            settle_operator_patch(loop_dir, path, applied=True,
                                  detail={"version": row["version"], "round": round_})
        return edited

    def _lap(self, round_: int) -> None:
        """One lap of this layer's own cycle, on the platform's loop runner.

        A lap that raises is recorded and the boundary is still released (by
        :meth:`_boundary`): a layer that cannot decide must not wedge the run
        below it, which would hold a lease on a stack that has stopped deciding
        anything.
        """
        carried = {"lower_rounds": list(self.rounds), "lower_result": self.lower_result}
        try:
            lap = self.runner.lap(round_, path=f"L{self.level}", carried=carried)
        except Exception as error:  # noqa: BLE001 - the boundary outranks the lap
            self.host.trajectory_journal().append("layer_lap_error", index=self.index, round=round_,
                                                  error_type=type(error).__name__)
            return
        if self.abandoned:
            return
        _append(self.root / "laps.jsonl", lap.to_dict())
        if lap.stopped:
            self.host.trajectory_journal().append("layer_lap_stopped", index=self.index, round=round_,
                                                  reason=lap.stopped)

    def view(self, round_: int, step: str, rounds: Sequence[Mapping[str, Any]] | None = None) -> dict:
        """``layer.observe_lower``: the run below as the activation policy reads it."""
        if isinstance(rounds, list):
            self.rounds = rounds
        # The round boundary *is* the experiment-to-observe connection, so the
        # view carries the step that names it. Widening is additive: schedule
        # and stalled read round / rounds / last_activation_round and are
        # untouched.
        base = {"layer": self.level, "round": round_, "rounds": list(self.rounds),
             "activations": [a["round"] for a in self.activations if a["kind"] == "round"],
             "last_activation_round": next((a["round"] for a in reversed(self.activations)
                                            if a["kind"] == "round"), None)}
        if self._idle is not None:
            base["idle"] = {"seq": self._idle["seq"], **self._idle["facts"]}
        if self.lower_since_best is not None:
            # Idle design rev 6 §4: "N rounds without improvement" as a fact,
            # by the gate's own designation rule, not left to be worked out.
            base["rounds_since_best"] = self.lower_since_best.get("rounds_since_best")
        return widen_boundary_view(
            base,
            cost=self._cost(),
            last_verdict=next((a.get("decision") for a in reversed(self.activations)
                               if a.get("decision") is not None), None),
            step=step)

    def consult(self, view: Mapping[str, Any], options: Mapping[str, Any]) -> bool:
        """``layer.activation``: whether the policy activates this layer now."""
        if self._finish_requested() or self._degraded:
            return False
        if view.get("idle"):
            # The run below stopped making progress and this layer was woken
            # for it; a schedule written for rounds has nothing to say here.
            self.host.trajectory_journal().append("layer_activation_forced_by_idle", index=self.index,
                                                  round=int(view["round"]), seq=view["idle"].get("seq"))
            return True
        spec = options.get("activation") if "activation" in options else self.settings.get("activation")
        same = json.dumps(spec, sort_keys=True) == json.dumps(
            self.settings.get("activation") or {"plugin": "schedule"}, sort_keys=True) or (
            spec == self.settings.get("activation"))
        policy = self.policy if same else load_activation(spec)
        try:
            active = bool(policy.active(view))
        except Exception as error:  # noqa: BLE001 - a broken policy must not stall the stack
            self.host.trajectory_journal().append("layer_activation_policy_error", index=self.index,
                                                  error_type=type(error).__name__)
            active = False
        if not active:
            self.host.trajectory_journal().append("layer_inactive", index=self.index,
                                                  round=int(view["round"]))
        return active

    def activate(self, round_: int, kind: str, *, max_turns=None, timeout_s=None) -> dict:
        """``layer.agent_activation``: open one, under the operation's own bounds."""
        if max_turns is not None:
            self.max_turns = int(max_turns)
        if timeout_s is not None:
            self.activation_timeout_s = float(timeout_s)
        return self._activate(round_, kind)

    def decide(self, *, round_: int, step: str, rounds: Sequence[Mapping[str, Any]],
               options: Mapping[str, Any]) -> dict:
        """Deprecated: the single ``layer`` operation's whole boundary in one call.

        Kept for one release for a structure that still selects ``layer``
        (:func:`own_level`); a layer run now walks
        :func:`~multivac_rsi.loop_operations.stack.compile_stack`'s operations.
        """
        view = self.view(round_, step, list(rounds) if isinstance(rounds, list) else None)
        spec = {"activation": dict(options).get("activation")} if options != self.settings else {}
        if not self.consult(view, spec):
            return {"lower_harness": None, "lower_loop": None}
        act = self._activate(round_, "round")
        decision = act.get("decision") or {}
        version = decision.get("version")
        if decision.get("kind") == "loop":
            return {"lower_harness": None, "lower_loop": version}
        return {"lower_harness": version, "lower_loop": None}

    def _cost(self) -> dict:
        """What the run has left. Absent rather than fatal when unreadable: a
        boundary must not stall because accounting hiccuped."""
        try:
            left = self.host.budget.remaining()
        except Exception:  # noqa: BLE001 - the boundary outranks the cost reading
            return {}
        out = {}
        for name in ("wall_s", "gpu_s", "llm_tokens", "leases"):
            value = getattr(left, name, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[name] = value
        return out

    def _activate(self, round_: int, kind: str) -> dict:
        number = len(self.activations) + 1
        work = PurePosixPath("layer") / f"a{number:03d}" / "lower_harness"
        current = self.versions.current()
        if kind == "round":
            target = self.workspace / work
            target.parent.mkdir(parents=True, exist_ok=True)
            target.parent.chmod(0o777)
            shutil.copytree(self.versions.path(current["version"]), target)
            for path in [target, *target.rglob("*")]:
                path.chmod(0o777 if path.is_dir() else 0o666)
        act = {"id": f"a{number:03d}", "round": round_, "kind": kind, "state": "open", "opened_at": _now(),
               "turns": 0, "answered_turns": 0, "agent_ops": 0,
               "decision": None, "lower_version": current["version"],
               "workdir": str(work) if kind == "round" else None,
               "committed": False,
               "side_effect_mutated": False,
               "boundary_seq": self._current_boundary_seq if self._current_boundary_seq is not None else round_,
               "retry_count": 0,
               "deadline_mono": time.monotonic() + self.activation_timeout_s}
        if self._idle is not None and kind == "round":
            act["idle"] = {"seq": self._idle["seq"], **self._idle["facts"]}
            act["agent_stated_reason"] = self._idle.get("agent_stated_reason")
        updates, self.own_updates = self.own_updates, []
        if any(bool(update.get("reset_session")) for update in updates):
            act["reset_session"] = True
        act["brief"] = self._brief(act, updates)
        act["harness_updates"] = [update.get("version") for update in updates if update.get("version")]
        if len(self.activations) > 0 and self._checkpoint_pinner is not None:
            try:
                self._pre_activation_checkpoint = self._checkpoint_pinner()
            except Exception:  # noqa: BLE001 - fail closed to "active"
                self._pre_activation_checkpoint = None
        elif len(self.activations) == 0:
            self._pre_activation_checkpoint = None
        # History is on disk, this activation in it, before the Agent can see the activation; and no other
        # writer can put an older snapshot over it in between, because the history lock is held until the
        # activation is published. The file is written outside ``_cond``, which the Agent waits on.
        with self._history_lock:
            self._write_history(current=act)
            with self._cond:
                self.current = act
                self._cond.notify_all()
        self.host.trajectory_journal().append("layer_activation_opened", index=self.index, activation=act["id"],
                                              round=round_, kind=kind)
        # The wait watches three things, not one. The deadline is the least
        # informative of them: in ``epfl6-layered-20261103f`` a review that
        # could never be answered held a lease for its full six hours because
        # nothing else was looked at. A **round** activation whose lower run has
        # gone is undecidable rather than slow -- a commit installs its harness
        # through that run's own child-control socket -- so it is closed as the
        # absence of a decision, naming why, as soon as the run ends. A final
        # review is not checked that way: it is opened *because* the lower run
        # ended, and only when it completed.
        #
        # What is deliberately **not** here is how long to wait for an Agent
        # that is merely slow to answer. That is a policy number, it changes
        # every run's behaviour, and it belongs to whoever runs the platform:
        # ``docs/KNOWN_ISSUES.md``.
        deadline = float(act["deadline_mono"])
        gone = ""
        with self._cond:
            while act["state"] == "open" and not self._stop.is_set():
                if self._finish_requested():
                    gone = "finish requested while this activation was open"
                    break
                if self._degraded:
                    gone = f"layer degraded ({self._degraded_reason or 'upper worker exhausted'})"
                    break
                left = float(act.get("deadline_mono", deadline)) - time.monotonic()
                if left <= 0:
                    break
                if kind == "round" and not self._lower_running():
                    gone = ("the lower run ended while this activation was open; no harness change "
                            "can reach a run that has gone")
                    break
                self._cond.wait(min(left, self._watch_s, 0.5))
        if act["state"] == "open":
            self._close(act, self._no_decision(act, gone or "activation timed out without a decision"))
        return act

    @staticmethod
    def _no_decision(act: Mapping[str, Any], note: str) -> dict:
        """The record for an activation the Host closed because nothing was decided.

        In ``epfl6-layered-20261102b`` the layer worker image had no ``claude``
        binary, so every one of its 40 turns per activation returned
        "claude-code engine is not installed"; all three activations closed as
        ``{"kind": "pass", "note": "no decision within 40 turns", "auto":
        true}``, which is byte for byte what a layer that had read the round
        and deliberately declined would write. The run looked like three
        rounds of layering, contained none, and was reported as the mechanism
        working.

        So this is not a ``pass``. It carries
        :class:`~multivac_rsi.improvement_object.DecisionOutcome.NO_DECISION`, the
        reason there was none and the turn counts behind it, and ``_close``
        records it in the ledger as the absence of a decision -- which nothing
        carrying grounds can be mistaken for.
        """
        ops, answered = act.get("agent_ops", 0), act.get("answered_turns", 0)
        if not ops and answered:
            # v02acc-ai4ai-double-20261111a is the other half of this hole.
            # Every one of the 40 turns answered, so ``answered_turns`` was 40
            # and ``_record_turn_failure`` never fired -- and the layer had
            # still done nothing at all: the platform's own process boundary
            # clears the capability set before exec, so codex's bwrap sandbox
            # could not start a single command and the session spent 5.0M
            # tokens reporting that it could not read the round or run
            # ``multivac-rsi layer pass``. Turn counts cannot tell that from a
            # layer that read the round and deliberately declined, because in
            # both of them every turn answers.
            #
            # What separates them is whether the layer ever reached its own
            # CLI: ``await`` and ``turn_end`` are issued by the runner process,
            # which needs no shell, while every operation that reads the run
            # below or ends the activation can only arrive from a working one.
            # Zero of those, with turns that answered, is a session that talked
            # and never acted.
            note = (note + "; the layer answered " + str(answered)
                    + " turns and issued no layer operation, so it never read the round below it "
                      "-- its own tooling could not run")
        return {"kind": "no_decision", "outcome": DecisionOutcome.NO_DECISION.value,
                "note": note, "auto": True,
                "turns": act.get("turns", 0), "answered_turns": answered,
                "agent_operations": ops}

    def _decision_record(self, act: Mapping[str, Any], decision: Mapping[str, Any]) -> Decision:
        """The typed record of what this activation did or did not decide.

        A commit or a revert selected a version; a ``pass`` read the round and
        declined; anything the Host closed itself decided nothing. The grounds
        are the note the Agent wrote, and :class:`Decision` cannot be built
        without them, so a stall cannot borrow the shape of a pass.
        """
        kind = str(decision.get("kind") or "")
        considered = tuple(record["version"] for record in self.versions.records())
        selected = decision.get("version")
        if kind == "no_decision":
            outcome, selected, grounds = DecisionOutcome.NO_DECISION, None, ""
        elif kind in {"pass", "continue"}:
            # ``continue`` changes nothing either; its message is its grounds.
            outcome, selected, grounds = DecisionOutcome.DECLINED, None, str(decision.get("note") or "")
        else:
            outcome, grounds = DecisionOutcome.SELECTED, str(decision.get("note") or "")
            if selected is not None and str(selected) not in considered:
                considered = considered + (str(selected),)
        return Decision(
            decision_id=f"L{self.level}:{act['id']}", object_id=f"L{self.level}:lower_harness",
            step=f"L{self.level} activation {act['id']} after round {act.get('round')}",
            outcome=outcome, considered=considered, selected=selected, grounds=grounds,
            reason=str(decision.get("note") or "") if outcome is DecisionOutcome.NO_DECISION else "",
            from_versions=(str(act["lower_version"]),) if act.get("lower_version") else (),
            author=f"L{self.level}", at=time.time(),
            detail={"kind": kind, "activation_kind": act.get("kind"),
                    "turns": act.get("turns"), "answered_turns": act.get("answered_turns"),
                    "agent_operations": act.get("agent_ops", 0),
                    "auto": bool(decision.get("auto", False))})

    def _close(self, act: dict, decision: dict) -> None:
        with self._cond:
            if act["state"] != "open":
                return
            if not decision.get("auto"):
                # The Agent decided inside a turn that has not ended yet, so
                # layer.turn_end never ran for it and never credited it. It
                # plainly answered -- it issued this very gate call -- and
                # leaving it uncredited made a real decision read
                # answered_turns 0, which is the signal for an activation
                # nobody spoke in. Seen live: epfl6-layered-20261102c L1 a001
                # closed turns 1, answered_turns 0 on a grounded pass.
                act["turns"] += 1
                act["answered_turns"] += 1
            try:
                record = self._decision_record(act, decision)
                self.ledger.record_decision(record)
                decision = {**decision, "decision_id": record.decision_id,
                            "outcome": record.outcome.value}
            except (ImprovementObjectError, OSError) as error:
                # A failed ledger write must not wedge the stack, and must not
                # read as a recorded decision either.
                decision = {**decision, "decision_record_error": type(error).__name__}
            if decision.get("kind") != "no_decision":
                act["committed"] = True
            act.update(state="closed", decision=decision, closed_at=_now())
            closed = {key: value for key, value in act.items() if key != "brief"}
            self.activations.append(closed)
            self.current = None
            self._cond.notify_all()
        if self._checkpoint_pinner is not None:
            try:
                self._pre_activation_checkpoint = self._checkpoint_pinner()
            except Exception:  # noqa: BLE001 - fail closed if checkpoint missing/corrupt
                self._pre_activation_checkpoint = None
        # The record closed here, not ``self.activations[-1]`` read after the lock: by then another
        # activation may have been closed after this one, and this one would be lost from the file.
        with (self.root / "activations.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(closed, ensure_ascii=False) + "\n")
        self.host.trajectory_journal().append("layer_activation_closed", index=self.index, activation=act["id"],
                                              round=act["round"], decision=decision["kind"],
                                              version=decision.get("version"), auto=decision.get("auto", False),
                                              turns=act["turns"], answered_turns=act["answered_turns"],
                                              agent_operations=act.get("agent_ops", 0),
                                              outcome=decision.get("outcome"),
                                              decision_id=decision.get("decision_id"))
        self._write_history()

    def _lower_finished(self, record: Mapping) -> None:
        """The lower run has ended. Review it only if a review can still decide.

        Two shapes were seen on record and both are closed here.

        An activation still **open** when the lower run ends cannot be acted
        on: a commit installs its harness through the lower run's own
        child-control socket, and that run is gone. It is closed as the absence
        of a decision, naming why, rather than left to run down its deadline --
        and rather than being silently overwritten by the final review that
        follows, which is what opening one on top of it used to do.

        And a lower run that did **not complete** gets no final review at all.
        In ``epfl6-layered-20261103f`` L0's controller exited with returncode 1
        at 12:07:11Z; the parent journalled ``layer_lower_finished`` 8 seconds
        later -- noticing was never the problem -- and then opened a final
        review it held for exactly ``activation_timeout_s``, 6 hours, while the
        upper Agent's driver logged 715 upstream failures and never answered.
        The run ended with no sealed result. A review of a run that failed can
        change nothing: there is no next round for a harness to reach, and the
        rounds it would reflect on were cut short by the failure rather than by
        the harness. **How long to wait for an Agent that is merely slow** is a
        policy number and is not decided here; it is in
        ``docs/KNOWN_ISSUES.md``.
        """
        state = str(record.get("state") or "")
        completed = state == "completed"
        self.lower_result = {key: record.get(key) for key in ("state", "returncode", "result", "usage", "run_dir")}
        self.host.trajectory_journal().append("layer_lower_finished", index=self.index, state=state,
                                              ok=(record.get("result") or {}).get("ok"))
        with self._cond:
            open_act = self.current
        if open_act is not None and open_act["state"] == "open":
            self._close(open_act, self._no_decision(
                open_act, f"the lower run ended ({state}) while this activation was open; no harness "
                          "change can reach a run that has gone"))
        status_path = Path(record["run_dir"])
        if not self.lower_is_layer:
            self.rounds = round_scores(status_path)
        # The base run may stop after a round without holding at its boundary: review up to its last round.
        last_round = max(self.handled_round, len(self.rounds))
        # A review needs at least one round to look back on, and a lower run
        # that can still be acted on at all.
        if (self.final_review and last_round and completed and not self._stop.is_set()
                and not self._finish_requested() and not self._degraded):
            self._activate(last_round, "final")
        elif self.final_review and last_round and (not completed or self._finish_requested() or self._degraded):
            skip_reason = ("finish requested before final review" if self._finish_requested()
                           else "upper layer degraded before final review" if self._degraded
                           else "the lower run did not complete, so a review of it cannot decide anything")
            self.host.trajectory_journal().append(
                "layer_final_review_skipped", index=self.index, round=last_round, lower_state=state,
                returncode=record.get("returncode"), reason=skip_reason)
        with self._cond:
            self.finished = True
            self._cond.notify_all()
        self._write_history()

    # ---- the Agent's view
    def _base_run_dir(self) -> Path | None:
        try:
            run = Path(self.service.get(self.lower_id).run_dir)
        except Exception:  # noqa: BLE001 - best-effort objective brief enrichment
            return None
        if not self.lower_is_layer:
            return None if run.is_symlink() else run
        for _ in range(max(0, self.index - 1)):
            if run.is_symlink():
                return None
            heval_dir = run / "heval"
            frozen_dir = heval_dir / "frozen_candidates"
            if heval_dir.is_symlink() or frozen_dir.is_symlink():
                return None
            if frozen_dir.is_dir():
                return run
            children_dir = run / "children"
            if children_dir.is_symlink():
                return None
            if not children_dir.is_dir():
                return None
            lower: list[Path] = []
            for child_dir in sorted(children_dir.iterdir()):
                if child_dir.is_symlink():
                    return None
                if not child_dir.is_dir():
                    continue
                child_run = child_dir / "run"
                if child_run.is_symlink():
                    return None
                if child_run.is_dir():
                    lower.append(child_run)
            if len(lower) != 1:
                return None
            run = lower[0]
        return None if run.is_symlink() else run

    def _brief(self, act: Mapping, updates: list[dict]) -> str:
        # Three kinds of thing can be below a layer and the brief names which:
        # another layer, an Agent session working the base task, or a
        # configured loop with no Agent deciding anything inside it. Calling
        # the third one "the base task Agent (L0)" told the one layer that can
        # replace an algorithm that it was reviewing a model.
        # Written out rather than reusing lower_has_loop_object: that is true for
        # a layer below too, and this branch has already handled that case above.
        loop_below = self.lower_cycle == "configured_loop"
        if self.lower_is_layer:
            lower = f"L{self.level - 1}, the layer Agent that improves the harness of L{self.level - 2}"
        elif loop_below:
            lower = (f"L{self.level - 1}, a configured loop: a declared structure of operations that the "
                     "platform's loop runner walks round after round, with no Agent deciding inside it")
        else:
            lower = f"L{self.level - 1}, the base task Agent"
        # A configured loop's rounds are not a base task Agent's rounds either,
        # and the same brief carries both.
        whose = "the cycle below you" if loop_below else "the base task"
        lines = [f"[layer L{self.level}] " + (
            f"Round {act['round']} of {whose} finished and the stack holds before the next round. "
            f"This is your activation {act['id']}." if act["kind"] == "round" else
            f"The run of {whose} has finished. This is your final review; nothing you decide now "
            "can reach it.")]
        if act.get("idle"):
            idle = act["idle"]
            base = idle.get("lower") if idle.get("escalated") else idle
            base = base if isinstance(base, Mapping) else {}
            if idle.get("escalated"):
                lines[0] = (f"[layer L{self.level}] The base task Agent (L{idle.get('from_level')}) has stopped "
                            f"making progress, and {idle.get('unanswered_by')} did not act on it: its decision was "
                            f"{idle.get('decision')!r}" + (f" ({idle.get('note')})" if idle.get("note") else "")
                            + f". The report has come to you. This is your activation {act['id']}.")
            else:
                lines[0] = (f"[layer L{self.level}] The run below you has stopped trying: no accepted submission, "
                            f"no evaluation or job finishing, for {base.get('idle_seconds')} s "
                            f"({base.get('idle_turns')} observations of it), with nothing running. It is held "
                            f"until you answer. This is your activation {act['id']} (idle report "
                            f"{base.get('reports')}).")
            if base.get("rounds_since_best") is not None:
                lines.append(f"Scored rounds since its best ({base.get('best_attempt_id')}, score "
                             f"{base.get('best_score')}, {base.get('direction')}): {base.get('rounds_since_best')}.")
            if base.get("on_exhausted") == "end":
                lines.append(f"After {base.get('reports_allowed')} such reports with no new submission the run "
                             "below ends as 'plateau' and its best-scored candidate goes to the final protocol. A "
                             "harness or loop you hand down now restarts its count but does not clear the reports: "
                             "only a submission does.")
            else:
                lines.append("The run does not end because it stopped. You must answer: hand down a change of "
                             "approach (commit, commit_loop, commit_patch or revert), or tell it to continue with "
                             "`multivac-rsi layer continue -m \"<your message to the lower Agent>\"`. Either is "
                             "delivered to the lower Agent, which is told to make a new attempt. A pass, or a "
                             "hand-down of the version it already runs, is no answer: the report then goes to the "
                             "layer above you, and at the top the platform answers with its own message. Each "
                             "report without a new submission doubles the wait before the next one, up to 4 h.")
            lines.append(f"Refused submissions so far: {base.get('refused_submits')} (a refused one is not "
                         "progress).")
            if act.get("agent_stated_reason"):
                lines.append("What the lower Agent wrote as its own next step (its own words, not a platform "
                             "finding):\n" + str(act["agent_stated_reason"]))
        lines.append(f"The layer below you is {lower}.")
        if self.stack_editor is not None:
            tree = self.stack_editor.tree
            lines.append(f"The stack as it stands: {tree.height} high, process newloops "
                         + ", ".join(tree.paths()) + f"; your lower run is {self.stack_below()}.")
        lines.append(f"Rounds of {whose} so far (round, attempt, score as it was measured):"
                     if loop_below else
                     "Base task rounds so far (round, attempt, score as the base Agent saw it):")
        for row in self.rounds:
            lines.append(f"  round {row.get('round')}: {row.get('attempt_id')} score={row.get('score')}")
        if not self.rounds:
            lines.append("  (none recorded)")
        if act["kind"] == "round":
            if isinstance(self.lower_since_best, Mapping):
                since_val = self.lower_since_best.get("rounds_since_best")
                if isinstance(since_val, int) and not isinstance(since_val, bool):
                    lines.append(f"Objective state: rounds_since_last_selection_change={since_val}.")
            base_run_dir = self._base_run_dir()
            if base_run_dir is not None:
                recent_diff = recent_round_diff_stat(base_run_dir, self.rounds)
                if recent_diff:
                    s = recent_diff["diff_stat"]
                    lines.append(
                        f"Recent round diff (R{recent_diff['round_a']} -> R{recent_diff['round_b']}): "
                        f"{s['files_changed']} file(s) changed (+{s['insertions']}/-{s['deletions']} lines)."
                    )
        mine = [a for a in self.activations if a.get("decision")]
        if mine:
            lines.append("Your earlier activations:")
            for a in mine[-12:]:
                d = a["decision"]
                lines.append(f"  {a['id']} after round {a['round']}: {d['kind']}"
                             + (f" -> {d['version']}" if d.get("version") else "") + f" ({d.get('note', '')[:300]})")
        current = self.versions.current()
        if loop_below:
            # The harness of a run whose rounds are a configured loop belongs
            # to the short Agent session that follows the loop, not to the
            # loop: "currently runs" would point this layer at the wrong
            # object, which is the one thing it must not be wrong about.
            lines.append(f"The harness version L{self.level - 1} holds is {current['version']}; it belongs to the "
                         "Agent session that follows the loop, not to the loop itself. All versions and their "
                         "notes are in layer/versions/ and layer/history.json of your workspace.")
        else:
            lines.append(f"L{self.level - 1} currently runs harness {current['version']}; all versions and notes "
                         "are in layer/versions/ and layer/history.json of your workspace.")
        for update in updates:
            if update.get("agents_md"):
                lines.append(f"Your own harness changed ({update['source']}, {update.get('version')}): "
                             f"{update.get('note', '')}\nIts AGENTS.md now reads:\n\n{update['agents_md']}")
            elif update.get("note"):
                lines.append(f"Note from {update['source']}: {update['note']}")
        if act["kind"] == "round" and loop_below:
            lines.append(
                "Your improvement object is the cycle below you, so the decision this activation wants is a "
                "loop: `multivac-rsi layer commit-loop -m \"<what you changed and why>\" --loop <file.json>` (or "
                "`--loop-from-inventory <key>` for a structure .rsi/inventory.json already holds) hands "
                f"L{self.level - 1} a different structure, which it runs from its next round, and ends this "
                "activation exactly as a commit would. A structure speaks for all six positions of one cycle, "
                "never declares the Agent at experiment, and carries no rounds and no driver -- those stay the "
                "lower run's own configuration.")
            seen = self.lower_structure or {}
            if seen.get("digest"):
                lines.append(
                    f"The loop below is at structure version {seen.get('version')}, digest {seen['digest']}. "
                    "For a change smaller than a whole structure -- one operation's options, one plugin, one "
                    "operation inserted or removed -- end the activation with `multivac-rsi layer commit-patch -m "
                    "\"<what and why>\" --patch <file.json>` (or `--patch-from-inventory <key>`), a "
                    "multivac_rsi.loop_patch.v1 object whose base_version is that digest (`--base-version <digest>` "
                    "sets it). A patch written against another version is refused as a conflict and changes "
                    "nothing; read `multivac-rsi layer status` for the current digest and write it again. A "
                    "committed loop selects only allowlisted plugins: names the platform registers, the task "
                    "package's own code, and module:attr targets the run configuration declared; any other "
                    "module:attr is refused (not_allowed). A new kind of step is a define_op carrying an "
                    "multivac_rsi.opdef.v1 definition (kind prompt or prompt_edit, a template, inputs, outputs) "
                    "selected with plugin prompt / prompt_edit and options.definition = its name, which the "
                    "patch pins to name@sha256. A definition of kind script carries code instead (files, "
                    "an entry, argv, cpu <= 4, mem_gb, timeout_s, max_evaluations): selected with plugin "
                    "script, it runs in its own CPU-only, offline lease that sees the candidate part and "
                    "its inputs and nothing of the evaluator, and returns candidate_text and its declared "
                    "outputs; with max_evaluations > 0 it may ask for that many measurements, made at "
                    "options.evaluate_level, which must be an unbilled level. A definition of kind atomic "
                    "(plugin atomic) extends this with declarative capabilities (model, workspace_edit, "
                    "probe_eval) for metered model calls, multi-file candidate_files/candidate_deletes, "
                    "and bounded probe evaluations. A script or atomic op that names an evaluator-side "
                    "path is refused when it is defined.")
            if not self.lower_object:
                lines.append(
                    "A loop commit will be refused until this layer names the improvement object of the cycle "
                    f"below it: declare lower_object in layers[{self.index - 1}] of the run configuration. Until "
                    "then the decisions open to you are the harness ones and pass.")
            lines.append(OBSERVATION_LINE.format(below=self.level - 1))
            lines.append(
                f"The other endings: `multivac-rsi layer pass -m \"<why>\"` leaves the cycle below as it is; editing "
                f"{act['workdir']}/ (AGENTS.md and skills/*.md) and `multivac-rsi layer commit -m \"<why>\"`, or "
                "`multivac-rsi layer revert vNNN -m \"<why>\"`, decides on that Agent session's harness instead.")
        elif act["kind"] == "round":
            lines.append(OBSERVATION_LINE.format(below=self.level - 1))
            lines.append(f"Edit {act['workdir']}/ (AGENTS.md and skills/*.md; it holds {current['version']}) and "
                         "end this activation with `multivac-rsi layer commit -m \"<what you changed and why>\"`, which "
                         f"applies it to L{self.level - 1} before its next round, or `multivac-rsi layer pass -m \"<why>\"`."
                         " `multivac-rsi layer revert vNNN -m \"<why>\"` restores an earlier version.")
        else:
            lines.append("Review the whole run, write layer/RETROSPECTIVE.md in your workspace, then end with "
                         "`multivac-rsi layer pass -m \"<summary>\"`.")
        # The budget was the one fact the brief withheld: the Host closes the
        # activation after max_turns and recorded "no decision within 40 turns"
        # against a layer that had never been told there were 40.
        lines.append(f"You have {self.max_turns} turns in this activation; the platform closes it as "
                     "no decision when they run out, and every turn that ends without one of the "
                     "endings above costs one. Each turn's platform notice says how many are left.")
        lines.append("Observe with `multivac-rsi layer status|history|trajectory|trace|files|read|diff`"
                     + (" and `multivac-rsi layer ssh <lease> -- <cmd>`." if self.lower_ssh else "."))
        return "\n".join(lines)

    def _mirror(self, record: Mapping) -> None:
        target = self.workspace / "layer/versions" / record["version"]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.versions.path(record["version"]), target)
        with (self.workspace / "layer/versions/versions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def open_activation(self) -> dict | None:
        """The activation open right now, brief included, or None."""
        with self._cond:
            act = self.current
        return dict(act) if act else None

    def history(self, current: Mapping | None = None) -> dict:
        """The layer's record as ``history.json`` holds it; ``current`` stands for the open activation
        when given (an activation about to be published)."""
        current = dict(current) if current is not None else self.open_activation()
        return {"schema_version": LAYER_SCHEMA, "index": self.index, "level": self.level,
                "origin": self.origin, "rounds": list(self.rounds),
                "activations": list(self.activations),
                "open_activation": {k: v for k, v in current.items() if k != "brief"} if current else None,
                "versions": self.versions.records(), "handled_round": self.handled_round,
                "finished": self.finished, "lower": self.lower_result,
                "declaration": {"depth": self.structure.depth, "structure": self.structure.to_dict()}}

    def _write_history(self, current: Mapping | None = None) -> None:
        """Write ``history.json``, the run's copy and the Agent's, from a snapshot taken now.

        Two threads write it: the coordinator's (boundaries; ``finished`` when the run below ends) and the
        Agent's decision thread (after it closes an activation). Each used to take its snapshot and write
        it with no lock between the two, so a decision thread holding a snapshot from before ``finished``
        was set could replace the coordinator's file after it, and nothing wrote again: a layer that had
        ended read as still running. Snapshot and write now happen under one lock per coordinator, so the
        file last written holds the last snapshot taken, and a write that follows a change carries it.

        Lock order is ``_history_lock``, then ``_cond`` (:meth:`history` copies the open activation under
        ``_cond``). This is never called with ``_cond`` held, so no thread waits for one lock while holding
        the other, and the Agent's :meth:`await_activation`, which waits on ``_cond``, is not held up by
        the file writes: ``_cond`` is held for the copy alone.
        """
        with self._history_lock:
            value = self.history(current)
            _atomic_json(self.root / "history.json", value)
            try:
                _atomic_json(self.workspace / "layer/history.json", value)
            except OSError:
                pass

    # ---- decisions
    def _open(self, kind: str | None = None) -> dict:
        with self._cond:
            act = self.current
        if act is None or act["state"] != "open":
            raise LayerError("no activation is open; you act only when the stack activates you", "policy")
        if kind is not None and act["kind"] != kind:
            raise LayerError("the base task has finished; this final review cannot change a harness", "policy")
        return act

    def commit(self, note: str, *, source: Path | None = None, kind: str = "commit",
               reverts: str | None = None, reset_session: bool = False) -> dict:
        act = self._open("round")
        if not isinstance(note, str) or not note.strip():
            raise LayerError("commit needs -m with what you changed and why", "invalid")
        source = source or (self.workspace / act["workdir"])
        note = scrub(note)[:4000]
        reset = bool(reset_session)

        def apply(path, version):
            with self._cond:
                act["side_effect_mutated"] = True
            self.service.control(self.lower_id).call(
                "layer_apply_harness",
                path=str(path),
                version=version,
                note=note,
                reset_session=reset,
            )
        try:
            record = self.versions.add(source, round_=act["round"], kind=kind, note=note,
                                       author=f"L{self.level}", reverts=reverts, apply=apply)
        except (ValueError, OSError) as error:
            raise LayerError("harness rejected: " + scrub(str(error))[:400], "invalid") from None
        with self._cond:
            act["committed"] = True
        path = self.versions.path(record["version"])
        self._mirror(record)
        if self.propagate_up and self.lower_is_layer:
            self._propagate(path, record["version"], record["note"], origin=self.index)
        decision = {"kind": kind, "version": record["version"], "note": record["note"]}
        if reset:
            decision["reset_session"] = True
        self._close(act, decision)
        result = {"committed": record["version"], "files": record["files"],
                  "diff": harness_diff(self.versions.path(record["parent"]) if record["parent"] else None, path)}
        if reset:
            result["reset_session"] = True
        return result

    def commit_loop(self, note: str, loop: Mapping) -> dict:
        """Commit the cycle below, as the layer above declares it.

        This is the output ``ObjectKind.LOOP`` was added for: "a layer is a
        whole three-block cycle whose improvement object is the cycle below
        it". That kind requires ``inner_object_id`` -- the object of the cycle
        below -- and says why in as many words: the reference is what makes
        layering a declaration rather than a mechanism. So a layer that cannot
        name it does not get to commit a loop, and is told what to declare
        instead of being given a guess.

        The structure is checked here as well as on arrival, with the same two
        calls a run configuration goes through at launch. The error for a loop
        the configuration language would not accept belongs to the layer that
        wrote it, in its own gate reply, not in a socket error after the fact.
        """
        from multivac_rsi.loop_structure import parse_declared_loop, require_total
        act = self._open("round")
        if not isinstance(note, str) or not note.strip():
            raise LayerError("commit_loop needs a message with what you changed and why",
                             "invalid")
        # Both preconditions live in one place. They were written out here as
        # well, character for character, which is two copies of a refusal an
        # Agent reads and acts on -- so a later edit to one of them would have
        # given the two decision paths different words for the same state.
        self._loop_below_or_refuse()
        try:
            structure = require_total(parse_declared_loop(dict(loop or {})),
                                      where=f"the loop L{self.level} commits")
        except (ValueError, TypeError) as error:
            raise LayerError("loop rejected: " + scrub(str(error))[:400], "invalid") from None
        stacked = layer_operations(structure) if not self.lower_is_layer else ()
        if stacked:
            # It would pass every check above and fail in the lower run at the
            # round it took effect: the layer operation is executed only by a
            # layer run, which hands it the stack it drives ("a layer with
            # nothing below it", :func:`layer`). A configured loop has none.
            raise LayerError(
                "loop rejected: it selects the 'layer' operation at " + ", ".join(stacked)
                + "; that operation runs only in a layer run with a stack below it, and the "
                "configured loop below this layer has none, so it would fail at the first round "
                "it took effect. Layers are stacked in the run configuration, not committed",
                "invalid")
        note = scrub(note)[:4000]
        number = len(self.activations)
        root = Path(self.workspace) / "layer" / f"a{number:03d}" / "lower_loop"
        root.mkdir(parents=True, exist_ok=True)
        (root / "loop.json").write_text(
            json.dumps(structure.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        declaration = ObjectDeclaration(
            object_id=f"L{self.level}-lower-loop", kind=ObjectKind.LOOP,
            inner_object_id=self.lower_object, declared_by="algorithm",
            note=f"the cycle L{self.level - 1} runs, as L{self.level} declares it",
            parts=(ObjectPart(name="declaration", role=PartRole.CONFIG,
                              location="loop.json", mutable=True),))
        with self._cond:
            prev_mutated = bool(act.get("side_effect_mutated", False))
            act["side_effect_mutated"] = True
        try:
            version = self.ledger.commit_boundary(
                declaration, root, produced_by=f"L{self.level}/a{number:03d}",
                author=f"L{self.level}", note=note)
        except ImprovementObjectError as error:
            with self._cond:
                act["side_effect_mutated"] = prev_mutated
            raise LayerError("loop rejected: " + scrub(str(error))[:400], "invalid") from None
        self.service.control(self.lower_id).call(
            "layer_apply_loop", loop=structure.to_dict(), version=version.version_id, note=note,
            author=f"L{self.level}")
        with self._cond:
            act["committed"] = True
        self._close(act, {"kind": "loop", "version": version.version_id, "note": note})
        return {"committed": version.version_id, "depth": structure.depth,
                "object": declaration.object_id, "inner_object": self.lower_object}

    def commit_patch(self, note: str, patch: Mapping) -> dict:
        """Commit a typed edit of the cycle below (``multivac_rsi.loop_patch``).

        The finer-grained sibling of :meth:`commit_loop`: the same
        preconditions -- the cycle below is a configured loop and this layer
        names its improvement object -- and the same ledger record, of the
        structure the patch produces. The patch itself is applied by the lower
        run against the structure it is walking, which is the only place the
        ``base_version`` can be compared truthfully; a refusal there comes
        back as this call's error with its code (``conflict`` for a stale
        base), and the activation stays open so the Agent can write it again
        or decide otherwise.
        """
        from multivac_rsi.loop_patch import LoopPatchError, is_channel_patch, read_patch
        act = self._open("round")
        if not isinstance(note, str) or not note.strip():
            raise LayerError("commit_patch needs a message with what you changed and why", "invalid")
        journal = self.host.trajectory_journal()
        try:
            if is_channel_patch(read_patch(dict(patch or {}))):
                return self._commit_channel_patch(act, note, read_patch(dict(patch)))
        except LoopPatchError:
            pass  # refused below with the loop patch's own record
        self._loop_below_or_refuse()
        try:
            patch = read_patch(dict(patch or {}))
        except LoopPatchError as error:
            journal.append("loop_patch_refused", index=self.index, round=act["round"],
                           author=f"L{self.level}", op_index=error.op_index, code=error.code,
                           reason=scrub(error.describe())[:600], source="layer")
            raise LayerError("patch rejected: " + scrub(error.describe())[:1500], error.code) from None
        note = scrub(note)[:4000]
        with self._cond:
            prev_mutated = bool(act.get("side_effect_mutated", False))
            act["side_effect_mutated"] = True
        try:
            applied = self.service.control(self.lower_id).call(
                "layer_apply_patch", patch=patch, note=note, author=f"L{self.level}")
        except ChildRunError as error:
            with self._cond:
                act["side_effect_mutated"] = prev_mutated
            journal.append("loop_patch_refused", index=self.index, round=act["round"],
                           author=f"L{self.level}", op_index=None, code=error.code,
                           reason=scrub(str(error))[:600], source="layer")
            raise LayerError(scrub(str(error))[:2000], error.code) from None
        with self._cond:
            act["committed"] = True
        number = len(self.activations)
        root = Path(self.workspace) / "layer" / f"a{number:03d}" / "lower_loop"
        root.mkdir(parents=True, exist_ok=True)
        (root / "loop.json").write_text(
            json.dumps(applied.get("loop") or {}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (root / "patch.json").write_text(json.dumps(patch, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
        decision = {"kind": "patch", "note": note, "structure_digest": applied.get("digest"),
                    "base_version": applied.get("base_version"),
                    "structure_version": applied.get("next_version"),
                    "ops": applied.get("ops")}
        try:
            version = self.ledger.commit_boundary(
                self._loop_declaration(), root, produced_by=f"L{self.level}/a{number:03d}",
                author=f"L{self.level}", note=note)
            decision["version"] = version.version_id
        except ImprovementObjectError as error:
            # The lower run already holds the patch; the ledger row is the
            # record of it, and its absence is said rather than hidden.
            decision["ledger_error"] = scrub(str(error))[:400]
        self.lower_structure = {**(self.lower_structure or {}), "digest": applied.get("digest"),
                                "pending": True}
        self._close(act, decision)
        return {"committed": decision.get("version"), "structure_digest": applied.get("digest"),
                "structure_version": applied.get("next_version"), "ops": applied.get("ops"),
                "object": f"L{self.level}-lower-loop", "inner_object": self.lower_object}

    def _commit_channel_patch(self, act: dict, note: str, patch: Mapping) -> dict:
        """A derived observation channel for the Agent of the layer below (``define_channel``).

        Whatever that layer runs -- an Agent session or a configured loop -- its
        Agent's observation plan is its own, so this needs no loop below. The
        lower run installs it (``LayerLink.apply_channel_patch``), where the
        layer rule, the visible set and the script review are checked; a
        refusal comes back as this call's error and the activation stays open.
        """
        journal = self.host.trajectory_journal()
        note = scrub(note)[:4000]
        with self._cond:
            prev_mutated = bool(act.get("side_effect_mutated", False))
            act["side_effect_mutated"] = True
        try:
            applied = self.service.control(self.lower_id).call(
                "layer_apply_patch", patch=dict(patch), note=note, author=f"L{self.level}")
        except ChildRunError as error:
            with self._cond:
                act["side_effect_mutated"] = prev_mutated
            journal.append("observation_channel_refused", index=self.index, round=act["round"],
                           author=f"L{self.level}", code=error.code, reason=scrub(str(error))[:600],
                           source="layer")
            raise LayerError(scrub(str(error))[:2000], error.code) from None
        with self._cond:
            act["committed"] = True
        number = len(self.activations)
        root = Path(self.workspace) / "layer" / f"a{number:03d}" / "lower_observation"
        root.mkdir(parents=True, exist_ok=True)
        (root / "patch.json").write_text(json.dumps(dict(patch), indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
        decision = {"kind": "observation", "note": note, "observation_digest": applied.get("digest"),
                    "observation_version": applied.get("version"), "channels": applied.get("channels"),
                    "base_version": applied.get("base_version")}
        self._close(act, decision)
        return {"committed": applied.get("version"), "observation_digest": applied.get("digest"),
                "channels": applied.get("channels"), "state": applied.get("state"),
                "unchanged": bool(applied.get("unchanged"))}

    def _loop_declaration(self) -> ObjectDeclaration:
        return ObjectDeclaration(
            object_id=f"L{self.level}-lower-loop", kind=ObjectKind.LOOP,
            inner_object_id=self.lower_object, declared_by="algorithm",
            note=f"the cycle L{self.level - 1} runs, as L{self.level} declares it",
            parts=(ObjectPart(name="declaration", role=PartRole.CONFIG,
                              location="loop.json", mutable=True),))

    def _loop_below_or_refuse(self) -> None:
        """The two preconditions of any decision about the cycle below's loop."""
        if not self.lower_has_loop_object:
            # One refusal, two states, and they do not share a conclusion.
            # "Declares no cycle" is a fact about the base task. "Has not said
            # yet" is a fact about this layer's own observation, and it does not
            # license the conclusion that there is nothing below to write -- nor
            # the advice to go and edit a harness instead. So each state says
            # what it knows and asks for the action that fits it.
            if self.lower_cycle is None:
                raise LayerError(
                    f"the level below L{self.level} has not reported what it walks, so this layer "
                    "cannot yet tell whether there is a cycle below to write. This layer learns it "
                    "from the run below's own status; end the activation with "
                    "`multivac-rsi layer pass -m ...` and decide at the next one",
                    "policy")
            raise LayerError(
                f"the level below L{self.level} is an Agent session working the base task, which "
                "declares no cycle, so there is no loop object to write. Decide on its harness "
                "instead (`multivac-rsi layer commit -m ...`), or end the activation with "
                "`multivac-rsi layer pass -m ...`",
                "policy")
        if not self.lower_object:
            raise LayerError(
                "this layer cannot name the improvement object of the cycle below it, so it "
                "cannot commit a loop: declare primary_object in the lower run's "
                "configuration, or improvement_objects with exactly one entry", "policy")

    def revert(self, version: str, note: str) -> dict:
        self._open("round")
        return self.commit(note, source=self.versions.path(version), kind="revert", reverts=version)

    def pass_(self, note: str) -> dict:
        """Decline this activation, having looked. The grounds are not optional.

        Declining is a decision, so it carries grounds like any other --
        :class:`~multivac_rsi.improvement_object.Decision` refuses one without
        them. ``commit`` has always required its note; ``pass`` did not, which
        left the one decision a layer can make most often as the one with no
        required grounds, and made a pass with nothing to say shaped exactly
        like an activation nobody answered in.
        """
        act = self._open()
        grounds = scrub(str(note or ""))[:4000]
        if not grounds.strip():
            raise LayerError("pass needs -m with why you are not changing anything", "invalid")
        self._close(act, {"kind": "pass", "note": grounds})
        return {"passed": act["id"]}

    def continue_(self, message: str) -> dict:
        """Answer an idle report with a message for the lower Agent, changing nothing.

        The user's decision of 2026-11-29: a plateau must not end a run, and
        someone has to make the Agent keep trying or try another way. This is
        the "keep trying" answer; a commit is the "another way" one. The
        message is delivered to the lower Agent on release, and is the grounds
        of the decision. An empty one is no answer.
        """
        act = self._open("round")
        if not act.get("idle"):
            raise LayerError("continue answers an idle report; at a round boundary use pass or commit", "policy")
        text = scrub(str(message or ""))[:4000]
        if not text.strip():
            raise LayerError("continue needs -m with the message for the lower Agent", "invalid")
        self._close(act, {"kind": "continue", "note": text})
        return {"continued": act["id"]}

    # ---- runner
    def await_activation(self, timeout_s: float) -> dict:
        deadline = time.monotonic() + max(0.0, min(timeout_s, _POLL_CAP_S))
        with self._cond:
            while True:
                act = self.current
                if act is not None and act["state"] == "open":
                    # A runner that lost its place in an open activation gets a reminder, not the brief again.
                    first_delivery = act["id"] not in self._delivered
                    prompt = act["brief"] if first_delivery else (
                        f"[platform notice] Your activation {act['id']} (after round {act['round']}) is still "
                        "open. End it with `multivac-rsi layer commit -m ...` or `multivac-rsi layer pass -m ...`.")
                    self._delivered.add(act["id"])
                    reply = {"state": "activation", "activation": act["id"], "round": act["round"],
                             "kind": act["kind"], "prompt": prompt,
                             "activation_timeout_s": self.activation_timeout_s}
                    if first_delivery and act.get("reset_session"):
                        reply["reset_session"] = True
                    return reply
                if self.finished and act is None:
                    return {"state": "finished", "lower": self.lower_result}
                left = deadline - time.monotonic()
                if left <= 0:
                    return {"state": "waiting"}
                self._cond.wait(left)

    def _record_turn_failure(self, act: dict, error_kind, error) -> None:
        """Keep why an unanswered turn failed, once per distinct reason.

        ac001-val-ai4ai-double-20261107a closed two activations as "no decision
        within 40 turns" with answered_turns 0 and recorded **not one reason**:
        this operation took a bool, and the engine's own trace -- the only other
        place a turn error lands -- went with the session's transport. An
        activation that says the layer never spoke, without saying why, cannot
        be acted on; the run cost 10 GPU hours and left nothing to diagnose.

        Distinct reasons only, and a bounded number of them, so forty identical
        failures cost one record instead of forty. The text is redacted and
        bounded before it is written, because it comes from a provider and a
        trajectory is a deliverable.

        This is what the session **reported** about its own turn, not something
        the Host observed -- hence the ``reported_`` names in the journal. The
        layer's own ledger has been wrong about its own work before.
        """
        from multivac_rsi.provider_errors import redact_provider_text

        kind = str(error_kind)[:80] if error_kind else None
        text = redact_provider_text(error)[-300:] if error else ""
        if not kind and not text:
            return
        reason = {"error_kind": kind, "error": text or None}
        seen = act.setdefault("turn_errors", [])
        if reason in seen or len(seen) >= 5:
            return
        seen.append(reason)
        self.host.trajectory_journal().append(
            "layer_turn_failed", index=self.index, activation=act["id"],
            turn=act["turns"], reported_error_kind=kind, reported_error=reason["error"])

    def mark_side_effect_mutated(self) -> None:
        """Mark the open activation as having performed an irreversible side effect."""
        with self._cond:
            if self.current is not None and self.current.get("state") == "open":
                self.current["side_effect_mutated"] = True

    def note_agent_operation(self, op: str) -> None:
        """Count one operation that only the layer's own shell can issue.

        The runner issues ``await`` and ``turn_end`` from plain Python in the
        pod; everything else -- the views of the run below and the four
        endings -- arrives through ``multivac-rsi layer ...``, which needs a shell
        the engine can actually start. So this count, and not the turn count,
        is what says whether the layer ever got to work. See
        :meth:`_no_decision` for the run that made the difference visible.
        """
        with self._cond:
            act = self.current
            if act is not None and act.get("state") == "open":
                act["agent_ops"] = act.get("agent_ops", 0) + 1

    def _child_run_dir(self) -> Path | None:
        if self.lower_id is None:
            return None
        get_fn = getattr(self.service, "get", None)
        if not callable(get_fn):
            return None
        try:
            child = get_fn(self.lower_id)
        except (ChildRunError, KeyError, AttributeError):
            return None
        run_dir = getattr(child, "run_dir", None)
        return Path(run_dir) if run_dir is not None else None

    def _finish_requested(self) -> bool:
        if self._finish_interrupt.is_set():
            return True
        try:
            if (Path(self.host.run_dir) / "control" / "finish_request.json").is_file():
                return True
            child_dir = self._child_run_dir()
            if child_dir is not None and (child_dir / "control" / "finish_request.json").is_file():
                return True
        except OSError:
            return False
        return False

    def interrupt_for_finish(self, reason: str = "finish requested") -> None:
        """Wake any open activation wait and release a held link boundary for finish."""
        self._finish_interrupt.set()
        with self._cond:
            self._cond.notify_all()
        if self.link is not None:
            self.link.release_for_finish()

    def _wait_for_lower_finish(self, wait_timeout_s: float | None) -> dict:
        if self.lower_id is None:
            return self.lower_record()
        from multivac_rsi.controller_stop import stop_requested
        deadline = (time.monotonic() + max(0.0, float(wait_timeout_s))) if wait_timeout_s is not None else None
        while not stop_requested():
            with self._cond:
                if self.finished or self._stop.is_set():
                    break
                left = 5.0 if deadline is None else max(0.0, deadline - time.monotonic())
                if deadline is not None and left <= 0:
                    break
                self._cond.wait(min(5.0, left))
            if self.lower_id is not None:
                get_fn = getattr(self.service, "get", None)
                if callable(get_fn):
                    try:
                        child = get_fn(self.lower_id)
                        if getattr(child, "state", "running") != "running":
                            with self._cond:
                                if self.finished:
                                    break
                            if self._thread is None or not self._thread.is_alive():
                                rec = child.record()
                                self.lower_result = {
                                    key: rec.get(key)
                                    for key in ("state", "returncode", "result", "usage", "run_dir")
                                }
                                with self._cond:
                                    self.finished = True
                                    self._cond.notify_all()
                                break
                    except (ChildRunError, KeyError, AttributeError):
                        pass
        return self.lower_record()

    @staticmethod
    def _exhaust_journal_fields(exhaust_info: Mapping[str, Any] | None) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if isinstance(exhaust_info, Mapping):
            for key in ("reason", "activation_key", "replacements_in_window", "total_replacements"):
                if exhaust_info.get(key) is not None:
                    extra[f"exhaust_{key}" if key == "reason" else key] = exhaust_info.get(key)
        return extra

    def enter_graceful_finish(
        self,
        reason: str,
        *,
        exhaust_info: Mapping[str, Any] | None = None,
        wait_timeout_s: float | None = None,
    ) -> dict:
        """Signal finish down the stack, release any held boundary, and wait for L0 to seal."""
        from multivac_rsi.child_runs import child_runs
        from multivac_rsi.loop_patch import atomic_write
        from multivac_rsi.run_facts import FINISH_REQUEST

        extra = self._exhaust_journal_fields(exhaust_info)
        self.host.trajectory_journal().append(
            "layer_upper_exhausted",
            index=self.index,
            level=self.level,
            policy="graceful_finish",
            reason=reason,
            **extra,
        )
        body = {
            "schema_version": "multivac_rsi.finish_request.v1",
            "reason": "upper_layer_exhausted",
            "via": "upper_layer_exhausted",
            "at": time.time(),
            "grace_s": 60.0,
        }
        payload = (json.dumps(body, indent=2) + "\n").encode("utf-8")
        targets: list[Path] = []
        seen: set[str] = set()
        roots = [Path(self.host.run_dir), *child_runs(self.host.run_dir)]
        child_dir = self._child_run_dir()
        if child_dir is not None:
            roots.extend([child_dir, *child_runs(child_dir)])
        for directory in roots:
            key = str(directory)
            if key in seen:
                continue
            seen.add(key)
            if directory.is_symlink():
                raise ValueError(f"refusing symlinked run directory: {directory}")
            targets.append(directory)
        for directory in targets:
            if not directory.is_dir():
                continue
            req_path = directory / FINISH_REQUEST
            ctrl_dir = req_path.parent
            if ctrl_dir.is_symlink():
                raise ValueError(f"refusing symlinked control directory: {ctrl_dir}")
            ctrl_dir.mkdir(exist_ok=True)
            if req_path.is_symlink():
                raise ValueError(f"refusing symlinked finish_request path: {req_path}")
            atomic_write(req_path, payload, mode=0o644)

        if self.lower_id is not None:
            try:
                ctrl = self.service.control(self.lower_id)
                status = ctrl.call("status").get("layer") or {}
                boundary = status.get("boundary") or {}
                if boundary.get("state") == "held":
                    b_round = int(boundary.get("round") or 0)
                    b_kind = boundary.get("kind", "round")
                    b_seq = int(boundary["seq"]) if b_kind == "idle" and boundary.get("seq") else None
                    if b_kind == "round":
                        self._released_round = b_round
                        if self.handled_round < b_round:
                            self.handled_round = b_round
                    elif b_kind == "idle" and b_seq is not None:
                        self._released_seq = b_seq
                        if self.handled_seq < b_seq:
                            self.handled_seq = b_seq
                    ctrl.call(
                        "layer_release",
                        round=b_round,
                        notice="operator finish",
                        **({"seq": b_seq} if b_seq is not None else {}),
                    )
                    self._write_history()
            except (ChildRunError, OSError, KeyError, TypeError, ValueError, AttributeError):
                pass
        self._finish_interrupt.set()
        with self._cond:
            self._cond.notify_all()
        if self.link is not None:
            self.link.release_for_finish()
        return self._wait_for_lower_finish(wait_timeout_s)

    def enter_degrade_continue(
        self,
        reason: str,
        *,
        exhaust_info: Mapping[str, Any] | None = None,
        wait_timeout_s: float | None = None,
    ) -> dict:
        """Mark the upper layer degraded and keep auto-releasing boundaries until L0 finishes."""
        extra = self._exhaust_journal_fields(exhaust_info)
        with self._cond:
            self._degraded = True
            self._degraded_reason = reason
            self._cond.notify_all()
        self.host.trajectory_journal().append(
            "layer_degraded",
            index=self.index,
            level=self.level,
            policy="degrade_continue",
            reason=reason,
            last_version=(self.versions.current() or {}).get("version"),
            **extra,
        )
        return self._wait_for_lower_finish(wait_timeout_s)

    def recovery_context(self) -> dict[str, Any]:
        """Structured recovery state for upper session lease replacement and retry."""
        with self._cond:
            completed = len(self.activations)
            last_completed_round = self.activations[-1].get("round") if self.activations else None
            if last_completed_round is None and self.handled_round:
                last_completed_round = self.handled_round
            act = self.current
            if act is None:
                state: Literal["idle_initial", "idle_between", "active_uncommitted", "active"] = (
                    "idle_between" if (self._delivered or completed > 0) else "idle_initial"
                )
                return {
                    "state": state,
                    "activation_id": None,
                    "boundary_seq": self._current_boundary_seq,
                    "round": self.handled_round,
                    "handled_round": last_completed_round,
                    "completed_activations": completed,
                    "committed": False,
                    "side_effect_mutated": False,
                    "pre_activation_checkpoint": (
                        dict(self._pre_activation_checkpoint)
                        if isinstance(self._pre_activation_checkpoint, Mapping)
                        else None
                    ),
                }
            committed = bool(act.get("committed") or act.get("decision") is not None)
            mutated = bool(act.get("side_effect_mutated"))
            tracked = ("committed" in act and "side_effect_mutated" in act)
            pre_ckpt = self._pre_activation_checkpoint
            ckpt_path = Path(str(pre_ckpt["path"])) if isinstance(pre_ckpt, Mapping) and pre_ckpt.get("path") else None
            has_pre_ckpt = (
                (completed == 0)
                or self._fresh_session_recovery
                or (ckpt_path is not None and ckpt_path.is_file() and not ckpt_path.is_symlink())
            )
            if tracked and act.get("state") == "open" and not committed and not mutated and has_pre_ckpt:
                state = "active_uncommitted"
            else:
                state = "active"
            return {
                "state": state,
                "activation_id": act.get("id"),
                "boundary_seq": act.get("boundary_seq"),
                "round": act.get("round"),
                "handled_round": last_completed_round,
                "completed_activations": completed,
                "committed": committed,
                "side_effect_mutated": mutated,
                "pre_activation_checkpoint": dict(pre_ckpt) if isinstance(pre_ckpt, Mapping) else None,
            }

    def recovery_state(self) -> Literal["idle_initial", "idle_between", "active_uncommitted", "active"]:
        """Whether the upper session is idle initial, idle between, active uncommitted, or active."""
        return self.recovery_context()["state"]

    def _validate_active_retry_locked(self, activation_id: str | None = None) -> tuple[dict, Path | None, Path | None]:
        act = self.current
        if act is None or act.get("state") != "open":
            raise ValueError("cannot prepare active retry: no open activation")
        if activation_id is not None and act.get("id") != activation_id:
            raise ValueError(
                f"cannot prepare active retry: open activation {act.get('id')!r} != {activation_id!r}"
            )
        if "committed" not in act or "side_effect_mutated" not in act:
            raise ValueError("cannot prepare active retry: activation lacks rollback tracking")
        if act.get("committed") or act.get("decision") is not None:
            raise ValueError("cannot prepare active retry: activation already committed or decided")
        if act.get("side_effect_mutated"):
            raise ValueError("cannot prepare active retry: activation already mutated lower state")
        target = None
        source = None
        if act.get("workdir"):
            target = _assert_no_symlink_chain(self.workspace, act["workdir"])
            if self.workspace.resolve() not in target.resolve().parents:
                raise ValueError(f"activation workdir escapes workspace: {target}")
            source = self.versions.path(str(act["lower_version"]))
        return act, target, source

    def validate_active_retry(self, activation_id: str | None = None) -> None:
        """Validate that the open activation and its workdir can be retried safely before replacing."""
        with self._cond:
            self._validate_active_retry_locked(activation_id)

    def prepare_active_retry(self, activation_id: str | None = None, *, retry_number: int | None = None) -> dict:
        """Reset an open uncommitted activation so a replacement worker receives a clean retry."""
        with self._history_lock:
            with self._cond:
                act, target, source = self._validate_active_retry_locked(activation_id)
                if target is not None and source is not None:
                    if target.exists():
                        shutil.rmtree(target)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.parent.chmod(0o777)
                    shutil.copytree(source, target, symlinks=False)
                    for path in [target, *target.rglob("*")]:
                        path.chmod(0o777 if path.is_dir() else 0o666)
                act.setdefault("retried_attempts", []).append({
                    "turns": act.get("turns", 0),
                    "answered_turns": act.get("answered_turns", 0),
                    "agent_ops": act.get("agent_ops", 0),
                    "turn_errors": list(act.get("turn_errors") or ()),
                    "at": _now(),
                })
                act["retry_count"] = int(act.get("retry_count") or 0) + 1
                act["turns"] = 0
                act["answered_turns"] = 0
                act["agent_ops"] = 0
                act["turn_errors"] = []
                self._delivered.discard(act["id"])
                act["deadline_mono"] = time.monotonic() + self.activation_timeout_s
                act_id = act["id"]
                act_round = act.get("round")
                boundary_seq = act.get("boundary_seq")
                retry_count = int(act["retry_count"])
                history_val = self.history(act)
                self._cond.notify_all()
            _atomic_json(self.root / "history.json", history_val)
            try:
                _atomic_json(self.workspace / "layer/history.json", history_val)
            except OSError:
                pass
        self.host.trajectory_journal().append(
            "layer_activation_retry_scheduled",
            index=self.index,
            activation=act_id,
            round=act_round,
            boundary_seq=boundary_seq,
            retry=retry_number if retry_number is not None else retry_count,
        )
        return {
            "activation_id": act_id,
            "round": act_round,
            "boundary_seq": boundary_seq,
            "retry": retry_count,
        }

    def turn_end(self, answered: bool = True, error_kind=None, error=None) -> dict:
        """End one turn of the open activation; answered is whether it produced a reply.

        A turn that errored before the model ever spoke is counted but not
        credited, so an activation that ran out of turns can say whether the
        layer thought and did not decide, or never got a turn at all. The
        counts land in the ledger as the ``detail`` of its decision record.

        ``error_kind`` and ``error`` say why an unanswered turn failed; see
        :meth:`_record_turn_failure` for why they are worth carrying.
        """
        with self._cond:
            act = self.current
        if act is None or act["state"] != "open":
            return {"activation_open": False}
        act["turns"] += 1
        if answered:
            act["answered_turns"] += 1
        else:
            self._record_turn_failure(act, error_kind, error)
        if act["turns"] >= self.max_turns:
            self._close(act, self._no_decision(act, f"no decision within {self.max_turns} turns"))
            return {"activation_open": False}
        return {"activation_open": True, "turns": act["turns"],
                "turns_left": self.max_turns - act["turns"]}


# ------------------------------------------------- the registered operation
def layer(call: Mapping[str, Any]) -> dict:
    """One layer's boundary step: the entry registered in ``multivac_rsi.loop_operations``.

    The loop-operation contract and nothing beside it: one mapping in, one
    mapping out, carrying the ``lower_harness`` the operation declared. The
    stack it drives arrives as the run's ``layer_engine`` handle, the way every
    other operation is handed the run's registered resources -- a layer run
    binds it when it starts its lower layer, and there is no other way in.
    """
    engine = call.get("layer_engine")
    if engine is None or not callable(getattr(engine, "decide", None)):
        raise ValueError(
            "the layer operation is executed by a layer run, which hands it the stack it drives as "
            "the 'layer_engine' service; selecting it in a loop that has no layer stack would be a "
            "layer with nothing below it")
    return engine.decide(round_=int(call["round"]), step=str(call["step"]),
                         rounds=list(call["inputs"].get("lower_rounds") or ()),
                         options=dict(call.get("options") or {}))


#: The layer's coordinator is the ``stack`` service its operations are handed.
StackService = LayerCoordinator

__all__ = [
    "ACTIVATION_GROUP",
    "BUILTIN_ACTIVATIONS",
    "CARRIED",
    "DEFAULT_ACTIVATION_TIMEOUT_S",
    "DEFAULT_MAX_TURNS",
    "DEFAULT_ON_UPPER_EXHAUSTED",
    "HarnessVersions",
    "LAYER_OPERATION",
    "LAYER_SETTINGS",
    "LayerCoordinator",
    "NeverActivation",
    "ScheduleActivation",
    "StackService",
    "StalledActivation",
    "UPPER_EXHAUSTED_POLICIES",
    "boundary_operation",
    "check_settings",
    "declare",
    "harness_diff",
    "layer",
    "level",
    "load_activation",
    "nested_cycle",
    "own_level",
]
