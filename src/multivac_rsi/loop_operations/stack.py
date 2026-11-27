"""A layer's own cycle, as a structure of registered operations.

Until this module a layer's work at a boundary was one operation (``layer``,
at experiment->observe) wrapped in Python: waiting for the layer above,
observing the run below, consulting the activation policy, opening the
Agent's activation, checking its decision, releasing the run below and
recording what happened all lived in :class:`LayerCoordinator` methods, and
the lower cycle was ``LoopStructure.empty()`` -- a newloop that did nothing.

Here each of those is a registered operation at the position it belongs to,
and the lower run is a real ``placement: process`` newloop:

=====================  ==========================  ==============================
position               operation                    inputs -> outputs
=====================  ==========================  ==============================
observe                ``layer.await_above``        -> above_release
observe                ``layer.observe_lower``      lower_rounds -> view
observe->change        ``layer.activation``         view -> active, activation_kind
change                 ``layer.agent_activation``   view, active, above_release -> decision
change->experiment     ``layer.validate_decision``  decision -> validated
change->experiment     ``L{k-1}`` (process newloop) validated -> lower_rounds, lower_result,
                                                    lower_version; covers experiment
experiment->observe    ``layer.record``             decision, lower_version -> history_row
experiment->observe    ``layer.propagate_up``       decision -> propagated (only with propagate_up)
=====================  ==========================  ==============================

and acceptance (``accepted: base|top``) is :func:`accept`, which
``LayerEvaluation.final`` calls once.

:func:`compile_stack` turns a configuration's ``layers`` array -- through the
declaration :func:`multivac_rsi.loop_operations.layer.declare` already made of it,
which is unchanged and is still what a run records as its declaration -- into
this structure. Every operation receives the run's ``stack`` service (the
layer's :class:`~multivac_rsi.loop_operations.layer.LayerCoordinator`), which holds
the child-run service, the link upwards, the harness versions, the ledger and
the activation store; the per-round sequence is the structure's, walked by
:class:`~multivac_rsi.loop_runner.LoopRunner` like any configured loop's.

What a layer's own structure may be patched with
------------------------------------------------
A layer edits only what is strictly below it (design §3.7), so no gate path
lets a layer's Agent change its own structure. The operator may, through the
same inbox as any configured loop (``multivac-rsi run patch-loop``), and for now
only with ``set_options`` on ``layer.activation`` (the policy) and
``layer.agent_activation`` (turn cap and timeout): :func:`check_stack_patch`.
The stack itself is edited by ``insert_layer`` / ``remove_layer``, checked by
:class:`StackTree` and executed by :mod:`multivac_rsi.stack_host`.
"""
from __future__ import annotations

from typing import Any, Mapping

from multivac_rsi.loop_runner import ProcessCycle, StopLap
from multivac_rsi.loop_structure import (LoopStructure, Operation, Placement, Position,
                                    newloop_operation)

#: The registered operations of a layer's cycle, by plugin name.
AWAIT_ABOVE = "layer.await_above"
OBSERVE_LOWER = "layer.observe_lower"
ACTIVATION = "layer.activation"
AGENT_ACTIVATION = "layer.agent_activation"
VALIDATE_DECISION = "layer.validate_decision"
RECORD = "layer.record"
PROPAGATE_UP = "layer.propagate_up"
ACCEPT = "layer.accept"
STACK_OPERATIONS = (AWAIT_ABOVE, OBSERVE_LOWER, ACTIVATION, AGENT_ACTIVATION, VALIDATE_DECISION,
                    RECORD, PROPAGATE_UP, ACCEPT)

#: The service every layer operation is handed.
STACK_SERVICE = "stack"
#: What the process newloop hands back each lap, and what is in hand before the first.
LOWER_OUTPUTS = ("lower_rounds", "lower_result", "lower_version")
CARRIED = ("lower_rounds", "lower_result")
#: The options of the two operations an operator may patch, by operation.
PATCHABLE = {ACTIVATION: frozenset({"activation"}),
             AGENT_ACTIVATION: frozenset({"max_turns_per_activation", "activation_timeout_s"})}


def compile_stack(declaration: LoopStructure, *, index: int, propagate_up: bool) -> LoopStructure:
    """The executed cycle of the layer ``declaration`` describes.

    ``declaration`` is :func:`~multivac_rsi.loop_operations.layer.declare`'s output
    for this layer; its boundary operation's options are the layer's settings
    and its change newloop is the cycle below, which becomes this structure's
    process newloop unchanged.
    """
    from multivac_rsi.loop_operations.layer import DEFAULT_ACTIVATION_TIMEOUT_S, DEFAULT_MAX_TURNS
    from multivac_rsi.loop_operations.layer import boundary_operation, nested_cycle

    settings = dict(boundary_operation(declaration).options)
    below = nested_cycle(declaration)
    activation = {"activation": dict(settings.get("activation") or {"plugin": "schedule"})}
    agent = {"max_turns_per_activation": int(settings.get("max_turns_per_activation",
                                                          DEFAULT_MAX_TURNS)),
             "activation_timeout_s": float(settings.get("activation_timeout_s",
                                                        DEFAULT_ACTIVATION_TIMEOUT_S))}
    lower = newloop_operation(
        f"L{index - 1}", below, inputs=("validated",), outputs=LOWER_OUTPUTS,
        covers={Position.CHANGE_TO_EXPERIMENT: ("lower_version",),
                Position.EXPERIMENT: ("lower_result",)},
        placement=Placement.PROCESS, declared_by="algorithm")
    record = [Operation(name=RECORD, plugin=RECORD, inputs=("decision", "lower_version"),
                        outputs=("history_row",), declared_by="algorithm")]
    if propagate_up:
        record.append(Operation(name=PROPAGATE_UP, plugin=PROPAGATE_UP, inputs=("decision",),
                                outputs=("propagated",), declared_by="algorithm"))
    return LoopStructure(
        operations={
            Position.OBSERVE: (
                Operation(name=AWAIT_ABOVE, plugin=AWAIT_ABOVE, outputs=("above_release",),
                          declared_by="algorithm"),
                Operation(name=OBSERVE_LOWER, plugin=OBSERVE_LOWER, inputs=("lower_rounds",),
                          outputs=("view",), declared_by="algorithm")),
            Position.OBSERVE_TO_CHANGE: (
                Operation(name=ACTIVATION, plugin=ACTIVATION, inputs=("view",),
                          outputs=("active", "activation_kind"), declared_by="algorithm",
                          options=activation),),
            Position.CHANGE: (
                Operation(name=AGENT_ACTIVATION, plugin=AGENT_ACTIVATION,
                          inputs=("view", "active", "above_release"), outputs=("decision",),
                          declared_by="algorithm", options=agent),),
            Position.CHANGE_TO_EXPERIMENT: (
                Operation(name=VALIDATE_DECISION, plugin=VALIDATE_DECISION, inputs=("decision",),
                          outputs=("validated",), declared_by="algorithm"),
                lower),
            Position.EXPERIMENT_TO_OBSERVE: tuple(record)},
        available=CARRIED,
        note=(f"L{index} of a layer stack, as registered operations. Its lap is one round boundary: "
              f"wait for the layer above, observe L{index - 1}, consult the activation policy, open "
              f"the Agent's activation, check its decision, let L{index - 1} (another process) run "
              "its next round, and record. Compiled from the configuration's layers array by "
              "multivac_rsi.loop_operations.stack.compile_stack."))


def is_stack(structure: LoopStructure) -> bool:
    """Whether ``structure`` is a layer's own cycle (it selects the stack operations)."""
    return any(op.plugin == AWAIT_ABOVE for op in structure.at(Position.OBSERVE))


def process_newloop(structure: LoopStructure) -> Operation:
    rows = [op for op in structure.at(Position.CHANGE_TO_EXPERIMENT)
            if op.newloop is not None and op.placement is Placement.PROCESS]
    if len(rows) != 1:
        raise ValueError("a layer's cycle holds exactly one process newloop, its lower run")
    return rows[0]


def check_layer_structure(base: LoopStructure, result: LoopStructure, ops=()) -> None:
    """What a layer's own structure may become, whoever writes it.

    Four clauses. The first three say what may change; the fourth says the new
    options load. ``ops`` is the patch's operation list where there is one, and
    empty (or a single ``replace_structure``) for a structure handed down whole.

    **Why clause three is stated rather than implied.** When this rule only ran
    on an operator's patch, every op had to be ``set_options`` at one of the two
    activation positions, so "and nothing else differs" came free. A structure
    the layer above hands down whole has no ops to judge, and ``loop_host``'s
    replace path ran only ``options_refusal`` -- so a replacement could have
    installed a cycle with no ``layer.await_above``, after which the layer above
    never reaches this layer again, or moved the process newloop the run
    configuration fixed. Both authors meet one rule now.
    """
    from multivac_rsi.loop_operations.layer import check_settings, load_activation
    from multivac_rsi.loop_patch import LoopPatchError, canonical

    ops = list(ops or ())
    allowed = {f"{Position.OBSERVE_TO_CHANGE.value}:{ACTIVATION}",
               f"{Position.CHANGE.value}:{AGENT_ACTIVATION}"}
    whole = len(ops) == 1 and ops[0].get("op") == "replace_structure"
    # ``insert_layer`` / ``remove_layer`` are not refused here. Measured both
    # ways: ``read_patch`` rejects them before this runs (``unsupported``:
    # "insert_layer edits the stack, not a loop structure"), so a clause for
    # them here could never fire, and a clause that cannot fire reads as the
    # thing protecting this.
    for index, op in enumerate(ops):
        if not whole and (op.get("op") != "set_options" or op.get("at") not in allowed):
            raise LoopPatchError(
                f"a layer's own structure takes set_options at {' or '.join(sorted(allowed))} "
                f"only; {op.get('op')} at {op.get('at')!r} would change the stack itself, which is "
                "edited only by insert_layer / remove_layer (multivac_rsi.stack_host), and a layer never "
                "edits its own structure", code="not_allowed", op_index=index)
    if canonical(process_newloop(base).to_dict()) != canonical(process_newloop(result).to_dict()):
        raise LoopPatchError("the lower run's process newloop is fixed by the run configuration",
                             code="not_allowed")
    if canonical(_without_activation_options(base)) != canonical(_without_activation_options(result)):
        raise LoopPatchError(
            "a layer's own cycle may differ from the one it walks only in the options of "
            + " and ".join(sorted(allowed))
            + "; everything else -- which operations it performs, in which positions, and the "
            "lower run's newloop -- is fixed by the run configuration. A cycle without "
            f"{AWAIT_ABOVE} would also be a cycle the layer above can never reach again",
            code="not_allowed")
    for position, plugin in ((Position.OBSERVE_TO_CHANGE, ACTIVATION),
                             (Position.CHANGE, AGENT_ACTIVATION)):
        options = dict(next(op for op in result.at(position) if op.plugin == plugin).options)
        unknown = set(options) - PATCHABLE[plugin]
        if unknown:
            raise LoopPatchError(f"{plugin} takes " + ", ".join(sorted(PATCHABLE[plugin]))
                                 + "; not " + ", ".join(sorted(unknown)))
        try:
            if plugin == ACTIVATION:
                load_activation(options.get("activation"))
            else:
                check_settings(options, plugin)
        except (ValueError, TypeError) as error:
            raise LoopPatchError(f"{plugin}: {error}") from None


def _without_activation_options(structure: LoopStructure) -> dict:
    """``structure`` as a dict with the two patchable option sets taken out.

    So that clause three of :func:`check_layer_structure` compares everything a
    layer may **not** change, and nothing it may.
    """
    raw = structure.to_dict()
    for position, plugin in ((Position.OBSERVE_TO_CHANGE, ACTIVATION),
                             (Position.CHANGE, AGENT_ACTIVATION)):
        for op in raw.get("positions", {}).get(position.value, ()):
            if op.get("plugin") == plugin:
                op.pop("options", None)
    return raw


def check_stack_patch(base: LoopStructure, patch: Mapping[str, Any], result: LoopStructure) -> None:
    """An operator's patch of a layer's own structure, held to the layer's rule.

    Raises :class:`~multivac_rsi.loop_patch.LoopPatchError` (``not_allowed`` for an op
    outside what a layer structure takes, ``invalid`` for options that would
    not load). The rule itself is :func:`check_layer_structure`, which the layer
    above's commits meet through ``LayerLink._install``.
    """
    from multivac_rsi.loop_patch import read_patch

    check_layer_structure(base, result, read_patch(patch)["ops"])

# ------------------------------------------------------ the stack as a tree
#: Where ``insert_layer`` takes a new layer's agent, driver, harness, image and
#: budget from: never the op, only the run configuration's template.
TEMPLATE_REF = "template"
HOST_MODES = ("legacy", "platform")


class StackTree:
    """The runs of a stack below its root, top to bottom, as edits see them.

    ``rows`` are ``(key, settings, owned)`` from the run directly below the
    root down to the base run (L0 of ``accepted: base``), which is last.
    ``owned`` says whether the root started that run (flat ownership), which is
    what lets the root adopt it again when the layer over it is removed.

    ``mode`` is the root's: ``legacy`` (root-is-top: the root *is* the top
    layer, with an Agent, and counts in the height) or ``platform`` (the
    stack host: a root without an Agent above the top layer). Paths name the
    process newloops from the root down by their current level names, so
    ``L1/L0`` is the newloop L1 runs its lower run in.

    Pure: :meth:`check` refuses an edit with a
    :class:`~multivac_rsi.loop_patch.LoopPatchError`, and :meth:`inserted` /
    :meth:`removed` return the tree after one; nothing is spawned here.
    """

    def __init__(self, rows, *, mode: str = "legacy", accepted: str = "base",
                 max_height: int | None = None, root_settings: Mapping[str, Any] | None = None):
        if mode not in HOST_MODES:
            raise ValueError("stack.host is " + " or ".join(HOST_MODES))
        self.rows = [(str(key), dict(settings or {}), bool(owned)) for key, settings, owned in rows]
        if len(self.rows) < 1:
            raise ValueError("a stack holds at least its base run")
        self.mode, self.accepted = mode, accepted
        self.max_height = max_height
        self.root_settings = dict(root_settings or {})

    def _copy(self, rows) -> "StackTree":
        return StackTree(rows, mode=self.mode, accepted=self.accepted, max_height=self.max_height,
                         root_settings=self.root_settings)

    @property
    def height(self) -> int:
        """Upper layers, the root counted when it is the top layer."""
        return len(self.rows) - 1 + (1 if self.mode == "legacy" else 0)

    def _index(self, position: int) -> int:
        return len(self.rows) - 1 - position

    @property
    def origin(self) -> int:
        return self.height if self.accepted == "top" else 0

    def name(self, position: int) -> str:
        """The current level name of the run at ``position`` (-1 is a legacy root)."""
        index = self.height if position < 0 else self._index(position)
        return f"L{index - self.origin}"

    def paths(self) -> list[str]:
        names = [self.name(position) for position in range(len(self.rows))]
        return ["/".join(names[:position + 1]) for position in range(len(names))]

    def levels(self) -> dict:
        origin = self.origin
        root = ({"index": self.height, "level": self.height - origin}
                if self.mode == "legacy" else None)
        return {"origin": origin, "root": root,
                "layers": [{"key": key, "index": self._index(position),
                            "level": self._index(position) - origin}
                           for position, (key, _settings, _owned) in enumerate(self.rows)]}

    def settings_below_root(self) -> list[dict]:
        """The ``layers`` array of the top run below the root, from L1 up."""
        return [dict(settings) for _key, settings, _owned in reversed(self.rows[:-1])]

    def _author(self, author: str) -> int | None:
        """The author's position; None for the operator."""
        from multivac_rsi.loop_patch import LoopPatchError
        if author == "operator":
            return None
        names = {self.name(position): position for position in range(len(self.rows))}
        if self.mode == "legacy":
            names[self.name(-1)] = -1
        if author not in names:
            raise LoopPatchError(f"{author!r} is not a layer of this stack (it holds "
                                 + ", ".join(sorted(names)) + ")", code="not_allowed")
        position = names[author]
        if position == len(self.rows) - 1:
            raise LoopPatchError(f"{author} is the base run (L0 of the stack's own numbering), which "
                                 "has no edit rights on the stack", code="not_allowed")
        return position

    def _locate(self, path, what: str) -> int:
        from multivac_rsi.loop_patch import LoopPatchError
        paths = self.paths()
        if self.mode == "legacy" and path == self.name(-1):
            raise LoopPatchError(
                f"{path} is the root of a root-is-top stack: nothing can be inserted above it or "
                "removed from it, because the root is the process the stack runs in. A stack that "
                "grows at its top runs under the platform host (stack.host: platform)",
                code="not_allowed")
        if path not in paths:
            raise LoopPatchError(f"{what} names a process newloop of this stack ("
                                 + ", ".join(paths) + f"), not {path!r}")
        return paths.index(path)

    def check(self, op: Mapping[str, Any], *, author: str) -> dict:
        """The edit ``op`` as this stack would execute it, or a refusal."""
        from multivac_rsi.loop_operations.layer import LAYER_SETTINGS, check_settings
        from multivac_rsi.loop_patch import LoopPatchError
        kind = op.get("op")
        if kind not in ("insert_layer", "remove_layer"):
            raise LoopPatchError(f"{kind!r} is not an edit of the stack")
        mover = self._author(str(author))
        position = self._locate(op.get("above" if kind == "insert_layer" else "at"),
                                "insert_layer above" if kind == "insert_layer" else "remove_layer at")
        if mover is not None and not mover < position:
            raise LoopPatchError(f"{author} edits only strictly below itself (design §3.7); "
                                 f"{kind} at {self.paths()[position]} is not below it",
                                 code="not_allowed")
        if kind == "remove_layer" and position == len(self.rows) - 1:
            raise LoopPatchError("the base run is never removed: it is the run the stack exists for",
                                 code="not_allowed")
        if position != 0:
            raise LoopPatchError(
                f"{kind} at {self.paths()[position]} is executed by the layer that runs that newloop; "
                "this step edits only the root's own lower run (forwarding an edit down the "
                "stack is a later step)", code="unsupported")
        if kind == "remove_layer":
            if not self.rows[position + 1][2]:
                raise LoopPatchError(
                    f"removing {self.name(position)} hands its lower run to the root, and the root "
                    f"never owned {self.name(position + 1)} ({self.name(position)} started it), so it "
                    "cannot adopt it again", code="unsupported")
            return {"op": "remove_layer", "position": position}
        if self.max_height is None or self.height + 1 > self.max_height:
            raise LoopPatchError(f"the stack is {self.height} high and stack.max_height is "
                                 f"{self.max_height}; insert_layer would exceed it", code="not_allowed")
        template = ("a new layer's agent, driver, harness, image and budget come from the run "
                    "configuration's stack.layer_template only")
        if op.get("layer", TEMPLATE_REF) != TEMPLATE_REF:
            raise LoopPatchError(f"insert_layer takes layer: {TEMPLATE_REF!r}; {template}",
                                 code="not_allowed")
        settings = op.get("settings") or {}
        if not isinstance(settings, Mapping):
            raise LoopPatchError("insert_layer settings is an object of the layer's own settings")
        foreign = set(settings) - set(LAYER_SETTINGS)
        if foreign:
            raise LoopPatchError(f"insert_layer settings may set {', '.join(LAYER_SETTINGS)}, not "
                                 f"{', '.join(sorted(foreign))}: {template}", code="not_allowed")
        try:
            settings = check_settings(settings, "insert_layer settings")
        except (ValueError, TypeError) as error:
            raise LoopPatchError(str(error)) from None
        return {"op": "insert_layer", "position": position, "settings": settings}

    def inserted(self, position: int, key: str, settings: Mapping[str, Any]) -> "StackTree":
        rows = list(self.rows)
        rows.insert(position, (key, dict(settings), True))
        return self._copy(rows)

    def removed(self, position: int) -> "StackTree":
        rows = list(self.rows)
        del rows[position]
        return self._copy(rows)


# ----------------------------------------------------------- the operations
def _stack(call: Mapping[str, Any]):
    stack = call.get(STACK_SERVICE)
    if stack is None:
        raise ValueError("a layer operation runs in a layer run, which hands it the stack it drives "
                         "as the 'stack' service; a loop with no stack below it has nothing for it to do")
    return stack


def await_above(call: Mapping[str, Any]) -> dict:
    """Hold this boundary for the layer above, and take what it released."""
    stack = _stack(call)
    released = stack.await_above(int(call["round"]))
    if released is None:
        stack.abandoned = True
        raise StopLap("the layer above never released this boundary before the run stopped or "
                      "the run below ended")
    return {"above_release": released}


def observe_lower(call: Mapping[str, Any]) -> dict:
    """The run below as this boundary sees it."""
    stack = _stack(call)
    rounds = call["inputs"].get("lower_rounds")
    return {"view": stack.view(int(call["round"]), str(call["step"]),
                               rounds if isinstance(rounds, list) else None)}


def activation(call: Mapping[str, Any]) -> dict:
    """Whether this layer acts at this boundary: its activation policy."""
    stack = _stack(call)
    active = stack.consult(call["inputs"]["view"], dict(call.get("options") or {}))
    return {"active": active, "activation_kind": "round" if active else None}


def agent_activation(call: Mapping[str, Any]) -> dict:
    """Open the Agent's activation and wait for its decision (or none)."""
    stack = _stack(call)
    if not call["inputs"].get("active"):
        return {"decision": None}
    options = dict(call.get("options") or {})
    act = stack.activate(int(call["round"]), "round",
                         max_turns=options.get("max_turns_per_activation"),
                         timeout_s=options.get("activation_timeout_s"))
    return {"decision": dict(act.get("decision") or {}), "activation": act.get("id")}


def validate_decision(call: Mapping[str, Any]) -> dict:
    """What the decision hands the run below.

    The checks themselves ran when the Agent made it -- a refusal belongs in
    its own gate reply, where it can still write the decision again -- so what
    reaches here was accepted; this names which object it changed.
    """
    decision = call["inputs"].get("decision") or {}
    kind = str(decision.get("kind") or "")
    version = decision.get("version")
    loop = kind in ("loop", "patch")
    return {"validated": {"kind": kind or None,
                          "lower_harness": None if loop or not kind else version,
                          "lower_loop": version if loop else None}}


def record(call: Mapping[str, Any]) -> dict:
    """The boundary is handled: say so in the layer's history."""
    stack = _stack(call)
    return {"history_row": stack.handled(int(call["round"]), call["inputs"].get("decision"),
                                         call["inputs"].get("lower_version"))}


def propagate_up(call: Mapping[str, Any]) -> dict:
    """What of this layer's harness change moved up the stack this boundary."""
    stack = _stack(call)
    return {"propagated": stack.propagated_since(int(call["round"]))}


def accept(call: Mapping[str, Any]) -> dict:
    """The acceptance criterion: the stack's verdict, read at the declared origin.

    ``accepted: base`` reads the base run's sealed ``task_finalization.ok``
    (recursively, through each lower layer's own ``final()``); ``accepted: top``
    reads this layer's own work, which is done when the run below it reached
    a terminal state.
    """
    lower = dict(call.get("lower") or {})
    result = lower.get("result") or {}
    finalization = result.get("task_finalization") or {}
    if call.get("accepted") == "top":
        ok = str(lower.get("state") or "") == "completed"
    else:
        ok = bool(finalization.get("ok"))
    base = finalization.get("base") if call.get("lower_is_layer") else finalization
    return {"ok": ok, "base": base}


class LowerRun(ProcessCycle):
    """The run below this layer: another process, walking its own cycle."""

    def __init__(self, stack):
        self.stack = stack

    def start(self, adopt: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        if adopt is not None:
            return {"lower_id": self.stack.adopt_lower(adopt)}
        return {"lower_id": self.stack.spawn_lower()}

    def lap(self, call: Mapping[str, Any]) -> Mapping[str, Any]:
        stack = self.stack
        stack.release_lower(int(call["round"]))
        current = stack.versions.current() or {}
        return {"lower_rounds": list(stack.rounds), "lower_result": stack.lower_result,
                "lower_version": current.get("version")}

    def finish(self, record: Mapping[str, Any]) -> None:
        self.stack._lower_finished(record)


__all__ = ["ACCEPT", "ACTIVATION", "AGENT_ACTIVATION", "AWAIT_ABOVE", "CARRIED", "LOWER_OUTPUTS",
           "LowerRun", "OBSERVE_LOWER", "PATCHABLE", "PROPAGATE_UP", "RECORD", "STACK_OPERATIONS",
           "STACK_SERVICE", "StackTree", "TEMPLATE_REF", "VALIDATE_DECISION", "accept", "activation", "agent_activation",
           "await_above", "check_layer_structure", "check_stack_patch", "compile_stack",
           "is_stack", "observe_lower",
           "process_newloop", "propagate_up", "record", "validate_decision"]
