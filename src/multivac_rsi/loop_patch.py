"""Typed edits to a loop structure, and the version chain they leave behind.

Until this module the only edit a layer could make to the cycle below it was
``commit_loop``: resend the **whole** structure. Changing one operation's
options, choosing another plugin for one position, or inserting one guard all
meant writing out every position again, nothing checked that the sender had
been looking at the structure that was actually running, and the record said
only which operation names the new structure held.

A patch (``multivac_rsi.loop_patch.v1``) is a list of atomic operations on a
structure, written against one version of it::

    {"schema_version": "multivac_rsi.loop_patch.v1",
     "base_version": "sha256:<digest of the structure this was written against>",
     "note": "why",
     "ops": [
       {"op": "set_options",  "at": "change:evolve", "merge": {"population": 3}},
       {"op": "swap_plugin",  "at": "change:reflect_mutate", "plugin": "reflect_v2"},
       {"op": "replace_op",   "at": "observe:rollout", "operation": {...}},
       {"op": "insert_op",    "position": "change->experiment", "index": 0, "operation": {...}},
       {"op": "remove_op",    "at": "change->experiment:accept_child",
                              "vacate": {"nobody": "reason"}},
       {"op": "set_position", "position": "observe->change", "declaration": {"nobody": "reason"}},
       {"op": "define_op",    "name": "reflect_v2", "definition": {...}},
       {"op": "replace_structure", "structure": {...}}]}

``define_channel`` (``{"op": "define_channel", "channel": {...}}``) is read
here too, so a channel travels the same path as every other edit, but it
edits the run's *observation plan* (:mod:`multivac_rsi.observation.derived`): its
``base_version`` is the plan's digest, a patch carrying it carries nothing
else (:func:`is_channel_patch`), and :func:`apply_patch` refuses it.

What holds, and where it is enforced:

* **Addressing.** ``position:name`` names an operation (names are unique per
  position, which :class:`~multivac_rsi.loop_structure.LoopStructure` already
  refuses otherwise); ``position#i`` is the index fallback. A nested address
  walks in-process ``newloop`` operations: ``change:outer/observe:inner``.
* **Atomic.** :func:`apply_patch` is pure. Every op is applied to a copy, the
  result is parsed once at the end, and a refusal anywhere leaves the input
  untouched. A refusal names the op index that caused it when one did.
* **Concurrency.** ``base_version`` must equal :func:`digest` of the structure
  the receiver is running (or has pending). A stale one is refused with code
  ``conflict``, so two editors -- a layer and an operator -- cannot overwrite
  each other without one of them having seen the other's change.
* **The result is checked as a launch is**: all six positions declared
  (:func:`~multivac_rsi.loop_structure.require_total`), no input consumed before it
  is produced, no ``layer`` operation (that runs only in a layer run), and a
  trial resolve of every plugin selection with the receiving run's package
  root, so an operation nobody can load is refused at the boundary, in the
  author's own reply, and not at the round it would have taken effect.

A structure cannot express the run's rounds, driver, budget, evaluator,
checker, data, splits, held-out set, references or monitor rules -- the
structure schema has no field for any of them and refuses unknown keys -- so a
patch cannot touch them either. ``replace_structure`` goes through the same
parse and is refused for the same reason when it tries.

``define_op`` carries an operation *definition* as data
(:mod:`multivac_rsi.op_definitions`): it is checked, addressed by its sha256, and a
``prompt`` / ``prompt_edit`` operation in the same patch whose
``options.definition`` names it by its bare name is pinned to that address. A
receiver that stores no definitions refuses it with code ``unsupported``
rather than ignoring it.

What a committed structure may select
-------------------------------------
:class:`PluginAllowlist`. A selection is one of: a name the platform registers
(:data:`multivac_rsi.loop_operations.REGISTERED_OPERATIONS`) or an installed
distribution declares; code the task package carries (``package:``); or a
``module:attr`` whose target is registered or was declared by the run's own
configuration at launch. Anything else -- ``evolve = os:system`` -- is refused
with code ``not_allowed`` and the reason, before it is imported. The list is
built from the launch structure, never from a committed one, so no layer can
widen it.

The version chain
-----------------
Every structure a run walks is a version under ``<run_dir>/loop/structures/``:
``vNNNN.json`` holds the structure and ``versions.jsonl`` one row per version
-- ``{version, parent, digest, author, round, kind, patch, note}``, where kind
is ``compile`` (the configuration's own), ``patch`` or ``replace``. Every
``steps.jsonl`` row names the version it ran under.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from multivac_rsi.loop_structure import (
    CYCLE_ORDER,
    LoopStructure,
    LoopStructureError,
    Operation,
    parse_declared_loop,
    read_position,
    require_total,
)
from multivac_rsi import legacy_identifiers

PATCH_SCHEMA = "multivac_rsi.loop_patch.v1"
CHAIN_SCHEMA = "multivac_rsi.loop_structure_versions.v1"

#: The operations a patch may carry, in the order the spec lists them.
PATCH_OPS: tuple[str, ...] = ("set_options", "swap_plugin", "replace_op", "insert_op",
                              "remove_op", "set_position", "define_op",
                              "replace_structure", "insert_layer", "remove_layer",
                              "define_channel")

#: The ops that edit a stack's tree of process newloops rather than one loop
#: structure (design §3.4). They are read like every op here and checked by
#: :meth:`multivac_rsi.loop_operations.stack.StackTree.check`; the run whose own
#: lower run they change executes them, so :func:`apply_patch` never does.
STACK_OPS: frozenset[str] = frozenset({"insert_layer", "remove_layer"})

#: The ops that edit a run's observation plan rather than its loop structure:
#: an Agent-defined channel (:mod:`multivac_rsi.observation.derived`). A patch of
#: them is written against the plan's digest, not a structure's, and the run
#: whose plan it is installs it; :func:`apply_patch` never does.
CHANNEL_OPS: frozenset[str] = frozenset({"define_channel"})

#: The keys a patch carries. Anything else is refused: a patch that says more
#: than this says something nothing reads.
PATCH_KEYS = frozenset({"schema_version", "base_version", "note", "ops"})

#: The keys each op may carry beside ``op``.
OP_KEYS: Mapping[str, frozenset[str]] = {
    "set_options": frozenset({"at", "merge", "remove"}),
    "swap_plugin": frozenset({"at", "plugin"}),
    "replace_op": frozenset({"at", "operation", "with"}),
    "insert_op": frozenset({"position", "index", "operation"}),
    "remove_op": frozenset({"at", "vacate"}),
    "set_position": frozenset({"position", "declaration"}),
    "define_op": frozenset({"name", "definition", "sha256"}),
    "replace_structure": frozenset({"structure"}),
    "insert_layer": frozenset({"above", "layer", "settings"}),
    "remove_layer": frozenset({"at"}),
    "define_channel": frozenset({"channel"}),
}

#: Prefix of every digest this module writes.
DIGEST_PREFIX = "sha256:"


class LoopPatchError(ValueError):
    """A patch the receiver will not apply, with a code and the op that caused it.

    ``code`` is one of ``invalid`` (the patch or its result is malformed),
    ``conflict`` (written against another version), ``unsupported`` (an op
    this platform does not apply yet) and ``not_allowed`` (it names code the
    run never declared).
    """

    def __init__(self, message: str, *, code: str = "invalid", op_index: int | None = None):
        super().__init__(message)
        self.code = code
        self.op_index = op_index

    def describe(self) -> str:
        head = f"patch op {self.op_index}: " if self.op_index is not None else ""
        return head + str(self)


# --------------------------------------------------------------- digests
def canonical(value: Any) -> str:
    """The one serialisation a digest is computed over."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=str)


def digest(structure: LoopStructure | Mapping[str, Any]) -> str:
    """``sha256:<hex>`` of a structure's own serialisation.

    Computed over :meth:`LoopStructure.to_dict`, so two declarations that parse
    to the same structure have the same digest however they were spelled.
    """
    if not isinstance(structure, LoopStructure):
        structure = LoopStructure.from_dict(dict(structure))
    return DIGEST_PREFIX + hashlib.sha256(canonical(structure.to_dict()).encode("utf-8")).hexdigest()


# ------------------------------------------------------------- reading
def read_patch(raw: Any) -> dict[str, Any]:
    """The patch's shape, checked before anything is applied."""
    if not isinstance(raw, Mapping):
        raise LoopPatchError("a loop patch is a JSON object of schema_version, base_version and ops")
    unknown = set(raw) - PATCH_KEYS
    if unknown:
        raise LoopPatchError("loop patch declares what nothing reads: " + ", ".join(sorted(unknown)))
    if legacy_identifiers.current(raw.get("schema_version")) != PATCH_SCHEMA:
        raise LoopPatchError(f"a loop patch has schema_version {PATCH_SCHEMA!r}; "
                             f"this one has {raw.get('schema_version')!r}")
    base = raw.get("base_version")
    if not isinstance(base, str) or not base.startswith(DIGEST_PREFIX):
        raise LoopPatchError(
            "a loop patch names the structure it was written against as base_version, "
            f"'{DIGEST_PREFIX}<hex>' -- the digest `multivac-rsi layer status` and the "
            "activation brief show for the cycle below; a patch without one could "
            "silently overwrite a change it never saw")
    ops = raw.get("ops")
    if not isinstance(ops, (list, tuple)) or not ops:
        raise LoopPatchError("a loop patch carries a non-empty list of ops")
    for index, op in enumerate(ops):
        if not isinstance(op, Mapping):
            raise LoopPatchError("each patch op is an object", op_index=index)
        kind = op.get("op")
        if kind not in PATCH_OPS:
            raise LoopPatchError(f"unknown patch op {kind!r}; the ops are " + ", ".join(PATCH_OPS),
                                 op_index=index)
        extra = set(op) - {"op"} - OP_KEYS[kind]
        if extra:
            raise LoopPatchError(f"{kind} declares what nothing reads: " + ", ".join(sorted(extra)),
                                 op_index=index)
    note = raw.get("note")
    if note is not None and not isinstance(note, str):
        raise LoopPatchError("a patch note is a string")
    return {"schema_version": PATCH_SCHEMA, "base_version": base, "note": str(note or ""),
            "ops": [dict(op) for op in ops]}


def is_channel_patch(patch: Mapping[str, Any]) -> bool:
    """True when ``patch`` (already read) edits the observation plan; refused when it mixes.

    A patch edits a loop structure or an observation plan, never both: the
    two are versioned separately and written against different digests.
    """
    kinds = {op["op"] for op in patch["ops"]}
    if not kinds & CHANNEL_OPS:
        return False
    if kinds - CHANNEL_OPS:
        raise LoopPatchError("a patch edits the observation plan (define_channel) or a loop structure, "
                             "not both; send them as two patches")
    return True


def ops_text(ops: Sequence[Mapping[str, Any]]) -> list[str]:
    """``["set_options change:evolve", ...]``: the journal's spelling of a summary.

    The trajectory journal keeps list fields as strings, so a list of objects
    would arrive as their ``repr``; this is the readable form instead.
    """
    return [f"{row.get('op')} {row.get('at')}".strip() for row in ops or ()]


def summary(patch: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``[{op, at}]`` for each op: what a journal row carries about a patch."""
    rows = []
    for op in patch.get("ops") or ():
        at = op.get("at") or op.get("position") or op.get("name") or ""
        if not at and isinstance(op.get("channel"), Mapping):
            at = op["channel"].get("id") or ""
        row = {"op": str(op.get("op")), "at": str(at)}
        rows.append(row)
    return rows


# ------------------------------------------------------------ addresses
def _segment(text: str, label: str) -> tuple[str, str | None, int | None]:
    """``position:name`` or ``position#i`` -> (position, name, index)."""
    text = str(text).strip()
    if "#" in text:
        where, _, raw_index = text.partition("#")
        try:
            index = int(raw_index)
        except ValueError:
            raise LoopPatchError(f"{label} {text!r}: the part after '#' is an index") from None
        return read_position(where.strip()).value, None, index
    where, sep, name = text.partition(":")
    if not sep or not name.strip():
        raise LoopPatchError(f"{label} {text!r} is 'position:name' or 'position#index'")
    return read_position(where.strip()).value, name.strip(), None


def _descend(raw: dict[str, Any], path: Sequence[str], label: str) -> dict[str, Any]:
    """The ``positions`` mapping of the cycle a nested address points into."""
    positions = raw.setdefault("positions", {})
    for segment in path:
        rows, index = _find(positions, segment, label)
        op = rows[index]
        nested = op.get("newloop")
        if not isinstance(nested, dict):
            raise LoopPatchError(f"{label}: {segment!r} is not a newloop, so nothing is nested in it")
        positions = nested.setdefault("positions", {})
    return positions


def _find(positions: dict[str, Any], segment: str, label: str) -> tuple[list, int]:
    where, name, index = _segment(segment, label)
    rows = positions.get(where)
    if not isinstance(rows, list):
        held = "nothing" if rows is None else canonical(rows)
        raise LoopPatchError(f"{label} {segment!r}: {where} holds no list of operations (it holds {held})")
    if name is not None:
        hits = [i for i, row in enumerate(rows) if isinstance(row, dict) and row.get("name") == name]
        if not hits:
            raise LoopPatchError(f"{label} {segment!r}: no operation named {name!r} at {where}; it holds "
                                 + ", ".join(repr(row.get("name")) for row in rows))
        return rows, hits[0]
    if not 0 <= int(index) < len(rows):
        raise LoopPatchError(f"{label} {segment!r}: {where} holds {len(rows)} operations")
    return rows, int(index)


def _locate(raw: dict[str, Any], at: Any) -> tuple[list, int]:
    if not isinstance(at, str) or not at.strip():
        raise LoopPatchError("'at' is an address such as 'change:evolve'")
    parts = at.split("/")
    positions = _descend(raw, parts[:-1], "address")
    return _find(positions, parts[-1], "address")


def _position_of(raw: dict[str, Any], text: Any) -> tuple[dict[str, Any], str]:
    if not isinstance(text, str) or not text.strip():
        raise LoopPatchError("'position' names one of the six positions")
    parts = text.split("/")
    positions = _descend(raw, parts[:-1], "position")
    return positions, read_position(parts[-1].strip()).value


def _operation(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise LoopPatchError(f"{label} is an operation object")
    try:
        return Operation.from_dict(dict(raw)).to_dict()
    except (LoopStructureError, ValueError, TypeError) as error:
        raise LoopPatchError(f"{label}: {error}") from None


def _json_value(value: Any, label: str) -> Any:
    try:
        return json.loads(canonical(value))
    except (TypeError, ValueError):
        raise LoopPatchError(f"{label} must be JSON") from None


# ------------------------------------------------------------- applying
@dataclass
class PatchResult:
    """What applying a patch produced: the structure, and what it said."""

    structure: LoopStructure
    ops: list[dict[str, Any]]
    #: Op definitions the patch carried, by reference. Empty until op
    #: definitions are supported.
    definitions: dict[str, Any] = field(default_factory=dict)


def apply_patch(structure: LoopStructure, patch: Mapping[str, Any], *,
                define: Any = None) -> PatchResult:
    """The structure ``patch`` makes of ``structure``. Pure, and all or nothing.

    ``define`` is called for each ``define_op`` with ``(name, definition,
    sha256)`` and returns the reference to pin; without one, ``define_op`` is
    refused as ``unsupported``.
    """
    patch = read_patch(patch)
    raw = copy.deepcopy(structure.to_dict())
    definitions: dict[str, Any] = {}
    for index, op in enumerate(patch["ops"]):
        try:
            _apply_one(raw, op, define=define, definitions=definitions)
        except LoopPatchError as error:
            if error.op_index is None:
                error.op_index = index
            raise
        except (LoopStructureError, ValueError, TypeError, KeyError) as error:
            raise LoopPatchError(str(error), op_index=index) from None
    if definitions:
        _pin_definitions(raw.get("positions") or {}, definitions)
    try:
        result = require_total(parse_declared_loop(raw), where="the patched loop")
    except (LoopStructureError, ValueError, TypeError) as error:
        raise LoopPatchError("the patched loop is refused: " + str(error)) from None
    return PatchResult(structure=result, ops=summary(patch), definitions=definitions)


def _pin_definitions(positions: Mapping[str, Any], definitions: Mapping[str, Any]) -> None:
    """Pin ``options.definition: <name>`` to the address this patch defined it at."""
    by_name = {ref.partition("@")[0]: ref for ref in definitions}
    for rows in positions.values():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            nested = row.get("newloop")
            if isinstance(nested, dict):
                _pin_definitions(nested.get("positions") or {}, definitions)
            options = row.get("options")
            if (interpreter_of(row.get("plugin")) and isinstance(options, dict)
                    and options.get("definition") in by_name):
                options["definition"] = by_name[options["definition"]]


def _apply_one(raw: dict[str, Any], op: Mapping[str, Any], *, define: Any,
               definitions: dict[str, Any]) -> None:
    kind = op["op"]
    if kind in CHANNEL_OPS:
        raise LoopPatchError(f"{kind} edits the observation plan, not a loop structure: the run whose "
                             "plan it is installs it (multivac_rsi.observation.derived)", code="unsupported")
    if kind in STACK_OPS:
        raise LoopPatchError(f"{kind} edits the stack, not a loop structure: the layer run whose own "
                             "lower run it changes executes it at a held boundary",
                             code="unsupported")
    if kind == "set_options":
        rows, index = _locate(raw, op.get("at"))
        merge, remove = op.get("merge"), op.get("remove")
        if merge is None and remove is None:
            raise LoopPatchError("set_options carries merge, remove or both")
        if merge is not None and not isinstance(merge, Mapping):
            raise LoopPatchError("set_options merge is an object of option -> value")
        if remove is not None and (isinstance(remove, str) or not isinstance(remove, (list, tuple))):
            raise LoopPatchError("set_options remove is a list of option names")
        target = dict(rows[index])
        options = dict(target.get("options") or {})
        for key in remove or ():
            options.pop(str(key), None)
        for key, value in dict(merge or {}).items():
            options[str(key)] = _json_value(value, f"option {key!r}")
        target["options"] = options
        if not options:
            target.pop("options", None)
        rows[index] = _operation(target, "set_options result")
    elif kind == "swap_plugin":
        rows, index = _locate(raw, op.get("at"))
        plugin = op.get("plugin")
        if not isinstance(plugin, str) or not plugin.strip():
            raise LoopPatchError("swap_plugin names the plugin selection to put there")
        target = dict(rows[index])
        if target.get("newloop") is not None or str(target.get("performer") or "plugin") != "plugin":
            raise LoopPatchError(f"{op.get('at')!r} is not a plugin operation, so it has no plugin to swap")
        target["plugin"] = plugin.strip()
        rows[index] = _operation(target, "swap_plugin result")
    elif kind == "replace_op":
        rows, index = _locate(raw, op.get("at"))
        body = op.get("operation", op.get("with"))
        rows[index] = _operation(body, "replace_op operation")
    elif kind == "insert_op":
        positions, where = _position_of(raw, op.get("position"))
        body = _operation(op.get("operation"), "insert_op operation")
        held = positions.get(where)
        # A position declared nobody, framework or the Agent's holds no list;
        # inserting an operation there is the statement that something now
        # happens at it, so the declaration is replaced rather than refused.
        rows = list(held) if isinstance(held, list) else []
        at = op.get("index")
        at = len(rows) if at is None else at
        if isinstance(at, bool) or not isinstance(at, int) or not 0 <= at <= len(rows):
            raise LoopPatchError(f"insert_op index is 0..{len(rows)} at {where}")
        rows.insert(at, body)
        positions[where] = rows
    elif kind == "remove_op":
        rows, index = _locate(raw, op.get("at"))
        rest = rows[:index] + rows[index + 1:]
        positions, where = _nested_position(raw, str(op.get("at")))
        if rest:
            positions[where] = rest
        else:
            vacate = op.get("vacate")
            if not isinstance(vacate, Mapping):
                raise LoopPatchError(
                    f"removing the last operation at {where} would leave it unspoken; give "
                    "'vacate' as {\"nobody\": \"<reason>\"} (or {\"framework\": ...} at experiment, "
                    "or {\"performer\": \"agent\"})")
            positions[where] = dict(vacate)
    elif kind == "set_position":
        positions, where = _position_of(raw, op.get("position"))
        declaration = op.get("declaration")
        if isinstance(declaration, (list, tuple)):
            positions[where] = [_operation(row, f"set_position {where} operation") for row in declaration]
        elif isinstance(declaration, Mapping):
            positions[where] = _json_value(declaration, "set_position declaration")
        else:
            raise LoopPatchError("set_position declaration is a list of operations or one of "
                                 '{"performer": "agent"}, {"nobody": "<reason>"}, {"framework": "<reason>"}')
    elif kind == "define_op":
        if define is None:
            raise LoopPatchError(
                "define_op: op definitions as data are not accepted by this run; a patch that "
                "carries one is refused rather than half-applied", code="unsupported")
        name = op.get("name")
        if not isinstance(name, str) or not name.strip():
            raise LoopPatchError("define_op names the definition")
        reference, definition = define(name.strip(), op.get("definition"), op.get("sha256"))
        definitions[reference] = definition
    elif kind == "replace_structure":
        body = op.get("structure")
        if not isinstance(body, Mapping):
            raise LoopPatchError("replace_structure carries the whole structure as an object")
        try:
            parsed = require_total(parse_declared_loop(dict(body)), where="replace_structure")
        except (LoopStructureError, ValueError, TypeError) as error:
            raise LoopPatchError("replace_structure: " + str(error)) from None
        raw.clear()
        raw.update(copy.deepcopy(parsed.to_dict()))
    else:  # pragma: no cover - read_patch refuses it first
        raise LoopPatchError(f"unknown patch op {kind!r}")


def _nested_position(raw: dict[str, Any], at: str) -> tuple[dict[str, Any], str]:
    parts = at.split("/")
    positions = _descend(raw, parts[:-1], "address")
    return positions, _segment(parts[-1], "address")[0]


# ------------------------------------------------------- the result check
def layer_selections(structure: LoopStructure, path: str = "") -> list[str]:
    """Where the structure selects the ``layer`` operation, at any depth."""
    from multivac_rsi.loop_operations.layer import layer_operations
    return layer_operations(structure, path)


def walk_operations(structure: LoopStructure, path: str = ""):
    """``(address, operation)`` for every operation, nested ones included."""
    for position in CYCLE_ORDER:
        for operation in structure.at(position):
            where = f"{path}{position.value}:{operation.name}"
            yield where, operation
            if operation.newloop is not None:
                yield from walk_operations(operation.newloop, where + "/")


def _split_selection(selection: Any) -> tuple[str, str]:
    name, separator, value = str(selection or "").partition("=")
    return name.strip(), (value.strip() if separator else "")


def interpreter_of(selection: Any) -> str:
    """``prompt`` / ``prompt_edit`` when this selection is a definition interpreter, else ``""``."""
    from multivac_rsi.loop_operations import REGISTERED_OPERATIONS
    from multivac_rsi.op_definitions import INTERPRETERS

    name, value = _split_selection(selection)
    for kind in INTERPRETERS:
        if (not value and name == kind) or (value and value == REGISTERED_OPERATIONS[kind]):
            return kind
    return ""


class PluginAllowlist:
    """What a committed or patched structure may select, fixed at launch.

    ``registered`` is the platform's table plus installed entry points (an
    installed name never replaces a registered one); ``declared`` are the
    ``module:attr`` targets the run configuration itself selected. A
    ``package:`` reference is the task package's own code and is allowed.
    """

    def __init__(self, *, declared: Sequence[str] = (), registered: Mapping[str, str] | None = None,
                 bridged: Mapping[str, Any] | Iterable[str] = (),
                 group: str = "multivac_rsi.loop_operations"):
        from multivac_rsi.loop_operations import REGISTERED_OPERATIONS

        names = dict(REGISTERED_OPERATIONS if registered is None else registered)
        if registered is None:
            try:
                from multivac_rsi.plugin_reference import installed
                for entry in installed(group):
                    names.setdefault(entry.name, entry.value)
            except Exception:  # noqa: BLE001 - no metadata is no installed names
                pass
        self.names: dict[str, str] = names
        targets = set(names.values())
        for selection in declared:
            _name, value = _split_selection(selection)
            if value and not value.startswith("package:"):
                targets.add(value)
        self.targets: frozenset[str] = frozenset(targets)
        if isinstance(bridged, (str, bytes)):
            raise ValueError("bridged operations must be a mapping or iterable of operation names")
        raw_bridged = (
            list(bridged.items())
            if isinstance(bridged, Mapping)
            else [(k, None) for k in bridged]
        )
        bridged_ops: dict[str, Any] = {}
        for raw_key, value in raw_bridged:
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError(f"bridged operation key {raw_key!r} must be a non-empty string")
            key = raw_key.strip()
            if "=" in key:
                raise ValueError(f"bridged operation key {key!r} must not contain =")
            if key in self.names or key in REGISTERED_OPERATIONS:
                raise ValueError(
                    f"bridged operation {key!r} cannot shadow registered or installed operation"
                )
            bridged_ops[key] = value
        self.bridged: frozenset[str] = frozenset(bridged_ops)
        self.bridged_operations: Mapping[str, Any] = MappingProxyType(
            {k: v for k, v in bridged_ops.items() if callable(v)}
        )

    @classmethod
    def for_launch(cls, structure: LoopStructure | None, *, extra: Sequence[str] = (),
                   registered: Mapping[str, str] | None = None,
                   bridged: Mapping[str, Any] | Iterable[str] = ()) -> "PluginAllowlist":
        """The list a run fixes from its launch structure and declared selection."""
        declared = [op.plugin for _where, op in walk_operations(structure)
                    if op.plugin] if structure is not None else []
        return cls(declared=[*declared, *[s for s in extra if s]], registered=registered,
                   bridged=bridged)

    def why_not(self, selection: str) -> str:
        """Why one selection is refused, or ``""`` when it is allowed."""
        name, value = _split_selection(selection)
        if not value:
            if name in self.names or name in self.bridged:
                return ""
            allowed_names = sorted(set(self.names) | set(self.bridged))
            return (f"{name!r} is not a registered loop operation (registered: "
                    + ", ".join(allowed_names) + ")")
        if value.startswith("package:") or value in self.targets:
            return ""
        return (f"{name} = {value} names code that is neither registered with the platform, "
                "nor the task package's own (package:...), nor declared by this run's "
                "configuration at launch; a committed loop may only select allowlisted plugins")

    def check(self, structure: LoopStructure) -> None:
        for where, operation in walk_operations(structure):
            if not operation.plugin:
                continue
            reason = self.why_not(operation.plugin)
            if reason:
                raise LoopPatchError(f"{where}: {reason}", code="not_allowed")

    def to_dict(self) -> dict[str, Any]:
        out = {"names": sorted(self.names), "targets": sorted(self.targets)}
        if self.bridged:
            out["bridged"] = sorted(self.bridged)
        return out


def check_definitions(structure: LoopStructure, lookup: Any) -> None:
    """Every interpreter operation pins a definition of its kind that fits it.

    ``lookup(ref)`` returns the stored or just-defined definition, or raises.
    """
    from multivac_rsi.op_definitions import OpDefError, parse_reference

    for where, operation in walk_operations(structure):
        kind = interpreter_of(operation.plugin)
        if not kind:
            continue
        ref = (operation.options or {}).get("definition")
        try:
            parse_reference(ref)
        except OpDefError:
            raise LoopPatchError(f"{where}: a {kind} operation pins its definition as "
                                 f"options.definition = <name>@sha256:<hex>; it has {ref!r}") from None
        try:
            definition = lookup(ref)
        except (OpDefError, KeyError, OSError) as error:
            raise LoopPatchError(f"{where}: {error}") from None
        if definition.get("kind") != kind:
            raise LoopPatchError(f"{where}: {ref} is a {definition.get('kind')} definition and "
                                 f"{operation.plugin} interprets {kind}")
        extra = [name for name in operation.outputs if name not in definition.get("outputs", ())]
        if extra:
            raise LoopPatchError(f"{where} declares outputs {extra} that {ref} does not produce")
        unread = [name for name in definition.get("inputs", ()) if name not in operation.inputs]
        if unread:
            raise LoopPatchError(f"{where}: {ref} reads inputs {unread} the operation does not declare")


def check_committed(structure: LoopStructure, *, stacked: bool = False,
                    package_root: Path | str | None = None,
                    resolve: bool = True, allowed: Any = None,
                    definitions: Any = None,
                    extra_operations: Mapping[str, Any] | None = None) -> LoopStructure:
    """The checks a committed structure passes before any run walks it.

    Totality, inputs produced before they are read, no ``layer`` operation
    unless ``stacked`` (the run that will walk this is a layer, which has a
    stack for that operation to act on -- a configured loop has none, which is
    the whole of the refusal's premise and so cannot be assumed here),
    the plugin allow-list when ``allowed`` is given, pinned definitions when
    ``definitions`` (a ``ref -> definition`` lookup) is given, and a trial
    resolve of every selection. Raises :class:`LoopPatchError`.
    """
    try:
        require_total(structure, where="the committed loop")
    except LoopStructureError as error:
        raise LoopPatchError(str(error)) from None
    unproduced = structure.unproduced_inputs()
    if unproduced:
        row = unproduced[0]
        raise LoopPatchError(f"{row['operation']!r} at {row['position']} wants {row['input']!r}, "
                             "which nothing before it produces")
    selections = layer_selections(structure) if not stacked else ()
    if selections:
        raise LoopPatchError(
            "it selects the 'layer' operation at " + ", ".join(selections) + "; that operation "
            "runs only in a layer run with a stack below it, and a configured loop has none. "
            "Layers are stacked in the run configuration, not committed")
    if allowed is not None:
        allowed.check(structure)
    if definitions is not None:
        check_definitions(structure, definitions)
    if resolve:
        from multivac_rsi.loop_runner import resolve_operations
        extra_ops = dict(getattr(allowed, "bridged_operations", None) or {})
        if extra_operations:
            extra_ops.update(extra_operations)
        try:
            resolve_operations(structure, package_root=package_root, extra_operations=extra_ops)
        except Exception as error:  # noqa: BLE001 - any failure to load is a refusal
            raise LoopPatchError("trial resolve failed: " + f"{type(error).__name__}: {error}"[:600]) from None
    return structure


# ------------------------------------------------- what the layer above may write
def last_upper_write_round(chain) -> int | None:
    """The last boundary of this run's at which a cycle from the layer above took effect.

    ``applied_at_lower_round`` is written by
    ``multivac_rsi.loop_operations.layer.LayerCoordinator._apply_from_above`` and by
    nothing else, so the chain answers this across a restart as well. Read from
    the chain and not from an attribute for that reason: a bound held in memory
    is no bound after the first revive.
    """
    if chain is None:
        return None
    rounds = [row["applied_at_lower_round"] for row in chain.records()
              if isinstance(row.get("applied_at_lower_round"), int)]
    return max(rounds) if rounds else None


def starvation_refusal(last: int | None, gap: int, round_: int) -> str | None:
    """Why a cycle from above may not take effect at ``round_``, if it may not.

    The window is ``b+1 … b+K`` for a write that took effect at ``b``: K
    boundaries of the lower run's own after each upper write, so the densest an
    upper layer can write at K=1 is every other boundary. The other reading --
    K counting from ``b`` inclusive -- makes K=1 no bound at all, which is why
    this one is implemented.

    One function because two places ask it: the gate the layer above commits
    through, so it hears "starved" in its own reply, and the boundary that
    applies a staged cycle, which is the line of defence for a payload the gate
    never saw. Two copies of one rule drift, and this rule is the one thing
    standing between the lower run and an evaluation on a cycle it never had a
    chance to keep.
    """
    if last is None or round_ > last + gap:
        return None
    return ("the layer above wrote the cycle this run walks at boundary %d, and "
            "upper_write_gap is %d, so boundaries %d to %d are this run's own: it has to be "
            "evaluated on a cycle it had a chance to keep. Write again at boundary %d or "
            "later" % (last, gap, last + 1, last + gap, last + gap + 1))


# ---------------------------------------------------------- version chain
def atomic_write(path: Path | str, data: str | bytes = b"", *, source: Path | str | None = None,
                 mode: int | None = None) -> None:
    """Write ``path`` whole or not at all.

    A temporary file beside it (a name no other writer uses) is written,
    fsynced and renamed over it, then the directory is fsynced. A reader sees
    the old file or the new one, never a torn one; a crash or a full disk
    leaves the old file and at most a ``.<name>.*.tmp`` beside it, which a
    failed write removes. ``data`` (text as UTF-8), or ``source``, a file
    copied in by stream (an archive can be large). ``mode`` is the file's
    permission bits, set before any byte is written; left out, the process's
    umask decides, as for a plain write. The writer the version chain, the
    retained native trace and the image-assembly receipt share.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else mode)
    try:
        with os.fdopen(fd, "wb") as stream:
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
            if source is not None:
                with Path(source).open("rb") as reader:
                    shutil.copyfileobj(reader, stream)
            else:
                stream.write(data.encode("utf-8") if isinstance(data, str) else bytes(data))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
    try:
        directory = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory)
    except OSError:
        pass
    finally:
        os.close(directory)


_atomic_write = atomic_write


def _version_number(name: object) -> int | None:
    text = str(name or "")
    if len(text) == 5 and text[0] == "v" and text[1:].isdigit():
        return int(text[1:])
    return None


def _ends_torn(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            stream.seek(-1, os.SEEK_END)
            return stream.read(1) != b"\n"
    except OSError:
        return False


class StructureChain:
    """``loop/structures/``: every structure a run walked, and how it got there."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.log = self.root / "versions.jsonl"
        self._lock = threading.Lock()

    def records(self) -> list[dict[str, Any]]:
        try:
            lines = self.log.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("version"):
                out.append(row)
        return out

    def current(self) -> dict[str, Any] | None:
        rows = self.records()
        return rows[-1] if rows else None

    def structure(self, version: str) -> LoopStructure:
        raw = json.loads((self.root / f"{version}.json").read_text(encoding="utf-8"))
        return LoopStructure.from_dict(raw)

    def next_version(self) -> str:
        """One past every version the log names and every ``vNNNN.json`` on disk.

        Not the count of readable rows: one torn or corrupt line made that
        count name a version that already existed, and the next record
        rewrote its file under a second row of the same name. A file the log
        never named (a crash between the two writes) is skipped, not reused.
        """
        return self._next_version(self.records())

    def _next_version(self, rows: Sequence[Mapping[str, Any]]) -> str:
        numbers = [_version_number(row.get("version")) for row in rows]
        try:
            numbers += [_version_number(path.stem) for path in self.root.glob("v*.json")]
        except OSError:
            pass
        known = [number for number in numbers if number is not None]
        return f"v{(max(known) + 1) if known else 0:04d}"

    def record(self, structure: LoopStructure, *, kind: str, author: str, round_: int,
               patch: Mapping[str, Any] | None = None, note: str = "",
               **extra: Any) -> dict[str, Any]:
        with self._lock:
            rows = self.records()
            version = self._next_version(rows)
            _atomic_write(self.root / f"{version}.json",
                          json.dumps(structure.to_dict(), indent=2, sort_keys=True) + "\n")
            row = {"schema_version": CHAIN_SCHEMA, "version": version,
                   "parent": rows[-1]["version"] if rows else None,
                   "digest": digest(structure), "author": str(author), "round": int(round_),
                   "kind": str(kind), "note": str(note or "")[:4000], "at": time.time()}
            if patch is not None:
                row["patch"] = dict(patch)
            row.update({key: value for key, value in extra.items() if value is not None})
            self.root.mkdir(parents=True, exist_ok=True)
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n").encode("utf-8")
            with self.log.open("ab") as stream:
                # A torn last line (a crash or a full disk mid-append) is closed
                # off first, so this row is not joined onto it and lost too.
                if stream.tell() and _ends_torn(self.log):
                    line = b"\n" + line
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
        return row

    def ensure_initial(self, structure: LoopStructure, *, author: str = "config") -> dict[str, Any]:
        """v0000 for a fresh run; the current row when it already walks this structure."""
        row = self.current()
        if row is not None and row.get("digest") == digest(structure):
            return row
        return self.record(structure, kind="compile", author=author, round_=0,
                           note="the structure the run configuration declares")


# ------------------------------------------------------- operator inbox
INBOX = "patches/inbox"
APPLIED = "patches/applied"
REFUSED = "patches/refused"


def queue_operator_patch(loop_dir: Path | str, patch: Mapping[str, Any], *, note: str = "",
                         author: str = "operator") -> Path:
    """Put an operator's patch where the run applies it at its next boundary."""
    inbox = Path(loop_dir) / INBOX
    inbox.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    name = f"{stamp}-{hashlib.sha256(canonical(patch).encode()).hexdigest()[:12]}.json"
    path = inbox / name
    _atomic_write(path, json.dumps({"patch": dict(patch), "note": str(note or ""),
                                    "author": str(author), "submitted_at": time.time()},
                                   indent=2, sort_keys=True) + "\n")
    return path


def pending_operator_patches(loop_dir: Path | str) -> list[Path]:
    inbox = Path(loop_dir) / INBOX
    try:
        return sorted(path for path in inbox.iterdir()
                      if path.is_file() and path.suffix == ".json" and not path.name.startswith("."))
    except OSError:
        return []


def settle_operator_patch(loop_dir: Path | str, path: Path, *, applied: bool,
                          detail: Mapping[str, Any]) -> Path:
    """Move a handled inbox file aside (never deleted), with what became of it."""
    target_dir = Path(loop_dir) / (APPLIED if applied else REFUSED)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / path.name
    os.replace(path, target)
    _atomic_write(target.with_suffix(".outcome.json"),
                  json.dumps(dict(detail), indent=2, sort_keys=True, default=str) + "\n")
    return target


__all__ = [
    "APPLIED",
    "CHAIN_SCHEMA",
    "DIGEST_PREFIX",
    "INBOX",
    "LoopPatchError",
    "PATCH_OPS",
    "PATCH_SCHEMA",
    "PatchResult",
    "PluginAllowlist",
    "REFUSED",
    "STACK_OPS",
    "StructureChain",
    "apply_patch",
    "canonical",
    "check_committed",
    "check_definitions",
    "digest",
    "interpreter_of",
    "ops_text",
    "pending_operator_patches",
    "queue_operator_patch",
    "read_patch",
    "settle_operator_patch",
    "summary",
    "walk_operations",
]
