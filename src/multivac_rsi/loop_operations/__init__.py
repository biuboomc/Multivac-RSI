"""The algorithm objects this distribution registers in ``multivac_rsi.loop_operations``.

The group was deliberately empty: the platform provides the pipeline, not the
methods, and every algorithm that has run on it -- RSIHub's hill climb,
FlashRSI's OPRO, the hyperagents recipe -- was selected from a task package
with ``plugin_reference``'s ``package:`` form and shipped with the task, not
with the platform.

It held **one** entry for a long time, and only because the one thing that was
not an algorithm object had to become one. Layering used to be a second mechanism
inside the platform: ``layers.py`` with a coordinator of its own, an
entry-point group of its own (``multivac_rsi.layer_activations``), and an entry in
``multivac_rsi.task_evaluations`` that evaluated nothing. None of that described a
capability of the platform; it described one method of improving a thing, which
is what an algorithm is. ``multivac_rsi.loop_structure`` had already said what that
method is -- "a layer is an operation that covers a whole cycle and whose
inside is another cycle (``newloop``), which is why it needs no mechanism of
its own" -- and :mod:`multivac_rsi.loop_operations.layer` is that sentence as a
registered object.

So the rule the group is for is unchanged and is worth stating as the reason
this entry is not an exception to it: an algorithm the platform happens to
carry is still registered where algorithms are registered, and selected the
same way a task package's own operation is. What would break the rule is a
*method* shipped here for the platform's convenience -- a mutation operator, a
selection rule, a gate policy. There is none, and adding one would be a
different decision from this one.

Registered operations, and the allow-list they make
---------------------------------------------------
A layer may now commit a structure, or patch one, into the run below it, and
the lower controller then imports and calls what that structure names. So
"which code may a committed structure name" stopped being the operator's
question alone. :data:`REGISTERED_OPERATIONS` is the platform's answer for the
code it ships: the layer itself and the operations of a layer's own cycle
(:mod:`multivac_rsi.loop_operations.stack`), the two interpreters of data-defined
operations (:mod:`multivac_rsi.loop_operations.declared`), and the operations of the
adapted algorithms that live in this package -- which shipped inventories
already selected by ``module:attr`` and which therefore had to be named
somewhere before arbitrary ``module:attr`` could be refused. Registering them
here does not make them the platform's methods; it records that this
distribution carries their code, so that naming them is not the same act as
naming ``os:system``.

The table is in code and not only in ``pyproject.toml`` for the reason
``multivac_rsi.harness_engine.BUILTIN_ENGINES`` is: the controller runs from source
snapshots, and a table that exists only in distribution metadata never reaches
a tree that has none. A bare name that no installed distribution declares
resolves through this table (:func:`multivac_rsi.loop_runner.resolve_operations`),
and installed entry points of other distributions are added to it, never
replacing a name.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

#: Name -> ``module:attr`` of every loop operation this distribution carries.
REGISTERED_OPERATIONS: Mapping[str, str] = MappingProxyType({
    "layer": "multivac_rsi.loop_operations.layer:layer",
    "layer.await_above": "multivac_rsi.loop_operations.stack:await_above",
    "layer.observe_lower": "multivac_rsi.loop_operations.stack:observe_lower",
    "layer.activation": "multivac_rsi.loop_operations.stack:activation",
    "layer.agent_activation": "multivac_rsi.loop_operations.stack:agent_activation",
    "layer.validate_decision": "multivac_rsi.loop_operations.stack:validate_decision",
    "layer.record": "multivac_rsi.loop_operations.stack:record",
    "layer.propagate_up": "multivac_rsi.loop_operations.stack:propagate_up",
    "layer.accept": "multivac_rsi.loop_operations.stack:accept",
    "prompt": "multivac_rsi.loop_operations.declared:prompt",
    "prompt_edit": "multivac_rsi.loop_operations.declared:prompt_edit",
    "atomic": "multivac_rsi.loop_operations.declared:atomic",
    "script": "multivac_rsi.loop_operations.declared:script",
    "flashrsi.evolve": "multivac_rsi.loop_operations.flashrsi:evolve",
    "gepa.pareto_select": "multivac_rsi.loop_operations.gepa:pareto_select",
    "gepa.rollout": "multivac_rsi.loop_operations.gepa:rollout",
    "gepa.reflect_mutate": "multivac_rsi.loop_operations.gepa:reflect_mutate",
    "gepa.accept_child": "multivac_rsi.loop_operations.gepa:accept_child",
    "gepa.pool_update": "multivac_rsi.loop_operations.gepa:pool_update",
    "rsihub.select": "multivac_rsi.loop_operations.rsihub:select",
    "rsihub.analyze": "multivac_rsi.loop_operations.rsihub:analyze",
    "rsihub.rollout": "multivac_rsi.loop_operations.rsihub:rollout",
    "rsihub.mutate": "multivac_rsi.loop_operations.rsihub:mutate",
    "rsihub.novelty": "multivac_rsi.loop_operations.rsihub:novelty",
    "rsihub.validate": "multivac_rsi.loop_operations.rsihub:validate",
    "rsihub.reflect": "multivac_rsi.loop_operations.rsihub:reflect",
    "rsihub.gate": "multivac_rsi.loop_operations.rsihub:gate",
    "rsihub.record": "multivac_rsi.loop_operations.rsihub:record",
    "panel.deliberate": "multivac_rsi.loop_operations.panel:deliberate",
})

#: The registered operations that rewrite a file inside a part, and so have to
#: be told which file when the part is a directory
#: (``multivac_rsi.loop_operations.part_edit.target_inside``).
#:
#: Derived from the source, not from a reading of it: every operation here
#: reaches one of part_edit's file-level entry points -- ``target_inside``,
#: ``read_target``, ``full_target_text``, ``stage_candidate`` -- through its
#: module's own call graph. ``tests/test_loop_options_check.py`` re-derives the
#: set and refuses a difference, so an operation that starts editing a part file
#: cannot quietly stay out of it and one that stops cannot quietly stay in.
#:
#: Why this is keyed to the operation and not to the module: a module is not
#: uniform. ``rsihub.select``, ``gate``, ``record`` and ``reflect`` read the
#: ledger and the declaration and never touch a part file; ``prompt`` asks a
#: model and hands back text while ``prompt_edit`` writes it into the part. The
#: arrival check (``multivac_rsi.loop_host.options_refusal``) refused acc13h's
#: own launch structure -- nine rsihub operations, two completed laps -- for
#: want of an ``options.file`` on ``select``, which reads none.
PART_FILE_OPERATIONS: frozenset[str] = frozenset({
    "flashrsi.evolve",
    "gepa.accept_child",
    "gepa.reflect_mutate",
    "gepa.rollout",
    "panel.deliberate",
    "prompt_edit",
    "rsihub.analyze",
    "rsihub.mutate",
    "rsihub.novelty",
    "rsihub.rollout",
    "rsihub.validate",
    "script",
})


def registered_operation(plugin: str) -> str | None:
    """The registered name a plugin selection resolves to, or None.

    A selection is either a bare registered name (``script``, ``rsihub.select``
    -- which is what a declared operation and a hand-written structure carry) or
    ``label = module:attr`` as a configuration writes it. Anything else is
    another distribution's or a task package's operation
    (``package:ops.py:fn``), which this distribution cannot answer for.
    """
    text = str(plugin or "").strip()
    target = text.partition("=")[2].strip() or text
    if target in REGISTERED_OPERATIONS:
        return target
    for name, reference in REGISTERED_OPERATIONS.items():
        if reference == target:
            return name
    return None


__all__: list[str] = ["PART_FILE_OPERATIONS", "REGISTERED_OPERATIONS",
                      "registered_operation"]
