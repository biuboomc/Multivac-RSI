"""The algorithm objects this distribution registers in ``rsiplat.loop_operations``.

The group was deliberately empty: the platform provides the pipeline, not the
methods, and every algorithm that has run on it -- RSIHub's hill climb,
FlashRSI's OPRO, the hyperagents recipe -- was selected from a task package
with ``plugin_reference``'s ``package:`` form and shipped with the task, not
with the platform.

It held **one** entry for a long time, and only because the one thing that was
not an algorithm object had to become one. Layering used to be a second mechanism
inside the platform: ``layers.py`` with a coordinator of its own, an
entry-point group of its own (``rsiplat.layer_activations``), and an entry in
``rsiplat.task_evaluations`` that evaluated nothing. None of that described a
capability of the platform; it described one method of improving a thing, which
is what an algorithm is. ``rsiplat.loop_structure`` had already said what that
method is -- "a layer is an operation that covers a whole cycle and whose
inside is another cycle (``newloop``), which is why it needs no mechanism of
its own" -- and :mod:`rsiplat.loop_operations.layer` is that sentence as a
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
(:mod:`rsiplat.loop_operations.stack`), the two interpreters of data-defined
operations (:mod:`rsiplat.loop_operations.declared`), and the operations of the
adapted algorithms that live in this package -- which shipped inventories
already selected by ``module:attr`` and which therefore had to be named
somewhere before arbitrary ``module:attr`` could be refused. Registering them
here does not make them the platform's methods; it records that this
distribution carries their code, so that naming them is not the same act as
naming ``os:system``.

The table is in code and not only in ``pyproject.toml`` for the reason
``rsiplat.harness_engine.BUILTIN_ENGINES`` is: the controller runs from source
snapshots, and a table that exists only in distribution metadata never reaches
a tree that has none. A bare name that no installed distribution declares
resolves through this table (:func:`rsiplat.loop_runner.resolve_operations`),
and installed entry points of other distributions are added to it, never
replacing a name.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

#: Name -> ``module:attr`` of every loop operation this distribution carries.
REGISTERED_OPERATIONS: Mapping[str, str] = MappingProxyType({
    "layer": "rsiplat.loop_operations.layer:layer",
    "layer.await_above": "rsiplat.loop_operations.stack:await_above",
    "layer.observe_lower": "rsiplat.loop_operations.stack:observe_lower",
    "layer.activation": "rsiplat.loop_operations.stack:activation",
    "layer.agent_activation": "rsiplat.loop_operations.stack:agent_activation",
    "layer.validate_decision": "rsiplat.loop_operations.stack:validate_decision",
    "layer.record": "rsiplat.loop_operations.stack:record",
    "layer.propagate_up": "rsiplat.loop_operations.stack:propagate_up",
    "layer.accept": "rsiplat.loop_operations.stack:accept",
    "prompt": "rsiplat.loop_operations.declared:prompt",
    "prompt_edit": "rsiplat.loop_operations.declared:prompt_edit",
    "script": "rsiplat.loop_operations.declared:script",
    "flashrsi.evolve": "rsiplat.loop_operations.flashrsi:evolve",
    "gepa.pareto_select": "rsiplat.loop_operations.gepa:pareto_select",
    "gepa.rollout": "rsiplat.loop_operations.gepa:rollout",
    "gepa.reflect_mutate": "rsiplat.loop_operations.gepa:reflect_mutate",
    "gepa.accept_child": "rsiplat.loop_operations.gepa:accept_child",
    "gepa.pool_update": "rsiplat.loop_operations.gepa:pool_update",
    "rsihub.select": "rsiplat.loop_operations.rsihub:select",
    "rsihub.analyze": "rsiplat.loop_operations.rsihub:analyze",
    "rsihub.rollout": "rsiplat.loop_operations.rsihub:rollout",
    "rsihub.mutate": "rsiplat.loop_operations.rsihub:mutate",
    "rsihub.novelty": "rsiplat.loop_operations.rsihub:novelty",
    "rsihub.validate": "rsiplat.loop_operations.rsihub:validate",
    "rsihub.reflect": "rsiplat.loop_operations.rsihub:reflect",
    "rsihub.gate": "rsiplat.loop_operations.rsihub:gate",
    "rsihub.record": "rsiplat.loop_operations.rsihub:record",
    "panel.deliberate": "rsiplat.loop_operations.panel:deliberate",
})

__all__: list[str] = ["REGISTERED_OPERATIONS"]
