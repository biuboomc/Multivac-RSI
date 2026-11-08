"""The algorithm objects this distribution registers in ``rsiplat.loop_operations``.

The group was deliberately empty: the platform provides the pipeline, not the
methods, and every algorithm that has run on it -- RSIHub's hill climb,
FlashRSI's OPRO, the hyperagents recipe -- was selected from a task package
with ``plugin_reference``'s ``package:`` form and shipped with the task, not
with the platform.

It holds **one** entry now, and only because the one thing that was not an
algorithm object had to become one. Layering used to be a second mechanism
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
"""
from __future__ import annotations

__all__: list[str] = []
