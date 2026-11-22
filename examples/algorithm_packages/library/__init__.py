"""Operator plugins for externally-defined improvement algorithms.

The layout follows RSIHub's ``library/<stage>/<name>.py``: one file per stage,
the recipe (here an ``algorithm.json``) selecting operators by name and passing
each its own nested options. Nothing here is imported by the platform; every
operator is reached through ``multivac_rsi.plugin_reference``'s ``package:`` form, so
the configuration says where the code lives.

The call contract is in ``PROTOCOL.md`` next to this package, because the
platform defines none (gap F2-5).

Why every selection names this *directory* and not a file
---------------------------------------------------------

The natural reference for ``select.greedy`` is
``package:library/select.py:greedy`` -- a single file, which
``plugin_reference`` explicitly supports. It does not work.
``plugin_reference._import_path`` loads a lone ``.py`` file as a synthetic
top-level module with no parent package, so the first ``from . import
abc_recipe`` inside it raises ``ImportError: attempted relative import with no
known parent package``. RSIHub's own layout rule is that generic helpers live in
``library/_shared/`` and method helpers in ``library/_methods_shared/<method>/``
and that operator files import them, so the file form cannot load RSIHub's
operators at all.

The directory form *does* build a real package (``spec_from_file_location``
with ``submodule_search_locations``), so the selections all read
``package:library:<module>.<function>`` and this ``__init__`` imports the
submodules so ``getattr`` can walk to them. That is gap **F2-8**, and this
paragraph is the workaround.
"""

from . import (abc_recipe, absorb, agentverse, analyze, guardrail, mutate, opro,
               rollout, select)

__all__ = ["abc_recipe", "absorb", "agentverse", "analyze", "guardrail",
           "mutate", "opro", "rollout", "select"]
