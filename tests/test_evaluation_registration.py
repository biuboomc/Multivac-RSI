"""What the evaluation registration group holds, and what each entry says it is.

This group is the evaluation domain's one registration point. Every entry is an
evaluation plugin, not part of the platform: the core distribution registers
only the `layer` selection, and every scorer comes from a plugin distribution
(docs/EVALUATION_PLUGIN_GROUPS.md section 7). Everything here reads the group
across every installed distribution, not the core's metadata alone. An entry
that scores nothing has to say so rather than be found out by a reader who opens
the module. Both halves are measured here: every registered entry declares a role,
and the role agrees with the plugin the entry loads.
"""
from importlib.metadata import EntryPoint
from types import SimpleNamespace

import pytest

from multivac_rsi import plugin_reference
from multivac_rsi.plugin_reference import ConfiguredEntry
from multivac_rsi.task_evaluation import (ENTRY_POINT_GROUP, ROLES, SCORER, SELECTION,
                                     check_entry_role, entry_role, registered_roles)

#: The registered names that are not scorers. One, and it stays: every layered
#: configuration already writes `evaluation.plugin = "layer"`, so the name must
#: keep resolving, and what it resolves to holds no layering logic -- it hands
#: the declaration to the registered algorithm object. Scoring belongs to the
#: base task's rounds. If this set grows, the group has stopped being a group
#: of scorers and that is a decision, not a detail.
SELECTION_ENTRIES = {"layer"}


def _declared(name, role):
    """One entry point as the installed metadata spells it, role and all.

    The module is spelled plainly rather than built from name: a registered
    name may carry hyphens, and EntryPoint reads extras only off a value
    whose module is a dotted identifier, so composing one from the name
    silently produced an entry with no extras at all.
    """
    return EntryPoint(name, "multivac_rsi.task_evaluations.layer:X [" + role + "]",
                      ENTRY_POINT_GROUP)


def test_every_registered_evaluation_declares_one_known_role():
    """The registration itself carries the role, so this reads the group and
    not a table beside it. Before the roles were declared there was nothing to
    read and `registered_roles` raised."""
    roles = registered_roles()
    assert roles, "the group resolves to nothing; src/multivac_rsi.egg-info may be missing or stale"
    assert set(roles.values()) <= set(ROLES), sorted(set(roles.values()) - set(ROLES))
    entries = plugin_reference.installed(ENTRY_POINT_GROUP)
    assert len(roles) == len(entries)
    providers = {getattr(entry.dist, "name", None) for entry in entries}
    assert len(providers) > 1, "only one distribution registers evaluations: %s" % providers


def test_the_core_distribution_registers_no_scorer():
    """Every scorer is a plugin distribution's; the core keeps the selection only."""
    core = {entry.name for entry in plugin_reference.installed(ENTRY_POINT_GROUP)
            if getattr(entry.dist, "name", None) == "multivac-rsi"}
    assert core == SELECTION_ENTRIES, sorted(core)


def test_the_entries_that_score_nothing_are_exactly_the_ones_we_say_they_are():
    roles = registered_roles()
    selections = {name for name, role in roles.items() if role == SELECTION}
    assert selections == SELECTION_ENTRIES, sorted(selections ^ SELECTION_ENTRIES)
    scorers = set(roles) - selections
    assert scorers, "a group of nothing but selections would score nothing at all"
    assert all(roles[name] == SCORER for name in scorers), sorted(scorers)


def test_the_role_matches_what_the_module_behind_it_does():
    """Read as behaviour, not as metadata: the selection's evaluation target
    refuses to score and the plugin claims no candidate, and no scorer does
    either. This is what keeps the declaration honest as the modules change.
    """
    from multivac_rsi.task_evaluations.layer import LayerEvaluation, _NoEvaluation
    assert LayerEvaluation.selection_free is True
    with pytest.raises(ValueError):
        _NoEvaluation().score(None, None, run_dir=None)
    for entry in plugin_reference.installed(ENTRY_POINT_GROUP):
        loaded = entry.load()
        scores_nothing = getattr(loaded, "selection_free", False) is True
        assert scores_nothing is (entry_role(entry) == SELECTION), entry.name


def test_a_role_that_disagrees_with_the_plugin_it_loads_is_refused():
    """Otherwise the role is a comment: a shim could be registered as a scorer
    and nothing would notice until a round asked it for a measurement."""
    scorer, shim = _declared("harbor-weights", SCORER), _declared("layer", SELECTION)
    assert check_entry_role(scorer, SimpleNamespace()) is not None
    assert check_entry_role(shim, SimpleNamespace(selection_free=True)) is not None
    with pytest.raises(ValueError):
        check_entry_role(scorer, SimpleNamespace(selection_free=True))
    with pytest.raises(ValueError):
        check_entry_role(shim, SimpleNamespace())


def test_an_unknown_or_doubled_role_is_refused():
    for value in ("m:X [grader]", "m:X [scorer,selection]", "m:X [scorer, selection]"):
        with pytest.raises(ValueError):
            entry_role(EntryPoint("x", value, ENTRY_POINT_GROUP))


def test_an_installed_entry_with_no_role_at_all_is_refused():
    with pytest.raises(ValueError):
        check_entry_role(EntryPoint("x", "m:X", ENTRY_POINT_GROUP), SimpleNamespace())


def test_a_reference_the_task_package_carries_declares_no_role():
    """A `package:` selection puts the code's location where the extra would
    go, so it declares none and is accepted as it was before. The group's shape
    is a statement about what the platform registers; a task package's own
    evaluation is not asked to classify itself."""
    entry = ConfiguredEntry("mine", "package:evaluation.py:X", ENTRY_POINT_GROUP)
    assert entry_role(entry) is None
    assert check_entry_role(entry, SimpleNamespace()) is not None
    assert check_entry_role(entry, SimpleNamespace(selection_free=True)) is not None


def test_a_role_is_not_a_feedback_declaration():
    """Asked and answered here so it does not drift: per-task feedback is a
    capability of the backend an evaluation binds, negotiated from the options
    it was constructed with -- `solver-checker` offers per-instance rows only
    for the splits it was given -- so no role implies a feedback mode and the
    vocabulary deliberately says nothing about one."""
    from multivac_rsi.eval_broker import FEEDBACK_MODES
    assert not set(ROLES) & FEEDBACK_MODES
    assert not any("feedback" in description for description in ROLES.values())
