"""What the Agent may measure for free on epfl6 is never what decides acceptance.

epfl6's instances are split three ways -- ``dev`` 7, ``validation`` 5, ``test``
7 -- and the package's own evaluation target names ``validation``
(``examples/task_packages/epfl_lut6_synthesis/evaluation.json``), so the billed
gate score is those five rows. While an unbilled probe level was scored on the
session's own set it was those same five rows measured twice: free feedback
computed on the rows that decide acceptance. In a matched pair of runs -- same
code, same start, differing only in layering -- the arm with the better gate
score had the *worse* held-out score, and the gate-to-held-out drop was 0.3535
on one arm and 0.3925 on the other. Against a within-run attempt spread of
~0.008, a gate seed-to-seed spread of 0.019-0.023 and a held-out seed-to-seed
spread of 0.0775, a drop that size is an order of magnitude past every scale on
this task, which is why it is read as fitting the gate rows and not as noise.

So free, unbilled measuring reads ``dev``. These tests hold that binding down
in three places, because the claim has three parts:

* every run config on this task routes each unbilled level to the ``dev`` set
  by name, and leaves ``final`` on the held-out split;
* the session that measures those levels is actually *opened* on ``dev`` --
  the overlay in ``probe.target`` reaches
  ``ConfiguredTaskSetup._open_probe_set`` and replaces the split in the run's
  own target, which is the gate's;
* a ``dev`` row is never a ``validation`` or ``test`` row, which is what makes
  "measured on dev" mean "not measured on the gate rows" at all.

A level that names no set is scored on the session's own set, and this package
declares no ``eval_profiles`` (``package.host.eval_profiles == ()`` on the
loaded package), so ``EvalBroker._bind_levels`` returns before the refusal that
would otherwise catch one. Nothing below the configuration layer will notice a
config that drops ``evaluates`` again; that is this file's job.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from multivac_rsi.eval_levels import load_invocation_level

REPO = Path(__file__).resolve().parents[1]
RUN_CONFIGS = REPO / "examples" / "run_configs"
PACKAGE = REPO / "examples" / "task_packages" / "epfl_lut6_synthesis"

#: The run configs that evaluate this task package, found rather than listed:
#: a new epfl6 config is covered the moment it exists.
CONFIGS = tuple(sorted(
    path.name for path in RUN_CONFIGS.glob("*.json")
    if "epfl_lut6_synthesis" in path.read_text(encoding="utf-8")))


def document(name):
    return json.loads((RUN_CONFIGS / name).read_text(encoding="utf-8"))


def options_of(name):
    return document(name).get("task_setup", {}).get("options", {})


def roles(options):
    """Which split plays which role, read where the run and the plugin say it.

    The plugin's signature carries the defaults (``agent_split`` dev,
    ``feedback_split`` validation, ``final_split`` test) and a run config may
    override any of them, so neither is written out here: a run that renamed a
    split would still be checked against its own names.
    """
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation

    declared = dict(options.get("evaluation", {}).get("options", {}))
    signature = inspect.signature(SolverCheckerEvaluation.__init__).parameters
    return {role: declared.get(role, signature[role].default)
            for role in ("agent_split", "feedback_split", "final_split")}


def values_at(node, wanted, path=()):
    """Every ``(path, value)`` for key ``wanted``, patches and layer bases included."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == wanted:
                yield "/".join([*path, str(key)]), value
            yield from values_at(value, wanted, (*path, str(key)))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from values_at(value, wanted, (*path, str(index)))


def test_the_configs_are_found():
    """A glob that matched nothing would make every test below vacuously green."""
    assert len(CONFIGS) >= 8, CONFIGS


@pytest.mark.parametrize("name", CONFIGS)
def test_unbilled_levels_are_scored_on_dev_and_final_stays_held_out(name):
    options = options_of(name)
    split = roles(options)
    levels = [load_invocation_level(row) for row in options.get("invocation_levels", ())]

    if not levels:
        # A layer config performs no evaluation of its own: it names a base
        # config, which is itself in CONFIGS and checked on its own account.
        # What it must not do is re-declare either half of the binding in a
        # patch, which would rebind the lower run's probe without the base
        # file ever changing.
        for wanted in ("invocation_levels", "probe"):
            at = [where for where, _ in values_at(document(name), wanted)]
            assert at == [], ("%s re-declares %r at %s; the base config's binding would "
                              "not be what runs" % (name, wanted, at))
        bases = [Path(str(value)).name for _, value in values_at(document(name), "base_config")]
        assert bases, "%s declares no level and names no base config: nothing measures it" % name
        assert set(bases) <= set(CONFIGS), \
            "%s layers over %s, which is not among the configs checked here" % (name, bases)
        return

    probe = options.get("probe")
    assert probe, ("%s declares an unbilled level and no probe set, so the level is "
                   "scored on the set this run evaluates -- the gate rows" % name)
    assert probe["target"]["split"] == split["agent_split"], \
        "%s probes %r, not the dev split" % (name, probe["target"]["split"])
    assert probe["target"]["split"] not in (split["feedback_split"], split["final_split"]), \
        "%s probes the rows that score it" % name
    for level in levels:
        if level.billed:
            continue
        assert level.evaluates == probe["set"], (
            "%s level %r is scored on %r; an unbilled level that names no set is measured "
            "on this session's own set, which is the gate's %r"
            % (name, level.name, level.evaluates or "", split["feedback_split"]))
    assert options["final"]["target"]["split"] == split["final_split"], \
        "%s no longer reports on the held-out split" % name


@pytest.mark.parametrize("name", [name for name in CONFIGS
                                  if "invocation_levels" in options_of(name)])
def test_the_probe_session_is_opened_on_dev_not_on_the_run_target(name, monkeypatch):
    """The overlay has to reach the session, not merely sit in the file.

    ``probe.target`` is an overlay on the run's own evaluation target, and that
    target is the gate's: the package declares ``split: validation``. So the one
    thing worth asserting is the target the second session is *opened* with. The
    Broker constructor and the evaluator factory are stood in for -- both have
    their own tests, and what is under test here is the merge in
    ``_open_probe_set`` together with the configuration feeding it.
    """
    import multivac_rsi.eval_broker as eval_broker
    import multivac_rsi.evaluation_runtime as evaluation_runtime
    from multivac_rsi.task_package import load_task_package
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

    package = load_task_package(PACKAGE)
    own_target = dict(package.host.run_intent.evaluation)
    split = roles(options_of(name))
    assert own_target["split"] == split["feedback_split"], \
        "this run is gated on %r, so that is what a probe must avoid" % own_target["split"]

    setup = ConfiguredTaskSetup(**options_of(name))
    opened = {}
    monkeypatch.setattr(evaluation_runtime, "evaluator_for_target",
                        lambda target, registry=None, runtime_context=None: (None, None))
    monkeypatch.setattr(eval_broker.EvalBroker, "open",
                        classmethod(lambda cls, profile, **kw: opened.update(kw) or object()))

    class Host:
        run_dir = Path("/run-dir-is-never-written-here")

        def trajectory_journal(self):
            return None

    sessions = setup._open_probe_set(Host(), package, Path("/mount"))

    assert sessions, ("%s opened no second session, so its unbilled levels would be "
                      "measured by the gate session, on the gate rows" % name)
    assert set(sessions) == {split["agent_split"]}
    assert opened["evaluation_target"]["split"] == split["agent_split"], \
        "the probe session measures %r" % opened["evaluation_target"]["split"]
    # The rest of the target is the run's, unchanged: same evaluator, same task,
    # same candidate kind. A probe on another evaluator would not be a cheaper
    # measurement of this task.
    for field in ("adapter", "candidate_kind", "config_id"):
        assert opened["evaluation_target"][field] == own_target[field]


def test_a_dev_row_is_never_a_validation_or_test_row():
    """Disjointness is the other half of "measured on dev, not on the gate rows".

    The splits live in the source, not in the repository, so what is asserted
    here is the rule the plugin enforces when it loads them: an instance
    belongs to exactly one split. Were that not enforced, a ``dev`` probe could
    be measuring gate rows under another name.
    """
    from multivac_rsi.task_evaluation import load_task_evaluation

    evaluation = options_of("val_epfl6_rsihub.json")["evaluation"]
    options = dict(evaluation["options"])
    disjoint = {"dev": ["ctrl", "cavlc"], "validation": ["i2c", "max"],
                "test": ["arbiter", "voter"]}
    built = load_task_evaluation(evaluation["plugin"], {**options, "splits": disjoint})
    assert set(built.splits) == {"dev", "validation", "test"}

    overlapping = {**disjoint, "dev": ["ctrl", "i2c"]}
    with pytest.raises(ValueError, match="exactly one split"):
        load_task_evaluation(evaluation["plugin"], {**options, "splits": overlapping})
