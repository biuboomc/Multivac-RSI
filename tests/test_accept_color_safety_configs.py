"""The colour-safety acceptance configurations: what a layer may hand down, and what it costs.

``acc12g-1124a`` died at 22:47:04Z on "level 'probe' evaluates at most 4
candidate(s) per call, got 7", one lap after its layer handed down an ``evolve``.
The contradiction was in the pair of configurations all along:
``accept_12_color_safety_l2_l0_gepa.json`` hands down an ``evolve`` with
``population: 6`` -- one baseline plus six variants -- and
``accept_12_color_safety_l2_l0_gepa_lower.json`` admitted four candidates per
call, because the cap had been sized for the arm's *starting* algorithm, GEPA,
which offers one. The point of a two-layer run is that the layer above may
replace the algorithm, so the cap has to fit what it may hand down.

``acc14o-1124a`` survived that lap because it starts on ``evolve`` and was given
seven. It is the arm that moved *towards* ``evolve`` that died on the cap, which
is why this is a property of the pair and not of one file.

These tests hold the two numbers together: what a layer may hand down, and what
the evaluator-lease ceiling has to be for thirty attempts of it.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from multivac_rsi.loop_operations.flashrsi import DEFAULT_POPULATION

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"

def two_layer_arms():
    """Every two-layer arm in ``examples/run_configs``, derived from the files.

    An upper is a configuration whose evaluation plugin is ``layer``; its lower
    is a configuration it names whose own declaration carries an unbilled level
    with a ``max_candidates``, because that cap is what the property here is
    about. Derived rather than listed: the hand-written list this replaces had
    the six colour-safety arms, and review found a seventh arm it did not name
    (``layered_epfl_lut6_synthesis``, cap 4), which is how a list fails -- the
    arms it leaves out are exactly the ones nothing checks.
    """
    arms = []
    for path in sorted(CONFIGS.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        upper = json.loads(text)
        options = ((upper.get("task_setup") or {}).get("options") or {})
        if ((options.get("evaluation") or {}).get("plugin")) != "layer":
            continue
        for name in sorted(set(re.findall(r"[A-Za-z0-9_.-]+[.]json", text))):
            if name == path.name or not (CONFIGS / name).is_file():
                continue
            lower = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
            declared = ((lower.get("task_setup") or {}).get("options") or {})
            unbilled = [row for row in (declared.get("invocation_levels") or [])
                        if not (row.get("access") or {}).get("billed", True)]
            if not unbilled:
                continue
            arms.append((path.stem, (CONFIGS / name).stem,
                         int((unbilled[0].get("access") or {})["max_candidates"])))
    return sorted(arms)


#: The arms as they stand, so that a two-layer arm cannot arrive unclassified:
#: a new one fails this and has to be put in one of the two groups below.
CENSUS = {
    ("accept_12_color_safety_l2_l0_gepa", "accept_12_color_safety_l2_l0_gepa_lower"): 9,
    ("accept_13_color_safety_l2_l0_hill_climb",
     "accept_13_color_safety_l2_l0_hill_climb_lower"): 9,
    ("accept_14_color_safety_l2_l0_opro", "accept_14_color_safety_l2_l0_opro_lower"): 9,
    ("smoke_accept_12_color_safety_l2_l0_gepa",
     "smoke_accept_12_color_safety_l2_l0_gepa_lower"): 9,
    ("smoke_accept_13_color_safety_l2_l0_hill_climb",
     "smoke_accept_13_color_safety_l2_l0_hill_climb_lower"): 9,
    ("smoke_accept_14_color_safety_l2_l0_opro",
     "smoke_accept_14_color_safety_l2_l0_opro_lower"): 9,
    ("layered2_loop_epfl_lut6_synthesis", "epfl_lut6_synthesis_loop_l0_configured"): 24,
    ("layered2_loop_epfl_lut6_synthesis_accepted_top",
     "epfl_lut6_synthesis_loop_l0_configured"): 24,
    ("stack_host_loop_epfl_lut6_synthesis", "epfl_lut6_synthesis_loop_l0_configured"): 24,
    ("layered_epfl_lut6_synthesis", "epfl_lut6_synthesis_configured"): 4,
}

#: The two-layer colour-safety arms, read out of the census: the layer's
#: configuration and the lower run's. Both the formal pair and the smoke pair,
#: because a smoke that admits a batch the formal run refuses is a smoke that
#: cannot see the formal run's death -- which is what happened on 11-23.
TWO_LAYER = [pair for pair in sorted(CENSUS) if "color_safety" in pair[0]]

#: The two-layer arms this change does not touch, with the cap each runs on.
#: They are measured on their own records and re-sizing their caps would make
#: those records incomparable, which is the same reason the single-layer colour
#: arms keep theirs.
OUT_OF_SCOPE = {pair: cap_ for pair, cap_ in CENSUS.items() if "color_safety" not in pair[0]}


def test_the_two_layer_arms_are_the_ones_the_files_declare():
    """The coverage is derived, so a new arm cannot be missing from it.

    This is the test the hand-written list could not be: it fails when a
    configuration becomes two-layer, or names a different lower, or its lower's
    cap moves -- and then the arm has to be put in ``TWO_LAYER`` or in
    ``OUT_OF_SCOPE`` deliberately.
    """
    derived = {(upper, lower): cap_ for upper, lower, cap_ in two_layer_arms()}
    assert derived == CENSUS
    assert len(TWO_LAYER) == 6 and len(OUT_OF_SCOPE) == 4


@pytest.mark.parametrize("pair", sorted(OUT_OF_SCOPE), ids=lambda pair: pair[0])
def test_an_arm_outside_this_change_has_its_cap_on_the_record(pair):
    """Named, with its number, and one of them carries the same contradiction.

    The three ``epfl_lut6_synthesis_loop_l0_configured`` arms admit 24
    candidates a call, which takes anything a layer can hand down, the default
    ``evolve`` (1 + 8) included. ``layered_epfl_lut6_synthesis``'s lower admits
    **4**, which is acc12g-1124a's contradiction exactly: a layer that hands
    down an ``evolve`` there offers 9 against a cap of 4. It is not changed
    here -- that arm has its own records and its own acceptance, and re-sizing
    its cap is a decision for whoever owns them -- but it is written down
    rather than left out, which is what the list did.
    """
    assert CENSUS[pair] == OUT_OF_SCOPE[pair]
    if pair[1] == "epfl_lut6_synthesis_configured":
        assert OUT_OF_SCOPE[pair] < 1 + DEFAULT_POPULATION
    else:
        assert OUT_OF_SCOPE[pair] >= 1 + DEFAULT_POPULATION

#: The single-layer arms, whose records exist and are not being re-measured.
SINGLE_LAYER = {"accept_09_color_safety_l1_gepa": (4, 600),
                "accept_10_color_safety_l1_hill_climb": (4, 600),
                "accept_11_color_safety_l1_opro": (7, 600)}

#: Measured on acc11o-1124a at 2026-11-25 05:33Z: 156 released evaluator leases
#: over 9 completed gate attempts, with 7 candidates in every probe call
#: (``unbilled_evaluation`` rows: ``candidates: 7``, 6 calls). 17.3 leases an
#: attempt, and the cost scales with the batch, not with the round -- the
#: single-candidate arms spent 4.5 (acc09g) and 5.6 (acc10h) an attempt.
MEASURED_LEASES, MEASURED_ATTEMPTS, MEASURED_BATCH = 156, 9, 7
#: ``iteration_stop.max_attempts`` in every one of these configurations.
ATTEMPTS = 30


def load(name):
    return json.loads((CONFIGS / (name + ".json")).read_text(encoding="utf-8"))


def level(config):
    """The run's one declared unbilled level."""
    levels = ((config.get("task_setup") or {}).get("options") or {}).get("invocation_levels") or []
    unbilled = [row for row in levels if not (row.get("access") or {}).get("billed", True)]
    assert len(unbilled) == 1, [row.get("name") for row in levels]
    return unbilled[0]


def cap(config):
    return int((level(config).get("access") or {})["max_candidates"])


def leases(config):
    options = ((config.get("task_setup") or {}).get("options") or {})
    return ((options.get("evaluation") or {}).get("options") or {}).get("max_evaluator_leases")


def populations(value, out=None):
    """Every ``population`` an operation in this configuration names."""
    out = [] if out is None else out
    if isinstance(value, dict):
        if isinstance(value.get("population"), int):
            out.append(value["population"])
        for item in value.values():
            populations(item, out)
    elif isinstance(value, list):
        for item in value:
            populations(item, out)
    return out


def projected_leases(batch):
    """What thirty attempts cost at ``batch`` candidates a call, from the measurement."""
    per_attempt = MEASURED_LEASES / MEASURED_ATTEMPTS * batch / MEASURED_BATCH
    return math.ceil(per_attempt * ATTEMPTS)


@pytest.mark.parametrize("upper,lower", TWO_LAYER, ids=[pair[1] for pair in TWO_LAYER])
def test_a_population_the_layer_may_hand_down_fits_the_lower_runs_cap(upper, lower):
    """acc12g's death, as a property of the two files rather than of its log."""
    admitted = cap(load(lower))
    for population in populations(load(upper)):
        assert 1 + population <= admitted, (
            "%s hands down a population of %d, which is %d candidates in one call, "
            "and %s admits %d" % (upper, population, 1 + population, lower, admitted))


@pytest.mark.parametrize("upper,lower", TWO_LAYER, ids=[pair[1] for pair in TWO_LAYER])
def test_a_lower_run_admits_an_evolve_that_names_no_population(upper, lower):
    """The layer above writes the operation, and it need not name a population.

    ``flashrsi.evolve`` then uses its own default, so the call is one baseline
    plus ``DEFAULT_POPULATION`` variants. A cap below that refuses an operation
    the layer is entitled to write, at execution, fatally -- which is what the
    three runs of 2026-11-24 found out one lap after their first structure
    change.
    """
    assert cap(load(lower)) >= 1 + DEFAULT_POPULATION


@pytest.mark.parametrize("upper,lower", TWO_LAYER, ids=[pair[1] for pair in TWO_LAYER])
def test_the_lease_ceiling_covers_thirty_attempts_of_the_widest_batch(upper, lower):
    """The two numbers are one decision, so a cap cannot rise on its own.

    Green before this change as well as after -- at a cap of 4 the projection was
    297 against a ceiling of 600 -- and that is the point: it is here to refuse
    the next cap rise that leaves the ceiling where it is. A smoke configuration
    declares no ceiling and takes the platform's own, so there is nothing to
    check there.
    """
    config = load(lower)
    ceiling = leases(config)
    if ceiling is None:
        pytest.skip("%s declares no evaluator-lease ceiling" % lower)
    assert int(ceiling) >= projected_leases(cap(config))


@pytest.mark.parametrize("name", sorted(SINGLE_LAYER))
def test_the_single_layer_arms_keep_the_budget_their_records_were_measured_under(name):
    """Not changed, and this says so rather than leaving it to be noticed.

    acc10h-1124a finished at 05:32Z (held-out 15.7611), acc09g-1124a was in its
    final evaluation and acc11o-1124a was still running, all three at these
    numbers. A single-layer arm's algorithm is the one it starts with -- nothing
    hands it another -- so the reason to raise the cap does not apply to it, and
    raising the ceiling would mean its finished record was measured under a
    budget the file no longer states.
    """
    config = load(name)
    assert (cap(config), int(leases(config))) == SINGLE_LAYER[name]


# --------------------------------- what a smoke has to be able to reach
#: The smoke pairs, and the lowers that stop the run.
SMOKES = [pair for pair in TWO_LAYER if pair[0].startswith("smoke_")]

#: The first boundary is held after round 1, so the earliest a handed-down
#: structure runs is round 2 and two completed laps on it are rounds 3 and 4.
#: Four would be the bare minimum if every lap submitted; a refused patch and a
#: refused lap cost no attempt, and the rehearsal spends two refusals, so six.
LAPS_AFTER_A_CHANGE = 6


def iteration_stop(config):
    return (((config.get("task_setup") or {}).get("options") or {})
            .get("overrides") or {}).get("iteration_stop") or {}


def inventory(config):
    return (((config.get("task_setup") or {}).get("options") or {}).get("agent")
            or {}).get("inventory") or {}


def options_of(loop):
    """Every operation's options in a handed-down structure, by position and plugin."""
    out = {}
    for position, operations in (loop.get("positions") or {}).items():
        if not isinstance(operations, list):
            continue
        for operation in operations:
            out[(position, operation.get("plugin"))] = dict(operation.get("options") or {})
    return out


@pytest.mark.parametrize("upper,lower", SMOKES, ids=[pair[1] for pair in SMOKES])
def test_a_smoke_can_reach_the_second_lap_after_a_structure_change(upper, lower):
    """The 11-23 smokes could not, and that is why they were green.

    Measured afterwards, run by run: smk12g-1123b, smk13h-1123a and
    smk14o-1123a each DID replace the structure -- at round 2, all three -- and
    then ran zero laps on it, because the lower stopped at two gate attempts and
    round 2 was its last. Three green smokes said nothing at all about the lap
    that ended every two-layer formal run the next day. A smoke that stops
    before the lap it is meant to exercise is not a smoke for it.
    """
    stop = iteration_stop(load(lower))
    assert int(stop["max_attempts"]) >= LAPS_AFTER_A_CHANGE
    assert int(stop["min_attempts"]) >= LAPS_AFTER_A_CHANGE


@pytest.mark.parametrize("upper,lower", SMOKES, ids=[pair[0] for pair in SMOKES])
def test_a_smoke_upper_is_given_a_patch_that_will_be_refused(upper, lower):
    """A refusal that happens by luck is not a rehearsal of the refusal path.

    ``rehearsal_loop`` is ``replacement_loop`` with its ``file`` option naming
    something the part does not contain, and nothing else touched. The boundary
    refuses it as it arrives -- part_file_refusal asks read_target, the same
    validator the lap would -- so the structure never changes and the run goes
    on, which is the half of the fix a smoke can drive deterministically.
    """
    inv = inventory(load(upper))
    assert "smoke_rehearsal" in inv and "rehearsal_loop" in inv
    bent, good = options_of(inv["rehearsal_loop"]), options_of(inv["replacement_loop"])
    assert sorted(bent) == sorted(good) and bent != good
    files = {options.get("file") for options in bent.values() if "file" in options}
    assert files and files != {options.get("file") for options in good.values()}
    for key, options in good.items():
        assert {name: value for name, value in bent[key].items() if name != "file"} == \
               {name: value for name, value in options.items() if name != "file"}


@pytest.mark.parametrize("upper,lower", SMOKES, ids=[pair[0] for pair in SMOKES])
def test_the_arm_that_can_rehearse_a_mid_lap_refusal_does(upper, lower):
    """Only ``flashrsi.evolve`` reads ``part_role``.

    gepa's and rsihub's ``_part`` call ``mutable_part(declaration)`` without a
    wanted role, so a wrong ``part_role`` changes nothing for those arms. The
    arm whose replacement structure does name one carries a second rehearsal:
    wrong in a way the boundary cannot foresee, refused when the operation runs.
    That is acc14o-1124a's death, and the rehearsal is that the run survives it.
    """
    inv = inventory(load(upper))
    good = options_of(inv["replacement_loop"])
    names_a_role = any("part_role" in options for options in good.values())
    if not names_a_role:
        assert "rehearsal_loop_lap" not in inv
        pytest.skip("%s hands down operations that do not read part_role" % upper)
    bent = options_of(inv["rehearsal_loop_lap"])
    assert sorted(bent) == sorted(good)
    roles = {options.get("part_role") for options in bent.values() if "part_role" in options}
    assert roles and roles != {options.get("part_role") for options in good.values()}
    for key, options in good.items():
        assert {name: value for name, value in bent[key].items() if name != "part_role"} == \
               {name: value for name, value in options.items() if name != "part_role"}


@pytest.mark.parametrize("name", [pair[0] for pair in TWO_LAYER
                                  if not pair[0].startswith("smoke_")]
                                 + [pair[1] for pair in TWO_LAYER
                                    if not pair[1].startswith("smoke_")]
                                 + sorted(SINGLE_LAYER))
def test_a_formal_configuration_carries_no_rehearsal(name):
    """The rehearsal drives the subject, so it must never run a formal arm.

    It tells the layer above what to hand down and in which order. That is the
    right thing for a platform smoke and the wrong thing for a measurement of
    what a layer decides on its own.
    """
    inv = inventory(load(name))
    assert not [key for key in inv if key.startswith("rehearsal") or key.startswith("smoke_")]
