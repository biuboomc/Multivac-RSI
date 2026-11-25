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
from pathlib import Path

import pytest

from multivac_rsi.loop_operations.flashrsi import DEFAULT_POPULATION

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"

#: The two-layer colour-safety arms: the layer's configuration and the lower
#: run's. Both the formal pair and the smoke pair, because a smoke that admits a
#: batch the formal run refuses is a smoke that cannot see the formal run's
#: death -- which is what happened on 11-23.
TWO_LAYER = [
    ("accept_12_color_safety_l2_l0_gepa", "accept_12_color_safety_l2_l0_gepa_lower"),
    ("accept_13_color_safety_l2_l0_hill_climb", "accept_13_color_safety_l2_l0_hill_climb_lower"),
    ("accept_14_color_safety_l2_l0_opro", "accept_14_color_safety_l2_l0_opro_lower"),
    ("smoke_accept_12_color_safety_l2_l0_gepa", "smoke_accept_12_color_safety_l2_l0_gepa_lower"),
    ("smoke_accept_13_color_safety_l2_l0_hill_climb",
     "smoke_accept_13_color_safety_l2_l0_hill_climb_lower"),
    ("smoke_accept_14_color_safety_l2_l0_opro", "smoke_accept_14_color_safety_l2_l0_opro_lower"),
]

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
