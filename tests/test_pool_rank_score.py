"""A score that ranks one solution against the pool of all the others.

The official ROADEF/EURO 2026 order is lexicographic over the whole sorted load
vector, and the cross-team score is a count of the teams a solution beats. Both
facts make a candidate's score a property of the *pool*, not of the candidate:
there is no single number of its own to record and compare later.

The modes this plugin had cannot express that. ``objective`` reduces the vector
to its first element, which is what the T-ASR packages did while their README
said the Subject had not been read -- and measured on the retained solutions of
run #1 it is nearly constant: one value of ``worst_instance_mlu`` across 31
evaluations, where the pool rank separates 26.

What is verified here:

* The comparison is **lexicographic over the whole vector**, so two solutions
  with the same worst link are still ordered by the next one down.
* A point is scored for each pool member the candidate is **strictly** better
  than, never for a tie, and the result is that count over the pool size.
* An instance with no usable solution scores **zero** -- the official rule, and
  the same verdict ``instance_outcome`` reports, because both read one
  predicate.
* The pool is **the attempts already written beside this one**, and a detail
  file that does not parse yet is an attempt that has not completed, which the
  official rule excludes anyway.
* A larger pool can only lower a score, which makes the recomputed score a
  **testable** quantity rather than a claim.
"""
import json

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi_evals_solvers.solver_checker_backend import (
    SolverCheckerError, aggregate_scores, expand_rle, instance_outcome, instance_score, pool_vectors)


#: A pool score, as the official configuration declares it: higher is better,
#: an unusable instance scores nothing, and a split's score is the sum over its
#: instances rather than their mean.
POOL_METRIC = {"id": "official_points", "score": "lexicographic_pool", "objective": "maximize",
               "infeasible_score": 0.0, "aggregate": "sum"}

#: One instance's load vector in the run-length form the checker emits at six
#: decimal places: 3 links at 0.737021, then one at 0.5, then two at 0.25.
MINE = [[0.737021, 3], [0.5, 1], [0.25, 2]]
#: The same worst link, and worse further down -- ordered only by the vector.
SAME_WORST_THEN_WORSE = [[0.737021, 3], [0.6, 1], [0.25, 2]]
#: The same worst link, and better further down.
SAME_WORST_THEN_BETTER = [[0.737021, 3], [0.4, 1], [0.25, 2]]
#: A worse worst link, decided on the first element alone.
WORSE_WORST = [[0.741388, 3], [0.1, 1], [0.1, 2]]


def _solution(rle, **extra):
    return {"feasible": True, "objective": rle[0][0], "saturations_rle": rle, **extra}


# ------------------------------------------------------------- the comparison

def test_the_vector_decides_beyond_its_first_element():
    """Two solutions whose worst link is identical are still ordered.

    This is the whole reason the vector is the unit: ``objective`` compares
    only ``saturations[0]``, and on the five tight T-ASR instances that first
    element is pinned at the baseline's value, so every candidate reads as a
    tie there.
    """
    pool = (expand_rle(SAME_WORST_THEN_WORSE), expand_rle(SAME_WORST_THEN_BETTER))
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=pool) == pytest.approx(0.5)


def test_a_point_for_each_member_beaten_and_none_for_a_tie():
    pool = (expand_rle(WORSE_WORST), expand_rle(SAME_WORST_THEN_WORSE), expand_rle(MINE))
    # Two of the three are strictly worse; the identical one is not beaten.
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=pool) == pytest.approx(2 / 3)


def test_beating_no_one_scores_zero_and_beating_everyone_scores_one():
    beaten_by_all = (expand_rle(MINE), expand_rle(SAME_WORST_THEN_BETTER))
    assert instance_score(_solution(WORSE_WORST), 0.1, POOL_METRIC, pool=beaten_by_all) == 0.0
    assert instance_score(_solution(MINE), 0.1, POOL_METRIC,
                          pool=(expand_rle(WORSE_WORST),)) == 1.0


def test_a_pool_score_with_no_pool_is_refused_rather_than_called_zero():
    """Nothing to rank against is not the same as losing to everyone.

    Zero would be indistinguishable from a solution that lost every
    comparison, and the baseline is always a pool member, so an empty pool is a
    configuration that did not deliver one.
    """
    with pytest.raises(SolverCheckerError):
        instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=())


@pytest.mark.parametrize('result', [
    {"feasible": False, "objective": 0.737021, "saturations_rle": MINE},
    {"feasible": True, "objective": float("nan"), "saturations_rle": MINE},
    {"feasible": None, "reason": "timeout"},
    {"feasible": True, "objective": 0.737021},
])
def test_an_instance_without_a_usable_vector_scores_nothing_and_is_not_scored(result):
    """Zero points for that instance, and ``instance_outcome`` agrees.

    The last case is the one the old predicate got wrong: a feasible result
    carrying a finite objective but no vector. Under this score the vector is
    the measurement, so there is nothing to rank -- and the two functions have
    to say so together, which is the constraint ``instance_outcome`` states in
    its own docstring.
    """
    pool = (expand_rle(MINE),)
    assert instance_score(result, 0.737021, POOL_METRIC, pool=pool) == 0.0
    assert instance_outcome(result, POOL_METRIC) != outcome_classes.SCORED


def test_an_outcome_asked_without_a_metric_is_the_one_it_always_reported():
    """``plan_harness_backend`` calls it with the result alone, and this score
    must not change what that caller is told."""
    both_ways = {"feasible": True, "objective": 0.737021}
    assert instance_outcome(both_ways) == outcome_classes.SCORED
    assert instance_outcome({"feasible": True, "objective": float("inf")}) != outcome_classes.SCORED


# ------------------------------------------------------------- the run length

@pytest.mark.parametrize('broken', [[[0.5]], [[0.5, 0]], [["x", 2]], [[0.5, -1]], [[0.5, 2, 3]], "0.5"])
def test_a_run_length_vector_that_cannot_be_read_is_refused(broken):
    """Never silently a shorter vector: a vector read short compares as better
    than it is, because lexicographic order stops at the first difference."""
    with pytest.raises(SolverCheckerError):
        expand_rle(broken)


def test_the_run_length_form_expands_to_the_vector_it_encodes():
    assert expand_rle(MINE) == (0.737021, 0.737021, 0.737021, 0.5, 0.25, 0.25)


# ---------------------------------------------------------------- the pool

def _attempt(root, attempt_id, instance, rle):
    directory = root / attempt_id
    directory.mkdir(parents=True)
    detail = {instance: {"feasible": True, "objective": rle[0][0], "saturations_rle": rle}}
    (directory / "private_instance_results.json").write_text(json.dumps(detail), encoding="utf-8")
    return directory


def test_the_pool_is_the_attempts_already_written_beside_this_one(tmp_path):
    """No new state: each completed evaluation already wrote its own detail.

    A second place to keep the pool would be a second truth to hold consistent
    with this one -- and ``evaluation_runs/`` refuses a directory that carries
    no attempt identity, so there is nowhere there to put it.
    """
    runs = tmp_path / "evaluation_runs"
    _attempt(runs, "att-older", "inst-03", WORSE_WORST)
    _attempt(runs, "att-other", "inst-03", SAME_WORST_THEN_WORSE)
    mine = runs / "att-mine"
    mine.mkdir()

    found = pool_vectors(mine, ("inst-03",))
    assert found["inst-03"] == (expand_rle(WORSE_WORST), expand_rle(SAME_WORST_THEN_WORSE))


def test_the_attempt_being_scored_is_not_its_own_pool_member(tmp_path):
    runs = tmp_path / "evaluation_runs"
    mine = _attempt(runs, "att-mine", "inst-03", MINE)
    _attempt(runs, "att-older", "inst-03", WORSE_WORST)

    assert pool_vectors(mine, ("inst-03",))["inst-03"] == (expand_rle(WORSE_WORST),)


def test_a_detail_file_still_being_written_is_not_a_pool_member(tmp_path):
    """It belongs to an attempt that has not completed, which the official rule
    excludes -- so skipping it is the rule, not a loss. The pool size travels
    onto the receipt, so the skip is visible rather than silent."""
    runs = tmp_path / "evaluation_runs"
    _attempt(runs, "att-older", "inst-03", WORSE_WORST)
    half = runs / "att-running"
    half.mkdir()
    (half / "private_instance_results.json").write_text('{"inst-03": {"feas', encoding="utf-8")
    mine = runs / "att-mine"
    mine.mkdir()

    assert pool_vectors(mine, ("inst-03",))["inst-03"] == (expand_rle(WORSE_WORST),)


def test_an_instance_a_pool_member_has_no_vector_for_is_not_counted(tmp_path):
    """An attempt whose solution for this instance was infeasible is a member
    of the pool for the instances it did solve, and absent for this one."""
    runs = tmp_path / "evaluation_runs"
    directory = runs / "att-older"
    directory.mkdir(parents=True)
    (directory / "private_instance_results.json").write_text(
        json.dumps({"inst-03": {"feasible": False, "reason": "infeasible"}}), encoding="utf-8")
    mine = runs / "att-mine"
    mine.mkdir()

    assert pool_vectors(mine, ("inst-03",))["inst-03"] == ()


# ------------------------------------------------------------- the aggregate

def test_a_split_score_can_be_the_sum_over_its_instances():
    assert aggregate_scores([0.5, 1.0, 0.25], POOL_METRIC) == pytest.approx(1.75)


def test_the_sum_of_twelve_instance_points_is_the_official_range():
    """Each instance contributes at most one point, so a twelve-instance split
    scores in [0, 12] -- the range the official cross-team score has."""
    assert aggregate_scores([1.0] * 12, POOL_METRIC) == pytest.approx(12.0)
    assert aggregate_scores([0.0] * 12, POOL_METRIC) == 0.0


# --------------------------------------------------- what the pool does to it

def test_a_larger_pool_can_only_lower_a_score():
    """The guard the platform cannot hold, because only this layer knows that a
    pool grows. A recomputed score above the recorded one means the pool was
    computed wrongly, and this is the assertion that says so."""
    at_submit = instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                               pool=(expand_rle(WORSE_WORST),))
    at_final = instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                              pool=(expand_rle(WORSE_WORST), expand_rle(SAME_WORST_THEN_BETTER)))
    assert at_final <= at_submit
    assert (at_submit, at_final) == (1.0, pytest.approx(0.5))
