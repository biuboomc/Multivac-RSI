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
* The at-submit score is the **share of the pool this solution strictly
  beats** -- the form decided on 2026-11-26. It was the rules' ``max(0, R - nb)``
  for a while, and that form is flat at the top when scored at submit: the
  baseline ranked against its own vector got R, and so did every candidate
  nothing beat, however much better (smoke tasr26offsmoke-20261128i: 60 for
  the baseline and for candidates strictly better on 9 of 12 instances). The
  rules' form stays where every attempt is in the pool: the designation
  (test_official_designation). A tie beats nobody, so resubmitting one
  solution records less each time; the order between attempts is the
  designation's, not the recorded numbers' (test_pool_order).
* ``R`` is still **declared** and required: the designation reads it.
* An instance with no usable solution scores **zero** -- the official rule, and
  the same verdict ``instance_outcome`` reports, because both read one
  predicate.
* The pool is **the attempts already written beside this one**, and a detail
  file that does not parse yet is an attempt that has not completed, which the
  official rule excludes anyway.
* A **better** member entering the pool lowers a score and a **worse** one does
  not change it. There is no invariant relating a recomputed score to the one
  recorded at submit time: an earlier claim that a larger pool can only lower a
  score was false, and was "verified" only by running the one direction that
  confirmed it.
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
               "infeasible_score": 0.0, "aggregate": "sum", "decimal_places": 6, "points_cap": 30}

#: R as the rules' own example sets it: small enough that ``max(0, R - nb)``
#: binds, which is the case a pool-sized R can never produce.
SMALL_CAP = {**POOL_METRIC, "points_cap": 2}

#: One instance's load vector in the run-length form the checker emits at six
#: decimal places: 3 links at 0.737021, then one at 0.5, then two at 0.25.
MINE = [[0.737021, 3], [0.5, 1], [0.25, 2]]
#: The same worst link, and worse further down -- ordered only by the vector.
SAME_WORST_THEN_WORSE = [[0.737021, 3], [0.6, 1], [0.25, 2]]
#: The same worst link, and better further down.
SAME_WORST_THEN_BETTER = [[0.737021, 3], [0.4, 1], [0.25, 2]]
#: A worse worst link, decided on the first element alone.
WORSE_WORST = [[0.741388, 3], [0.1, 1], [0.1, 2]]


def _solution(rle, places=6, **extra):
    """A checked solution, carrying the precision its vector was produced at.

    The rules name the option (``--max-decimal-places 6``), so the precision is
    part of what the checker returned and travels with the vector; a vector of
    unknown precision is not comparable at the rule's precision.
    """
    out = {"feasible": True, "objective": rle[0][0], "saturations_rle": rle, **extra}
    if places is not None:
        out["saturations_decimal_places"] = places
    return out


# ------------------------------------------------------------- the comparison

def test_the_vector_decides_beyond_its_first_element():
    """Two solutions whose worst link is identical are still ordered.

    This is the whole reason the vector is the unit: ``objective`` compares
    only ``saturations[0]``, and on the five tight T-ASR instances that first
    element is pinned at the baseline's value, so every candidate reads as a
    tie there.
    """
    pool = (expand_rle(SAME_WORST_THEN_WORSE), expand_rle(SAME_WORST_THEN_BETTER))
    # One of the two is strictly worse, decided past the first element.
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=pool) == 0.5


def test_a_tie_beats_nobody():
    """The baseline, scored against its own vector, records 0: the floor, so a
    candidate that beats it anywhere records more. Under the rules' form a tie
    cost nothing and the baseline sat at the ceiling instead."""
    pool = (expand_rle(MINE), expand_rle(MINE), expand_rle(MINE))
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=pool) == 0.0


def test_the_score_is_the_share_of_the_pool_strictly_beaten():
    worse, better = expand_rle(SAME_WORST_THEN_WORSE), expand_rle(SAME_WORST_THEN_BETTER)
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=(worse,)) == 1.0
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=(worse, better)) == 0.5
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                          pool=(worse, worse, better)) == pytest.approx(2 / 3)
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=(better,)) == 0.0


def test_the_score_does_not_depend_on_R():
    """R scales the designation's points; the at-submit share has no R in it."""
    pool = (expand_rle(SAME_WORST_THEN_WORSE), expand_rle(SAME_WORST_THEN_BETTER))
    assert (instance_score(_solution(MINE), 0.737021, SMALL_CAP, pool=pool)
            == instance_score(_solution(MINE), 0.737021, POOL_METRIC, pool=pool) == 0.5)


def test_the_cap_is_declared_and_has_no_default():
    """A default would set the scale of every score the run reports."""
    without = {k: v for k, v in POOL_METRIC.items() if k != "points_cap"}
    with pytest.raises(SolverCheckerError):
        instance_score(_solution(MINE), 0.737021, without, pool=(expand_rle(WORSE_WORST),))


def test_a_pool_score_with_no_pool_is_refused_rather_than_scored_full_marks():
    """With R declared, an empty pool means nb = 0, which is full marks.

    So a pool that failed to load would score every attempt at the maximum and
    the selection between them would be meaningless -- a silent failure, where
    the refusal is loud. The baseline is always meant to be a member.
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
    detail = {instance: {"feasible": True, "objective": rle[0][0], "saturations_rle": rle,
                         "saturations_decimal_places": 6}}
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

    found = pool_vectors(mine, ("inst-03",), metric=POOL_METRIC)
    assert found["inst-03"] == (expand_rle(WORSE_WORST), expand_rle(SAME_WORST_THEN_WORSE))


def test_the_attempt_being_scored_is_not_its_own_pool_member(tmp_path):
    runs = tmp_path / "evaluation_runs"
    mine = _attempt(runs, "att-mine", "inst-03", MINE)
    _attempt(runs, "att-older", "inst-03", WORSE_WORST)

    assert pool_vectors(mine, ("inst-03",), metric=POOL_METRIC)["inst-03"] == (expand_rle(WORSE_WORST),)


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

    assert pool_vectors(mine, ("inst-03",), metric=POOL_METRIC)["inst-03"] == (expand_rle(WORSE_WORST),)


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

    assert pool_vectors(mine, ("inst-03",), metric=POOL_METRIC)["inst-03"] == ()


# ------------------------------------------------------------- the aggregate

def test_a_split_score_can_be_the_sum_over_its_instances():
    assert aggregate_scores([30.0, 29.0, 0.0], POOL_METRIC) == pytest.approx(59.0)


def test_the_sum_of_twelve_instances_spans_zero_to_twelve():
    """Each instance contributes at most 1 (every member beaten), so a
    twelve-instance split scores in [0, 12]."""
    assert aggregate_scores([1.0] * 12, POOL_METRIC) == pytest.approx(12.0)
    assert aggregate_scores([0.0] * 12, POOL_METRIC) == 0.0


def test_an_aggregate_that_would_read_backwards_is_refused():
    """``max`` reports the worst instance only where lower is better. Under a
    maximised score it is the best instance, under a name that reads as the
    worst -- documented in AGGREGATES, and a comment is not a guard."""
    with pytest.raises(SolverCheckerError):
        aggregate_scores([1.0, 2.0], {**POOL_METRIC, "aggregate": "max"})


# --------------------------------------------------- what the pool does to it

def test_a_better_member_entering_the_pool_lowers_a_score():
    at_submit = instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                               pool=(expand_rle(WORSE_WORST),))
    at_final = instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                              pool=(expand_rle(WORSE_WORST), expand_rle(SAME_WORST_THEN_BETTER)))
    assert (at_submit, at_final) == (1.0, 0.5)


def test_a_worse_member_entering_the_pool_raises_a_score():
    """So no invariant relates a score recorded in one pool to one in another,
    in either direction -- which is why the order between attempts is the
    designation's, recomputed over one pool (test_pool_order), and never the
    difference of two recorded numbers."""
    at_submit = instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                               pool=(expand_rle(SAME_WORST_THEN_BETTER),))
    at_final = instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                              pool=(expand_rle(SAME_WORST_THEN_BETTER), expand_rle(WORSE_WORST)))
    assert (at_submit, at_final) == (0.0, 0.5)


# -------------------------------------------- the precision the rule reads at

def test_a_vector_of_unknown_precision_is_refused():
    """The rules name ``--max-decimal-places 6``, and this project measured that
    the six-place values cannot be recovered from the twelve-place output: among
    47,784 entries there are values close to the truncation and not equal to it,
    in both directions. So an undeclared precision is refused rather than
    assumed -- an exact comparison over more places than the rule reads awards a
    win where the rule sees a tie."""
    with pytest.raises(SolverCheckerError):
        instance_score(_solution(MINE, places=None), 0.737021, POOL_METRIC,
                       pool=(expand_rle(WORSE_WORST),))


def test_a_vector_at_the_wrong_precision_is_refused_not_rounded():
    """Rounding twelve places to six here would be exactly the derivation that
    was measured not to work."""
    with pytest.raises(SolverCheckerError):
        instance_score(_solution(MINE, places=12), 0.737021, POOL_METRIC,
                       pool=(expand_rle(WORSE_WORST),))


#: What ``MINE`` expands to: 3 + 1 + 2.
MINE_LENGTH = 6


def test_a_vector_that_declares_its_length_is_scored_when_it_matches():
    """The control arm. Without it the three refusals below would also pass
    against a check that refused every declared length."""
    assert instance_score(_solution(MINE, saturations_length=MINE_LENGTH), 0.737021, POOL_METRIC,
                          pool=(expand_rle(WORSE_WORST),)) == 1.0


def test_a_vector_with_no_declared_length_is_scored_as_before():
    """Sources whose checker does not report one keep working: the field is
    read when present, not required."""
    assert instance_score(_solution(MINE), 0.737021, POOL_METRIC,
                          pool=(expand_rle(WORSE_WORST),)) == 1.0


@pytest.mark.parametrize('declared', [MINE_LENGTH - 1, MINE_LENGTH + 1])
def test_a_vector_that_disagrees_with_its_declared_length_is_refused(declared):
    """A truncated encoding expands cleanly and then wins or loses a
    lexicographic comparison on the wrong key, which nothing downstream can
    tell from a genuine result. The declared length is the only place it can
    be caught, and only if it is compared against."""
    with pytest.raises(SolverCheckerError):
        instance_score(_solution(MINE, saturations_length=declared), 0.737021, POOL_METRIC,
                       pool=(expand_rle(WORSE_WORST),))


@pytest.mark.parametrize('declared', [-1, 6.0, True, "6"])
def test_a_declared_length_that_is_not_a_count_is_refused(declared):
    """Including ``True``, which equals 1 in a comparison and would silently
    accept any single-entry vector."""
    with pytest.raises(SolverCheckerError):
        instance_score(_solution(MINE, saturations_length=declared), 0.737021, POOL_METRIC,
                       pool=(expand_rle(WORSE_WORST),))


def test_the_metric_must_say_which_precision_it_reads():
    without = {k: v for k, v in POOL_METRIC.items() if k != "decimal_places"}
    with pytest.raises(SolverCheckerError):
        instance_score(_solution(MINE), 0.737021, without, pool=(expand_rle(WORSE_WORST),))
