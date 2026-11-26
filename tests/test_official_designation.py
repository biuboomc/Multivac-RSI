"""Choosing the attempt a finished run designates, by recomputing over the final pool.

C1 gave the platform a hook (``designate_final_attempt``) and C2/C2b gave the
plugin the score. Nothing connected them, so a run would still have designated
the attempt with the best *recorded* number -- the thing this whole line of
work exists to stop. This is the connection.

Why a recompute is not optional here: an attempt's points are
``max(0, R - nb)`` over the pool, and ``nb`` grows as later attempts complete.
So the number recorded when an attempt was submitted is stale by the end, and
every attempt's number is stale by a different amount. Ranking the recorded
numbers ranks them on inconsistent pools.

What is verified:

* The recompute uses the **final** pool for every attempt, so two attempts are
  compared on the same basis.
* The pool each attempt is ranked against excludes itself and includes the
  baseline, which every attempt's own detail file carries.
* The official tie-break -- the number of instances where nobody did strictly
  better -- decides a tie in points, and it is the rules' own rule.
* The two keys below it are **ours**, not the rules', and the receipt says so.
* Both counts travel onto the receipt, with the pool size, and no claim about
  the direction between a recorded score and a recomputed one.
"""
import json

import pytest

from multivac_rsi_evals_solvers.solver_checker_backend import (
    SolverCheckerError, designate_by_pool_rank)


POOL_METRIC = {"id": "official_points", "score": "lexicographic_pool", "objective": "maximize",
               "infeasible_score": 0.0, "aggregate": "sum", "decimal_places": 6, "points_cap": 30}

#: Three load vectors on one instance, best first.
BEST = [[0.70, 2]]
MID = [[0.80, 2]]
WORST = [[0.90, 2]]
#: The baseline, worse than all three, as a T-ASR baseline is on a loose instance.
BASE = [[0.99, 2]]
#: Worse than the baseline, which a tight instance's attempts can be.
OVER_BASE = [[1.05, 2]]
WAY_OVER_BASE = [[1.10, 2]]


def _attempt(root, attempt_id, per_instance, reference=BASE):
    """One attempt's Host-private detail file, as the backend writes it.

    ``reference`` is the reference *this attempt was scored against*. The
    default is the vector form ``references --detail`` pins. ``None`` gives the
    bare-number form carried before this score existed, which records the same
    reference without its vector -- less detail, not a different opponent.
    """
    directory = root / "evaluation_runs" / attempt_id
    directory.mkdir(parents=True)
    detail = {}
    for name, rle in per_instance.items():
        entry = ({"reference": BASE[0][0]} if reference is None else
                 {"reference": {"objective": reference[0][0], "saturations_rle": reference,
                                "saturations_decimal_places": 6}})
        if rle is None:
            entry.update({"feasible": False, "reason": "infeasible"})
        else:
            entry.update({"feasible": True, "objective": rle[0][0], "saturations_rle": rle,
                          "saturations_decimal_places": 6})
        detail[name] = entry
    (directory / "private_instance_results.json").write_text(json.dumps(detail), encoding="utf-8")
    return {"attempt_id": attempt_id, "score": 0.0, "evaluation_run_dir": str(directory)}


def test_two_attempts_scored_against_different_references_cannot_be_designated(tmp_path):
    """Until now this was decided by read order: the first reference won and the
    rest were dropped without a word, at the one point in the run that picks the
    answer. The helper has always had a ``reference=`` parameter; nothing passed
    it, which is why the disagreement had no test."""
    pool = [_attempt(tmp_path / "split", "att-base", {"inst-01": BEST}),
            _attempt(tmp_path / "split", "att-other", {"inst-01": MID}, reference=OVER_BASE)]

    with pytest.raises(SolverCheckerError, match="different references for inst-01"):
        designate_by_pool_rank(pool, POOL_METRIC)

    # The control arm: the same two attempts, the same two solutions, one
    # reference. So the refusal above is the reference and not the pair.
    agreed = [_attempt(tmp_path / "agreed", "att-base", {"inst-01": BEST}),
              _attempt(tmp_path / "agreed", "att-other", {"inst-01": MID})]
    assert designate_by_pool_rank(agreed, POOL_METRIC)["attempt_id"] == "att-base"


def test_a_reference_recorded_without_its_vector_is_not_a_disagreement(tmp_path):
    """A deliberately narrow refusal, pinned so the narrowness is a decision and
    not an oversight. A bare-number reference is the same reference with its
    vector not recorded -- what the references command writes without
    ``--detail``. It leaves the baseline no vector to be a pool member with, and
    that is all it does; it does not make the attempt incomparable."""
    pool = [_attempt(tmp_path / "mixed", "att-base", {"inst-01": BEST}),
            _attempt(tmp_path / "mixed", "att-other", {"inst-01": MID}, reference=None)]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["attempt_id"] == "att-base"


def test_the_recompute_ranks_every_attempt_against_the_same_final_pool(tmp_path):
    """And the winner is the one with the best vectors, not the best recorded number.

    The recorded ``score`` on every pool entry here is identical, so nothing in
    what the gate wrote could separate them: only the recompute can.
    """
    pool = [_attempt(tmp_path, "att-mid", {"inst-01": MID}),
            _attempt(tmp_path, "att-best", {"inst-01": BEST}),
            _attempt(tmp_path, "att-worst", {"inst-01": WORST})]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["attempt_id"] == "att-best"


def test_an_attempt_is_not_ranked_against_itself_and_the_baseline_is_a_member(tmp_path):
    """One instance, one attempt: its only opponent is the baseline, which its
    own detail file carries. Beating it means nb = 0, so full marks."""
    pool = [_attempt(tmp_path, "att-only", {"inst-01": BEST})]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["attempt_id"] == "att-only"
    assert chosen["official_points_final"] == 30.0
    assert chosen["pool_at_final"] == 2  # itself excluded, the baseline counted


def test_the_points_are_the_official_formula_over_the_final_pool(tmp_path):
    """Two instances, so the sum is visible: the middle attempt is beaten by one
    member on each, 2 x max(0, 30 - 1)."""
    pool = [_attempt(tmp_path, "att-best", {"inst-01": BEST, "inst-02": BEST}),
            _attempt(tmp_path, "att-mid", {"inst-01": MID, "inst-02": MID})]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["attempt_id"] == "att-best"
    assert chosen["official_points_final"] == 60.0
    assert chosen["points_final_by_attempt"]["att-mid"] == 58.0


def test_an_instance_an_attempt_could_not_solve_scores_nothing_for_it(tmp_path):
    """``p_ij = 0`` if the solution is infeasible or missing -- and the attempt
    still counts as a member its rivals are better than, because an infeasible
    solution is never strictly better than anyone's."""
    pool = [_attempt(tmp_path, "att-half", {"inst-01": BEST, "inst-02": None}),
            _attempt(tmp_path, "att-both", {"inst-01": MID, "inst-02": MID})]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    # att-half: 30 on inst-01 (nobody better), 0 on inst-02 = 30.
    # att-both: 29 on inst-01 (att-half better), 30 on inst-02 = 59.
    assert chosen["attempt_id"] == "att-both"
    assert chosen["points_final_by_attempt"] == {"att-half": 30.0, "att-both": 59.0}


# ------------------------------------------------------------- the tie-breaks

def test_a_tie_in_points_is_broken_by_the_number_of_best_known_solutions(tmp_path):
    """The rules' own tie-break: the team where ``|{j : nb_ij = 0}|`` is largest.

    The two attempts here score the same total by different routes, which is
    the only case where this key does anything. With 2 attempts and the
    baseline there are 3 participants, so nb runs 0..2 on each instance:

    * ``att-peak``  nb = (0, 2), so 30 + 28 = 58, unbeaten on one instance
    * ``att-spread`` nb = (1, 1), so 29 + 29 = 58, unbeaten on none

    Symmetric data would tie on this key too and fall through to ours, which
    would test nothing about the official one -- so inst-02 is arranged with
    the baseline ahead of both attempts, which a tight instance does produce.
    """
    pool = [_attempt(tmp_path, "att-peak", {"inst-01": BEST, "inst-02": WAY_OVER_BASE}),
            _attempt(tmp_path, "att-spread", {"inst-01": MID, "inst-02": OVER_BASE})]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["points_final_by_attempt"] == {"att-peak": 58.0, "att-spread": 58.0}
    assert chosen["best_known_final"] == 1
    assert chosen["tie_break_used"] == "best_known_instances"
    assert chosen["attempt_id"] == "att-peak"


def test_the_keys_below_the_official_one_are_named_as_ours(tmp_path):
    """A receipt that does not separate the rules' tie-break from ours invites a
    reader to cite ours as official."""
    pool = [_attempt(tmp_path, "att-a", {"inst-01": BEST}),
            _attempt(tmp_path, "att-b", {"inst-01": BEST})]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["tie_break_order"] == ["best_known_instances (rules 2.5.1)",
                                         "worst_instance_mlu (ours)",
                                         "earlier attempt (ours)"]
    assert chosen["tie_break_used"] in {"worst_instance_mlu", "earlier_attempt"}


def test_two_identical_attempts_resolve_to_the_earlier_one(tmp_path):
    """Identical vectors tie on points and on best-known, and ``worst_instance_mlu``
    is equal too, so the last key decides. It has to be deterministic: the same
    pool must designate the same attempt twice."""
    pool = [_attempt(tmp_path, "att-first", {"inst-01": BEST}),
            _attempt(tmp_path, "att-second", {"inst-01": BEST})]

    first = designate_by_pool_rank(pool, POOL_METRIC)
    second = designate_by_pool_rank(pool, POOL_METRIC)
    assert first["attempt_id"] == "att-first" == second["attempt_id"]
    assert first["tie_break_used"] == "earlier_attempt"


# ------------------------------------------------------------- what it reports

def test_both_counts_and_the_pool_size_travel_onto_the_receipt(tmp_path):
    """``nb`` is the rules' count and ``beats`` is not; reporting only one of
    them leaves a reader unable to tell a tie from a win."""
    pool = [_attempt(tmp_path, "att-best", {"inst-01": BEST}),
            _attempt(tmp_path, "att-mid", {"inst-01": MID})]

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["nb_final_by_instance"] == {"inst-01": 0}
    assert chosen["beats_final_by_instance"] == {"inst-01": 2}
    # Participants, the rules' ``n``: two attempts and the baseline. Not "the
    # opponents of the chosen one" -- that number would differ per attempt and
    # could not label a pool the receipt reports once.
    assert chosen["pool_at_final"] == 3
    assert chosen["points_cap"] == 30


def test_it_claims_no_direction_between_a_recorded_score_and_a_recomputed_one(tmp_path):
    """The recorded number is on the pool entry and the recomputed one is here.
    An earlier version of this design asserted the recomputed score could never
    exceed the recorded one; that was false. So the receipt carries both and
    says what changed, and nothing asserts an order."""
    pool = [_attempt(tmp_path, "att-a", {"inst-01": BEST})]
    pool[0]["score"] = 0.123

    chosen = designate_by_pool_rank(pool, POOL_METRIC)
    assert chosen["score_at_submit_by_attempt"] == {"att-a": 0.123}
    assert "why_different" in chosen
    assert not any("monoton" in str(key).lower() for key in chosen)


# --------------------------------------------------------------- the refusals

def test_a_pool_entry_without_a_readable_detail_file_is_refused(tmp_path):
    """Not skipped. Skipping would quietly rank the remaining attempts against a
    smaller pool and designate one of them as if nothing were missing -- and
    this runs once, at the end, where there is no later chance to notice."""
    pool = [_attempt(tmp_path, "att-a", {"inst-01": BEST}),
            {"attempt_id": "att-gone", "score": 0.0,
             "evaluation_run_dir": str(tmp_path / "evaluation_runs" / "att-gone")}]

    with pytest.raises(SolverCheckerError):
        designate_by_pool_rank(pool, POOL_METRIC)


def test_a_pool_entry_with_no_location_is_refused(tmp_path):
    with pytest.raises(SolverCheckerError):
        designate_by_pool_rank([{"attempt_id": "att-a", "score": 0.0}], POOL_METRIC)


def test_an_empty_pool_designates_nothing(tmp_path):
    """Returning None lets the platform fall back and record that it did,
    rather than this inventing a candidate out of no attempts."""
    assert designate_by_pool_rank([], POOL_METRIC) is None
