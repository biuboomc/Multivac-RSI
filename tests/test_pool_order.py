"""Under a pool score, what orders attempts, what ``improved`` means, and the held-out arms.

The at-submit score is the share of the pool a solution strictly beats
(test_pool_rank_score), so the baseline -- ranked against its own vector --
records 0 and a candidate that beats it anywhere records more. That was the
point of the change: under the rules' ``max(0, R - nb)`` scored at submit, the
baseline sat at the ceiling and so did every candidate nothing beat
(smoke tasr26offsmoke-20261128i: 60, 60, 60).

The price is comparability: each attempt is scored against a different pool,
so an identical later attempt records *less*, and a better later one can too.
So nothing orders attempts by their recorded numbers here:

* ``EvalBroker.best_scored_attempt`` is the plugin's designation over the pool
  as it is now (``designate_by_pool_rank``: the rules' points over every
  attempt, then best_known, worst MLU, the earlier attempt);
* ``improved`` is "at its own completion this attempt became the designation,
  ahead of the baseline too", recorded once;
* the final protocol's arms, measured one after the other, are rescored against
  each other only, so the held-out comparison does not depend on which arm ran
  first.

A broker with no ranker bound -- every evaluation that does not rank against a
pool -- reads its recorded numbers exactly as before.
"""
import functools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.task_setups.configured import (plugin_ranks_against_pool,
                                                refuse_a_numeric_target_on_a_pool_score)
from multivac_rsi_evals_solvers.solver_checker_backend import (
    designate_by_pool_rank, expand_rle, instance_score, primary_ceiling, rescore_arms_symmetrically)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_CONFIG = ROOT / "examples/run_configs/roadef2026_segment_routing_official_configured.json"
#: The official configuration's own metric, as written -- not a stand-in.
METRIC = dict(json.loads(OFFICIAL_CONFIG.read_text(encoding="utf-8"))
              ["task_setup"]["options"]["evaluation"]["options"]["metric"])

BASE = [[0.99, 2]]          # the baseline on every instance
BETTER = [[0.70, 2]]        # strictly better than the baseline
BEST = [[0.60, 2]]          # strictly better than BETTER
WORSE = [[1.05, 2]]         # strictly worse than the baseline
INSTANCES = ["a", "b", "c", "d"]


def _vector(rle):
    return {"feasible": True, "objective": rle[0][0], "saturations_rle": rle,
            "saturations_decimal_places": METRIC["decimal_places"]}


def _write(root, attempt_id, per_instance):
    """One evaluation's Host-private detail, as the backend writes it, against BASE."""
    directory = root / attempt_id
    directory.mkdir(parents=True)
    detail = {name: {**_vector(rle), "reference": {"objective": BASE[0][0], "saturations_rle": BASE,
                                                  "saturations_decimal_places": METRIC["decimal_places"]}}
              for name, rle in per_instance.items()}
    (directory / "private_instance_results.json").write_text(json.dumps(detail), encoding="utf-8")
    return directory


def _at_submit(per_instance, earlier=()):
    """A split's at-submit score: the baseline's vector plus earlier attempts as the pool."""
    total = 0.0
    for name, rle in per_instance.items():
        pool = (expand_rle(BASE), *(expand_rle(other[name]) for other in earlier))
        total += instance_score(_vector(rle), BASE[0][0], METRIC, pool=pool)
    return total


# ---------------------------------------------------- the baseline is the floor

def test_the_official_metric_scores_the_baseline_at_zero_and_a_better_candidate_above_it():
    baseline = _at_submit({name: BASE for name in INSTANCES})
    candidate = _at_submit({"a": BETTER, "b": BETTER, "c": BASE, "d": BASE})
    assert baseline == 0.0
    assert candidate == 2.0 > baseline
    assert primary_ceiling(METRIC, len(INSTANCES)) == 4.0 > baseline


# ------------------------------------------------------- the broker's order

def _broker(root, scored):
    """The broker's pool methods over ``scored`` [(attempt_id, recorded score)], ranker bound."""
    ranker = lambda pool, baseline_contends=False: designate_by_pool_rank(  # noqa: E731
        pool, METRIC, baseline_contends=baseline_contends)
    ns = SimpleNamespace(pool_ranker=ranker)
    ns.scored_attempts = lambda: tuple({"attempt_id": aid, "score": score,
                                        "evaluation_run_dir": str(root / aid)} for aid, score in scored)
    ns._evaluation_run_dir = lambda aid: root / aid
    ns._pool_designation = functools.partial(EvalBroker._pool_designation, ns)
    return ns


def test_a_first_attempt_better_than_the_baseline_is_improved(tmp_path):
    _write(tmp_path, "attempt-1", {"a": BETTER, "b": BETTER, "c": BASE, "d": BASE})
    improved, told = EvalBroker._pool_improved(_broker(tmp_path, []), "attempt-1", 2.0)
    assert improved is True
    assert told == {
        "pool_size": 1,
        "designated_attempt_id": "attempt-1",
        "designated_current_score": 2.0,
        "candidate_current_score": 2.0,
        "score_gap_to_designated": 0.0,
        "candidate_rank": 1,
        "vs_designated_wins": 2,
        "vs_designated_ties": 2,
        "vs_designated_losses": 0,
        "vs_reference_win_rate": 0.5,
    }


def test_a_first_attempt_that_only_ties_the_baseline_is_not_improved(tmp_path):
    _write(tmp_path, "attempt-1", {name: BASE for name in INSTANCES})
    improved, told = EvalBroker._pool_improved(_broker(tmp_path, []), "attempt-1", 0.0)
    assert improved is False
    assert told["designated_attempt_id"] == "attempt-1"   # the best attempt there is, still told


def test_a_first_attempt_worse_than_the_baseline_somewhere_and_better_nowhere_is_not_improved(tmp_path):
    _write(tmp_path, "attempt-1", {"a": WORSE, "b": BASE, "c": BASE, "d": BASE})
    assert EvalBroker._pool_improved(_broker(tmp_path, []), "attempt-1", 0.0)[0] is False


def test_an_identical_later_attempt_records_less_and_the_order_ignores_that(tmp_path):
    """The case that makes recorded numbers unusable as an order."""
    first = {"a": BETTER, "b": BETTER, "c": BASE, "d": BASE}
    _write(tmp_path, "attempt-1", first)
    _write(tmp_path, "attempt-2", first)
    recorded_1, recorded_2 = _at_submit(first), _at_submit(first, earlier=(first,))
    assert recorded_2 < recorded_1                      # 1.0 < 2.0: the premise
    broker = _broker(tmp_path, [("attempt-1", recorded_1)])
    assert EvalBroker._pool_improved(broker, "attempt-2", recorded_2)[0] is False
    both = _broker(tmp_path, [("attempt-1", recorded_1), ("attempt-2", recorded_2)])
    assert both._pool_designation(both.scored_attempts())["attempt_id"] == "attempt-1"


def test_a_better_later_attempt_that_records_less_is_still_the_best_and_improved(tmp_path):
    first = {"a": BETTER, "b": BETTER, "c": BASE, "d": BASE}
    second = {"a": BEST, "b": BETTER, "c": BASE, "d": BASE}   # ahead of attempt-1 on a, tied elsewhere
    _write(tmp_path, "attempt-1", first)
    _write(tmp_path, "attempt-2", second)
    recorded_1, recorded_2 = _at_submit(first), _at_submit(second, earlier=(first,))
    assert recorded_2 < recorded_1                      # 1.5 < 2.0: the pool grew, the premise
    broker = _broker(tmp_path, [("attempt-1", recorded_1)])
    improved, told = EvalBroker._pool_improved(broker, "attempt-2", recorded_2)
    assert improved is True and told == {
        "pool_size": 2,
        "designated_attempt_id": "attempt-2",
        "designated_current_score": 1.5,
        "candidate_current_score": 1.5,
        "score_gap_to_designated": 0.0,
        "candidate_rank": 1,
        "vs_designated_wins": 1,
        "vs_designated_ties": 3,
        "vs_designated_losses": 0,
        "vs_reference_win_rate": 0.5,
    }
    both = _broker(tmp_path, [("attempt-1", recorded_1), ("attempt-2", recorded_2)])
    assert both._pool_designation(both.scored_attempts())["attempt_id"] == "attempt-2"


def test_no_ranker_bound_means_the_recorded_numbers_as_before(tmp_path):
    ns = _broker(tmp_path, [("attempt-1", 2.0)])
    ns.pool_ranker = None
    assert EvalBroker._pool_designation(ns, ns.scored_attempts()) is None


def test_a_ranker_that_fails_is_recorded_not_raised(tmp_path):
    ns = _broker(tmp_path, [("attempt-1", 2.0)])            # no detail file: the designation refuses
    improved, told = EvalBroker._pool_improved(ns, "attempt-2", 1.0)
    assert improved is None and "pool_rank_error" in told


# ---------------------------------------------------------- held-out, order-free

def test_the_final_arms_are_ranked_against_each_other_whichever_ran_first(tmp_path):
    selected = _write(tmp_path / "x", "selected", {"a": BETTER, "b": BETTER, "c": BETTER, "d": WORSE})
    baseline = _write(tmp_path / "x", "baseline", {name: BASE for name in INSTANCES})
    scores = rescore_arms_symmetrically({"selected": selected, "baseline-solver": baseline}, METRIC)
    assert scores == {"selected": 3.0, "baseline-solver": 1.0}
    assert scores["selected"] > scores["baseline-solver"]
    again = rescore_arms_symmetrically({"baseline-solver": baseline, "selected": selected}, METRIC)
    assert again == scores


def test_an_arm_with_no_solution_on_an_instance_is_beaten_there(tmp_path):
    selected = _write(tmp_path, "selected", {"a": BETTER, "b": BASE})
    baseline = _write(tmp_path, "baseline", {"a": BASE, "b": BASE})
    detail = json.loads((baseline / "private_instance_results.json").read_text())
    detail["b"] = {"feasible": False, "reason": "infeasible", "reference": detail["b"]["reference"]}
    (baseline / "private_instance_results.json").write_text(json.dumps(detail))
    assert rescore_arms_symmetrically({"selected": selected, "baseline": baseline}, METRIC) == {
        "selected": 2.0, "baseline": 0.0}


# ------------------------------------------------------------- the score stop

class _Pool:
    def ranks_against_pool(self):
        return True


@pytest.mark.parametrize("stop", [{"mode": "score", "threshold": 3.0, "min_attempts": 1}])
def test_a_numeric_score_target_on_a_pool_score_is_refused(stop):
    with pytest.raises(ValueError, match="pool-relative"):
        refuse_a_numeric_target_on_a_pool_score(_Pool(), {"stop": stop})


@pytest.mark.parametrize("stop", [{"mode": "score", "threshold": "none", "min_attempts": 1},
                                  {"mode": "attempts", "min_attempts": 2, "max_attempts": 2},
                                  {"mode": "wall_time", "wall_s": 60, "min_attempts": 1}])
def test_no_target_and_caps_stay_allowed_on_a_pool_score(stop):
    refuse_a_numeric_target_on_a_pool_score(_Pool(), {"iteration_stop": stop})


def test_a_numeric_target_on_any_other_score_is_untouched():
    plain = SimpleNamespace()
    assert plugin_ranks_against_pool(plain) is False
    refuse_a_numeric_target_on_a_pool_score(plain, {"stop": {"mode": "score", "threshold": 0.3}})


# ------------------------------------------------------ the reference's ceiling

def test_a_reference_at_the_ceiling_is_reported_and_one_below_it_is_not(tmp_path):
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
    directory = _write(tmp_path, "ref", {name: BASE for name in INSTANCES})
    checker = SimpleNamespace(metric=METRIC)
    checker.primary_ceiling = functools.partial(SolverCheckerEvaluation.primary_ceiling, checker)
    said = SolverCheckerEvaluation.reference_at_ceiling(checker, {METRIC["id"]: 4.0}, directory)
    assert said and "no candidate can score above the reference" in said
    assert SolverCheckerEvaluation.reference_at_ceiling(checker, {METRIC["id"]: 0.0}, directory) is None


def test_best_scored_is_the_designation_when_a_ranker_is_bound(tmp_path):
    first = {"a": BETTER, "b": BETTER, "c": BASE, "d": BASE}
    second = {"a": BEST, "b": BETTER, "c": BASE, "d": BASE}
    _write(tmp_path, "attempt-1", first)
    _write(tmp_path, "attempt-2", second)
    ns = _broker(tmp_path, [("attempt-1", 2.0), ("attempt-2", 1.5)])
    ns._public_goals = lambda: [{"id": METRIC["id"], "direction": "maximize"}]
    ns._history, ns.evaluation_target, ns.final_protocol = [object(), object()], {"split": "setB"}, False
    best = EvalBroker.best_scored_attempt(ns)
    assert (best["attempt_id"], best["score"], best["rule"], best["pool_size"]) == ("attempt-2", 1.5, "pool_rank", 3)
    ns.pool_ranker = None                       # the same records, no ranker: the recorded maximum
    plain = EvalBroker.best_scored_attempt(ns)
    assert plain["attempt_id"] == "attempt-1" and "rule" not in plain


def test_the_final_protocol_rescores_its_arms_and_keeps_the_in_order_figure(tmp_path):
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
    baseline = _write(tmp_path, "fin-1", {name: BASE for name in INSTANCES})
    selected = _write(tmp_path, "fin-2", {"a": BETTER, "b": BETTER, "c": BETTER, "d": WORSE})
    checker = SimpleNamespace(metric=METRIC)
    checker.final_arm_scores = functools.partial(SolverCheckerEvaluation.final_arm_scores, checker)
    checker.ranks_against_pool = lambda: True
    setup = SimpleNamespace(_plugin=checker, plugin=checker)
    setup._ranks_against_pool = lambda: True
    # In order: the baseline ran first against itself alone (0), the selected second.
    # The final session keeps each measurement under its label and never lists a
    # reference arm among its scored attempts, so the answers' receipt_dir is read.
    rounds = {"baseline-solver": [{METRIC["id"]: 0.0}], "selected": [{METRIC["id"]: 3.0}]}
    record = ConfiguredTaskSetup._rescore_final_arms(
        setup, None, {1: {"baseline-solver": str(baseline), "selected": str(selected)}}, rounds)
    assert record["repeats"] == [{"repeat": 1, "scores": {"baseline-solver": 1.0, "selected": 3.0}}]
    assert rounds["baseline-solver"][0] == {METRIC["id"]: 1.0, METRIC["id"] + "_in_order": 0.0}
    assert rounds["selected"][0] == {METRIC["id"]: 3.0, METRIC["id"] + "_in_order": 3.0}


def test_two_arms_that_share_one_receipt_are_rescored_alike(tmp_path):
    """A label not measured again (``same_candidate_as``) answers with the earlier label's
    receipt directory, so two arms of a repeat can read one directory: the rescore still
    runs, and neither arm beats the other on any instance."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
    baseline = _write(tmp_path, "fin-1", {name: BASE for name in INSTANCES})
    harness = _write(tmp_path, "fin-2", {"a": BETTER, "b": BETTER, "c": BETTER, "d": WORSE})
    checker = SimpleNamespace(metric=METRIC)
    checker.final_arm_scores = functools.partial(SolverCheckerEvaluation.final_arm_scores, checker)
    setup = SimpleNamespace(_plugin=checker, plugin=checker, _ranks_against_pool=lambda: True)
    rounds = {"baseline-solver": [{METRIC["id"]: 0.0}],
              "generation_harness": [{METRIC["id"]: 3.0}],
              "selected": [{METRIC["id"]: 3.0}]}
    record = ConfiguredTaskSetup._rescore_final_arms(setup, None, {1: {
        "baseline-solver": str(baseline), "generation_harness": str(harness), "selected": str(harness)}}, rounds)
    assert "skipped" not in record
    scores = record["repeats"][0]["scores"]
    assert scores["selected"] == scores["generation_harness"]
    assert scores["selected"] > scores["baseline-solver"]


def _two_repeats(tmp_path):
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
    dirs = {aid: _write(tmp_path, aid, rows) for aid, rows in (
        ("fin-1", {name: BASE for name in INSTANCES}),
        ("fin-2", {"a": BETTER, "b": BETTER, "c": BETTER, "d": WORSE}),
        ("fin-3", {name: BASE for name in INSTANCES}))}
    checker = SimpleNamespace(metric=METRIC)
    checker.final_arm_scores = functools.partial(SolverCheckerEvaluation.final_arm_scores, checker)
    setup = SimpleNamespace(_plugin=checker, plugin=checker, _ranks_against_pool=lambda: True)
    rounds = {"baseline-solver": [{METRIC["id"]: 0.0}, {METRIC["id"]: 0.0}],
              "selected": [{METRIC["id"]: 3.0}, {METRIC["id"]: 3.0}]}
    return ConfiguredTaskSetup, setup, dirs, rounds


def test_a_repeat_that_cannot_be_rescored_leaves_every_row_as_measured(tmp_path):
    """Two passes: repeat 2's selected arm has no directory, so repeat 1 is not rewritten either."""
    import copy
    cls, setup, dirs, rounds = _two_repeats(tmp_path)
    before = copy.deepcopy(rounds)
    record = cls._rescore_final_arms(setup, None, {
        1: {"baseline-solver": str(dirs["fin-1"]), "selected": str(dirs["fin-2"])},
        2: {"baseline-solver": str(dirs["fin-3"]), "selected": str(dirs["fin-3"].parent / "fin-4")}}, rounds)
    assert "repeat 2" in record["skipped"] and record["metrics_are"].startswith("in-order")
    assert rounds == before


def test_an_arm_whose_detail_cannot_be_read_falls_back_to_the_measured_figures(tmp_path):
    import copy
    cls, setup, dirs, rounds = _two_repeats(tmp_path)
    (dirs["fin-2"] / "private_instance_results.json").unlink()
    before = copy.deepcopy(rounds)
    record = cls._rescore_final_arms(setup, None, {
        1: {"baseline-solver": str(dirs["fin-1"]), "selected": str(dirs["fin-2"])}}, rounds)
    assert "SolverCheckerError" in record["skipped"]
    assert rounds == before


def test_a_numeric_target_the_package_declares_is_refused_too():
    """Not only an override: the stop the run will actually hold the Agent to."""
    from multivac_rsi.task_setups.configured import _effective_stop
    package = SimpleNamespace(task_spec=SimpleNamespace(extra={
        "iteration_stop": {"mode": "score", "threshold": 3.0, "min_attempts": 1}}))
    with pytest.raises(ValueError, match="pool-relative"):
        refuse_a_numeric_target_on_a_pool_score(_Pool(), _effective_stop(package, {}))
    # An override replaces it, as prepare_package does.
    refuse_a_numeric_target_on_a_pool_score(_Pool(), _effective_stop(package, {
        "stop": {"mode": "attempts", "min_attempts": 1, "max_attempts": 2}}))
