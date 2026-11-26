"""A reference may carry a vector beside its number, and every reader must cope.

A pool score needs the baseline's load vector, so the official source's
``references.json`` maps an instance to ``{"objective": ..., "saturations_rle":
..., "saturations_decimal_places": ...}`` instead of to a bare number. **Five**
places read a reference as a number, and the review of e135873d named one of
them. The other four are not corners:

* ``SolverCheckerEvaluation.freeze`` validates every reference as a number, so
  the official source would be refused before a single instance was scored.
  This is the earliest site and the one that blocks all the others.
* ``instance_score`` converts the reference **before** dispatching on the score
  mode, so every non-pool mode hits it -- including ``objective``, which the
  official configuration's two ``also`` entries use. That is the main path.
* ``instance_rows`` discloses ``record_value`` on every per-task row whenever
  the score is not ``objective``, which a pool score is not.
* ``finalize_source`` refuses references that are not numbers, so the new
  source could not be finalized or pinned at all.

Four of the five run in one real evaluation, which
``tests/test_solver_checker_evaluation.py`` covers end to end
(``test_a_reference_that_carries_a_vector_freezes_scores_and_reports``). The
cases here pin the unwrapping and its refusals on their own.

Both shapes stay readable. Every other configured task's frozen source carries
plain numbers, and re-freezing them to add a key nothing there reads would
change their checksums and so their evaluator fingerprints.
"""
import json

import pytest

from multivac_rsi_evals_solvers.solver_checker_backend import (
    SolverCheckerError, instance_rows, instance_score, reference_objective)


#: The official shape: the number, and the vector a pool score compares.
WITH_VECTOR = {"objective": 100.0, "saturations_rle": [[1.0, 2]], "saturations_decimal_places": 6}

GAP_METRIC = {"id": "gap", "score": "relative_gap", "objective": "minimize",
              "infeasible_score": 10.0}
#: What the official configuration reports beside the primary.
OBJECTIVE_METRIC = {"id": "worst_instance_mlu", "score": "objective", "objective": "minimize",
                    "infeasible_score": 1000.0}


def test_the_number_comes_out_of_either_shape():
    assert reference_objective(100.0) == 100.0
    assert reference_objective(100) == 100.0
    assert reference_objective(WITH_VECTOR) == 100.0


@pytest.mark.parametrize('broken', [
    {"saturations_rle": [[1.0, 2]]},            # a vector and no number
    {"objective": "100"},                       # a string where the number goes
    {"objective": float("nan")},
    {"objective": True},                        # a bool is not a measurement
    "100.0",
    None,
])
def test_a_reference_that_carries_no_usable_number_is_refused(broken):
    """Refused, and as this plugin's own error: before this, a mapping reached
    ``float()`` and came back as a TypeError from inside a scoring call, which
    reads as the candidate's failure rather than the source's."""
    with pytest.raises(SolverCheckerError):
        reference_objective(broken)


def test_an_objective_score_takes_a_reference_that_carries_a_vector():
    """The official ``also`` entries use this mode and are handed the primary's
    references. This is where a dict reference used to raise TypeError."""
    assert instance_score({"feasible": True, "objective": 0.74}, WITH_VECTOR,
                          OBJECTIVE_METRIC) == 0.74


def test_a_gap_score_reads_the_number_out_of_a_mapping_reference():
    assert instance_score({"feasible": True, "objective": 105.0}, WITH_VECTOR,
                          GAP_METRIC) == pytest.approx(0.05)


@pytest.mark.parametrize('metric', [GAP_METRIC, OBJECTIVE_METRIC])
def test_a_plain_number_reference_still_scores_exactly_as_before(metric):
    """The shape every other frozen source carries."""
    plain = instance_score({"feasible": True, "objective": 105.0}, 100.0, metric)
    mapped = instance_score({"feasible": True, "objective": 105.0}, WITH_VECTOR, metric)
    assert plain == mapped


def test_a_per_task_row_discloses_the_record_from_a_mapping_reference():
    """``record_value`` is on every per-task row for a score that claims one,
    and a pool score does. Twelve instances with per-task feedback is what the
    official run is configured for, so this path is not optional."""
    protocol = {"metric": GAP_METRIC, "references": {"i1": WITH_VECTOR}}
    rows = instance_rows(protocol, {"i1": {"feasible": True, "objective": 105.0}}, {}, ["i1"])

    assert rows["i1"]["record_value"] == 100.0
    assert rows["i1"]["measured_value"] == 105.0


def test_finalizing_a_source_accepts_references_that_carry_vectors(tmp_path):
    """Otherwise the official source does not finalize, so it cannot be pinned."""
    from multivac_rsi_evals_solvers.solver_checker import finalize_source

    (tmp_path / "instances").mkdir()
    (tmp_path / "checker").mkdir()
    (tmp_path / "checker" / "score.py").write_text("# scorer\n", encoding="utf-8")
    (tmp_path / "splits.json").write_text(json.dumps({"test": ["i1"], "dev": []}), encoding="utf-8")
    (tmp_path / "references.json").write_text(json.dumps({"i1": WITH_VECTOR}), encoding="utf-8")

    finalize_source(tmp_path)
    written = json.loads((tmp_path / "references.json").read_text(encoding="utf-8"))
    assert written["i1"]["saturations_rle"] == [[1.0, 2]]


def test_finalizing_still_refuses_a_reference_with_no_usable_number(tmp_path):
    """The check is kept, not loosened: it now accepts a second shape rather
    than accepting anything."""
    from multivac_rsi_evals_solvers.solver_checker import finalize_source

    (tmp_path / "instances").mkdir()
    (tmp_path / "checker").mkdir()
    (tmp_path / "splits.json").write_text(json.dumps({"test": ["i1"], "dev": []}), encoding="utf-8")
    (tmp_path / "references.json").write_text(
        json.dumps({"i1": {"saturations_rle": [[1.0, 2]]}}), encoding="utf-8")

    with pytest.raises(ValueError):
        finalize_source(tmp_path)
