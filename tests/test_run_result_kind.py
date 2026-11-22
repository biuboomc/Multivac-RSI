import json
from pathlib import Path

import pytest

from multivac_rsi.run_result import KIND_OF, _kind


def test_a_weights_selection_without_provenance_is_weights(tmp_path):
    # v02gpu-c2-aime26-20261115d: merged Harbor weights were reported as a harness.
    assert _kind(tmp_path, {}, "weights") == "weights"
    assert _kind(tmp_path, {}, "harness") == "harness"
    provenance = {"artifact_provenance": {"candidate": {"weight_hashes": {"a": "b"}}}}
    assert _kind(tmp_path, provenance, None) == "weights"


def test_a_kept_reference_is_a_reference_never_a_harness(tmp_path):
    # v02gpu-c2-aime26-20261117a: the kept pristine model was reported as "harness".
    assert _kind(tmp_path, {}, "reference") == "reference"
    # Weights evidence elsewhere in the run does not make the reference trained.
    provenance = {"artifact_provenance": {"candidate": {"weight_hashes": {"a": "b"}}}}
    assert _kind(tmp_path, provenance, "reference") == "reference"


@pytest.mark.parametrize("attempt_kind, expected", [
    ("weights", "weights"), ("final_model", "weights"),
    ("harness", "harness"), ("agent_harness", "harness"), ("layer_harness", "harness"),
    ("solver_program", "harness"), ("source_patch", "harness"), ("source_solver", "harness"),
    ("code", "harness"), ("prompt", "harness"), ("answers", "harness"), ("checked_plans", "harness"),
    ("reference", "reference"),
])
def test_every_attempt_kind_maps_explicitly(tmp_path, attempt_kind, expected):
    assert KIND_OF[attempt_kind] == expected
    assert _kind(tmp_path, {}, attempt_kind) == expected


@pytest.mark.parametrize("attempt_kind", [None, "", "lora", "Weights", "strategy"])
def test_an_unknown_or_missing_kind_is_unknown_not_harness(tmp_path, attempt_kind):
    assert _kind(tmp_path, {}, attempt_kind) == "unknown"


def test_the_mapping_covers_every_candidate_kind_the_platform_and_plugins_declare():
    """A new candidate kind must be mapped here, not fall through to a default."""
    from multivac_rsi.task_evaluations.layer import CANDIDATE_KIND as LAYER
    from multivac_rsi_evals_harbor.harbor_harness_backend import CANDIDATE_KIND as HARBOR_HARNESS
    from multivac_rsi_evals_solvers.plan_harness_backend import CANDIDATE_KIND as PLAN_HARNESS
    declared = {LAYER, HARBOR_HARNESS, PLAN_HARNESS, "weights", "final_model", "solver_program",
                "source_patch", "source_solver", "code", "answers", "checked_plans"}
    assert declared <= set(KIND_OF)


def test_the_result_names_both_the_family_and_the_attempt_kind_the_gate_used():
    """``candidate_kind: harness`` and ``--kind agent_harness`` are one thing under two names.

    A reader of a fetched result.json could not tell: the gate, the submission
    flag and the evaluation target all say ``agent_harness``, and the result
    said ``harness`` with nothing relating them. The result now carries the
    attempt kind beside its family, and ``KIND_OF`` is the relation.
    """
    from multivac_rsi_evals_harbor.harbor_harness_backend import CANDIDATE_KIND
    assert KIND_OF[CANDIDATE_KIND] == "harness" and CANDIDATE_KIND == "agent_harness"
    for attempt_kind, family in KIND_OF.items():
        assert _kind(Path("."), {}, attempt_kind) == family


def test_a_derived_result_relates_its_candidate_kind_to_the_attempt_kind(tmp_path):
    from multivac_rsi.run_result import derive_result
    run = tmp_path / "run-id"
    (run / "control").mkdir(parents=True)
    (run / "control/monitor_result.json").write_text(json.dumps(
        {"ok": True, "task_finalization": {"selected_attempt_id": "a1"}}))
    (run / "heval").mkdir()
    (run / "heval/candidate_selection.json").write_text(json.dumps(
        {"attempt_id": "a1", "selected": True, "kind": "agent_harness"}))
    result = derive_result(run)
    assert result["candidate_kind"] == "harness"
    assert result["candidate_attempt_kind"] == "agent_harness"
    assert KIND_OF[result["candidate_attempt_kind"]] == result["candidate_kind"]


def test_a_receipt_summary_carries_the_mechanism_that_produced_the_score(tmp_path):
    """A fetched result.json is all some readers have; the arm has to be in it.

    ``v02gpu-c2-aime26h-20261116c`` reported 0.267 against a 0.250 reference
    with no record, anywhere a reader would look, that both numbers came from a
    harness rendered into the task statement.
    """
    from multivac_rsi.run_result import _Paths, _receipt
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"evaluator_fingerprint": "harbor@sha256:ab", "metrics": {"accuracy": 0.267},
                                   "metadata": {"split": "full_30_2026", "delivery": "system_prompt",
                                                "errors_by_type": {"AgentTimeoutError": 11}}}))
    summary = _receipt(receipt, _Paths(tmp_path))
    assert summary["metrics"] == {"accuracy": 0.267} and summary["delivery"] == "system_prompt"
    assert summary["scale"]["split"] == "full_30_2026"
    # An evaluation with one mechanism names none, and the key stays absent.
    plain = tmp_path / "plain" / "receipt.json"
    plain.parent.mkdir()
    plain.write_text(json.dumps({"metrics": {"accuracy": 0.4}, "metadata": {"split": "s"}}))
    assert "delivery" not in _receipt(plain, _Paths(tmp_path))
