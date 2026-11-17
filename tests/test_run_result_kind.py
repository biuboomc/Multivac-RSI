import pytest

from rsiplat.run_result import KIND_OF, _kind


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
    from rsiplat.task_evaluations.layer import CANDIDATE_KIND as LAYER
    from rsiplat_evals_harbor.harbor_harness_backend import CANDIDATE_KIND as HARBOR_HARNESS
    from rsiplat_evals_solvers.plan_harness_backend import CANDIDATE_KIND as PLAN_HARNESS
    declared = {LAYER, HARBOR_HARNESS, PLAN_HARNESS, "weights", "final_model", "solver_program",
                "source_patch", "source_solver", "code", "answers", "checked_plans"}
    assert declared <= set(KIND_OF)
