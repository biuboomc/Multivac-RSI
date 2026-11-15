from rsiplat.run_result import _kind


def test_a_weights_selection_without_provenance_is_weights(tmp_path):
    # v02gpu-c2-aime26-20261115d: merged Harbor weights were reported as a harness.
    assert _kind(tmp_path, {}, "weights") == "weights"
    assert _kind(tmp_path, {}) == "harness"
    assert _kind(tmp_path, {}, "harness") == "harness"
    provenance = {"artifact_provenance": {"candidate": {"weight_hashes": {"a": "b"}}}}
    assert _kind(tmp_path, provenance, None) == "weights"
