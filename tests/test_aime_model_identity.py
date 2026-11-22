import json

import pytest

from multivac_rsi_evals_posttrain.aime_model_identity import require_configured_model

ARCHITECTURE = {"architectures": ["FixtureForCausalLM"], "model_type": "fixture"}


def model(tmp_path):
    root = tmp_path / "final_model"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(ARCHITECTURE))
    (root / "tokenizer_config.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"not-real-weights-fixture")
    return root


def test_fixed_model_has_manifest_and_no_evaluator_code(tmp_path):
    result = require_configured_model(model(tmp_path), ARCHITECTURE)
    assert set(result) == {"config.json", "tokenizer_config.json", "model.safetensors"}
    assert all(len(value) == 64 for value in result.values())


@pytest.mark.parametrize("case", ["custom_model", "custom_tokenizer", "python", "pickle", "escaping_index", "missing_shard",
                                  "other_architecture"])
def test_candidate_cannot_smuggle_executable_or_external_assets(tmp_path, case):
    root = model(tmp_path)
    if case in {"custom_model", "custom_tokenizer"}:
        path = root / ("config.json" if case == "custom_model" else "tokenizer_config.json")
        raw = json.loads(path.read_text())
        raw["auto_map"] = {"AutoModel": "candidate.Custom"}
        path.write_text(json.dumps(raw))
    elif case == "python": (root / "candidate.py").write_text("raise RuntimeError('must never execute')")
    elif case == "pickle": (root / "pytorch_model.bin").write_bytes(b"pickle")
    elif case == "other_architecture":
        (root / "config.json").write_text(json.dumps({"architectures": ["OtherForCausalLM"], "model_type": "other"}))
    else:
        value = "../external.safetensors" if case == "escaping_index" else "missing.safetensors"
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": value}}))
    with pytest.raises(ValueError):
        require_configured_model(root, ARCHITECTURE)
