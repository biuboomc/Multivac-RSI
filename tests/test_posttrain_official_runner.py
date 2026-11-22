from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi_evals_posttrain.posttrain_official_runner import OfficialAimeRunner, OfficialAimeRunnerError


def test_runner_requires_official_evaluator_and_weights(tmp_path: Path) -> None:
    model = tmp_path / "final_model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    with pytest.raises(OfficialAimeRunnerError, match="evaluate.py missing"):
        OfficialAimeRunner(tmp_path / "missing", tmp_path / "out")(model, None)


def test_runner_maps_official_accuracy(tmp_path: Path) -> None:
    root = tmp_path / "eval"
    script = root / "src/eval/tasks/aime2025"
    script.mkdir(parents=True)
    (script / "evaluate.py").write_text(
        "import json,sys; p=sys.argv[sys.argv.index('--json-output-file')+1]; json.dump({'accuracy': 0.4},open(p,'w'))\n"
    )
    model = tmp_path / "final_model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    result = OfficialAimeRunner(root, tmp_path / "out", python_executable="python")(model, None)
    assert result == {"_default": {"aime2025_accuracy": 0.4}}
