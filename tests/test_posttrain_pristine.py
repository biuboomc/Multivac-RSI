from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "posttrain_make_pristine.py"


def test_pristine_copy_is_byte_identical_and_receipted(tmp_path: Path) -> None:
    source = tmp_path / "base"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    (source / "model.safetensors").write_bytes(b"fixed-base")
    out = tmp_path / "candidate" / "final_model"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--model-source", str(source), "--out", str(out)],
        check=True,
        text=True,
        capture_output=True,
    )
    receipt = json.loads((out / "posttrain_pristine_receipt.json").read_text())
    assert receipt["artifact_kind"] == "pristine_baseline"
    assert receipt["training_performed"] is False
    assert (out / "model.safetensors").read_bytes() == b"fixed-base"
    assert json.loads(proc.stdout)["weight_fingerprint"] == receipt["weight_fingerprint"]
