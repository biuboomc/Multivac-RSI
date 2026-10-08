from __future__ import annotations

import json
import sys
from pathlib import Path

from rsiplat.evaluation_runtime import CommandEvaluationAdapter
from rsiplat.eval_backends import registry_names


def test_command_evaluation_adapter_writes_and_reads_host_receipt(tmp_path: Path):
    script = tmp_path / "emit.py"
    script.write_text(
        "import json,sys; json.dump({'metrics': {'accuracy': 0.75}, 'model_fingerprint': 'm1'}, open(sys.argv[1], 'w'))\n",
        encoding="utf-8",
    )
    adapter = CommandEvaluationAdapter(
        name="fake-evaluator",
        command=(sys.executable, str(script), "{receipt}"),
        evaluator_fingerprint="eval@sha256:test",
    )
    # The command contract requires {receipt}; the candidate and target are
    # still prepared for a real evaluator even though this tiny test ignores them.
    receipt = adapter.score(tmp_path / "candidate", {"id": "target"}, run_dir=tmp_path / "run")
    assert receipt.metrics["accuracy"] == 0.75
    assert receipt.evaluator_fingerprint == "eval@sha256:test"
    assert adapter.project_feedback(receipt, policy={"metrics": ["accuracy"]}) == {
        "adapter": "fake-evaluator", "metrics": {"accuracy": 0.75}
    }


def test_command_backend_is_registered_as_a_runtime_slot():
    assert "command" in registry_names()
