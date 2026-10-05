from __future__ import annotations

import json
import sys
from pathlib import Path

from rsiplat.evaluators.lm_eval_harness import LmEvalHarnessAdapter


def test_lm_eval_adapter_parses_results_and_projects_metrics(tmp_path: Path):
    script = (
        "import json,sys; "
        "out=sys.argv[1]; "
        "json.dump({'results': {'demo': {'acc,none': 0.75, 'alias': 'demo'}}}, open(out, 'w'))"
    )
    adapter = LmEvalHarnessAdapter(
        evaluator_fingerprint="lm-eval@sha256:" + "a" * 64,
        command=(sys.executable, "-c", script, "{results}"),
    )
    receipt = adapter.score(
        str(tmp_path / "candidate"),
        {"suite": "demo", "split": "test"},
        run_dir=tmp_path / "run",
    )
    assert receipt.metrics == {"demo.acc,none": 0.75}
    assert receipt.evaluator_fingerprint.endswith("a" * 64)
    assert json.loads((tmp_path / "run" / "receipt.json").read_text())[
        "metrics"
    ] == {"demo.acc,none": 0.75}
    projected = adapter.project_feedback(receipt, policy={"metrics": ["demo.acc,none"]})
    assert projected == {"metrics": {"demo.acc,none": 0.75}}


def test_lm_eval_adapter_requires_results_and_pinned_fingerprint(tmp_path: Path):
    adapter = LmEvalHarnessAdapter(
        evaluator_fingerprint="lm-eval@sha256:" + "b" * 64,
        command=(sys.executable, "-c", "pass"),
    )
    try:
        adapter.score("candidate", {"suite": "demo"}, run_dir=tmp_path / "run")
    except RuntimeError as exc:
        assert "results" in str(exc) or "exit" in str(exc)
    else:
        raise AssertionError("missing lm-eval results must fail")
