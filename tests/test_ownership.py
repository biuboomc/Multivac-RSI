from __future__ import annotations

import json
from pathlib import Path

from rsiplat.ownership import audit_agent_owned_run


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    else:
        path.write_text("marker\n", encoding="utf-8")


def test_agent_owned_gate_requires_all_evidence(tmp_path: Path):
    _write(tmp_path / "harness_trajectory.jsonl", {"event": "turn"})
    _write(tmp_path / "gate_audit.jsonl", {"op": "eval.submit_attempt", "requester": "agent"})
    _write(tmp_path / "monitor_trajectory.jsonl", {"event": "evidence", "evidence_ok": True})
    _write(tmp_path / "evaluator_receipt.json", {"metrics": {"accuracy": 0.5}})
    verdict = audit_agent_owned_run(tmp_path)
    assert verdict.agent_owned is True


def test_host_orchestrated_run_is_not_agent_owned(tmp_path: Path):
    _write(tmp_path / "harness_trajectory.jsonl", {"event": "turn"})
    verdict = audit_agent_owned_run(tmp_path, configured_ownership="host_orchestrated")
    assert verdict.agent_owned is False
    assert any("configured ownership" in issue for issue in verdict.issues)
