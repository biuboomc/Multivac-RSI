from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.ownership import audit_agent_owned_run


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    else:
        path.write_text("marker\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_agent_owned_gate_requires_all_evidence(tmp_path: Path):
    _write_rows(tmp_path / "harness_trajectory.jsonl", [
        {"event": "turn", "session_id": "s1", "turn": 1},
        {"event": "turn", "session_id": "s1", "turn": 2},
    ])
    _write_rows(tmp_path / "gate_audit.jsonl", [
        {"op": "lease.exec", "requester": "agent", "has_argv": True, "changed_surface": "dataset"},
        {"op": "eval.submit_attempt", "requester": "agent", "path": "candidate-1"},
        {"op": "eval.last_result", "requester": "agent"},
        {"op": "eval.submit_attempt", "requester": "agent", "path": "candidate-2"},
    ])
    _write_rows(tmp_path / "monitor_trajectory.jsonl", [
        {"event": "evidence", "evidence_ok": True},
    ])
    (tmp_path / "evaluator_receipt.json").write_text(
        json.dumps({"metrics": {"accuracy": 0.5}, "evaluator_fingerprint": "eval@sha256:x"}),
        encoding="utf-8",
    )
    verdict = audit_agent_owned_run(tmp_path)
    assert verdict.agent_owned is True
    assert verdict.multi_turn_session is True
    assert verdict.feedback_driven is True


def test_host_orchestrated_run_is_not_agent_owned(tmp_path: Path):
    _write_rows(tmp_path / "harness_trajectory.jsonl", [
        {"event": "turn", "turn": 1},
        {"event": "turn", "turn": 2},
    ])
    verdict = audit_agent_owned_run(tmp_path, configured_ownership="host_orchestrated")
    assert verdict.agent_owned is False
    assert any("configured ownership" in issue for issue in verdict.issues)


def test_tool_messages_do_not_prove_multiple_turns(tmp_path):
    _write_rows(tmp_path / "harness_trajectory.jsonl", [
        {"event": "tool_call", "turn": 1}, {"event": "tool_result", "turn": 1},
    ])
    assert audit_agent_owned_run(tmp_path).multi_turn_session is False


def test_two_unrelated_sessions_do_not_prove_continuation(tmp_path):
    _write_rows(tmp_path / "harness_trajectory.jsonl", [
        {"event": "turn", "turn": 1, "session_id": "s1"},
        {"event": "turn", "turn": 2, "session_id": "s2"},
    ])
    assert audit_agent_owned_run(tmp_path).multi_turn_session is False


def test_ordinary_exec_does_not_prove_candidate_modification(tmp_path):
    _write_rows(tmp_path / "gate_audit.jsonl", [
        {"op": "lease.exec", "requester": "agent", "has_argv": True, "ok": True},
    ])
    assert audit_agent_owned_run(tmp_path).candidate_workspace_change is False


def test_monitor_events_cannot_repair_missing_agent_feedback(tmp_path):
    _write_rows(tmp_path / "gate_audit.jsonl", [
        {"op": "eval.submit_attempt", "requester": "agent", "ok": True},
    ])
    _write_rows(tmp_path / "monitor_trajectory.jsonl", [
        {"event": "last_result", "ok": True}, {"event": "submit", "ok": True},
    ])
    assert audit_agent_owned_run(tmp_path).feedback_driven is False


def test_failed_feedback_and_host_submit_cannot_prove_agent_loop(tmp_path):
    _write_rows(tmp_path / "gate_audit.jsonl", [
        {"op": "eval.submit_attempt", "requester": "agent", "ok": True},
        {"op": "eval.last_result", "requester": "agent", "ok": False},
        {"op": "eval.submit_attempt", "requester": "host", "ok": True},
    ])
    assert audit_agent_owned_run(tmp_path).feedback_driven is False


def test_empty_receipt_is_missing_evaluator_evidence(tmp_path):
    (tmp_path / "evaluator_receipt.json").write_text("{}", encoding="utf-8")
    assert audit_agent_owned_run(tmp_path).evaluator_receipt is False
