"""The gate's audit line and its trajectory-journal event: a failed write is noted, not dropped (audit 二.24 b)."""
from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.agent_gate import AgentGateServer
from multivac_rsi.host import Host
from conftest import make_task

FAILURES = "gate_evidence_failures.json"


class BrokenJournal:
    def append(self, event, **fields):
        raise OSError(28, "No space left on device")


def _gate(fake_backend, tmp_path: Path, audit: Path) -> AgentGateServer:
    host = Host.create(make_task(strict=False), fake_backend, tmp_path / "r")
    return AgentGateServer(host.gateway, tmp_path / "agent.gate.sock", audit_path=audit)


def _call(gate):
    gate._audit({"op": "lease.exec", "id": "lease-1", "role": "train", "argv": ["python", "x.py"]},
                {"ok": True, "result": {"exit_code": 0, "timed_out": False}})


def test_an_audit_line_that_cannot_be_written_is_counted_and_said(fake_backend, tmp_path, capsys):
    audit = tmp_path / "gate" / "gate_audit.jsonl"
    audit.mkdir(parents=True)  # a directory where the file should be: every append fails
    gate = _gate(fake_backend, tmp_path, audit)
    _call(gate)
    _call(gate)
    entry = json.loads((audit.parent / FAILURES).read_text())["gate_audit"]
    assert entry["failed"] == 2
    assert entry["first_failure"]["error_type"] == "IsADirectoryError"
    said = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    assert [(line["evidence_write"], line["event"]) for line in said] == [("gate_audit", "failed")]


def test_a_journal_event_that_cannot_be_written_is_counted_and_said(fake_backend, tmp_path, capsys):
    audit = tmp_path / "gate" / "gate_audit.jsonl"
    gate = _gate(fake_backend, tmp_path, audit)
    gate.set_trajectory(BrokenJournal())
    _call(gate)
    entry = json.loads((audit.parent / FAILURES).read_text())["trajectory_journal"]
    assert entry["failed"] == 1 and entry["last_failure"]["error_type"] == "OSError"
    assert audit.read_text().count("\n") == 1  # the audit line itself was written
    assert "trajectory_journal" in capsys.readouterr().err


def test_writes_that_succeed_leave_no_failure_record(fake_backend, tmp_path):
    audit = tmp_path / "gate" / "gate_audit.jsonl"
    gate = _gate(fake_backend, tmp_path, audit)
    _call(gate)
    assert not (audit.parent / FAILURES).exists()
