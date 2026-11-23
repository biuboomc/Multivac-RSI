"""The one rule every best-effort evidence write follows when it fails (audit 二.24)."""
from __future__ import annotations

import json

from multivac_rsi import evidence_failures as ef


def _said(capsys):
    return [json.loads(line) for line in capsys.readouterr().err.splitlines()]


def test_first_failure_type_change_every_nth_and_recovery_are_said_and_nothing_else(tmp_path, capsys):
    record = tmp_path / "failures.json"
    for _ in range(ef.SAY_EVERY + 1):
        ef.note(record, "audit", "failed", OSError(28, "No space left on device"), count=False)
    ef.note(record, "audit", "failed", PermissionError(13, "Permission denied"), count=False)
    ef.note(record, "audit", "written", count=False)
    ef.note(record, "audit", "written", count=False)
    said = _said(capsys)
    assert [(line["event"], line.get("error_type"), line["failed"]) for line in said] == [
        ("failed", "OSError", 1), ("failed", "OSError", ef.SAY_EVERY),
        ("failed", "PermissionError", ef.SAY_EVERY + 2), ("recovered", None, ef.SAY_EVERY + 2)]
    entry = json.loads(record.read_text())["audit"]
    assert entry["failed"] == ef.SAY_EVERY + 2
    assert entry["first_failure"]["error_type"] == "OSError"
    assert entry["last_failure"]["error_type"] == "PermissionError"
    assert "No space left" in entry["first_failure"]["message"]
    assert "recovered_at" in entry and "written" not in entry
    assert ef.failures(record, "audit") == ef.SAY_EVERY + 2


def test_a_record_that_cannot_be_written_still_leaves_the_line_and_never_raises(tmp_path, capsys):
    blocked = tmp_path / "a-file"
    blocked.write_text("")
    record = blocked / "failures.json"  # its parent is a file
    ef.note(record, "journal", "failed", OSError(5, "Input/output error"), count=False)
    assert _said(capsys)[0]["event"] == "failed"
    assert ef.failures(record, "journal") == 1


def test_a_failure_message_is_redacted(tmp_path):
    record = tmp_path / "failures.json"
    ef.note(record, "audit", "failed", OSError("upstream said Authorization: Bearer Zq7mR2xW9kLp4NvB8cTy3HdF6gJs"),
            count=False)
    assert "Zq7mR2xW9kLp4NvB8cTy3HdF6gJs" not in record.read_text()


def test_successes_alone_write_nothing(tmp_path):
    record = tmp_path / "failures.json"
    for _ in range(3):
        ef.note(record, "audit", "written", count=False)
    assert not record.exists()
