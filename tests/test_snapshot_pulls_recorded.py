"""A snapshot pull that raises leaves a record and one stderr line, not nothing (audit 二.24, the periodic pull).

``pull_native_trace_snapshot`` swallowed every exception and returned None,
the same None as "nothing to take yet", and a failure to write a validated
snapshot escaped to the streaming thread, which swallowed it too. A pull that
failed every time looked exactly like a session with nothing to take.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from multivac_rsi import trace_retention
from multivac_rsi.runner.trace_evidence import (AgentEvidenceSpec, STREAM_ARCHIVE_REL, STREAM_RECEIPT_REL)
from tests.test_native_trace_evidence import exported

SECRETS = ("known-driver-secret", "scoped-gate-secret")


class Files:
    """A transport whose files are the worker's own, or one whose get raises."""

    def __init__(self, error: Exception | None = None):
        self.error = error

    def get(self, lease, path):
        if self.error is not None:
            raise self.error
        return Path(path)


def _worker(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    work.mkdir()
    archive, _spec = exported(work)
    receipt = json.loads((work / ".rsi/session_evidence_receipt.json").read_text())
    shutil.copyfile(archive, work / STREAM_ARCHIVE_REL)
    (work / STREAM_RECEIPT_REL).write_text(json.dumps(receipt))
    return work


def _pull(compute, work: Path, destination: Path, session_id: str = "one"):
    return trace_retention.pull_native_trace_snapshot(
        compute, "lease-1", workdir=str(work), destination=destination, engine="dsh", session_id=session_id,
        spec=AgentEvidenceSpec(native_trace="optional", trace_content="sanitized"), secrets=SECRETS,
        resolver=lambda ref: ref)


def _pulls(destination: Path) -> dict:
    return json.loads((destination / trace_retention.PULLS_REL).read_text())["native_trace"]


def test_a_pull_that_raises_is_counted_and_said_once(tmp_path, capsys):
    work, destination = _worker(tmp_path), tmp_path / "evidence"
    compute = Files(PermissionError(13, "Permission denied"))
    assert _pull(compute, work, destination) is None
    assert _pull(compute, work, destination) is None
    pulls = _pulls(destination)
    assert pulls["raised"] == 2 and pulls["failed"] == 2 and pulls["error_types"] == {"PermissionError": 2}
    assert pulls["first_failure"]["error_type"] == pulls["last_failure"]["error_type"] == "PermissionError"
    said = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    assert [(line["event"], line["error_type"]) for line in said] == [("failed", "PermissionError")]
    # The next good pull says it recovered, once.
    assert _pull(Files(), work, destination) is not None
    assert [json.loads(line)["event"] for line in capsys.readouterr().err.splitlines()] == ["recovered"]
    assert "recovered_at" in _pulls(destination)


def test_a_validated_snapshot_that_cannot_be_kept_is_counted_and_does_not_escape(tmp_path, capsys, monkeypatch):
    work, destination = _worker(tmp_path), tmp_path / "evidence"

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(trace_retention.shutil, "copyfileobj", full)
    assert _pull(Files(), work, destination) is None
    pulls = _pulls(destination)
    assert pulls["write_failed"] == 1 and pulls["error_types"] == {"OSError": 1}
    assert "write_failed" in capsys.readouterr().err


def test_an_ordinary_pull_is_counted_and_says_nothing(tmp_path, capsys):
    work, destination = _worker(tmp_path), tmp_path / "evidence"
    assert _pull(Files(), work, destination, session_id="another") is None
    assert _pull(Files(), work, destination)["is_prefix_of_session"] is True
    pulls = _pulls(destination)
    assert pulls == {"nothing_usable": 1, "taken": 1}
    assert capsys.readouterr().err == ""


def test_an_unreadable_snapshot_record_is_noted_at_the_session_end(tmp_path):
    destination = tmp_path / "evidence"
    destination.mkdir()
    (destination / trace_retention.SNAPSHOT_REL).write_bytes(b"archive")
    (destination / trace_retention.SNAPSHOT_RECORD_REL).write_text("{torn")
    assert trace_retention.accepted_native_trace_snapshot(destination) is None
    assert _pulls(destination)["record_unreadable"] == 1


def test_the_streaming_thread_counts_a_pull_that_raises(tmp_path, capsys):
    from multivac_rsi import evidence_failures
    from multivac_rsi.agent_cpu import _TraceStreaming

    class Ticks:
        def __init__(self, n):
            self.n = n

        def wait(self, _interval):
            self.n -= 1
            return self.n < 0

    def pull():
        raise ConnectionResetError("channel closed")
    record = tmp_path / trace_retention.PULLS_REL
    stream = _TraceStreaming(pull, 1, name="rsi-trace-stream", record=record)
    stream._stop = Ticks(120)
    stream._run()
    assert stream.failed == 120 and stream.pulled == 0
    entry = json.loads(record.read_text())["rsi-trace-stream"]
    assert entry["failed"] == 120 and entry["error_types"] == {"ConnectionResetError": 120}
    said = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    # The first failure and every SAY_EVERY-th: not one line per failed pull.
    assert [line["failed"] for line in said] == [1, evidence_failures.SAY_EVERY, 2 * evidence_failures.SAY_EVERY]
