"""C2: a per-turn checkpoint snapshot is written, pulled, and accepted when the end is lost."""
from contextlib import contextmanager
import json
import time
from pathlib import Path

from multivac_rsi.agent_cpu import run_agent_cpu_worker
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.runner.native_checkpoint import (STREAM_ARCHIVE_REL, STREAM_RECEIPT_REL, checkpoint_snapshot_writer,
                                              validate_native_checkpoint)
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
from multivac_rsi.trace_retention import (CHECKPOINT_SNAPSHOT_REL, accept_native_checkpoint_snapshot,
                                     pull_native_checkpoint_snapshot)
from test_native_checkpoint import fixture

SPEC = AgentEvidenceSpec(native_trace="disabled", native_checkpoint="required", max_bytes=65536, stream_interval_s=1)


class Files:
    def get(self, lease, path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return Path(path)


def test_writer_snapshots_whole_turns_at_most_once_per_interval(tmp_path, monkeypatch):
    harness, _ = fixture(tmp_path, monkeypatch)
    now = [100.0]
    write = checkpoint_snapshot_writer(harness, session_id="one", workdir=tmp_path, spec=SPEC, clock=lambda: now[0])
    assert write(1) is True
    receipt = json.loads((tmp_path / STREAM_RECEIPT_REL).read_text())
    assert receipt == validate_native_checkpoint(tmp_path / STREAM_ARCHIVE_REL, session_id="one", max_bytes=65536)
    assert write(2) is False
    now[0] += 1.5
    assert write(3) is True


def test_writer_never_raises_and_skips_an_unfinished_turn(tmp_path, monkeypatch):
    harness, _ = fixture(tmp_path, monkeypatch, "running")
    write = checkpoint_snapshot_writer(harness, session_id="one", workdir=tmp_path, spec=SPEC)
    assert write(1) is False
    assert not (tmp_path / STREAM_ARCHIVE_REL).exists()


def test_a_pulled_snapshot_becomes_the_retained_checkpoint_when_the_end_is_lost(tmp_path, monkeypatch):
    work = tmp_path / "worker"
    work.mkdir()
    harness, _ = fixture(work, monkeypatch)
    checkpoint_snapshot_writer(harness, session_id="one", workdir=work, spec=SPEC)(1)
    host = tmp_path / "host" / "native_checkpoint"
    record = pull_native_checkpoint_snapshot(Files(), "lease", workdir=str(work), destination=host, engine="dsh",
                                             session_id="one", spec=SPEC, resolver=lambda p: p)
    assert record["is_prefix_of_session"] is True and (host / CHECKPOINT_SNAPSHOT_REL).is_file()
    (host / "retention_receipt.json").write_text(json.dumps({"retained": False, "error_type": "FileNotFoundError"}))
    accepted = accept_native_checkpoint_snapshot(host, session_id="one", spec=SPEC)
    assert accepted["retained"] is True and accepted["source"] == "stream_snapshot"
    assert accepted["end_of_session_error"] == "FileNotFoundError"
    verified = validate_native_checkpoint(host / "native_checkpoint.tar.gz", session_id="one", max_bytes=65536)
    assert all(accepted[key] == verified[key] for key in ("archive_sha256", "session_sha256", "minimum_seq"))
    assert json.loads((host / "retention_receipt.json").read_text()) == accepted
    # Never over an end-of-session checkpoint that was retained.
    assert accept_native_checkpoint_snapshot(host, session_id="one", spec=SPEC) is None


def test_a_session_whose_end_was_lost_keeps_its_streamed_checkpoint(tmp_path, monkeypatch):
    work = tmp_path / "worker"
    work.mkdir()
    harness, _ = fixture(work, monkeypatch)
    checkpoint_snapshot_writer(harness, session_id="one", workdir=work, spec=SPEC)(1)

    class Compute(Files):
        @contextmanager
        def lease(self, spec, **kwargs):
            yield "worker"

        def exec(self, *args, **kwargs):
            time.sleep(2.5)  # long enough for the Host to pull the snapshot once
            return ExecResult(255, "", "Connection to gateway closed by remote host.", 2.5)

    for name in ("ensure_workspace_git_for_codex_sandbox", "ensure_workspace_agents_for_codex_sandbox",
                 "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *args, **kwargs: None)
    result = run_agent_cpu_worker(Compute(), image="registry.example/agent@sha256:" + "a" * 64, prompt="task",
                                  harness="dsh", workdir=str(work), host_home=tmp_path / "other", session_id="one",
                                  evidence_dir=tmp_path / "host", native_evidence=SPEC,
                                  artifacts_resolve=lambda path: path)
    assert "checkpoint_capture_error" not in result.stdout
    receipt = json.loads((tmp_path / "host/native_checkpoint/retention_receipt.json").read_text())
    assert receipt["retained"] is True and receipt["is_prefix_of_session"] is True
