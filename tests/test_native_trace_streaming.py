"""A trace collected only at session end is lost whole when the end goes wrong.

In ac001-val-ai4ai-double-20261107a the L1 engine's native trace was complete
inside the pod at 19:05:13; the session's ssh channel was closed by the remote
host at 02:31:58 after 7h26m, and because the only copy was taken after the
session ended, a fully recorded session produced no trace at all. These tests
cover taking copies while the session runs, and accepting the newest one when
the end-of-session export cannot be made: a snapshot is a complete, validated
archive of a *prefix* of the session, so a dead transport costs the tail.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_cpu import _start_trace_streaming, _TraceStreaming, run_agent_cpu_worker
from multivac_rsi.agent_process import session_report
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.runner.harness import HarnessCapabilities
from multivac_rsi.runner.trace_evidence import (
    STREAM_ARCHIVE_REL, STREAM_RECEIPT_REL, AgentEvidenceSpec, TraceEvidenceError,
    TraceSource, export_native_trace_snapshot, snapshot_writer, validate_native_trace,
)
from multivac_rsi.trace_retention import (
    SNAPSHOT_REL, SNAPSHOT_RECORD_REL, accepted_native_trace_snapshot,
    pull_native_trace_snapshot,
)

SPEC = AgentEvidenceSpec(native_trace="required", stream_interval_s=300)
# Streaming waits one interval before its first pull -- the worker has to have
# written a snapshot before there is one to take -- so a test that waits on a
# real pull configures an interval it can afford to wait for.
PROMPT = AgentEvidenceSpec(native_trace="required", stream_interval_s=1)


def until(predicate, *, seconds=30):
    """True once `predicate` holds; fails the test rather than spinning forever."""
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "waited %gs for a background pull" % seconds
        time.sleep(0.01)
    return True


def harness(root, rows=2):
    """An engine whose native trace grows by one record per call, as JSONL does."""
    file = root / "events.jsonl"
    state = {"rows": rows}

    def sources(session):
        file.write_text("".join(
            json.dumps({"event": "sdk_event", "session_id": "one",
                        "data": {"type": "tool/call", "n": index}}) + "\n"
            for index in range(state["rows"])))
        return (TraceSource(root, file.name, "sdk.jsonl", kind="sdk_events"),)

    return SimpleNamespace(
        capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True),
        trace_sources=sources, grow=lambda count: state.update(rows=count))


def test_a_snapshot_is_a_complete_validated_archive_of_the_session_so_far(tmp_path):
    engine = harness(tmp_path)
    receipt = export_native_trace_snapshot(engine, session_id="one", workdir=tmp_path, spec=SPEC)
    archive = tmp_path / STREAM_ARCHIVE_REL
    verified = validate_native_trace(archive, engine="dsh", session_id="one", max_bytes=SPEC.max_bytes)
    assert verified["native_records"] == 2
    assert verified["archive_sha256"] == receipt["archive_sha256"]
    assert json.loads((tmp_path / STREAM_RECEIPT_REL).read_text()) == receipt
    if os.name == "posix":
        assert archive.stat().st_mode & 0o777 == 0o600
    # Nothing half-written is left where a reader could take it for a snapshot.
    assert not list(tmp_path.joinpath(".rsi").glob("*.partial"))


def test_a_later_snapshot_replaces_the_earlier_one_in_place(tmp_path):
    engine = harness(tmp_path)
    first = export_native_trace_snapshot(engine, session_id="one", workdir=tmp_path, spec=SPEC)
    engine.grow(5)
    second = export_native_trace_snapshot(engine, session_id="one", workdir=tmp_path, spec=SPEC)
    assert second["archive_sha256"] != first["archive_sha256"]
    assert json.loads((tmp_path / STREAM_RECEIPT_REL).read_text())["archive_sha256"] == second["archive_sha256"]
    verified = validate_native_trace(tmp_path / STREAM_ARCHIVE_REL, engine="dsh", session_id="one",
                                     max_bytes=SPEC.max_bytes)
    assert verified["native_records"] == 5


def test_the_archive_is_renamed_into_place_before_its_receipt_is_written(tmp_path, monkeypatch):
    """So a reader never sees a receipt promising an archive that is not there."""
    order = []
    real = os.replace
    monkeypatch.setattr("multivac_rsi.runner.trace_evidence.os.replace",
                        lambda src, dst: (order.append(Path(dst).name), real(src, dst))[1])
    export_native_trace_snapshot(harness(tmp_path), session_id="one", workdir=tmp_path, spec=SPEC)
    assert order == [Path(STREAM_ARCHIVE_REL).name, Path(STREAM_RECEIPT_REL).name]


class Worker:
    """A compute lease that serves whatever is in the worker's working directory."""

    def __init__(self, work):
        self.work, self.gets = work, []

    def get(self, lease, path):
        self.gets.append(Path(path).name)
        resolved = self.work / Path(path).relative_to(self.work)
        if not resolved.is_file():
            raise FileNotFoundError(path)
        return resolved


def pull(worker, destination, *, spec=SPEC, engine="dsh", session_id="one"):
    return pull_native_trace_snapshot(worker, "lease", workdir=str(worker.work),
                                      destination=destination, engine=engine,
                                      session_id=session_id, spec=spec,
                                      resolver=lambda ref: ref)


def test_the_host_pulls_the_snapshot_and_records_it_as_a_prefix(tmp_path):
    work, host = tmp_path / "work", tmp_path / "host"
    work.mkdir()
    export_native_trace_snapshot(harness(work), session_id="one", workdir=work, spec=SPEC)
    record = pull(Worker(work), host)
    assert record["is_prefix_of_session"] is True
    assert record["engine"] == "dsh" and record["session_id"] == "one"
    retained = host / SNAPSHOT_REL
    assert validate_native_trace(retained, engine="dsh", session_id="one",
                                 max_bytes=SPEC.max_bytes)["archive_sha256"] == record["archive_sha256"]
    assert json.loads((host / SNAPSHOT_RECORD_REL).read_text()) == record
    if os.name == "posix":
        assert retained.stat().st_mode & 0o777 == 0o600
        assert host.stat().st_mode & 0o777 == 0o700


def test_a_receipt_older_than_the_archive_beside_it_is_discarded_not_failed(tmp_path):
    """The ordinary race: the worker renames a newer archive in, then its receipt."""
    work, host = tmp_path / "work", tmp_path / "host"
    work.mkdir()
    engine = harness(work)
    stale = export_native_trace_snapshot(engine, session_id="one", workdir=work, spec=SPEC)
    engine.grow(5)
    export_native_trace_snapshot(engine, session_id="one", workdir=work, spec=SPEC)
    (work / STREAM_RECEIPT_REL).write_text(json.dumps(stale))
    assert pull(Worker(work), host) is None
    assert not (host / SNAPSHOT_RECORD_REL).exists()


@pytest.mark.parametrize("engine,session", [("wrong", "one"), ("dsh", "another")])
def test_a_snapshot_from_another_session_or_engine_is_not_taken(tmp_path, engine, session):
    work, host = tmp_path / "work", tmp_path / "host"
    work.mkdir()
    export_native_trace_snapshot(harness(work), session_id="one", workdir=work, spec=SPEC)
    assert pull(Worker(work), host, engine=engine, session_id=session) is None
    assert not (host / SNAPSHOT_RECORD_REL).exists()


def test_a_pull_reports_nothing_rather_than_raising_when_the_worker_is_unreachable(tmp_path):
    work, host = tmp_path / "work", tmp_path / "host"
    work.mkdir()

    class Gone(Worker):
        def get(self, lease, path):
            raise OSError("Connection to the-worker-host closed by remote host")

    assert pull(Gone(work), host) is None
    assert pull(Worker(work), host) is None  # nothing written yet is also not an error


def test_streaming_does_not_ask_for_a_snapshot_the_run_turned_off(tmp_path):
    work, host = tmp_path / "work", tmp_path / "host"
    work.mkdir()
    export_native_trace_snapshot(harness(work), session_id="one", workdir=work, spec=SPEC)
    disabled = AgentEvidenceSpec(native_trace="disabled", stream_interval_s=300)
    assert pull(Worker(work), host, spec=disabled) is None
    assert not host.exists()


def test_accepting_a_snapshot_needs_both_the_archive_and_its_record(tmp_path):
    work, host = tmp_path / "work", tmp_path / "host"
    work.mkdir()
    export_native_trace_snapshot(harness(work), session_id="one", workdir=work, spec=SPEC)
    assert accepted_native_trace_snapshot(host) is None  # nothing pulled
    record = pull(Worker(work), host)
    assert accepted_native_trace_snapshot(host) == record
    (host / SNAPSHOT_REL).unlink()
    assert accepted_native_trace_snapshot(host) is None


@pytest.mark.parametrize("spec", [
    # Both pulls off: the between-turn snapshot and the live chunks (tests/test_live_stream.py).
    AgentEvidenceSpec(native_trace="required", stream_interval_s=0, live_stream_interval_s=0),
    AgentEvidenceSpec(native_trace="disabled", stream_interval_s=300),
])
def test_no_streaming_thread_starts_when_this_run_does_not_stream(spec):
    assert _start_trace_streaming(None, None, workdir="/w", destination=Path("/d"), engine="dsh",
                                  session_id="one", spec=spec, secrets=(), resolver=None) is None
    assert _start_trace_streaming(None, None, workdir="/w", destination=None, engine="dsh",
                                  session_id="one", spec=SPEC, secrets=(), resolver=None) is None


def test_the_streaming_thread_pulls_until_it_is_stopped_and_counts_what_it_took():
    taken = []

    def pull_once():
        taken.append(1)
        if len(taken) == 2:
            raise OSError("one failed pull is not counted and does not stop streaming")
        return {"archive_sha256": "x"} if len(taken) != 3 else None

    streaming = _TraceStreaming(pull_once, interval_s=0).start()
    until(lambda: len(taken) >= 4, seconds=60)
    pulled = streaming.stop()
    assert not streaming._thread.is_alive()
    assert pulled >= 2 and pulled < len(taken)


def test_the_turn_hook_writes_at_most_one_snapshot_per_interval(tmp_path):
    engine = harness(tmp_path)
    now = [1000.0]
    write = snapshot_writer(engine, session_id="one", workdir=tmp_path, spec=SPEC,
                            clock=lambda: now[0])
    assert write(1) is True
    assert write(2) is False and write(3) is False
    now[0] += SPEC.stream_interval_s
    assert write(4) is True


@pytest.mark.parametrize("spec", [
    AgentEvidenceSpec(native_trace="required", stream_interval_s=0),
    AgentEvidenceSpec(native_trace="disabled", stream_interval_s=300),
])
def test_the_turn_hook_writes_nothing_when_this_run_does_not_stream(tmp_path, spec):
    assert snapshot_writer(harness(tmp_path), session_id="one", workdir=tmp_path, spec=spec)(1) is False
    assert not (tmp_path / STREAM_ARCHIVE_REL).exists()


def test_a_session_does_not_fail_because_a_snapshot_could_not_be_written(tmp_path):
    broken = SimpleNamespace(
        capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True),
        trace_sources=lambda session: (_ for _ in ()).throw(OSError("trace file vanished")))
    assert snapshot_writer(broken, session_id="one", workdir=tmp_path, spec=SPEC)(1) is False


@pytest.mark.parametrize("value,ok", [(0, True), (60, True), (-1, False), (True, False), (1.5, False)])
def test_the_stream_interval_is_configured_as_whole_seconds(value, ok):
    mapping = {"native_trace": "required", "stream_interval_s": value}
    if ok:
        assert AgentEvidenceSpec.from_mapping(mapping).stream_interval_s == value
    else:
        with pytest.raises(ValueError):
            AgentEvidenceSpec.from_mapping(mapping)


@pytest.mark.parametrize("pulled", [True, False])
def test_a_channel_lost_at_session_end_keeps_the_pulled_prefix(tmp_path, monkeypatch, pulled):
    """The ac001-val-ai4ai-double-20261107a failure, with and without a snapshot."""
    work, host = tmp_path / "worker", tmp_path / "host"
    work.mkdir()
    if pulled:
        export_native_trace_snapshot(harness(work), session_id="one", workdir=work, spec=SPEC)

    class Compute:
        @contextmanager
        def lease(self, spec, **kwargs):
            yield "owned-worker"

        def exec(self, lease, argv, **kwargs):
            return ExecResult(0, json.dumps({"ok": True, "stop": "agent"}), "", 1)

        def get(self, lease, path):
            name = Path(path).name
            if name.startswith("session_evidence_stream"):
                resolved = work / Path(path).relative_to(work)
                if resolved.is_file():
                    return resolved
                raise FileNotFoundError(path)
            raise OSError("Connection to the-worker-host closed by remote host")

    for name in ("ensure_workspace_git_for_codex_sandbox",
                 "ensure_workspace_agents_for_codex_sandbox", "_pull_worker_live_env"):
        monkeypatch.setattr("multivac_rsi.agent_cpu." + name, lambda *a, **k: None)
    streaming = _start_trace_streaming(Compute(), "lease", workdir=str(work),
                                       destination=host / "native_trace", engine="dsh",
                                       session_id="one", spec=PROMPT, secrets=(),
                                       resolver=lambda ref: ref)
    assert streaming is not None
    if pulled:
        until(lambda: streaming.pulled > 0)
    streaming.stop()

    result = run_agent_cpu_worker(
        Compute(), image="registry.example/agent@sha256:" + "a" * 64, prompt="task",
        harness="dsh", workdir=str(work), host_home=tmp_path / "home",
        evidence_dir=host, native_evidence=SPEC, session_id="one",
        artifacts_resolve=lambda path: path)
    report = session_report(result.stdout, result.exit_code, session_id="one")
    if pulled:
        assert report["ok"] is True and report["stop"] == "agent"
        record = accepted_native_trace_snapshot(host / "native_trace")
        assert record["is_prefix_of_session"] is True
        assert validate_native_trace(host / "native_trace" / SNAPSHOT_REL, engine="dsh",
                                     session_id="one", max_bytes=SPEC.max_bytes)["native_records"] == 2
    else:
        assert report["ok"] is False and report["stop"] == "evidence_capture_error"
        assert report["agent_report"]["ok"] is True
