"""What a turn in progress sends to the Host, and the four things that must hold while it does.

A. dsh's events file ends byte for byte as the old end-of-turn writer left it (runner.dsh_live_events).
B. The chunks are untrusted on the Host: names, links, sha256, limits (multivac_rsi.live_pull).
C. Redaction is one function for the export and the chunks (runner.trace_evidence.redact_records).
D. An old worker with a new Host, and a new worker with an old Host, both carry on.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import activity, live_pull
from multivac_rsi.activity import block_canary, block_inputs
from multivac_rsi.live_pull import LivePull
from multivac_rsi.redaction import SiteAddresses
from multivac_rsi.runner import dsh_live_events, live_stream
from multivac_rsi.runner.dsh_live_events import TurnEvents, new_counts
from multivac_rsi.runner.harness import HarnessCapabilities
from multivac_rsi.runner.live_stream import LiveStream
from multivac_rsi.runner.trace_evidence import (CONFIG_ENV, LIVE_STREAM_ENV, AgentEvidenceSpec, TraceEvidenceError,
                                                TraceSource, export_native_trace)

SESSION = "live-one"
EVENTS_REL = ".rsi/harness_trajectory.jsonl"
SPEC = AgentEvidenceSpec(native_trace="required")


# ---------------------------------------------------------------- shared
def dsh_record(kind: str, n: int, **data) -> dict:
    return {"type": kind, "seq": n, "time": 1_790_000_000_000 + n * 1000, "data": data}


def call(n: int, call_id: str, name: str, arguments: dict) -> dict:
    return dsh_record("tool/call", n, callId=call_id, name=name, arguments=arguments)


def result(n: int, call_id: str, text: str) -> dict:
    return dsh_record("tool/result", n, message={"source": {"callId": call_id},
                                                 "content": [{"type": "text", "text": text}]})


def said(n: int, text: str) -> dict:
    return dsh_record("assistant/message", n, message={"id": "m%d" % n, "source": {"model": "m"},
                                                       "content": [{"type": "text", "text": text}]})


def old_writer(path: Path, header: str, session_id, events, api_key) -> None:
    """The glue's writer before dsh_live_events, copied as it was (runner/engines.py at 4be1a1c3)."""
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(header)
        for event in events:
            row = json.dumps({"event": "sdk_event", "session_id": session_id, "data": event}, ensure_ascii=False)
            if api_key:
                row = row.replace(api_key, "[REDACTED]")
            stream.write(row + "\n")


class Note:
    def __init__(self, event, session=SESSION, method="session.event"):
        self.method, self.payload = method, {"sessionId": session, "event": event}


HEADER = json.dumps({"event": "run_turn", "requester": "agent", "session_id": SESSION, "engine": "dsh"}) + "\n"
KEY = "madeUpDriver" + "Key0042"
EVENTS = [call(1, "c1", "bash", {"command": "ls"}), result(2, "c1", "a b"),
          said(3, "done; the key was " + KEY), dsh_record("turn/end", 4)]


# ------------------------------------------------- A. the events file
def live_turn(path: Path, events, *, deliver=None, counts=None):
    counts = counts if counts is not None else new_counts()
    turn = TurnEvents(path, header=HEADER, session_id=SESSION, api_key=KEY, counts=counts)
    for note in (deliver if deliver is not None else [Note(event) for event in events]):
        turn.on_notification(note)
    turn.finish(events)
    return counts


def test_the_new_writer_leaves_the_bytes_the_old_one_did(tmp_path):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old_writer(old, HEADER, SESSION, EVENTS, KEY)
    counts = live_turn(new, EVENTS)
    assert new.read_bytes() == old.read_bytes()
    assert counts == {"turns_rewritten": 0, "callback_errors": 0}
    assert KEY not in new.read_text()


@pytest.mark.parametrize("k", [0, 2, 3])
def test_a_callback_that_fails_at_one_event_still_leaves_the_old_bytes(tmp_path, monkeypatch, k):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old_writer(old, HEADER, SESSION, EVENTS, KEY)
    writes = []
    real = TurnEvents._write

    def failing(self, text):
        writes.append(text)
        if len(writes) == k + 2:  # the header is the first write
            raise OSError("disk went away for one line")
        real(self, text)

    monkeypatch.setattr(TurnEvents, "_write", failing)
    counts = live_turn(new, EVENTS)
    assert new.read_bytes() == old.read_bytes()
    assert counts == {"turns_rewritten": 1, "callback_errors": 1}


def test_a_notification_delivered_twice_is_rewritten_away(tmp_path):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old_writer(old, HEADER, SESSION, EVENTS, KEY)
    deliver = [Note(event) for event in EVENTS]
    deliver.insert(2, deliver[1])
    counts = live_turn(new, EVENTS, deliver=deliver)
    assert new.read_bytes() == old.read_bytes() and counts["turns_rewritten"] == 1


def test_notifications_the_sdk_does_not_collect_are_not_written(tmp_path):
    """The SDK keeps only session.event notifications of this session whose event is a mapping."""
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old_writer(old, HEADER, SESSION, EVENTS, KEY)
    deliver = [Note(EVENTS[0]), Note({"type": "x"}, session="another"), Note(EVENTS[1], method="session.status"),
               Note("not a mapping"), *[Note(event) for event in EVENTS[1:]]]
    counts = live_turn(new, EVENTS, deliver=deliver)
    assert new.read_bytes() == old.read_bytes() and counts["turns_rewritten"] == 0


def test_earlier_turns_are_left_alone(tmp_path):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    for path in (old, new):
        old_writer(path, HEADER, SESSION, EVENTS[:2], KEY)
    before = new.read_bytes()
    old_writer(old, HEADER, SESSION, EVENTS, KEY)
    deliver = [Note(event) for event in EVENTS[:2]]           # the callback misses the last two
    live_turn(new, EVENTS, deliver=deliver)
    assert new.read_bytes() == old.read_bytes() and new.read_bytes().startswith(before)


def test_a_turn_that_does_not_return_leaves_what_the_old_writer_left(tmp_path):
    first, later = tmp_path / "first.jsonl", tmp_path / "later.jsonl"
    turn = TurnEvents(first, header=HEADER, session_id=SESSION, api_key=KEY, counts=new_counts())
    turn.on_notification(Note(EVENTS[0]))
    assert first.read_bytes()                          # written as it went
    turn.abandon()
    assert not first.exists()                          # the old writer never created it
    old_writer(later, HEADER, SESSION, EVENTS[:1], KEY)
    before = later.read_bytes()
    turn = TurnEvents(later, header=HEADER, session_id=SESSION, api_key=KEY, counts=new_counts())
    turn.on_notification(Note(EVENTS[0]))
    turn.abandon()
    assert later.read_bytes() == before


def fake_sdk(monkeypatch, tmp_path, *, notifies: bool, seen: list):
    (tmp_path / ".rsi").mkdir(exist_ok=True)

    class SDK:
        def __init__(self, **options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def _turn(self, session_id, on_notification):
            for event in EVENTS:
                if on_notification is not None:
                    on_notification(Note(event, session=session_id))
                    seen.append((tmp_path / EVENTS_REL).read_bytes().count(b"\n"))
            return SimpleNamespace(final_response="done", finish_reason="stop", events=list(EVENTS))

    if notifies:
        SDK.run = lambda self, prompt, session_id=None, on_notification=None: self._turn(session_id, on_notification)
    else:
        SDK.run = lambda self, prompt, session_id=None: self._turn(session_id, None)
    module = types.ModuleType("deepseek_harness")
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", module)


@pytest.mark.parametrize("notifies", [True, False])
def test_the_dsh_glue_writes_each_event_as_it_arrives_and_ends_as_before(tmp_path, monkeypatch, notifies):
    from multivac_rsi.runner.engines import DshHarness
    seen: list = []
    fake_sdk(monkeypatch, tmp_path, notifies=notifies, seen=seen)
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        assert harness.run_turn("task", session_id=SESSION).status == "ok"
        assert harness.run_turn("again", session_id=SESSION).status == "ok"
    finally:
        harness.stop()
    lines = (tmp_path / EVENTS_REL).read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [row["event"] for row in rows] == (["run_turn"] + ["sdk_event"] * len(EVENTS)) * 2
    assert [row["data"] for row in rows if row["event"] == "sdk_event"] == EVENTS * 2
    # With the callback, the file grew one line per event during the turn: header + 1, + 2, ...
    assert seen == ([2, 3, 4, 5, 7, 8, 9, 10] if notifies else [])
    assert harness.harness_events_rewrites == {"turns_rewritten": 0, "callback_errors": 0}
    assert harness.live_trace_sources(SESSION)[0].kind == "sdk_events"


# ------------------------------------------------ the worker's chunks
def jsonl(rows) -> bytes:
    return b"".join(json.dumps(row, ensure_ascii=False).encode() + b"\n" for row in rows)


def source_harness(root: Path, *, kind="native_jsonl", rel="trace.jsonl", label="native/pi-a.jsonl"):
    source = TraceSource(root, rel, label, kind=kind)
    return SimpleNamespace(live_trace_sources=lambda session: (source,), trace_sources=lambda session: (source,),
                           capabilities=lambda: HarnessCapabilities("pi", True, native_trace_export=True))


def chunks(root: Path) -> list[tuple[dict, bytes]]:
    folder = root / live_stream.STREAM_DIR_REL
    receipt = json.loads((folder / live_stream.RECEIPT_NAME).read_text())
    return [(entry, gzip.decompress((folder / live_stream.chunk_name(entry["seq"])).read_bytes()))
            for entry in receipt["chunks"]]


def test_only_whole_records_are_sent_and_offsets_only_move_forward(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_bytes(jsonl([{"type": "a", "n": 1}]) + b'{"type": "b", "n"')
    stream = LiveStream(source_harness(tmp_path), session_id=SESSION, workdir=tmp_path, spec=SPEC, secrets=())
    assert stream.tick() == 1
    with trace.open("ab") as more:
        more.write(b': 2}\n')
    assert stream.tick() == 1 and stream.tick() == 0
    sent = chunks(tmp_path)
    assert [entry["reset"] for entry, _ in sent] == [True, False]
    assert [(entry["from_offset"], entry["to_offset"]) for entry, _ in sent] == [
        (0, len(jsonl([{"type": "a", "n": 1}]))), (len(jsonl([{"type": "a", "n": 1}])), trace.stat().st_size)]
    assert b"".join(payload for _, payload in sent) == trace.read_bytes()
    for entry, _ in sent:
        packed = (tmp_path / live_stream.STREAM_DIR_REL / live_stream.chunk_name(entry["seq"])).read_bytes()
        assert hashlib.sha256(packed).hexdigest() == entry["sha256"]


@pytest.mark.parametrize("content", ["original", "sanitized"])
@pytest.mark.parametrize("kind", ["native_jsonl", "sdk_events"])
def test_the_chunks_carry_exactly_what_the_export_keeps(tmp_path, content, kind):
    """One redaction for both: the chunks of a source, joined, are the export's member, byte for byte."""
    secret = "madeUpLive" + "Secret99"
    rows = [{"event": "sdk_event", "session_id": SESSION if n % 3 else "other", "type": "t",
             "data": {"type": "tool/call", "text": "n=%d %s Bearer madeUpTok%d sk-madeUpabcdefgh%d" % (n, secret, n, n)}}
            for n in range(12)]
    spec = AgentEvidenceSpec(native_trace="required", trace_content=content)
    harness = source_harness(tmp_path, kind=kind, label="harness_events.jsonl" if kind == "sdk_events" else "native/x")
    stream = LiveStream(harness, session_id=SESSION, workdir=tmp_path, spec=spec, secrets=(secret,))
    trace = tmp_path / "trace.jsonl"
    for part in (rows[:5], rows[5:9], rows[9:]):
        with trace.open("ab") as out:
            out.write(jsonl(part))
        stream.tick()
    streamed = b"".join(payload for _, payload in chunks(tmp_path))
    archive = tmp_path / "out.tar.gz"
    export_native_trace(harness, session_id=SESSION, destination=archive, spec=spec, secrets=(secret,))
    import tarfile
    with tarfile.open(archive) as opened:
        member = opened.extractfile(harness.trace_sources(SESSION)[0].label).read()
    assert streamed == member and secret.encode() not in streamed


def test_a_record_too_large_for_a_chunk_is_named_never_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(live_stream, "CHUNK_LIMIT", 64)
    big = {"type": "big", "text": "x" * 200 + "madeUpTail"}
    trace = tmp_path / "trace.jsonl"
    trace.write_bytes(jsonl([big]) + jsonl([{"type": "after"}]))
    stream = LiveStream(source_harness(tmp_path), session_id=SESSION, workdir=tmp_path, spec=SPEC, secrets=())
    stream.tick()
    sent = chunks(tmp_path)
    first = json.loads(sent[0][1])
    record = jsonl([big])
    assert first == {"stream_truncated": True, "bytes": len(record), "sha256": hashlib.sha256(record).hexdigest()}
    assert b"madeUpTail" not in b"".join(payload for _, payload in sent) and b"xxxx" not in sent[0][1]
    assert json.loads(sent[1][1]) == {"type": "after"} and stream.stats["truncated"] == 1


def pem_row(secret: str) -> dict:
    return {"type": "tool/result", "text": "key:\n" + secret + "\nend"}


def test_a_credential_only_visible_after_unescaping_costs_the_chunk_as_it_costs_the_export(tmp_path):
    """A PEM-shaped value with real line breaks appears in the JSONL only escaped: neither path can replace it
    in place, both refuse, and the stream goes on after the chunk it dropped."""
    secret = "-----BEGIN madeUp KEY-----\nmadeUpPemBody\n-----END madeUp KEY-----"
    harness = source_harness(tmp_path)
    trace = tmp_path / "trace.jsonl"
    trace.write_bytes(jsonl([pem_row(secret)]))
    with pytest.raises(TraceEvidenceError, match="could not be redacted"):
        export_native_trace(harness, session_id=SESSION, destination=tmp_path / "a.tar.gz", spec=SPEC,
                            secrets=(secret,))
    stream = LiveStream(harness, session_id=SESSION, workdir=tmp_path, spec=SPEC, secrets=(secret,))
    stream.tick()
    assert stream.stats["dropped"] == 1
    # What was sent is the source starting (an empty reset), never the record.
    assert [payload for _, payload in chunks(tmp_path)] == [b""]
    assert not (tmp_path / live_stream.STREAM_DIR_REL).exists() or not any(
        "madeUpPemBody" in path.read_bytes().decode("latin-1")
        for path in (tmp_path / live_stream.STREAM_DIR_REL).iterdir())
    with trace.open("ab") as out:
        out.write(jsonl([{"type": "next"}]))
    assert stream.tick() == 1 and json.loads(chunks(tmp_path)[-1][1]) == {"type": "next"}


def test_a_source_that_shrank_is_sent_again_from_its_start_as_a_reset(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_bytes(jsonl([{"n": 1}, {"n": 2}]))
    stream = LiveStream(source_harness(tmp_path), session_id=SESSION, workdir=tmp_path, spec=SPEC, secrets=())
    stream.tick()
    trace.write_bytes(jsonl([{"n": 1}]))                      # dsh_live_events cut it back
    stream.tick()
    last_entry, last = chunks(tmp_path)[-1]
    assert last_entry["reset"] is True and last_entry["from_offset"] == 0 and json.loads(last) == {"n": 1}
    assert stream.stats["resets"] == 1


def test_the_stream_never_raises_into_the_session_and_counts_what_failed(tmp_path):
    broken = SimpleNamespace(live_trace_sources=lambda session: (_ for _ in ()).throw(OSError("gone")))
    stream = LiveStream(broken, session_id=SESSION, workdir=tmp_path, spec=SPEC)
    assert stream.tick() == 0 and stream.stats["failed"] == 1 and stream.stats["last_error_type"] == "OSError"


@pytest.mark.parametrize("value,ok", [(0, True), (5, True), (20, True), (300, True), (4, False), (1, False),
                                      (301, False), (-1, False), (True, False), (7.5, False)])
def test_the_live_interval_is_off_or_five_to_three_hundred_whole_seconds(value, ok):
    mapping = {"native_trace": "required", "live_stream_interval_s": value}
    if ok:
        assert AgentEvidenceSpec.from_mapping(mapping).live_stream_interval_s == value
    else:
        with pytest.raises(ValueError, match="from 5 to 300"):
            AgentEvidenceSpec.from_mapping(mapping)
    assert AgentEvidenceSpec().live_stream_interval_s == 20 and AgentEvidenceSpec().stream_interval_s == 300


# --------------------------------------------------------- the Host
class Worker:
    """A compute backend whose ``get`` copies a worker file, as a lease transport does."""

    def __init__(self, root: Path, host: Path):
        self.root, self.host, self.gets = root, host, []

    def get(self, lease, path):
        self.gets.append(Path(path).name)
        source = Path(path)
        if not source.exists() and not source.is_symlink():
            raise FileNotFoundError(path)
        copy = self.host / ("got-%d-%s" % (len(self.gets), source.name))
        if source.is_symlink():
            copy.symlink_to(os.readlink(source))
        else:
            copy.write_bytes(source.read_bytes())
        return copy


def worker_and_host(tmp_path):
    work, host = tmp_path / "worker", tmp_path / "host"
    work.mkdir()
    host.mkdir()
    (host / "native_trace").mkdir()
    return work, host, Worker(work, host)


def puller(work, host, compute, secrets=()):
    return LivePull(compute, "lease", workdir=str(work), destination=host / "native_trace", engine="pi",
                    session_id=SESSION, secrets=secrets, resolver=lambda ref: ref)


def write_rows(work: Path, rows):
    with (work / "trace.jsonl").open("ab") as out:
        out.write(jsonl(rows))


def test_the_host_takes_only_new_chunks_and_lays_them_out_as_a_trace(tmp_path):
    work, host, compute = worker_and_host(tmp_path)
    stream = LiveStream(source_harness(work), session_id=SESSION, workdir=work, spec=SPEC, engine="pi")
    pull = puller(work, host, compute)
    assert pull.pull() is None                                   # no receipt yet: no stream, not stopped
    write_rows(work, [{"n": 1}])
    stream.tick()
    assert pull.pull() == 1
    write_rows(work, [{"n": 2}, {"n": 3}])
    stream.tick()
    compute.gets.clear()
    assert pull.pull() == 1 and compute.gets == ["receipt.json", "2.jsonl.gz"]
    live = host / "native_trace" / live_pull.LIVE_DIR
    assert (live / "native/pi-a.jsonl").read_bytes() == (work / "trace.jsonl").read_bytes()
    manifest = json.loads((live / "manifest.json").read_text())
    assert manifest["files"] == [{"path": "native/pi-a.jsonl", "kind": "native_jsonl", "rows": 3,
                                  "bytes": (work / "trace.jsonl").stat().st_size}]
    assert manifest["live"]["last_seq"] == 2 and manifest["live"]["stopped"] is None


def chunk_file(work: Path, seq: int) -> Path:
    return work / live_stream.STREAM_DIR_REL / live_stream.chunk_name(seq)


@pytest.mark.parametrize("tamper,reason", [
    ("link", live_pull.VERIFICATION), ("sha", live_pull.VERIFICATION), ("secret", live_pull.VERIFICATION),
    ("bomb", live_pull.LIMIT), ("behind", live_pull.BEHIND),
])
def test_a_chunk_that_fails_a_check_stops_the_live_view_and_nothing_else(tmp_path, monkeypatch, tamper, reason):
    work, host, compute = worker_and_host(tmp_path)
    stream = LiveStream(source_harness(work), session_id=SESSION, workdir=work, spec=SPEC, engine="pi")
    secret = "madeUpHost" + "Secret5"
    pull = puller(work, host, compute, secrets=(secret,))
    write_rows(work, [{"n": 1}])
    stream.tick()
    assert pull.pull() == 1
    write_rows(work, [{"n": 2}])
    stream.tick()
    second = chunk_file(work, 2)
    if tamper == "link":
        (work / "elsewhere.gz").write_bytes(second.read_bytes())
        second.unlink()
        second.symlink_to(work / "elsewhere.gz")
    elif tamper == "sha":
        second.write_bytes(gzip.compress(b'{"n": 99}\n'))
    elif tamper in ("secret", "bomb"):
        payload = (b'{"n": "%s"}\n' % secret.encode()) if tamper == "secret" else b" " * (2 * 1024 * 1024) + b"\n"
        monkeypatch.setattr(live_pull, "PULL_BYTES", 1024 * 1024)
        packed = gzip.compress(payload)
        second.write_bytes(packed)
        receipt_path = work / live_stream.STREAM_DIR_REL / live_stream.RECEIPT_NAME
        receipt = json.loads(receipt_path.read_text())
        receipt["chunks"][-1]["sha256"] = hashlib.sha256(packed).hexdigest()
        receipt_path.write_text(json.dumps(receipt))
    elif tamper == "behind":
        receipt_path = work / live_stream.STREAM_DIR_REL / live_stream.RECEIPT_NAME
        receipt = json.loads(receipt_path.read_text())
        receipt["chunks"][-1]["seq"] = 5
        receipt_path.write_text(json.dumps(receipt))
    assert pull.pull() == 0
    assert pull.stopped == reason
    assert live_pull.live_record(host / "native_trace")["stopped"] == reason
    assert (host / "native_trace" / live_pull.LIVE_DIR / "native/pi-a.jsonl").read_bytes() == jsonl([{"n": 1}])
    write_rows(work, [{"n": 3}])
    stream.tick()
    assert pull.pull() == 0                                      # stopped for good, for this session


def test_one_pull_takes_at_most_eight_chunks_and_a_session_at_most_its_limit(tmp_path, monkeypatch):
    work, host, compute = worker_and_host(tmp_path)
    stream = LiveStream(source_harness(work), session_id=SESSION, workdir=work, spec=SPEC, engine="pi")
    for n in range(11):
        write_rows(work, [{"n": n}])
        stream.tick()
    pull = puller(work, host, compute)
    assert pull.pull() == 8 and pull.pull() == 3
    monkeypatch.setattr(live_pull, "SESSION_CHUNKS", 12)
    for n in range(3):
        write_rows(work, [{"m": n}])
        stream.tick()
    assert pull.pull() == 0 and pull.stopped == live_pull.LIMIT and pull.chunks == 12


def test_a_host_whose_worker_writes_no_chunks_carries_on_as_before(tmp_path, monkeypatch):
    """New Host, old worker: no receipt is no stream -- nothing laid out, nothing stopped, nothing journalled."""
    from multivac_rsi.agent_cpu import _start_trace_streaming
    work, host, compute = worker_and_host(tmp_path)
    streams = _start_trace_streaming(compute, "lease", workdir=str(work), destination=host / "native_trace",
                                     engine="pi", session_id=SESSION,
                                     spec=AgentEvidenceSpec(native_trace="required", stream_interval_s=0,
                                                            live_stream_interval_s=5),
                                     secrets=(), resolver=lambda ref: ref)
    assert streams is not None and streams.snapshot is None
    assert streams.live_pull.pull() is None
    streams.stop()
    assert not (host / "native_trace" / live_pull.LIVE_DIR).exists()
    assert live_pull.live_record(host / "native_trace") is None


def test_a_worker_whose_host_reads_no_chunks_keeps_its_export_and_its_configuration(tmp_path):
    """New worker, old Host: the chunks sit beside the export, which is unchanged, and the settings the Host
    sends in RSI_AGENT_EVIDENCE_CONFIG are still the keys an old runner accepts."""
    harness = source_harness(tmp_path)
    write = lambda: export_native_trace(harness, session_id=SESSION, destination=tmp_path / ("e%d.tar.gz" % len(
        list(tmp_path.glob("e*.tar.gz")))), spec=SPEC)
    (tmp_path / "trace.jsonl").write_bytes(jsonl([{"type": "t", "n": 1}]))
    before = write()
    LiveStream(harness, session_id=SESSION, workdir=tmp_path, spec=SPEC).tick()
    assert (tmp_path / live_stream.STREAM_DIR_REL / live_stream.RECEIPT_NAME).is_file()
    after = write()
    assert {key: value for key, value in before.items() if key != "archive_sha256"} == {
        key: value for key, value in after.items() if key != "archive_sha256"}
    sent = AgentEvidenceSpec(native_trace="required", live_stream_interval_s=7).worker_env()
    old_keys = {"native_trace", "max_bytes", "native_checkpoint", "trace_content", "stream_interval_s"}
    assert set(json.loads(sent[CONFIG_ENV])) == old_keys and sent[LIVE_STREAM_ENV] == "7"
    assert AgentEvidenceSpec.from_worker_env(sent).live_stream_interval_s == 7
    assert AgentEvidenceSpec.from_worker_env({CONFIG_ENV: sent[CONFIG_ENV]}).live_stream_interval_s == 20


# ------------------------------------------------ what the pages read
def dsh_session(records) -> list[dict]:
    return [{"event": "sdk_event", "session_id": SESSION, "data": record} for record in records]


def dsh_live_view(tmp_path, records, *, final=True):
    """A dsh session's live view on the Host, and (``final``) its archive, from the same records."""
    work, run = tmp_path / "worker", tmp_path / "run"
    (work / ".rsi").mkdir(parents=True)
    folder = run / "agent_process" / "native_trace"
    folder.mkdir(parents=True)
    events = work / EVENTS_REL
    events.write_bytes(jsonl(dsh_session(records)))
    native = work / "native.jsonl"
    native.write_bytes(jsonl([{"type": "session", "id": SESSION}] + list(records)))
    sources = (TraceSource(work, EVENTS_REL, "harness_events.jsonl", kind="sdk_events"),)
    harness = SimpleNamespace(live_trace_sources=lambda session: sources,
                              trace_sources=lambda session: sources + (TraceSource(work, "native.jsonl",
                                                                                   "native/session.jsonl"),),
                              capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True))
    LiveStream(harness, session_id=SESSION, workdir=work, spec=SPEC, engine="dsh",
               secrets=(block_canary.CANARY_SECRET,)).tick()
    LivePull(Worker(work, tmp_path), "lease", workdir=str(work), destination=folder, engine="dsh",
             session_id=SESSION, resolver=lambda ref: ref).pull()
    if final:
        export_native_trace(harness, session_id=SESSION, destination=folder / activity.ARCHIVES[0], spec=SPEC,
                            secrets=(block_canary.CANARY_SECRET,))
    return run, folder


CALLS = [call(1, "c1", "bash", {"command": "pytest -q"}), result(2, "c1", "3 passed"), said(3, "All green."),
         call(4, "c2", "read", {"path": "a.py"})]


def test_a_live_dsh_view_reads_as_rows_from_the_stream_until_the_archive_replaces_it(tmp_path):
    run, folder = dsh_live_view(tmp_path, CALLS, final=False)
    assert activity.chosen_trace(folder) == folder / activity.LIVE_DIR
    rows = [row for row in activity.read_run(run, secrets=(), infer=False)["rows"] if row["kind"] != "gate"]
    assert [(row["kind"], row["name"], row["status"]) for row in rows if row["kind"] in ("tool", "agent_text")] == [
        ("tool", "bash", "ok"), ("agent_text", "text", "ok"), ("tool", "read", "open")]
    assert {row["source"]["via"] for row in rows} == {activity.STREAM}
    from multivac_rsi.activity import feed as feeds
    assert any(rel.endswith(activity.LIVE_DIR + "/manifest.json") for rel, *_ in feeds.signature(run))
    export_native_trace(SimpleNamespace(trace_sources=lambda s: (TraceSource(tmp_path / "worker", "native.jsonl",
                                                                             "native/session.jsonl"),),
                                        capabilities=lambda: HarnessCapabilities("dsh", True,
                                                                                 native_trace_export=True)),
                        session_id=SESSION, destination=folder / activity.ARCHIVES[0], spec=SPEC)
    assert activity.chosen_trace(folder) == folder / activity.ARCHIVES[0]
    rows = [row for row in activity.read_run(run, secrets=(), infer=False)["rows"] if row["kind"] != "gate"]
    assert {row["source"]["via"] for row in rows} == {activity.ARCHIVE}


def test_the_stream_and_the_archive_agree_and_a_changed_stream_is_counted(tmp_path):
    finished = CALLS + [result(5, "c2", "print(1)")]
    run, folder = dsh_live_view(tmp_path, finished)
    # Two calls, one model turn, one thing said.
    assert activity.compare_live(folder) == {"rows_compared": 4, "mismatched": 0}
    # Someone changed what the stream carried: the archive says otherwise.
    member = folder / activity.LIVE_DIR / "harness_events.jsonl"
    member.write_bytes(member.read_bytes().replace(b"3 passed", b"9 passed"))
    assert activity.compare_live(folder) == {"rows_compared": 4, "mismatched": 1}


def test_a_call_still_open_in_the_stream_is_not_a_difference(tmp_path):
    run, folder = dsh_live_view(tmp_path, CALLS)              # c2 has no result in either
    assert activity.compare_live(folder)["mismatched"] == 0


def canary_inputs(rows) -> dict:
    found = {}
    for row in rows:
        view = row.pop("_as_measured", None)
        found[row["source"]["call_id"]] = json.dumps(list(block_inputs.call_inputs(
            row if view is None else {**row, **view})), ensure_ascii=False, sort_keys=True)
    return found


def test_the_canary_reaches_the_rules_the_same_through_the_stream_and_through_the_archive(tmp_path):
    records, n = [], 0
    for label, tool, arguments, output in block_canary.CANARY:
        n += 2
        records += [call(n, label, tool, arguments), result(n + 1, label, output)]
    run, folder = dsh_live_view(tmp_path, records)
    readings = {}
    for name, trace in (("stream", folder / activity.LIVE_DIR), ("archive", folder / activity.ARCHIVES[0])):
        reading = activity._Reading(run, None, {block_canary.CANARY_SECRET},
                                    SiteAddresses(block_canary.CANARY_SITE, "canary"), True)
        activity._read_trace(reading, trace, None)
        readings[name] = canary_inputs([row for row in reading.rows if row["kind"] == "tool"])
    assert len(readings["stream"]) == len(block_canary.CANARY)
    assert readings["stream"] == readings["archive"]


# ----------------------------------------------- what the records say
def test_the_session_report_carries_the_live_counts_and_the_rewrites():
    from multivac_rsi.runner.main import _with_snapshot_counts
    live = SimpleNamespace(stats={"requested": True, "chunks": 3, "dropped": 1, "failed": 0})
    harness = SimpleNamespace(harness_events_rewrites={"turns_rewritten": 0, "callback_errors": 0})
    report = _with_snapshot_counts({"stop": "agent"}, None, live=live, harness=harness)
    assert report == {"stop": "agent", "live_stream": live.stats,
                      "harness_events_rewrites": {"turns_rewritten": 0, "callback_errors": 0}}
    quiet = SimpleNamespace(stats={"requested": False})
    assert _with_snapshot_counts({"stop": "agent"}, None, live=quiet, harness=SimpleNamespace()) == {"stop": "agent"}


class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append({"event": event, **fields})

    def of(self, event):
        return [row for row in self.rows if row["event"] == event]


def finished(tmp_path, folder, report):
    from multivac_rsi.agent_process import AgentDriverSpec, AgentProcessSpec, finish_session
    spec = AgentProcessSpec(harness="dsh", python="python", timeout_s=60, session_id=SESSION,
                            evidence=AgentEvidenceSpec(native_trace="optional", native_checkpoint="disabled"),
                            driver=AgentDriverSpec(kind="local_serve", base_url="http://model.internal:8000/v1",
                                                   model="controller", api_key_env="SELECTED_KEY", timeout_s=60))
    journal = Journal()
    out = finish_session(journal, folder.parent, spec, {"ok": True, "stop": "agent", "session_id": SESSION, **report},
                         trace={"ok": True, "retained": True})
    return journal, out


def test_the_host_journals_a_changed_stream_and_the_rewrites_where_the_session_ends(tmp_path):
    run, folder = dsh_live_view(tmp_path, CALLS + [result(5, "c2", "print(1)")])
    member = folder / activity.LIVE_DIR / "harness_events.jsonl"
    member.write_bytes(member.read_bytes().replace(b"3 passed", b"9 passed"))
    rewrites = {"turns_rewritten": 1, "callback_errors": 0}
    journal, report = finished(tmp_path, folder, {"harness_events_rewrites": rewrites})
    assert journal.of("activity_stream_mismatch") == [{"event": "activity_stream_mismatch", "session_id": SESSION,
                                                        "engine": "dsh", "rows_compared": 4, "mismatched": 1}]
    assert journal.of("agent_session_end")[0]["harness_events_rewrites"] == rewrites
    assert report["live_stream_host"]["compared"] == {"rows_compared": 4, "mismatched": 1}
    assert not journal.of("activity_stream_stopped")


def test_a_session_without_a_live_view_journals_nothing_about_one(tmp_path):
    folder = tmp_path / "agent_process" / "native_trace"
    folder.mkdir(parents=True)
    journal, report = finished(tmp_path, folder, {})
    assert not [row for row in journal.rows if row["event"].startswith("activity_stream")]
    assert "live_stream_host" not in report and "harness_events_rewrites" not in journal.of("agent_session_end")[0]
