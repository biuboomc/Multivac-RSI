"""A session that goes silent for hours loses the channel its report travels on.

ac001-val-ai4ai-double-20261107a: the L1 layer session did its 80 turns in nine
minutes, then waited 7h26m for its child. It polled the Gate every 45 seconds,
but those calls go over the Gate transport, so the session's own ssh channel
carried no data and the remote host closed it. ServerAliveInterval=30 was
already set and did not help -- that is transport-level traffic. Returncode 255
followed, session_report has no report to find, and its ok is gated on
returncode == 0, so a stack whose child had finished its work was failed.
"""
import io
import json

import pytest

from multivac_rsi.agent_process import session_report
from multivac_rsi.runner.session_liveness import SCHEMA, at_rest, heartbeat_writer


def test_a_waiting_session_puts_a_line_on_its_own_channel():
    stream = io.StringIO()
    beat = heartbeat_writer(session_id="one", interval_s=60, stream=stream,
                            clock=iter([1000.0, 1000.0]).__next__, now=lambda: 1700.5)
    assert beat(7) is True
    line = json.loads(stream.getvalue().strip())
    assert line == {"schema_version": SCHEMA, "session_id": "one", "turns": 7, "at": 1700.5}


def test_a_heartbeat_is_never_mistaken_for_the_session_report():
    """session_report takes only objects carrying both ok and stop."""
    stream = io.StringIO()
    now = [1000.0]
    beat = heartbeat_writer(session_id="one", interval_s=60, stream=stream,
                            clock=lambda: now[0])
    assert beat(1) is True
    now[0] += 60
    assert beat(2) is True
    # Heartbeats alone are not an answer: ok stays false and nothing from the
    # heartbeat becomes the report. The stop names the transport rather than a
    # missing report, because the heartbeats prove the session was running --
    # see agent_process.session_report.
    only_beats = session_report(stream.getvalue(), 0, session_id="one")
    assert only_beats["ok"] is False
    assert only_beats["stop"] == "transport_lost"
    assert "schema_version" not in only_beats and "session_id" in only_beats
    # And a real report among heartbeats is still the answer.
    stream.write(json.dumps({"ok": True, "stop": "lower_finished"}) + "\n")
    report = session_report(stream.getvalue(), 0, session_id="one")
    assert report["ok"] is True and report["stop"] == "lower_finished"


def test_heartbeats_are_held_to_one_per_interval():
    stream = io.StringIO()
    now = [1000.0]
    beat = heartbeat_writer(session_id="one", interval_s=45, stream=stream, clock=lambda: now[0])
    assert beat(1) is True
    assert beat(2) is False and beat(3) is False
    now[0] += 44
    assert beat(4) is False
    now[0] += 1
    assert beat(5) is True
    assert len(stream.getvalue().splitlines()) == 2


def test_a_run_can_turn_heartbeats_off():
    stream = io.StringIO()
    assert heartbeat_writer(session_id="one", interval_s=0, stream=stream)(1) is False
    assert stream.getvalue() == ""


def test_a_session_does_not_fail_because_its_heartbeat_could_not_be_written():
    class Broken(io.StringIO):
        def write(self, text):
            raise OSError("stdout is gone")

    assert heartbeat_writer(session_id="one", interval_s=60, stream=Broken())(1) is False


def test_the_line_is_flushed_so_it_reaches_the_channel_when_it_is_written():
    """A buffered heartbeat keeps nothing alive: the bytes have to leave."""
    flushed = []

    class Counting(io.StringIO):
        def flush(self):
            flushed.append(len(self.getvalue()))

    assert heartbeat_writer(session_id="one", interval_s=60, stream=Counting())(1) is True
    assert flushed and flushed[0] > 0


def test_one_hook_that_raises_does_not_stop_the_others():
    """They do unrelated jobs -- keeping the channel, and collecting evidence."""
    done = []
    call = at_rest(lambda turns: (_ for _ in ()).throw(RuntimeError("first")),
                   lambda turns: done.append(("second", turns)),
                   None,
                   lambda turns: done.append(("third", turns)))
    assert call(4) is None
    assert done == [("second", 4), ("third", 4)]


def test_no_hooks_means_no_hook_at_all():
    assert at_rest() is None
    assert at_rest(None, None) is None


def test_the_runner_installs_a_heartbeat_and_a_snapshot_at_every_rest(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from multivac_rsi.runner.main import _at_rest_hooks
    from multivac_rsi.runner.harness import HarnessCapabilities
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, STREAM_ARCHIVE_REL, TraceSource

    file = tmp_path / "events.jsonl"
    file.write_text(json.dumps({"event": "sdk_event", "session_id": "one",
                                "data": {"type": "tool/call"}}) + "\n")
    harness = SimpleNamespace(
        capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True),
        trace_sources=lambda session: (TraceSource(tmp_path, file.name, "sdk.jsonl",
                                                   kind="sdk_events"),))
    monkeypatch.setenv("RSI_SESSION_HEARTBEAT_S", "60")
    printed = []
    monkeypatch.setattr("sys.stdout", SimpleNamespace(write=printed.append, flush=lambda: None))
    call = _at_rest_hooks(harness, session_id="one", workdir=tmp_path,
                          evidence=AgentEvidenceSpec(native_trace="required", stream_interval_s=300),
                          sensitive=())
    assert call is not None
    call(3)
    assert json.loads("".join(printed))["schema_version"] == SCHEMA
    assert (tmp_path / STREAM_ARCHIVE_REL).is_file()


@pytest.mark.parametrize("value,expected", [("0", False), ("60", True)])
def test_the_heartbeat_interval_is_a_run_configured_knob(tmp_path, monkeypatch, value, expected):
    from types import SimpleNamespace
    from multivac_rsi.runner.main import _at_rest_hooks
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec

    monkeypatch.setenv("RSI_SESSION_HEARTBEAT_S", value)
    printed = []
    monkeypatch.setattr("sys.stdout", SimpleNamespace(write=printed.append, flush=lambda: None))
    call = _at_rest_hooks(SimpleNamespace(), session_id="one", workdir=tmp_path,
                          evidence=AgentEvidenceSpec(native_trace="disabled"), sensitive=())
    if not expected:
        # Both hooks off is no hook at all, so the session installs nothing.
        assert call is None or call(1) is None
        assert printed == []
    else:
        call(1)
        assert printed and json.loads("".join(printed))["session_id"] == "one"
