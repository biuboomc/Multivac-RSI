"""A session cut off mid-run is not a session that never reported.

``ac001-val-ai4ai-double-20261107d`` recorded ``missing_session_report`` after
writing 665 heartbeats over 8.87 hours, the last 48 seconds before the remote
closed the connection. These tests hold the two cases apart.
"""
from __future__ import annotations

import json

from multivac_rsi.agent_process import session_report
from multivac_rsi.runner.session_liveness import SCHEMA, heartbeat_writer


def heartbeats(count: int, *, session_id: str = "s", first_at: float = 1000.0,
               turns: int = 0) -> str:
    """The lines a resting session writes, in the shape it really writes them."""
    return "\n".join(json.dumps({"schema_version": SCHEMA, "session_id": session_id,
                                  "turns": turns, "at": first_at + 45.0 * index})
                      for index in range(count))


def test_a_session_that_never_spoke_still_says_the_report_is_missing():
    out = session_report("", 255, session_id="s")
    assert out["stop"] == "missing_session_report"
    assert out["ok"] is False
    assert "last_heartbeat_at" not in out


def test_unparsable_noise_alone_is_still_a_missing_report():
    out = session_report("not json\nalso not json\n", 1, session_id="s")
    assert out["stop"] == "missing_session_report"


def test_a_session_alive_until_the_end_reports_the_transport_instead():
    out = session_report(heartbeats(665, turns=80), 255, session_id="s")
    assert out["stop"] == "transport_lost"
    assert out["ok"] is False
    assert out["returncode"] == 255


def test_the_transport_stop_carries_the_last_heartbeat_not_the_first():
    text = heartbeats(3, first_at=1000.0, turns=80)
    out = session_report(text, 255, session_id="s")
    assert out["last_heartbeat_at"] == 1090.0
    assert out["last_heartbeat_turns"] == 80


def test_one_heartbeat_is_enough_to_know_the_session_was_running():
    out = session_report(heartbeats(1), 255, session_id="s")
    assert out["stop"] == "transport_lost"


def test_a_heartbeat_is_never_read_as_the_session_report():
    """The property session_liveness relies on: no ``ok``, no ``stop``."""
    line = heartbeats(1)
    value = json.loads(line)
    assert "ok" not in value and "stop" not in value
    assert session_report(line, 0, session_id="s")["ok"] is False


def test_a_real_report_wins_over_the_heartbeats_around_it():
    text = "\n".join([heartbeats(2), json.dumps({"ok": True, "stop": "selected"}),
                       heartbeats(2, first_at=5000.0)])
    out = session_report(text, 0, session_id="s")
    assert out["stop"] == "selected"
    assert out["ok"] is True
    assert "last_heartbeat_at" not in out


def test_a_timeout_still_outranks_a_lost_transport():
    out = session_report(heartbeats(10), 255, session_id="s", timed_out=True)
    assert out["stop"] == "process_timeout"
    assert out["ok"] is False


def test_the_written_heartbeat_is_the_shape_these_tests_assume():
    """Guards the fixture: the real writer must produce what is parsed here."""
    import io
    stream = io.StringIO()
    clock = iter([0.0, 100.0])
    beat = heartbeat_writer(session_id="s", interval_s=45, stream=stream,
                            clock=lambda: next(clock), now=lambda: 1234.5)
    assert beat(7) is True
    value = json.loads(stream.getvalue().strip())
    assert value["schema_version"] == SCHEMA
    assert value["turns"] == 7 and value["at"] == 1234.5
    out = session_report(stream.getvalue(), 255, session_id="s")
    assert out["stop"] == "transport_lost" and out["last_heartbeat_turns"] == 7


def test_the_session_id_and_returncode_are_carried_either_way():
    for text, stop in ((heartbeats(2), "transport_lost"), ("", "missing_session_report")):
        out = session_report(text, 255, session_id="run-7")
        assert out["stop"] == stop
        assert out["session_id"] == "run-7" and out["returncode"] == 255
