"""Past the session's deadline the Gate answers the Agent ``session_over`` (Q8 C).

The deadline is the value the Host put in the runner's
``RSI_SESSION_DEADLINE_AT``, handed to the Gate as it is set and stored --
never recomputed, so one clock ends both. A tool the turn stop could not
reach (setsid'd out of the runner's tree) gets nothing more; the runner's own
reads, stamped by the relay, still answer, because it reports after the
deadline.
"""
from __future__ import annotations

import time

import pytest

from multivac_rsi.agent_gate import call_gate
from multivac_rsi.compute.lease import LeaseRejected

from test_gate_caller_identity import TOKEN, _runner_gate, chain  # noqa: F401 - the fixture


def test_past_the_deadline_the_agent_gets_session_over_and_the_runner_its_reads(chain):
    _clock, _broker, _link, _action, gate, relay = chain()
    gate.set_session_deadline(time.time() + 60)
    assert call_gate(relay.path, {"op": "eval.status"}, timeout_s=10)["ok"]
    gate.set_session_deadline(time.time() - 1)
    for op in ("eval.status", "eval.submit_attempt", "layer.status"):
        refused = call_gate(relay.path, {"op": op}, timeout_s=10)
        assert refused["ok"] is False and refused["error"]["code"] == "session_over", op
    assert call_gate(relay.path, {"op": "ping"}, timeout_s=10)["ok"], "not an eval or layer call"
    assert call_gate(relay.path, {"op": "layer.ack", "ids": []}, timeout_s=10)["ok"]
    # The runner's read past the deadline is answered (its one report read).
    assert _runner_gate(relay).call({"op": "eval.status"}, wait_s=10)["ok"]


def test_the_session_hands_the_gate_the_runners_own_deadline(tmp_path, monkeypatch):
    from fakes import FakeGpuBackend
    from test_staging_survives_a_lost_worker import open_host, session

    host = open_host(tmp_path, FakeGpuBackend())
    try:
        compute = host.host_compute()
        seen, handed = [], []

        def exec_(self, lease, argv, **kwargs):
            seen.append(float(kwargs["env"]["RSI_SESSION_DEADLINE_AT"]))
            raise LeaseRejected("stop here", "state")

        monkeypatch.setattr(type(compute), "exec", exec_)
        with pytest.raises(LeaseRejected):
            session(host, tmp_path, on_ready=lambda c, lease: None, on_session_deadline=handed.append)
        assert seen and handed == seen, "one value, not a recomputation"
    finally:
        host.close()


def test_the_deadline_the_gate_is_given_is_recorded_in_the_trajectory(chain, tmp_path):
    import json
    from multivac_rsi.monitor import TrajectoryJournal
    _clock, _broker, _link, _action, gate, _relay = chain()
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl", render_md=False)
    gate.set_trajectory(journal)
    at = 1796016422.25
    gate.set_session_deadline(at)
    rows = [json.loads(line) for line in journal.path.read_text().splitlines() if line]
    row, = [r for r in rows if r.get("event") == "agent_session_deadline"]
    assert row["deadline_at"] == at and row["deadline_at_utc"] == "2026-11-30T05:27:02.250000Z"


def test_a_session_that_ended_early_refuses_the_agent_before_its_deadline(chain, monkeypatch):
    _clock, broker, _link, _action, gate, relay = chain()
    gate.set_session_deadline(time.time() + 3600)
    submitted = []
    monkeypatch.setattr(broker, "submit_attempt", lambda req, *a, **k: submitted.append(req) or {"ok": True},
                        raising=False)
    gate.end_session()
    for op in ("eval.submit_attempt", "eval.submit_reference", "eval.status", "layer.status"):
        refused = call_gate(relay.path, {"op": op, "kind": "code", "path": "x"}, timeout_s=10)
        assert refused["ok"] is False and refused["error"]["code"] == "session_over", op
    assert submitted == [], "an evaluation was started after the session ended"
    assert call_gate(relay.path, {"op": "layer.ack", "ids": []}, timeout_s=10)["ok"]
    assert _runner_gate(relay).call({"op": "eval.status"}, wait_s=10)["ok"]


def test_after_the_host_ends_an_early_session_a_submit_takes_no_lease(chain, gpu_host, monkeypatch):
    """The real Host, its real Gate and gateway: the session ends an hour before its deadline
    (an operator finish or a score stop), then the Agent submits.

    The refusal is the Gate's, as session_over, before the broker reads the request: on
    be734030 the same call got as far as the broker's own validation of the placeholder
    path. The lease assertion guards a later reordering; with this placeholder path the
    old code did not lease either, so it is not the red witness."""
    _clock, _broker, _link, _action, gate, relay = chain()
    assert gate is gpu_host._agent_gate
    gate.set_session_deadline(time.time() + 3600)
    requested = []
    real = gpu_host.gateway.request
    monkeypatch.setattr(gpu_host.gateway, "request",
                        lambda spec, *a, **k: requested.append(spec.role) or real(spec, *a, **k))
    gpu_host.stop_unstarted_research(poll_s=0)
    for op in ("eval.submit_attempt", "eval.submit_reference"):
        refused = call_gate(relay.path, {"op": op, "kind": "code", "path": "x", "reference_id": "r"}, timeout_s=10)
        assert refused["ok"] is False and refused["error"]["code"] == "session_over", op
    assert requested == [], "a lease was requested after the session ended"


def test_a_new_session_on_the_same_gate_starts_open(chain):
    _clock, _broker, _link, _action, gate, relay = chain()
    gate.set_session_deadline(time.time() + 3600)
    gate.end_session()
    assert call_gate(relay.path, {"op": "eval.status"}, timeout_s=10)["error"]["code"] == "session_over"
    gate.set_session_deadline(time.time() + 3600)
    assert call_gate(relay.path, {"op": "eval.status"}, timeout_s=10)["ok"]
