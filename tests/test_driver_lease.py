"""The driver lease on a lower run, and adopting a run somebody else started (design step 4).

Owner: the run that started the child; it reaps, charges and is the parent the
child watches, and that never moves. Driver: whoever may release the child's
boundary and apply to it, a token lease claimed by the owner and handed over
only while the boundary is held, falling back to the owner when a driver goes
silent.
"""
import json
import os
import time
from pathlib import Path

import pytest

from multivac_rsi.child_runs import ChildControlClient, ChildControlServer, ChildRunError, ChildRunService
from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerError, LayerLink
from multivac_rsi.loop_operations.layer import LayerCoordinator, load_activation

from test_child_runs import _running, _service, parent, recorded_parent, socket_folder  # noqa: F401
from test_layers import _Broker, _Control, _harness, _Host, _Service, _declare, _one_round
from test_self_iteration import _harness as _child_harness

OWNER, RELAY, OTHER = "o" * 32, "r" * 32, "x" * 32


def _link(tmp_path):
    host = _Host(tmp_path / "L0")
    host.layer_link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h")), index=0)
    return host, host.layer_link


def _events(host, name):
    return [fields for event, fields in host.journal.events if event == name]


# ------------------------------------------------------------- the lease
def test_a_release_without_the_drivers_token_is_refused_once_claimed(tmp_path):
    host, link = _link(tmp_path)
    link.open_boundary(1)
    link.check_driver(None, "layer_release")  # nobody claimed: tokenless, as before
    assert link.claim(OWNER, "L1", child_id="l001-abc") == {"driver": "L1", "claimed": True}
    for token in (None, "", OTHER):
        with pytest.raises(LayerError) as refused:
            link.check_driver(token, "layer_release")
        assert refused.value.code == "not_driver"
    link.check_driver(OWNER, "layer_release")
    assert _events(host, "driver_claimed") == [{"child_id": "l001-abc", "holder": "L1", "round": 1}]
    assert link.status()["driver"] == {"holder": "L1", "since_round": 1, "owner": "L1"}
    assert OWNER not in json.dumps(link.status())


def test_a_second_claimant_is_refused(tmp_path):
    _, link = _link(tmp_path)
    link.open_boundary(1)
    link.claim(OWNER, "L1")
    with pytest.raises(LayerError) as refused:
        link.claim(OTHER, "intruder")
    assert refused.value.code == "driver_held"
    assert link.claim(OWNER, "L1") == {"driver": "L1", "claimed": False}


def test_a_handoff_is_accepted_only_while_held_and_only_from_the_driver(tmp_path):
    host, link = _link(tmp_path)
    with pytest.raises(LayerError) as early:
        link.claim(OWNER, "L1")
    assert early.value.code == "policy"
    link.open_boundary(1)
    link.claim(OWNER, "L1", child_id="l001-abc")
    link.release(1, None)
    with pytest.raises(LayerError) as released:
        link.handoff(OWNER, RELAY, "relay")
    assert released.value.code == "policy"
    link.open_boundary(2)
    with pytest.raises(LayerError) as wrong:
        link.handoff(OTHER, RELAY, "relay")
    assert wrong.value.code == "not_driver"
    assert link.handoff(OWNER, RELAY, "relay", child_id="l001-abc") == {"driver": "relay", "from": "L1",
                                                                         "round": 2}
    with pytest.raises(LayerError):
        link.check_driver(OWNER, "layer_release")
    link.check_driver(RELAY, "layer_release")
    assert _events(host, "driver_transferred") == [
        {"child_id": "l001-abc", "to": "relay", "round": 2, "reason": "handoff", "from": "L1"}]


def test_a_silent_driver_loses_the_lease_back_to_the_owner(tmp_path):
    host, link = _link(tmp_path)
    link.driver_ttl_s = 0.2
    link.open_boundary(1)
    link.claim(OWNER, "L1", child_id="l001-abc")
    link.handoff(OWNER, RELAY, "relay", child_id="l001-abc")
    for _ in range(3):  # heartbeats keep it
        time.sleep(0.1)
        assert link.heartbeat(RELAY) == {"driver": True, "holder": "relay"}
    time.sleep(0.3)
    link.check_driver(OWNER, "layer_release")
    assert link.heartbeat(RELAY) == {"driver": False, "holder": "L1"}
    expired, = [row for row in _events(host, "driver_transferred") if row["reason"] == "expired"]
    assert expired == {"child_id": "l001-abc", "round": 1, "to": "L1", "reason": "expired", "from": "relay"}
    # The owner itself never expires.
    time.sleep(0.3)
    link.check_driver(OWNER, "layer_release")


# ------------------------------------------------------- over the control socket
def test_the_token_travels_on_the_wire_and_only_the_owner_process_claims(parent, socket_folder,
                                                                          recorded_parent, tmp_path):
    parent.layer_link = LayerLink(parent, AgentProfile(parent, "dsh", _harness(tmp_path / "h")), index=0)
    # A parent that is not this process: the claim from here is not the owner's.
    control = {"child_id": "l001-abcdef", "purpose": "layer", "socket": str(socket_folder / "c.sock"),
               "parent_pid": recorded_parent}
    server = ChildControlServer(parent, control, workdir="/workspace", poll_s=0.05).start()
    try:
        parent.layer_link.open_boundary(1)
        with pytest.raises(ChildRunError) as refused:
            ChildControlClient(control["socket"]).call("layer_claim", token=OWNER, holder="L1")
        assert refused.value.code == "not_owner"
    finally:
        server.close()
    # This process as the parent (the watch is not given time to look).
    control = {**control, "socket": str(socket_folder / "d.sock"), "parent_pid": os.getpid()}
    server = ChildControlServer(parent, control, workdir="/workspace", poll_s=3600).start()
    try:
        ChildControlClient(control["socket"]).call("layer_claim", token=OWNER, holder="L1")
        with pytest.raises(ChildRunError) as tokenless:
            ChildControlClient(control["socket"]).call("layer_release", round=1)
        assert tokenless.value.code == "not_driver"
        assert ChildControlClient(control["socket"], token=OWNER).call("layer_release", round=1) == \
            {"released": 1}
    finally:
        server.close()


# ------------------------------------------------------------- adopt
def test_an_adopter_drives_but_the_owner_reaps_charges_and_stops(parent, tmp_path):
    owner = _service(parent, tmp_path, label="L1")
    child = owner.start(purpose="layer", harness=_child_harness(tmp_path / "sleep", "SLEEP"))
    _running(owner, child)
    pid = owner.get(child).process.pid
    ref = owner.child_ref(child)
    assert ref["pid"] == pid and ref["owner"] == "L1" and "token" not in json.dumps(ref)
    adopter = ChildRunService.adopter(parent, label="relay", poll_s=0.05)
    assert adopter.adopt(ref, owner=owner) == child
    adopted = adopter.get(child)
    assert adopted.adopted and adopted.process is None and adopted.record()["pid"] == pid
    assert adopter.token_of(child) != owner.token_of(child)
    assert adopter.control(child).token == adopter.token_of(child)
    with pytest.raises(ChildRunError) as nothing_new:
        adopter.start(purpose="layer", harness=_child_harness(tmp_path / "again", "SLEEP"))
    assert nothing_new.value.code == "policy"
    with pytest.raises(ChildRunError):
        adopter.child_ref(child)
    # stop is routed to the owner, which signals the process it started ...
    adopter.stop(child, reason="relay")
    record = owner.wait(child, timeout_s=30)
    assert record["state"] == "stopped" and record["pid"] == pid
    # ... reaps and charges it, once, and the adopter only sees it end.
    deadline = time.time() + 10
    while adopter.get(child).state == "running" and time.time() < deadline:
        time.sleep(0.05)
    assert adopter.get(child).state == "stopped"
    journal = [json.loads(line) for line in (parent.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    events = [row["event"] for row in journal]
    assert events.count("child_run_started") == 1 and events.count("child_run_finished") == 1
    adopted_row, = [row for row in journal if row["event"] == "child_adopted"]
    assert {adopted_row[k] for k in ("child_id", "owner", "adopter")} == {child, "L1", "relay"}
    routed, = [row for row in journal if row["event"] == "child_run_stop_routed"]
    assert routed["owner"] == "L1" and routed["adopter"] == "relay"
    charged = [json.loads(line) for line in (parent.run_dir / "ledger.jsonl").read_text().splitlines()
               if f'"child:{child}"' in line]
    assert [row["kind"] for row in charged].count("child_run") == 1
    adopter.close()
    owner.close()


def test_an_adopter_with_no_route_to_the_owner_cannot_stop(parent, tmp_path):
    owner = _service(parent, tmp_path)
    child = owner.start(purpose="layer", harness=_child_harness(tmp_path / "sleep", "SLEEP"))
    _running(owner, child)
    adopter = ChildRunService.adopter(parent, label="relay", poll_s=0.05)
    adopter.adopt(owner.child_ref(child))
    with pytest.raises(ChildRunError) as refused:
        adopter.stop(child)
    assert refused.value.code == "policy"
    adopter.close()
    assert owner.get(child).state == "running", "closing an adopter stops nothing"
    owner.close()


def _adopted_then_gone(parent, tmp_path, *, owner_poll_s):
    """An adopter holding a child whose process has been reaped and whose owner has written no end yet.

    Built by hand so the moment is held still: the adopter's own reaper is
    parked (an hour between passes) and ``_watch_adopted`` is called directly,
    which is the one pass a real reaper makes.
    """
    import subprocess
    import sys

    root = tmp_path / "held"
    root.mkdir()
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    (root / "child.json").write_text(json.dumps({"state": "running", "pid": process.pid}), encoding="utf-8")
    adopter = ChildRunService.adopter(parent, label="relay", poll_s=3600)
    child_id = adopter.adopt({"child_id": "l001-abc", "purpose": "layer", "root": str(root),
                              "socket": str(tmp_path / "held.sock"), "pid": process.pid,
                              "started_at": time.time(), "owner": "L1", "owner_poll_s": owner_poll_s})
    process.kill()
    process.wait(timeout=10)          # reaped: the pid is gone, as it is right after the owner's poll()
    return adopter, adopter.get(child_id), root


def test_an_adopter_waits_for_the_owners_record_instead_of_calling_it_ended(parent, tmp_path):
    """The window that turned a stopped child into "ended": pid gone, end not written yet."""
    adopter, child, root = _adopted_then_gone(parent, tmp_path, owner_poll_s=30)
    adopter._watch_adopted(child)
    assert child.state == "running" and not child.done.is_set(), "a gone pid alone is not an end"
    (root / "child.json").write_text(json.dumps({"state": "stopped", "returncode": -15, "ended_at": 123.0}),
                                     encoding="utf-8")
    adopter._watch_adopted(child)
    assert (child.state, child.returncode, child.ended_at) == ("stopped", -15, 123.0)
    assert child.done.is_set()
    adopter.close()


def test_an_adopter_says_ended_only_when_the_owner_never_writes(parent, tmp_path):
    """The wait is bounded by the owner's own reaping interval: two of them and a second."""
    adopter, child, _root = _adopted_then_gone(parent, tmp_path, owner_poll_s=0.05)
    assert child.owner_end_grace_s == pytest.approx(1.1)
    adopter._watch_adopted(child)
    assert child.state == "running"
    child.gone_at -= 1.2                 # the owner has now been silent for longer than the wait
    adopter._watch_adopted(child)
    assert child.state == "ended" and child.returncode is None and child.done.is_set()
    adopter.close()


def test_an_owner_that_does_not_say_how_often_it_reaps_gets_the_default_wait(parent, tmp_path):
    adopter, child, _root = _adopted_then_gone(parent, tmp_path, owner_poll_s=None)
    assert child.owner_end_grace_s == pytest.approx(11.0)
    adopter.close()


def test_a_child_reference_says_how_often_its_owner_reaps(parent, tmp_path):
    owner = _service(parent, tmp_path, label="L1")
    child = owner.start(purpose="layer", harness=_child_harness(tmp_path / "sleep", "SLEEP"))
    _running(owner, child)
    assert owner.child_ref(child)["owner_poll_s"] == 0.05
    owner.close()


def test_the_owner_records_the_end_before_it_reads_the_run_directory_back(parent, tmp_path, monkeypatch):
    """An adopter learns the true end while the owner is still doing its bookkeeping.

    The owner's usage read is held open here for as long as the test likes --
    in a real run it reads every ledger line of every generation and was
    measured at 17 s, longer than any wait an adopter could reasonably be given.
    The end must already be on record by then.
    """
    import threading

    import multivac_rsi.child_runs as child_runs

    release, reading = threading.Event(), threading.Event()
    real_usage = child_runs._child_usage

    def slow_usage(run_dir):
        reading.set()
        assert release.wait(30), "the test never released the owner's bookkeeping"
        return real_usage(run_dir)

    monkeypatch.setattr(child_runs, "_child_usage", slow_usage)
    owner = _service(parent, tmp_path, label="L1")
    child = owner.start(purpose="layer", harness=_child_harness(tmp_path / "sleep", "SLEEP"))
    _running(owner, child)
    adopter = ChildRunService.adopter(parent, label="relay", poll_s=0.05)
    adopter.adopt(owner.child_ref(child), owner=owner)
    # Held now, because the owner keeps its lock for the whole of its
    # bookkeeping and ``owner.get`` would wait behind it.
    held = owner.get(child)
    try:
        adopter.stop(child, reason="relay")
        assert reading.wait(30), "the owner never reached its bookkeeping"
        # The owner is now inside its bookkeeping and has not finished: in
        # memory the child is still running, on record it has already ended.
        assert held.state == "running"
        recorded = json.loads((held.root / "child.json").read_text(encoding="utf-8"))
        assert recorded["state"] == "stopped" and recorded["returncode"] is not None
        deadline = time.time() + 10
        while adopter.get(child).state == "running" and time.time() < deadline:
            time.sleep(0.02)
        assert adopter.get(child).state == "stopped", "read from the record, not inferred from the pid"
    finally:
        release.set()
    assert owner.wait(child, timeout_s=30)["state"] == "stopped"
    final = json.loads((held.root / "child.json").read_text(encoding="utf-8"))
    assert final["state"] == "stopped" and set(final["usage"]) >= {"gpu_s", "tokens"}
    adopter.close()
    owner.close()


def test_never_is_an_activation_that_never_activates():
    assert not any(load_activation({"plugin": "never"}).active({"round": r}) for r in range(1, 9))


# --------------------------------------------- the relay fixture, end to end
class _LeaseControl(_Control):
    """The child's control as the socket serves it: driver ops check the token."""

    def __init__(self, host, token):
        super().__init__(host)
        self.token = token

    def call(self, op, **fields):
        link = self.host.layer_link
        if op == "layer_claim":
            return link.claim(fields["token"], fields["holder"], child_id="lx-L0")
        if op == "layer_handoff":
            return link.handoff(fields["from_token"], fields["to_token"], fields["to"], child_id="lx-L0")
        if op == "layer_heartbeat":
            return link.heartbeat(fields.get("token") or self.token)
        if op.startswith("layer_"):
            link.check_driver(fields.pop("token", self.token), op)
        return super().call(op, **fields)


class _LeaseService(_Service):
    def __init__(self, *args, token, label, **kwargs):
        super().__init__(*args, **kwargs)
        self.token, self.label, self.adopted = token, label, []

    def control(self, child_id):
        return _LeaseControl(self.lower, self.token)

    def claim(self, child_id, *, holder=None):
        return self.control(child_id).call("layer_claim", token=self.token, holder=holder or self.label)

    def handoff(self, child_id, *, to_token, to):
        return self.control(child_id).call("layer_handoff", from_token=self.token, to_token=to_token, to=to)

    def token_of(self, child_id):
        return self.token

    def child_ref(self, child_id):
        return {"child_id": child_id, "pid": 4242, "owner": self.label}

    def adopt(self, ref, owner=None):
        self.adopted.append((ref, owner))
        return ref["child_id"]


def test_a_layer_lends_its_lower_run_to_a_relay_and_takes_it_back(tmp_path):
    """The step-4 fixture on the fake stack: L1 drives round 1's decision,
    the relay releases round 1, hands back at round 2, and L1 drives again."""
    from multivac_rsi.loop_operations.relay import RelayStack

    broker = _Broker()
    base = _Host(tmp_path / "L0", broker=broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    owner = _LeaseService(base, lambda: False, token=OWNER, label="L1")
    declaration = _declare(1, {"max_turns_per_activation": 5, "activation_timeout_s": 30})
    coordinator = LayerCoordinator(host, structure=declaration, index=1, service=owner,
                                   lower_harness=tmp_path / "bh", workspace=host.workspace,
                                   profile=AgentProfile(host, "dsh", None), link=None, poll_s=0.02)
    coordinator.start()
    adopter = _LeaseService(base, lambda: False, token=RELAY, label="relay")
    coordinator.relay = RelayStack(host, owner_service=owner, child_id=coordinator.lower_id,
                                   declaration=declaration, index=1, take_round=1, return_round=2,
                                   heartbeat_s=0.05, adopter=adopter)
    assert adopter.adopted == [({"child_id": coordinator.lower_id, "pid": 4242, "owner": "L1"}, owner)]
    submits = base.run_dir / "monitor_trajectory.jsonl"
    action = BaseLayerAction(base.layer_link, base)

    def released(round_):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if action.call("resume", {"round": round_, "timeout": 0.1})["released"]:
                return True
        return False

    for round_ in (1, 2, 3):
        _one_round(base, broker, submits, attempt=f"eval-{round_}")
        assert coordinator.await_activation(5)["state"] == "activation"
        if round_ == 1:
            # L1 still drives while it decides: its commit is applied with its token.
            coordinator.commit("# base v1 written by L1")
        else:
            coordinator.pass_("nothing to change")
        assert released(round_), f"round {round_} was never released"
    lease = [(event, fields.get("from"), fields.get("to") or fields.get("holder"), fields.get("round"))
             for event, fields in base.journal.events
             if event in ("driver_claimed", "driver_transferred")]
    assert lease == [("driver_claimed", None, "L1", 1),
                     ("driver_transferred", "L1", "relay", 1),
                     ("driver_transferred", "relay", "L1", 2)]
    order = [event for event, _ in base.journal.events
             if event in ("layer_boundary_held", "layer_boundary_released", "driver_transferred",
                          "layer_harness_installed")]
    assert order == ["layer_boundary_held", "layer_harness_installed", "driver_transferred",
                     "layer_boundary_released", "layer_boundary_held", "driver_transferred",
                     "layer_boundary_released", "layer_boundary_held", "layer_boundary_released"]
    relay_lap, = [json.loads(line) for line in
                  (host.run_dir / "control/layer/relay/laps.jsonl").read_text().splitlines()]
    assert relay_lap["round"] == 1
    stated = {row["operation"]: row["stated"] for row in relay_lap["steps"]}
    assert stated["layer.activation"]["active"] is False
    assert stated["layer.agent_activation"]["decision"] is None
    assert {(row["position"], row["operation"]) for row in relay_lap["satisfied"]} >= {("experiment", "L0")}
    assert "layer_driver_handoff_failed" not in [event for event, _ in host.journal.events]
    coordinator.close()
