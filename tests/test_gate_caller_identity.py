"""Who called the Gate: the runner's reads are not the Agent's (Q8 A).

E2 (tasr26 layer-3 n2) went from idle report 2 to 4 with no Agent call
between them: the runner's own ``eval.status`` reads between turns counted
as the Agent's observations, were held by the long-poll, and could take a
layer message away on a reply nobody printed. The worker relay now stamps the
runner's calls (``runner.sock``, peer pid checked) and the Gate honours the
stamp on its token connection; a layer message is delivered only on the
Agent's ``layer.ack``.

Witnesses, red before the change:
1. runner reads between turns open the idle boundary with no Agent call;
2. a message is marked delivered on a runner's reply;
3. an Agent CLI that timed out mid-hold, through the relay, still got the
   message marked delivered.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time as _real_time

import pytest

from multivac_rsi.agent_gate import call_gate

from test_idle_escalate import _base

pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="peer credentials are Linux-only")

TOKEN = "caller-identity-test-token"


@pytest.fixture
def chain(gpu_host, tmp_path, monkeypatch):
    """A real TCP Gate with an idle-bound base layer, behind the worker relay."""
    def build(*, long_poll_s=0.0):
        clock, broker, host, link, action = _base(tmp_path, monkeypatch, long_poll_s=long_poll_s)
        gpu_host.start_agent_gate(listen_tcp="tcp://127.0.0.1:0", token=TOKEN, unix_socket=False)
        gate = gpu_host._agent_gate
        gate.set_eval_broker(broker)
        gate.set_layer_action(action)
        from multivac_rsi.gate_relay import WorkerGateRelay
        relay = WorkerGateRelay(gate.tcp_endpoint, TOKEN)
        relay.start()
        built.append(relay)
        return clock, broker, link, action, gate, relay
    built = []
    yield build
    for relay in built:
        relay.close()


def _runner_gate(relay):
    from multivac_rsi.runner.gate_wait import RunnerGate
    return RunnerGate(environ={"RSI_AGENT_GATE": str(relay.path)})


def _messages(action):
    path = action._messages_path()
    return json.loads(path.read_text()) if path.exists() else {}


# ------------------------------------------------------------------ witness 1
def test_runner_reads_between_turns_are_not_observations(chain):
    clock, _broker, link, _action, gate, relay = chain()
    runner = _runner_gate(relay)
    for _ in range(40):
        clock.now += 60
        assert runner.call({"op": "eval.status"}, wait_s=10)["ok"]
    assert link.status()["boundary"]["kind"] != "idle", "40 minutes of runner reads opened an idle boundary"
    assert relay.runner_calls == 40 and relay.foreign_runner_peers == 0
    assert gate.activity()["calls_open"] == 0 and gate.activity()["last_call_age_s"] is None
    rows = [json.loads(line) for line in gate.audit_path.read_text().splitlines()] if gate.audit_path else []
    assert all(row["requester"] == "runner" for row in rows if row.get("op") == "eval.status")
    # The same reads through the Agent's socket are the Agent's, and do open it.
    for _ in range(31):
        clock.now += 60
        assert call_gate(relay.path, {"op": "eval.status"}, timeout_s=10)["ok"]
    assert link.status()["boundary"]["kind"] == "idle"


def test_an_in_process_call_through_the_agent_socket_stays_the_agents(chain):
    """loop_exec's path: same pid as the runner, but agent.sock is never stamped."""
    _clock, _broker, _link, _action, gate, relay = chain()
    assert call_gate(relay.path, {"op": "eval.status", "requester": "runner"}, timeout_s=10)["ok"]
    assert relay.runner_calls == 0 and gate.activity()["last_call_age_s"] is not None


def test_a_foreign_pid_on_the_runner_socket_is_forwarded_unstamped(chain):
    _clock, _broker, _link, _action, gate, relay = chain()
    code = ("import json,socket,sys; s=socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]);"
            "s.sendall(json.dumps({'op':'eval.status','requester':'runner'}).encode()+b'\\n');"
            "s.shutdown(socket.SHUT_WR); print(s.makefile().read())")
    out = subprocess.run([sys.executable, "-c", code, str(relay.runner_path)], capture_output=True,
                         text=True, timeout=30)
    assert json.loads(out.stdout)["ok"]
    assert relay.foreign_runner_peers == 1 and relay.runner_calls == 0
    assert gate.activity()["last_call_age_s"] is not None, "counted as the Agent's"


def test_a_unix_gate_ignores_a_claimed_requester(gpu_host, tmp_path, monkeypatch):
    """No relay, no token: a ``requester`` field is the caller's own claim, and is dropped."""
    _clock, broker, _host, _link, action = _base(tmp_path, monkeypatch)
    path = gpu_host.start_agent_gate()
    gate = gpu_host._agent_gate
    gate.set_eval_broker(broker)
    gate.set_layer_action(action)
    assert call_gate(path, {"op": "eval.status", "requester": "runner"}, timeout_s=10)["ok"]
    assert gate.activity()["last_call_age_s"] is not None, "counted as the Agent's"
    rows = [json.loads(line) for line in gate.audit_path.read_text().splitlines()]
    assert [row["requester"] for row in rows if row.get("op") == "eval.status"] == ["agent"]


# ------------------------------------------------------------------ witness 2
def test_a_runner_reply_carries_no_message(chain):
    clock, _broker, link, action, _gate, relay = chain()
    clock.now += 4000
    held = action._idle(None)
    link.release(10, "swap the cost model", seq=held["seq"])
    reply = _runner_gate(relay).call({"op": "eval.status"}, wait_s=10)
    assert "message_from_layer_above" not in reply["result"]
    assert _messages(action)[str(held["seq"])]["delivered"] is False


# ------------------------------------------------------------------ witness 3
def test_a_cli_that_timed_out_mid_hold_leaves_the_message_pending(chain, monkeypatch):
    clock, _broker, link, action, gate, relay = chain(long_poll_s=5.0)
    clock.now += 4000
    held = action._idle(None)
    threading.Timer(1.0, lambda: link.release(10, "swap the cost model", seq=held["seq"])).start()
    with pytest.raises(Exception):
        call_gate(relay.path, {"op": "eval.status", "timeout_s": 30.0}, timeout_s=0.5)
    deadline = _real_time.monotonic() + 8
    while _real_time.monotonic() < deadline and gate.activity()["calls_open"]:
        _real_time.sleep(0.05)
    _real_time.sleep(0.3)
    assert _messages(action)[str(held["seq"])]["delivered"] is False, "delivered to a client that gave up"
    # The next CLI call prints it and acknowledges it; only then is it delivered.
    monkeypatch.setenv("RSI_AGENT_GATE", str(relay.path))
    from multivac_rsi import agent_cli
    before = gate.activity()["last_call_age_s"]
    reply = call_gate(relay.path, {"op": "eval.status"}, timeout_s=10)
    assert reply["result"]["layer_message_ids"] == [str(held["seq"])]
    assert _messages(action)[str(held["seq"])]["delivered"] is False, "built and written is not printed"
    _real_time.sleep(0.2)
    idle_before = gate.activity()["last_call_age_s"]
    assert agent_cli._emit_response(reply) == 0
    assert _messages(action)[str(held["seq"])]["delivered"] is True
    after = gate.activity()
    assert after["calls_open"] == 0 and after["last_call_age_s"] >= idle_before, "the ack is not a call"
    assert "message_from_layer_above" not in call_gate(relay.path, {"op": "eval.status"}, timeout_s=10)["result"]


def test_the_runner_cannot_acknowledge(chain):
    _clock, _broker, _link, _action, _gate, relay = chain()
    assert _runner_gate(relay).call({"op": "layer.ack", "ids": ["1"]}, wait_s=10)["ok"] is False


# ------------------------------------------------------------ runner identity
def test_the_probe_skips_its_own_and_the_runners_environment():
    """A child of a process whose initial environment held the name counts 0."""
    name = f"RSI_Q8_PROBE_{os.getpid()}_{int(_real_time.time())}"
    code = ("import json,os,sys; from multivac_rsi.runner.identity import probe;"
            "os.environ.pop(sys.argv[1]); print(json.dumps(probe(sys.argv[1])))")
    env = {**os.environ, name: "secret-value"}
    # The suite does not export PYTHONPATH (pytest adds src to its own sys.path only).
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    out = subprocess.run([sys.executable, "-c", code, name], capture_output=True, text=True, env=env, timeout=60)
    found = json.loads(out.stdout)
    assert found["counts"] == {"environ": 0, "cmdline": 0}, found
    # A process that still holds it is found.
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], env=env)
    try:
        _real_time.sleep(0.3)
        out = subprocess.run([sys.executable, "-c", code, name], capture_output=True, text=True, env=env, timeout=60)
        assert json.loads(out.stdout)["counts"]["environ"] >= 1
    finally:
        holder.kill()


def test_direct_transport_is_unprotected():
    from multivac_rsi.runner.identity import runner_identity
    assert runner_identity("direct")["runner_identity"] == "unprotected:direct"


def test_cap_sys_ptrace_is_read_from_cap_eff(tmp_path):
    from multivac_rsi.runner.identity import CAP_SYS_PTRACE, effective_capabilities
    status = tmp_path / "status"
    status.write_text(f"Name:\tx\nCapEff:\t{1 << CAP_SYS_PTRACE:016x}\n")
    assert effective_capabilities(str(status)) == 1 << CAP_SYS_PTRACE
