"""The Agent session's progress deadline, and why it belongs to the session.

A wall says how long a command may take. It cannot say that a command has
stopped working: `ac001-val-ai4ai-double-20261107a` held a lease for 7h26m
after its channel went quiet, inside a wall that had not expired. The missing
signal is progress, observed above the transport as bytes arriving from the
command -- and it only became usable once a session started writing a
heartbeat line at every point where it waits rather than works
(``multivac_rsi.runner.session_liveness``), because before that a healthy session
waiting on a child run looked exactly like a stuck one.

So the deadline is per execution, not per lease and not per backend: a
training step on the same unit may legitimately be silent for an hour.
"""
import pytest

from multivac_rsi.agent_cpu import run_agent_cpu_worker
from multivac_rsi.agent_process import AgentDriverSpec, AgentProcessSpec
from multivac_rsi.compute.backend import Capabilities
from multivac_rsi.compute.lease import LeaseRejected
from multivac_rsi.host import Host
from tests.fakes import TEST_RUNNER_IMAGE, FakeGpuBackend


def _spec(**over):
    raw = {"harness": "dsh", "driver": {"kind": "openai_compatible", "base_url": "https://g/v1",
                                        "model": "m", "api_key_env": "K"}}
    raw.update(over)
    return AgentProcessSpec.from_mapping(raw)


# ---------------------------------------------------------------- declaration

def test_a_backend_declares_nothing_by_default():
    """So a backend that cannot observe progress cannot silently accept a bound."""
    assert Capabilities(name="x").exec_inactivity_bound is False


def test_the_agent_block_carries_the_number():
    assert _spec().inactivity_timeout_s is None
    assert _spec(inactivity_timeout_s=600).inactivity_timeout_s == 600


@pytest.mark.parametrize("bad", [0, -1, 7200, 9000, 600.0, "600", True])
def test_a_bound_outside_the_wall_or_not_an_integer_is_refused(bad):
    """It is a deadline inside timeout_s, so it cannot be 0, negative or >= the wall."""
    with pytest.raises(ValueError, match="inactivity_timeout_s"):
        _spec(inactivity_timeout_s=bad)


def test_a_run_configuration_may_set_it():
    from multivac_rsi.run_config import _fields
    _fields({"inactivity_timeout_s": 600}, ("inactivity_timeout_s",), "agent")
    with pytest.raises(ValueError, match="unknown fields"):
        _fields({"inactivity_timeout_sec": 600}, ("inactivity_timeout_s",), "agent")


# ------------------------------------------------------------------- gateway

def _host(tmp_path, *, bound: bool):
    from tests.conftest import make_task
    backend = FakeGpuBackend(inactivity_bound=bound)
    return Host.create(make_task(strict=True, train_gpu=1), backend, tmp_path / "run",
                       secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"}), backend


def test_a_bound_is_refused_on_a_backend_that_does_not_declare_it(tmp_path):
    """Refused, not dropped: a caller who asked and silently did not get it
    would wait the whole wall on a unit that stopped working."""
    host, backend = _host(tmp_path, bound=False)
    try:
        with pytest.raises(LeaseRejected, match="exec_inactivity_bound"):
            run_agent_cpu_worker(host.host_compute(), harness="dsh", prompt="p", timeout_s=60,
                                 image=TEST_RUNNER_IMAGE, session_inactivity_timeout_s=30)
    finally:
        host.close()


def test_the_refusal_names_the_backend(tmp_path):
    host, backend = _host(tmp_path, bound=False)
    try:
        with pytest.raises(LeaseRejected, match="fake-gpu"):
            run_agent_cpu_worker(host.host_compute(), harness="dsh", prompt="p", timeout_s=60,
                                 image=TEST_RUNNER_IMAGE, session_inactivity_timeout_s=30)
    finally:
        host.close()


def test_without_a_bound_the_keyword_is_not_passed_at_all(tmp_path):
    """Every backend written before this argument existed keeps working."""
    host, backend = _host(tmp_path, bound=False)
    try:
        res = run_agent_cpu_worker(host.host_compute(), harness="dsh", prompt="p", timeout_s=60,
                                   image=TEST_RUNNER_IMAGE)
        assert res.exit_code == 0
        assert set(backend.exec_inactivity) == {0}
    finally:
        host.close()


# -------------------------------------------------------------- the scoping

def test_only_the_session_execution_carries_the_bound(tmp_path):
    """The staging and diagnostic commands on the same lease are not sessions
    and do not heartbeat, so a deadline on them would condemn healthy work."""
    host, backend = _host(tmp_path, bound=True)
    try:
        res = run_agent_cpu_worker(host.host_compute(), harness="dsh", prompt="p", timeout_s=60,
                                   image=TEST_RUNNER_IMAGE, session_inactivity_timeout_s=30)
        assert res.exit_code == 0
    finally:
        host.close()
    assert 30 in backend.exec_inactivity, backend.exec_inactivity
    assert backend.exec_inactivity.count(30) == 1, backend.exec_inactivity
    assert set(backend.exec_inactivity) <= {0, 30}, backend.exec_inactivity


# ------------------------------------------------------------------ transport

def test_the_channel_target_receives_the_number():
    """The deadline lands where the bytes are read, not on the lease."""
    from multivac_rsi.compute.ssh_channel import SshTarget
    assert SshTarget(host="h", user="root").inactivity_timeout_s == 0
    assert SshTarget(host="h", user="root", inactivity_timeout_s=600).inactivity_timeout_s == 600


def test_the_bound_reaches_the_target_through_the_confinement_wrapper(monkeypatch):
    """The channel ``exec`` obtains is confined, and a ConfinedSshChannel has
    no target of its own.

    Every stub of ``_channel_for`` in this suite returns a bare
    SshSessionChannel, which has one -- so the suite stayed green while every
    real run raised AttributeError reading ``ch.target``. The deadline has to
    be set on the channel that owns the target, not on the one returned.
    """
    from rjob_site import rjob_site
    from multivac_rsi.compute.backend import ExecResult
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    from multivac_rsi.compute.ssh_channel import ConfinedSshChannel, SshSessionChannel, SshTarget

    inner = SshSessionChannel(SshTarget(host="h", user="root"))
    ran = []
    monkeypatch.setattr(inner, "run",
                        lambda argv, timeout_s, **kw: (ran.append(list(argv)), ExecResult(0, "", "", 0.0))[1])
    monkeypatch.setattr(inner, "close", lambda: None)
    confined = ConfinedSshChannel(inner, "/usr/bin/python3", {}, "pass")
    assert not hasattr(confined, "target"), "the wrapper is what makes the unwrapping necessary"

    backend = RjobRlaunchBackend(**rjob_site(enable_sshd=True))
    monkeypatch.setattr(backend, "_job", lambda h: object())
    monkeypatch.setattr(backend, "_wait_running", lambda job: None)
    monkeypatch.setattr(backend, "_channel_for", lambda job: confined)
    result = backend.exec("rjob-x", ["true"], {}, 10, inactivity_timeout_s=600)

    assert result.exit_code == 0
    assert inner.target.inactivity_timeout_s == 600
    assert ran, "the command still ran on the confined channel"


def test_rjob_declares_the_capability_only_with_a_session_channel():
    """Without sshd there is no channel whose bytes could be observed, so the
    capability must follow enable_sshd rather than being asserted flatly."""
    from rjob_site import rjob_site
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    with_sshd = RjobRlaunchBackend(**rjob_site(enable_sshd=True))
    without = RjobRlaunchBackend(**rjob_site(enable_sshd=False))
    assert with_sshd.capabilities().exec_inactivity_bound is True
    assert without.capabilities().exec_inactivity_bound is False


def test_rjob_refuses_a_bound_it_has_no_channel_for():
    """A backend that declared False must raise rather than drop the deadline."""
    from rjob_site import rjob_site
    from multivac_rsi.compute.backend import BackendError
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
    backend = RjobRlaunchBackend(**rjob_site(enable_sshd=False))
    with pytest.raises(BackendError, match="session channel"):
        backend.exec("rjob-nonexistent", ["true"], {}, 10, inactivity_timeout_s=30)


def test_an_interactive_channel_refuses_a_deadline_it_would_drop(tmp_path):
    """The channel's commands go through the caller's own channel, whose target
    already carries the deadline, so accepting one here would report a bound
    that nothing applies -- and the refusal comes before the channel lookup, so
    an unknown channel cannot mask it."""
    from multivac_rsi.compute.backend import BackendError
    from multivac_rsi.compute.device_runtime import ComputeDeviceRuntime
    from multivac_rsi.compute.backend import ExecResult

    class _Channel:
        def __init__(self):
            self.calls = []

        def run(self, argv, timeout_s, **kw):
            self.calls.append((list(argv), timeout_s, kw))
            return ExecResult(0, "", "", 0.0)

        def close(self):
            pass

    device = ComputeDeviceRuntime("compute:test", FakeGpuBackend(inactivity_bound=True))
    device.adopt_resource("unit-1", lease_id="lease-000000000000", role="worker")
    channel = _Channel()
    channel_id = device.register_channel("unit-1", channel)
    base = {"handle": "unit-1", "argv": ["true"], "env": {}, "timeout_s": 10,
            "channel": channel_id}
    with pytest.raises(BackendError, match="channel's own target"):
        device.call("compute.exec", dict(base, inactivity_timeout_s=30))
    assert channel.calls == [], "the refusal must come before the channel runs anything"
    device.call("compute.exec", dict(base))
    assert len(channel.calls) == 1
