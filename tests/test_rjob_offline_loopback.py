import sys
from types import ModuleType

import pytest

from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend, _NO_SERVICE_ACCOUNT_SUBMIT
from rjob_site import rjob_site
from test_rjob_rlaunch import FakeTransport


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize('capabilities', [[], ['SYS_ADMIN']])
def test_sdk_bootstrap_capability_is_explicit_and_preserves_token_isolation(monkeypatch, enabled, capabilities):
    struct, entry = ModuleType("brainpp.rjob.struct"), ModuleType("brainpp.rjob.__main__")
    class Job:
        def to_k8s_template(self, *args):
            return {"spec": {"taskSpecs": {"t0": {"template": {"spec": {"containers": [{"image": "fixed"}]}}}}}}
    output = []
    struct.Job = Job
    entry.main = lambda: output.append(Job().to_k8s_template())
    monkeypatch.setitem(sys.modules, "brainpp.rjob.struct", struct)
    monkeypatch.setitem(sys.modules, "brainpp.rjob.__main__", entry)
    program = _NO_SERVICE_ACCOUNT_SUBMIT.replace("OFFLINE_LOOPBACK = False", "OFFLINE_LOOPBACK = True", 1) if enabled else _NO_SERVICE_ACCOUNT_SUBMIT
    program = program.replace('BOOTSTRAP_CAPABILITIES = []', 'BOOTSTRAP_CAPABILITIES = '+repr(capabilities), 1)
    exec(program, {})
    pod = output[0]["spec"]["taskSpecs"]["t0"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    container = pod["containers"][0]
    assert container["image"] == "fixed"
    assert container.get("securityContext", {}).get("capabilities", {}).get("add", []) == capabilities+(["NET_ADMIN"] if enabled else [])


def test_loopback_requires_controlled_network_and_boolean_config():
    with pytest.raises(ValueError, match="boolean"):
        RjobRlaunchBackend(**rjob_site(offline_loopback="true"))
    with pytest.raises(ValueError, match="enforced"):
        RjobRlaunchBackend(**rjob_site(offline_loopback=True))
    backend = RjobRlaunchBackend(**rjob_site(enforce_network_policy=True, offline_loopback=True))
    assert backend.capabilities().offline_loopback
    assert backend.supports("offline_loopback")
    assert not RjobRlaunchBackend(**rjob_site()).capabilities().offline_loopback
    assert not RjobRlaunchBackend(**rjob_site()).supports("offline_loopback")


def test_capability_patch_is_only_used_by_selected_submit():
    transport = FakeTransport()
    backend = RjobRlaunchBackend(**rjob_site(transport=transport, enforce_network_policy=True, offline_loopback=True))
    backend._run_rjob(["submit", "--gpu=0"], timeout_s=30, offline_loopback=True)
    assert "OFFLINE_LOOPBACK = True" in transport.wire_calls[-1][2]
    backend._run_rjob(["get", "owned-job"], timeout_s=30)
    assert transport.wire_calls[-1] == ["rjob", "get", "owned-job"]


@pytest.mark.parametrize('value', [None, 'SYS_ADMIN', ['SYS_ADMIN','SYS_ADMIN'], ['SYS_PTRACE'], [{}]])
def test_invalid_bootstrap_capabilities_rejected_before_submission(value):
    with pytest.raises(ValueError, match='bootstrap capabilities'):
        RjobRlaunchBackend(**rjob_site(worker_bootstrap_capabilities=value))


def test_configured_bootstrap_capabilities_are_private_sdk_configuration():
    transport = FakeTransport()
    backend = RjobRlaunchBackend(**rjob_site(transport=transport, worker_bootstrap_capabilities=['SYS_ADMIN']))
    backend._run_rjob(['submit','--gpu=0'], timeout_s=30)
    assert 'BOOTSTRAP_CAPABILITIES = ["SYS_ADMIN"]' in transport.wire_calls[-1][2]
    # Detached sessions give tracked executions; nothing here retains a resource.
    assert backend.capabilities().tracked_executions and not backend.capabilities().retained_resources
    with pytest.raises(ValueError, match='no service account'):
        RjobRlaunchBackend(**rjob_site(worker_bootstrap_capabilities=['SYS_ADMIN'],automount_service_account_token=True))
