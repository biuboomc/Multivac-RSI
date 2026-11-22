"""Agent tools describe portable resources and Gate connections, not cluster control."""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.compute.backend import BackendError, Capabilities
from multivac_rsi.compute.lease import ExecResult, LeaseState, MachineEntry


@pytest.mark.parametrize("op", ["lease.wait", "lease.entry", "lease.connect"])
def test_agent_connection_metadata_keeps_physical_entry_on_host(op):
    entry = MachineEntry("control.internal", 2222, "physical-rjob-replica", "ssh", "lease-public")
    client = SimpleNamespace(wait=lambda *a, **k:LeaseState.READY, machine_entry=lambda *a, **k:entry,
        connect_exec=lambda *a, **k:ExecResult(0,"application output","",0))
    gate = AgentGateHandler(client, gateway=client)
    response = gate.handle({"op":op,"id":"lease-public","argv":["python","train.py"]})
    assert response["ok"]
    assert response["result"]["entry"] == {"protocol":"gate", "lease_id":"lease-public"}
    assert "rjob" not in json.dumps(response) and "control.internal" not in json.dumps(response)
    assert gate.host_handle({"op":op,"id":"lease-public","argv":["python","train.py"]})["result"]["entry"] == entry.to_dict()


def test_compute_backend_errors_do_not_expose_management_command():
    def fail(*a, **k):
        raise BackendError("rjob submit --charged-group private-group failed at /home/operator/.ssh/key")
    gate = AgentGateHandler(SimpleNamespace(wait=fail))
    response = gate.handle({"op":"lease.wait","id":"lease-public"})
    assert response["ok"] is False
    assert response["error"]["type"] == "BackendError"
    assert "rjob" not in json.dumps(response) and "/home" not in json.dumps(response)


def test_compatibility_view_exposes_capabilities_without_vendor_notes():
    caps = Capabilities(name="rjob-rlaunch", notes="rjob submit on control.internal", max_gpu_per_lease=1)
    view = SimpleNamespace(backend=caps, targets=[], features=[], resources={})
    response = AgentGateHandler(None, describe_view=lambda:view).handle({"op":"describe"})
    assert response["result"]["backend"]["max_gpu_per_lease"] == 1
    assert "rjob" not in json.dumps(response) and "control.internal" not in json.dumps(response)
