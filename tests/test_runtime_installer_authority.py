from types import SimpleNamespace
import pytest
from rsiplat.agent_gate import AgentGateHandler
from rsiplat.compute.client import ComputeClient
from rsiplat.compute.gateway import PolicyGateway
from rsiplat.compute.lease import Requester, LeaseRejected
from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from rsiplat.compute.backend import BackendError
from test_rjob_rlaunch import FakeTransport


def test_agent_cannot_call_runtime_installer_even_with_valid_identifiers():
    gateway=SimpleNamespace(install_platform_runtime=lambda *a,**k: PolicyGateway.install_platform_runtime(gateway,*a,**k))
    client=ComputeClient(gateway,Requester.AGENT)
    with pytest.raises(LeaseRejected,match='Host-only'):
        client.install_platform_runtime('lease','/tmp/rsiplat-runtime-x.tar.gz','a'*64,'/opt/rsiplat-runtime-x')
    assert AgentGateHandler(None).handle({'op':'install_platform_runtime'})['ok'] is False


def test_installer_rejects_unscoped_paths_before_touching_worker(monkeypatch):
    backend=RjobRlaunchBackend(**rjob_site(transport=FakeTransport()))
    monkeypatch.setattr(backend,'_job',lambda _:object())
    with pytest.raises(BackendError,match='checksummed'):
        backend.install_platform_runtime('lease','/tmp/user.tar.gz','a'*64,'/etc/replacement')
