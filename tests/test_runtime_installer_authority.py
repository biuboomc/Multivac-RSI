from types import SimpleNamespace
import pytest
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.gateway import PolicyGateway
from multivac_rsi.compute.lease import Requester, LeaseRejected
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rjob_site import rjob_site
from multivac_rsi.compute.backend import BackendError
from test_rjob_rlaunch import FakeTransport


def test_agent_cannot_call_runtime_installer_even_with_valid_identifiers():
    gateway=SimpleNamespace(install_platform_runtime=lambda *a,**k: PolicyGateway.install_platform_runtime(gateway,*a,**k))
    client=ComputeClient(gateway,Requester.AGENT)
    with pytest.raises(LeaseRejected,match='Host-only'):
        client.install_platform_runtime('lease','/tmp/multivac-rsi-runtime-x.tar.gz','a'*64,'/opt/multivac-rsi-runtime-x')
    assert AgentGateHandler(None).handle({'op':'install_platform_runtime'})['ok'] is False


def test_installer_rejects_unscoped_paths_before_touching_worker(monkeypatch):
    backend=RjobRlaunchBackend(**rjob_site(transport=FakeTransport()))
    monkeypatch.setattr(backend,'_job',lambda _:object())
    with pytest.raises(BackendError,match='checksummed'):
        backend.install_platform_runtime('lease','/tmp/user.tar.gz','a'*64,'/etc/replacement')
