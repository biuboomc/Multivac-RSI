"""Status refresh preserves live resource identity across failed observations."""
import time
import threading

import pytest

from conftest import make_task
from fakes import FakeGpuBackend
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.compute.backend import BackendError, BackendObservationError, BackendState
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Requester, Role, LeaseRejected
from multivac_rsi.host import Host


def spec():
    return LeaseSpec(role=Role.TRAIN,image='registry.example/test@sha256:'+'a'*64,gpu=1,timeout_s=60)


def open_host(tmp_path,*,queue_polls=3):
    backend=FakeGpuBackend(queue_polls=queue_polls)
    return Host.create(make_task(strict=False),backend,tmp_path/'run')


def test_state_polling_advances_pending_resource_without_wait_or_reprovision(tmp_path):
    host=open_host(tmp_path)
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        handle=host.gateway._live[lease].handle
        assert client.state(lease)==LeaseState.PROVISIONING
        assert client.state(lease)==LeaseState.READY
        assert host.gateway._live[lease].handle==handle
        assert len(host.backend.provisioned)==1
        assert client.exec(lease,['python','train.py'],timeout_s=5).exit_code==0
    finally:host.close()


def test_first_observation_failure_still_returns_accepted_lease(tmp_path,monkeypatch):
    host=open_host(tmp_path)
    original=host.backend.status
    def unavailable(handle):raise BackendError('private scheduler diagnostic')
    monkeypatch.setattr(host.backend,'status',unavailable)
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        handle=host.gateway._live[lease].handle
        assert handle is not None
        assert host.gateway._live[lease].rec.state==LeaseState.PROVISIONING
        assert host.backend.units[handle].state!=BackendState.GONE
        with pytest.raises(BackendObservationError):client.state(lease)
        monkeypatch.setattr(host.backend,'status',original)
        assert client.wait(lease,timeout_s=1)==LeaseState.READY
        assert len(host.backend.provisioned)==1
        assert host.gateway._live[lease].handle==handle
    finally:host.close()


def test_wait_recovers_same_handle_after_transient_observation(tmp_path,monkeypatch):
    host=open_host(tmp_path,queue_polls=2)
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        handle=host.gateway._live[lease].handle
        original=host.backend.status
        count=[0]
        def status(candidate):
            assert candidate==handle
            count[0]+=1
            if count[0]==1:raise BackendError('observation timed out')
            return original(candidate)
        monkeypatch.setattr(host.backend,'status',status)
        assert client.wait(lease,timeout_s=1)==LeaseState.READY
        assert count[0]==2 and len(host.backend.provisioned)==1
    finally:host.close()


def test_persistent_observation_failure_deadline_keeps_resource_and_gate_reports_retryable(tmp_path,monkeypatch):
    host=open_host(tmp_path,queue_polls=20)
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        handle=host.gateway._live[lease].handle
        def unavailable(candidate):raise BackendError('private-job-name private-credential')
        monkeypatch.setattr(host.backend,'status',unavailable)
        with pytest.raises(BackendObservationError,match='same lease retained'):
            host.gateway.wait(lease,timeout_s=.03,poll_s=.01,requester=Requester.AGENT)
        assert host.gateway._live[lease].rec.state==LeaseState.PROVISIONING
        assert host.backend.units[handle].state!=BackendState.GONE
        response=AgentGateHandler(client,gateway=host.gateway).handle({'op':'lease.state','id':str(lease)})
        assert response['ok'] is False
        assert response['error']['code']=='observation_unavailable'
        assert response['error']['retryable'] is True and response['error']['lease_retained'] is True
        assert 'private-job-name' not in str(response) and 'private-credential' not in str(response)
    finally:host.close()


def test_observed_preemption_is_terminal_but_terminal_state_never_repolls(tmp_path,monkeypatch):
    host=open_host(tmp_path,queue_polls=0)
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        handle=host.gateway._live[lease].handle
        host.backend.preempt(handle)
        assert client.state(lease)==LeaseState.FAILED
        def unexpected(*args):raise AssertionError('terminal resource must not be re-observed')
        monkeypatch.setattr(host.backend,'status',unexpected)
        assert client.state(lease)==LeaseState.FAILED
    finally:host.close()


def test_lease_deadline_is_enforced_even_without_wait(tmp_path,monkeypatch):
    host=open_host(tmp_path,queue_polls=0)
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        handle=host.gateway._live[lease].handle
        host.gateway._live[lease].ready_deadline=time.monotonic()-1
        def unexpected(*args):raise AssertionError('expired lease should not poll before release')
        monkeypatch.setattr(host.backend,'status',unexpected)
        assert client.state(lease)==LeaseState.TIMEOUT
        assert host.backend.units[handle].state==BackendState.GONE
    finally:host.close()


def test_authorization_precedes_backend_observation(tmp_path,monkeypatch):
    host=open_host(tmp_path,queue_polls=0)
    try:
        lease=host.host_compute().request(spec())
        def unexpected(*args):raise AssertionError('unauthorized query reached backend')
        monkeypatch.setattr(host.backend,'status',unexpected)
        with pytest.raises(LeaseRejected,match='owner=host'):
            host.agent_context().compute.state(lease)
    finally:host.close()


def test_busy_execution_returns_observation_error_without_blocking_or_replacing(tmp_path):
    host=open_host(tmp_path,queue_polls=0)
    acquired=threading.Event()
    release=threading.Event()
    worker=None
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        live=host.gateway._live[lease]
        def active_operation():
            with live.lock:
                acquired.set()
                release.wait(timeout=3)
        worker=threading.Thread(target=active_operation)
        worker.start();assert acquired.wait(timeout=1)
        with pytest.raises(BackendObservationError,match='busy'):
            client.state(lease)
        assert len(host.backend.provisioned)==1
        release.set();worker.join(timeout=1)
        assert client.state(lease)==LeaseState.READY
    finally:
        release.set()
        if worker is not None:worker.join(timeout=3)
        host.close()


def test_ready_status_queries_do_not_extend_the_lease_deadline(tmp_path):
    host=open_host(tmp_path,queue_polls=0)
    try:
        client=host.agent_context().compute
        lease=client.request(spec())
        deadline=host.gateway._live[lease].ready_deadline
        assert client.state(lease)==LeaseState.READY
        assert host.gateway._live[lease].ready_deadline==deadline
    finally:host.close()


def test_rjob_status_failure_is_not_a_successful_cached_running_state(monkeypatch):
    from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend,_Job
    from rjob_site import rjob_site
    backend=RjobRlaunchBackend(**rjob_site())
    job=_Job('owned-test-handle','lease-test',time.time(),'test-image',0)
    job.state=BackendState.RUNNING
    backend._jobs[job.job_name]=job
    def unavailable(*args):raise BackendError('scheduler observation timeout')
    monkeypatch.setattr(backend,'_refresh',unavailable)
    with pytest.raises(BackendObservationError):backend.status(job.job_name)
    assert job.state==BackendState.RUNNING and not job.destroyed
