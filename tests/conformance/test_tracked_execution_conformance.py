"""Real CPU command fixture behind the optional backend execution contract."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
import time
import pytest
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.execution import ExecutionRequest,ExecutionHandle,ExecutionObservation,TrackedExecutions
from multivac_rsi.compute.lease import LeaseSpec,Role,Requester,LeaseRejected
from multivac_rsi.host import Host
from conftest import make_task


class TrackingBackend(LocalProcessBackend):
    """Explicit protocol fixture; service retains identity, not a production adapter."""
    def __init__(self,root):
        super().__init__(root);self.entries={};self.pool=ThreadPoolExecutor(max_workers=2)
        self.starts=0;self.lose_ack=False;self.fail_observation=False
    def capabilities(self):return replace(super().capabilities(),tracked_executions=True)
    def begin_execution(self,resource,request):
        key=(resource,request.request_id)
        if key not in self.entries:
            self.starts+=1
            handle=ExecutionHandle('execution-'+str(self.starts),request.sha256)
            future=self.pool.submit(self.exec,resource,list(request.argv),dict(request.env),request.timeout_s)
            self.entries[key]=(handle,future)
        handle=self.entries[key][0]
        if handle.request_sha256!=request.sha256:raise ValueError('changed request')
        if self.lose_ack:
            self.lose_ack=False;raise BackendObservationError('start acknowledgment lost')
        return handle
    def lookup_execution(self,resource,request_id):
        entry=self.entries.get((resource,request_id));return entry[0] if entry else None
    def observe_execution(self,resource,handle):
        if self.fail_observation:raise BackendObservationError('temporary observation failure')
        entry=next((entry for (key,_),entry in self.entries.items() if key==resource and entry[0]==handle),None)
        if entry is None:raise BackendObservationError('unknown execution')
        return ExecutionObservation(handle,'completed',entry[1].result()) if entry[1].done() else ExecutionObservation(handle,'running')
    def cancel_execution(self,resource,handle):return self.observe_execution(resource,handle)


@pytest.fixture
def tracked(tmp_path):
    backend=TrackingBackend(tmp_path/'units');host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    client=host.agent_context().compute
    lease=client.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0,cpu=1,mem_gb=1));client.wait(lease,'READY',2)
    resource=host.gateway._live[lease].handle
    counter=backend.workdir(resource)/'job/counter';release=backend.workdir(resource)/'job/release'
    counter.parent.mkdir(parents=True,exist_ok=True)
    script='''from pathlib import Path
import sys,time
counter,release=map(Path,sys.argv[1:])
counter.parent.mkdir(parents=True,exist_ok=True)
counter.write_text(str(int(counter.read_text())+1) if counter.exists() else '1')
while not release.exists():time.sleep(.01)
print('original result')
'''
    argv=[sys.executable,'-c',script,'/job/counter','/job/release']
    try:yield host,client,backend,lease,resource,argv,counter,release
    finally:
        release.parent.mkdir(parents=True,exist_ok=True);release.write_text('finish');backend.pool.shutdown(wait=True);host.close()


def wait_counter(path):
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        if path.exists() and path.read_text()=='1':return
        time.sleep(.01)
    raise AssertionError('original command did not publish its counter')


def test_lost_start_ack_and_fresh_tracker_only_observe_original_cpu_execution(tracked):
    host,client,backend,lease,resource,argv,counter,release=tracked
    backend.lose_ack=True
    with pytest.raises(BackendObservationError):client.begin_execution(lease,'one',argv,30)
    wait_counter(counter)
    tracker=host.gateway._live[lease].execution_tracker
    snapshot=tracker.checkpoint()
    fresh=TrackedExecutions.restore(backend,resource,snapshot)
    assert fresh.observe('one').state=='running'
    assert client.begin_execution(lease,'one',argv,30)['request_id']=='one'
    assert backend.starts==1 and counter.read_text()=='1'
    backend.fail_observation=True
    with pytest.raises(BackendObservationError):fresh.observe('one')
    backend.fail_observation=False;release.write_text('finish')
    deadline=time.monotonic()+3
    while not fresh.observe('one').terminal and time.monotonic()<deadline:time.sleep(.01)
    observed=fresh.observe('one')
    assert observed.result.stdout.strip()=='original result'
    assert client.observe_execution(lease,'one').result==observed.result
    assert backend.starts==1 and counter.read_text()=='1'


def test_changed_request_or_overlapping_command_cannot_start_another_execution(tracked):
    _,client,backend,lease,_,argv,counter,_=tracked
    client.begin_execution(lease,'one',argv,30);wait_counter(counter)
    with pytest.raises(LeaseRejected):client.begin_execution(lease,'one',argv+['changed'],30)
    with pytest.raises(LeaseRejected):client.begin_execution(lease,'two',argv,30)
    with pytest.raises(LeaseRejected):client.exec(lease,[sys.executable,'-c','print(2)'],30)
    assert backend.starts==1


def test_unsupported_backend_and_host_lease_are_not_granted_to_agent(tmp_path,tracked):
    host,client,backend,_,_,argv,_,_=tracked
    lease=host.host_compute().request(LeaseSpec(Role.HEVAL,'cpu-label',60,gpu=0,cpu=1,mem_gb=1))
    host.host_compute().wait(lease,'READY',2)
    with pytest.raises(LeaseRejected):client.begin_execution(lease,'denied',argv,30)
    plain=Host.create(make_task(strict=False,train_gpu=0),LocalProcessBackend(tmp_path/'plain-units'),tmp_path/'plain-run')
    try:
        compute=plain.agent_context().compute
        own=compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));compute.wait(own,'READY',2)
        with pytest.raises(LeaseRejected,match='does not support'):compute.begin_execution(own,'denied',argv,30)
    finally:plain.close()
    assert backend.starts==0


def test_private_execution_checkpoint_contains_no_environment_or_command(tracked):
    host,client,backend,lease,resource,argv,_,release=tracked
    client.begin_execution(lease,'one',argv,30,env={'EXPLICIT_VALUE':'private-marker'})
    with pytest.raises(LeaseRejected):client.execution_checkpoint(lease)
    snapshot=host.host_compute().execution_checkpoint(lease)['tracker']
    import json
    assert 'private-marker' not in json.dumps(snapshot) and argv[2] not in json.dumps(snapshot)
    with pytest.raises(ValueError):TrackedExecutions.restore(backend,'different-resource',snapshot)
    release.write_text('finish')


def test_execution_binding_and_terminal_observation_cannot_change(tracked,monkeypatch):
    _,client,backend,lease,_,argv,counter,release=tracked
    client.begin_execution(lease,'one',argv,30);wait_counter(counter)
    original=backend.observe_execution
    def wrong(resource,handle):return ExecutionObservation(ExecutionHandle('other',handle.request_sha256),'running')
    monkeypatch.setattr(backend,'observe_execution',wrong)
    with pytest.raises(BackendObservationError):client.observe_execution(lease,'one')
    monkeypatch.setattr(backend,'observe_execution',original);release.write_text('finish')
    deadline=time.monotonic()+3
    while not client.observe_execution(lease,'one').terminal and time.monotonic()<deadline:time.sleep(.01)
    result=client.observe_execution(lease,'one')
    monkeypatch.setattr(backend,'observe_execution',lambda resource,handle:ExecutionObservation(handle,'running'))
    with pytest.raises(BackendObservationError):client.observe_execution(lease,'one')
    assert client.cancel_execution(lease,'one')==result
    assert backend.starts==1


def test_a_failed_transfer_during_a_tracked_execution_does_not_fail_the_lease(tracked, monkeypatch):
    """A detached session keeps its lease when an evidence pull cannot reach the unit."""
    from multivac_rsi.compute.backend import BackendError
    from multivac_rsi.compute.lease import LeaseState
    host, client, backend, lease, _, argv, counter, release = tracked
    client.begin_execution(lease, 'one', argv, 30)
    wait_counter(counter)
    def unreachable(*args, **kwargs):
        raise BackendError('copy_out: connection closed by remote host')
    monkeypatch.setattr(backend, 'copy_out', unreachable)
    with pytest.raises(BackendError):
        host.host_compute().get(lease, '/job/counter')
    assert host.gateway._live[lease].rec.state is not LeaseState.FAILED
    release.write_text('finish')
    deadline = time.monotonic() + 3
    while not client.observe_execution(lease, 'one').terminal and time.monotonic() < deadline:
        time.sleep(.01)
    assert client.observe_execution(lease, 'one').result.stdout.strip() == 'original result'
    # Once nothing tracked is running, a failed transfer goes through the
    # gateway's status queries (839db1da): the back-off is shortened here as in
    # tests/test_lease_outlives_backend_error.py, so no real 5-10-20 s sleeps.
    from multivac_rsi.budget import LedgerKind
    from multivac_rsi.compute.backend import BackendState
    host.gateway._transient_retry_first_delay_s = 0.01
    host.gateway._transient_retry_attempts = 3
    live = host.gateway._live[lease]
    # The unit is alive: the error reaches the caller, the lease stays READY,
    # and the ledger says the lease outlived it.
    with pytest.raises(BackendError, match='connection closed'):
        host.host_compute().get(lease, '/job/counter')
    assert live.rec.state is LeaseState.READY
    note, = [e for e in host.ledger.of_kind(LedgerKind.NOTE) if e.note == 'lease outlived a backend error']
    assert note.data['op'] == 'get' and note.data['outcome'].startswith('kept')
    # The unit is gone: the same failure fails the lease, and the reason says
    # how many status queries were made and what the last one saw.
    monkeypatch.setattr(backend, 'status', lambda handle: BackendState.EXITED)
    with pytest.raises(BackendError, match='connection closed'):
        host.host_compute().get(lease, '/job/counter')
    assert live.rec.state is LeaseState.FAILED
    assert '(after 1 status queries; last: exited)' in live.failure_reason
