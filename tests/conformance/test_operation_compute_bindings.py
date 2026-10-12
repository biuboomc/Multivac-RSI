"""Original operation/resource links before real CPU dispatch; no ML claims."""
import json,sys
import pytest
from conftest import make_task
from test_tracked_execution_conformance import TrackingBackend
from rsiplat.host import Host
from rsiplat.operation_evidence import OperationEvidence
from rsiplat.operation_compute import OperationComputeBindings
from rsiplat.compute.lease import LeaseSpec,Role
from rsiplat.compute.backend import BackendObservationError
from rsiplat.service_execution import ServiceExecutionPolicy
from rsiplat.service_receipts import ReceiptCapture


@pytest.fixture
def owned(tmp_path):
    backend=TrackingBackend(tmp_path/'units')
    host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    root=host.run_dir/'control/operation';root.mkdir()
    evidence=OperationEvidence(kind='custom',root=root,authority={'run':host.authority.fingerprint})
    ref=host.artifacts.add_text('fixture','input.txt')
    sha=evidence.commit('job','a'*64,{'purpose':'CPU conformance'},{'input':ref})
    _,capture=host.agent_context().train.with_receipt_capture()
    capture.bind_operation(evidence,'job',sha,host.trajectory_journal())
    try:yield host,backend,capture,evidence,sha
    finally:backend.pool.shutdown(wait=True);host.close()


def test_links_are_ledger_bound_before_provision_and_execution(owned,monkeypatch,tmp_path):
    host,backend,capture,evidence,sha=owned
    provision=backend.provision;begin=backend.begin_execution
    def allocate(resolved):
        links=capture.bindings.project()
        assert len(links)==1 and links[0]['lease_id']==resolved.id
        assert any(entry.data.get('operation_compute')==links[0] for entry in host.ledger)
        return provision(resolved)
    def execute(resource,request):
        links=capture.bindings.project()
        assert links[-1]['phase']=='execution_request' and links[-1]['request_id']==request.request_id
        assert any(entry.data.get('operation_compute')==links[-1] for entry in host.ledger)
        return begin(resource,request)
    monkeypatch.setattr(backend,'provision',allocate);monkeypatch.setattr(backend,'begin_execution',execute)
    compute=capture.compute;lease=compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0))
    compute.wait(lease,'READY',2);backend.lose_ack=True
    counter='/job/counter.txt'
    script="from pathlib import Path\nimport sys\np=Path(sys.argv[1]);p.write_text(str(int(p.read_text())+1) if p.exists() else '1')\nprint('original')"
    result=ServiceExecutionPolicy('tracked',.01).execute(compute,lease,[sys.executable,'-c',script,counter],30,env={'TEST_SECRET':'private-marker'})
    assert result.stdout.strip()=='original' and backend.starts==1
    assert host.artifacts.resolve(compute.get(lease,counter)).read_text()=='1'
    compute.release(lease)
    refs=capture.project()['compute_bindings']
    records=OperationComputeBindings(evidence,'job',sha).load(refs,host.ledger)
    assert len(records)==2 and records[1]['resource_binding_sha256']==refs[0]['sha256']
    assert records[1]['payload']['request_sha256']==backend.entries[next(iter(backend.entries))][0].request_sha256
    text=''.join(path.read_text() for path in (root_path(evidence)/'compute').rglob('*.json'))
    assert 'private-marker' not in text and script not in text
    monitor=(host.run_dir/'monitor_trajectory.jsonl').read_text()
    assert refs[0]['sha256'] in monitor and refs[1]['sha256'] in monitor


def root_path(evidence):return evidence.control_directory_for('job')


@pytest.mark.parametrize('mutation',['tamper','missing','orphan','owner','inventory'])
def test_corrupt_or_unanchored_bindings_cannot_load(owned,mutation):
    host,_,capture,evidence,sha=owned
    lease=capture.compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0))
    refs=capture.bindings.project();folder=root_path(evidence)/'compute'/lease
    if mutation=='tamper':(folder/'lease.json').write_text('{}')
    elif mutation=='missing':(folder/'lease.json').unlink()
    elif mutation=='orphan':(folder/'extra.json').write_text('{}')
    elif mutation=='owner':refs[0]['job_id']='other'
    else:refs=[]
    with pytest.raises(ValueError):OperationComputeBindings(evidence,'job',sha).load(refs,host.ledger)


def test_admission_publication_failure_prevents_allocation(owned,monkeypatch):
    host,backend,capture,_,_=owned
    def fail(payload):raise OSError('private evidence unavailable')
    monkeypatch.setattr(capture.bindings,'lease_requested',fail)
    with pytest.raises(OSError):capture.compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0))
    assert not backend._units and not host.gateway._live


def test_execution_binding_failure_blocks_command_and_retry(owned,monkeypatch):
    _,backend,capture,_,_=owned
    compute=capture.compute;lease=compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));compute.wait(lease,'READY',2)
    def fail(payload):raise OSError('execution evidence unavailable')
    monkeypatch.setattr(capture.bindings,'execution_requested',fail)
    with pytest.raises(OSError):compute.begin_execution(lease,'one',[sys.executable,'-c','print(1)'],10)
    with pytest.raises(BackendObservationError):compute.begin_execution(lease,'one',[sys.executable,'-c','print(1)'],10)
    assert backend.starts==0


def test_one_operation_can_bind_two_leases_with_same_command_id(owned):
    host,backend,capture,evidence,sha=owned
    compute=capture.compute
    for _ in range(2):
        lease=compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));compute.wait(lease,'READY',2)
        argv=[sys.executable,'-c','print(1)']
        ServiceExecutionPolicy('tracked',.01).execute(compute,lease,argv,30)
        compute.begin_execution(lease,'service-command',argv,30)
        compute.release(lease)
    refs=capture.project()['compute_bindings']
    records=OperationComputeBindings(evidence,'job',sha).load(refs,host.ledger)
    assert len(records)==4 and len({record['lease_id'] for record in records})==2 and backend.starts==2


def test_terminal_operation_cannot_graft_another_lease_receipt(owned):
    host,_,capture,evidence,sha=owned
    lease=capture.compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));capture.compute.release(lease)
    compute=host.agent_context().compute
    other=compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0));receipt=compute.release(other)
    rogue=ReceiptCapture(None);rogue.record(receipt)
    state={'job_id':'job','state':'failed','binding_sha256':'a'*64,'manifest_sha256':sha,
           **rogue.project(),'compute_bindings':capture.bindings.project()}
    state['terminal_sha256']=evidence.seal_terminal('job',sha,state,[])
    (root_path(evidence)/'state.json').write_text(json.dumps(state))
    with pytest.raises(ValueError,match='operation lease binding'):
        evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)
