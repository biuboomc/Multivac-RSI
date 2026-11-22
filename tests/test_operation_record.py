"""Committed records bind real CPU commands and verify sealed terminal receipts."""
import time
from types import SimpleNamespace
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.operation_record import OperationRecord
from multivac_rsi.service_receipts import ReceiptCapture
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.compute.lease import Role,LeaseSpec
from conformance.test_tracked_execution_conformance import TrackingBackend


def ready_lease(host, capture, *, role=Role.TRAIN, timeout_s=30):
    """A READY lease whose wall clock is not what the test is measuring.

    ``PolicyGateway._enforce_timeout`` runs on every gateway call and compares
    ``ready_deadline`` -- READY plus the spec's ``timeout_s`` -- against
    ``time.monotonic()``, transitioning the lease to TIMEOUT once it is past.
    These tests are about evidence, not about a lease expiring, and on a loaded
    machine they took longer than the 30 s they declared: the next gateway call
    then failed with "lease ... is TIMEOUT, not READY" instead of reaching the
    refusal under test (observed on ``rejects_tampering[command]``). The
    deadline is pushed a day out, so nothing here races the clock.
    """
    lease = capture.compute.request(LeaseSpec(role, 'cpu', timeout_s, gpu=0))
    capture.compute.wait(lease, 'READY', 30)  # a failsafe, not a measurement
    host.gateway._live[lease].ready_deadline = time.monotonic() + 86400
    return lease


@pytest.fixture
def operation(tmp_path):
    backend=TrackingBackend(tmp_path/'units');host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    root=host.run_dir/'control/managed';root.mkdir()
    evidence=OperationEvidence(kind='custom',root=root,authority={'run':host.authority.fingerprint})
    ref=host.artifacts.add_text('input','input.txt')
    record=OperationRecord(evidence=evidence,identifier='one',binding='a'*64,
        payload={'method':'Agent request'},inputs={'input':ref},artifacts=host.artifacts,journal=host.trajectory_journal())
    capture=ReceiptCapture(host.host_compute());record.bind_capture(capture)
    try:yield host,backend,evidence,record,capture
    finally:backend.pool.shutdown(wait=True);host.close()


@pytest.mark.parametrize('state',['completed','failed'])
def test_recorded_operation_verifies_fresh_terminal_and_original_resource(operation,state):
    host,backend,evidence,record,capture=operation
    assert evidence.active_snapshot('one',artifacts=host.artifacts)['state']['state']=='running'
    lease=ready_lease(host,capture)
    result=ServiceExecutionPolicy('tracked',.01).execute(capture.compute,lease,['python3','-c',"print('protocol command')"],10)
    assert result.ok and backend.starts==1
    capture.compute.release(lease)
    output=host.artifacts.add_text('output','output.txt')
    sha=record.finish(capture,state=state,outputs=[output] if state=='completed' else [],fields={'custom_result':state})
    fresh=OperationEvidence(kind='custom',root=evidence.root,authority={'run':host.authority.fingerprint})
    snapshots=fresh.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)
    assert snapshots[0]['state']['terminal_sha256']==sha and snapshots[0]['state']['custom_result']==state
    assert len(snapshots[0]['state']['compute_bindings'])==2
    with pytest.raises(ValueError,match='already terminal'):record.finish(capture,state=state)


def test_record_cannot_replace_authority_or_implicitly_repeat(operation):
    host,_,evidence,record,capture=operation
    with pytest.raises(ValueError,match='cannot replace authority'):
        record.finish(capture,state='completed',fields={'compute_bindings':[]})
    with pytest.raises(FileExistsError):
        OperationRecord(evidence=evidence,identifier='one',binding='a'*64,payload={'new':'intent'},
            inputs={'input':host.artifacts.add_text('new','new.txt')},artifacts=host.artifacts,journal=host.trajectory_journal())
    with pytest.raises(ValueError,match='another authority'):
        record.finish(ReceiptCapture(host.host_compute()),state='completed')


def test_live_resource_cannot_be_sealed_as_terminal(operation):
    host,_,evidence,record,capture=operation
    lease=ready_lease(host,capture)
    with pytest.raises(ValueError,match='without release receipts'):record.finish(capture,state='completed')
    assert evidence.active_snapshot('one',artifacts=host.artifacts)['state']['state']=='running'
    capture.compute.release(lease)
    record.finish(capture,state='failed')
    assert evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)[0]['state']['state']=='failed'


def test_collected_output_survives_release_before_terminal_commit(operation):
    host,backend,evidence,record,capture=operation
    lease=ready_lease(host,capture)
    result=ServiceExecutionPolicy('tracked',.01).execute(capture.compute,lease,['python3','-c',"print('original')"],10)
    output=host.artifacts.add_text('collected weights fixture','output.txt')
    record.record_collection(capture,lease_id=lease,request_id='service-command',
        payload={'exit_code':result.exit_code},outputs=[output])
    with pytest.raises(ValueError,match='settlement'):
        OperationRecord.restore_collected(evidence=evidence,identifier='one',host=type('Resumed',(),{
            'resumed':True,'artifacts':host.artifacts,'budget':host.budget})())
    capture.compute.release(lease)
    resumed=Host.create(host.task,backend,host.run_dir,resume=True)
    try:
        restored,original,snapshot=OperationRecord.restore_collected(evidence=evidence,identifier='one',host=resumed)
        assert snapshot['collection']['outputs'][0]['sha256']==output.sha256
        assert original.project()==capture.project()
        restored.finish(original,state='completed',outputs=[output],fields={'collected_recovery':True})
        assert evidence.terminal_snapshots(artifacts=resumed.artifacts,ledger=resumed.ledger)[0]['state']['collected_recovery'] is True
        assert backend.starts==1
    finally:resumed.close()


@pytest.mark.parametrize('tamper',['digest','output','command'])
def test_collected_checkpoint_rejects_tampering(operation,tamper):
    import json
    host,_,evidence,record,capture=operation
    lease=ready_lease(host,capture)
    ServiceExecutionPolicy('tracked',.01).execute(capture.compute,lease,['python3','-c','pass'],10)
    output=host.artifacts.add_text('original','output.txt')
    record.record_collection(capture,lease_id=lease,request_id='service-command',payload={},outputs=[output])
    path=evidence.control_directory_for('one')/'collection.json'
    body=json.loads(path.read_text())
    if tamper=='digest':body['collection_sha256']='a'*64
    elif tamper=='output':body['collection']['outputs'][0]['sha256']='b'*64
    else:body['collection']['request_id']='different'
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError,match='identity or digest'):
        evidence.collection_snapshot('one',artifacts=host.artifacts,ledger=host.ledger)
    capture.compute.release(lease)


@pytest.mark.parametrize('state',['completed','failed'])
def test_sealed_terminal_repairs_interrupted_state_without_new_execution(operation,monkeypatch,state):
    host,backend,evidence,record,capture=operation
    lease=ready_lease(host,capture)
    ServiceExecutionPolicy('tracked',.01).execute(capture.compute,lease,['python3','-c','pass'],10)
    capture.compute.release(lease)
    output=host.artifacts.add_text('output','output.txt')
    def interrupted(*a):raise OSError('state publication interrupted')
    monkeypatch.setattr(record,'_persist',interrupted)
    with pytest.raises(OSError,match='publication interrupted'):
        record.finish(capture,state=state,outputs=[output] if state=='completed' else [])
    folder=evidence.control_directory_for('one')
    seal_before=(folder/'terminal.json').read_bytes()
    (folder/'record-state-interrupted.tmp').write_text('partial temp')
    with pytest.raises(ValueError,match='unfinished operation'):
        evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)
    resumed=Host.create(host.task,backend,host.run_dir,resume=True)
    try:
        ledger_before=resumed.ledger.path.read_bytes()
        restored,snapshot=OperationRecord.restore_sealed(evidence=evidence,identifier='one',host=resumed)
        assert snapshot['retained_state']['state']=='running' and snapshot['state']['state']==state
        restored.repair_terminal_state();restored.repair_terminal_state()
        assert evidence.terminal_snapshots(artifacts=resumed.artifacts,ledger=resumed.ledger)[0]['state']['state']==state
        assert (folder/'terminal.json').read_bytes()==seal_before
        assert resumed.ledger.path.read_bytes()==ledger_before and backend.starts==1
    finally:resumed.close()


def test_sealed_repair_revalidates_changes_before_writing(operation,monkeypatch):
    import json
    host,_,evidence,record,capture=operation
    def interrupted(*a):raise OSError('state interruption')
    monkeypatch.setattr(record,'_persist',interrupted)
    with pytest.raises(OSError):record.finish(capture,state='failed')
    resumed=Host.create(host.task,host.backend,host.run_dir,resume=True)
    try:
        restored,_=OperationRecord.restore_sealed(evidence=evidence,identifier='one',host=resumed)
        state_path=evidence.control_directory_for('one')/'state.json'
        body=json.loads(state_path.read_text());body['binding_sha256']='b'*64;state_path.write_text(json.dumps(body))
        before=state_path.read_bytes()
        with pytest.raises(ValueError,match='input binding differs'):restored.repair_terminal_state()
        assert state_path.read_bytes()==before
    finally:resumed.close()
