"""Committed records bind real CPU commands and verify sealed terminal receipts."""
from types import SimpleNamespace
import pytest
from conftest import make_task
from rsiplat.host import Host
from rsiplat.operation_evidence import OperationEvidence
from rsiplat.operation_record import OperationRecord
from rsiplat.service_receipts import ReceiptCapture
from rsiplat.service_execution import ServiceExecutionPolicy
from rsiplat.compute.lease import Role,LeaseSpec
from conformance.test_tracked_execution_conformance import TrackingBackend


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
    lease=capture.compute.request(LeaseSpec(Role.TRAIN,'cpu',30,gpu=0));capture.compute.wait(lease,'READY',2)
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
    lease=capture.compute.request(LeaseSpec(Role.TRAIN,'cpu',30,gpu=0));capture.compute.wait(lease,'READY',2)
    with pytest.raises(ValueError,match='without release receipts'):record.finish(capture,state='completed')
    assert evidence.active_snapshot('one',artifacts=host.artifacts)['state']['state']=='running'
    capture.compute.release(lease)
    record.finish(capture,state='failed')
    assert evidence.terminal_snapshots(artifacts=host.artifacts,ledger=host.ledger)[0]['state']['state']=='failed'
