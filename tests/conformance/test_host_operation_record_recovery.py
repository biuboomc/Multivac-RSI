"""New Host collects the original live CPU command; no GPU or production fencing claim."""
import time
from dataclasses import asdict
import pytest
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.operation_record import OperationRecord
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.service_receipts import ReceiptCapture
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.compute.lease import Role,LeaseSpec,LeaseRejected
from multivac_rsi.compute.backend import BackendObservationError
from conformance.test_durable_compute_retention import RetainingFixture


def test_restored_host_operation_collects_same_command_and_keeps_running_cancel_observation(tmp_path):
    backend=RetainingFixture(tmp_path/'units');old=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    root=old.run_dir/'control/operation';root.mkdir()
    authority={'run':old.authority.fingerprint}
    evidence=OperationEvidence(kind='host-work',root=root,authority=authority)
    source=old.artifacts.add_text('immutable request','input.txt')
    record=OperationRecord(evidence=evidence,identifier='one',binding='a'*64,payload={'request':'original'},
        inputs={'input':source},artifacts=old.artifacts,journal=old.trajectory_journal())
    capture=ReceiptCapture(old.host_compute());record.bind_capture(capture)
    compute=capture.compute;resumed=None;restored=None
    lease=compute.request(LeaseSpec(Role.TRAIN,'cpu',60,gpu=0));compute.wait(lease,'READY',2)
    script="from pathlib import Path\nimport time\np=Path('job/counter.txt');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(str(int(p.read_text())+1) if p.exists() else '1')\nwhile not Path('job/release.txt').exists():time.sleep(.01)\nprint('original result')"
    backend.lose_ack=True
    try:
        with pytest.raises(BackendObservationError):compute.begin_execution(lease,'original-command',['python3','-c',script],30)
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            try:
                assert old.artifacts.resolve(compute.get(lease,'/job/counter.txt')).read_text()=='1'
                break
            except FileNotFoundError:time.sleep(.01)
        else:pytest.fail('original CPU command did not start')
        old.gateway._live.clear()
        resumed=Host.create(old.task,backend,old.run_dir,resume=True)
        fresh=OperationEvidence(kind='host-work',root=root,authority=authority)
        restored=OperationRecord.restore(evidence=fresh,identifier='one',host=resumed)
        with pytest.raises(ValueError,match='frozen collection plan'):
            restored.original_execution(expected_spec={'role':'infer'})
        spec=LeaseSpec(Role.TRAIN,'cpu',60,gpu=0)
        assert restored.original_execution(expected_spec={**asdict(spec),'role':'train'},request_id='original-command')==(lease,'original-command')
        assert backend.attachments==0
        original=restored.capture_original(resumed,lease)
        assert backend.provisions==1 and backend.starts==1 and backend.attachments==1
        with pytest.raises(LeaseRejected):resumed.agent_context().compute.state(lease)
        with pytest.raises(ValueError):restored.cancel_original(resumed,lease,'unbound-command')
        observed=restored.cancel_original(resumed,lease,'original-command')
        assert observed.state=='running'
        assert fresh.active_snapshot('one',artifacts=resumed.artifacts)['state']['state']=='running'
        original.compute.put(lease,resumed.artifacts.add_text('release','release.txt'),'/job/release.txt')
        result=ServiceExecutionPolicy('tracked',.01).collect(original.compute,lease,'original-command')
        assert result.stdout.strip()=='original result'
        counter=original.compute.get(lease,'/job/counter.txt')
        assert resumed.artifacts.resolve(counter).read_text()=='1'
        original.compute.release(lease)
        restored.finish(original,state='completed',outputs=[counter])
        assert fresh.terminal_snapshots(artifacts=resumed.artifacts,ledger=resumed.ledger)[0]['state']['state']=='completed'
        assert backend.provisions==1 and backend.starts==1 and backend.attachments==1
    finally:
        resource=next(iter(backend.admissions))
        unit=backend._units.get(resource)
        if unit is not None and (unit.dir/'job').is_dir():(unit.dir/'job/release.txt').write_text('finish')
        backend.pool.shutdown(wait=True)
        if resumed:resumed.close()
        old.close()
