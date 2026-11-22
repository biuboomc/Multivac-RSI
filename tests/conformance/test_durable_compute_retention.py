"""Private evidence + original CPU process; no production fencing claim."""
from dataclasses import replace
from pathlib import Path
import sys
import time
import pytest
from conftest import make_task
from conformance.test_tracked_execution_conformance import TrackingBackend,wait_counter
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.retention import ResourceAttachment,resolved_fingerprint
from multivac_rsi.compute.lease import LeaseSpec,Role,LeaseRejected
from multivac_rsi.host import Host


class RetainingFixture(TrackingBackend):
    def __init__(self,root):
        super().__init__(root);self.admissions={};self.provisions=0;self.attachments=0;self.lose_provision_ack=False
    def capabilities(self):return replace(super().capabilities(),retained_resources=True)
    def provision(self,resolved):
        self.provisions+=1
        resource=super().provision(resolved)
        self.admissions[resource]=resolved_fingerprint(resolved)
        if self.lose_provision_ack:raise BackendObservationError('provision acknowledgment lost')
        return resource
    def attach_resource(self,resource,expected):
        if self.admissions.get(resource)!=expected:raise BackendObservationError('original admission differs')
        self.attachments+=1
        return ResourceAttachment(resource,expected)


@pytest.fixture
def durable(tmp_path):
    backend=RetainingFixture(tmp_path/'units')
    host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    client=host.agent_context().compute
    lease=client.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0,cpu=1,mem_gb=1))
    client.wait(lease,'READY',2)
    resource=host.gateway._live[lease].handle
    # The local backend maps absolute argv paths into the unit; use in-unit paths.
    counter=backend.workdir(resource)/'job/counter';release=backend.workdir(resource)/'job/release'
    counter.parent.mkdir(parents=True,exist_ok=True)
    script="from pathlib import Path\nimport sys,time\nc,r=map(Path,sys.argv[1:])\nc.write_text(str(int(c.read_text())+1) if c.exists() else '1')\nwhile not r.exists():time.sleep(.01)\nprint('original result')"
    argv=[sys.executable,'-c',script,'/job/counter','/job/release']
    try:yield host,client,backend,lease,resource,argv,counter,release
    finally:
        release.parent.mkdir(parents=True,exist_ok=True);release.write_text('finish');backend.pool.shutdown(wait=True)
        backend.destroy(resource);host.close()


def test_automatic_evidence_restores_lost_execution_ack_without_export(durable):
    old,client,backend,lease,resource,argv,counter,release=durable
    original_deadline=old.gateway._live[lease].ready_deadline
    backend.lose_ack=True
    with pytest.raises(BackendObservationError):client.begin_execution(lease,'one',argv,30,env={'TASK_VALUE':'private-marker'})
    wait_counter(counter)
    assert old.host_compute().retained_lease_ids()==(lease,)
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        assert resumed.host_compute().restore_persisted_lease(lease)==lease
        assert abs(resumed.gateway._live[lease].ready_deadline-original_deadline)<.1
        compute=resumed.agent_context().compute
        assert compute.observe_execution(lease,'one').state=='running'
        compute.begin_execution(lease,'one',argv,30,env={'TASK_VALUE':'private-marker'})
        release.write_text('finish');deadline=time.monotonic()+3
        while not compute.observe_execution(lease,'one').terminal and time.monotonic()<deadline:time.sleep(.01)
        assert compute.observe_execution(lease,'one').result.stdout.strip()=='original result'
        assert backend.starts==1 and backend.provisions==1 and counter.read_text()=='1'
        receipt=compute.release(lease)
        assert compute.release(lease)==receipt
        with pytest.raises(ValueError,match='terminal ledger'):resumed.host_compute().restore_persisted_lease(lease)
        records=''.join(path.read_text() for path in (old.run_dir/'control/compute_leases').rglob('*.json'))
        assert 'private-marker' not in records and argv[2] not in records
    finally:resumed.close()


@pytest.mark.parametrize('mutation',['tamper','orphan','missing'])
def test_corrupt_or_uncommitted_journal_cannot_attach(durable,mutation):
    old,_,backend,lease,_,_,_,_=durable
    folder=old.run_dir/'control/compute_leases'/lease
    files=sorted(folder.iterdir())
    if mutation=='tamper':files[-1].write_text('{}')
    elif mutation=='orphan':(folder/f'{len(files):08d}.json').write_text('{}')
    else:files[0].unlink()
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        with pytest.raises(ValueError):resumed.host_compute().restore_persisted_lease(lease)
        assert backend.attachments==0 and backend.starts==0 and backend.provisions==1
    finally:resumed.close()


def test_agent_cannot_read_journal_inventory_or_restore(durable):
    old,client,_,lease,_,_,_,_=durable
    with pytest.raises(LeaseRejected):client.retained_lease_ids()
    with pytest.raises(LeaseRejected):client.restore_persisted_lease(lease)
    old.gateway.add_path_sandbox_root(old.run_dir)
    with pytest.raises(LeaseRejected,match='control'):client.put(lease,old.run_dir/'control/compute_leases','/inputs/evidence')


def test_failed_intent_publication_blocks_dispatch_and_retry(durable,monkeypatch):
    host,client,backend,lease,_,argv,_,_=durable
    journal=host.gateway.retention_journal
    original=journal.append
    def fail(lid,stage,payload):
        original(lid,stage,payload)
        raise OSError('publication confirmation unavailable')
    monkeypatch.setattr(journal,'append',fail)
    with pytest.raises(OSError):client.begin_execution(lease,'one',argv,30)
    with pytest.raises(BackendObservationError,match='publication failed'):client.begin_execution(lease,'one',argv,30)
    assert backend.starts==0


def test_unconfirmed_provision_remains_unresolved_without_replacement(tmp_path):
    backend=RetainingFixture(tmp_path/'units');backend.lose_provision_ack=True
    old=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    resumed=None
    try:
        lease=old.agent_context().compute.request(LeaseSpec(Role.TRAIN,'cpu-label',60,gpu=0))
        assert old.gateway._live[lease].rec.state.value=='PROVISIONING'
        old.gateway._live.clear()
        resumed=Host.create(old.task,backend,old.run_dir,resume=True)
        with pytest.raises(BackendObservationError,match='unresolved'):resumed.host_compute().restore_persisted_lease(lease)
        assert backend.provisions==1 and backend.attachments==0
    finally:
        for resource in backend.admissions:backend.destroy(resource)
        backend.pool.shutdown(wait=True)
        old.close()
        if resumed:resumed.close()


def test_untracked_command_interruption_refuses_execution_recovery(durable,monkeypatch):
    old,client,backend,lease,_,_,_,_=durable
    def unknown(*args,**kwargs):raise RuntimeError('controller interrupted during synchronous execution')
    monkeypatch.setattr(backend,'exec',unknown)
    with pytest.raises(RuntimeError):client.exec(lease,[sys.executable,'-c','print(1)'],30)
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        with pytest.raises(BackendObservationError,match='unresolved'):resumed.host_compute().restore_persisted_lease(lease)
        assert backend.attachments==0 and backend.provisions==1
    finally:resumed.close()


def test_intent_saved_but_command_not_acknowledged_never_redispatches(durable,monkeypatch):
    old,client,backend,lease,_,argv,_,_=durable
    def lost(*args,**kwargs):raise BackendObservationError('start acceptance unknown')
    monkeypatch.setattr(backend,'begin_execution',lost)
    with pytest.raises(BackendObservationError):client.begin_execution(lease,'one',argv,30)
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        resumed.host_compute().restore_persisted_lease(lease)
        with pytest.raises(BackendObservationError,match='unresolved'):resumed.agent_context().compute.begin_execution(lease,'one',argv,30)
        assert backend.starts==0 and backend.provisions==1
    finally:resumed.close()


def test_uncommitted_publication_blocks_old_controller_and_new_attachment(durable,monkeypatch):
    old,client,backend,lease,_,argv,_,_=durable
    ledger=old.budget.ledger;original=ledger.record
    def fail_marker(kind,**kwargs):
        if kwargs.get('data',{}).get('compute_retention'):raise OSError('ledger publication failed')
        return original(kind,**kwargs)
    monkeypatch.setattr(ledger,'record',fail_marker)
    with pytest.raises(OSError):client.begin_execution(lease,'one',argv,30)
    with pytest.raises(BackendObservationError,match='publication failed'):client.begin_execution(lease,'one',argv,30)
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        with pytest.raises(ValueError,match='unresolved'):resumed.host_compute().restore_persisted_lease(lease)
        assert backend.starts==0 and backend.attachments==0
    finally:resumed.close()


def test_unchanged_running_observation_does_not_grow_journal(durable):
    host,client,_,lease,_,argv,counter,_=durable
    client.begin_execution(lease,'one',argv,30);wait_counter(counter)
    folder=host.run_dir/'control/compute_leases'/lease
    before=len(list(folder.iterdir()))
    for _ in range(10):assert client.observe_execution(lease,'one').state=='running'
    assert len(list(folder.iterdir()))==before
