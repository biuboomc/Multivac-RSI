"""Original CPU resource is reattached, not reprovisioned; no production claims."""
from dataclasses import replace
import copy
import time
import pytest
from multivac_rsi.host import Host
from multivac_rsi.compute.lease import LeaseRejected
from multivac_rsi.compute.retention import ResourceAttachment,resolved_fingerprint,retained_record
from multivac_rsi.compute.backend import BackendObservationError
from test_tracked_execution_conformance import TrackingBackend,tracked,wait_counter


def enable_attachment(backend,monkeypatch):
    original=backend.capabilities
    monkeypatch.setattr(backend,'capabilities',lambda:replace(original(),retained_resources=True))
    identities={}
    # This fixture corroborates original admission from Gateway's resolved
    # request; a real backend must retain and fence it independently.
    def attach(handle,expected):
        if identities.get(handle)!=expected:raise BackendObservationError('resource binding differs')
        return ResourceAttachment(handle,expected)
    monkeypatch.setattr(backend,'attach_resource',attach,raising=False)
    return identities


def test_new_gateway_reattaches_original_running_command_and_deadline(tracked,monkeypatch):
    old,client,backend,lease,resource,argv,counter,release=tracked
    identities=enable_attachment(backend,monkeypatch)
    identities[resource]=resolved_fingerprint(old.gateway._live[lease].resolved)
    client.begin_execution(lease,'one',argv,30);wait_counter(counter)
    checkpoint=old.host_compute().retained_lease_checkpoint(lease)
    original_deadline=old.gateway._live[lease].ready_deadline
    # Simulate loss of the old controller's registry without destroying its
    # service-owned CPU process. Fixture teardown must not bill it again.
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        restored=resumed.host_compute().restore_retained_lease(checkpoint)
        assert restored==lease
        assert abs(resumed.gateway._live[lease].ready_deadline-original_deadline)<.1
        assert resumed.host_compute().restore_retained_lease(checkpoint)==lease
        compute=resumed.agent_context().compute
        assert compute.observe_execution(lease,'one').state=='running'
        assert compute.begin_execution(lease,'one',argv,30)['request_id']=='one'
        release.write_text('finish');deadline=time.monotonic()+3
        while not compute.observe_execution(lease,'one').terminal and time.monotonic()<deadline:time.sleep(.01)
        assert compute.observe_execution(lease,'one').result.stdout.strip()=='original result'
        assert backend.starts==1 and counter.read_text()=='1'
        receipt=compute.release(lease)
        assert receipt.held_s>=0 and compute.release(lease)==receipt
    finally:resumed.close()


@pytest.mark.parametrize('change',['task','deadline','permission','history','resource'])
def test_corrupt_retained_resource_is_not_attached(tracked,monkeypatch,change):
    old,_,backend,lease,resource,_,_,_=tracked
    identities=enable_attachment(backend,monkeypatch)
    identities[resource]=resolved_fingerprint(old.gateway._live[lease].resolved)
    snapshot=old.host_compute().retained_lease_checkpoint(lease)
    if change=='task':snapshot['lease']['task_id']='other'
    elif change=='deadline':snapshot['lease']['ready_remaining_s']+=100
    elif change=='permission':snapshot['lease']['resolved_sha256']='a'*64
    elif change=='history':snapshot['lease']['history'][-1][0]='REQUESTED'
    else:snapshot['lease']['handle']='other-resource'
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        with pytest.raises((ValueError,BackendObservationError)):resumed.host_compute().restore_retained_lease(snapshot)
        assert not resumed.gateway._live
    finally:
        backend.destroy(resource);resumed.close()


def test_agent_cannot_export_or_attach_retained_lease(tracked,monkeypatch):
    old,client,backend,lease,_,_,_,_=tracked
    enable_attachment(backend,monkeypatch)
    with pytest.raises(LeaseRejected):client.retained_lease_checkpoint(lease)
    with pytest.raises(LeaseRejected):client.restore_retained_lease({})


def test_portable_clock_subtracts_interruption_and_rejects_clock_rollback(tracked):
    host,_,backend,lease,_,_,_,_=tracked
    snapshot=host.host_compute().retained_lease_checkpoint(lease)['lease']
    recorded=snapshot['ready_remaining_s']
    _,deadline=retained_record(snapshot,backend_name=backend.capabilities().name,task_id=host.task.task_id,
        run_id=host.task.run_id,monotonic_now=100,wall_now=snapshot['exported_at_wall']+10)
    assert abs(deadline-(100+recorded-10))<.001
    with pytest.raises(ValueError):retained_record(snapshot,backend_name=backend.capabilities().name,
        task_id=host.task.task_id,run_id=host.task.run_id,monotonic_now=100,wall_now=snapshot['exported_at_wall']-1)


def test_settled_original_resource_cannot_be_reattached(tracked,monkeypatch):
    old,client,backend,lease,resource,_,_,_=tracked
    identities=enable_attachment(backend,monkeypatch)
    identities[resource]=resolved_fingerprint(old.gateway._live[lease].resolved)
    snapshot=old.host_compute().retained_lease_checkpoint(lease)
    client.release(lease)
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        with pytest.raises(ValueError,match='terminal ledger'):resumed.host_compute().restore_retained_lease(snapshot)
        assert not resumed.gateway._live
    finally:resumed.close()


def test_unsupported_attachment_never_calls_backend(tracked):
    host,_,_,lease,_,_,_,_=tracked
    snapshot=host.host_compute().retained_lease_checkpoint(lease)
    with pytest.raises(LeaseRejected,match='cannot attach'):host.host_compute().restore_retained_lease(snapshot)


@pytest.mark.parametrize('sha',[None,42,'invalid','A'*64])
def test_malformed_semantic_digest_refuses_attachment(tracked,monkeypatch,sha):
    old,client,backend,lease,resource,argv,counter,release=tracked
    identities=enable_attachment(backend,monkeypatch)
    identities[resource]=resolved_fingerprint(old.gateway._live[lease].resolved)
    client.begin_execution(lease,'one',argv,30);wait_counter(counter)
    snapshot=old.host_compute().retained_lease_checkpoint(lease)
    snapshot['executions']['semantic_bindings']['one']=sha
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        with pytest.raises(ValueError,match='semantic'):resumed.host_compute().restore_retained_lease(snapshot)
        assert not resumed.gateway._live and backend.starts==1
    finally:
        release.parent.mkdir(parents=True,exist_ok=True);release.write_text('finish');backend.pool.shutdown(wait=True)
        backend.destroy(resource);resumed.close()


@pytest.mark.parametrize('key,value',[('cpu',float('inf')),('cpu',True),('timeout_s',True),('gpu',0.5),('exclusive','yes')])
def test_retained_resource_spec_requires_finite_typed_quantities(tracked,key,value):
    host,_,backend,lease,_,_,_,_=tracked
    snapshot=host.host_compute().retained_lease_checkpoint(lease)['lease']
    snapshot['spec'][key]=value
    with pytest.raises(ValueError):retained_record(snapshot,backend_name=backend.capabilities().name,
        task_id=host.task.task_id,run_id=host.task.run_id,monotonic_now=100,wall_now=snapshot['exported_at_wall']+1)


def test_conflicting_retained_checkpoint_does_not_replace_binding(tracked,monkeypatch):
    old,_,backend,lease,resource,_,_,_=tracked
    identities=enable_attachment(backend,monkeypatch)
    identities[resource]=resolved_fingerprint(old.gateway._live[lease].resolved)
    snapshot=old.host_compute().retained_lease_checkpoint(lease)
    old.gateway._live.clear()
    resumed=Host.create(old.task,backend,old.run_dir,resume=True)
    try:
        resumed.host_compute().restore_retained_lease(snapshot)
        changed=copy.deepcopy(snapshot);changed['lease']['exported_at_wall']-=.01
        with pytest.raises(ValueError,match='another checkpoint'):resumed.host_compute().restore_retained_lease(changed)
        assert resumed.gateway._live[lease].handle==resource
    finally:resumed.close()
