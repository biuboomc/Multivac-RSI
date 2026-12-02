"""Common service collection with real CPU subprocesses; no ML library claim."""
from dataclasses import replace
import pytest
from test_tracked_execution_conformance import TrackingBackend
from test_configured_training import prepared,plan_for
from conftest import make_task
from multivac_rsi.host import Host
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.candidate import Candidate,CandidateKind
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.compute.lease import Role,LeaseRejected,LeaseSpec


def configured_task(task):
    return replace(task,extra={**task.extra,'service_execution':{
        'train':{'mode':'tracked','poll_interval_s':.01},'infer':{'mode':'tracked','poll_interval_s':.01}}})


@pytest.mark.parametrize('stage',['sft','dpo'])
def test_training_plan_collects_original_command_after_lost_ack(prepared,tmp_path,stage):
    previous,adapter,refs,_=prepared
    backend=TrackingBackend(tmp_path/'tracked-units')
    host=Host.create(configured_task(previous.task),backend,tmp_path/'tracked-run')
    try:
        refs={key:host.artifacts.add_path(previous.artifacts.resolve(ref)) for key,ref in refs.items()}
        plan=plan_for(host,adapter,refs,stage)
        backend.lose_ack=True
        context=host.agent_context()
        host.task.extra['service_execution']['train']['mode']='sync'
        service,capture=context.train.with_receipt_capture()
        result=adapter.train(plan,service=service,artifacts=host.artifacts)
        assert result.ok and backend.starts==1
        assert (host.artifacts.resolve(result.candidate.artifacts[0])/'model.safetensors').read_bytes()==b'protocol-produced-weights'
        assert result.candidate.meta['training_plan_sha256']==plan.sha256
        assert len(capture.project()['resource_receipts'])==1 and result.receipt.role is Role.TRAIN
    finally:backend.pool.shutdown(wait=True);host.close()


def test_inference_retries_observation_only_and_collects_outputs(tmp_path,monkeypatch):
    backend=TrackingBackend(tmp_path/'units')
    task=configured_task(make_task(strict=False,train_gpu=0))
    host=Host.create(task,backend,tmp_path/'run')
    calls=[];original=backend.observe_execution
    def observe(resource,handle):
        calls.append(handle)
        if len(calls)<=2:raise BackendObservationError('temporary observation unavailable')
        return original(resource,handle)
    monkeypatch.setattr(backend,'observe_execution',observe)
    try:
        weight=host.artifacts.add_text('weights','model.txt')
        candidate=Candidate.new(CandidateKind.WEIGHTS,[weight])
        items=host.artifacts.add_text('question','items.txt')
        script=host.artifacts.add_text("import argparse,pathlib\np=argparse.ArgumentParser()\np.add_argument('--candidate');p.add_argument('--items');p.add_argument('--out')\na=p.parse_args();o=pathlib.Path(a.out);o.mkdir();(o/'answer.txt').write_text(pathlib.Path(a.items).read_text().upper())",'infer.py')
        context=host.agent_context()
        host.task.extra['service_execution']['infer']['mode']='sync'
        service,capture=context.infer.with_receipt_capture()
        result=service.run(candidate,items,runner=script,timeout_s=10)
        assert result.ok and backend.starts==1 and len(calls)>=3
        assert (host.artifacts.resolve(result.outputs)/'answer.txt').read_text()=='QUESTION'
        assert len(capture.project()['resource_receipts'])==1 and result.receipt.role is Role.INFER
        assert len({handle.id for handle in calls})==1
    finally:backend.pool.shutdown(wait=True);host.close()


def test_unsupported_tracked_configuration_is_refused_before_run_directory(tmp_path):
    with pytest.raises(ValueError,match='tracked execution'):
        Host.create(configured_task(make_task(strict=False,train_gpu=0)),LocalProcessBackend(tmp_path/'units'),tmp_path/'run')
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('configuration',[{'other':{}},{'train':{'mode':'auto'}},{'train':{'poll_interval_s':0}},
    {'infer':{'poll_interval_s':True}},{'train':{'unknown':'field'}},{'train':{'poll_interval_s':float('inf')}},
    {'train':{'ready_timeout_s':0}},{'infer':{'ready_timeout_s':True}},
    {'train':{'ready_timeout_s':float('inf')}},{'train':{'ready_timeout_s':1.5}}])
def test_invalid_execution_policy_is_refused(configuration):
    from types import SimpleNamespace
    with pytest.raises(ValueError):ServiceExecutionPolicy.from_task(SimpleNamespace(extra={'service_execution':configuration}),'train')


def test_long_queue_window_does_not_extend_execution_timeout(monkeypatch):
    from types import SimpleNamespace
    import multivac_rsi.compute.readiness as readiness
    now=[0.0]
    monkeypatch.setattr(readiness.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(readiness.time,'sleep',lambda seconds:now.__setitem__(0,now[0]+seconds))
    class QueuedCompute:
        def wait(self,lease,state,timeout_s):
            assert lease=='original' and state=='READY'
            now[0]+=timeout_s
            if now[0]<7300:raise TimeoutError('still queued')
            return 'READY'
        def exec(self,lease,argv,timeout_s,env):
            assert lease=='original' and timeout_s==7200
            return 'executed'
    task=SimpleNamespace(extra={'service_execution':{'train':{'ready_timeout_s':172800}}})
    policy=ServiceExecutionPolicy.from_task(task,'train')
    compute=QueuedCompute()
    assert policy.wait_ready(compute,'original',7200)=='READY'
    assert now[0]>7200
    assert policy.execute(compute,'original',['train'],7200)=='executed'


def test_queue_window_expires_without_replacement_request(monkeypatch):
    import multivac_rsi.compute.readiness as readiness
    now=[0.0];observed=[]
    monkeypatch.setattr(readiness.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(readiness.time,'sleep',lambda seconds:now.__setitem__(0,now[0]+seconds))
    class QueuedCompute:
        def wait(self,lease,state,timeout_s):
            observed.append(lease);now[0]+=timeout_s
            raise TimeoutError('still queued')
    with pytest.raises(readiness.ResourceReadinessError):
        ServiceExecutionPolicy(ready_timeout_s=172800).wait_ready(QueuedCompute(),'original',7200)
    assert now[0]>=172800 and set(observed)=={'original'}


def test_poll_delay_obeys_original_lease_deadline_and_ownership(tmp_path):
    backend=TrackingBackend(tmp_path/'units');host=Host.create(make_task(strict=False,train_gpu=0),backend,tmp_path/'run')
    try:
        compute=host.agent_context().compute
        lease=compute.request(LeaseSpec(Role.TRAIN,'cpu',10,gpu=0));compute.wait(lease,'READY',2)
        assert 0<compute.execution_poll_delay(lease,1000)<=10
        hidden=host.host_compute().request(LeaseSpec(Role.HEVAL,'cpu',10,gpu=0))
        host.host_compute().wait(hidden,'READY',2)
        with pytest.raises(LeaseRejected):compute.execution_poll_delay(hidden,1)
        compute.release(lease)
        with pytest.raises(LeaseRejected):compute.execution_poll_delay(lease,1)
    finally:backend.pool.shutdown(wait=True);host.close()


class _MockClock:
    def __init__(self, start=1000.0):
        self.now = float(start)

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        if seconds > 0:
            self.now += seconds

    def __getattr__(self, name):
        import time as _real_time
        return getattr(_real_time, name)


def _install_mock_clock(monkeypatch):
    import multivac_rsi.compute.gateway as gateway_mod
    import multivac_rsi.compute.lease as lease_mod
    import multivac_rsi.compute.readiness as readiness_mod
    clock = _MockClock()
    monkeypatch.setattr(gateway_mod, "time", clock)
    monkeypatch.setattr(lease_mod, "time", clock)
    monkeypatch.setattr(readiness_mod, "time", clock)
    return clock


def _make_timed_queue_backend(clock, *, pending_s=0.0, starting_s=0.0):
    from fakes import FakeGpuBackend
    from multivac_rsi.compute.backend import BackendState

    class _TimedQueueBackend(FakeGpuBackend):
        def __init__(self):
            super().__init__(queue_polls=1 if pending_s > 0 else 0, boot_polls=1 if starting_s > 0 else 0)
            self._submitted_at = {}

        def provision(self, req):
            handle = super().provision(req)
            self._submitted_at[handle] = clock.monotonic()
            if pending_s > 0:
                self.units[handle].state = BackendState.PENDING
            elif starting_s > 0:
                self.units[handle].state = BackendState.STARTING
            else:
                self.units[handle].state = BackendState.RUNNING
            return handle

        def status(self, handle):
            unit = self.units.get(handle)
            if unit is None:
                return BackendState.GONE
            if unit.state in (BackendState.PENDING, BackendState.STARTING):
                elapsed = clock.monotonic() - self._submitted_at[handle]
                if elapsed >= pending_s + starting_s:
                    unit.state = BackendState.RUNNING
                elif elapsed >= pending_s:
                    unit.state = BackendState.STARTING
                else:
                    unit.state = BackendState.PENDING
            return unit.state

        def exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
            res = super().exec(handle, argv, env, timeout_s, inactivity_timeout_s=inactivity_timeout_s)
            self.units[handle].files["/job/out"] = b"service-output"
            return res

    return _TimedQueueBackend()


@pytest.mark.parametrize("role,use_service_client", [
    (Role.TRAIN, False),
    (Role.TRAIN, True),
    (Role.INFER, False),
    (Role.INFER, True),
])
def test_unset_ready_timeout_respects_placement_and_provisioning_without_extending_exec(
        tmp_path, monkeypatch, role, use_service_client):
    clock = _install_mock_clock(monkeypatch)
    backend = _make_timed_queue_backend(clock, pending_s=12.0)
    task = make_task(strict=False, train_gpu=0, extra={
        "placement_timeout_s": 20.0,
        "provisioning_timeout_s": 10.0,
    })
    host = Host.create(task, backend, tmp_path / "run")
    try:
        client = (host.gateway.service_compute(role.value).for_operation(role.value, "job-1", "a" * 64, "b" * 64)
                  if use_service_client else host.agent_context().compute)
        policy = ServiceExecutionPolicy.from_task(task, role.value)
        assert policy.ready_timeout_s is None
        lease = client.request(LeaseSpec(role, "cpu-label", 60, gpu=0))
        assert client.lease_readiness_timeout_s(lease) == pytest.approx(30.0)
        start = clock.monotonic()
        assert policy.wait_ready(client, lease, 5).value == "READY"
        assert clock.monotonic() - start >= 12.0
        result = policy.execute(client, lease, ["python3", "-c", "print(1)"], 5)
        assert result.ok and backend.exec_timeouts == [5]
        client.release(lease)
    finally:
        host.close()


def test_unset_ready_timeout_survives_placement_near_bound_and_boot_within_provisioning(tmp_path, monkeypatch):
    clock = _install_mock_clock(monkeypatch)
    backend = _make_timed_queue_backend(clock, pending_s=19.0, starting_s=8.0)
    task = make_task(strict=False, train_gpu=0, extra={
        "placement_timeout_s": 20.0,
        "provisioning_timeout_s": 10.0,
    })
    host = Host.create(task, backend, tmp_path / "run")
    try:
        compute = host.agent_context().compute
        policy = ServiceExecutionPolicy.from_task(task, "train")
        lease = compute.request(LeaseSpec(Role.TRAIN, "cpu-label", 60, gpu=0))
        start = clock.monotonic()
        assert policy.wait_ready(compute, lease, 5).value == "READY"
        assert clock.monotonic() - start >= 27.0
        compute.release(lease)
    finally:
        host.close()


def test_unset_ready_timeout_raises_placement_timeout_not_readiness_error(tmp_path, monkeypatch):
    from multivac_rsi.compute.lease import PlacementTimeout
    clock = _install_mock_clock(monkeypatch)
    backend = _make_timed_queue_backend(clock, pending_s=100.0)
    task = make_task(strict=False, train_gpu=0, extra={
        "placement_timeout_s": 20.0,
        "provisioning_timeout_s": 10.0,
    })
    host = Host.create(task, backend, tmp_path / "run")
    try:
        compute = host.agent_context().compute
        policy = ServiceExecutionPolicy.from_task(task, "train")
        lease = compute.request(LeaseSpec(Role.TRAIN, "cpu-label", 60, gpu=0))
        with pytest.raises(PlacementTimeout):
            policy.wait_ready(compute, lease, 5)
    finally:
        host.close()


def test_explicit_ready_timeout_wins_even_below_placement_and_execution_timeout(tmp_path, monkeypatch):
    from multivac_rsi.compute.readiness import ResourceReadinessError
    clock = _install_mock_clock(monkeypatch)
    backend = _make_timed_queue_backend(clock, pending_s=12.0)
    task = make_task(strict=False, train_gpu=0, extra={
        "placement_timeout_s": 20.0,
        "provisioning_timeout_s": 10.0,
        "service_execution": {"train": {"ready_timeout_s": 3}},
    })
    host = Host.create(task, backend, tmp_path / "run")
    try:
        compute = host.agent_context().compute
        policy = ServiceExecutionPolicy.from_task(task, "train")
        lease = compute.request(LeaseSpec(Role.TRAIN, "cpu-label", 60, gpu=0))
        start = clock.monotonic()
        with pytest.raises(ResourceReadinessError):
            policy.wait_ready(compute, lease, 10)
        elapsed = clock.monotonic() - start
        assert 3.0 <= elapsed < 4.0
        compute.release(lease)
    finally:
        host.close()


def test_unset_ready_timeout_never_shrinks_below_execution_timeout(tmp_path, monkeypatch):
    from multivac_rsi.compute.readiness import ResourceReadinessError
    clock = _install_mock_clock(monkeypatch)
    backend = _make_timed_queue_backend(clock, pending_s=0.0)
    task = make_task(strict=False, train_gpu=0, extra={
        "placement_timeout_s": 20.0,
        "provisioning_timeout_s": 10.0,
    })
    host = Host.create(task, backend, tmp_path / "run")
    try:
        compute = host.agent_context().compute
        policy = ServiceExecutionPolicy.from_task(task, "train")
        lease = compute.request(LeaseSpec(Role.TRAIN, "cpu-label", 120, gpu=0))
        assert compute.lease_readiness_timeout_s(lease) == pytest.approx(30.0)
        assert policy._effective_ready_timeout_s(compute, lease, 60) == 60
        compute.release(lease)
    finally:
        host.close()

    class _BoundedStubCompute:
        def lease_readiness_timeout_s(self, lease):
            return 30.0

        def wait(self, lease, state, timeout_s):
            clock.sleep(timeout_s)
            if clock.monotonic() - start < 45.0:
                raise TimeoutError("still queued")
            return "READY"

    policy = ServiceExecutionPolicy()
    start = clock.monotonic()
    assert policy.wait_ready(_BoundedStubCompute(), "lease-1", 60) == "READY"
    assert clock.monotonic() - start >= 45.0

    class _NeverReadyCompute:
        def lease_readiness_timeout_s(self, lease):
            return 30.0

        def wait(self, lease, state, timeout_s):
            clock.sleep(timeout_s)
            raise TimeoutError("still queued")

    start = clock.monotonic()
    with pytest.raises(ResourceReadinessError):
        policy.wait_ready(_NeverReadyCompute(), "lease-1", 60)
    assert clock.monotonic() - start >= 60.0


def test_disabled_placement_timeout_falls_back_to_execution_timeout(tmp_path, monkeypatch):
    from multivac_rsi.compute.readiness import ResourceReadinessError
    clock = _install_mock_clock(monkeypatch)
    backend = _make_timed_queue_backend(clock, pending_s=20.0)
    task = make_task(strict=False, train_gpu=0, extra={
        "placement_timeout_s": 0,
        "provisioning_timeout_s": 10.0,
    })
    host = Host.create(task, backend, tmp_path / "run")
    try:
        compute = host.agent_context().compute
        policy = ServiceExecutionPolicy.from_task(task, "train")
        lease = compute.request(LeaseSpec(Role.TRAIN, "cpu-label", 60, gpu=0))
        assert compute.lease_readiness_timeout_s(lease) == 0.0
        assert policy._effective_ready_timeout_s(compute, lease, 7) == 7
        start = clock.monotonic()
        with pytest.raises(ResourceReadinessError):
            policy.wait_ready(compute, lease, 7)
        elapsed = clock.monotonic() - start
        assert 7.0 <= elapsed < 8.0
        compute.release(lease)
    finally:
        host.close()


def test_lease_readiness_timeout_s_ownership_and_failed_provision_preserves_lease_not_ready(tmp_path):
    from fakes import FakeGpuBackend
    from multivac_rsi.compute.lease import LeaseId, LeaseNotReady

    backend = FakeGpuBackend()
    host = Host.create(make_task(strict=False, train_gpu=0), backend, tmp_path / "run")
    try:
        compute = host.agent_context().compute
        lease = compute.request(LeaseSpec(Role.TRAIN, "cpu", 10, gpu=0))
        compute.wait(lease, "READY", 2)
        assert compute.lease_readiness_timeout_s(lease) > 0

        hidden = host.host_compute().request(LeaseSpec(Role.HEVAL, "cpu", 10, gpu=0))
        host.host_compute().wait(hidden, "READY", 2)
        with pytest.raises(LeaseRejected):
            compute.lease_readiness_timeout_s(hidden)

        with pytest.raises(KeyError):
            compute.lease_readiness_timeout_s(LeaseId("lease-does-not-exist"))

        backend.fail_next_provision = True
        failed_lease = compute.request(LeaseSpec(Role.TRAIN, "cpu", 10, gpu=0))
        with pytest.raises(LeaseNotReady):
            ServiceExecutionPolicy().wait_ready(compute, failed_lease, 5)

        compute.release(lease)
        with pytest.raises(LeaseNotReady):
            ServiceExecutionPolicy().wait_ready(compute, lease, 5)
    finally:
        host.close()


def test_minimal_stub_compute_without_lease_readiness_timeout_falls_back(monkeypatch):
    from multivac_rsi.compute.readiness import ResourceReadinessError
    clock = _install_mock_clock(monkeypatch)

    class _MinimalCompute:
        def wait(self, lease, state, timeout_s):
            clock.sleep(timeout_s)
            raise TimeoutError("still queued")

    policy = ServiceExecutionPolicy()
    start = clock.monotonic()
    with pytest.raises(ResourceReadinessError):
        policy.wait_ready(_MinimalCompute(), "lease-1", 6)
    elapsed = clock.monotonic() - start
    assert 6.0 <= elapsed < 7.0


def test_end_to_end_train_and_infer_services_succeed_when_queue_exceeds_execution_timeout(tmp_path, monkeypatch):
    clock = _install_mock_clock(monkeypatch)
    backend = _make_timed_queue_backend(clock, pending_s=12.0)
    task = make_task(strict=False, train_gpu=0, extra={
        "placement_timeout_s": 20.0,
        "provisioning_timeout_s": 10.0,
    })
    host = Host.create(task, backend, tmp_path / "run")
    try:
        context = host.agent_context()
        data = host.artifacts.add_text("sample", "data.jsonl")
        train_script = host.artifacts.add_text("print(1)", "train.py")
        train_result = context.train.submit_job(train_script, data, "base-ref", gpu=0, timeout_s=5)
        assert train_result.ok and train_result.receipt.role is Role.TRAIN
        assert backend.exec_timeouts == [5]

        items = host.artifacts.add_text("item", "items.txt")
        script = host.artifacts.add_text("print(1)", "infer.py")
        infer_result = context.infer.run(train_result.candidate, items, runner=script, gpu=0, timeout_s=5)
        assert infer_result.ok and infer_result.receipt.role is Role.INFER
        assert backend.exec_timeouts == [5, 5]
    finally:
        host.close()
