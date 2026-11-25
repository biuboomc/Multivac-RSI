import json
import threading
from dataclasses import replace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec,OpenAICompatibleDriver
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.compute.lease import LeaseSpec,Role
from multivac_rsi.driver_service import register_driver_service,DriverServiceGuard,DriverServiceUnavailable


def service(host):
    compute=host.host_compute()
    lease=compute.request(LeaseSpec(Role.DEPLOY,'image',60,gpu=0))
    compute.wait(lease,'READY',timeout_s=10)
    driver=AgentDriverSpec(kind='local_serve',base_url='http://service/v1',model='model')
    binding=register_driver_service(host,name='controller-v1',lease_id=lease,base_url=driver.base_url,model=driver.model)
    return compute,lease,driver,DriverServiceGuard(host,'controller-v1',driver),binding


class WatchedCondition:
    """A lease's in-flight-slot condition that says when a thread waits on it.

    Wraps the real ``Condition`` and sets ``waiting`` the moment someone waits
    for a request to retire. That turns "the release is blocked on the open
    stream" into something a test can wait for instead of something it infers
    from a span of wall clock. It replaces a wrapper around the lifecycle lock,
    which is no longer what a release waits for: the request holds a slot in
    the registry, not the lock (``DriverServiceGuard.request``).
    """

    def __init__(self, inner, waiting):
        self._inner, self._waiting = inner, waiting

    def wait(self, timeout=None):
        self._waiting.set()
        return self._inner.wait(timeout)

    def notify_all(self):
        self._inner.notify_all()

    def __enter__(self):
        return self._inner.__enter__()

    def __exit__(self, *exception):
        return self._inner.__exit__(*exception)


def test_stopped_lease_refuses_without_reserving_or_sending(gpu_host):
    compute,lease,spec,guard,_=service(gpu_host)
    compute.release(lease)
    driver=OpenAICompatibleDriver(spec,budget=gpu_host.budget,request_token_bound=lambda *args:64,
        request_context=guard.request,opener=lambda *args,**kw:pytest.fail('must not send'))
    before=gpu_host.budget.remaining().llm_tokens
    with pytest.raises(DriverServiceUnavailable):driver.complete('diagnostic',max_tokens=1)
    assert gpu_host.budget.remaining().llm_tokens==before


def test_changed_handle_and_missing_or_mismatched_binding_refused(gpu_host):
    _,lease,spec,guard,_=service(gpu_host)
    with pytest.raises(ValueError):DriverServiceGuard(gpu_host,'missing',spec)
    with pytest.raises(ValueError):DriverServiceGuard(gpu_host,'controller-v1',replace(spec,model='other'))
    gpu_host.gateway._live[lease].handle='different-handle'
    with pytest.raises(DriverServiceUnavailable):
        with guard.request():pass


def test_service_name_cannot_rebind_or_bind_research_lease(gpu_host):
    compute,lease,spec,_,_=service(gpu_host)
    with pytest.raises(ValueError,match='already bound'):
        register_driver_service(gpu_host,name='controller-v1',lease_id=lease,base_url=spec.base_url,model=spec.model)
    training=compute.request(LeaseSpec(Role.TRAIN,'image',60,gpu=0))
    with pytest.raises(ValueError,match='Host-owned deployment'):
        register_driver_service(gpu_host,name='research',lease_id=training,base_url=spec.base_url,model=spec.model)


def test_observation_failure_is_refusal_not_lease_termination(gpu_host,monkeypatch):
    _,lease,_,guard,_=service(gpu_host)
    original=gpu_host.gateway._live[lease].rec.state
    def fail(*args):raise TimeoutError('observation failed')
    monkeypatch.setattr(gpu_host.backend,'status',fail)
    with pytest.raises(DriverServiceUnavailable):
        with guard.request():pass
    assert gpu_host.gateway._live[lease].rec.state==original


def test_release_waits_for_stream_to_finish_accounting(gpu_host,monkeypatch):
    compute,lease,spec,guard,_=service(gpu_host)
    driver=OpenAICompatibleDriver(spec,budget=gpu_host.budget,request_token_bound=lambda *args:64,
        request_context=guard.request)
    event={'id':'response','choices':[],'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}}
    def upstream(*args):
        yield ('data: '+json.dumps(event)+'\n\n').encode()
        yield b'data: [DONE]\n\n'
    monkeypatch.setattr(driver,'_send_stream_request',upstream)
    stream=driver.stream_request(json.dumps({'model':'model','stream':True}).encode())
    next(stream)
    # The open stream holds a slot in the lease's in-flight registry for its
    # whole length (``DriverServiceGuard.request``), and that registry is what
    # a release has to wait for (``PolicyGateway._drain_driver_service``).
    # Watching the wait makes "the release is waiting" an event: the 50 ms
    # sleep that used to stand for it decided this test on a loaded machine,
    # and the 2 s join behind it was the reported flake (load 15+).
    live=gpu_host.gateway._live[lease]
    waiting=threading.Event();released=threading.Event()
    live.service_slots=WatchedCondition(live.service_slots,waiting)
    def release():compute.release(lease);released.set()
    # daemon: if the slot is never returned this thread blocks forever, and a
    # hung job tells a reader nothing. The assertions below report the red.
    thread=threading.Thread(target=release,daemon=True);thread.start()
    try:
        assert waiting.wait(60),'the release reached the registry and found the stream in flight'
        assert not released.is_set(),'so it cannot have got any further'
        list(stream)
        # Waited for, not polled after a fixed join: the assertion is that
        # draining the stream is what lets the release finish, not that it
        # finishes inside a couple of seconds. On a loaded machine it does not,
        # and this test failed in the 2026-11-19 suite with the behaviour
        # underneath it correct -- hence 60 rather than 30.
        assert released.wait(60),'and it goes through once the stream has settled'
    finally:
        thread.join(60)
    assert gpu_host.budget.remaining().llm_tokens==gpu_host.task.budget.llm_tokens-2


def test_remote_terminated_backend_refuses_active_local_lease(gpu_host,monkeypatch):
    _,_,_,guard,_=service(gpu_host)
    monkeypatch.setattr(gpu_host.backend,'status',lambda *args:BackendState.GONE)
    with pytest.raises(DriverServiceUnavailable):
        with guard.request():pass


def test_process_identity_required_and_replacement_refused(gpu_host):
    compute,_,driver,_,_=service(gpu_host)
    with pytest.raises(ValueError,match='no process identity'):
        DriverServiceGuard(gpu_host,'controller-v1',driver,require_process_identity=True)
    lease=compute.request(LeaseSpec(Role.DEPLOY,'image',60,gpu=0));compute.wait(lease,'READY',timeout_s=10)
    current=['a'*64]
    register_driver_service(gpu_host,name='controller-v2',lease_id=lease,base_url=driver.base_url,
        model=driver.model,identity_observer=lambda:current[0])
    guard=DriverServiceGuard(gpu_host,'controller-v2',driver,require_process_identity=True)
    with guard.request():pass
    current[0]='b'*64
    with pytest.raises(DriverServiceUnavailable,match='replaced'):
        with guard.request():pass
    assert not gpu_host.gateway._live[lease].rec.state.terminal


@pytest.mark.parametrize('value',[None,True,'',{'pid':1},'not-a-digest'])
def test_invalid_process_observation_never_creates_binding(gpu_host,value):
    compute=gpu_host.host_compute();lease=compute.request(LeaseSpec(Role.DEPLOY,'image',60,gpu=0))
    compute.wait(lease,'READY',timeout_s=10)
    with pytest.raises(DriverServiceUnavailable):
        register_driver_service(gpu_host,name='invalid',lease_id=lease,base_url='http://service/v1',model='model',
            identity_observer=lambda:value)
    assert 'invalid' not in getattr(gpu_host,'_driver_service_bindings',{})
