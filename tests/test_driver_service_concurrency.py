"""One bound service admits as many requests at once as it was told to, and no more.

``DriverServiceGuard.request`` held the lease's lifecycle lock across the whole
upstream call, so every request to one managed service took its turn: the
reference arm of ``pkasmoke08-20261123zb`` produced 554,452 output tokens in
12,213 s -- 45.4 tok/s, the single-stream rate of the card it ran on (44.1
tok/s measured on 2026-11-25), while two evaluated sessions were in flight.

These clauses pin the shape that replaces it: the lock is held to admit a
request and to retire it, the request itself runs outside it, and what a
teardown has to wait for is the in-flight registry rather than the lock. The
limit is declared (``driver_service.options.max_concurrent_requests``) and
defaults to 1, so a configuration that says nothing behaves as it did before.
"""
import json
import threading
import time

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
from multivac_rsi.budget import TokenBudgetRejected
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.driver_requests import BudgetedDriverRequests
from multivac_rsi.driver_service import (register_driver_service, DriverServiceGuard,
                                         DriverServiceUnavailable)

#: Long enough that a thread that is waiting for something that will never
#: come is reported as that, rather than as a flake on a loaded machine.
WAIT_S = 30.0
REPLY = {'id': 'response', 'choices': [],
         'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}


def service(host, *, name='controller-v1', **options):
    compute = host.host_compute()
    lease = compute.request(LeaseSpec(Role.DEPLOY, 'image', 60, gpu=0))
    compute.wait(lease, 'READY', timeout_s=10)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://service/v1', model='model')
    register_driver_service(host, name=name, lease_id=lease, base_url=driver.base_url,
                            model=driver.model, **options)
    return compute, lease, driver, DriverServiceGuard(host, name, driver)


def metered(host, spec, guard):
    return OpenAICompatibleDriver(spec, budget=host.budget, request_token_bound=lambda *args: 64,
                                  request_context=guard.request)


def payload(n):
    """Distinct request bytes, so the same-payload gate is not what is measured."""
    return json.dumps({'model': 'model', 'messages': [{'role': 'user', 'content': 'q%d' % n}]}).encode()


class Threads:
    """Run callables at once and re-raise what they raised, in the main thread."""

    def __init__(self, *targets):
        self.errors = []
        self.threads = [threading.Thread(target=self._guarded, args=(target,)) for target in targets]

    def _guarded(self, target):
        try:
            target()
        except BaseException as error:  # noqa: BLE001 - reported from the main thread
            self.errors.append(error)

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *exception):
        for thread in self.threads:
            thread.join(WAIT_S * 2)
        if exception[0] is None and self.errors:
            raise self.errors[0]
        return False


def test_two_requests_overlap_in_time_when_the_limit_admits_two(gpu_host, monkeypatch):
    """The clause the lock could not pass: two upstream calls in flight at once."""
    _, _, spec, guard = service(gpu_host, max_concurrent_requests=2)
    driver = metered(gpu_host, spec, guard)
    both, spans = threading.Barrier(2), []

    def send(path, body=None):
        start = time.monotonic()
        try:
            both.wait(timeout=WAIT_S)
        except threading.BrokenBarrierError as error:
            raise AssertionError(
                'the second request never reached the upstream while the first was in it, '
                'so the two were serialized') from error
        spans.append((start, time.monotonic()))
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    with Threads(lambda: driver.forward_request(payload(1)),
                 lambda: driver.forward_request(payload(2))):
        pass
    assert len(spans) == 2, spans
    (first_in, first_out), (second_in, second_out) = sorted(spans)
    assert second_in < first_out, (
        'the two upstream calls did not overlap: %.3f..%.3f and %.3f..%.3f'
        % (first_in, first_out, second_in, second_out))


def test_the_default_limit_keeps_one_request_in_flight(gpu_host, monkeypatch):
    """A configuration that declares nothing behaves as it did before this change."""
    _, _, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    spans, lock = [], threading.Lock()

    def send(path, body=None):
        start = time.monotonic()
        time.sleep(0.05)
        with lock:
            spans.append((start, time.monotonic()))
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    with Threads(lambda: driver.forward_request(payload(1)),
                 lambda: driver.forward_request(payload(2))):
        pass
    assert len(spans) == 2, spans
    (first_in, first_out), (second_in, second_out) = sorted(spans)
    assert first_out <= second_in, (
        'two upstream calls overlapped under the default limit: %.3f..%.3f and %.3f..%.3f'
        % (first_in, first_out, second_in, second_out))


def test_a_release_waits_for_the_request_in_flight(gpu_host, monkeypatch):
    """The contract the lock used to provide, now provided by the registry.

    ``test_release_waits_for_stream_to_finish_accounting`` asserts this for a
    stream by watching the lease lock. Here it is the plain request path, and
    what is watched is the release itself: it must not return while an upstream
    call is in flight, and it must return once that call has settled.
    """
    compute, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    entered, proceed, released = threading.Event(), threading.Event(), threading.Event()

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)

    def release():
        compute.release(lease)
        released.set()

    with Threads(lambda: driver.forward_request(payload(1)), release) as threads:
        assert entered.wait(WAIT_S), 'the request reached the upstream'
        time.sleep(0.2)
        assert not released.is_set(), 'and the release cannot finish while it is in flight'
        proceed.set()
        assert released.wait(WAIT_S), 'it finishes once the request has settled'
        del threads


def test_a_draining_service_refuses_a_new_request(gpu_host, monkeypatch):
    """Once a teardown is waiting, the next request is refused rather than queued."""
    compute, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    entered, proceed = threading.Event(), threading.Event()

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    with Threads(lambda: driver.forward_request(payload(1)),
                 lambda: compute.release(lease)) as threads:
        assert entered.wait(WAIT_S), 'the request reached the upstream'
        time.sleep(0.2)
        with pytest.raises(DriverServiceUnavailable):
            with guard.request():
                pass
        proceed.set()
        del threads


def test_a_forced_kill_does_not_wait_and_records_what_it_interrupted(gpu_host, monkeypatch):
    """A safety kill is forced, so it says how many requests it cut."""
    _, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    entered, proceed, killed = threading.Event(), threading.Event(), threading.Event()

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)

    def kill():
        gpu_host.gateway.kill(lease, 'safety')
        killed.set()

    with Threads(lambda: driver.forward_request(payload(1)), kill) as threads:
        assert entered.wait(WAIT_S), 'the request reached the upstream'
        try:
            assert killed.wait(WAIT_S), 'a forced kill does not wait for the request in flight'
        finally:
            proceed.set()
        del threads
    notes = [entry for entry in gpu_host.budget.ledger
             if (entry.note or '').startswith('driver_service_requests_interrupted')]
    assert notes and notes[0].note.endswith('1'), [entry.note for entry in gpu_host.budget.ledger]


def test_a_wall_that_runs_out_mid_request_is_deferred_not_forced(gpu_host, monkeypatch):
    """A lease whose wall ends under an in-flight request is not torn down yet.

    The lifecycle lock deferred this by accident: a sweep could not take the
    lock while a request held it. A request cut there settles as uncertain and
    takes the run's ending with it, so the deferral is now explicit -- the
    service stops admitting and the wall is enforced on the next sweep, which
    bounds the overrun by the requests already admitted, as the lock did.
    """
    _, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    live = gpu_host.gateway._live[lease]
    entered, proceed = threading.Event(), threading.Event()

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    with Threads(lambda: driver.forward_request(payload(1))) as threads:
        assert entered.wait(WAIT_S), 'the request reached the upstream'
        live.ready_deadline = time.monotonic() - 1.0
        gpu_host.gateway.sweep(timeouts_only=True)
        assert not live.rec.state.terminal, 'the lease is not torn down under a request in flight'
        assert live.service_draining, 'but it has stopped admitting'
        proceed.set()
        del threads
    gpu_host.gateway.sweep(timeouts_only=True)
    assert live.rec.state.terminal, 'and the wall is enforced once the request has returned'


def test_a_request_waiting_for_a_slot_is_refused_when_the_service_stops(gpu_host, monkeypatch):
    """The deployment is checked again after every wait, not only on arrival.

    A slot frees at the moment the service stops: the request that was queued
    behind it must be refused rather than handed a deployment that is going
    away.
    """
    compute, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    entered, proceed, draining = threading.Event(), threading.Event(), threading.Event()
    outcome = []

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)

    def waiter():
        assert draining.wait(WAIT_S), 'the release had set the service draining'
        try:
            with guard.request():
                outcome.append('admitted')
        except DriverServiceUnavailable:
            outcome.append('refused')

    def release():
        compute.release(lease)

    live = gpu_host.gateway._live[lease]
    with Threads(lambda: driver.forward_request(payload(1)), release, waiter) as threads:
        assert entered.wait(WAIT_S), 'the request reached the upstream'
        for _ in range(int(WAIT_S * 20)):
            if live.service_draining:
                break
            time.sleep(0.05)
        assert live.service_draining, 'the release reached the registry'
        draining.set()
        time.sleep(0.2)
        proceed.set()
        del threads
    assert outcome == ['refused'], outcome


def test_the_declared_limit_reaches_the_binding_and_is_bounded(gpu_host):
    """The number a configuration declares is the number the guard reads.

    One lease carries every binding here: a lease apiece would hit the
    gateway's own concurrent-lease quota, which is not what this measures.
    """
    _, lease, driver, _ = service(gpu_host, name='declared-v1', max_concurrent_requests=4)
    bindings = gpu_host._driver_service_bindings
    assert bindings['declared-v1'].max_concurrent_requests == 4
    register_driver_service(gpu_host, name='default-v1', lease_id=lease,
                            base_url=driver.base_url, model=driver.model)
    assert bindings['default-v1'].max_concurrent_requests == 1
    for index, bad in enumerate((0, -1, 65, 1.0, True, '2')):
        with pytest.raises(ValueError, match='max_concurrent_requests'):
            register_driver_service(gpu_host, name='bad-v%d' % index, lease_id=lease,
                                    base_url=driver.base_url, model=driver.model,
                                    max_concurrent_requests=bad)
    assert not [name for name in bindings if name.startswith('bad-v')], sorted(bindings)


def test_concurrent_reservations_do_not_oversubscribe(gpu_host):
    """A regression guard, not a red: ``_held_tokens`` already counts the
    outstanding bounds. It is here because the limit is what used to make it
    unreachable -- one request at a time can never oversubscribe."""
    budget = gpu_host.budget
    cap = budget.spec.llm_tokens
    bound = cap // 2
    requests = BudgetedDriverRequests(budget, purpose='agent')
    admitted, rejected = [], []
    lock = threading.Lock()

    def reserve(n):
        try:
            budget.reserve_tokens('r%d' % n, bound, ref='driver-request:r%d' % n, purpose='agent')
        except TokenBudgetRejected:
            with lock:
                rejected.append(n)
        else:
            with lock:
                admitted.append(n)

    with Threads(*[lambda n=n: reserve(n) for n in range(3)]):
        pass
    assert len(admitted) == 2 and len(rejected) == 1, (admitted, rejected)
    assert sum(bound for _ in admitted) <= cap
    del requests


def test_identical_concurrent_requests_do_not_refuse_each_other(gpu_host, monkeypatch):
    """Same request bytes, same ``ref``: the second waits for the first instead
    of being refused.

    ``reserve_tokens`` refuses a reservation whose ``ref`` another reserved or
    dispatched request already holds when a cumulative cap is set
    (``TokenUsageUnresolved``), which is what keeps a client's own resend from
    being admitted twice. One request at a time could never meet it; more than
    one can, so identical payloads are serialized on that ref.
    """
    requests = BudgetedDriverRequests(gpu_host.budget, purpose='agent')
    body = json.dumps({'model': 'model', 'stream': True}).encode()
    event = {'id': 'response', 'choices': [], 'usage': dict(REPLY['usage'])}
    started, settled = threading.Barrier(2), []

    def send():
        yield ('data: ' + json.dumps(event) + '\n\n').encode()
        yield b'data: [DONE]\n\n'

    def one():
        stream = requests.execute_stream(operation='/v1/chat/completions', payload=body,
                                         token_bound=64, send=send, protocol='chat_completions',
                                         reject_unresolved=True)
        next(stream)
        try:
            started.wait(timeout=WAIT_S)
        except threading.BrokenBarrierError:
            pass  # the other thread is waiting for this one's ref, which is the point
        list(stream)
        settled.append(True)

    with Threads(one, one):
        pass
    assert len(settled) == 2, settled
    rows = [entry.data for entry in gpu_host.budget.ledger
            if isinstance(entry.data, dict) and entry.data.get('request_budget') == 'v1']
    states = {}
    for row in rows:
        states.setdefault(row['request_id'], []).append(row['state'])
    assert len(states) == 2, states
    for request_id, seen in states.items():
        assert seen[0] == 'reserved' and seen[-1] == 'settled', (request_id, seen)
