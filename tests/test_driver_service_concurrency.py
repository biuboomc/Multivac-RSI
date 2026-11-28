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
from multivac_rsi.driver_requests import BudgetedDriverRequests, DriverClientDisconnected
from multivac_rsi.driver_service import (register_driver_service, DriverServiceGuard,
                                         DriverServiceUnavailable, DriverServiceBusy,
                                         CLIENT_IDLE_BOUND_S, DEFAULT_QUEUE_WAIT_S)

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


def start(target, name='worker'):
    """Start one thread now and keep what it raised.

    Several clauses here depend on an order -- the request is inside the
    upstream *before* the teardown begins -- and a helper that starts every
    thread at once cannot establish one: a release that wins the race is
    refused at admission instead of waiting, which is a different story than
    the one being measured.
    """
    errors = []

    def guarded():
        try:
            target()
        except BaseException as error:  # noqa: BLE001 - read from the main thread
            errors.append(error)

    thread = threading.Thread(target=guarded, name=name, daemon=True)
    thread.start()
    return thread, errors


class Threads:
    """Run callables at once and re-raise what they raised, in the main thread."""

    def __init__(self, *targets):
        self.errors = []
        # Daemons: a clause that fails because a request never got its slot
        # leaves that thread waiting, and a non-daemon thread would hold the
        # interpreter open at shutdown -- a mutation run of this file sat at
        # that for its whole 1800 s budget instead of reporting a red.
        self.threads = [threading.Thread(target=self._guarded, args=(target,), daemon=True)
                        for target in targets]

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
    """A configuration that declares nothing behaves as it did before this change.

    What is counted is how many callers were inside the upstream at once, with
    a barrier giving the second one a real chance to be there: a pair of short
    sends measured by their wall clock passes this whether the limit holds or
    not, because starting the second thread takes longer than the send does.
    Both requests must also be answered, so a limit that admits one and never
    frees its slot fails here rather than looking like a limit that held.
    """
    _, _, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    inside, peak, answered, lock = set(), [0], [], threading.Lock()
    both = threading.Barrier(2)

    def send(path, body=None):
        me = threading.get_ident()
        with lock:
            inside.add(me)
            peak[0] = max(peak[0], len(inside))
        try:
            both.wait(timeout=2.0)
        except threading.BrokenBarrierError:
            pass  # the default limit is why the other caller cannot arrive
        with lock:
            inside.discard(me)
        return dict(REPLY)

    def ask(index):
        answered.append(driver.forward_request(payload(index)))

    monkeypatch.setattr(driver, '_send_request', send)
    with Threads(lambda: ask(1), lambda: ask(2)):
        pass
    assert len(answered) == 2, len(answered)
    assert peak[0] == 1, 'callers inside the upstream at once under the default limit: %d' % peak[0]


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

    settled, released_at = [], []

    def ask():
        driver.forward_request(payload(1))
        settled.append(time.monotonic())

    def release():
        compute.release(lease)
        released_at.append(time.monotonic())
        released.set()

    requester, request_errors = start(ask, 'requester')
    assert entered.wait(WAIT_S), 'the request reached the upstream'
    releaser, release_errors = start(release, 'releaser')
    # Two recorded instants, not a duration: without the drain the release
    # returns while the request is still in the upstream (measured at 0.09 s
    # after it starts), and a clause that waited a fixed span for that to
    # become visible would depend on which thread the scheduler runs first.
    time.sleep(0.2)
    proceed.set()
    assert released.wait(WAIT_S), 'the release finishes'
    requester.join(WAIT_S)
    releaser.join(WAIT_S)
    assert not request_errors and not release_errors, (request_errors, release_errors)
    assert settled and released_at, (settled, released_at)
    assert released_at[0] >= settled[0], (
        'the release returned %.3f s before the request settled its accounting'
        % (settled[0] - released_at[0]))


def test_a_draining_service_refuses_a_new_request(gpu_host, monkeypatch):
    """Once a teardown is waiting, the next request is refused rather than queued."""
    compute, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    live = gpu_host.gateway._live[lease]
    entered, proceed = threading.Event(), threading.Event()

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    requester, request_errors = start(lambda: driver.forward_request(payload(1)), 'requester')
    assert entered.wait(WAIT_S), 'the request reached the upstream'
    releaser, release_errors = start(lambda: compute.release(lease), 'releaser')
    deadline = time.monotonic() + WAIT_S
    while not live.service_draining and time.monotonic() < deadline:
        time.sleep(0.02)
    assert live.service_draining, 'the release reached the registry and is waiting'
    with pytest.raises(DriverServiceUnavailable):
        with guard.request():
            pass
    proceed.set()
    requester.join(WAIT_S)
    releaser.join(WAIT_S)
    assert not request_errors and not release_errors, (request_errors, release_errors)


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
    live = gpu_host.gateway._live[lease]
    entered, proceed = threading.Event(), threading.Event()
    outcome = []

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)

    def waiter():
        try:
            with guard.request():
                outcome.append('admitted')
        except DriverServiceUnavailable:
            outcome.append('refused')

    # The order is the whole clause: the second caller has to be *waiting for a
    # slot* before the teardown starts, or its first check sees the draining
    # flag and the re-check after the wait is never reached.
    requester, request_errors = start(lambda: driver.forward_request(payload(1)), 'requester')
    assert entered.wait(WAIT_S), 'the request reached the upstream'
    queued, queued_errors = start(waiter, 'queued')
    deadline = time.monotonic() + WAIT_S
    while len(live.service_inflight) < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.3)
    assert not outcome, 'the second caller is waiting for a slot, not through it'
    releaser, release_errors = start(lambda: compute.release(lease), 'releaser')
    while not live.service_draining and time.monotonic() < deadline + WAIT_S:
        time.sleep(0.02)
    assert live.service_draining, 'the release reached the registry'
    proceed.set()
    queued.join(WAIT_S)
    requester.join(WAIT_S)
    releaser.join(WAIT_S)
    assert outcome == ['refused'], outcome
    assert not request_errors and not queued_errors and not release_errors, (
        request_errors, queued_errors, release_errors)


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


def test_a_queued_request_is_refused_once_the_wait_bound_passes(gpu_host, monkeypatch):
    """A queue in front of the first byte is a wait the client always ends.

    Measured 2026-11-26 on a run of this platform: a request waiting for a slot
    sends no byte, and the client abandons a stream after 300 s without one. So
    an unbounded wait here is a wait the client wins: it gives up, and the
    request it gave up on is dispatched afterwards to a socket nobody reads and
    charged in full -- 20 such requests in one child run. A bound below the
    client's own turns that into an answer the client can still act on.
    """
    compute, lease, spec, guard = service(gpu_host, request_queue_wait_s=0.2)
    driver = metered(gpu_host, spec, guard)
    live = gpu_host.gateway._live[lease]
    entered, proceed = threading.Event(), threading.Event()

    def send(path, body=None):
        entered.set()
        assert proceed.wait(WAIT_S), 'the test never let the holder finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    holder, holder_errors = start(lambda: driver.forward_request(payload(1)), 'holder')
    assert entered.wait(WAIT_S), 'the holder reached the upstream'
    until(lambda: len(live.service_inflight) == 1, 'the holder took the slot')
    with pytest.raises(DriverServiceBusy) as refused:
        with guard.request(bounded=True):
            pass
    assert refused.value.retry_after_s > 0, refused.value.retry_after_s
    # The point of refusing is that the slot is still the holder's: a waiter
    # that was let through would be the oversubscription the limit forbids.
    assert len(live.service_inflight) == 1, live.service_inflight
    proceed.set()
    holder.join(WAIT_S)
    assert not holder_errors, holder_errors


def test_only_a_request_a_client_waits_on_is_refused_at_the_bound(gpu_host, monkeypatch):
    """The bound belongs to the proxy and the bridge, not to the Host.

    A refusal is something to hand a client with a Retry-After. The Host's own
    requests and the readiness probes go through the same guard but have no
    client whose idle bound they could outlast and nobody to answer with 429,
    and a holder has been measured keeping a slot for 936 s -- past the 600 s
    default. So at one slot an in-process request must keep waiting past the
    bound, while a forwarded request queued behind the same holder is refused.
    """
    compute, lease, spec, guard = service(gpu_host, name='client-bound-v1', request_queue_wait_s=0.2)
    driver = metered(gpu_host, spec, guard)
    assert driver._context_bounds_queue, 'the guard can bound a client request'
    live = gpu_host.gateway._live[lease]
    entered, proceed = threading.Event(), threading.Event()

    def send(path, body=None):
        if not entered.is_set():
            entered.set()
            assert proceed.wait(WAIT_S), 'the test never let the holder finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    holder, holder_errors = start(lambda: driver.forward_request(payload(1)), 'holder')
    assert entered.wait(WAIT_S), 'the holder reached the upstream'
    until(lambda: len(live.service_inflight) == 1, 'the holder took the slot')
    host_side, host_errors = start(lambda: driver._request_once(spec.operation, payload(2)), 'host-side')
    def probe_once():
        with guard.request():
            pass
    probe, probe_errors = start(probe_once, 'probe')
    with pytest.raises(DriverServiceBusy):
        driver.forward_request(payload(3))
    time.sleep(0.6)
    assert host_side.is_alive() and not host_errors, host_errors
    assert probe.is_alive() and not probe_errors, probe_errors
    assert len(live.service_inflight) == 1, live.service_inflight
    proceed.set()
    holder.join(WAIT_S)
    host_side.join(WAIT_S)
    probe.join(WAIT_S)
    assert not holder_errors and not host_errors and not probe_errors, (holder_errors, host_errors, probe_errors)
    assert not host_side.is_alive() and not probe.is_alive(), 'both waiters got the slot once the holder left'


def test_the_configured_client_a_proxy_uses_passes_the_bound_through(gpu_host, monkeypatch):
    """The bound reaches a proxy's driver through ``request_scope``, not ``guard.request``.

    In a run the proxy's driver is built by ``configured_model_client``, whose
    request context is its own ``request_scope``. The other clauses hand the
    driver ``guard.request`` directly, so a ``request_scope`` that dropped
    ``bounded`` -- or took it and did not pass it on -- would put every proxy
    request back on the unbounded wait with all of them green. This drives the
    production path: a forwarded request queued behind a holder is refused.
    """
    from types import SimpleNamespace
    from multivac_rsi.driver_transport import configured_model_client, BOUND_VERSION
    bound = SimpleNamespace(
        capabilities=lambda: {'version': BOUND_VERSION, 'enforced_total_tokens': True,
                              'protocols': ['chat_completions']},
        bound_request=lambda path, payload: 64, close=lambda: None)
    monkeypatch.setattr('multivac_rsi.driver_transport.selected_bound_entry',
                        lambda name: SimpleNamespace(load=lambda: lambda **kwargs: bound))
    compute, lease, spec, guard = service(gpu_host, name='scoped-wait-v1', request_queue_wait_s=0.2)
    live = gpu_host.gateway._live[lease]
    held, release = threading.Event(), threading.Event()

    def hold():
        with guard.request():
            held.set()
            assert release.wait(WAIT_S), 'the test never released the slot'

    def never_sent(request, timeout):
        raise AssertionError('a request queued behind the holder reached the upstream')

    transport = {'kind': 'budgeted_proxy', 'bounds_plugin': 'fixture', 'service_binding': 'scoped-wait-v1'}
    with configured_model_client(gpu_host, spec, transport, opener=never_sent) as client:
        assert client._context_bounds_queue, 'request_scope no longer accepts bounded'
        holder, holder_errors = start(hold, 'holder')
        assert held.wait(WAIT_S), 'the holder took the slot'
        queued, queued_errors = start(lambda: client.forward_request(payload(1)), 'queued')
        queued.join(5)
        refused_in_time = not queued.is_alive()
        release.set()
        queued.join(WAIT_S)
        holder.join(WAIT_S)
    assert refused_in_time, 'the forwarded request waited past the bound'
    assert [type(e) for e in queued_errors] == [DriverServiceBusy], queued_errors
    assert not holder_errors, holder_errors
    assert not live.service_inflight, live.service_inflight


def test_the_wait_bound_is_declared_and_defaults_above_the_client_bound(gpu_host):
    """The bound is declared, positive, and larger than the client's own.

    Larger on purpose. The slot's docstring called this "worth a bound the
    caller's own request timeout could give -- it is not reachable from here";
    this is that bound, made reachable, but measurement killed the idea that
    it should undercut the client so the client gets a refusal in time: a
    ``Retry-After`` above the in-tree client's ``retry_max_delay_s`` ends its
    retries on the first 429, one below it buys four attempts inside 90 s, and
    a holder has been measured occupying a slot for 936 s. So the default is
    for the pathological case only, the ordering is recorded rather than
    enforced, and a value *under* the client's bound stays legal because an
    operator may want exactly that.
    """
    _, lease, driver, _ = service(gpu_host, name='declared-wait-v1', request_queue_wait_s=45)
    bindings = gpu_host._driver_service_bindings
    assert bindings['declared-wait-v1'].request_queue_wait_s == 45
    register_driver_service(gpu_host, name='default-wait-v1', lease_id=lease,
                            base_url=driver.base_url, model=driver.model)
    assert bindings['default-wait-v1'].request_queue_wait_s == DEFAULT_QUEUE_WAIT_S
    assert DEFAULT_QUEUE_WAIT_S > CLIENT_IDLE_BOUND_S, (
        'the default is for a holder that never settles, not for a client that is waiting')
    # The shape is checked; the relation is not. A number is a number.
    for index, bad in enumerate((0, -1, 'soon', None, True, float('inf'), float('nan'))):
        with pytest.raises(ValueError, match='request_queue_wait_s'):
            register_driver_service(gpu_host, name='bad-wait-v%d' % index, lease_id=lease,
                                    base_url=driver.base_url, model=driver.model,
                                    request_queue_wait_s=bad)
    assert not [name for name in bindings if name.startswith('bad-wait-v')], sorted(bindings)


def test_a_client_gone_before_dispatch_is_neither_sent_nor_billed(gpu_host):
    """The slot came free after its client had already given up.

    This is the shape measured on ``pkasmoke07-20261126zb``: a request waits
    for the slot, sends no byte while it waits, its client runs out its own
    idle bound, and the request is then dispatched anyway -- a full generation
    written into a closed socket and charged the whole token bound. 20 of them
    in one child run. So the question is asked once the slot is held and
    before anything is reserved, and the answer "gone" ends the request there.
    """
    requests = BudgetedDriverRequests(gpu_host.budget, purpose='agent')
    reached = []

    def send():
        reached.append(True)
        yield b'data: [DONE]\n\n'

    stream = requests.execute_stream(operation='/v1/chat/completions', payload=payload(7),
                                     token_bound=64, send=send, protocol='chat_completions',
                                     client_live=lambda: False)
    with pytest.raises(DriverClientDisconnected):
        next(stream)
    assert reached == [], 'the upstream must not be asked for a reply nobody will read'
    rows = [entry.data for entry in gpu_host.budget.ledger
            if isinstance(entry.data, dict) and entry.data.get('request_budget') == 'v1']
    assert rows == [], 'nothing may be reserved or billed for a client that is gone: %r' % (rows,)


def test_a_client_gone_before_a_non_streaming_request_is_also_not_billed(gpu_host):
    """The same for the non-streaming path, which judges and evaluators use."""
    requests = BudgetedDriverRequests(gpu_host.budget, purpose='agent')
    reached = []

    def send():
        reached.append(True)
        return dict(REPLY)

    with pytest.raises(DriverClientDisconnected):
        requests.execute(operation='/v1/chat/completions', payload=payload(8), token_bound=64,
                         send=send, usage=lambda response: 2, client_live=lambda: False)
    assert reached == []
    rows = [entry.data for entry in gpu_host.budget.ledger
            if isinstance(entry.data, dict) and entry.data.get('request_budget') == 'v1']
    assert rows == [], rows


def test_a_live_client_changes_nothing(gpu_host):
    """The inverse, so the check cannot be satisfied by refusing everything."""
    requests = BudgetedDriverRequests(gpu_host.budget, purpose='agent')
    event = {'id': 'response', 'choices': [], 'usage': dict(REPLY['usage'])}

    def send():
        yield ('data: ' + json.dumps(event) + '\n\n').encode()
        yield b'data: [DONE]\n\n'

    chunks = list(requests.execute_stream(operation='/v1/chat/completions', payload=payload(9),
                                          token_bound=64, send=send, protocol='chat_completions',
                                          client_live=lambda: True))
    assert chunks, 'a live client gets its stream'
    states = [entry.data['state'] for entry in gpu_host.budget.ledger
              if isinstance(entry.data, dict) and entry.data.get('request_budget') == 'v1']
    assert states[0] == 'reserved' and states[-1] == 'settled', states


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


#: A fixed, well-formed process identity: the observer has to return a sha-256
#: hex digest (``_observe_identity``), and these clauses count its calls rather
#: than vary its answer.
IDENTITY = 'a' * 64


class CountedSlots:
    """A lease's slot condition that says how many threads are inside ``wait``.

    ``waiting`` turns "both of them are queued" into a state a clause can wait
    for, and ``wakes`` counts the returns from ``wait``. Both are mutated while
    the caller holds the lease's lifecycle lock, which is the condition's own
    lock, so the counts cannot interleave with each other.
    """

    def __init__(self, inner):
        self._inner, self.waiting, self.wakes = inner, 0, 0

    def wait(self, timeout=None):
        self.waiting += 1
        try:
            return self._inner.wait(timeout)
        finally:
            self.waiting -= 1
            self.wakes += 1

    def notify_all(self):
        self._inner.notify_all()

    def notify(self, n=1):
        self._inner.notify(n)

    def __enter__(self):
        return self._inner.__enter__()

    def __exit__(self, *exception):
        return self._inner.__exit__(*exception)


def until(condition, what, timeout_s=WAIT_S):
    """Wait for a state, not for a span of wall clock.

    The clauses below need a precondition established -- both callers queued,
    the handover done -- before they measure anything, and a fixed sleep for
    that is what decided an earlier clause here on a loaded machine.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError(what)


def test_a_woken_waiter_that_misses_the_slot_does_not_observe_the_deployment(gpu_host, monkeypatch):
    """Waking is cheap: only the waiter that takes a slot pays for the observations.

    Admission leaves the Host twice -- a cluster ``status`` call and, with the
    contract's ``require_process_identity``, a command inside the container,
    bounded at 30 s -- and it does so holding the lease's lifecycle lock. Every
    retirement wakes every waiter, so observing once per wake-up puts a piece
    of the contention this change removes back, in proportion to the queue: K
    waiters cost K-1 container commands per retirement, serialized under that
    lock. What a wake-up must still re-read is the Host's own view of the
    deployment, which costs nothing and is pinned by the clause below.

    Four requests, a limit of 2 and one handover: six observations, one per
    request and one per slot actually taken after a wait. Seven means the
    waiter that lost the race paid for a cluster call and a container command
    to be told the slot was gone.
    """
    observed = []
    _, lease, spec, guard = service(gpu_host, max_concurrent_requests=2,
                                    identity_observer=lambda: observed.append(1) or IDENTITY)
    base = len(observed)
    assert base == 1, 'the binding observes the process once, when it is bound'
    live = gpu_host.gateway._live[lease]
    slots = CountedSlots(live.service_slots)
    live.service_slots = slots
    driver = metered(gpu_host, spec, guard)
    # The first three requests are held in the upstream so that the counts are
    # read from a state that stands still: two holding the slots, then the one
    # that wins the handover holding the slot it took.
    holds = [threading.Event(), threading.Event(), threading.Event()]
    arrived, counting = [], threading.Lock()

    def send(path, body=None):
        with counting:
            arrived.append(1)
            nth = len(arrived)
        if nth <= len(holds):
            assert holds[nth - 1].wait(WAIT_S), 'the test never let request %d finish' % nth
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    with Threads(*[lambda n=n: driver.forward_request(payload(n)) for n in range(1, 5)]) as threads:
        try:
            until(lambda: len(arrived) == 2, 'two requests hold the two slots')
            until(lambda: slots.waiting == 2, 'the other two are queued for a slot')
            assert len(observed) == base + 4, (
                'each request observes the deployment once on arrival: %d' % len(observed))
            holds[0].set()
            until(lambda: len(arrived) == 3 and slots.waiting == 1,
                  'one waiter took the freed slot and the other went back to waiting')
            assert len(observed) == base + 5, (
                'the retirement woke both waiters and only one of them took the slot, so only '
                'one of them should have observed the deployment again -- %d observations, '
                'not %d' % (len(observed), base + 5))
            holds[1].set()
            until(lambda: len(arrived) == 4, 'the second waiter took the second freed slot')
            assert len(observed) == base + 6, (
                'one observation per request and one per slot taken after a wait: %d'
                % len(observed))
        finally:
            for hold in holds:
                hold.set()
        del threads
    assert len(arrived) == 4, 'all four requests reached the upstream'



def kill_the_service(gpu_host, lease, live):
    gpu_host.gateway.kill(lease, 'safety')


def run_the_wall_out(gpu_host, lease, live):
    live.ready_deadline = time.monotonic() - 1.0
    gpu_host.gateway.sweep(timeouts_only=True)


@pytest.mark.parametrize('stop', [kill_the_service, run_the_wall_out],
                         ids=['a safety kill', 'a wall that runs out'])
def test_stopping_the_service_wakes_the_request_waiting_for_a_slot(gpu_host, monkeypatch, stop):
    """Stopping tells the queue, rather than leaving it on the request in flight.

    Three paths stop a bound service from admitting -- a release drains it, a
    safety kill interrupts it, a wall that runs out defers it -- and all three
    set the draining flag. Two of them are here; the release path is covered by
    ``..._refused_when_the_service_stops``, whose own retirement notifies, so
    that clause pins that a woken waiter re-reads the deployment rather than
    that stopping wakes anyone.

    Measured on this branch before the fix, with one request in flight and one
    queued: the kill landed, and the queued request took its refusal 0.085 s
    after the in-flight request was released -- 1.586 s after the kill, which
    is how long the probe held that request. Nothing was lost and nothing
    deadlocked; the queued caller simply waited out the lifetime of a request
    to a service that was already gone, and in production that request is an
    hours-long stream whose socket has yet to notice, while the caller's own
    session deadline runs.
    """
    _, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    live = gpu_host.gateway._live[lease]
    slots = CountedSlots(live.service_slots)
    live.service_slots = slots
    entered, hold, left = threading.Event(), threading.Event(), []

    def send(path, body=None):
        entered.set()
        # Long enough that this request outliving the clause is what a reader
        # sees, rather than this wait timing out and retiring the request --
        # which is how the queued one was woken before the fix, and would make
        # the clause pass for the wrong reason.
        hold.wait(WAIT_S * 2)
        left.append(time.monotonic())
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    first, first_errors = start(lambda: driver.forward_request(payload(1)), 'in-flight')
    refused = []

    def queued():
        try:
            driver.forward_request(payload(2))
        except DriverServiceUnavailable as error:
            refused.append(str(error))

    second, second_errors = start(queued, 'queued')
    try:
        assert entered.wait(WAIT_S), 'the first request reached the upstream'
        until(lambda: slots.waiting == 1, 'the second request is waiting for the slot')
        stop(gpu_host, lease, live)
        second.join(WAIT_S / 3)
        assert not second.is_alive(), (
            'the queued request is still waiting although the service has stopped: nothing '
            'told the queue, so its refusal waits for the request in flight -- whose '
            'remaining lifetime it does not bound')
        # The order is read from recorded state, not from a span: the request
        # in flight has not left the upstream, so its retirement cannot be what
        # woke the queued one.
        assert not left, 'and the request in flight was still in the upstream when it was refused'
        assert refused, second_errors or 'the queued request was not refused at all'
    finally:
        hold.set()
        first.join(WAIT_S)
    assert not second_errors, second_errors


def test_a_request_that_ends_in_an_error_leaves_no_slot_and_no_ref_held(gpu_host, monkeypatch):
    """What the registry holds after an error, which nothing read until now.

    The registration lives in a ``finally`` after the ``yield``, so the caller's
    own error, the upstream's error and a stream dropped half-read all retire
    the request -- by reasoning, and by a reviewer's own instrumented run. No
    clause read it, and a slot held by a request that is already over is a
    service that never admits again: at the default limit of 1 the next caller
    waits for a slot nobody holds, with nothing to show why.
    """
    _, lease, spec, guard = service(gpu_host)
    live = gpu_host.gateway._live[lease]
    with pytest.raises(RuntimeError):
        with guard.request():
            raise RuntimeError('the caller gave up')
    assert not live.service_inflight, 'the caller raised and the slot is still held'

    driver = metered(gpu_host, spec, guard)

    def fails(path, body=None):
        raise OSError('the upstream went away')

    monkeypatch.setattr(driver, '_send_request', fails)
    with pytest.raises(OSError):
        driver.forward_request(payload(1))
    assert not live.service_inflight, 'the upstream raised and the slot is still held'
    assert not gpu_host.budget._driver_refs, 'and the ledger ref gate is clear'

    monkeypatch.setattr(driver, '_send_request', lambda path, body=None: dict(REPLY))
    driver.forward_request(payload(2))
    assert not live.service_inflight, 'and the service still admits and retires a request'


def test_the_wall_deferral_does_not_need_its_caller_to_hold_the_lease_lock(gpu_host, monkeypatch):
    """`_enforce_timeout` has callers on both sides of the lease's lock.

    `Condition.notify_all` raises `RuntimeError: cannot notify on un-acquired
    lock` when the calling thread does not hold the condition's own lock, and
    this function takes no lock of its own. Nine of its ten call sites arrive
    holding one -- seven under `with live.lock`, and `sweep` and `state` under
    `live.lock.acquire(blocking=False)` -- while `_require_ready` arrives
    without, and through it `ssh_grant` and `open_ssh_tunnel`, whose
    `_ssh_state` yields without the lifecycle lock when another thread holds it
    and the lease is RUNNING.

    Telling the queue must not turn those callers' deadline check into an
    exception their own paths have no handler for: not `LeaseRejected`, not
    `BackendObservationError`. The flag is set before the notify, so the side
    effect would land and the caller would get the error anyway.

    The deferral deliberately does not block for the lock -- "a sweep could not
    take the lock while a request held it" is what this branch is standing in
    for -- so the notify is attempted without blocking and skipped when someone
    else holds the lock, which is the behaviour before the notify existed: the
    queue learns at the next retirement.
    """
    _, lease, spec, guard = service(gpu_host)
    driver = metered(gpu_host, spec, guard)
    live = gpu_host.gateway._live[lease]
    entered, hold = threading.Event(), threading.Event()

    def send(path, body=None):
        entered.set()
        assert hold.wait(WAIT_S), 'the test never let the in-flight request finish'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    slots = CountedSlots(live.service_slots)
    live.service_slots = slots
    thread, errors = start(lambda: driver.forward_request(payload(1)), 'in-flight')
    refused = []

    def queued():
        try:
            driver.forward_request(payload(2))
        except DriverServiceUnavailable as error:
            refused.append(str(error))

    second, second_errors = start(queued, 'queued')
    try:
        assert entered.wait(WAIT_S), 'the request reached the upstream'
        until(lambda: slots.waiting == 1, 'the second request is waiting for the slot')
        live.ready_deadline = time.monotonic() - 1.0
        # No lock held here, which is the whole point of the clause.
        gpu_host.gateway._enforce_timeout(live)
        assert live.service_draining, 'the wall still stops the service admitting'
        assert not live.rec.state.terminal, 'and the lease is not torn down under the request'
        # And the queue is told even from here: a waiter sits inside
        # ``wait()``, which holds no lock, so the non-blocking acquire gets it.
        second.join(WAIT_S / 3)
        assert not second.is_alive(), (
            'the queued request is still waiting: the deferral set the flag but nothing '
            'woke the queue, so its refusal waits for the request in flight')
        assert refused, second_errors or 'the queued request was not refused at all'
    finally:
        hold.set()
        thread.join(WAIT_S)
        second.join(WAIT_S)
    assert not errors, errors
    assert not second_errors, second_errors
def test_a_request_waiting_for_a_slot_holds_no_tokens(gpu_host, monkeypatch):
    """Measured: the queue in front of a service costs latency, not budget.

    ``DriverServiceBinding.request`` is entered from
    ``OpenAICompatibleDriver._request_context``, which all three metered call
    sites wrap *around* ``BudgetedDriverRequests.execute`` -- and ``execute``
    itself takes the same-payload gate (``driver_requests.py``) before
    ``_execute_once`` reserves. So both of the platform's own waits sit in
    front of ``reserve_tokens``: a queued request has reserved nothing, and a
    refusal issued from either of them cannot leave a bound held. The full
    bound an abandoned request is charged comes from ``send()`` raising, which
    is the upstream's failure and settles ``uncertain``.

    This clause is the measurement rather than the reading, because the
    opposite reading -- that a queued request is charged while it waits -- is
    what a 0-token settlement for self-refusal would have been built to fix.
    """
    _, _, spec, guard = service(gpu_host, max_concurrent_requests=1)
    driver = metered(gpu_host, spec, guard)
    bound = 64  # ``metered``'s request_token_bound, named here as the unit.
    inside, release, entered = threading.Event(), threading.Event(), []

    def send(path, body=None):
        entered.append(body)
        inside.set()
        assert release.wait(WAIT_S), 'the holding request was never released'
        return dict(REPLY)

    monkeypatch.setattr(driver, '_send_request', send)
    holder, holder_errors = start(lambda: driver.forward_request(payload(1)), 'holder')
    assert inside.wait(WAIT_S), 'the first request never reached the upstream'
    queued, queued_errors = start(lambda: driver.forward_request(payload(2)), 'queued')
    try:
        # The only wait between ``forward_request`` and ``send`` is the
        # binding's, so a second request that has not entered ``send`` is at
        # the slot. Read the budget repeatedly while it is there.
        held = []
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            assert len(entered) == 1, 'the second request was admitted while the slot was taken'
            held.append(gpu_host.budget._held_tokens())
            time.sleep(0.05)
        assert queued.is_alive(), 'the queued request neither ran nor waited'
        assert set(held) == {bound}, (
            'a queued request holds tokens of its own: one bound is %d and the budget held %r'
            % (bound, sorted(set(held))))
    finally:
        release.set()
        holder.join(WAIT_S)
        queued.join(WAIT_S)
    assert not holder_errors and not queued_errors, (holder_errors, queued_errors)
    assert len(entered) == 2, entered
    assert gpu_host.budget._held_tokens() == 0, 'both requests settled, so nothing stays held'
