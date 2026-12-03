"""Serving a second adapter on the deployment a service already holds.

``prepare`` used to be one method and a managed service served one set of
weights for the life of its run: ``SERVICE_BINDING``'s own comment says *one
managed service per run*, and the placeholders a configuration names are
resolved once, when the configuration loads
(``RunConfig.load`` -> ``self_iteration.placeholders``). A run that is meant to
follow its own best candidate needs the weights behind that one service to
change at a round boundary, and the cheap way to change them is **not** a new
lease:

* the base is already in ``/job/model`` -- a 27B base measured at 51.77 GiB,
  which a new lease would transfer again;
* a new lease re-enters placement, and in the window either two cards are held
  or none is, and a placement that fails leaves the stack with no service;
* a new lease carries a fresh ``ttl_s``, so the declared ceiling would have to
  grow (``budget.py``: ``gpu_s = held_s * gpu_count``).

So ``prepare`` is now ``acquire`` (the lease, the base, the staged runtime --
once) followed by ``serve`` (this adapter, a server, its bounds, a receipt --
again whenever asked), and ``reload`` is "stop the process and serve again".
This file is about what has to stay true across the second serving; that
``prepare`` itself is unchanged is held by the files that already drove it
(``test_model_service_contract.py``, ``test_adapter_merge_on_serve.py``).
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.artifacts import path_identity
from multivac_rsi.driver_services.contract import (ADAPTER_TARGET, MERGED_TARGET, MERGE_SCRIPT,
                                                   ManagedModelService, WEIGHTS_TARGET,
                                                   environment_argv)

IMAGE = 'registry.example/serving@sha256:' + 'd' * 64
ADAPTER_CONFIG = {'peft_type': 'LORA', 'r': 16, 'lora_alpha': 32, 'target_modules': ['q_proj']}
MERGE_REPORT = {'ok': True, 'sha256': 'f' * 64, 'bytes': 55_586_114_863, 'files': 19,
                'loader': 'AutoModelForCausalLM', 'companions': []}



@pytest.fixture(autouse=True)
def _proxy_environment_of_its_own(monkeypatch):
    """Every clause gets its own NO_PROXY / no_proxy.

    ``serve`` writes these two keys on the process environment and only
    ``close`` puts them back, so until this existed one clause's value was the
    next clause's starting point and the growth above compounded across the
    whole file: 22 clauses reached 922.9 MiB of RSS, while the same clauses run
    one process each peaked at 77 MiB. That is why a per-clause run could not
    see it -- each clause started clean. Autouse, because the next clause
    added to this file should not have to remember.
    """
    monkeypatch.setenv('NO_PROXY', 'keep.me')
    monkeypatch.setenv('no_proxy', 'keep.me')

def base_dir(root, *, model_type='llama', architectures=('LlamaForCausalLM',)):
    root.mkdir(parents=True)
    (root / 'config.json').write_text(json.dumps(
        {'model_type': model_type, 'architectures': list(architectures)}))
    (root / 'model.safetensors').write_bytes(b'base-weights')
    return root


def adapter_dir(root, *, weights=b'adapter-weights'):
    """Distinct bytes, so two adapters have distinct digests in the receipts."""
    root.mkdir(parents=True)
    (root / 'adapter_config.json').write_text(json.dumps(ADAPTER_CONFIG))
    (root / 'adapter_model.safetensors').write_bytes(weights)
    return root


class Library(ManagedModelService):
    receipt_schema_version = 'multivac_rsi.reviewed_context_bound.v1'
    evidence_kind = 'reload-test-only'

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        return [*environment_argv(environment), self.python, '-m', 'example.serve',
                '--weights', weights, *(['--adapter', adapter] if adapter else []),
                '--name', driver.model, '--window', str(self.context)]

    def endpoint_serves(self, models, driver):
        return any(row['id'] == driver.model and row['window'] == self.context
                   for row in models['data'])

    def bound_probe_source(self):
        return Path(__file__)


def service_for(tmp_path, *, base, adapter=None, **options):
    """A library service over this base, with anything else the caller names.

    The declared resources are a mapping the caller overrides rather than
    keywords pinned in the call: a clause about a service holding no card
    passes gpu=0, and pinning gpu=1 here made that a duplicate keyword
    instead of an override.
    """
    declared = {'image': IMAGE, 'model_source': base, 'runtime_source_root': tmp_path,
                'context': 4096, 'output_allowance': 256, 'ttl_s': 900, 'gpu': 1,
                'cpu': 2, 'mem_gb': 8, 'ready_timeout_s': 30, 'port': 8111,
                'adapter_source': adapter}
    return Library(**{**declared, **options})


def doubles(monkeypatch, tmp_path, service, driver):
    """Like ``test_adapter_merge_on_serve.doubles``, but it records *lists*.

    One launch and one lease are enough to check a single serving; a reload is
    exactly the question of how many of each there were, so every call is kept
    in order.
    """
    calls = {'put': [], 'get': [], 'exec': [], 'journal': [], 'launch': [], 'stop': [],
             'leases': [], 'bind': [], 'device': []}
    artifact = tmp_path / 'from_worker.json'
    artifact.write_text(json.dumps({'probe': 'fixture'}) + '\n')

    class Compute:
        def request(self, spec):
            calls['leases'].append(spec)
            return 'L1'

        def put(self, lease, source, target):
            calls['put'].append((str(source), target))

        def get(self, lease, path):
            calls['get'].append(path)
            return path

        def connect_exec(self, lease, argv, timeout_s=None):
            calls['exec'].append(list(argv))
            if argv[:1] == ['nvidia-smi']:
                # Each queued line is one answer that still names a compute
                # app; an empty queue is a card that has come back.
                held = calls['device'].pop(0) if calls['device'] else ''
                return SimpleNamespace(exit_code=0, timed_out=False, stdout=held)
            if argv[:2] == ['python3', '-c']:
                return SimpleNamespace(exit_code=0, timed_out=False, stdout='10.0.0.9\n')
            if any(MERGE_SCRIPT in part for part in argv):
                return SimpleNamespace(exit_code=0, timed_out=False,
                                       stdout=json.dumps(MERGE_REPORT) + '\n')
            return SimpleNamespace(exit_code=0, timed_out=False,
                                   stdout=json.dumps({'ok': True}) + '\n')

    compute = Compute()
    journal = SimpleNamespace(append=lambda event, **fields: calls['journal'].append((event, fields)))

    def stop(lease, *, port, expect_identity, identity_profile, grace_s=60):
        # Both required here, not defaulted: the method has no default for
        # either, and a double that supplies one hides the call it is meant
        # to witness.
        calls['stop'].append({'lease': lease, 'port': port,
                              'expect_identity': expect_identity,
                              'identity_profile': identity_profile})
        return True

    def launch(lease, *, weight_dir, public_host, argv, port):
        calls['launch'].append({'weight_dir': weight_dir, 'argv': list(argv), 'port': port})
        return 'http://10.0.0.9:' + str(port)

    host = SimpleNamespace(host_compute=lambda: compute, run_dir=tmp_path, budget=None,
                           _driver_service_bindings={},
                           artifacts=SimpleNamespace(resolve=lambda value: artifact),
                           trajectory_journal=lambda: journal,
                           serve_process_alive=lambda lease, port: True,
                           stop_model_service=stop, launch_model_service=launch)
    monkeypatch.setattr('multivac_rsi.agent_cpu.stage_platform_runtime',
                        lambda *args, **kwargs: {'PYTHONPATH': '/opt/runtime'})
    monkeypatch.setattr('multivac_rsi.compute.readiness.wait_compute_ready', lambda *a, **k: None)
    # Both binders are stood in for, and which one a serving reached for is
    # recorded. A name can be bound once -- ``register_driver_service``
    # refuses a second binding under the same name -- so that choice is the
    # difference between a reload that serves and one that raises, and a
    # double standing in for only the first would hide it. It did hide it:
    # these tests passed over a ``serve`` that registered every time.
    # and the stand-ins keep a registry of their own, because the dispatcher
    # reads it to decide: a double that recorded the call without binding
    # anything would send every serving down the registering path.
    bound = SimpleNamespace(process_identity='identity')

    def register(host, *, name, **kwargs):
        calls['bind'].append('register')
        host._driver_service_bindings[name] = bound
        return bound

    def rearm(host, *, name, **kwargs):
        calls['bind'].append('rearm')
        return host._driver_service_bindings[name]

    monkeypatch.setattr('multivac_rsi.driver_service.register_driver_service', register)
    monkeypatch.setattr('multivac_rsi.driver_service.rearm_driver_service', rearm)
    monkeypatch.setattr('multivac_rsi.driver_service.DriverServiceGuard',
                        lambda *a, **k: SimpleNamespace(request=lambda: __import__(
                            'contextlib').nullcontext()))
    monkeypatch.setattr('multivac_rsi.driver_services.contract.LinuxProcessIdentityObserver',
                        lambda *a, **k: (lambda: 'identity'))

    class Opener:
        def open(self, url, timeout=None):
            import io
            return io.BytesIO(json.dumps(
                {'data': [{'id': driver.model, 'window': service.context}]}).encode())

    monkeypatch.setattr('urllib.request.build_opener', lambda *a, **k: Opener())

    class Driver:
        def __init__(self, *args, **kwargs):
            self._usage = {'prompt_tokens': 0, 'completion_tokens': 0}

        def request_json(self, path, payload):
            self._usage = {'prompt_tokens': self._usage['prompt_tokens'] + 7,
                           'completion_tokens': self._usage['completion_tokens'] + 1}

        def usage(self):
            return dict(self._usage)

    monkeypatch.setattr('multivac_rsi.agent_driver.OpenAICompatibleDriver', Driver)
    (tmp_path / 'control').mkdir()
    return host, calls


def spec() -> AgentDriverSpec:
    return AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='rsi-driver')


def receipts(tmp_path):
    return sorted(p.name for p in (tmp_path / 'control/driver_service').glob('reviewed_receipt*.json'))


def served_adapter(tmp_path, name):
    document = json.loads((tmp_path / 'control/driver_service' / name).read_text())
    return (document.get('adapter_serving') or {}).get('adapter_sha256')


# -- the lease, the card and the base stay where they are -----------------

def _reload_pair(calls):
    """The started/finished pair of one reload, matched by ``reload_id``.

    Matched by the id and not by adjacency: two lines that happen to sit next
    to each other in one run say nothing about a run with two reloads, and
    "pair phases on an id, not on event order" is the discipline the stop
    guard's own docstring states.
    """
    started = [f for event, f in calls['journal'] if event == 'driver_service_reload_started']
    finished = [f for event, f in calls['journal'] if event == 'driver_service_reload_finished']
    assert len(started) == 1, 'exactly one start line: %r' % (started,)
    assert len(finished) == 1, (
        'a reload must always end with a line, whatever happened: %r' % (finished,))
    assert started[0]['reload_id'] == finished[0]['reload_id'], (
        'the pair must be joinable by id: %r vs %r' % (started[0], finished[0]))
    assert started[0]['reload_id'], 'the id must not be empty'
    return started[0], finished[0]


def test_a_reload_serves_the_next_adapter_without_taking_another_lease(tmp_path, monkeypatch):
    """The whole point: one lease, one base transfer, two adapters, two servers."""
    base = base_dir(tmp_path / 'base')
    first, second = (adapter_dir(tmp_path / 'a1'),
                     adapter_dir(tmp_path / 'a2', weights=b'second-adapter-weights'))
    service = service_for(tmp_path, base=base, adapter=first, base_revision='r1')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=second)

    assert len(calls['leases']) == 1, 'a reload must not take a second deployment'
    assert [target for _, target in calls['put']].count(WEIGHTS_TARGET) == 1, (
        'the base is already in the deployment; transferring it again is the cost '
        'this design exists to avoid: %r' % calls['put'])
    assert [source for source, target in calls['put'] if target == ADAPTER_TARGET] == [
        str(first), str(second)]
    assert len(calls['launch']) == 2, 'the server is started again, not reused'
    assert len(calls['stop']) == 1 and calls['stop'][0]['port'] == service.port
    assert service.servings == 2


def test_the_process_is_stopped_before_the_next_one_is_launched(tmp_path, monkeypatch):
    """Two servers on one card at once is what the card cannot hold."""
    base = base_dir(tmp_path / 'base')
    service = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    order = []
    inner_stop = host.stop_model_service
    inner_launch = host.launch_model_service
    host.stop_model_service = lambda *a, **k: (order.append('stop'), inner_stop(*a, **k))[1]
    host.launch_model_service = lambda *a, **k: (order.append('launch'), inner_launch(*a, **k))[1]

    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'two'))

    assert order == ['launch', 'stop', 'launch'], order


# -- what each serving leaves behind --------------------------------------


def test_a_reload_writes_a_receipt_of_its_own_and_leaves_the_first(tmp_path, monkeypatch):
    """A run with a reload has to be able to say which weights served when.

    The first serving keeps the name a receipt consumer already knows, so the
    numbering starts at the second.
    """
    base = base_dir(tmp_path / 'base')
    first = adapter_dir(tmp_path / 'a1')
    second = adapter_dir(tmp_path / 'a2', weights=b'second-adapter-weights')
    service = service_for(tmp_path, base=base, adapter=first, base_revision='r1')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    result = service.reload(host, driver, adapter_source=second)

    assert receipts(tmp_path) == ['reviewed_receipt-2.json', 'reviewed_receipt.json']
    assert served_adapter(tmp_path, 'reviewed_receipt.json') == path_identity(first)['sha256']
    assert served_adapter(tmp_path, 'reviewed_receipt-2.json') == path_identity(second)['sha256']
    assert path_identity(first)['sha256'] != path_identity(second)['sha256'], (
        'the fixture must make two different adapters, or this clause proves nothing')
    second_receipt = json.loads((tmp_path / 'control/driver_service/reviewed_receipt-2.json').read_text())
    assert second_receipt['serving'] == 2
    assert result['bounds_options']['receipt'].endswith('reviewed_receipt-2.json')
    # And the probe artifacts the receipt names are its own, not the first one's.
    assert Path(second_receipt['negative_test']['path']).name == 'negative_test-2.json'
    assert (tmp_path / 'control/driver_service/negative_test.json').is_file()


def test_the_reload_says_what_it_moved_from_and_to(tmp_path, monkeypatch):
    base = base_dir(tmp_path / 'base')
    first = adapter_dir(tmp_path / 'a1')
    second = adapter_dir(tmp_path / 'a2', weights=b'two')
    service = service_for(tmp_path, base=base, adapter=first)
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=second)

    started = [fields for event, fields in calls['journal'] if event == 'driver_service_reload_started']
    assert len(started) == 1
    assert started[0]['previous_adapter_dir'] == str(first)
    assert started[0]['adapter_dir'] == str(second)


# -- going back to the bare base ------------------------------------------


def test_a_reload_to_the_bare_base_takes_the_adapter_out_of_the_deployment(tmp_path, monkeypatch):
    """Generation 0's shape, reached from a later one.

    Leaving ``/job/adapter`` behind would hand the next server an adapter the
    receipt does not name.
    """
    base = base_dir(tmp_path / 'base')
    service = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=None)

    assert ['rm', '-rf', ADAPTER_TARGET] in calls['exec']
    assert service.adapter_source is None and service.adapter is None
    second = json.loads((tmp_path / 'control/driver_service/reviewed_receipt-2.json').read_text())
    assert 'adapter_serving' not in second
    assert '--adapter' not in calls['launch'][1]['argv']


def test_a_merged_tree_goes_before_the_next_one_is_built(tmp_path, monkeypatch):
    """``merge_on_serve``: the merged weights belong to the adapter that is leaving."""
    base = base_dir(tmp_path / 'base', model_type='qwen3_5',
                    architectures=('Qwen3_5ForConditionalGeneration',))
    service = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'a1'),
                          native_adapter_unsupported_architectures=('qwen3_5',))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    merges_before = sum(1 for argv in calls['exec'] if any(MERGE_SCRIPT in p for p in argv))
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'two'))

    removal = calls['exec'].index(['rm', '-rf', MERGED_TARGET])
    merges = [i for i, argv in enumerate(calls['exec']) if any(MERGE_SCRIPT in p for p in argv)]
    assert merges_before == 1 and len(merges) == 2
    assert merges[0] < removal < merges[1], (
        'the first merged tree must go before the second is built: %r' % calls['exec'])
    assert calls['launch'][1]['weight_dir'] == MERGED_TARGET


# -- the traps a repeatable half brings with it ---------------------------


def test_the_proxy_environment_is_the_one_from_before_this_service_touched_it(
        tmp_path, monkeypatch):
    """Captured once, not once per serving.

    ``serve`` sets NO_PROXY so the Host can reach the deployment directly, and
    saves what was there to put back in ``close``. Saving it again on the
    second serving would save the value this service itself wrote, and the run
    would never get its own proxy settings back.
    """
    monkeypatch.setenv('NO_PROXY', 'keep.me')
    monkeypatch.setenv('no_proxy', 'keep.me')
    base = base_dir(tmp_path / 'base')
    service = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'two'))

    assert service.proxy_environment == {'NO_PROXY': 'keep.me', 'no_proxy': 'keep.me'}


def test_a_service_that_has_not_served_cannot_reload(tmp_path, monkeypatch):
    """There is nothing to stop and no lease to serve on."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'))
    host, _ = doubles(monkeypatch, tmp_path, service, spec())
    with pytest.raises(ValueError, match='after it has served'):
        service.reload(host, spec(), adapter_source=adapter_dir(tmp_path / 'a1'))


def test_serving_without_acquiring_is_refused(tmp_path, monkeypatch):
    """``serve`` needs what ``acquire`` staged; it does not stage it again."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'))
    host, _ = doubles(monkeypatch, tmp_path, service, spec())
    service.lease = 'L1'
    service.compute = host.host_compute()
    with pytest.raises(ValueError, match='has acquired'):
        service.serve(host, spec())


def test_preparing_is_acquiring_and_then_serving(tmp_path, monkeypatch):
    """The split is an identity, not a rewrite.

    Two services with the same declaration, one driven through ``prepare`` and
    one through ``acquire`` then ``serve``, make the same calls in the same
    order.
    """
    driver = spec()
    recorded = []
    for through_prepare in (True, False):
        room = tmp_path / ('prepare' if through_prepare else 'halves')
        room.mkdir()
        service = service_for(room, base=base_dir(room / 'base'),
                              adapter=adapter_dir(room / 'a1'), base_revision='r1')
        host, calls = doubles(monkeypatch, room, service, driver)
        if through_prepare:
            service.prepare(host, driver)
        else:
            service.acquire(host, driver)
            service.serve(host, driver)
        recorded.append({'put': [(Path(s).name, t) for s, t in calls['put']],
                         'exec': calls['exec'],
                         'launch': [row['weight_dir'] for row in calls['launch']],
                         'journal': [event for event, _ in calls['journal']],
                         'servings': service.servings})
    assert recorded[0] == recorded[1]


def test_the_first_serving_registers_the_name_and_a_later_one_re_arms_it(tmp_path, monkeypatch):
    """Which binder each serving reaches for, in order.

    A name is bound once. If a second serving registered again it would raise
    ``driver service name is already bound``, and nothing else in this file
    would notice, because the double returns a binding either way.
    """
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                         adapter=adapter_dir(tmp_path / 'a1'), base_revision='r1')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    service.reload(host, driver,
                   adapter_source=adapter_dir(tmp_path / 'a2', weights=b'second'))
    assert calls['bind'] == ['register', 'rearm']


# -- the binder the platform really has -----------------------------------
#
# Everything above runs against a double, so it says what ``serve`` *asks* for
# and nothing about what answering costs. These drive the real registry on a
# real Host: the refusal that makes a second registration impossible, and the
# re-arm that is the way round it.


def observers():
    """Two identities a deployment could report, and a cell to switch them."""
    first = 'a' * 64
    second = 'b' * 64
    current = [first]
    return first, second, current, lambda: current[0]


def registered_service(host):
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.driver_service import register_driver_service
    compute = host.host_compute()
    lease = compute.request(LeaseSpec(Role.DEPLOY, 'image', 60, gpu=0))
    compute.wait(lease, 'READY', timeout_s=10)
    first, second, current, observer = observers()
    driver = AgentDriverSpec(kind='local_serve', base_url='http://service/v1', model='served')
    binding = register_driver_service(host, name='configured-driver', lease_id=lease,
                                      base_url=driver.base_url, model=driver.model,
                                      identity_observer=observer)
    return compute, lease, driver, binding, (first, second, current)


def test_a_second_registration_under_the_same_name_is_refused(gpu_host):
    """The refusal a reload would hit, read from the function that raises it."""
    from multivac_rsi.driver_service import register_driver_service
    compute, lease, driver, _binding, _ids = registered_service(gpu_host)
    with pytest.raises(ValueError, match='already bound'):
        register_driver_service(gpu_host, name='configured-driver', lease_id=lease,
                                base_url=driver.base_url, model=driver.model)


def test_re_arming_keeps_the_object_the_guards_hold_and_admits_the_new_process(gpu_host):
    """The one thing a reload has to leave true: an existing guard still sends.

    The guard holds the binding object it was built with, and ``_admit_here``
    passes only while the registry maps the name to that same object, so a
    replacement would refuse it exactly as a stale identity does. This asserts
    both halves at once -- same object, new identity -- by sending through a
    guard built before the process changed.
    """
    from multivac_rsi.driver_service import DriverServiceGuard, rearm_driver_service
    compute, lease, driver, binding, (first, second, current) = registered_service(gpu_host)
    guard = DriverServiceGuard(gpu_host, 'configured-driver', driver,
                               require_process_identity=True)
    assert binding.process_identity == first
    current[0] = second
    again = rearm_driver_service(gpu_host, name='configured-driver', lease_id=lease,
                                 base_url=driver.base_url, model=driver.model,
                                 identity_observer=lambda: current[0])
    assert again is binding, 'a replacement would refuse every guard already built'
    assert binding.process_identity == second
    with guard.request():
        pass


def test_re_arming_may_not_move_the_service_to_another_deployment_endpoint_or_model(gpu_host):
    """Re-arming is for the process, not for where the service points."""
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.driver_service import rearm_driver_service
    compute, lease, driver, _binding, (_first, _second, current) = registered_service(gpu_host)
    other = compute.request(LeaseSpec(Role.DEPLOY, 'image', 60, gpu=0))
    compute.wait(other, 'READY', timeout_s=10)
    for field, value in (('lease_id', other), ('base_url', 'http://elsewhere/v1'),
                         ('model', 'another-model')):
        arguments = {'lease_id': lease, 'base_url': driver.base_url, 'model': driver.model}
        arguments[field] = value
        with pytest.raises(ValueError, match='must not move the service'):
            rearm_driver_service(gpu_host, name='configured-driver',
                                 identity_observer=lambda: current[0], **arguments)


def test_re_arming_a_name_nothing_bound_is_refused(gpu_host):
    """Serving without having registered is a defect, not a reload."""
    from multivac_rsi.driver_service import rearm_driver_service
    compute, lease, driver, _binding, (_first, _second, current) = registered_service(gpu_host)
    with pytest.raises(ValueError, match='is not bound'):
        rearm_driver_service(gpu_host, name='configured-driver-v2', lease_id=lease,
                             base_url=driver.base_url, model=driver.model,
                             identity_observer=lambda: current[0])


def test_the_re_arm_is_journalled_with_the_identity_it_left_behind(gpu_host):
    """What the run has to be able to say afterwards: which process, and before it which."""
    from multivac_rsi.driver_service import rearm_driver_service
    compute, lease, driver, _binding, (first, second, current) = registered_service(gpu_host)
    current[0] = second
    rearm_driver_service(gpu_host, name='configured-driver', lease_id=lease,
                         base_url=driver.base_url, model=driver.model,
                         identity_observer=lambda: current[0])
    events = [json.loads(line) for line
              in gpu_host.trajectory_journal().path.read_text().splitlines() if line.strip()]
    rearmed = [event for event in events if event.get('event') == 'driver_service_rearmed']
    assert len(rearmed) == 1, [event.get('event') for event in events]
    assert rearmed[0]['process_identity'] == second
    assert rearmed[0]['previous_process_identity'] == first


def test_binding_a_name_the_registry_already_holds_re_arms_it(gpu_host):
    """The dispatcher's whole job, read off the real registry.

    ``serve`` has one binder call site and does not know which serving it is.
    What makes the first one a registration and the second a re-arm is this.
    """
    from multivac_rsi.driver_service import bind_driver_service
    _compute, lease, driver, binding, (_first, second, current) = registered_service(gpu_host)
    current[0] = second
    again = bind_driver_service(gpu_host, name='configured-driver', lease_id=lease,
                                base_url=driver.base_url, model=driver.model,
                                identity_observer=lambda: current[0])
    assert again is binding
    assert binding.process_identity == second


def test_binding_a_name_nothing_holds_registers_it(gpu_host):
    """And the other half: an unheld name is a first serving, not a reload."""
    from multivac_rsi.driver_service import bind_driver_service
    _compute, lease, driver, binding, (first, _second, current) = registered_service(gpu_host)
    fresh = bind_driver_service(gpu_host, name='configured-driver-v2', lease_id=lease,
                                base_url=driver.base_url, model=driver.model,
                                identity_observer=lambda: current[0])
    assert fresh is not binding
    assert fresh.process_identity == first


def test_a_service_bound_without_a_process_observer_cannot_be_re_armed(gpu_host):
    """Nothing observed is nothing to re-arm: refused, not served unwatched."""
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.driver_service import bind_driver_service, register_driver_service
    compute = gpu_host.host_compute()
    lease = compute.request(LeaseSpec(Role.DEPLOY, 'image', 60, gpu=0))
    compute.wait(lease, 'READY', timeout_s=10)
    register_driver_service(gpu_host, name='unwatched', lease_id=lease,
                            base_url='http://service/v1', model='served')
    with pytest.raises(ValueError, match='needs a callable identity observer'):
        bind_driver_service(gpu_host, name='unwatched', lease_id=lease,
                            base_url='http://service/v1', model='served')


def test_the_card_is_waited_for_between_the_two_servers(tmp_path, monkeypatch):
    """A gone process is not a free card, and the next server wants the card."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'), base_revision='r1')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'second'))
    queries = [index for index, argv in enumerate(calls['exec']) if argv[:1] == ['nvidia-smi']]
    assert len(queries) == 1, calls['exec']
    # Before the second launch, and after the stop that made it necessary.
    assert len(calls['stop']) == 1 and len(calls['launch']) == 2


def test_a_card_that_does_not_come_back_stops_the_reload(tmp_path, monkeypatch):
    """Rather than launching into the old allocation and reading OOM as failure."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'), base_revision='r1')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    calls['device'].extend(['4117' + chr(10)] * 3)
    service.device_release_timeout = 0
    with pytest.raises(RuntimeError, match='did not release its device memory'):
        service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'x'))
    assert len(calls['launch']) == 1, 'no second server may start on a held card'


def test_a_service_with_no_card_has_nothing_to_wait_for(tmp_path, monkeypatch):
    """The step is about a card, so a cardless deployment does not pay for it."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'), base_revision='r1', gpu=0)
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'second'))
    assert not [argv for argv in calls['exec'] if argv[:1] == ['nvidia-smi']]

def test_the_proxy_bypass_does_not_grow_with_each_serving(tmp_path, monkeypatch):
    """Five reloads, one bypass value.

    ``serve`` adds the deployment's address to NO_PROXY so the Host reaches it
    directly. Built from the current environment it is ``old + old + address``
    every time -- both keys hold the same value, so each serving doubles the
    length. A reload makes that run per serving instead of once per service.
    """
    monkeypatch.setenv('NO_PROXY', 'keep.me')
    monkeypatch.setenv('no_proxy', 'keep.me')
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'), base_revision='r1')
    driver = spec()
    host, _calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    seen = [os.environ['NO_PROXY']]
    for index in range(5):
        service.reload(host, driver, adapter_source=adapter_dir(
            tmp_path / ('a%d' % (index + 2)), weights=bytes([index])))
        seen.append(os.environ['NO_PROXY'])
    assert len(set(seen)) == 1, 'the bypass changed between servings: %r' % [
        len(value) for value in seen]
    assert len(seen[-1]) <= 64, 'the bypass grew to %d characters' % len(seen[-1])
    assert seen[-1].count('10.0.0.9') == 1, seen[-1]
    assert os.environ['no_proxy'] == os.environ['NO_PROXY']
    assert 'keep.me' in seen[-1], 'what was there before must still be bypassed'


def test_closing_puts_the_proxy_environment_back_as_it_found_it(tmp_path, monkeypatch):
    """Including the key that was not set: absent before, absent after.

    ``close`` has a branch for ``value is None`` -- a key it never found -- and
    nothing drove it. Restoring such a key as an empty string instead of
    removing it would leave every later request bypassing nothing while
    looking like it had been put back.
    """
    monkeypatch.setenv('NO_PROXY', 'keep.me')
    monkeypatch.delenv('no_proxy', raising=False)
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'), base_revision='r1')
    driver = spec()
    host, _calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'second'))
    assert os.environ['NO_PROXY'] != 'keep.me', 'the serving should have added the address'
    service.close(host)
    assert os.environ['NO_PROXY'] == 'keep.me'
    assert 'no_proxy' not in os.environ, (
        'a key that was never set must be removed, not restored as empty')

def test_the_stop_resolves_under_the_profile_the_identity_was_observed_under(
        tmp_path, monkeypatch):
    """An identity and its profile are one fact, so the reload passes both.

    Driven with ``lifecycle`` on purpose. The stop's profile used to default
    to ``executable``, and the digest is computed OVER the profile
    (``process_identity``'s probe hashes a dict that contains it), so a
    service observed under ``lifecycle`` had its stop compute a different
    digest and be refused on every reload -- with a message about an
    unrelated process. A default is wrong here, not merely unhelpful.
    """
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'),
                          identity_profile='lifecycle')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    bound = service._bound_identity
    assert bound is not None and bound[1] == 'lifecycle', (
        'a serving records the identity together with the profile it was '
        'observed under: %r' % (bound,))

    service.reload(host, driver, adapter_source=None)

    assert len(calls['stop']) == 1, calls['stop']
    assert calls['stop'][0]['identity_profile'] == 'lifecycle', (
        'the stop must resolve under the profile the identity was observed '
        'under, not under a default: %r' % calls['stop'][0])
    assert calls['stop'][0]['expect_identity'] == bound[0], (
        'and it must be the identity this serving bound, not one re-observed '
        'at stop time -- re-observing compares the process to itself')


def test_a_reload_before_a_serving_has_no_identity_to_name(tmp_path, monkeypatch):
    """Refused, and before anything is signalled."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    with pytest.raises(ValueError, match='after it has served'):
        service.reload(host, driver, adapter_source=None)
    assert calls['stop'] == []

# -- the reload leaves a record whatever happens to it ----------------------


def test_the_reload_is_recorded_before_the_server_is_stopped(tmp_path, monkeypatch):
    """Everything after the stop can raise, so the record cannot come after it.

    Asserted from inside the stop call rather than by reading the source: a
    line that sits above the stop in the text but inside a branch that did not
    run would satisfy a text check and still leave no record.
    """
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    inner, seen = host.stop_model_service, {}

    def watching(*args, **kwargs):
        seen['events'] = [event for event, _fields in calls['journal']]
        return inner(*args, **kwargs)

    host.stop_model_service = watching
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'x'))

    assert 'driver_service_reload_started' in seen.get('events', []), (
        'the attempt must be on record before the server it is replacing is '
        'ended; otherwise a failure in between leaves a deployment with no '
        'server and a trajectory with no reload')


def test_a_reload_that_succeeds_says_so_in_a_line_of_its_own(tmp_path, monkeypatch):
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'x'))
    _started, finished = _reload_pair(calls)
    assert finished['ok'] is True
    assert finished['stage'] == 'served'
    assert 'error_type' not in finished


def test_the_start_line_names_the_adapter_being_served_not_the_one_replaced(
        tmp_path, monkeypatch):
    """Above the stop, ``self.adapter_source`` is still the old one.

    So the line takes the adapter from the argument. Without this the move
    would have silently relabelled every reload: ``adapter_dir`` would name
    the adapter going away and ``previous_adapter_dir`` the same thing.
    """
    first, second = (adapter_dir(tmp_path / 'a1'),
                     adapter_dir(tmp_path / 'a2', weights=b'second'))
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'), adapter=first)
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    service.reload(host, driver, adapter_source=second)
    started, _finished = _reload_pair(calls)
    assert started['adapter_dir'] == str(second)
    assert started['previous_adapter_dir'] == str(first)


def test_a_stop_that_fails_is_recorded_as_the_stopping_stage(tmp_path, monkeypatch):
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    def refusing(*_args, **_kwargs):
        raise RuntimeError('stopping the model service failed')

    host.stop_model_service = refusing
    with pytest.raises(RuntimeError, match='stopping the model service failed'):
        service.reload(host, driver, adapter_source=None)
    _started, finished = _reload_pair(calls)
    assert finished['ok'] is False
    assert finished['stage'] == 'stopping', finished
    assert finished['error_type'] == 'RuntimeError'


def test_a_card_that_does_not_come_back_is_recorded_as_that_stage(tmp_path, monkeypatch):
    """The stage is the point: it says the deployment has no server AND no card."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'), base_revision='r1')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    calls['device'].extend(['4117' + chr(10)] * 3)
    service.device_release_timeout = 0
    with pytest.raises(RuntimeError, match='did not release its device memory'):
        service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a3', weights=b'y'))
    _started, finished = _reload_pair(calls)
    assert finished['ok'] is False
    assert finished['stage'] == 'awaiting_device_release', finished


def test_an_adapter_that_does_not_validate_is_recorded_as_that_stage(
        tmp_path, monkeypatch):
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    import multivac_rsi.self_iteration as self_iteration

    def refusing(*_args, **_kwargs):
        raise ValueError('not an adapter')

    monkeypatch.setattr(self_iteration, 'validate_adapter', refusing)
    with pytest.raises(ValueError, match='not an adapter'):
        service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a4', weights=b'z'))
    _started, finished = _reload_pair(calls)
    assert finished['ok'] is False
    assert finished['stage'] == 'validating_adapter', finished
    assert finished['error_type'] == 'ValueError'


def test_a_serve_that_fails_leaves_a_finished_line_too(tmp_path, monkeypatch):
    """The second half of the review's point: a started line with no end."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    def refusing(*_args, **_kwargs):
        raise RuntimeError('the server did not come up')

    monkeypatch.setattr(type(service), 'serve', lambda *a, **k: refusing())
    with pytest.raises(RuntimeError, match='the server did not come up'):
        service.reload(host, driver, adapter_source=None)
    _started, finished = _reload_pair(calls)
    assert finished['ok'] is False
    assert finished['stage'] == 'serving', finished


def test_the_removal_of_the_adapter_is_its_own_stage(tmp_path, monkeypatch):
    """A reload to the bare base removes the adapter; that can fail on its own."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    inner = service.compute.connect_exec

    def refusing(lease, argv, timeout_s=None):
        if list(argv[:2]) == ['rm', '-rf'] and ADAPTER_TARGET in argv:
            raise RuntimeError('the deployment refused the removal')
        return inner(lease, argv, timeout_s=timeout_s)

    service.compute.connect_exec = refusing
    with pytest.raises(RuntimeError, match='refused the removal'):
        service.reload(host, driver, adapter_source=None)
    _started, finished = _reload_pair(calls)
    assert finished['ok'] is False
    assert finished['stage'] == 'removing_adapter', finished

def test_a_reload_is_refused_while_runs_below_are_served_by_it(tmp_path, monkeypatch):
    """And the service they are using is still serving afterwards.

    The merge-time guard in fix-r2 checks that the call exists. It cannot
    check that the refusal comes before the teardown -- which is the only
    property a served run cares about, since it holds no lease and therefore
    has no binding, no service guard and no identity observer with which to
    notice that what it is served has changed.
    """
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    launched_before = len(calls['launch'])

    host.shared_driver_consumers = (
        SimpleNamespace(running_served_children=lambda: ['child-l002-aaaa']),)

    with pytest.raises(ValueError, match='cannot be reloaded while they are using it'):
        service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'x'))

    assert calls['stop'] == [], (
        'the refusal must arrive before the teardown: %r' % (calls['stop'],))
    assert len(calls['launch']) == launched_before, 'no second server may start'
    assert [event for event, _f in calls['journal']
            if event.startswith('driver_service_reload')] == [], (
        'a reload that was refused outright was not attempted, so it leaves no '
        'reload lines')


def test_a_reload_is_allowed_when_nothing_below_is_served_by_it(tmp_path, monkeypatch):
    """The inverse, so the refusal cannot be satisfied by refusing always."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    host.shared_driver_consumers = (
        SimpleNamespace(running_served_children=lambda: []),)
    service.reload(host, driver, adapter_source=adapter_dir(tmp_path / 'a2', weights=b'x'))
    _started, finished = _reload_pair(calls)
    assert finished['ok'] is True
    assert len(calls['stop']) == 1



# -- Batch 61: read-only overwrite, adapter cleanup & symlink-safe _remove_tree


def test_reload_adapter_to_adapter_and_rollback_clear_adapter_target_first(tmp_path, monkeypatch):
    base = base_dir(tmp_path / 'base')
    first = adapter_dir(tmp_path / 'a1', weights=b'first-adapter')
    second = adapter_dir(tmp_path / 'a2', weights=b'second-adapter')
    service = service_for(tmp_path, base=base, adapter=first, base_revision='r1')
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)

    events = []
    inner_put = service.compute.put
    inner_exec = service.compute.connect_exec

    def record_put(lease, source, target):
        events.append(('put', str(source), target))
        return inner_put(lease, source, target)

    def record_exec(lease, argv, timeout_s=None):
        events.append(('exec', list(argv)))
        return inner_exec(lease, argv, timeout_s=timeout_s)

    service.compute.put = record_put
    service.compute.connect_exec = record_exec
    events.clear()

    service.reload(host, driver, adapter_source=second)
    rm_idx = events.index(('exec', ['rm', '-rf', ADAPTER_TARGET]))
    put_idx = events.index(('put', str(second), ADAPTER_TARGET))
    assert rm_idx < put_idx, events

    # Now test rollback after a failed serve(): ADAPTER_TARGET must be cleared before re-serving second.
    events.clear()
    third = adapter_dir(tmp_path / 'a3', weights=b'third-adapter')
    orig_serve = type(service).serve
    attempts = []

    def fail_on_third(self, h, d):
        attempts.append(str(self.adapter_source))
        if len(attempts) == 1:
            raise RuntimeError('serve failed after partial adapter upload')
        return orig_serve(self, h, d)

    monkeypatch.setattr(type(service), 'serve', fail_on_third)
    from multivac_rsi.driver_services.contract import DriverReloadDeferredError
    with pytest.raises(DriverReloadDeferredError, match='rolled back'):
        service.reload(host, driver, adapter_source=third)

    rm_indices = [i for i, e in enumerate(events) if e == ('exec', ['rm', '-rf', ADAPTER_TARGET])]
    assert len(rm_indices) >= 2, events
    put_rollback_idx = events.index(('put', str(second), ADAPTER_TARGET))
    assert rm_indices[-1] < put_rollback_idx, events


def test_remove_tree_unlocks_readonly_subdirs_without_following_symlinks(tmp_path, monkeypatch):
    import subprocess
    import sys
    from multivac_rsi.driver_services.contract import _UNLOCK_TREE

    base = base_dir(tmp_path / 'base')
    service = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'a1'))
    driver = spec()
    host, _calls = doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'keep.txt').write_text('keep')
    target_tree = tmp_path / 'ro_tree'
    (target_tree / 'sub').mkdir(parents=True)
    (target_tree / 'sub' / 'weights.bin').write_bytes(b'ro')
    (target_tree / 'link_sub').symlink_to(outside)
    os.chmod(target_tree / 'sub' / 'weights.bin', 0o444)
    os.chmod(target_tree / 'sub', 0o555)
    os.chmod(target_tree, 0o555)

    recorded = []
    rm_calls = []

    def exec_with_fallback(lease, argv, timeout_s=None):
        recorded.append(list(argv))
        if argv[:2] == ['rm', '-rf']:
            rm_calls.append(list(argv))
            if len(rm_calls) == 1:
                return SimpleNamespace(exit_code=1, timed_out=False, stdout='', stderr='Permission denied')
            res = subprocess.run(['rm', '-rf', str(target_tree)], capture_output=True, text=True)
            return SimpleNamespace(exit_code=res.returncode, timed_out=False, stdout=res.stdout, stderr=res.stderr)
        if argv[:2] == [service.python, '-c'] and argv[2] == _UNLOCK_TREE:
            res = subprocess.run([sys.executable, '-c', _UNLOCK_TREE, str(target_tree)], capture_output=True, text=True)
            return SimpleNamespace(exit_code=res.returncode, timed_out=False, stdout=res.stdout, stderr=res.stderr)
        raise AssertionError(f'unexpected argv: {argv}')

    service.compute.connect_exec = exec_with_fallback
    service._remove_tree(ADAPTER_TARGET)
    assert len(rm_calls) == 2
    assert any(a[:2] == [service.python, '-c'] and a[2] == _UNLOCK_TREE for a in recorded)
    assert not target_tree.exists()
    assert (outside / 'keep.txt').read_text() == 'keep'

    # Symlink target must be refused by _UNLOCK_TREE and _remove_tree raises RuntimeError.
    sym_target = tmp_path / 'sym_target'
    sym_target.symlink_to(outside)
    res = subprocess.run([sys.executable, '-c', _UNLOCK_TREE, str(sym_target)], capture_output=True, text=True)
    assert res.returncode != 0
    assert 'symlink' in res.stderr.lower()

    def exec_symlink_fail(lease, argv, timeout_s=None):
        if argv[:2] == ['rm', '-rf']:
            return SimpleNamespace(exit_code=1, timed_out=False, stdout='', stderr='Permission denied')
        if argv[:2] == [service.python, '-c']:
            r = subprocess.run([sys.executable, '-c', _UNLOCK_TREE, str(sym_target)], capture_output=True, text=True)
            return SimpleNamespace(exit_code=r.returncode, timed_out=False, stdout=r.stdout, stderr=r.stderr)
        raise AssertionError(f'unexpected argv: {argv}')

    service.compute.connect_exec = exec_symlink_fail
    with pytest.raises(RuntimeError, match='unlock|remove'):
        service._remove_tree(ADAPTER_TARGET)


def test_real_local_backend_reload_overwrites_readonly_probe_and_adapters(tmp_path, monkeypatch):
    import stat
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.backend import NetworkMode, Policy, ResolvedLease
    from multivac_rsi.compute.lease import LeaseSpec, Requester, Role, new_lease_id
    from multivac_rsi.driver_services.contract import PROBE_TARGET

    base = base_dir(tmp_path / 'base')
    os.chmod(base / 'model.safetensors', 0o444)
    os.chmod(base / 'config.json', 0o444)

    a1 = adapter_dir(tmp_path / 'a1', weights=b'adapter-one')
    (a1 / 'stale_only_in_a1.txt').write_text('stale')
    (a1 / 'ro_sub').mkdir()
    (a1 / 'ro_sub' / 'nested.bin').write_bytes(b'nested')
    os.chmod(a1 / 'adapter_config.json', 0o444)
    os.chmod(a1 / 'adapter_model.safetensors', 0o444)
    os.chmod(a1 / 'stale_only_in_a1.txt', 0o444)
    os.chmod(a1 / 'ro_sub' / 'nested.bin', 0o444)
    os.chmod(a1 / 'ro_sub', 0o555)

    a2 = adapter_dir(tmp_path / 'a2', weights=b'adapter-two')
    os.chmod(a2 / 'adapter_config.json', 0o444)
    os.chmod(a2 / 'adapter_model.safetensors', 0o444)

    probe_v1 = tmp_path / 'probe_v1.py'
    probe_v1.write_text(
        'import json, pathlib, sys\n'
        'out = pathlib.Path(sys.argv[6]); out.mkdir(parents=True, exist_ok=True)\n'
        '(out / "implementation.json").write_text(json.dumps({"probe": "v1"}) + "\\n")\n'
        '(out / "negative_test.json").write_text(json.dumps({"probe": "v1"}) + "\\n")\n'
        'print(json.dumps({"ok": True, "version": 1}))\n'
    )
    os.chmod(probe_v1, 0o444)
    probe_v2 = tmp_path / 'probe_v2.py'
    probe_v2.write_text(
        'import json, pathlib, sys\n'
        'out = pathlib.Path(sys.argv[6]); out.mkdir(parents=True, exist_ok=True)\n'
        '(out / "implementation.json").write_text(json.dumps({"probe": "v2"}) + "\\n")\n'
        '(out / "negative_test.json").write_text(json.dumps({"probe": "v2"}) + "\\n")\n'
        'print(json.dumps({"ok": True, "version": 2}))\n'
    )
    os.chmod(probe_v2, 0o444)
    probe_sources = [probe_v1, probe_v2, probe_v2]

    class LocalProbeLibrary(Library):
        def bound_probe_source(self):
            return probe_sources[min(self.servings - 1, len(probe_sources) - 1)]

    import sys
    service = LocalProbeLibrary(
        image=IMAGE, model_source=base, runtime_source_root=tmp_path,
        context=4096, output_allowance=256, ttl_s=900, gpu=0,
        cpu=2, mem_gb=8, ready_timeout_s=30, port=8111, adapter_source=None,
        python=sys.executable,
    )
    driver = spec()
    host, calls = doubles(monkeypatch, tmp_path, service, driver)

    backend = LocalProcessBackend(tmp_path / 'units')
    handles = {}

    class RealCompute:
        def request(self, lease_spec):
            calls['leases'].append(lease_spec)
            lid = new_lease_id()
            req = ResolvedLease(
                id=lid, spec=lease_spec, requester=Requester.HOST,
                task_id='t', run_id='r', policy=Policy(network=NetworkMode.OPEN),
            )
            handles[lid] = backend.provision(req)
            return lid

        def put(self, lease, source, target):
            calls['put'].append((str(source), target))
            backend.copy_in(handles[lease], str(source), target)

        def get(self, lease, path):
            calls['get'].append(path)
            out_dir = tmp_path / 'fetched'
            backend.copy_out(handles[lease], path, str(out_dir))
            return out_dir / Path(path).name

        def connect_exec(self, lease, argv, timeout_s=600):
            calls['exec'].append(list(argv))
            return backend.exec(handles[lease], list(argv), {}, timeout_s)

    real_compute = RealCompute()
    host.host_compute = lambda: real_compute
    host.artifacts = SimpleNamespace(resolve=lambda value: value)

    try:
        service.prepare(host, driver)
        unit_dir = backend._unit(handles[service.lease]).dir
        probe_in_unit = unit_dir / PROBE_TARGET.lstrip('/')
        assert stat.S_IMODE(probe_in_unit.stat().st_mode) == 0o444
        assert 'version": 1' in probe_in_unit.read_text()

        service.reload(host, driver, adapter_source=a1)
        assert stat.S_IMODE(probe_in_unit.stat().st_mode) == 0o444
        assert 'version": 2' in probe_in_unit.read_text()
        adapter_in_unit = unit_dir / ADAPTER_TARGET.lstrip('/')
        assert (adapter_in_unit / 'stale_only_in_a1.txt').is_file()

        service.reload(host, driver, adapter_source=a2)
        assert not (adapter_in_unit / 'stale_only_in_a1.txt').exists()
        assert not (adapter_in_unit / 'ro_sub').exists()
        assert (adapter_in_unit / 'adapter_model.safetensors').read_bytes() == b'adapter-two'
        assert stat.S_IMODE((adapter_in_unit / 'adapter_model.safetensors').stat().st_mode) == 0o444
    finally:
        if service.lease in handles:
            unit_root = backend._unit(handles[service.lease]).dir
            for root, _dirs, files in os.walk(unit_root):
                os.chmod(root, 0o755)
                for name in files:
                    fp = Path(root) / name
                    if not fp.is_symlink():
                        os.chmod(fp, 0o644)
        for p in (base / 'model.safetensors', base / 'config.json',
                  a1 / 'ro_sub', a1 / 'ro_sub' / 'nested.bin',
                  a1 / 'adapter_config.json', a1 / 'adapter_model.safetensors', a1 / 'stale_only_in_a1.txt',
                  a2 / 'adapter_config.json', a2 / 'adapter_model.safetensors',
                  probe_v1, probe_v2):
            if p.exists():
                os.chmod(p, 0o755 if p.is_dir() else 0o644)
        for h in list(handles.values()):
            backend.destroy(h)
