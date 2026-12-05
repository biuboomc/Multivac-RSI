"""The managed model service is a contract, not one serving library.

Before the split these would all have failed, and that is the point of them:
``managed-vllm`` was the only entry in ``multivac_rsi.driver_services``, the
constructor everyone read as the general interface carried ``server_args``,
``tool_parser`` and a hard ``gpu=1``, the receipt schema and the flag spellings
were written into the shared path, and there was no second implementation to
disagree with any of it.

So: the contract's own surface names no library (:func:`test_the_contract_
surface_names_no_serving_library`), the contract's body carries a second
implementation end to end (:func:`test_the_contract_carries_an_implementation_
that_is_not_vllm`), and the second one is reachable by configuration alone,
with no platform module naming it.
"""
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.driver_services import contract as contract_module
from multivac_rsi.driver_services.contract import ManagedModelService

#: The two implementations this distribution registers. Read out of the group
#: rather than written here, so a third one is covered the day it is added.
GROUP = 'multivac_rsi.driver_services'

IMAGE = 'registry.example/project@sha256:' + '1'*64

#: Parameter names that belong to one serving library and must never reach the
#: contract's own constructor. The first three were really there.
LIBRARY_PARAMETERS = ('server_args', 'tool_parser', 'engine_args', 'tensor_parallel_size',
                      'gpu_memory_utilization', 'backend', 'n_ctx', 'model_path')


def registered():
    from multivac_rsi.plugin_reference import resolve
    from importlib.metadata import entry_points
    names = sorted(entry.name for entry in entry_points().select(group=GROUP))
    assert names, GROUP + ' registers nothing at all'
    return [(name, resolve(GROUP, [name])[0].load()) for name in names]


# -- the contract's surface ---------------------------------------------


def test_the_contract_surface_names_no_serving_library():
    """A library name anywhere in the contract is the defect being fixed."""
    source = Path(inspect.getfile(contract_module)).read_text(encoding='utf-8').lower()
    for library in ('vllm', 'sglang', 'lmdeploy', 'tensorrt', 'llama_cpp', 'ollama', 'tgi'):
        assert library not in source, 'the contract names ' + library
    parameters = set(inspect.signature(ManagedModelService).parameters)
    assert not parameters.intersection(LIBRARY_PARAMETERS), \
        sorted(parameters.intersection(LIBRARY_PARAMETERS))
    # What the contract does take is the user-facing statement of it: a weights
    # location, a pinned image, a resource declaration, the endpoint bounds and
    # the time to live.
    assert parameters == {'image', 'model_source', 'runtime_source_root', 'context',
                          'output_allowance', 'ttl_s', 'ready_timeout_s', 'gpu', 'cpu',
                          'mem_gb', 'python', 'port', 'identity_profile', 'environment',
                          # How many requests the service answers at once. Not
                          # one library's idea either: it is a statement about
                          # the endpoint the contract fixes, shared by every
                          # caller the run points at it, and it says nothing
                          # about the flag a library would take to match it.
                          'max_concurrent_requests',
                          # An adapter over the weights is not one library's
                          # idea: it is a second artifact the contract
                          # transfers, and every serving library that has LoRA
                          # takes it. What the flags are called stays theirs.
                          'adapter_source',
                          # How that adapter reaches the weights, and the
                          # declaration that decides it: an image whose library
                          # cannot apply an adapter to some architecture serves
                          # the two merged instead. Both are the contract's,
                          # because the merge is the contract's and no serving
                          # library performs it.
                          'adapter_serving', 'native_adapter_unsupported_architectures',
                          # Recorded, never computed here: a base model is
                          # named by its publisher's revision.
                          'base_revision',
                          # How long a caller may wait for one of those slots.
                          # It belongs beside the limit for the same reason the
                          # limit does: a queue is a property of the endpoint
                          # this contract fixes, not of any library's
                          # scheduler, and no serving library has a flag for
                          # "refuse the caller instead of making it wait".
                          # What decides the value is on the other side
                          # entirely -- the client's own idle bound -- which is
                          # why it is declared here and not inferred.
                          'request_queue_wait_s'}


def test_the_contract_is_abstract_about_the_parts_that_are_the_library_s():
    service = ManagedModelService.__new__(ManagedModelService)
    for method, arguments in (('server_argv', {'driver': None, 'weights': None, 'adapter': None,
                                               'environment': None, 'runtime': None}),
                              ('endpoint_serves', {'models': None, 'driver': None}),
                              ('bound_probe_source', {})):
        with pytest.raises(NotImplementedError):
            getattr(service, method)(**arguments)


def test_an_implementation_must_declare_its_receipt_schema_and_evidence(tmp_path):
    class Nameless(ManagedModelService):
        pass
    with pytest.raises(TypeError, match='receipt schema'):
        Nameless(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                 context=16, output_allowance=8, ttl_s=60)


def test_resources_are_declared_and_an_accelerator_count_may_be_zero(tmp_path):
    """``gpu`` is a count the contract takes, not the ``gpu=1`` it used to weld
    into the lease. A serving library that runs on CPU asks for none."""
    service = Example(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                      context=16, output_allowance=8, ttl_s=60, gpu=0, cpu=2, mem_gb=4)
    assert (service.gpu, service.cpu, service.mem) == (0, 2, 4)
    for bad in (-1, 1.0, True, '1'):
        with pytest.raises(ValueError, match='GPU count'):
            Example(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                    context=16, output_allowance=8, ttl_s=60, gpu=bad)


def test_the_requests_a_service_answers_at_once_are_declared_and_default_to_one(tmp_path):
    """One number for the whole service, not one for each caller.

    Everything a run points at this service shares it: the Agent, the Agent of
    a layer below that shares the service, and every evaluated session. The
    default is 1, which is what the lease's lifecycle lock enforced for all of
    them together before the limit was declarable.
    """
    def example(**options):
        return Example(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                       context=16, output_allowance=8, ttl_s=60, **options)
    assert example().max_concurrent_requests == 1
    assert example(max_concurrent_requests=4).max_concurrent_requests == 4
    for bad in (0, -1, 65, 1.0, True, '2'):
        with pytest.raises(ValueError, match='max_concurrent_requests'):
            example(max_concurrent_requests=bad)


# -- the registered implementations --------------------------------------


def test_the_group_registers_more_than_one_serving_library():
    names = [name for name, _ in registered()]
    assert 'managed-vllm' in names
    assert len(names) >= 2, 'the contract has only one implementation, so it is untested: ' + str(names)


@pytest.mark.parametrize('name,cls', registered(), ids=lambda value: getattr(value, '__name__', value))
def test_every_registered_service_implements_the_contract(name, cls):
    assert issubclass(cls, ManagedModelService), name
    # 'acquire' and 'serve' are the two halves of 'prepare', and 'reload' is
    # the second serving: a library that implements the contract implements all
    # three, so a split that leaves one of them behind on a library is red here
    # rather than at the round boundary that first needs it.
    for method in ('prepare', 'acquire', 'serve', 'reload', 'close', 'served_model',
                   'server_argv', 'endpoint_serves', 'bound_probe_source'):
        assert callable(getattr(cls, method, None)), name + ' has no ' + method
    assert cls.receipt_schema_version and cls.evidence_kind, name
    # Its probe is a file that really exists, and is its own rather than shared:
    # a probe proves *this* library enforces the bound.
    probe = cls.bound_probe_source(cls.__new__(cls))
    assert Path(probe).is_file(), str(probe)
    # Declared in full, so a configuration naming an option the service does
    # not have still fails at resolution rather than being swallowed.
    signature = inspect.signature(cls)
    assert not any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values()), name
    assert set(inspect.signature(ManagedModelService).parameters) <= set(signature.parameters), name


@pytest.mark.parametrize('name,cls', registered(), ids=lambda value: getattr(value, '__name__', value))
def test_every_registered_service_refuses_arguments_that_move_its_own_bounds(name, cls, tmp_path):
    """Each library spells the context bound differently; each must refuse to
    have it moved by a free-form argument."""
    service = cls(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                  context=4096, output_allowance=8, ttl_s=60)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served')
    argv = service.server_argv(driver=driver, weights='/job/model', adapter=None,
                               environment={'PYTHONPATH': '/job/runtime'},
                               runtime={'PYTHONPATH': '/job/runtime'})
    assert argv[0] == 'env' and 'PYTHONPATH=/job/runtime' in argv
    assert '0.0.0.0' in argv and '4096' in argv and 'served' in argv
    context_flag = argv[argv.index('4096') - 1]
    assert context_flag.startswith('--')
    with pytest.raises(ValueError, match='cannot override'):
        cls(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path, context=4096,
            output_allowance=8, ttl_s=60, server_args=[context_flag, '131072'])


# -- the contract's body, driven by an implementation that is not vLLM ---


class Example(ManagedModelService):
    """A serving library that does not exist, to show the contract needs none.

    It is not registered anywhere and no configuration can select it; it exists
    so that the test below drives the contract's own body without the help of
    either shipped implementation.
    """

    receipt_schema_version = 'multivac_rsi.reviewed_context_bound.v1'
    evidence_kind = 'contract-test-only'

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        from multivac_rsi.driver_services.contract import environment_argv
        assert adapter is None, 'this library serves no adapter'
        return [*environment_argv(environment), self.python, '-m', 'example.serve',
                '--weights', weights, '--name', driver.model, '--listen',
                '0.0.0.0:' + str(self.port), '--window', str(self.context)]

    def endpoint_serves(self, models, driver):
        # Deliberately not ``max_model_len``: this library reports the window
        # under its own name, which is why the contract asks instead of looking.
        return any(row['id'] == driver.model and row['window'] == self.context
                   for row in models['data'])

    def bound_probe_source(self):
        return Path(__file__)


def _doubles(monkeypatch, tmp_path, service, driver):
    """The Host and Compute surface :meth:`ManagedModelService.prepare` uses."""
    calls = {'argv': None, 'probe_argv': None, 'put': [], 'journal': [], 'bound': {}}
    artifact = tmp_path/'from_worker.json'
    artifact.write_text(json.dumps({'probe': 'fixture'}) + '\n')

    class Compute:
        def request(self, spec):
            calls['lease_spec'] = spec
            return 'L1'
        def put(self, lease, source, target):
            calls['put'].append((str(source), target))
        def get(self, lease, path):
            return path
        def connect_exec(self, lease, argv, timeout_s=None):
            if argv[:2] == ['python3', '-c']:
                return SimpleNamespace(exit_code=0, timed_out=False, stdout='10.0.0.7\n')
            calls['probe_argv'] = list(argv)
            return SimpleNamespace(exit_code=0, timed_out=False, stdout=json.dumps({'ok': True}) + '\n')

    compute = Compute()
    journal = SimpleNamespace(append=lambda event, **fields: calls['journal'].append((event, fields)))
    host = SimpleNamespace(
        host_compute=lambda: compute,
        run_dir=tmp_path,
        budget=None,
        artifacts=SimpleNamespace(resolve=lambda value: artifact),
        trajectory_journal=lambda: journal,
        serve_process_alive=lambda lease, port: True,
    )
    def launch(lease, *, weight_dir, public_host, argv, port):
        calls['argv'] = list(argv)
        calls['launch'] = {'weight_dir': weight_dir, 'public_host': public_host, 'port': port}
        return 'http://10.0.0.7:' + str(port)
    host.launch_model_service = launch

    monkeypatch.setattr('multivac_rsi.agent_cpu.stage_platform_runtime',
                        lambda *args, **kwargs: {'PYTHONPATH': '/job/runtime'})
    monkeypatch.setattr('multivac_rsi.compute.readiness.wait_compute_ready', lambda *args, **kwargs: None)
    monkeypatch.setattr('multivac_rsi.driver_service.register_driver_service',
                        lambda host, **kwargs: (calls['bound'].update(kwargs),
                                                SimpleNamespace(process_identity='identity'))[1])
    monkeypatch.setattr('multivac_rsi.driver_service.DriverServiceGuard',
                        lambda *args, **kwargs: SimpleNamespace(request=lambda: __import__(
                            'contextlib').nullcontext()))
    monkeypatch.setattr('multivac_rsi.driver_services.contract.LinuxProcessIdentityObserver',
                        lambda *args, **kwargs: (lambda: 'identity'))

    class Opener:
        def open(self, url, timeout=None):
            import io
            assert url.endswith('/v1/models'), url
            return io.BytesIO(json.dumps({'data': [{'id': driver.model, 'window': service.context}]}).encode())
    monkeypatch.setattr('urllib.request.build_opener', lambda *args, **kwargs: Opener())

    class Driver:
        def __init__(self, *args, **kwargs):
            self._usage = {'prompt_tokens': 0, 'completion_tokens': 0}
            calls['requests'] = []
        def request_json(self, path, payload):
            calls['requests'].append((path, payload))
            self._usage = {'prompt_tokens': self._usage['prompt_tokens'] + 7,
                           'completion_tokens': self._usage['completion_tokens'] + 1}
        def usage(self):
            return dict(self._usage)
    monkeypatch.setattr('multivac_rsi.agent_driver.OpenAICompatibleDriver', Driver)
    return host, calls


def test_the_contract_carries_an_implementation_that_is_not_vllm(tmp_path, monkeypatch):
    """One pass of the whole contract for a library that is not vLLM, and never
    was: the lease, the weights, the server launch, the readiness wait, the
    probe, the binding, the settled infrastructure inference and the receipt."""
    weights = tmp_path/'weights'; weights.mkdir()
    service = Example(image=IMAGE, model_source=weights, runtime_source_root=tmp_path,
                      context=4096, output_allowance=256, ttl_s=900, gpu=0, cpu=2, mem_gb=8,
                      ready_timeout_s=30, port=8111, environment={'EXAMPLE_OFFLINE': '1'})
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served')
    host, calls = _doubles(monkeypatch, tmp_path, service, driver)
    (tmp_path/'control').mkdir()

    result = service.prepare(host, driver)

    assert set(result) == {'base_url', 'service_binding', 'bounds_options'}
    assert result['base_url'] == 'http://10.0.0.7:8111/v1'
    assert result['service_binding'] == 'configured-driver'
    # The compute declaration reached the lease, accelerator count included.
    spec = calls['lease_spec']
    assert (spec.gpu, spec.cpu, spec.mem_gb, spec.timeout_s) == (0, 2, 8, 900)
    assert spec.role.value == 'deploy' and spec.image == IMAGE
    # The argv is the library's, and the contract neither added to it nor
    # inspected it; the environment went through the contract's own prefix.
    assert calls['argv'][:2] == ['env', 'PYTHONPATH=/job/runtime']
    assert 'EXAMPLE_OFFLINE=1' in calls['argv']
    assert '-m' in calls['argv'] and 'example.serve' in calls['argv']
    assert not any('vllm' in part for part in calls['argv'])
    # The weights went to the contract's deployment path, and the probe is the
    # implementation's own file staged at the contract's path.
    assert (str(weights), '/job/model') in calls['put']
    assert (str(Path(__file__)), '/job/service_bound_probe.py') in calls['put']
    assert calls['probe_argv'][1:] == ['/job/service_bound_probe.py', 'http://127.0.0.1:8111',
                                       'served', '4096', '256', '/tmp/model-serve-8111.pid',
                                       '/job/service_bounds']
    # Three fixed infrastructure requests, each one token: the short reply and
    # the two reasoning-replay dialects. None of them is a research iteration.
    assert [path for path, _ in calls['requests']] == ['/chat/completions']*3
    assert all(payload['max_tokens'] == 1 for _path, payload in calls['requests'])
    # The receipt is the contract's document with this implementation's schema.
    receipt = json.loads(Path(result['bounds_options']['receipt']).read_text())
    assert receipt['schema_version'] == 'multivac_rsi.reviewed_context_bound.v1'
    assert receipt['base_url'] == result['base_url'] and receipt['max_model_len'] == 4096
    assert receipt['single_sequence_prompt_limit_verified'] is True
    assert set(receipt['implementation']) == {'path', 'sha256'}
    event, fields = calls['journal'][0]
    assert event == 'driver_service_prepared'
    assert fields['gpu'] == 0 and fields['cpu'] == 2 and fields['infrastructure_tokens'] == 24
    assert service.served_model() == {'lease_id': 'L1', 'weight_dir': str(weights),
                                      'adapter_dir': None, 'adapter_rank': None,
                                      'adapter_serving': None, 'merged_tree_sha256': None,
                                      'served_model_name': 'served',
                                      'serve_url': result['base_url']}


def test_the_bound_that_reads_the_receipt_is_not_tied_to_one_implementation(tmp_path):
    """``vllm-reviewed-context`` validates a reviewed single-sequence chat
    endpoint and nothing about vLLM, so a second implementation's receipt --
    which carries the neutral schema name -- must satisfy it under the one
    registered name. The name is historical and stays for the configurations
    that select it; the module behind it is neutral.
    """
    import hashlib
    from multivac_rsi.plugin_reference import resolve
    driver = AgentDriverSpec(kind='local_serve', base_url='http://reviewed/v1', model='reviewed')
    evidence = tmp_path/'evidence.json'; evidence.write_text('{"contract_fixture_only":true}')
    artifact = {'path': str(evidence.resolve()),
                'sha256': hashlib.sha256(evidence.read_bytes()).hexdigest()}
    create = resolve('multivac_rsi.driver_bounds', ['vllm-reviewed-context'])[0].load()
    assert create.__module__ == 'multivac_rsi.driver_services.reviewed_bounds'
    for schema in ('multivac_rsi.reviewed_context_bound.v1', 'multivac_rsi.vllm_context_bound.v1'):
        receipt = tmp_path/'receipt.json'
        receipt.write_text(json.dumps({'schema_version': schema, 'base_url': driver.base_url,
            'model': driver.model, 'max_model_len': 4096,
            'single_sequence_prompt_limit_verified': True, 'completion_limit_verified': True,
            'implementation': artifact, 'negative_test': artifact}))
        digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
        bound = create(driver=driver, receipt=receipt, receipt_sha256=digest)
        assert bound.context == 4096, schema
        assert 'vllm' not in bound.capabilities()['evidence_kind']
    receipt.write_text(json.dumps({'schema_version': 'multivac_rsi.invented.v9', 'base_url': driver.base_url,
        'model': driver.model, 'max_model_len': 4096,
        'single_sequence_prompt_limit_verified': True, 'completion_limit_verified': True,
        'implementation': artifact, 'negative_test': artifact}))
    with pytest.raises(ValueError, match='does not cover'):
        create(driver=driver, receipt=receipt,
               receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())


# -- selectable by configuration alone -----------------------------------


def test_no_platform_module_names_the_second_implementation():
    """A registered library that platform code has to know about is not a
    registration. The only places ``sglang`` may appear are its own two
    modules, the entry point, the library catalogue and the tests."""
    root = Path(__file__).parents[1]
    assert not [path.name for path in (root/'src/multivac_rsi/driver_services').rglob('*.py')
                if 'sglang' in path.read_text(encoding='utf-8').lower() or 'vllm' in path.name]
    service = {'sglang.py', 'sglang_bound_probe.py'}
    named = sorted(path.name for path in (root/'plugins/multivac-rsi-serving-builtin/src/multivac_rsi_serving_builtin').rglob('*.py')
                   if 'sglang' in path.read_text(encoding='utf-8').lower())
    assert set(named) == service, sorted(set(named) ^ service)
    # Nowhere on the managed-service path, and nowhere in src does anything
    # import the implementation or name it as a selection: the entry point in
    # pyproject.toml is the only thing that reaches it. (SGLang is mentioned in
    # prose elsewhere -- it is also an inference adapter in this repository --
    # which is why this asks about imports and the service path, not the word.)
    for module in ('src/multivac_rsi/driver_services/contract.py', 'src/multivac_rsi/managed_driver.py',
                   'src/multivac_rsi/driver_service.py', 'src/multivac_rsi/run_config.py',
                   'src/multivac_rsi/host.py', 'src/multivac_rsi/serve.py'):
        assert 'sglang' not in (root/module).read_text(encoding='utf-8').lower(), module
    # library_catalog.py is the documentation table, not code on any path: it
    # names every library a configuration may ask for, so a row mentioning this
    # plugin is the catalogue doing its job.
    for path in (root/'src').rglob('*.py'):
        if path.name in service or path.name == 'library_catalog.py':
            continue
        text = path.read_text(encoding='utf-8')
        assert 'driver_services.sglang' not in text, path
        assert 'managed-sglang' not in text, path


def test_a_configuration_selects_the_second_implementation_with_no_code_change(tmp_path, monkeypatch):
    """The committed managed-Driver example, with its plugin name changed and
    nothing else, resolves and binds its options -- which is the whole claim
    that a second serving library is a configuration choice."""
    from multivac_rsi.run_config import RunConfig
    source = Path(__file__).parents[1]/'examples/run_configs/self_weights_gpqa.json'
    raw = json.loads(source.read_text(encoding='utf-8'))
    options = dict(raw['driver_service']['options'])
    # vLLM's own arguments go out with vLLM; that is what moving them into the
    # implementation means.
    for key in ('tool_parser', 'server_args'):
        options.pop(key, None)
    options['image'] = IMAGE
    options['model_source'] = str(tmp_path)
    options['runtime_source_root'] = str(tmp_path)
    from multivac_rsi.run_config import _selected_entries, _load_configured_factory
    for plugin in ('managed-vllm', 'managed-sglang'):
        entry, = _selected_entries('multivac_rsi.driver_services', (plugin,))
        factory = _load_configured_factory(entry, options, 'driver_service')
        assert factory.__name__.startswith('Managed')
    # And the vLLM arguments are refused by the service that has no such flags.
    entry, = _selected_entries('multivac_rsi.driver_services', ('managed-sglang',))
    with pytest.raises(ValueError, match='do not match factory'):
        _load_configured_factory(entry, {**options, 'tool_parser': 'minicpm5'}, 'driver_service')


def test_a_shipped_configuration_selects_the_second_implementation():
    """`tests/test_plugin_selection.py` refuses a registered name no shipped
    configuration selects, and it caught this registration when it had none.
    The fragment it now has carries the real SGLang options and an explicit
    placeholder digest, because no pushed image carries SGLang here."""
    import importlib.util
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location(
        'multivac_rsi_r8_plugin_selection', root/'scripts/report_plugin_selection.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for group, name, packages, configurations, chose in module.report():
        if group == 'multivac_rsi.driver_services':
            assert max(packages, configurations), name + ' is registered and nothing selects it'
            if name == 'managed-sglang':
                assert chose, name
    fragment = root/'examples/config_fragments/driver_service_managed_sglang.json'
    raw = json.loads(fragment.read_text(encoding='utf-8'))
    assert set(raw) == {'driver_service'}, 'a fragment patches one dimension'
    assert raw['driver_service']['plugin'] == 'managed-sglang'
    options = raw['driver_service']['options']
    assert 'REPLACE_WITH' in options['image'], 'no pushed image carries SGLang, so say so'
    assert 'tool_parser' not in options, "tool_parser is vLLM's"
    # Every option it names is one this service really has.
    from multivac_rsi_serving_builtin.sglang import ManagedSglangService
    assert not set(options) - set(inspect.signature(ManagedSglangService).parameters)


def test_the_committed_configurations_keep_resolving_to_the_same_code():
    """Every option these two files name is still a parameter ``managed-vllm``
    has, and the bounds plugin they select still resolves."""
    from multivac_rsi.run_config import _selected_entries
    root = Path(__file__).parents[1]/'examples/run_configs'
    for name in ('self_weights_gpqa.json', 'self_weights_gpqa_chain.json'):
        raw = json.loads((root/name).read_text(encoding='utf-8'))
        entry, = _selected_entries('multivac_rsi.driver_services', (raw['driver_service']['plugin'],))
        service = entry.load()
        assert service.__module__ + ':' + service.__name__ == \
            'multivac_rsi_serving_builtin.vllm:ManagedVllmService', name
        unknown = set(raw['driver_service']['options']) - set(inspect.signature(service).parameters)
        assert not unknown, (name, sorted(unknown))
        bounds, = _selected_entries('multivac_rsi.driver_bounds',
                                    (raw['agent']['driver_transport']['bounds_plugin'],))
        assert callable(bounds.load()), name


def test_the_vllm_implementation_keeps_the_argv_and_receipt_it_had(tmp_path):
    """The split must be invisible to a configuration that already works, so
    pin the two things such a configuration can observe: the command line the
    deployment runs, and the schema its reviewed receipt is written under."""
    from multivac_rsi_serving_builtin.vllm import ManagedVllmService
    weights = tmp_path/'weights'; weights.mkdir()
    service = ManagedVllmService(image=IMAGE, model_source=weights, runtime_source_root=tmp_path,
                                 context=131072, output_allowance=32768, ttl_s=259200,
                                 python='/usr/bin/python3.12', port=8000, tool_parser='minicpm5',
                                 server_args=['--gpu-memory-utilization', '0.85'])
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='gen0')
    argv = service.server_argv(driver=driver, weights='/job/model', adapter=None,
                               environment={'PYTHONPATH': '/job/runtime', 'HF_HUB_OFFLINE': '1'},
                               runtime={'PYTHONPATH': '/job/runtime'})
    assert argv == ['env', 'PYTHONPATH=/job/runtime', 'HF_HUB_OFFLINE=1',
                    '/usr/bin/python3.12', '-m', 'vllm.entrypoints.openai.api_server',
                    '--model', '/job/model', '--served-model-name', 'gen0',
                    '--host', '0.0.0.0', '--port', '8000', '--max-model-len', '131072',
                    '--gpu-memory-utilization', '0.85',
                    '--enable-auto-tool-choice', '--tool-call-parser', 'minicpm5',
                    '--tool-parser-plugin',
                    '/job/runtime/multivac_rsi/runtime_adapters/minicpm5_tool_parser.py']
    assert service.receipt_schema_version == 'multivac_rsi.vllm_context_bound.v1'
    assert service.gpu == 1, 'the lease this service asked for was always one GPU'
    assert service.endpoint_serves({'data': [{'id': 'gen0', 'max_model_len': 131072}]}, driver)
    assert not service.endpoint_serves({'data': [{'id': 'gen0', 'max_model_len': 4096}]}, driver)
    with pytest.raises(ValueError, match='unknown platform tool parser'):
        ManagedVllmService(image=IMAGE, model_source=weights, runtime_source_root=tmp_path,
                           context=16, output_allowance=8, ttl_s=60, tool_parser='invented')


# -- the prohibitions ----------------------------------------------------

#: The Host surface for training, for evaluation and for choosing which
#: candidate becomes the next generation. The contract reaches none of it.
#:
#: Three of the four prohibitions are enforced here, by withholding the handle:
#: ``server_argv``, ``endpoint_serves`` and ``bound_probe_source`` are the only
#: code an implementation contributes and none of them is handed a Host, a
#: Compute client or the budget, so an implementation has nothing to train,
#: evaluate or select with. ``host_compute()`` is documented as ungated, so the
#: guarantee really is this and not a check further down. The fourth -- that a
#: service cannot return research instructions or move the selected model, the
#: generation allowance or the timeouts -- is enforced on ``prepare``'s result
#: in ``multivac_rsi.managed_driver`` and tested in ``tests/test_managed_driver.py``.
FORBIDDEN_HOST_SURFACE = ('bind_training_action', 'training_action', 'bind_inference_action',
                          'evaluation_session', 'bind_eval_session', 'bind_task_actions',
                          'generations', 'register_generation', 'mark_generation_served',
                          'allocate_weight_dir', 'copy_base_model_into', 'compile_cycle_plan')


def test_an_implementation_is_handed_no_host_compute_or_budget():
    """What an implementation may touch is the whole of why it cannot train,
    evaluate or select: a driver spec, two paths, an environment and a model
    listing. Widening one of these signatures to carry a Host would make all
    three prohibitions prose again, so pin them exactly."""
    for method in ('server_argv', 'endpoint_serves', 'bound_probe_source'):
        parameters = set(inspect.signature(getattr(ManagedModelService, method)).parameters)
        assert not parameters & {'host', 'compute', 'budget', 'lease', 'gateway',
                                 'generations', 'evaluation', 'training'}, method
    assert set(inspect.signature(ManagedModelService.server_argv).parameters) == \
        {'self', 'driver', 'weights', 'adapter', 'environment', 'runtime'}
    assert set(inspect.signature(ManagedModelService.endpoint_serves).parameters) == \
        {'self', 'models', 'driver'}
    assert set(inspect.signature(ManagedModelService.bound_probe_source).parameters) == {'self'}


@pytest.mark.parametrize('name,cls', registered(), ids=lambda value: getattr(value, '__name__', value))
def test_no_registered_service_brings_its_own_prepare(name, cls):
    """``prepare`` is the one method that is handed the Host, so an
    implementation that replaced it would be outside every prohibition above.
    ``close`` is deliberately not checked: the interface documents it as where
    an implementation releases its own non-Compute resources, so overriding it
    is allowed -- and an override that reached for research surface there would
    not be caught by anything, which is written down rather than claimed shut.
    """
    for method in ('prepare', 'served_model'):
        assert getattr(cls, method) is getattr(ManagedModelService, method), \
            name + ' replaces the contract\'s ' + method


class HostWithoutResearchSurface:
    """The Host doubles, with every training, evaluation and candidate-selection
    handle armed: reaching for one at all fails, rather than quietly returning
    a double that works."""

    def __init__(self, host):
        self._host = host

    def __getattr__(self, name):
        if name in FORBIDDEN_HOST_SURFACE:
            raise AssertionError('the managed model service reached host.' + name)
        return getattr(self._host, name)


def test_the_contract_trains_nothing_evaluates_nothing_and_selects_no_candidate(tmp_path, monkeypatch):
    """One pass of the contract's own body against a Host that refuses to be
    used for research: it takes one DEPLOY lease, reclaimed by the ttl it was
    given, generates one token per fixed request, and returns three keys."""
    weights = tmp_path/'weights'; weights.mkdir()
    service = Example(image=IMAGE, model_source=weights, runtime_source_root=tmp_path,
                      context=4096, output_allowance=256, ttl_s=900, gpu=0, cpu=2, mem_gb=8,
                      ready_timeout_s=30, port=8112)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served')
    host, calls = _doubles(monkeypatch, tmp_path, service, driver)
    (tmp_path/'control').mkdir()

    result = service.prepare(HostWithoutResearchSurface(host), driver)

    # The one lease it took is the device layer's, for deployment, and the ttl
    # is what reclaims it -- not anything the service decides later.
    assert calls['lease_spec'].role.value == 'deploy'
    assert calls['lease_spec'].timeout_s == 900
    # Its own inference is infrastructure: one token each, no candidate text.
    assert [payload['max_tokens'] for _path, payload in calls['requests']] == [1, 1, 1]
    assert set(result) == {'base_url', 'service_binding', 'bounds_options'}
    # The generation it serves is reported, not chosen: ``served_model`` says
    # which weights are behind the endpoint and the platform
    # (``self_iteration.attach_driver``) is what compares that against the
    # generation the run already declared.
    assert service.served_model()['weight_dir'] == str(weights)


def test_the_receipt_records_the_limits_the_serving_ran_under(tmp_path, monkeypatch):
    """What the run could not answer afterwards: how many slots did it have?

    The effective ``max_concurrent_requests`` appeared in no receipt --
    ``control/managed_driver.json``, ``run_config.json``,
    ``served_driver.json`` and ``control/driver_service/*`` all lacked it --
    so reading one smoke's concurrency came down to "the source default is 1
    and the configuration overrode nothing". That is an inference about code,
    offered in place of a measurement of a run.

    The client's two retry numbers are here too, because a queue refusal is
    only worth what the client will do with it: the longest wait one can buy
    is ``retry_attempts * min(retry_max_delay_s, Retry-After)``, so the
    server's bound alone cannot say whether a refusal reaches anyone. The four
    together can, and no single owner holds them.
    """
    weights = tmp_path/'weights'; weights.mkdir()
    service = Example(image=IMAGE, model_source=weights, runtime_source_root=tmp_path,
                      context=4096, output_allowance=256, ttl_s=900, gpu=0, cpu=2, mem_gb=8,
                      ready_timeout_s=30, port=8111, environment={},
                      max_concurrent_requests=4, request_queue_wait_s=90)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served',
                             retry_attempts=3, retry_max_delay_s=25.0)
    host, _calls = _doubles(monkeypatch, tmp_path, service, driver)
    (tmp_path/'control').mkdir()
    result = service.prepare(host, driver)
    receipt = json.loads(Path(result['bounds_options']['receipt']).read_text())
    assert receipt['service_limits'] == {'max_concurrent_requests': 4,
                                         'request_queue_wait_s': 90,
                                         'client_retry_attempts': 3,
                                         'client_retry_max_delay_s': 25.0}


def test_a_vision_driver_is_proved_on_the_running_server_before_the_receipt_admits_images(tmp_path, monkeypatch):
    from multivac_rsi.driver_services.reviewed_bounds import create
    weights = tmp_path/'weights'; weights.mkdir()
    service = Example(image=IMAGE, model_source=weights, runtime_source_root=tmp_path,
                      context=4096, output_allowance=256, ttl_s=900, gpu=0, cpu=2, mem_gb=8,
                      ready_timeout_s=30, port=8111, environment={})
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served', image_input=True)
    host, calls = _doubles(monkeypatch, tmp_path, service, driver)
    (tmp_path/'control').mkdir()
    result = service.prepare(host, driver)
    path, payload = calls['requests'][-1]
    parts = payload['messages'][0]['content']
    assert payload['max_tokens'] == 1 and parts[1]['image_url']['url'].startswith('data:image/png;base64,')
    receipt = json.loads(Path(result['bounds_options']['receipt']).read_text())
    assert receipt['input_modalities'] == ['text', 'image']
    bound = create(driver=AgentDriverSpec(kind='local_serve', base_url=result['base_url'], model='served',
                                          image_input=True), **result['bounds_options'])
    assert bound.bound_request('/chat/completions', json.dumps(payload).encode()) == 4096 + 1
    # A text driver gets a text receipt and sends no image.
    (tmp_path/'control/driver_service/reviewed_receipt.json').unlink()
    for name in ('implementation', 'negative_test'):
        (tmp_path/'control/driver_service'/(name + '.json')).unlink()
    (tmp_path/'control/driver_service').rmdir()
    text = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served')
    result = service.prepare(host, text)
    assert json.loads(Path(result['bounds_options']['receipt']).read_text())['input_modalities'] == ['text']
    assert not any(isinstance(m['content'], list) for _p, body in calls['requests'] for m in body['messages'])


class ExampleWithTools(Example):
    def parses_tool_calls(self):
        return True


def _tool_driver(monkeypatch, calls, *, structured=True):
    class Driver:
        def __init__(self, *args, **kwargs):
            self._usage = {'prompt_tokens': 0, 'completion_tokens': 0}
            calls['requests'] = []
        def request_json(self, path, payload):
            calls['requests'].append((path, payload))
            self._usage = {'prompt_tokens': self._usage['prompt_tokens'] + 7,
                           'completion_tokens': self._usage['completion_tokens'] + 1}
            if payload.get('tools') and payload['messages'][-1]['role'] == 'user' and len(payload['messages']) == 1:
                if not structured:
                    return {'choices': [{'message': {'role': 'assistant', 'content':
                            '<tool_call>\n<function=status>\n<parameter=detail>\nready\n</parameter>\n</function>\n</tool_call>'}}]}
                return {'choices': [{'message': {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'call-7', 'type': 'function',
                     'function': {'name': 'status', 'arguments': '{"detail": "ready"}'}}]}}]}
            return {'choices': [{'message': {'role': 'assistant', 'content': 'OK'}}]}
        def usage(self):
            return dict(self._usage)
    monkeypatch.setattr('multivac_rsi.agent_driver.OpenAICompatibleDriver', Driver)


def _tool_service(tmp_path):
    weights = tmp_path/'weights'; weights.mkdir()
    return ExampleWithTools(image=IMAGE, model_source=weights, runtime_source_root=tmp_path,
                            context=4096, output_allowance=256, ttl_s=900, gpu=0, cpu=2, mem_gb=8,
                            ready_timeout_s=30, port=8111, environment={})


def test_a_service_that_parses_tool_calls_proves_a_round_trip_before_binding(tmp_path, monkeypatch):
    service = _tool_service(tmp_path)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served')
    host, calls = _doubles(monkeypatch, tmp_path, service, driver)
    _tool_driver(monkeypatch, calls)
    (tmp_path/'control').mkdir()
    result = service.prepare(host, driver)
    tool_requests = [body for _path, body in calls['requests'] if body.get('tools') and
                     body['tools'][0]['function']['name'] == 'status' and 'tool_choice' in body]
    assert len(tool_requests) == 1 and tool_requests[0]['max_tokens'] == 256
    replay = calls['requests'][-1][1]['messages']
    assert replay[-2]['tool_calls'][0]['id'] == 'call-7' and replay[-1] == {
        'role': 'tool', 'tool_call_id': 'call-7', 'content': 'ready'}
    receipt = json.loads(Path(result['bounds_options']['receipt']).read_text())
    assert receipt['tool_call_round_trip_verified'] is True
    negative = json.loads((tmp_path/'control/driver_service/negative_test.json').read_text())
    assert negative['tool_call_round_trip']['arguments'] == {'detail': 'ready'}
    assert calls['journal'][0][1]['infrastructure_tokens'] == 24 + 16


def test_a_tool_call_returned_as_text_stops_the_service_before_it_is_used(tmp_path, monkeypatch):
    service = _tool_service(tmp_path)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served')
    host, calls = _doubles(monkeypatch, tmp_path, service, driver)
    _tool_driver(monkeypatch, calls, structured=False)
    (tmp_path/'control').mkdir()
    with pytest.raises(RuntimeError, match='no structured tool call'):
        service.prepare(host, driver)
    assert not (tmp_path/'control/driver_service').exists()


def test_vllm_ships_qwen_parsers_by_name_with_no_plugin_file(tmp_path):
    from multivac_rsi_serving_builtin.vllm import BUILTIN_TOOL_PARSERS, ManagedVllmService
    assert 'qwen3_coder' in BUILTIN_TOOL_PARSERS and 'hermes' in BUILTIN_TOOL_PARSERS
    service = ManagedVllmService(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path, context=16,
                                 output_allowance=8, ttl_s=60, tool_parser='qwen3_coder')
    argv = service.server_argv(adapter=None, driver=AgentDriverSpec(kind='local_serve', base_url='http://x/v1', model='m'),
                               weights='/job/model', environment={}, runtime={'PYTHONPATH': '/job/runtime'})
    assert argv[-3:] == ['--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder']
    assert '--tool-parser-plugin' not in argv and service.parses_tool_calls() is True
    with pytest.raises(ValueError, match='cannot override'):
        ManagedVllmService(image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path, context=16,
                           output_allowance=8, ttl_s=60, tool_parser='qwen3_coder',
                           server_args=['--tool-call-parser', 'hermes'])
