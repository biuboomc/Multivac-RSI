"""Serving an adapter the serving library cannot apply: merge it, serve that.

A LoRA-capable server applies an adapter itself -- ``adapter_serving:
native``, the default, and what the vLLM service does with
``--enable-lora``. Some images cannot, for some architectures: vLLM
0.16.0rc2.dev502+gade81f17f dies in its own dummy-LoRA warm-up on a
``qwen3_5`` base, before any request. ``adapter_serving: merge_on_serve`` is
the way out that does not cost a generation its adapter: the lease merges base
and adapter in its own scratch, serves the merged weights under the same served
name with no adapter at all, and keeps nothing -- what the generation stores is
still the adapter, and the receipt says which of the two happened.

Which mode applies is decided by a declaration about the *image*, naming
architectures, so nothing here knows a model by name.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.driver_services import contract as contract_module
from multivac_rsi.driver_services.contract import (ADAPTER_TARGET, MERGED_TARGET, MERGE_SCRIPT,
                                              ManagedModelService, WEIGHTS_TARGET,
                                              environment_argv)

IMAGE = 'registry.example/serving@sha256:' + 'c' * 64

ADAPTER_CONFIG = {'peft_type': 'LORA', 'r': 16, 'lora_alpha': 32, 'target_modules': ['q_proj']}


def base_dir(root, *, model_type='llama', architectures=('LlamaForCausalLM',), text_config=None):
    root.mkdir(parents=True)
    document = {'model_type': model_type, 'architectures': list(architectures)}
    if text_config is not None:
        document['text_config'] = text_config
    (root / 'config.json').write_text(json.dumps(document))
    (root / 'model.safetensors').write_bytes(b'base-weights')
    return root


def adapter_dir(root, **overrides):
    root.mkdir(parents=True)
    (root / 'adapter_config.json').write_text(json.dumps({**ADAPTER_CONFIG, **overrides}))
    (root / 'adapter_model.safetensors').write_bytes(b'adapter-weights')
    return root


class Library(ManagedModelService):
    """A serving library with no LoRA at all, which merged weights do not need."""

    receipt_schema_version = 'multivac_rsi.reviewed_context_bound.v1'
    evidence_kind = 'merge-on-serve-test-only'

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        assert adapter is None, 'merged weights are served without an adapter'
        self.served_weights = weights
        return [*environment_argv(environment), self.python, '-m', 'example.serve',
                '--weights', weights, '--name', driver.model, '--window', str(self.context)]

    def endpoint_serves(self, models, driver):
        return any(row['id'] == driver.model and row['window'] == self.context
                   for row in models['data'])

    def bound_probe_source(self):
        return Path(__file__)


def service_for(tmp_path, *, base, adapter=None, **options):
    return Library(image=IMAGE, model_source=base, runtime_source_root=tmp_path,
                   context=4096, output_allowance=256, ttl_s=900, gpu=1, cpu=2, mem_gb=8,
                   ready_timeout_s=30, port=8111, adapter_source=adapter, **options)


# -- which mode applies, and why -----------------------------------------


def test_the_default_is_the_library_applying_the_adapter_itself(tmp_path):
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'adapter'))
    assert service.resolve_adapter_serving() == ('native', 'configured')


def test_no_adapter_resolves_to_no_adapter_serving(tmp_path):
    """Generation 0 of a chain: the same configuration, and nothing to serve."""
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter_serving='merge_on_serve',
                          native_adapter_unsupported_architectures=('llama',))
    assert service.resolve_adapter_serving() is None


def test_a_declared_architecture_is_merged_without_the_configuration_saying_so(tmp_path):
    """The declaration is about the image, and it names an architecture."""
    base = base_dir(tmp_path / 'base', model_type='qwen3_5',
                    architectures=('Qwen3_5ForConditionalGeneration',))
    service = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'adapter'),
                          native_adapter_unsupported_architectures=('Qwen3_5ForConditionalGeneration',))
    assert service.resolve_adapter_serving() == (
        'merge_on_serve', 'declared_unsupported:Qwen3_5ForConditionalGeneration')
    # And a declaration that does not match this base changes nothing.
    other = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'adapter2'),
                        native_adapter_unsupported_architectures=('SomeOtherForCausalLM',))
    assert other.resolve_adapter_serving() == ('native', 'configured')


def test_a_declaration_matches_a_multimodal_text_config_too(tmp_path):
    base = base_dir(tmp_path / 'base', model_type='wrapper', architectures=('WrapperModel',),
                    text_config={'model_type': 'qwen3_5'})
    service = service_for(tmp_path, base=base, adapter=adapter_dir(tmp_path / 'adapter'),
                          native_adapter_unsupported_architectures=('qwen3_5',))
    assert service.resolve_adapter_serving() == ('merge_on_serve', 'declared_unsupported:qwen3_5')


def test_the_configuration_can_ask_for_a_merge_outright(tmp_path):
    service = service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                          adapter=adapter_dir(tmp_path / 'adapter'),
                          adapter_serving='merge_on_serve')
    assert service.resolve_adapter_serving() == ('merge_on_serve', 'configured')


@pytest.mark.parametrize('options, message', [
    ({'adapter_serving': 'merge'}, 'adapter_serving must be one of'),
    ({'native_adapter_unsupported_architectures': ('',)}, 'non-empty string'),
    ({'native_adapter_unsupported_architectures': (7,)}, 'non-empty string'),
    ({'base_revision': ''}, 'non-empty string'),
])
def test_an_unusable_declaration_is_refused_before_a_lease(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        service_for(tmp_path, base=base_dir(tmp_path / 'base'),
                    adapter=adapter_dir(tmp_path / 'adapter'), **options)


# -- the whole contract, through a merge ----------------------------------


def doubles(monkeypatch, tmp_path, service, driver, *, merge_report):
    calls = {'put': [], 'get': [], 'exec': [], 'journal': [], 'launch': None}
    artifact = tmp_path / 'from_worker.json'
    artifact.write_text(json.dumps({'probe': 'fixture'}) + '\n')

    class Compute:
        def request(self, spec):
            calls['lease_spec'] = spec
            return 'L1'

        def put(self, lease, source, target):
            calls['put'].append((str(source), target))

        def get(self, lease, path):
            calls['get'].append(path)
            return path

        def connect_exec(self, lease, argv, timeout_s=None):
            calls['exec'].append(list(argv))
            if argv[:2] == ['python3', '-c']:
                return SimpleNamespace(exit_code=0, timed_out=False, stdout='10.0.0.7\n')
            if any(MERGE_SCRIPT in part for part in argv):
                return SimpleNamespace(exit_code=0, timed_out=False,
                                       stdout=json.dumps(merge_report) + '\n')
            return SimpleNamespace(exit_code=0, timed_out=False,
                                   stdout=json.dumps({'ok': True}) + '\n')

    compute = Compute()
    journal = SimpleNamespace(append=lambda event, **fields: calls['journal'].append((event, fields)))
    host = SimpleNamespace(host_compute=lambda: compute, run_dir=tmp_path, budget=None,
                           artifacts=SimpleNamespace(resolve=lambda value: artifact),
                           trajectory_journal=lambda: journal,
                           serve_process_alive=lambda lease, port: True)

    def launch(lease, *, weight_dir, public_host, argv, port):
        calls['launch'] = {'weight_dir': weight_dir, 'argv': list(argv), 'port': port}
        return 'http://10.0.0.7:' + str(port)

    host.launch_model_service = launch
    monkeypatch.setattr('multivac_rsi.agent_cpu.stage_platform_runtime',
                        lambda *args, **kwargs: {'PYTHONPATH': '/opt/runtime'})
    monkeypatch.setattr('multivac_rsi.compute.readiness.wait_compute_ready', lambda *a, **k: None)
    monkeypatch.setattr('multivac_rsi.driver_service.register_driver_service',
                        lambda host, **kwargs: SimpleNamespace(process_identity='identity'))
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
    return host, calls


MERGE_REPORT = {'ok': True, 'sha256': 'e' * 64, 'bytes': 55_586_114_863, 'files': 19,
                'loader': 'AutoModelForCausalLM', 'companions': ['AutoProcessor']}


def test_a_merged_generation_is_served_as_weights_and_recorded_as_an_adapter(tmp_path, monkeypatch):
    base = base_dir(tmp_path / 'base', model_type='qwen3_5',
                    architectures=('Qwen3_5ForConditionalGeneration',))
    adapter = adapter_dir(tmp_path / 'adapter')
    service = service_for(tmp_path, base=base, adapter=adapter, base_revision='1d4bf0f2ff60',
                          native_adapter_unsupported_architectures=('qwen3_5',))
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='rsi-driver')
    host, calls = doubles(monkeypatch, tmp_path, service, driver, merge_report=MERGE_REPORT)
    (tmp_path / 'control').mkdir()

    result = service.prepare(host, driver)

    # Both artifacts were transferred, and the merge ran inside the lease on
    # the contract's own paths, under the service's python.
    assert (str(base), WEIGHTS_TARGET) in calls['put']
    assert (str(adapter), ADAPTER_TARGET) in calls['put']
    merge = next(argv for argv in calls['exec'] if any(MERGE_SCRIPT in part for part in argv))
    assert merge[-3:] == [WEIGHTS_TARGET, ADAPTER_TARGET, MERGED_TARGET]
    assert merge[0] == 'env' and 'PYTHONPATH=/opt/runtime' in merge
    assert merge[-4] == '/opt/runtime/' + MERGE_SCRIPT
    # The server was launched on the merged tree, with no adapter and under the
    # name the Agent requests -- the same name a native generation answers to.
    assert service.served_weights == MERGED_TARGET
    assert calls['launch']['weight_dir'] == MERGED_TARGET
    assert '--name' in calls['launch']['argv']
    assert calls['launch']['argv'][calls['launch']['argv'].index('--name') + 1] == 'rsi-driver'
    assert not any('lora' in part.lower() for part in calls['launch']['argv'])
    # The receipt says which way the adapter was served, over which base, and
    # what the merged tree was -- including that it was not kept.
    receipt = json.loads(Path(result['bounds_options']['receipt']).read_text())
    served = receipt['adapter_serving']
    assert served['mode'] == 'merge_on_serve'
    assert served['reason'] == 'declared_unsupported:qwen3_5'
    assert served['base_dir'] == str(base) and served['base_revision'] == '1d4bf0f2ff60'
    assert served['adapter_dir'] == str(adapter) and len(served['adapter_sha256']) == 64
    assert served['merged_tree_sha256'] == 'e' * 64
    assert served['merged_weight_dir'] == MERGED_TARGET
    assert served['merged_tree_persisted'] is False
    # And the journal carries the same statement, for a reader of the chain.
    event, fields = next(row for row in calls['journal'] if row[0] == 'driver_service_adapter_served')
    assert fields['mode'] == 'merge_on_serve' and fields['merged_tree_sha256'] == 'e' * 64
    assert fields['base_revision'] == '1d4bf0f2ff60'
    assert service.served_model()['adapter_serving'] == 'merge_on_serve'
    # What the run keeps naming as the generation's weights is still the base
    # and the adapter: the merged tree is not one of them.
    assert service.served_model()['weight_dir'] == str(base)
    assert service.served_model()['adapter_dir'] == str(adapter)


def test_the_merged_tree_is_never_taken_into_the_runs_storage(tmp_path, monkeypatch):
    base = base_dir(tmp_path / 'base')
    adapter = adapter_dir(tmp_path / 'adapter')
    service = service_for(tmp_path, base=base, adapter=adapter, adapter_serving='merge_on_serve')
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='rsi-driver')
    host, calls = doubles(monkeypatch, tmp_path, service, driver, merge_report=MERGE_REPORT)
    (tmp_path / 'control').mkdir()

    service.prepare(host, driver)

    # Nothing was fetched out of the lease but the probe's two documents.
    assert all(not path.startswith(MERGED_TARGET) for path in calls['get'])
    assert sorted(calls['get']) == ['/job/service_bounds/implementation.json',
                                    '/job/service_bounds/negative_test.json']
    # Nothing under the run directory holds the merged weights: what is written
    # there is the receipt, which records the digest and nothing else.
    assert sorted(path.name for path in (tmp_path / 'control/driver_service').iterdir()) == \
        ['implementation.json', 'negative_test.json', 'reviewed_receipt.json']
    for path in (tmp_path / 'control').rglob('*'):
        if path.is_file():
            # The receipt names the merged tree; nothing in the run holds it.
            assert b'merged-weights' not in path.read_bytes()
    # And the scratch is removed when the service closes, not left to a reaper.
    service.close(host)
    assert ['rm', '-rf', MERGED_TARGET] in calls['exec']
    assert service.merged is None


def test_the_contract_never_reads_the_merged_tree_out_of_the_lease():
    """A source-level lock: a merged tree that could be fetched could be kept."""
    source = Path(contract_module.__file__).read_text(encoding='utf-8')
    for line in source.splitlines():
        if 'MERGED_TARGET' not in line:
            continue
        assert 'compute.get' not in line and 'add_path' not in line and 'artifacts' not in line, line


# -- vLLM, the library that does have LoRA --------------------------------


def test_the_vllm_service_passes_no_lora_flags_for_merged_weights(tmp_path):
    from multivac_rsi.driver_services.vllm import ManagedVllmService

    base = base_dir(tmp_path / 'base', model_type='qwen3_5')
    adapter = adapter_dir(tmp_path / 'adapter')
    shared = dict(image=IMAGE, model_source=base, runtime_source_root=tmp_path, context=4096,
                  output_allowance=256, ttl_s=900, adapter_source=adapter)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='rsi-driver')

    merged = ManagedVllmService(**shared, native_adapter_unsupported_architectures=('qwen3_5',))
    argv = merged.server_argv(driver=driver, weights=MERGED_TARGET, adapter=None,
                              environment={'PYTHONPATH': '/opt/runtime'}, runtime={})
    assert MERGED_TARGET in argv and '--enable-lora' not in argv
    # The served name is the Agent's, unchanged, and no base card is split off:
    # there is one model here, and it is the merged one.
    assert argv[argv.index('--served-model-name') + 1] == 'rsi-driver'
    assert merged.endpoint_serves({'data': [{'id': 'rsi-driver', 'max_model_len': 4096}]}, driver)
    # A rank for an adapter this server will never be given is refused.
    with pytest.raises(ValueError, match='without a LoRA rank'):
        ManagedVllmService(**shared, adapter_serving='merge_on_serve', max_lora_rank=8)
    # And the LoRA flags stay reserved under a merge: free-form server args
    # are not a way to hand this server an adapter the run never verified.
    with pytest.raises(ValueError, match='cannot override'):
        ManagedVllmService(**shared, adapter_serving='merge_on_serve',
                           server_args=['--enable-lora'])

    # Native serving is untouched: the adapter is vLLM's own LoRA module.
    native = ManagedVllmService(**shared)
    native_argv = native.server_argv(driver=driver, weights=WEIGHTS_TARGET, adapter=ADAPTER_TARGET,
                                     environment={'PYTHONPATH': '/opt/runtime'}, runtime={})
    assert '--enable-lora' in native_argv
    assert 'rsi-driver=' + ADAPTER_TARGET in native_argv
    assert native_argv[native_argv.index('--max-lora-rank') + 1] == '16'


# -- the merge itself -----------------------------------------------------


STUB_TRANSFORMERS = '''
import json, pathlib

class _Model:
    def __init__(self, base):
        self.base = pathlib.Path(base)
    def merge_and_unload(self):
        return self
    def save_pretrained(self, output, safe_serialization=True):
        output = pathlib.Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.json").write_text((self.base / "config.json").read_text())
        (output / "model.safetensors").write_bytes(b"merged-weights")

class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(base, **kwargs):
        if "dtype" not in kwargs:
            raise TypeError("this loader takes dtype")
        return _Model(base)

class AutoProcessor:
    @staticmethod
    def from_pretrained(base, **kwargs):
        raise ValueError("this checkpoint has no processor")

class _Tokenizer:
    def save_pretrained(self, output):
        (pathlib.Path(output) / "tokenizer.json").write_text("{}")

class AutoTokenizer:
    @staticmethod
    def from_pretrained(base, **kwargs):
        return _Tokenizer()
'''

STUB_PEFT = '''
class PeftModel:
    @staticmethod
    def from_pretrained(model, adapter):
        model.merged_from = adapter
        return model
'''

STUB_TORCH = 'bfloat16 = "bfloat16"\n'


def merge_module(tmp_path, monkeypatch):
    """The merge script, with stand-ins for the libraries the image supplies."""
    import importlib.util
    import sys

    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    (stubs / 'transformers.py').write_text(STUB_TRANSFORMERS)
    (stubs / 'peft.py').write_text(STUB_PEFT)
    (stubs / 'torch.py').write_text(STUB_TORCH)
    monkeypatch.syspath_prepend(str(stubs))
    for name in ('transformers', 'peft', 'torch'):
        sys.modules.pop(name, None)
    path = Path(contract_module.__file__).parent.parent / 'runtime_adapters/merge_lora_adapter.py'
    spec = importlib.util.spec_from_file_location('multivac_rsi_merge_lora_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_merge_writes_one_tree_and_digests_what_it_wrote(tmp_path, monkeypatch):
    module = merge_module(tmp_path, monkeypatch)
    base = base_dir(tmp_path / 'base')
    adapter = adapter_dir(tmp_path / 'adapter')
    output = tmp_path / 'merged'

    report = module.merge(base, adapter, output)

    assert report['ok'] is True and report['files'] == 3
    assert report['loader'] == 'AutoModelForCausalLM'
    # The processor refused this checkpoint and the tokenizer took it: a merged
    # tree with neither could not be served, so one of them is required.
    assert report['companions'] == ['AutoTokenizer']
    assert sorted(path.name for path in output.iterdir()) == \
        ['config.json', 'model.safetensors', 'tokenizer.json']
    from multivac_rsi.artifacts import path_identity
    assert report['sha256'] == path_identity(output)['sha256']
    assert report['bytes'] == path_identity(output)['size_bytes']


@pytest.mark.parametrize('case, message', [
    ('no_base', 'config.json'),
    ('no_adapter', 'PEFT adapter directory'),
    ('output_exists', 'already exists'),
])
def test_the_merge_refuses_what_it_cannot_merge(tmp_path, monkeypatch, case, message):
    module = merge_module(tmp_path, monkeypatch)
    base = base_dir(tmp_path / 'base')
    adapter = adapter_dir(tmp_path / 'adapter')
    output = tmp_path / 'merged'
    if case == 'no_base':
        (base / 'config.json').unlink()
    if case == 'no_adapter':
        (adapter / 'adapter_config.json').unlink()
    if case == 'output_exists':
        output.mkdir()
    with pytest.raises(SystemExit, match=message):
        module.merge(base, adapter, output)
