"""Real CPU executor with an explicit llama-cpp-python protocol fixture; no library claims."""
import json
import subprocess
import sys

import pytest

from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.inference_runtime import inference_adapter_from_config
from test_configured_training import prepared  # noqa: F401  (fixture)


LLAMA_CPP = '''from pathlib import Path

__version__ = '0.3.36'
_GPU_OFFLOAD = False


def llama_supports_gpu_offload():
    return _GPU_OFFLOAD


class Llama:
    def __init__(self, model_path, **kwargs):
        path = Path(model_path)
        assert path.is_file() and path.suffix == '.gguf', model_path
        assert path.read_bytes() == b'GGUF-fixture'
        self.model_path = str(path)
        self.kwargs = dict(kwargs)

    def __call__(self, prompt, max_tokens=16, stream=False, **kwargs):
        assert stream is False
        assert isinstance(prompt, str)
        pt = max(1, len(prompt.split()))
        text = 'raw:%s:seed=%s' % (prompt, kwargs.get('seed'))
        return {
            'choices': [{'text': text, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': pt, 'completion_tokens': min(max_tokens, 2)},
        }

    def create_chat_completion(self, messages, max_tokens=16, stream=False, **kwargs):
        assert stream is False
        assert isinstance(messages, list) and messages[-1]['role'] == 'user'
        sys_prefix = messages[0]['content'] + '|' if len(messages) > 1 and messages[0]['role'] == 'system' else ''
        prompt = messages[-1]['content']
        pt = max(1, len((sys_prefix + prompt).split()) + 2)
        text = 'chat:%s%s:seed=%s' % (sys_prefix, prompt, kwargs.get('seed'))
        return {
            'choices': [{'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': pt, 'completion_tokens': min(max_tokens, 3)},
        }
'''


@pytest.fixture
def batch(prepared, tmp_path):  # noqa: F811
    host, _, _, _ = prepared
    package = tmp_path / 'llama-cpp-fixture'
    (package / 'llama_cpp').mkdir(parents=True)
    (package / 'llama_cpp/__init__.py').write_text(LLAMA_CPP, encoding='utf-8')
    info = package / 'llama_cpp_python-0.3.36.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: llama-cpp-python\nVersion: 0.3.36\n',
                                    encoding='utf-8')

    model_dir = tmp_path / 'gguf_model'
    model_dir.mkdir()
    (model_dir / 'tiny.gguf').write_bytes(b'GGUF-fixture')
    model_ref = host.artifacts.add_path(model_dir)

    config = {
        'adapter': 'llama_cpp',
        'version': '0.3.36',
        'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 30},
        'engine_args': {'n_ctx': 256, 'n_threads': 2},
        'env': {'PYTHONPATH': str(package)},
        'sampling': {'temperature': 0.7, 'max_tokens': 4, 'n': 2, 'seed': 10},
        'chat': {'system_prompt': 'Be brief.'},
        'required_input_types': ['text'],
    }
    candidate = Candidate.new(CandidateKind.WEIGHTS, [model_ref])
    items = host.artifacts.add_text(
        json.dumps({'items': [{'id': 'one', 'prompt': 'hello there'},
                              {'id': 'two', 'prompt': 'world'}]}),
        'items.json',
    )
    return host, candidate, items, config, package, model_dir


def _library(package, replacement):
    script = package / 'llama_cpp/__init__.py'
    body = script.read_text(encoding='utf-8')
    assert replacement[0] in body
    script.write_text(body.replace(*replacement), encoding='utf-8')


def test_batch_chat_uses_target_identity_and_offsets_sample_seeds(batch):
    host, candidate, items, config, _, _ = batch
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert output['schema_version'] == 'multivac_rsi.llama_cpp_batch.v1'
    assert output['model_sha256'] == candidate.artifacts[0].sha256
    assert output['items_sha256'] == items.sha256
    assert output['protocol_sha256'] == adapter.protocol_sha256
    assert output['dependency_versions'] == {'llama-cpp-python': '0.3.36'}
    assert output['gpu_offload_supported'] is False
    assert output['n_gpu_layers'] == 0
    assert [row['id'] for row in output['predictions']] == ['one', 'two']
    assert output['predictions'][0]['outputs'] == [
        {'text': 'chat:Be brief.|hello there:seed=10', 'tokens': 3, 'finish_reason': 'stop'},
        {'text': 'chat:Be brief.|hello there:seed=11', 'tokens': 3, 'finish_reason': 'stop'},
    ]
    assert output['predictions'][1]['outputs'] == [
        {'text': 'chat:Be brief.|world:seed=10', 'tokens': 3, 'finish_reason': 'stop'},
        {'text': 'chat:Be brief.|world:seed=11', 'tokens': 3, 'finish_reason': 'stop'},
    ]


def test_batch_raw_completion_and_single_gguf_file_candidate(batch):
    host, _, items, config, _, model_dir = batch
    single_file_ref = host.artifacts.add_path(model_dir / 'tiny.gguf')
    candidate = Candidate.new(CandidateKind.WEIGHTS, [single_file_ref])
    raw_config = {k: v for k, v in config.items() if k != 'chat'}
    raw_config['sampling'] = {'temperature': 0.0, 'max_tokens': 4, 'n': 1}
    adapter = inference_adapter_from_config(raw_config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert output['predictions'][0]['outputs'] == [
        {'text': 'raw:hello there:seed=None', 'tokens': 2, 'finish_reason': 'stop'},
    ]


def test_config_validation_refuses_bad_engine_sampling_and_gpu_mismatch(batch):
    _, _, _, config, _, _ = batch
    with pytest.raises(ValueError, match='n_gpu_layers must be 0'):
        inference_adapter_from_config({**config, 'engine_args': {'n_gpu_layers': 8}})
    with pytest.raises(ValueError, match='llama.cpp engine takes no'):
        inference_adapter_from_config({**config, 'engine_args': {'model_path': '/etc/passwd'}})
    with pytest.raises(ValueError, match='llama.cpp sampling takes no'):
        inference_adapter_from_config({**config, 'sampling': {'max_tokens': 4, 'stream': True}})
    with pytest.raises(ValueError, match='temperature above 0'):
        inference_adapter_from_config({**config, 'sampling': {'max_tokens': 4, 'n': 2, 'temperature': 0.0}})
    with pytest.raises(ValueError, match='unknown llama.cpp'):
        inference_adapter_from_config({**config, 'bogus': 1})
    with pytest.raises(ValueError, match='version declarations conflict'):
        inference_adapter_from_config({**config, 'dependencies': {'llama-cpp-python': '0.2.0'}})


def test_validate_inputs_requires_single_gguf(batch, tmp_path):
    host, _, items, config, _, _ = batch
    adapter = inference_adapter_from_config(config)

    empty_dir = tmp_path / 'empty'
    empty_dir.mkdir()
    (empty_dir / 'readme.txt').write_text('no gguf', encoding='utf-8')
    empty_cand = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(empty_dir)])
    with pytest.raises(ValueError, match='exactly one .gguf'):
        adapter.validate_inputs(empty_cand, items, artifacts=host.artifacts)

    two_dir = tmp_path / 'two'
    two_dir.mkdir()
    (two_dir / 'a.gguf').write_bytes(b'a')
    (two_dir / 'b.gguf').write_bytes(b'b')
    two_cand = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(two_dir)])
    with pytest.raises(ValueError, match='exactly one .gguf'):
        adapter.validate_inputs(two_cand, items, artifacts=host.artifacts)

    non_gguf = tmp_path / 'model.bin'
    non_gguf.write_bytes(b'bin')
    bin_cand = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(non_gguf)])
    with pytest.raises(ValueError, match='.gguf suffix'):
        adapter.validate_inputs(bin_cand, items, artifacts=host.artifacts)


def test_worker_refuses_gpu_lease_on_cpu_only_wheel(batch, tmp_path):
    from multivac_rsi_inferencers_builtin import llama_cpp as mod

    host, candidate, items, config, package, _ = batch
    gpu_config = {**config, 'lease': {**config['lease'], 'gpu': 1}, 'engine_args': {'n_gpu_layers': -1}}
    adapter = inference_adapter_from_config(gpu_config)
    worker_cfg, _ = adapter.validate_inputs(candidate, items, artifacts=host.artifacts)
    script = tmp_path / 'worker_gpu.py'
    script.write_text(
        'import json\nCONFIG=json.loads(' + repr(json.dumps(worker_cfg)) + ')\n' + mod._WORKER,
        encoding='utf-8',
    )
    proc = subprocess.run(
        [sys.executable, str(script),
         '--candidate', str(host.artifacts.resolve(candidate.artifacts[0])),
         '--items', str(host.artifacts.resolve(items)),
         '--out', str(tmp_path / 'out')],
        env={'PYTHONPATH': str(package)},
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert 'no GPU offload support' in proc.stderr


def test_worker_refuses_over_limit_completion_tokens(batch):
    host, candidate, items, config, package, _ = batch
    _library(package, ("'completion_tokens': min(max_tokens, 3)", "'completion_tokens': 99"))
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'not valid measured integers' in result.exec.stderr


def test_protocol_sha256_changes_with_sampling_and_chat(batch):
    _, _, _, config, _, _ = batch
    a = inference_adapter_from_config(config)
    b = inference_adapter_from_config({**config, 'sampling': {**config['sampling'], 'max_tokens': 8}})
    c = inference_adapter_from_config({k: v for k, v in config.items() if k != 'chat'})
    assert len({a.protocol_sha256, b.protocol_sha256, c.protocol_sha256}) == 3
