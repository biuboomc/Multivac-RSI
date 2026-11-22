"""Real CPU executor with an explicit MLX-LM protocol fixture; no library claims.

The shape is tests/test_sglang_batch_adapter.py's, because the adapter's shape
is that adapter's. Three things here are MLX-LM's own and have a test each:
the lease must carry no GPU, because the Linux build of mlx is ``mlx-cpu`` and
a card asked for would be held at idle for the whole run; the measurement is
the *last* ``GenerationResponse`` of the stream, because its counters are
cumulative; and the sampler arguments are checked against the release's own
``make_sampler`` signature, because ``stream_generate`` takes ``**kwargs`` and
would otherwise accept a misspelling in silence.

These stub the library, so none of them can see anything that needs mlx itself
-- what one real run showed instead is in the catalog row.
"""
import json

import pytest

from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.inference_runtime import inference_adapter_from_config
from test_configured_training import prepared  # noqa: F401  (fixture)


MLX_CORE = '''def default_device():return 'Device(cpu, 0)'
'''

MLX_LM = '''from pathlib import Path
from types import SimpleNamespace


class _Tokenizer:
    """One word becomes one token, whose id is the word's length."""

    def __init__(self,path):self.path=path

    def encode(self,text):return [len(word) for word in text.split()]

    def apply_chat_template(self,messages,add_generation_prompt=True,**kwargs):
        rendered='<user thinking=%s>%s</user>'%(kwargs.get('enable_thinking'),messages[0]['content'])
        return [len(word) for word in rendered.split()]


def load(path,trust_remote_code=False):
    model=Path(path)
    assert (model/'model.safetensors').read_bytes()==b'base'
    assert trust_remote_code is False,'the adapter pins this off'
    return SimpleNamespace(name='model'),_Tokenizer(path)


def stream_generate(model,tokenizer,prompt,max_tokens=256,sampler=None):
    """Yield the real one's shape: incremental text, cumulative counters."""
    assert isinstance(prompt,list) and all(isinstance(i,int) for i in prompt),prompt
    assert isinstance(sampler,dict) and 'temp' in sampler,sampler
    assert max_tokens==4,max_tokens
    pieces=['ids:','-'.join(str(i) for i in prompt)]
    for index,piece in enumerate(pieces,start=1):
        yield SimpleNamespace(text=piece,prompt_tokens=len(prompt),generation_tokens=index,
                              finish_reason='stop' if index==len(pieces) else None)
'''

SAMPLE_UTILS = '''def make_sampler(**kwargs):return dict(kwargs)
'''


@pytest.fixture
def batch(prepared, tmp_path):  # noqa: F811
    host, _, refs, _ = prepared
    package = tmp_path / 'mlx-fixture'
    (package / 'mlx').mkdir(parents=True)
    (package / 'mlx/__init__.py').write_text('')
    (package / 'mlx/core.py').write_text(MLX_CORE)
    (package / 'mlx_lm').mkdir()
    (package / 'mlx_lm/__init__.py').write_text(MLX_LM)
    (package / 'mlx_lm/sample_utils.py').write_text(SAMPLE_UTILS)
    info = package / 'mlx_lm-0.32.2.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: mlx-lm\nVersion: 0.32.2\n')
    config = {'adapter': 'mlx_lm', 'version': '0.32.2',
              'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 30},
              'env': {'PYTHONPATH': str(package)},
              'sampling': {'temp': 0.7, 'max_tokens': 4, 'n': 2},
              'chat': {'template_kwargs': {'enable_thinking': False}},
              'required_input_types': ['text']}
    candidate = Candidate.new(CandidateKind.WEIGHTS, [refs['model']])
    items = host.artifacts.add_text(json.dumps({'items': [{'id': 'one', 'prompt': 'hello there'},
                                                          {'id': 'two', 'prompt': 'world'}]}), 'items.json')
    return host, candidate, items, config, package


def _library(package, replacement):
    script = package / 'mlx_lm/__init__.py'
    body = script.read_text()
    assert replacement[0] in body
    script.write_text(body.replace(*replacement))


def test_batch_uses_target_identity_and_groups_samples_by_item(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert output['schema_version'] == 'multivac_rsi.mlx_lm_batch.v1'
    assert output['model_sha256'] == candidate.artifacts[0].sha256
    assert output['items_sha256'] == items.sha256 and output['protocol_sha256'] == adapter.protocol_sha256
    assert output['dependency_versions'] == {'mlx-lm': '0.32.2'}
    assert 'cpu' in output['device'], 'the run records the backend it really got'
    assert [row['id'] for row in output['predictions']] == ['one', 'two']
    # The chat template is the checkpoint's, so the prompt is one rendered user
    # message: three words for the first item and two for the second.
    assert [row['prompt_tokens'] for row in output['predictions']] == [3, 2]
    for row in output['predictions']:
        assert len(row['outputs']) == 2, 'sampling n is the adapter running the generation twice'
        assert row['outputs'][0]['text'].startswith('ids:')
        # Two yielded steps, and the count is the last response's cumulative
        # counter rather than a count of the pieces the worker collected.
        assert row['outputs'][0]['tokens'] == 2
        assert row['outputs'][0]['finish_reason'] == 'stop'
    assert result.receipt.role.value == 'infer' and result.receipt.usage.wall_s > 0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_raw_prompts_are_tokenized_as_given(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(
        {**config, 'chat': None, 'sampling': {'temp': 0.0, 'max_tokens': 4}})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    # 'hello there' is two words with no template around it.
    assert [row['prompt_tokens'] for row in output['predictions']] == [2, 1]
    assert output['predictions'][0]['outputs'][0]['text'] == 'ids:5-5'


def test_a_lease_that_asks_for_a_gpu_is_refused(batch):
    _host, _candidate, _items, config, _ = batch
    lease = {**config['lease'], 'gpu': 1}
    with pytest.raises(ValueError, match='no GPU'):
        inference_adapter_from_config({**config, 'lease': lease})


def test_a_sampler_argument_the_release_does_not_have_is_refused(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='sampler takes no temperature'):
        inference_adapter_from_config(
            {**config, 'sampling': {'temperature': 0.7, 'max_tokens': 4}})


def test_several_greedy_samples_are_refused_as_the_same_string_twice(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='temp above 0'):
        inference_adapter_from_config({**config, 'sampling': {'temp': 0.0, 'max_tokens': 4, 'n': 3}})


def test_a_missing_token_limit_is_refused(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='max_tokens'):
        inference_adapter_from_config({**config, 'sampling': {'temp': 0.7, 'n': 2}})


def test_a_prompt_the_library_counted_differently_fails_the_run(batch):
    """The alignment check: the worker sends ids and requires the library's own
    prompt_tokens to equal how many it sent."""
    host, candidate, items, config, package = batch
    _library(package, ('prompt_tokens=len(prompt)', 'prompt_tokens=len(prompt)+1'))
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'inference prompt alignment differs' in result.exec.stderr


def test_a_token_count_that_is_not_measured_fails_the_run(batch):
    host, candidate, items, config, package = batch
    _library(package, ('generation_tokens=index', "generation_tokens='two'"))
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'inference token counts are not measured' in result.exec.stderr


def test_a_device_that_is_not_the_cpu_backend_fails_the_run(batch):
    """mlx on Linux is mlx-cpu. A digest whose mlx answered anything else would
    mean the lease's resources and the library's device had come apart."""
    host, candidate, items, config, package = batch
    (package / 'mlx/core.py').write_text("def default_device():return 'Device(gpu, 0)'\n")
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'not the cpu backend' in result.exec.stderr


def test_a_dependency_version_that_moved_fails_the_run(batch):
    host, candidate, items, config, package = batch
    info = package / 'mlx_lm-0.32.2.dist-info/METADATA'
    info.write_text('Metadata-Version: 2.1\nName: mlx-lm\nVersion: 0.32.3\n')
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'inference dependency version differs' in result.exec.stderr


def test_an_unknown_configuration_field_is_refused(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='unknown MLX-LM inference configuration fields'):
        inference_adapter_from_config({**config, 'engine_args': {'dtype': 'bfloat16'}})
