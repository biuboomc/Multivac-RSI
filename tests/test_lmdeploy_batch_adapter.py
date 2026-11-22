"""Real CPU executor with an explicit LMDeploy protocol fixture; no library claims.

Two of LMDeploy's own properties are what these tests are about. The fixture
asserts ``do_preprocess=False``, because the adapter renders the checkpoint's
own chat template rather than letting LMDeploy pick a template class by
matching the model path, and it asserts that no ``n`` reaches
``GenerationConfig``, whose own documentation says only 1 is supported.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.inference_runtime import inference_adapter_from_config
from test_configured_training import prepared  # noqa: F401  (fixture)


LMDEPLOY = '''from pathlib import Path


class TurbomindEngineConfig:
    def __init__(self,**kwargs):
        assert set(kwargs)=={'dtype','tp','cache_max_entry_count'},kwargs
        self.kwargs=kwargs


class PytorchEngineConfig(TurbomindEngineConfig):
    pass


class GenerationConfig:
    def __init__(self,**kwargs):
        # n never reaches LMDeploy: its own GenerationConfig supports only 1.
        assert 'n' not in kwargs,kwargs
        self.kwargs=kwargs


class _Response:
    def __init__(self,text,input_token_len,generate_token_len):
        self.text=text
        self.input_token_len=input_token_len
        self.generate_token_len=generate_token_len
        self.finish_reason='stop'


class _Pipeline:
    def __init__(self,model_path,backend_config=None,log_level='WARNING',**kwargs):
        self.model=Path(model_path)
        assert (self.model/'model.safetensors').read_bytes()==b'base'
        assert isinstance(backend_config,TurbomindEngineConfig),backend_config
        self.backend=type(backend_config).__name__
        self.closed=False

    def __call__(self,prompts,gen_config=None,do_preprocess=True,**kwargs):
        # The adapter renders the template itself, so it has to say so.
        assert do_preprocess is False,'the adapter must not ask LMDeploy to preprocess'
        assert isinstance(gen_config,GenerationConfig),gen_config
        assert all(isinstance(text,str) for text in prompts)
        return [_Response('%s:%d'%(self.backend,len(text.split())),
                          len(text.split()),len(text.split())+1) for text in prompts]

    def close(self):self.closed=True


def pipeline(model_path,**kwargs):return _Pipeline(model_path,**kwargs)
'''

TOKENIZER = '''class _Tokenizer:
    """One word becomes one token, whose id is the word's length."""

    def __init__(self,path):self.path=path

    def __call__(self,text,add_special_tokens=True):
        return {'input_ids':[len(word) for word in text.split()]}

    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True,**kwargs):
        rendered='<user thinking=%s>%s</user>'%(kwargs.get('enable_thinking'),messages[0]['content'])
        return [len(word) for word in rendered.split()] if tokenize else rendered


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):return _Tokenizer(path)
'''


@pytest.fixture
def batch(prepared, tmp_path):  # noqa: F811
    host, _, refs, _ = prepared
    package = tmp_path / 'lmdeploy-fixture'
    (package / 'lmdeploy').mkdir(parents=True)
    (package / 'lmdeploy/__init__.py').write_text(LMDEPLOY)
    (package / 'transformers').mkdir()
    (package / 'transformers/__init__.py').write_text(TOKENIZER)
    info = package / 'lmdeploy-0.18.0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: lmdeploy\nVersion: 0.18.0\n')
    config = {'adapter': 'lmdeploy', 'version': '0.18.0',
              'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 30},
              'env': {'PYTHONPATH': str(package)},
              'engine_args': {'dtype': 'bfloat16', 'tp': 1, 'cache_max_entry_count': 0.6},
              'sampling': {'do_sample': False, 'max_new_tokens': 4, 'n': 2},
              'chat': {'template_kwargs': {'enable_thinking': False}},
              'required_input_types': ['text']}
    candidate = Candidate.new(CandidateKind.WEIGHTS, [refs['model']])
    items = host.artifacts.add_text(json.dumps({'items': [{'id': 'one', 'prompt': 'hello there'},
                                                           {'id': 'two', 'prompt': 'world'}]}), 'items.json')
    return host, candidate, items, config, package


def _engine(package, replacement):
    script = package / 'lmdeploy/__init__.py'
    body = script.read_text()
    assert replacement[0] in body
    script.write_text(body.replace(*replacement))


def test_batch_uses_target_identity_and_groups_samples_by_item(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert output['schema_version'] == 'multivac_rsi.lmdeploy_batch.v1'
    assert output['model_sha256'] == candidate.artifacts[0].sha256
    assert output['items_sha256'] == items.sha256 and output['protocol_sha256'] == adapter.protocol_sha256
    assert [row['id'] for row in output['predictions']] == ['one', 'two']
    assert [row['prompt_tokens'] for row in output['predictions']] == [3, 2]
    for row in output['predictions']:
        assert len(row['outputs']) == 2, 'sampling n is the adapter expanding the batch'
        assert row['outputs'][0]['text'].startswith('TurbomindEngineConfig:')
        assert row['outputs'][0]['tokens'] == row['prompt_tokens'] + 1
    assert result.receipt.role.value == 'infer' and result.receipt.usage.wall_s > 0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_the_backend_selects_its_own_engine_config(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'backend': 'pytorch'})
    assert adapter.capabilities().input_contract['engine'] == 'pytorch'
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert output['predictions'][0]['outputs'][0]['text'].startswith('PytorchEngineConfig:')


def test_raw_prompts_are_handed_over_as_given(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'chat': None,
                                             'sampling': {'do_sample': False, 'max_new_tokens': 4}})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert [row['prompt_tokens'] for row in output['predictions']] == [2, 1]
    assert all(len(row['outputs']) == 1 for row in output['predictions'])


@pytest.mark.parametrize('change', [{'engine_args': {'model_name': 'other'}},
                                    {'engine_args': {'chat_template_config': 1}},
                                    {'backend': 'tensorrt'},
                                    {'sampling': {'n': 0}},
                                    {'chat': {'system': 'x'}},
                                    {'required_input_types': ['video']}])
def test_invalid_configuration_or_input_type_refused(batch, change):
    host, _, _, config, _ = batch
    with pytest.raises(ValueError):
        inference_adapter_from_config({**config, **change})
    assert not host.gateway._live


def test_dependency_mismatch_fails_and_releases_without_outputs(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'version': '0.17.0'})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok and result.exec.exit_code != 0
    assert result.receipt.final_state.terminal
    with pytest.raises(ValueError, match='no public output'):
        adapter.project_outputs(result, artifacts=host.artifacts)


def test_duplicate_input_ids_are_refused_before_allocation(batch):
    host, candidate, _, config, _ = batch
    items = host.artifacts.add_text(json.dumps({'items': [{'id': 'same', 'prompt': 'x'},
                                                           {'id': 'same', 'prompt': 'y'}]}), 'bad.json')
    with pytest.raises(ValueError, match='distinct IDs'):
        inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                  artifacts=host.artifacts)
    assert not host.gateway._live


def test_a_template_lmdeploy_wrapped_around_the_text_is_caught(batch):
    """input_token_len is the only thing that can disagree, and a prompt the
    engine lengthened on its own is exactly what it catches."""
    host, candidate, items, config, package = batch
    _engine(package, ('len(text.split()),len(text.split())+1', 'len(text.split())+2,len(text.split())+1'))
    result = inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                       artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal


def test_a_short_batch_cannot_be_assigned_to_the_original_ids(batch):
    host, candidate, items, config, package = batch
    _engine(package, ('for text in prompts]', 'for text in prompts[:-1]]'))
    result = inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                       artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal


def test_model_mutation_during_generation_cannot_publish_outputs(batch):
    host, candidate, items, config, package = batch
    _engine(package, ('        return [_Response(', "        (self.model/'model.safetensors').write_bytes(b'mutated')\n        return [_Response("))
    result = inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                       artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal
    assert host.artifacts.resolve(candidate.artifacts[0]).joinpath('model.safetensors').read_bytes() == b'base'


def test_a_retained_prediction_file_is_validated_not_trusted(batch, tmp_path):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(config)
    retained = tmp_path / 'retained'
    retained.mkdir()

    def publish(predictions):
        (retained / 'predictions.json').write_text(json.dumps({
            'schema_version': 'multivac_rsi.lmdeploy_batch.v1',
            'model_sha256': candidate.artifacts[0].sha256, 'items_sha256': items.sha256,
            'protocol_sha256': adapter.protocol_sha256, 'dependency_versions': {'lmdeploy': '0.18.0'},
            'predictions': predictions}), encoding='utf-8')
        return SimpleNamespace(ok=True, outputs=host.artifacts.add_path(retained))

    good = [{'id': name, 'prompt_tokens': 3, 'outputs': [{'text': 'a', 'tokens': 1}] * 2}
            for name in ('one', 'two')]
    adapter.validate_result(publish(good), candidate, items, artifacts=host.artifacts)
    for broken, why in (([good[0]], 'sample alignment'),
                        ([{**row, 'outputs': row['outputs'][:1]} for row in good], 'token counts'),
                        ([{**row, 'outputs': [{'text': True, 'tokens': 1}] * 2} for row in good], 'output text'),
                        ([{**row, 'prompt_tokens': 0} for row in good], 'token counts')):
        with pytest.raises(ValueError, match=why):
            adapter.validate_result(publish(broken), candidate, items, artifacts=host.artifacts)
