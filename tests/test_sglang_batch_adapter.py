"""Real CPU executor with an explicit SGLang protocol fixture; no library claims.

The shape is tests/test_vllm_batch_adapter.py's, because the adapter's shape is
that adapter's. What is specific here is the alignment check: SGLang returns no
prompt text, so the worker tokenizes and requires the engine's own
``meta_info['prompt_tokens']`` to equal the length it sent, and two of these
tests are about that promise rather than about generation.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.inference_runtime import inference_adapter_from_config
from test_configured_training import prepared  # noqa: F401  (fixture)


ENGINE = '''from pathlib import Path


class Engine:
    """Enough of sglang.Engine for the protocol: it is handed token ids and
    answers with the dicts the real one answers with."""

    def __init__(self,model_path,**kwargs):
        self.model=Path(model_path)
        assert (self.model/'model.safetensors').read_bytes()==b'base'
        assert set(kwargs)=={'dtype','tp_size'},kwargs
        self.down=False

    def generate(self,input_ids=None,sampling_params=None):
        # n never reaches the engine: the adapter expands the batch itself.
        assert sampling_params=={'temperature':0,'max_new_tokens':4},sampling_params
        assert all(isinstance(ids,list) and all(isinstance(i,int) for i in ids) for ids in input_ids)
        return [{'text':'ids:'+'-'.join(str(i) for i in ids),
                 'meta_info':{'prompt_tokens':len(ids),'completion_tokens':len(ids)+1}}
                for ids in input_ids]

    def shutdown(self):self.down=True
'''

TOKENIZER = '''class _Tokenizer:
    """One word becomes one token, whose id is the word's length."""

    def __init__(self,path):self.path=path

    def __call__(self,text,add_special_tokens=False):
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
    package = tmp_path / 'sglang-fixture'
    (package / 'sglang').mkdir(parents=True)
    (package / 'sglang/__init__.py').write_text(ENGINE)
    (package / 'transformers').mkdir()
    (package / 'transformers/__init__.py').write_text(TOKENIZER)
    info = package / 'sglang-0.5.6.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: sglang\nVersion: 0.5.6\n')
    config = {'adapter': 'sglang', 'version': '0.5.6',
              'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 30},
              'env': {'PYTHONPATH': str(package)},
              'engine_args': {'dtype': 'bfloat16', 'tp_size': 1},
              'sampling': {'temperature': 0, 'max_new_tokens': 4, 'n': 2},
              'chat': {'template_kwargs': {'enable_thinking': False}},
              'required_input_types': ['text']}
    candidate = Candidate.new(CandidateKind.WEIGHTS, [refs['model']])
    items = host.artifacts.add_text(json.dumps({'items': [{'id': 'one', 'prompt': 'hello there'},
                                                           {'id': 'two', 'prompt': 'world'}]}), 'items.json')
    return host, candidate, items, config, package


def _engine(package, replacement):
    script = package / 'sglang/__init__.py'
    body = script.read_text()
    assert replacement[0] in body
    script.write_text(body.replace(*replacement))


def test_batch_uses_target_identity_and_groups_samples_by_item(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert output['schema_version'] == 'multivac_rsi.sglang_batch.v1'
    assert output['model_sha256'] == candidate.artifacts[0].sha256
    assert output['items_sha256'] == items.sha256 and output['protocol_sha256'] == adapter.protocol_sha256
    assert [row['id'] for row in output['predictions']] == ['one', 'two']
    # The chat template is the checkpoint's, so the prompt is one rendered user
    # message: three words for the first item and two for the second.
    assert [row['prompt_tokens'] for row in output['predictions']] == [3, 2]
    for row in output['predictions']:
        assert len(row['outputs']) == 2, 'sampling n is the adapter expanding the batch'
        assert len({value['text'] for value in row['outputs']}) == 1, 'both samples came from one item'
        assert row['outputs'][0]['text'].startswith('ids:')
        assert row['outputs'][0]['tokens'] == row['prompt_tokens'] + 1
    assert result.receipt.role.value == 'infer' and result.receipt.usage.wall_s > 0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_raw_prompts_are_tokenized_as_given(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'chat': None, 'sampling': {'temperature': 0, 'max_new_tokens': 4}})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    # 'hello there' is two words with no template around it; 'world' is one.
    assert [row['prompt_tokens'] for row in output['predictions']] == [2, 1]
    assert all(len(row['outputs']) == 1 for row in output['predictions'])


@pytest.mark.parametrize('change', [{'engine_args': {'model_path': 'other'}},
                                    {'engine_args': {'tokenizer_path': 'other'}},
                                    {'engine_args': {'skip_tokenizer_init': True}},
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
    adapter = inference_adapter_from_config({**config, 'version': '0.5.5'})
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


def test_a_prompt_the_engine_did_not_receive_cannot_be_reported(batch):
    """The whole reason the worker tokenizes: there is no echoed prompt, so the
    engine's own prompt token count is the only thing that can disagree."""
    host, candidate, items, config, package = batch
    _engine(package, ("'prompt_tokens':len(ids)", "'prompt_tokens':len(ids)+1"))
    result = inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                       artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal


def test_a_short_batch_cannot_be_assigned_to_the_original_ids(batch):
    host, candidate, items, config, package = batch
    _engine(package, ('for ids in input_ids]', 'for ids in input_ids[:-1]]'))
    result = inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                       artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal


def test_unmeasured_token_counts_are_refused(batch):
    host, candidate, items, config, package = batch
    _engine(package, ("'completion_tokens':len(ids)+1", "'completion_tokens':'many'"))
    result = inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                       artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal


def test_model_mutation_during_generation_cannot_publish_outputs(batch):
    host, candidate, items, config, package = batch
    _engine(package, ('        return [{', "        (self.model/'model.safetensors').write_bytes(b'mutated')\n        return [{"))
    result = inference_adapter_from_config(config).run(candidate, items, service=host.agent_context().infer,
                                                       artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal
    assert host.artifacts.resolve(candidate.artifacts[0]).joinpath('model.safetensors').read_bytes() == b'base'


def test_a_retained_prediction_file_is_validated_not_trusted(batch, tmp_path):
    """project_artifact also reads results nobody watched being produced, so
    validate_result has to hold on its own."""
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(config)
    retained = tmp_path / 'retained'
    retained.mkdir()

    def publish(predictions):
        (retained / 'predictions.json').write_text(json.dumps({
            'schema_version': 'multivac_rsi.sglang_batch.v1',
            'model_sha256': candidate.artifacts[0].sha256, 'items_sha256': items.sha256,
            'protocol_sha256': adapter.protocol_sha256, 'dependency_versions': {'sglang': '0.5.6'},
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
