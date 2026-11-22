"""Real CPU executor with explicit vLLM protocol fixture; no model/library claims."""
import json
from pathlib import Path
import pytest

from multivac_rsi.candidate import Candidate,CandidateKind
from multivac_rsi.inference_runtime import inference_adapter_from_config
from test_configured_training import prepared


@pytest.fixture
def batch(prepared,tmp_path):
    host,_,refs,_=prepared
    package=tmp_path/'vllm-fixture';(package/'vllm').mkdir(parents=True)
    (package/'vllm/__init__.py').write_text('''from types import SimpleNamespace
from pathlib import Path
class SamplingParams:
    def __init__(self,**kwargs):self.kwargs=kwargs
class LLM:
    def __init__(self,model,**kwargs):
        self.model=Path(model)
        assert (self.model/'model.safetensors').read_bytes()==b'base'
    def chat(self,conversations,sampling,use_tqdm=False,chat_template_kwargs=None):
        rendered=['<user thinking=%s>%s</user>'%(chat_template_kwargs['enable_thinking'],c[0]['content']) for c in conversations]
        return self.generate(rendered,sampling)
    def generate(self,prompts,sampling,use_tqdm=False):
        return [SimpleNamespace(prompt=value,prompt_token_ids=[1,2],outputs=[SimpleNamespace(text=value.upper(),token_ids=[3])
            for _ in range(sampling.kwargs.get('n',1))]) for value in prompts]
''')
    info=package/'vllm-1.0.dist-info';info.mkdir()
    (info/'METADATA').write_text('Metadata-Version: 2.1\nName: vllm\nVersion: 1.0\n')
    config={'adapter':'vllm_batch','version':'1.0','lease':{'image':'cpu-label','gpu':0,'cpu':1,'mem_gb':1,'timeout_s':30},
            'env':{'PYTHONPATH':str(package)},'sampling':{'temperature':0,'n':2},'required_input_types':['text']}
    candidate=Candidate.new(CandidateKind.WEIGHTS,[refs['model']])
    items=host.artifacts.add_text(json.dumps({'items':[{'id':'one','prompt':'hello'},{'id':'two','prompt':'world'}]}),'items.json')
    return host,candidate,items,config,package


def test_batch_uses_target_identity_and_collects_aligned_outputs(batch):
    host,candidate,items,config,_=batch
    adapter=inference_adapter_from_config(config)
    result=adapter.run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert result.ok
    output=json.loads((host.artifacts.resolve(result.outputs)/'predictions.json').read_text())
    assert output['model_sha256']==candidate.artifacts[0].sha256
    assert output['items_sha256']==items.sha256 and output['protocol_sha256']==adapter.protocol_sha256
    assert [row['id'] for row in output['predictions']]==['one','two']
    assert output['predictions'][0]['outputs']==[{'text':'HELLO','tokens':1}]*2
    assert result.receipt.role.value=='infer' and result.receipt.usage.wall_s>0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())
    assert host.agent_driver is None


@pytest.mark.parametrize('change',[{'engine_args':{'model':'other'}},{'engine_args':{'tokenizer':'other'}},
    {'sampling':{'n':True}},{'sampling':{'temperature':float('nan')}},{'required_input_types':['video']}])
def test_invalid_configuration_or_input_type_refused(batch,change):
    host,_,_,config,_=batch
    with pytest.raises(ValueError):inference_adapter_from_config({**config,**change})
    assert not host.gateway._live


def test_dependency_mismatch_fails_and_releases_without_outputs(batch):
    host,candidate,items,config,_=batch
    adapter=inference_adapter_from_config({**config,'version':'2.0'})
    result=adapter.run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert not result.ok and result.exec.exit_code!=0
    assert result.receipt.final_state.terminal


def test_duplicate_input_ids_are_refused_before_allocation(batch):
    host,candidate,_,config,_=batch
    items=host.artifacts.add_text(json.dumps({'items':[{'id':'same','prompt':'x'},{'id':'same','prompt':'y'}]}),'bad.json')
    with pytest.raises(ValueError,match='distinct IDs'):
        inference_adapter_from_config(config).run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert not host.gateway._live


@pytest.mark.parametrize('payload',[[{'text':'public probe'}],
    {'items':[{'id':'one','prompt':'public probe'}],'unknown':'field'}])
def test_undeclared_items_format_never_allocates(batch,payload):
    host,candidate,_,config,_=batch
    items=host.artifacts.add_text(json.dumps(payload),'invalid-format.json')
    with pytest.raises(ValueError):
        inference_adapter_from_config(config).run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert not host.gateway._live


def test_plugin_input_contract_detaches_from_caller():
    from multivac_rsi.inference import InferenceCapabilities
    contract={'format':'json','schema':{'required':['items']}}
    caps=InferenceCapabilities('custom',frozenset({'custom'}),input_contract=contract)
    contract['schema']['required'].append('secret')
    assert list(caps.input_contract['schema']['required'])==['items']
    with pytest.raises(TypeError):caps.input_contract['schema']['type']='object'


def test_model_mutation_during_generation_cannot_publish_outputs(batch):
    host,candidate,items,config,package=batch
    script=package/'vllm/__init__.py'
    script.write_text(script.read_text().replace('return [SimpleNamespace',
        "(self.model/'model.safetensors').write_bytes(b'mutated')\n        return [SimpleNamespace"))
    result=inference_adapter_from_config(config).run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal
    assert host.artifacts.resolve(candidate.artifacts[0]).joinpath('model.safetensors').read_bytes()==b'base'


def test_reordered_prompts_cannot_be_assigned_to_original_ids(batch):
    host,candidate,items,config,package=batch
    script=package/'vllm/__init__.py';script.write_text(script.read_text().replace('for value in prompts]','for value in reversed(prompts)]'))
    result=inference_adapter_from_config(config).run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert not result.ok and result.receipt.final_state.terminal


def test_invalid_generated_text_is_refused_after_resource_release(batch):
    host,candidate,items,config,package=batch
    script=package/'vllm/__init__.py';script.write_text(script.read_text().replace('text=value.upper()','text=True'))
    with pytest.raises(ValueError,match='output text'):
        inference_adapter_from_config(config).run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_chat_mode_renders_each_prompt_as_one_user_message(batch):
    host,candidate,items,config,_=batch
    raw=inference_adapter_from_config(config)
    adapter=inference_adapter_from_config({**config,'chat':{'template_kwargs':{'enable_thinking':False}}})
    assert adapter.protocol_sha256!=raw.protocol_sha256
    assert 'chat template' in adapter.capabilities().input_contract['constraints'][1]
    assert 'no chat template' in raw.capabilities().input_contract['constraints'][1]
    result=adapter.run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert result.ok
    output=json.loads((host.artifacts.resolve(result.outputs)/'predictions.json').read_text())
    assert output['predictions'][0]['outputs'][0]['text']=='<USER THINKING=FALSE>HELLO</USER>'
    with pytest.raises(ValueError,match='template_kwargs'):
        inference_adapter_from_config({**config,'chat':{'template':'x'}})


def test_same_directory_triton_cache_manager_is_installed_before_vllm_loads(batch):
    host,candidate,items,config,package=batch
    stub=package/'vllm/__init__.py'
    # The engine reports what it found: the configured manager and its importable module.
    stub.write_text(stub.read_text().replace('text=value.upper()',
        "text=__import__('os').environ['TRITON_CACHE_MANAGER']+':'+str(__import__('importlib.util').util.find_spec('triton_same_directory') is not None)"))
    adapter=inference_adapter_from_config({**config,'triton_cache_manager':'same_directory'})
    assert adapter.protocol_sha256!=inference_adapter_from_config(config).protocol_sha256
    result=adapter.run(candidate,items,service=host.agent_context().infer,artifacts=host.artifacts)
    assert result.ok
    output=json.loads((host.artifacts.resolve(result.outputs)/'predictions.json').read_text())
    assert output['predictions'][0]['outputs'][0]['text']=='triton_same_directory:SameDirectoryFileCacheManager:True'
    with pytest.raises(ValueError,match='triton_cache_manager'):
        inference_adapter_from_config({**config,'triton_cache_manager':'tmpfs'})
