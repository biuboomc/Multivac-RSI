"""LoRA training on a fixed base, and the adapter one generation hands the next.

The unit really runs: a stand-in for LlamaFactory's CLI reads the prepared
recipe, checks the model and the parent adapter at the paths the training
bootstrap bound them to, and writes a PEFT adapter. So what is tested here is
the whole path a generation chain uses -- an adapter travels as a
digest-verified training input named in the recipe, and the output contract is
an adapter rather than a checkpoint -- on a CPU lease, with no GPU and no real
LlamaFactory.
"""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Role
from multivac_rsi.host import Host
from multivac_rsi.spec import TaskSpec, ComputeMode, dev_open_role_table, BudgetSpec, FeedbackGranularity
from multivac_rsi.training import TrainingInputError
from multivac_rsi.training_launch import parse_training_launch
from multivac_rsi.training_runtime import training_adapter_from_config

#: What the stand-in writes, and what the adapter contract then requires.
ADAPTER_CONFIG = {'peft_type': 'LORA', 'r': 8, 'lora_alpha': 16, 'target_modules': ['q_proj']}

CLI = '''import json,pathlib,sys
recipe=json.loads(pathlib.Path(sys.argv[1]).read_text())
model=pathlib.Path(recipe['model_name_or_path'])
assert (model/'model.safetensors').read_bytes()==b'base', 'the base model is bound'
assert recipe['finetuning_type']=='lora'
parent=recipe.get('adapter_name_or_path')
output=pathlib.Path(recipe['output_dir']);output.mkdir(parents=True)
config=dict(%r)
if parent is not None:
    # The bootstrap rebinds {input:...} to a real path inside the unit, so a
    # continued run can read the adapter it is continuing from.
    previous=json.loads((pathlib.Path(parent)/'adapter_config.json').read_text())
    config['r']=previous['r']
    (output/'parent_seen.json').write_text(json.dumps({'r':previous['r'],'path':parent}))
(output/'adapter_config.json').write_text(json.dumps(config))
(output/'adapter_model.safetensors').write_bytes(b'adapter-weights')
''' % (ADAPTER_CONFIG,)


def _adapter(root, *, rank=8):
    root.mkdir(parents=True)
    (root / 'adapter_config.json').write_text(json.dumps({**ADAPTER_CONFIG, 'r': rank}))
    (root / 'adapter_model.safetensors').write_bytes(b'parent-weights')
    return root


@pytest.fixture
def prepared(tmp_path):
    task = TaskSpec(task_id='lora-protocol', run_id='lora-protocol', goal='Train a LoRA adapter',
                    domain='lora-protocol', feedback=FeedbackGranularity.AGGREGATE,
                    budget=BudgetSpec(wall_s=300, gpu_s=0, llm_tokens=0),
                    compute_mode=ComputeMode.INTERACTIVE_WORKER,
                    roles=dev_open_role_table(train_gpu=0), isolation_label='dev-open')
    host = Host.create(task, LocalProcessBackend(tmp_path / 'units'), tmp_path / 'run')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (model / 'model.safetensors').write_bytes(b'base')
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'dataset_info.json').write_text(json.dumps({'train': {'file_name': 'train.json'}}))
    (data / 'train.json').write_text(json.dumps([{'instruction': 'x', 'output': 'y'}]))
    fixture = tmp_path / 'fixture'
    fixture.mkdir()
    metadata = fixture / 'llamafactory-1.0.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: llamafactory\nVersion: 1.0\n')
    (fixture / 'train.py').write_text(CLI, encoding='utf-8')
    (fixture / 'llamafactory').mkdir()
    (fixture / 'llamafactory/__init__.py').write_text('')
    (fixture / 'llamafactory/cli.py').write_text('''import pathlib,runpy,sys
assert sys.argv[1]=='train'
script=pathlib.Path(__file__).parent.parent/'train.py'
sys.argv=[str(script),sys.argv[2]]
runpy.run_path(str(script),run_name='__main__')
''')
    store = host.artifacts
    refs = {'model': store.add_path(model), 'data': store.add_path(data),
            'fixture': store.add_path(fixture),
            'self_adapter': store.add_path(_adapter(tmp_path / 'parent_adapter', rank=32))}
    adapter = training_adapter_from_config({'adapter': 'llamafactory', 'version': '1.0',
        'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        'env': {'PYTHONPATH': '{input:fixture}'}, 'required_algorithms': ['sft']})
    try:
        yield host, adapter, refs
    finally:
        host.close()


def lora_plan(host, adapter, refs, *, lineage=None):
    recipe = {'stage': 'sft', 'dataset': 'train', 'finetuning_type': 'lora'}
    if lineage is not None:
        recipe['adapter_name_or_path'] = lineage
    plan = adapter.prepare(model=refs['model'], data=refs['data'], recipe=recipe, artifacts=host.artifacts)
    extra = {'fixture': refs['fixture']}
    if lineage:
        # This is what the training service does with a configured asset: it
        # merges it into the plan's inputs after the adapter prepared the plan.
        extra['self_adapter'] = refs['self_adapter']
    return replace(plan, inputs={**plan.input_refs(), **extra})


def test_a_lora_run_produces_an_adapter_and_no_checkpoint(prepared):
    host, adapter, refs = prepared
    plan = lora_plan(host, adapter, refs)
    assert plan.metadata['output_format'] == 'peft-adapter'
    assert plan.metadata['finetuning_type'] == 'lora'
    assert plan.metadata['adapter_input'] is None
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok and result.receipt.role is Role.TRAIN
    output = Path(host.artifacts.resolve(result.candidate.artifacts[0]))
    assert sorted(path.name for path in output.iterdir()) == \
        ['adapter_config.json', 'adapter_model.safetensors']
    # And the promotion contract accepts exactly this directory.
    from multivac_rsi.self_iteration import validate_adapter
    assert validate_adapter(output)['rank'] == 8


def test_a_continued_run_reads_the_adapter_it_was_given(prepared):
    host, adapter, refs = prepared
    plan = lora_plan(host, adapter, refs, lineage='{input:self_adapter}')
    assert plan.metadata['adapter_input'] == '{input:self_adapter}'
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok
    output = Path(host.artifacts.resolve(result.candidate.artifacts[0]))
    seen = json.loads((output / 'parent_seen.json').read_text())
    assert seen['r'] == 32, 'the unit read the parent adapter, not a path it invented'
    assert seen['path'].endswith('self_adapter')
    assert json.loads((output / 'adapter_config.json').read_text())['r'] == 32


def test_an_empty_lineage_field_trains_from_the_base(prepared):
    """Generation 0 of a chain whose configuration always names the field."""
    host, adapter, refs = prepared
    plan = lora_plan(host, adapter, refs, lineage='')
    recipe = json.loads(host.artifacts.read_text(plan.inputs['recipe']))
    assert 'adapter_name_or_path' not in recipe
    assert plan.metadata['adapter_input'] is None
    adapter.validate_plan(plan, artifacts=host.artifacts)
    adapter.validate_authorized_recipe(plan, {'stage': 'sft', 'dataset': 'train',
                                              'finetuning_type': 'lora',
                                              'adapter_name_or_path': ''}, artifacts=host.artifacts)


@pytest.mark.parametrize('recipe, message', [
    ({'stage': 'sft', 'dataset': 'train', 'finetuning_type': 'qlora'}, 'finetuning_type must be'),
    ({'stage': 'sft', 'dataset': 'train', 'finetuning_type': 'full',
      'adapter_name_or_path': '{input:self_adapter}'}, 'finetuning_type must be lora'),
    ({'stage': 'sft', 'dataset': 'train', 'finetuning_type': 'lora',
      'adapter_name_or_path': '/mnt/somewhere/adapter'}, 'digest-verified training input'),
    ({'stage': 'sft', 'dataset': 'train', 'finetuning_type': 'lora',
      'adapter_name_or_path': 7}, 'bound training input'),
])
def test_an_unusable_lora_recipe_is_refused_before_a_lease(prepared, recipe, message):
    host, adapter, refs = prepared
    with pytest.raises((ValueError, TrainingInputError), match=message):
        adapter.prepare(model=refs['model'], data=refs['data'], recipe=recipe, artifacts=host.artifacts)
    assert not host.gateway._live


def test_a_recipe_naming_an_unbound_adapter_input_is_refused(prepared):
    host, adapter, refs = prepared
    plan = lora_plan(host, adapter, refs, lineage='{input:self_adapter}')
    unbound = replace(plan, inputs={name: ref for name, ref in plan.input_refs().items()
                                    if name != 'self_adapter'})
    with pytest.raises(ValueError, match='not a bound input'):
        adapter.validate_plan(unbound, artifacts=host.artifacts)


def test_a_lora_output_that_holds_full_weights_is_refused(prepared, tmp_path):
    host, adapter, refs = prepared
    plan = lora_plan(host, adapter, refs)
    output = tmp_path / 'merged'
    output.mkdir()
    (output / 'adapter_config.json').write_text(json.dumps(ADAPTER_CONFIG))
    (output / 'adapter_model.safetensors').write_bytes(b'x')
    (output / 'model-00001-of-00002.safetensors').write_bytes(b'y')
    ref = host.artifacts.add_path(output)
    from multivac_rsi.candidate import Candidate
    result = type('Result', (), {'ok': True, 'candidate': Candidate(
        id='c1', kind='weights', artifacts=(ref,), meta={}, base_ref=refs['model'].sha256)})()
    with pytest.raises(ValueError, match='also holds full weights'):
        adapter.validate_result(result, artifacts=host.artifacts, plan=plan)


# -- the configuration surface -------------------------------------------


def test_an_empty_training_asset_is_absent(tmp_path):
    """One configuration for every generation: generation 0 names no adapter."""
    base = {'adapter_config': {'adapter': 'llamafactory', 'version': '1.0',
                               'lease': {'image': 'i', 'gpu': 1, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60}},
            'model': {'path': 'model', 'sha256': 'a' * 64},
            'recipe': {'stage': 'sft', 'finetuning_type': 'lora'}}
    absent = parse_training_launch({**base, 'assets': {'self_adapter': {'path': '', 'sha256': ''}}}, tmp_path)
    assert absent['assets'] == {}
    present = parse_training_launch(
        {**base, 'assets': {'self_adapter': {'path': 'adapters/gen0', 'sha256': 'b' * 64}}}, tmp_path)
    assert present['assets']['self_adapter'] == {'path': str(tmp_path / 'adapters/gen0'),
                                                 'sha256': 'b' * 64}
    with pytest.raises(ValueError, match='requires a path and sha256'):
        parse_training_launch({**base, 'assets': {'self_adapter': {'path': 'x', 'sha256': ''}}}, tmp_path)


def test_a_released_run_keeps_its_promoted_adapter(tmp_path):
    """Storage may drop a run's payloads, but not what drives a later generation."""
    from multivac_rsi import storage
    run = tmp_path / 'runs/r1'
    (run / 'control').mkdir(parents=True)
    promoted = run / 'self_iteration/generation/adapter'
    _adapter(promoted)
    assert storage._protected(run) == [promoted]
