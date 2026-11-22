"""ms-swift training protocol on real CPU leases; no actual ms-swift training.

The fixture is ms-swift's own command line as far as this adapter depends on
it: ``swift sft <config.json>`` reached through ``python -m swift.cli.main``,
reading the recipe out of a JSON file whose keys the real dispatcher would
expand into ``--key value``. What it then writes is the layout the library lock
read back on an H200 -- ``<output_dir>/checkpoint-<step>`` holding a PEFT
adapter, beside ms-swift's own ``args.json``.
"""
from dataclasses import replace
import json

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Role
from multivac_rsi.host import Host
from multivac_rsi.spec import (BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec,
                          dev_open_role_table)
from multivac_rsi.training import TrainingInputError, TrainingRecipePolicy, prepare_training_request
from multivac_rsi.training_runtime import training_adapter_from_config


CLI = '''import json,pathlib,sys
assert sys.argv[1]=='sft',sys.argv
config=pathlib.Path(sys.argv[2])
assert config.suffix=='.json','the recipe reaches swift as a .json positional argument'
recipe=json.loads(config.read_text())
assert recipe['add_version'] is False,'a versioned output directory would move the checkpoint'
assert (pathlib.Path(recipe['model'])/'model.safetensors').read_bytes()==b'base'
dataset=pathlib.Path(recipe['dataset'])
assert dataset.suffix=='.jsonl','ms-swift reads a local dataset by its extension'
assert json.loads(dataset.read_text().splitlines()[0])['messages']
output=pathlib.Path(recipe['output_dir']);output.mkdir(parents=True,exist_ok=True)
(output/'args.json').write_text(json.dumps({'tuner_type':recipe['tuner_type']}))
saved=output/'checkpoint-6';saved.mkdir()
if recipe['tuner_type']=='full':
    (saved/'config.json').write_text('{}')
    (saved/'model.safetensors').write_bytes(b'protocol-produced-weights')
else:
    (saved/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','r':recipe['lora_rank']}))
    (saved/'adapter_model.safetensors').write_bytes(b'protocol-produced-adapter')
'''

RECIPE = {'model_type': 'qwen3', 'template': 'qwen3', 'tuner_type': 'lora', 'tuner_backend': 'peft',
          'lora_rank': 8, 'target_modules': ['q_proj', 'v_proj'], 'max_steps': 6,
          'torch_dtype': 'bfloat16', 'report_to': 'none'}


@pytest.fixture
def prepared(tmp_path):
    task = TaskSpec(task_id='ms-swift-protocol', run_id='ms-swift-protocol',
                    goal='Validate an ms-swift training request', domain='training-protocol',
                    feedback=FeedbackGranularity.AGGREGATE,
                    budget=BudgetSpec(wall_s=300, gpu_s=0, llm_tokens=0),
                    compute_mode=ComputeMode.INTERACTIVE_WORKER,
                    roles=dev_open_role_table(train_gpu=0), isolation_label='dev-open')
    host = Host.create(task, LocalProcessBackend(tmp_path / 'units'), tmp_path / 'run')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (model / 'model.safetensors').write_bytes(b'base')
    rows = [{'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}]
    dataset = tmp_path / 'train.jsonl'
    dataset.write_text(''.join(json.dumps(row) + '\n' for row in rows * 4), encoding='utf-8')
    fixture = tmp_path / 'fixture'
    (fixture / 'swift/cli').mkdir(parents=True)
    (fixture / 'swift/__init__.py').write_text('')
    (fixture / 'swift/cli/__init__.py').write_text('')
    (fixture / 'swift/cli/main.py').write_text(CLI, encoding='utf-8')
    metadata = fixture / 'ms_swift-4.6.0.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: ms-swift\nVersion: 4.6.0\n')
    store = host.artifacts
    refs = {'model': store.add_path(model), 'data': store.add_path(dataset),
            'fixture': store.add_path(fixture)}
    adapter = training_adapter_from_config({'adapter': 'ms_swift', 'version': '4.6.0',
        'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        'env': {'PYTHONPATH': '{input:fixture}'}, 'required_algorithms': ['sft']})
    try:
        yield host, adapter, refs, fixture
    finally:
        host.close()


def plan_for(host, adapter, refs, recipe=None):
    plan = adapter.prepare(model=refs['model'], data=refs['data'], recipe=recipe or RECIPE,
                           artifacts=host.artifacts)
    return replace(plan, inputs={**plan.input_refs(), 'fixture': refs['fixture']})


def test_frozen_plan_runs_the_swift_cli_and_collects_a_tuner_checkpoint(prepared):
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    # The prelude runs the CLI and then takes ms-swift's last-checkpoint
    # symlink out of the output, which a unit cannot hand back.
    assert plan.command[1] == '-c' and plan.command[3:] == ('{output}', '{config:recipe}')
    assert "'-m','swift.cli.main','sft',recipe" in plan.command[2]
    assert plan.input_path('data').endswith('/dataset.jsonl')
    assert plan.metadata['output_format'] == 'peft-adapter'
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok
    assert result.candidate.meta['training_plan_sha256'] == plan.sha256
    assert result.candidate.base_ref == refs['model'].sha256
    produced = host.artifacts.resolve(result.candidate.artifacts[0])
    assert json.loads((produced / 'args.json').read_text())['tuner_type'] == 'lora'
    saved = produced / 'checkpoint-6'
    assert json.loads((saved / 'adapter_config.json').read_text())['r'] == 8
    assert (saved / 'adapter_model.safetensors').read_bytes() == b'protocol-produced-adapter'
    assert result.receipt.role is Role.TRAIN and result.receipt.usage.wall_s > 0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_a_full_fine_tune_declares_and_produces_the_other_output_shape(prepared):
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs, {**RECIPE, 'tuner_type': 'full'})
    assert plan.metadata['output_format'] == 'hf-full-model'
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok
    saved = host.artifacts.resolve(result.candidate.artifacts[0]) / 'checkpoint-6'
    assert (saved / 'model.safetensors').read_bytes() == b'protocol-produced-weights'


def test_the_recipe_the_adapter_binds_is_the_one_swift_reads(prepared):
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    body = json.loads(host.artifacts.read_text(plan.inputs['recipe']))
    assert {key: body[key] for key in ('model', 'dataset', 'output_dir', 'add_version')} == {
        'model': '{input:model}', 'dataset': '{input:data}', 'output_dir': '{output}',
        'add_version': False}
    adapter.validate_plan(plan, artifacts=host.artifacts)
    adapter.validate_authorized_recipe(plan, RECIPE, artifacts=host.artifacts)
    with pytest.raises(ValueError, match='authorized changes'):
        adapter.validate_authorized_recipe(plan, {**RECIPE, 'max_steps': 99}, artifacts=host.artifacts)


@pytest.mark.parametrize('field', ['model', 'dataset', 'output_dir', 'add_version'])
def test_a_recipe_cannot_rebind_what_the_adapter_binds(prepared, field):
    host, adapter, refs, _ = prepared
    with pytest.raises(TrainingInputError, match='bound by the adapter'):
        adapter.prepare(model=refs['model'], data=refs['data'], recipe={**RECIPE, field: 'other'},
                        artifacts=host.artifacts)
    assert not host.gateway._live


def test_a_dataset_directory_is_refused_before_allocation(prepared):
    """ms-swift would hand a directory to datasets.load_dataset and rename the
    dataset_infos.json inside it, which the executor's own post-run identity
    check would then fail."""
    host, adapter, refs, _ = prepared
    with pytest.raises(TrainingInputError, match='not a directory'):
        adapter.prepare(model=refs['model'], data=refs['model'], recipe=RECIPE, artifacts=host.artifacts)
    assert not host.gateway._live


@pytest.mark.parametrize('rows', [[{'nothing': 1}], [{'query': 'a'}], [{'instruction': 'a'}]])
def test_rows_ms_swift_cannot_preprocess_are_refused_before_allocation(prepared, tmp_path, rows):
    host, adapter, refs, _ = prepared
    path = tmp_path / 'unusable.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    with pytest.raises(TrainingInputError, match='none of the three shapes'):
        adapter.prepare(model=refs['model'], data=host.artifacts.add_path(path), recipe=RECIPE,
                        artifacts=host.artifacts)
    assert not host.gateway._live


@pytest.mark.parametrize('rows', [[{'instruction': 'a', 'input': 'b', 'output': 'c'}],
                                  [{'problem': 'a', 'solution': 'b'}],
                                  [{'conversations': [{'from': 'human', 'value': 'a'}]}]])
def test_every_shape_ms_swift_dispatches_on_is_accepted(prepared, tmp_path, rows):
    host, adapter, refs, _ = prepared
    path = tmp_path / ('usable-%d.jsonl' % len(rows[0]))
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    plan = adapter.prepare(model=refs['model'], data=host.artifacts.add_path(path), recipe=RECIPE,
                           artifacts=host.artifacts)
    assert plan.inputs['data'].sha256 and not plan.inputs['data'].is_dir


def test_a_dataset_that_is_not_json_lines_is_refused(prepared, tmp_path):
    host, adapter, refs, _ = prepared
    path = tmp_path / 'prose.jsonl'
    path.write_text('this is not a json object\n', encoding='utf-8')
    with pytest.raises(TrainingInputError, match='JSON Lines'):
        adapter.prepare(model=refs['model'], data=host.artifacts.add_path(path), recipe=RECIPE,
                        artifacts=host.artifacts)


def test_recipe_changes_arrive_through_the_startup_policy(prepared):
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=('/max_steps',))
    plan = prepare_training_request(adapter, policy=policy, changes={'/max_steps': 12},
                                    model=refs['model'], data=refs['data'], artifacts=host.artifacts)
    assert json.loads(host.artifacts.read_text(plan.inputs['recipe']))['max_steps'] == 12
    with pytest.raises(PermissionError):
        prepare_training_request(adapter, policy=policy, changes={'/tuner_type': 'full'},
                                 model=refs['model'], data=refs['data'], artifacts=host.artifacts)


def test_an_output_without_the_checkpoint_swift_writes_is_refused(prepared):
    host, adapter, refs, fixture = prepared
    script = fixture / 'swift/cli/main.py'
    script.write_text(script.read_text().replace("saved=output/'checkpoint-6';saved.mkdir()",
                                                 "saved=output/'latest';saved.mkdir()"), encoding='utf-8')
    refs = {**refs, 'fixture': host.artifacts.add_path(fixture)}
    plan = plan_for(host, adapter, refs)
    with pytest.raises(ValueError, match='checkpoint-<step>'):
        adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_a_checkpoint_whose_shape_contradicts_the_tuner_is_refused(prepared):
    host, adapter, refs, fixture = prepared
    script = fixture / 'swift/cli/main.py'
    script.write_text(script.read_text().replace("{'tuner_type':recipe['tuner_type']}",
                                                 "{'tuner_type':'full'}"), encoding='utf-8')
    refs = {**refs, 'fixture': host.artifacts.add_path(fixture)}
    plan = plan_for(host, adapter, refs)
    with pytest.raises(ValueError, match='not a model checkpoint'):
        adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
