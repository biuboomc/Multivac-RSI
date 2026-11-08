"""TRL training protocol on real CPU leases; no actual TRL training.

The fixture is TRL's own entry point as far as this adapter depends on it:
``trl.cli.main(['sft','--config',<file>])``, reading the recipe out of a file
whose keys the real ``TrlParser`` would spread across ``ScriptArguments``,
``SFTConfig``, ``ModelConfig`` and ``DatasetMixtureConfig``. What it then
writes is the layout ``trl.scripts.sft.main`` really produces --
``trainer.save_model(output_dir)`` puts the model at the root of the output,
not in a ``checkpoint-<step>`` directory.
"""
from dataclasses import replace
import json

import pytest

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import Role
from rsiplat.host import Host
from rsiplat.spec import (BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec,
                          dev_open_role_table)
from rsiplat.training import TrainingInputError, TrainingRecipePolicy, prepare_training_request
from rsiplat.training_runtime import training_adapter_from_config


CLI = '''import json,pathlib,sys


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    assert argv[0]=='sft',argv
    assert argv[1]=='--config',argv
    config=pathlib.Path(argv[2])
    # JSON is a subset of YAML, which is why the platform's json_inputs
    # document reaches TrlParser's yaml.safe_load at all.
    recipe=json.loads(config.read_text())
    assert recipe['push_to_hub'] is False,'a unit has no hub credentials'
    assert 'datasets' not in recipe,'the mixture field would make TRL ignore the bound dataset'
    assert 'env' not in recipe,"TrlParser would export the recipe's env keys"
    assert (pathlib.Path(recipe['model_name_or_path'])/'model.safetensors').read_bytes()==b'base'
    dataset=pathlib.Path(recipe['dataset_name'])
    assert dataset.is_dir(),'datasets.load_dataset refuses a path to a single data file'
    rows=sorted(dataset.glob('*.jsonl'))
    assert rows,'the data directory has to hold the data files'
    assert json.loads(rows[0].read_text().splitlines()[0])['messages']
    output=pathlib.Path(recipe['output_dir']);output.mkdir(parents=True,exist_ok=True)
    if recipe.get('use_peft'):
        (output/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','r':recipe['lora_r']}))
        (output/'adapter_model.safetensors').write_bytes(b'protocol-produced-adapter')
    else:
        (output/'config.json').write_text('{}')
        (output/'model.safetensors').write_bytes(b'protocol-produced-weights')
    return 0
'''

RECIPE = {'use_peft': True, 'lora_r': 8, 'lora_alpha': 16,
          'lora_target_modules': ['q_proj', 'v_proj'], 'dtype': 'float32',
          'max_steps': 6, 'max_length': 256, 'use_cpu': True, 'report_to': 'none'}


@pytest.fixture
def prepared(tmp_path):
    task = TaskSpec(task_id='trl-protocol', run_id='trl-protocol',
                    goal='Validate a TRL training request', domain='training-protocol',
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
    dataset = tmp_path / 'data'
    dataset.mkdir()
    (dataset / 'train.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows * 4), encoding='utf-8')
    fixture = tmp_path / 'fixture'
    (fixture / 'trl/cli').mkdir(parents=True)
    (fixture / 'trl/__init__.py').write_text('')
    (fixture / 'trl/cli/__init__.py').write_text(CLI, encoding='utf-8')
    metadata = fixture / 'trl-1.17.1.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: trl\nVersion: 1.17.1\n')
    store = host.artifacts
    refs = {'model': store.add_path(model), 'data': store.add_path(dataset),
            'fixture': store.add_path(fixture)}
    adapter = training_adapter_from_config({'adapter': 'trl', 'version': '1.17.1',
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


def test_frozen_plan_runs_the_trl_entry_point_and_collects_an_adapter(prepared):
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    # `python -m trl.cli` cannot work: trl.cli is a package with no __main__.
    assert plan.command[1] == '-c' and plan.command[3:] == ('{config:recipe}',)
    assert 'from trl.cli import main' in plan.command[2]
    assert 'sys.exit(main(' in plan.command[2], 'main returns a status rather than raising'
    assert plan.input_path('data') == '/job/training/inputs/data'
    assert plan.metadata['output_format'] == 'peft-adapter'
    assert dict(plan.env)['HF_HUB_OFFLINE'] == '1'
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok
    assert result.candidate.meta['training_plan_sha256'] == plan.sha256
    assert result.candidate.base_ref == refs['model'].sha256
    produced = host.artifacts.resolve(result.candidate.artifacts[0])
    # save_model puts it at the root; there is no checkpoint-<step> to look in.
    assert json.loads((produced / 'adapter_config.json').read_text())['r'] == 8
    assert (produced / 'adapter_model.safetensors').read_bytes() == b'protocol-produced-adapter'
    assert result.receipt.role is Role.TRAIN and result.receipt.usage.wall_s > 0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_a_full_fine_tune_declares_and_produces_the_other_output_shape(prepared):
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs, {**RECIPE, 'use_peft': False})
    assert plan.metadata['output_format'] == 'hf-full-model'
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok
    produced = host.artifacts.resolve(result.candidate.artifacts[0])
    assert (produced / 'model.safetensors').read_bytes() == b'protocol-produced-weights'


def test_the_recipe_the_adapter_binds_is_the_one_trl_reads(prepared):
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    body = json.loads(host.artifacts.read_text(plan.inputs['recipe']))
    assert {key: body[key] for key in ('model_name_or_path', 'dataset_name', 'output_dir',
                                       'push_to_hub')} == {
        'model_name_or_path': '{input:model}', 'dataset_name': '{input:data}',
        'output_dir': '{output}', 'push_to_hub': False}
    adapter.validate_plan(plan, artifacts=host.artifacts)
    adapter.validate_authorized_recipe(plan, RECIPE, artifacts=host.artifacts)
    with pytest.raises(ValueError, match='authorized changes'):
        adapter.validate_authorized_recipe(plan, {**RECIPE, 'max_steps': 99}, artifacts=host.artifacts)


@pytest.mark.parametrize('field', ['model_name_or_path', 'dataset_name', 'output_dir', 'push_to_hub'])
def test_a_recipe_cannot_rebind_what_the_adapter_binds(prepared, field):
    host, adapter, refs, field_name = prepared[0], prepared[1], prepared[2], field
    with pytest.raises(TrainingInputError, match='bound by the adapter'):
        adapter.prepare(model=refs['model'], data=refs['data'],
                        recipe={**RECIPE, field_name: 'other'}, artifacts=host.artifacts)
    assert not host.gateway._live


def test_the_dataset_mixture_field_is_refused_rather_than_silently_winning(prepared):
    """`trl.scripts.sft.main` prefers `datasets` over `dataset_name` and only
    warns, so a recipe that set it would train on a mixture resolved from the
    Hub while the hash-verified dataset input went unread."""
    host, adapter, refs, _ = prepared
    with pytest.raises(TrainingInputError, match='ignore the bound dataset'):
        adapter.prepare(model=refs['model'], data=refs['data'],
                        recipe={**RECIPE, 'datasets': [{'path': 'trl-lib/Capybara'}]},
                        artifacts=host.artifacts)
    assert not host.gateway._live


def test_a_recipe_cannot_export_environment_through_trls_config_reader(prepared):
    """TrlParser.parse_args_and_config pops `env` and sets every key in it, so
    a recipe field would otherwise become environment the plan never declared."""
    host, adapter, refs, _ = prepared
    with pytest.raises(TrainingInputError, match='env keys'):
        adapter.prepare(model=refs['model'], data=refs['data'],
                        recipe={**RECIPE, 'env': {'HF_TOKEN': 'x'}}, artifacts=host.artifacts)
    assert not host.gateway._live


def test_a_train_split_the_one_file_cannot_carry_is_refused(prepared):
    host, adapter, refs, _ = prepared
    with pytest.raises(TrainingInputError, match='single train split'):
        adapter.prepare(model=refs['model'], data=refs['data'],
                        recipe={**RECIPE, 'dataset_train_split': 'validation'},
                        artifacts=host.artifacts)


def test_a_single_dataset_file_is_refused_before_allocation(prepared, tmp_path):
    """datasets 5.1.0 refuses a path to one data file, measured in the image:
    `FileNotFoundError: Couldn't find any data file at <path>`. The first
    version of this adapter bound the file and the smoke died there, after
    leasing an H200 and transferring a real 4B checkpoint."""
    host, adapter, refs, _ = prepared
    path = tmp_path / 'alone.jsonl'
    path.write_text(json.dumps({'messages': []}) + '\n', encoding='utf-8')
    with pytest.raises(TrainingInputError, match='not a single file'):
        adapter.prepare(model=refs['model'], data=host.artifacts.add_path(path), recipe=RECIPE,
                        artifacts=host.artifacts)
    assert not host.gateway._live


def test_a_data_directory_with_no_data_file_is_refused(prepared, tmp_path):
    host, adapter, refs, _ = prepared
    empty = tmp_path / 'empty'
    empty.mkdir()
    (empty / 'README.md').write_text('no data here', encoding='utf-8')
    with pytest.raises(TrainingInputError, match='at least one'):
        adapter.prepare(model=refs['model'], data=host.artifacts.add_path(empty), recipe=RECIPE,
                        artifacts=host.artifacts)
    assert not host.gateway._live


@pytest.mark.parametrize('rows', [[{'nothing': 1}], [{'prompt': 'a'}], [{'body': 'a'}]])
def test_rows_trl_cannot_read_are_refused_before_allocation(prepared, tmp_path, rows):
    host, adapter, refs, _ = prepared
    root = tmp_path / ('unusable-%s' % sorted(rows[0])[0])
    root.mkdir()
    (root / 'train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows),
                                      encoding='utf-8')
    with pytest.raises(TrainingInputError, match='none of the shapes'):
        adapter.prepare(model=refs['model'], data=host.artifacts.add_path(root), recipe=RECIPE,
                        artifacts=host.artifacts)
    assert not host.gateway._live


@pytest.mark.parametrize('rows', [[{'messages': [{'role': 'user', 'content': 'a'}]}],
                                  [{'prompt': 'a', 'completion': 'b'}],
                                  [{'text': 'a plain language-modelling row'}]])
def test_every_shape_trl_accepts_is_accepted(prepared, tmp_path, rows):
    host, adapter, refs, _ = prepared
    root = tmp_path / ('usable-%s' % sorted(rows[0])[0])
    root.mkdir()
    (root / 'train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows),
                                      encoding='utf-8')
    plan = adapter.prepare(model=refs['model'], data=host.artifacts.add_path(root), recipe=RECIPE,
                           artifacts=host.artifacts)
    assert plan.inputs['data'].sha256 and plan.inputs['data'].is_dir


def test_dataset_text_field_moves_which_column_the_check_requires(prepared, tmp_path):
    host, adapter, refs, _ = prepared
    root = tmp_path / 'renamed'
    root.mkdir()
    (root / 'train.jsonl').write_text(
        json.dumps({'body': 'a row under a renamed column'}) + '\n', encoding='utf-8')
    ref = host.artifacts.add_path(root)
    with pytest.raises(TrainingInputError, match='none of the shapes'):
        adapter.prepare(model=refs['model'], data=ref, recipe=RECIPE, artifacts=host.artifacts)
    plan = adapter.prepare(model=refs['model'], data=ref,
                           recipe={**RECIPE, 'dataset_text_field': 'body'},
                           artifacts=host.artifacts)
    assert plan.metadata['recipe_sha256']


def test_a_dataset_that_is_not_json_lines_is_refused(prepared, tmp_path):
    host, adapter, refs, _ = prepared
    root = tmp_path / 'prose'
    root.mkdir()
    (root / 'train.jsonl').write_text('this is not a json object\n', encoding='utf-8')
    with pytest.raises(TrainingInputError, match='JSON or JSON Lines'):
        adapter.prepare(model=refs['model'], data=host.artifacts.add_path(root), recipe=RECIPE,
                        artifacts=host.artifacts)


def test_the_offline_pin_cannot_be_configured_away(prepared):
    with pytest.raises(ValueError, match='HF_HUB_OFFLINE'):
        training_adapter_from_config({'adapter': 'trl', 'version': '1.17.1',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'HF_HUB_OFFLINE': '0'}, 'required_algorithms': ['sft']})


def test_recipe_changes_arrive_through_the_startup_policy(prepared):
    host, adapter, refs, _ = prepared
    policy = TrainingRecipePolicy(base_recipe=RECIPE, mutable_fields=('/max_steps',))
    plan = prepare_training_request(adapter, policy=policy, changes={'/max_steps': 12},
                                   model=refs['model'], data=refs['data'], artifacts=host.artifacts)
    assert json.loads(host.artifacts.read_text(plan.inputs['recipe']))['max_steps'] == 12
    with pytest.raises(PermissionError):
        prepare_training_request(adapter, policy=policy, changes={'/use_peft': False},
                                 model=refs['model'], data=refs['data'], artifacts=host.artifacts)


def test_an_output_without_the_saved_model_is_refused(prepared):
    host, adapter, refs, fixture = prepared
    script = fixture / 'trl/cli/__init__.py'
    script.write_text(script.read_text().replace(
        "(output/'adapter_config.json')", "(output/'notes.json')"), encoding='utf-8')
    refs = {**refs, 'fixture': host.artifacts.add_path(fixture)}
    plan = plan_for(host, adapter, refs)
    with pytest.raises(ValueError, match='not a saved model'):
        adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_an_adapter_config_with_no_adapter_weights_is_refused(prepared):
    host, adapter, refs, fixture = prepared
    script = fixture / 'trl/cli/__init__.py'
    script.write_text(script.read_text().replace(
        "(output/'adapter_model.safetensors').write_bytes(b'protocol-produced-adapter')",
        "pass"), encoding='utf-8')
    refs = {**refs, 'fixture': host.artifacts.add_path(fixture)}
    plan = plan_for(host, adapter, refs)
    with pytest.raises(ValueError, match='no adapter weights'):
        adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)


def test_a_failing_subcommand_is_not_reported_as_success(prepared):
    """`trl.cli.main` returns a status instead of raising, so the prelude has
    to propagate it; dropping it would turn a failed run into exit 0."""
    host, adapter, refs, fixture = prepared
    script = fixture / 'trl/cli/__init__.py'
    script.write_text(script.read_text().replace('    return 0', '    return 3'), encoding='utf-8')
    refs = {**refs, 'fixture': host.artifacts.add_path(fixture)}
    plan = plan_for(host, adapter, refs)
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert not result.ok and result.exec.exit_code == 3
