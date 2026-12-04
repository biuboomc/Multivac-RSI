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

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Role
from multivac_rsi.host import Host
from multivac_rsi.spec import (BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec,
                          dev_open_role_table)
from multivac_rsi.training import TrainingInputError, TrainingRecipePolicy, prepare_training_request
from multivac_rsi.training_runtime import training_adapter_from_config


#: A stand-in ``torch``, on the fixture's ``PYTHONPATH`` ahead of site-packages.
#:
#: The program imports torch to apply its fla compatibility shim, and these
#: tests run the program for real in a unit. Importing the actual torch cost
#: 8.7s per test here (the file ran 160s) and fails outright on a machine that
#: has no torch, while the program and fla between them reach exactly two
#: names in it. So the fixture supplies those two: ``torch.cuda.device``,
#: which the shim copies, and ``torch.cpu`` *without* ``device``, which is the
#: torch 2.10 state the shim exists for.
TORCH = '''"""Only what the program's shim and fla's call touch."""
import sys
import types

cpu = types.ModuleType('torch.cpu')
cuda = types.ModuleType('torch.cuda')


class _Device:
    """``torch.cuda.device``: a context manager over a device index."""

    def __init__(self, index=None):
        self.index = index

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return False


cuda.device = _Device
# Deliberately absent from ``cpu``: that is the removal the shim answers.
sys.modules['torch.cpu'] = cpu
sys.modules['torch.cuda'] = cuda
__version__ = '2.10.0+test-stand-in'
'''

CLI = '''import json,os,pathlib,subprocess,sys,tempfile
import torch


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
    # What flash-linear-attention 0.4.1 does on every backward pass through a
    # gated-delta-rule layer. Without the program's shim this is the
    # AttributeError the 27B training died with, so every test in this file
    # now also says the shim reached this process.
    torch.cpu.device(0)
    # And this is where TRL really trains: accelerate's simple_launcher runs
    # the training script in another interpreter, which the calling process's
    # own patch cannot reach. The child makes the same fla call.
    child=pathlib.Path(tempfile.mkdtemp())/'training_script.py'
    child.write_text('import torch'+chr(10)+'torch.cpu.device(0)'+chr(10))
    done=subprocess.run([sys.executable,str(child)],capture_output=True,text=True)
    assert done.returncode==0,'the training child failed: '+done.stderr[-800:]
    output=pathlib.Path(recipe['output_dir']);output.mkdir(parents=True,exist_ok=True)
    if recipe.get('use_peft'):
        (output/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','r':recipe['lora_r']}))
        (output/'adapter_model.safetensors').write_bytes(b'protocol-produced-adapter')
    else:
        (output/'config.json').write_text('{}')
        (output/'model.safetensors').write_bytes(b'protocol-produced-weights')
    return 0
'''

#: A stand-in ``transformers``, beside the fixture's ``torch``. The executor
#: measures every dataset row before the trainer starts, in the unit, with the
#: unit's own tokenizer and chat template -- see ``LENGTH_FILTER_SOURCE``. This
#: fixture's model directory is two files and its library is a stub, so the
#: tokenizer is a stub too: one token per character, which is all the
#: measurement needs to be a measurement. Without it the pre-scan would refuse
#: the job for having no tokenizer, which is the right refusal in a real image
#: and the wrong one here.
TRANSFORMERS = '''
class _Encoding(dict):
    """A mapping, like a BatchEncoding: list() of it gives keys, not ids."""


class _Tokenizer:
    def __call__(self, text, add_special_tokens=True):
        return _Encoding({"input_ids": list(range(len(str(text)))),
                          "attention_mask": [1] * len(str(text))})

    def apply_chat_template(self, messages, tokenize=True, return_dict=True,
                            add_generation_prompt=False):
        # A mapping whatever return_dict says, because the trl configurations
        # pin transformers 5 and that is what it returns. A stub that returned
        # a bare list here agreed with the version on a dev box and with no
        # version a run uses, and so could not fail when the filter measured
        # the mapping's key count instead of its ids.
        total = 0
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                total += sum(len(str(part.get("text", ""))) for part in content
                             if isinstance(part, dict))
            else:
                total += len(str(content))
        ids = list(range(total))
        return _Encoding({"input_ids": ids, "attention_mask": [1] * len(ids)})


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        return _Tokenizer()


class AutoProcessor:
    @staticmethod
    def from_pretrained(path):
        return _Tokenizer()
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
    (fixture / 'torch').mkdir()
    (fixture / 'torch/__init__.py').write_text(TORCH, encoding='utf-8')
    (fixture / 'transformers').mkdir()
    (fixture / 'transformers/__init__.py').write_text(TRANSFORMERS, encoding='utf-8')
    metadata = fixture / 'trl-1.17.1.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: trl\nVersion: 1.17.1\n')
    store = host.artifacts
    refs = {'model': store.add_path(model), 'data': store.add_path(dataset),
            'fixture': store.add_path(fixture)}
    adapter = training_adapter_from_config({'adapter': 'trl', 'version': '1.17.1', 'max_dropped_fraction': 0.0,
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
        training_adapter_from_config({'adapter': 'trl', 'version': '1.17.1', 'max_dropped_fraction': 0.0,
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


def test_the_program_shims_fla_before_trl_runs(prepared):
    """End to end, in a unit, through the program the plan really carries.

    The fixture's cli calls ``torch.cpu.device(0)`` -- fla's own call -- and
    the fixture's torch does not define it. So this passes only if the
    program's shim ran in that process before TRL was imported.
    """
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr[-2000:]


def test_without_the_shim_that_call_dies_the_way_the_27b_training_did(prepared):
    """The defect, reproduced through the same path, with the shim taken out.

    A configuration may bind its own ``command``; this one is the program
    without its prelude. It fails with the AttributeError that ended the first
    Qwen3.8-27B training run on its first backward pass, which is what says
    the test above is measuring the shim and not something else.
    """
    host, _, refs, _ = prepared
    shimless = training_adapter_from_config({
        'adapter': 'trl', 'version': '1.17.1', 'max_dropped_fraction': 0.0,
        'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        'env': {'PYTHONPATH': '{input:fixture}'}, 'required_algorithms': ['sft'],
        'command': ['/usr/bin/python3', '-c',
                    "import sys\nfrom trl.cli import main\nsys.exit(main(['sft','--config',sys.argv[1]]))",
                    '{config:recipe}']})
    plan = plan_for(host, shimless, refs)
    result = shimless.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert not result.ok
    assert "has no attribute 'device'" in result.exec.stderr, result.exec.stderr[-2000:]


def test_the_shim_reaches_the_process_accelerate_would_have_started(prepared):
    """The defect the review found, and the fix, without a card.

    TRL 1.17.1 does not train in the process that calls ``trl.cli.main``:
    ``TrainingCommand.run`` hands the script to ``accelerate``'s
    ``simple_launcher``, which is ``subprocess.Popen``. The fixture's cli now
    starts such a child and makes fla's call in it, so this passes only if the
    ``sitecustomize`` the plan ships reached that child -- the program's own
    prelude cannot.
    """
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    assert plan.env['PYTHONPATH'].startswith('{input:compat}'), plan.env['PYTHONPATH']
    assert 'compat' in plan.inputs
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr[-2000:]


def test_the_compat_input_ships_even_with_the_native_cache_manager(prepared):
    """The fla shim has nothing to do with the Triton cache manager.

    It used to travel in an input that only shipped when the cache manager was
    not native, which is why the shim was written into the program instead --
    and the program is the wrong process.
    """
    host, _, refs, _ = prepared
    native = training_adapter_from_config({
        'adapter': 'trl', 'version': '1.17.1', 'max_dropped_fraction': 0.0, 'triton_cache_manager': 'native',
        'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        'env': {'PYTHONPATH': '{input:fixture}'}, 'required_algorithms': ['sft']})
    plan = plan_for(host, native, refs)
    assert 'compat' in plan.inputs
    assert 'TRITON_CACHE_MANAGER' not in plan.env
    result = native.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr[-2000:]


def test_a_configured_pythonpath_is_kept_behind_the_compat_directory(prepared):
    """Overwriting it would take the fixture's own fake TRL off the path.

    The compat directory goes first, because its ``sitecustomize`` has to be
    the one ``site`` finds; whatever the configuration asked for follows.
    """
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    assert plan.env['PYTHONPATH'] == '{input:compat}:{input:fixture}'


def test_the_child_fails_when_the_shipped_hook_is_not_armed(prepared):
    """What says the test above measures the hook and not something else.

    This program patches its own process exactly as the real one does, then
    clears the trigger before handing over. The parent's fla call therefore
    succeeds and the child's does not -- which is the defect the review found,
    isolated to the one process it lives in.
    """
    host, _, refs, _ = prepared
    program = chr(10).join([
        "import os,sys",
        "import torch",
        "_cpu = getattr(torch, 'cpu', None)",
        "if _cpu is not None and not hasattr(_cpu, 'device'):",
        "    _cpu.device = torch.cuda.device",
        "os.environ.pop('RSI_TRL_FLA_SHIM', None)",
        "from trl.cli import main",
        "sys.exit(main(['sft','--config',sys.argv[1]]))",
    ])
    disarmed = training_adapter_from_config({
        'adapter': 'trl', 'version': '1.17.1', 'max_dropped_fraction': 0.0,
        'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        'env': {'PYTHONPATH': '{input:fixture}'}, 'required_algorithms': ['sft'],
        'command': ['/usr/bin/python3', '-c', program, '{config:recipe}']})
    plan = plan_for(host, disarmed, refs)
    result = disarmed.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert not result.ok
    assert 'the training child failed' in result.exec.stderr, result.exec.stderr[-2000:]
    assert "has no attribute 'device'" in result.exec.stderr


def test_the_pre_scan_measures_this_dataset_on_the_lease_and_drops_nothing(prepared):
    """The sequence-length filter on the real path: a lease, the plan's own interpreter.

    The rows here are two tokens against a 256-token recipe, so the number this
    asserts is zero -- which is the number a configuration whose length comes
    from what its evaluation allows should always produce. What is being tested
    is that the measurement happened and was recorded, not that it dropped
    something.
    """
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs)
    assert dict(plan.length_filter)['max_length'] == 256
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok
    note = result.data_filter
    assert note is not None, 'the filter note is the receipt evidence; it has to come back'
    assert note['samples'] == 4 and note['kept'] == 4
    assert note['dropped_over_length']['count'] == 0
    # The length it measured against, in the receipt. This is what makes a
    # mutable /max_length auditable rather than a hole: an Agent that raises
    # its own sequence length gets its samples measured against the number it
    # raised it to -- which is correct, nothing is truncated at the length that
    # will be used -- and the receipt says which number that was, beside the
    # count. A reader can see the bound move; they do not have to trust it.
    assert note['max_length'] == 256
    # Nothing dropped, so the trainer read the verified input itself.
    assert note['rebound'] is False
    assert 'filtered_path' not in note


def test_a_dataset_that_does_not_fit_refuses_the_job_on_the_lease(prepared):
    """And the count comes back with the refusal, because it is what explains it."""
    host, adapter, refs, _ = prepared
    plan = plan_for(host, adapter, refs, recipe={**RECIPE, 'max_length': 1})
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert not result.ok
    assert 'does not fit the configured sequence length' in result.exec.stderr
    assert result.data_filter['dropped_over_length']['count'] == 4
    assert result.data_filter['longest_sample_tokens'] == 2


def test_a_recipe_with_no_sequence_length_is_refused_before_a_lease(prepared):
    """It used to declare no filter and train, which is the case that truncates.

    "SFTTrainer's own default then applies" described a job that silently
    truncates its samples -- the thing the filter exists to prevent -- so the
    recipe that states nothing is the one that most needs stopping, not the one
    that needs no filter. Refused in ``prepare``, so no card is taken.
    """
    host, adapter, refs, _ = prepared
    recipe = {key: value for key, value in RECIPE.items() if key != 'max_length'}
    with pytest.raises(TrainingInputError, match='has to state max_length'):
        plan_for(host, adapter, refs, recipe=recipe)
    assert not host.gateway._live


def test_a_configuration_that_has_not_chosen_is_refused_before_a_lease(prepared):
    """The other half: a stated length and no answer to what a drop means."""
    host, _, refs, _ = prepared
    undecided = training_adapter_from_config({
        'adapter': 'trl', 'version': '1.17.1',
        'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        'env': {'PYTHONPATH': '{input:fixture}'}, 'required_algorithms': ['sft']})
    with pytest.raises(TrainingInputError, match='not max_dropped_fraction'):
        undecided.prepare(model=refs['model'], data=refs['data'], recipe=RECIPE,
                          artifacts=host.artifacts)
    assert not host.gateway._live


# ---- the fields that move a sample's length without moving the measurement ----
def test_a_recipe_field_that_changes_what_a_sample_measures_is_refused(prepared):
    """Five fields, each refused by name and with its own reason.

    The platform measures every sample against ``max_length`` with the unit's
    own tokenizer and chat template, and drops-and-counts on that. A field that
    moves a sample's rendered length without moving the measurement makes
    "dropped: 0" a sentence about a different dataset.

    The one that looks harmless is ``assistant_only_loss``: it selects which
    tokens carry loss, but TRL swaps in ``get_training_chat_template()``, and
    Qwen3's training template is a different text -- it always includes the
    thinking block, measured at +4019 characters on a four-message conversation
    whose earlier turn carries 4000 characters of thinking. A multi-turn sample
    then measures far short of what TRL tokenizes, passes as fitting, and is
    truncated from the end, which is where the answer being learned sits. Both
    weights configurations target Qwen3.
    """
    from multivac_rsi_trainers_builtin.trl import _REFUSED, _REFUSED_WHY

    host, adapter, refs, _ = prepared
    values = {"chat_template_path": "/tmp/template.jinja",
              "packing": True, "skip_prepare_dataset": True, "eos_token": "<|end|>"}
    for field, value in values.items():
        assert field in _REFUSED and field in _REFUSED_WHY
        with pytest.raises(TrainingInputError, match=field):
            adapter.prepare(model=refs["model"], data=refs["data"],
                            recipe={**RECIPE, field: value}, artifacts=host.artifacts)
    assert "assistant_only_loss" not in _REFUSED
    assert "assistant_only_loss" not in _REFUSED_WHY
    plan = adapter.prepare(model=refs["model"], data=refs["data"],
                           recipe={**RECIPE, "assistant_only_loss": True}, artifacts=host.artifacts)
    assert dict(plan.length_filter)["assistant_only_loss"] is True
    assert not host.gateway._live


def test_the_refusal_says_which_fields_and_why(prepared):
    """A list of names tells an author nothing about what to do instead."""
    host, adapter, refs, _ = prepared
    with pytest.raises(TrainingInputError) as refused:
        adapter.prepare(model=refs["model"], data=refs["data"],
                        recipe={**RECIPE, "packing": True, "eos_token": "<|end|>"},
                        artifacts=host.artifacts)
    message = str(refused.value)
    assert "eos_token, packing" in message
    assert "packed chunk length" in message and "appends EOS before truncating" in message


def test_the_refused_set_is_what_capabilities_publishes(prepared):
    """An author reads this list off capabilities, not off the adapter's source."""
    from multivac_rsi_trainers_builtin.trl import _REFUSED

    _host, adapter, _refs, _ = prepared
    published = adapter.capabilities().input_contract["refused_recipe_fields"]
    assert list(published) == list(_REFUSED)


def test_no_committed_configuration_sets_one_of_them():
    """What this closes is a gap in the refusal list, not a defect in a run.

    Measured: zero hits across every committed run configuration, and
    ``TrainingRecipePolicy.apply`` refuses a pointer outside ``mutable_fields``,
    whose widest committed scope is ``/max_length``. The only reachable path is
    the next hand-written configuration, which is what a refusal list is for.
    """
    from pathlib import Path

    from multivac_rsi_trainers_builtin.trl import _REFUSED

    import json

    root = Path(__file__).resolve().parents[1]
    configs = sorted((root / "examples/run_configs").glob("*.json"))
    assert len(configs) >= 80, "the guard would be vacuous without the committed configurations"

    def recipes(node):
        """Every training recipe in a configuration, nested adapters included."""
        if isinstance(node, dict):
            if isinstance(node.get("recipe"), dict):
                yield node["recipe"]
            for value in node.values():
                yield from recipes(value)
        elif isinstance(node, list):
            for value in node:
                yield from recipes(value)

    # The recipe, not the whole file. A substring scan over the text reported
    # three configurations, and all three were an evaluation plugin's own
    # `datasets` option -- a mapping of dataset files -- which has nothing to do
    # with a trl recipe field.
    seen, hits = 0, []
    for config in configs:
        for recipe in recipes(json.loads(config.read_text(encoding="utf-8"))):
            seen += 1
            hits += [(config.name, field) for field in _REFUSED if field in recipe]
    assert seen >= 10, "no recipes were examined"
    assert hits == [], hits
