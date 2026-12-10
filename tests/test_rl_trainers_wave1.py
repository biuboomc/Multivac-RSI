"""Unified RL TrainingPlan Contract + Wave 1 RL adapters (verl, openrlhf) tests."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
from multivac_rsi.training import (
    TrainingInputError,
    TrainingPlan,
    TrainingRecipePolicy,
    prepare_training_request,
)
from multivac_rsi.training_runtime import default_training_registry, training_adapter_from_config
from multivac_rsi_trainers_builtin.rl_contract import (
    ALL_RL_ALGORITHMS,
    RL_CONTRACT_VERSION,
    validate_rl_dataset,
    validate_rl_output,
    validate_rl_resources,
    validate_rl_reward,
)


VERL_MAIN_PPO_STUB = '''import json, pathlib, sys
args = sys.argv[1:]
kv = {}
for item in args:
    if "=" in item:
        k, v = item.split("=", 1)
        kv[k] = v
assert kv["algorithm.adv_estimator"] in {"grpo", "gae", "rloo", "remax", "reinforce_plus_plus"}
assert pathlib.Path(kv["actor_rollout_ref.model.path"]).is_dir()
assert pathlib.Path(kv["data.train_files"]).is_file()
out = pathlib.Path(kv["trainer.default_local_dir"])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": "main_ppo", "kv": kv}, sort_keys=True))
if "actor_rollout_ref.model.lora_rank" in kv:
    ckpt = out / "global_step_1" / "actor" / "lora_adapter"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": int(kv["actor_rollout_ref.model.lora_rank"])}))
    (ckpt / "adapter_model.safetensors").write_bytes(b"verl-lora-weights")
else:
    ckpt = out / "global_step_1" / "actor" / "huggingface"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_bytes(b"verl-full-weights")
# Simulate symlink that must be removed before confined artifact download.
(out / "latest").symlink_to(ckpt)
(out / "rl_metrics.json").write_text(json.dumps({"steps": 1, "final_loss": -0.05, "mean_reward": 0.75, "mean_kl": 0.01}))
'''

VERL_SFT_STUB = '''import json, pathlib, sys
kv = dict(item.split("=", 1) for item in sys.argv[1:] if "=" in item)
out = pathlib.Path(kv["trainer.default_local_dir"])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": "fsdp_sft_trainer", "kv": kv}, sort_keys=True))
(out / "config.json").write_text("{}")
(out / "model.safetensors").write_bytes(b"verl-sft-full-weights")
'''

OPENRLHF_PPO_STUB = '''import json, pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--save_path") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": "train_ppo_ray", "args": args}))
if "--lora_rank" in args:
    ckpt = out / "actor"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": int(args[args.index("--lora_rank") + 1])}))
    (ckpt / "adapter_model.safetensors").write_bytes(b"openrlhf-lora-weights")
else:
    (out / "config.json").write_text("{}")
    (out / "model.safetensors").write_bytes(b"openrlhf-full-weights")
(out / "latest_ckpt").symlink_to(out / ("actor" if "--lora_rank" in args else "config.json"))
(out / "rl_metrics.json").write_text(json.dumps({"steps": 2, "final_loss": -0.12, "mean_reward": 0.5, "mean_kl": 0.02}))
'''

OPENRLHF_GENERIC_STUB = '''import json, pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--save_path") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": __name__, "args": args}))
if "--lora_rank" in args:
    (out / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": int(args[args.index("--lora_rank") + 1])}))
    (out / "adapter_model.safetensors").write_bytes(b"openrlhf-dpo-lora")
else:
    (out / "config.json").write_text("{}")
    (out / "model.safetensors").write_bytes(b"openrlhf-dpo-full")
'''


def _make_host_and_assets(tmp_path: Path, run_id: str):
    task = TaskSpec(
        task_id=run_id,
        run_id=run_id,
        goal='Verify RL training adapter contract',
        domain='training-protocol',
        feedback=FeedbackGranularity.AGGREGATE,
        budget=BudgetSpec(wall_s=300, gpu_s=0, llm_tokens=0),
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        roles=dev_open_role_table(train_gpu=0),
        isolation_label='dev-open',
    )
    host = Host.create(task, LocalProcessBackend(tmp_path / 'units'), tmp_path / 'run')
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (model / 'model.safetensors').write_bytes(b'base-weights')

    prompt_data = tmp_path / 'prompts.jsonl'
    prompt_rows = [
        {'prompt': 'What is 1 + 1?', 'ground_truth': '2'},
        {'prompt': 'What is 2 + 2?', 'ground_truth': '4'},
    ]
    prompt_data.write_text(''.join(json.dumps(r) + '\n' for r in prompt_rows), encoding='utf-8')

    dpo_data = tmp_path / 'prefs.jsonl'
    dpo_rows = [{'prompt': 'What is 1 + 1?', 'chosen': '2', 'rejected': '3'}]
    dpo_data.write_text(''.join(json.dumps(r) + '\n' for r in dpo_rows), encoding='utf-8')

    sft_data = tmp_path / 'sft.jsonl'
    sft_rows = [{'prompt': 'What is 1 + 1?', 'response': '2'}]
    sft_data.write_text(''.join(json.dumps(r) + '\n' for r in sft_rows), encoding='utf-8')

    reward_script = tmp_path / 'reward.py'
    reward_script.write_text(
        'def compute_score(prompt, completion, row):\n'
        '    return 1.0 if str(row.get("ground_truth", "")) in str(completion) else 0.0\n',
        encoding='utf-8',
    )

    parent_adapter = tmp_path / 'parent_adapter'
    parent_adapter.mkdir()
    (parent_adapter / 'adapter_config.json').write_text(json.dumps({'peft_type': 'LORA', 'r': 8}))
    (parent_adapter / 'adapter_model.safetensors').write_bytes(b'parent-lora')

    store = host.artifacts
    refs = {
        'model': store.add_path(model),
        'prompts': store.add_path(prompt_data),
        'dpo': store.add_path(dpo_data),
        'sft': store.add_path(sft_data),
        'reward': store.add_path(reward_script),
        'parent_adapter': store.add_path(parent_adapter),
    }
    return host, refs


def _make_verl_fixture(tmp_path: Path, version: str = '0.9.1') -> Path:
    fixture = tmp_path / 'verl_fixture'
    (fixture / 'verl' / 'trainer').mkdir(parents=True)
    (fixture / 'verl' / '__init__.py').write_text(f'__version__ = {version!r}\n')
    (fixture / 'verl' / 'trainer' / '__init__.py').write_text('')
    (fixture / 'verl' / 'trainer' / 'main_ppo.py').write_text(VERL_MAIN_PPO_STUB, encoding='utf-8')
    (fixture / 'verl' / 'trainer' / 'fsdp_sft_trainer.py').write_text(VERL_SFT_STUB, encoding='utf-8')
    meta = fixture / f'verl-{version}.dist-info'
    meta.mkdir()
    (meta / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: verl\nVersion: {version}\n')
    return fixture


def _make_openrlhf_fixture(tmp_path: Path, version: str = '0.11.2') -> Path:
    fixture = tmp_path / 'openrlhf_fixture'
    (fixture / 'openrlhf' / 'cli').mkdir(parents=True)
    (fixture / 'openrlhf' / '__init__.py').write_text(f'__version__ = {version!r}\n')
    (fixture / 'openrlhf' / 'cli' / '__init__.py').write_text('')
    (fixture / 'openrlhf' / 'cli' / 'train_ppo_ray.py').write_text(OPENRLHF_PPO_STUB, encoding='utf-8')
    (fixture / 'openrlhf' / 'cli' / 'train_dpo.py').write_text(OPENRLHF_GENERIC_STUB, encoding='utf-8')
    (fixture / 'openrlhf' / 'cli' / 'train_sft.py').write_text(OPENRLHF_GENERIC_STUB, encoding='utf-8')
    (fixture / 'openrlhf' / 'cli' / 'train_rm.py').write_text(OPENRLHF_GENERIC_STUB, encoding='utf-8')
    meta = fixture / f'openrlhf-{version}.dist-info'
    meta.mkdir()
    (meta / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: openrlhf\nVersion: {version}\n')
    return fixture


# ---------------------------------------------------------------------------
# 1. Unified RL Contract tests (all 6 RL trainers' shared contract invariants)
# ---------------------------------------------------------------------------

def test_builtin_rl_entry_points_registered():
    names = set(default_training_registry().names('training'))
    assert {'verl', 'openrlhf'} <= names


def test_unified_rl_contract_vocabulary_and_reward_validation():
    assert {'grpo', 'ppo', 'dpo', 'rloo', 'remax', 'reinforce_pp', 'gspo', 'rlvr', 'bgpo', 'sft', 'rm'} <= ALL_RL_ALGORITHMS
    with pytest.raises(TrainingInputError, match='requires a reward spec'):
        validate_rl_reward({}, algorithm='grpo')
    with pytest.raises(TrainingInputError, match='cannot use reward.kind="none"'):
        validate_rl_reward({'reward': {'kind': 'none'}}, algorithm='ppo')
    assert validate_rl_reward({}, algorithm='dpo').kind == 'none'
    assert validate_rl_reward({}, algorithm='sft').kind == 'none'

    builtin = validate_rl_reward(
        {'reward': {'kind': 'builtin', 'rule': 'boxed_math', 'positive_reward': 1.0, 'negative_reward': 0.0}},
        algorithm='grpo',
    )
    assert builtin.rule == 'boxed_math' and builtin.bound_input_names == ()

    fn_spec = validate_rl_reward(
        {'reward': {'kind': 'function', 'path': '{input:reward}', 'function': 'compute_score'}},
        algorithm='grpo',
    )
    assert fn_spec.bound_input_names == ('reward',)

    with pytest.raises(TrainingInputError, match='not a raw host path'):
        validate_rl_reward({'reward': {'kind': 'function', 'path': '/tmp/reward.py'}}, algorithm='grpo')
    with pytest.raises(TrainingInputError, match='bound reward model asset'):
        validate_rl_reward({'reward': {'kind': 'model', 'model': '{input:model}'}}, algorithm='ppo')


def test_unified_rl_resource_topology_validation():
    lease_2gpu = LeaseSpec(role=Role.TRAIN, image='img', gpu=2, cpu=8, mem_gb=32, timeout_s=600)
    ok_colocated = validate_rl_resources(
        {'resources': {'actor_gpus': 2, 'rollout_gpus': 2, 'colocate': True, 'rollout_engine': 'vllm', 'tp_size': 2}},
        lease=lease_2gpu,
        algorithm='grpo',
    )
    assert ok_colocated.colocate is True and ok_colocated.tp_size == 2

    ok_split = validate_rl_resources(
        {'resources': {'actor_gpus': 1, 'rollout_gpus': 1, 'colocate': False, 'rollout_engine': 'hf'}},
        lease=lease_2gpu,
        algorithm='grpo',
    )
    assert ok_split.actor_gpus == 1 and ok_split.rollout_gpus == 1

    with pytest.raises(TrainingInputError, match='non-colocated GPU sum'):
        validate_rl_resources(
            {'resources': {'actor_gpus': 2, 'rollout_gpus': 1, 'colocate': False}},
            lease=lease_2gpu,
            algorithm='grpo',
        )
    with pytest.raises(TrainingInputError, match='exceeds GPUs per node'):
        validate_rl_resources(
            {'resources': {'actor_gpus': 2, 'tp_size': 4}},
            lease=lease_2gpu,
            algorithm='grpo',
        )


def test_unified_rl_dataset_and_output_validation(tmp_path: Path):
    # Parquet magic bytes validation
    pq_file = tmp_path / 'train.parquet'
    pq_file.write_bytes(b'PAR1' + b'\x00' * 16 + b'PAR1')
    try:
        import pyarrow.parquet  # noqa: F401
        has_pyarrow = True
    except ImportError:
        has_pyarrow = False
    if not has_pyarrow:
        spec = validate_rl_dataset(pq_file, algorithm='grpo')
        assert spec.format == 'parquet'

    bad_pq = tmp_path / 'bad.parquet'
    bad_pq.write_bytes(b'NOT_A_PARQUET_FILE')
    with pytest.raises(TrainingInputError, match='not a valid Parquet'):
        validate_rl_dataset(bad_pq, algorithm='grpo')

    # Symlink refusal
    real = tmp_path / 'real.jsonl'
    real.write_text('{"prompt": "hi"}\n', encoding='utf-8')
    link = tmp_path / 'link.jsonl'
    link.symlink_to(real)
    with pytest.raises(TrainingInputError, match='symlink'):
        validate_rl_dataset(link, algorithm='grpo')

    # Mixed PEFT + full model weights refused
    mixed = tmp_path / 'mixed_out'
    mixed.mkdir()
    (mixed / 'adapter_config.json').write_text('{}')
    (mixed / 'adapter_model.safetensors').write_bytes(b'lora')
    (mixed / 'model.safetensors').write_bytes(b'full')
    with pytest.raises(ValueError, match='also holds full model weights'):
        validate_rl_output(mixed, output_format='peft-adapter', adapter_name='verl')

    # Non-finite rl_metrics.json refused
    bad_metrics = tmp_path / 'bad_metrics_out'
    bad_metrics.mkdir()
    (bad_metrics / 'config.json').write_text('{}')
    (bad_metrics / 'model.safetensors').write_bytes(b'full')
    (bad_metrics / 'rl_metrics.json').write_text(json.dumps({'steps': 0, 'final_loss': 0.1}))
    with pytest.raises(ValueError, match='steps must be a positive integer'):
        validate_rl_output(bad_metrics, output_format='hf-full-model', adapter_name='verl')


# ---------------------------------------------------------------------------
# 2. verl Adapter End-to-End & Security Tests
# ---------------------------------------------------------------------------

def test_verl_cli_grpo_peft_with_reward_function_and_symlink_cleanup(tmp_path: Path):
    host, refs = _make_host_and_assets(tmp_path, 'verl-grpo-cli')
    try:
        fixture_ref = host.artifacts.add_path(_make_verl_fixture(tmp_path))
        adapter = training_adapter_from_config({
            'adapter': 'verl',
            'version': '0.9.1',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
            'required_algorithms': ['grpo', 'ppo'],
        })
        recipe = {
            'algorithm': 'grpo',
            'execution_mode': 'cli',
            'lora': {'r': 8, 'alpha': 16},
            'reward': {'kind': 'function', 'path': '{input:reward}', 'function': 'compute_score'},
            'resources': {'rollout_engine': 'hf', 'colocate': True},
            'max_steps': 1,
            'group_size': 2,
            'learning_rate': 1e-5,
            'kl_coef': 0.02,
            'hydra_overrides': ['trainer.save_freq=1'],
        }
        plan = adapter.prepare(model=refs['model'], data=refs['prompts'], recipe=recipe, artifacts=host.artifacts)
        assert plan.metadata['rl_contract_version'] == RL_CONTRACT_VERSION
        assert plan.metadata['output_format'] == 'peft-adapter'
        assert plan.env['HF_HUB_OFFLINE'] == '1'
        assert plan.env['TRANSFORMERS_OFFLINE'] == '1'

        # Round-trip TrainingPlan serialization preserves v3 compatibility.
        roundtrip = TrainingPlan.from_dict(plan.to_dict())
        assert roundtrip.sha256 == plan.sha256

        # Missing bound reward input fails validate_plan before leasing.
        with pytest.raises(ValueError, match='missing RL bound input'):
            adapter.validate_plan(replace(plan, inputs={**plan.input_refs(), 'fixture': fixture_ref}), artifacts=host.artifacts)

        bound_plan = replace(plan, inputs={**plan.input_refs(), 'reward': refs['reward'], 'fixture': fixture_ref})
        result = adapter.train(bound_plan, service=host.agent_context().train, artifacts=host.artifacts)
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        assert not (out_root / 'latest').exists()  # symlink stripped cleanly
        invoked = json.loads((out_root / 'invoked.json').read_text(encoding='utf-8'))
        assert invoked['module'] == 'main_ppo'
        assert invoked['kv']['algorithm.adv_estimator'] == 'grpo'
        assert invoked['kv']['actor_rollout_ref.model.lora_rank'] == '8'
        assert invoked['kv']['custom_reward_function.name'] == 'compute_score'
        assert invoked['kv']['trainer.save_freq'] == '1'
        ckpt = out_root / 'global_step_1' / 'actor' / 'lora_adapter'
        assert (ckpt / 'adapter_model.safetensors').read_bytes() == b'verl-lora-weights'
    finally:
        host.close()


def test_verl_cli_sft_full_model_and_policy_authorization(tmp_path: Path):
    host, refs = _make_host_and_assets(tmp_path, 'verl-sft-policy')
    try:
        fixture_ref = host.artifacts.add_path(_make_verl_fixture(tmp_path))
        adapter = training_adapter_from_config({
            'adapter': 'verl',
            'version': '0.9.1',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
        })
        policy = TrainingRecipePolicy(
            base_recipe={'algorithm': 'sft', 'execution_mode': 'cli', 'max_steps': 1, 'learning_rate': 1e-5},
            mutable_fields=('/learning_rate', '/max_steps'),
        )
        plan = prepare_training_request(
            adapter,
            policy=policy,
            changes={'/learning_rate': 2e-5},
            model=refs['model'],
            data=refs['sft'],
            artifacts=host.artifacts,
        )
        expected = policy.apply({'/learning_rate': 2e-5})
        adapter.validate_authorized_recipe(plan, expected, artifacts=host.artifacts)
        with pytest.raises(ValueError, match='differs from authorized'):
            adapter.validate_authorized_recipe(plan, policy.apply({'/learning_rate': 5e-5}), artifacts=host.artifacts)

        bound = replace(plan, inputs={**plan.input_refs(), 'fixture': fixture_ref})
        result = adapter.train(bound, service=host.agent_context().train, artifacts=host.artifacts)
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        assert json.loads((out_root / 'invoked.json').read_text())['module'] == 'fsdp_sft_trainer'
        assert (out_root / 'model.safetensors').read_bytes() == b'verl-sft-full-weights'
    finally:
        host.close()


@pytest.mark.parametrize('bad_override', [
    'actor_rollout_ref.model.path=/tmp/evil',
    'data.train_files=/tmp/evil.parquet',
    'trainer.default_local_dir=/tmp/evil',
    'custom_reward_function.path=/tmp/evil.py',
    '+reward_model.model.path=/tmp/evil',
])
def test_verl_refuses_managed_hydra_override_rebind(tmp_path: Path, bad_override: str):
    host, refs = _make_host_and_assets(tmp_path, 'verl-refuse-hydra')
    try:
        adapter = training_adapter_from_config({
            'adapter': 'verl',
            'version': '0.9.1',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        })
        recipe = {
            'algorithm': 'grpo',
            'reward': {'kind': 'builtin', 'rule': 'exact_match'},
            'hydra_overrides': [bad_override],
        }
        with pytest.raises(TrainingInputError, match='cannot rebind managed key'):
            adapter.prepare(model=refs['model'], data=refs['prompts'], recipe=recipe, artifacts=host.artifacts)
    finally:
        host.close()


def test_verl_refuses_offline_env_override():
    with pytest.raises(ValueError, match='HF_HUB_OFFLINE'):
        training_adapter_from_config({
            'adapter': 'verl',
            'version': '0.9.1',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'HF_HUB_OFFLINE': '0'},
        })


# ---------------------------------------------------------------------------
# 3. OpenRLHF Adapter End-to-End & Security Tests
# ---------------------------------------------------------------------------

def test_openrlhf_cli_grpo_peft_with_reward_and_symlink_cleanup(tmp_path: Path):
    host, refs = _make_host_and_assets(tmp_path, 'openrlhf-grpo-cli')
    try:
        fixture_ref = host.artifacts.add_path(_make_openrlhf_fixture(tmp_path))
        adapter = training_adapter_from_config({
            'adapter': 'openrlhf',
            'version': '0.11.2',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
            'required_algorithms': ['grpo', 'dpo'],
        })
        recipe = {
            'algorithm': 'grpo',
            'execution_mode': 'cli',
            'lora': {'r': 8, 'alpha': 16},
            'reward': {'kind': 'function', 'path': '{input:reward}', 'function': 'compute_score'},
            'resources': {'rollout_engine': 'hf', 'colocate': True},
            'group_size': 2,
            'learning_rate': 1e-5,
            'kl_coef': 0.01,
            'adapter_name_or_path': '{input:parent_adapter}',
        }
        plan = adapter.prepare(model=refs['model'], data=refs['prompts'], recipe=recipe, artifacts=host.artifacts)
        assert plan.metadata['rl_contract_version'] == RL_CONTRACT_VERSION
        assert plan.metadata['output_format'] == 'peft-adapter'
        assert plan.metadata['adapter_input'] == '{input:parent_adapter}'

        bound = replace(
            plan,
            inputs={
                **plan.input_refs(),
                'reward': refs['reward'],
                'parent_adapter': refs['parent_adapter'],
                'fixture': fixture_ref,
            },
        )
        result = adapter.train(bound, service=host.agent_context().train, artifacts=host.artifacts)
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        assert not (out_root / 'latest_ckpt').exists()
        invoked = json.loads((out_root / 'invoked.json').read_text(encoding='utf-8'))
        assert invoked['module'] == 'train_ppo_ray'
        assert '--colocate_all_models' in invoked['args']
        assert 'group_norm' in invoked['args']
        assert '--lora_rank' in invoked['args']
        assert (out_root / 'actor' / 'adapter_model.safetensors').read_bytes() == b'openrlhf-lora-weights'
    finally:
        host.close()


def test_openrlhf_cli_dpo_and_policy_authorization(tmp_path: Path):
    host, refs = _make_host_and_assets(tmp_path, 'openrlhf-dpo-cli')
    try:
        fixture_ref = host.artifacts.add_path(_make_openrlhf_fixture(tmp_path))
        adapter = training_adapter_from_config({
            'adapter': 'openrlhf',
            'version': '0.11.2',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
        })
        policy = TrainingRecipePolicy(
            base_recipe={'algorithm': 'dpo', 'execution_mode': 'cli', 'beta': 0.1, 'learning_rate': 5e-6},
            mutable_fields=('/beta', '/learning_rate'),
        )
        plan = prepare_training_request(
            adapter,
            policy=policy,
            changes={'/beta': 0.2},
            model=refs['model'],
            data=refs['dpo'],
            artifacts=host.artifacts,
        )
        adapter.validate_authorized_recipe(plan, policy.apply({'/beta': 0.2}), artifacts=host.artifacts)
        bound = replace(plan, inputs={**plan.input_refs(), 'fixture': fixture_ref})
        result = adapter.train(bound, service=host.agent_context().train, artifacts=host.artifacts)
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        invoked = json.loads((out_root / 'invoked.json').read_text(encoding='utf-8'))
        assert '--beta' in invoked['args'] and '0.2' in invoked['args']
        assert (out_root / 'model.safetensors').read_bytes() == b'openrlhf-dpo-full'
    finally:
        host.close()


@pytest.mark.parametrize('bad_flag', [
    '--pretrain=/tmp/evil',
    '--prompt_data',
    '--save_path',
    '--use_wandb',
    '--push_to_hub',
])
def test_openrlhf_refuses_managed_cli_flags(tmp_path: Path, bad_flag: str):
    host, refs = _make_host_and_assets(tmp_path, 'openrlhf-refuse-flag')
    try:
        adapter = training_adapter_from_config({
            'adapter': 'openrlhf',
            'version': '0.11.2',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        })
        recipe = {
            'algorithm': 'dpo',
            'cli_args': [bad_flag],
        }
        with pytest.raises(TrainingInputError, match='cannot rebind managed flag'):
            adapter.prepare(model=refs['model'], data=refs['dpo'], recipe=recipe, artifacts=host.artifacts)
    finally:
        host.close()


def test_openrlhf_refuses_dpo_without_preference_columns(tmp_path: Path):
    host, refs = _make_host_and_assets(tmp_path, 'openrlhf-dpo-bad-data')
    try:
        adapter = training_adapter_from_config({
            'adapter': 'openrlhf',
            'version': '0.11.2',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
        })
        with pytest.raises(TrainingInputError, match='requires chosen and rejected columns'):
            adapter.prepare(model=refs['model'], data=refs['prompts'], recipe={'algorithm': 'dpo'}, artifacts=host.artifacts)
    finally:
        host.close()


def test_rl_container_helpers_reward_rules_and_dataset_loading(tmp_path: Path):
    from multivac_rsi_trainers_builtin.rl_contract import RL_CONTAINER_HELPERS
    ns: dict[str, object] = {}
    exec(RL_CONTAINER_HELPERS, ns)

    # Test all 5 builtin reward rules
    exact = ns['_build_reward_fn']({'kind': 'builtin', 'rule': 'exact_match', 'positive_reward': 1.0, 'negative_reward': 0.0})
    assert exact('q', '2', {'ground_truth': '2'}) == 1.0
    assert exact('q', '3', {'ground_truth': '2'}) == 0.0

    boxed = ns['_build_reward_fn']({'kind': 'builtin', 'rule': 'boxed_math'})
    assert boxed('q', 'The answer is \\boxed{42}.', {'ground_truth': '42'}) == 1.0
    assert boxed('q', 'The answer is \\boxed{41}.', {'ground_truth': '42'}) == 0.0

    substr = ns['_build_reward_fn']({'kind': 'builtin', 'rule': 'substring_match'})
    assert substr('q', 'result is 4!', {'ground_truth': '4'}) == 1.0

    kw = ns['_build_reward_fn']({'kind': 'builtin', 'rule': 'keyword_match', 'keywords': ['PASS', 'OK']})
    assert kw('q', 'status: OK', {}) == 1.0
    assert kw('q', 'status: FAIL', {}) == 0.0

    length = ns['_build_reward_fn']({'kind': 'builtin', 'rule': 'length_target', 'target_tokens': 4})
    assert length('q', 'one two three four', {}) == pytest.approx(1.0)
    assert length('q', 'one two', {}) == pytest.approx(0.5)

    # Test custom function reward
    reward_py = tmp_path / 'custom_rw.py'
    reward_py.write_text('def score_it(p, c, r):\n    return 0.75 if "ok" in c else -0.25\n', encoding='utf-8')
    fn_rw = ns['_build_reward_fn']({'kind': 'function', 'path': str(reward_py), 'function': 'score_it'})
    assert fn_rw('p', 'all ok', {}) == 0.75
    assert fn_rw('p', 'nope', {}) == -0.25

    # Test content-based _load_rl_rows without suffix (like default /job/training/inputs/data)
    no_ext = tmp_path / 'data'
    no_ext.write_text('{"prompt": "p1", "ground_truth": "1"}\n{"prompt": "p2", "ground_truth": "2"}\n', encoding='utf-8')
    rows = ns['_load_rl_rows'](str(no_ext))
    assert len(rows) == 2 and rows[0]['prompt'] == 'p1'

    # Test _strip_output_symlinks removes file and directory symlinks
    out_dir = tmp_path / 'out_tree'
    sub = out_dir / 'ckpt'
    sub.mkdir(parents=True)
    (sub / 'weights.bin').write_bytes(b'ok')
    (out_dir / 'latest').symlink_to(sub)
    ns['_strip_output_symlinks'](str(out_dir))
    assert not (out_dir / 'latest').exists()
    assert (sub / 'weights.bin').is_file()


def test_verl_and_openrlhf_accept_dataset_directory_and_core_rl_plan(tmp_path: Path):
    host, refs = _make_host_and_assets(tmp_path, 'rl-dir-core')
    try:
        data_dir = tmp_path / 'prompt_dir'
        data_dir.mkdir()
        (data_dir / 'train.jsonl').write_text('{"prompt": "2+2?", "ground_truth": "4"}\n', encoding='utf-8')
        dir_ref = host.artifacts.add_path(data_dir)

        for adapter_name, version in (('verl', '0.9.1'), ('openrlhf', '0.11.2')):
            adapter = training_adapter_from_config({
                'adapter': adapter_name,
                'version': version,
                'lease': {'image': 'gpu-label', 'gpu': 1, 'cpu': 4, 'mem_gb': 16, 'timeout_s': 600},
            })
            recipe = {
                'algorithm': 'grpo',
                'execution_mode': 'core_rl',
                'lora': {'r': 8, 'alpha': 16},
                'reward': {'kind': 'builtin', 'rule': 'substring_match'},
                'resources': {'actor_gpus': 1, 'colocate': True, 'rollout_engine': 'hf'},
                'max_steps': 2,
                'group_size': 2,
            }
            plan = adapter.prepare(model=refs['model'], data=dir_ref, recipe=recipe, artifacts=host.artifacts)
            assert plan.input_paths == {}
            assert plan.metadata['rl_contract']['execution_mode'] == 'core_rl'
            assert plan.metadata['rl_contract']['prompt_dataset']['kind'] == 'directory'
            assert plan.metadata['output_format'] == 'peft-adapter'
            adapter.validate_plan(plan, artifacts=host.artifacts)
    finally:
        host.close()


def test_verl_and_openrlhf_reject_mismatched_output_shape(tmp_path: Path):
    host, refs = _make_host_and_assets(tmp_path, 'rl-bad-output')
    try:
        # Stub writes full weights when recipe asked for peft-adapter
        bad_verl = _make_verl_fixture(tmp_path)
        (bad_verl / 'verl' / 'trainer' / 'main_ppo.py').write_text(
            'import pathlib, sys\n'
            'kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)\n'
            'out = pathlib.Path(kv["trainer.default_local_dir"]); out.mkdir(parents=True, exist_ok=True)\n'
            '(out / "config.json").write_text("{}")\n'
            '(out / "model.safetensors").write_bytes(b"wrong-shape")\n',
            encoding='utf-8',
        )
        fixture_ref = host.artifacts.add_path(bad_verl)
        adapter = training_adapter_from_config({
            'adapter': 'verl',
            'version': '0.9.1',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
        })
        plan = adapter.prepare(
            model=refs['model'],
            data=refs['prompts'],
            recipe={
                'algorithm': 'grpo',
                'execution_mode': 'cli',
                'lora': {'r': 8},
                'reward': {'kind': 'builtin', 'rule': 'exact_match'},
            },
            artifacts=host.artifacts,
        )
        bound = replace(plan, inputs={**plan.input_refs(), 'fixture': fixture_ref})
        with pytest.raises(ValueError, match='missing adapter_config.json'):
            adapter.train(bound, service=host.agent_context().train, artifacts=host.artifacts)
    finally:
        host.close()
