"""Wave 2 RL adapters (slime, dare, roll) Unified RL Contract & protocol tests."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)
from multivac_rsi.training import TrainingInputError, TrainingPlan, TrainingRecipePolicy, prepare_training_request
from multivac_rsi.training_runtime import default_training_registry, training_adapter_from_config
from multivac_rsi_trainers_builtin.rl_contract import RL_CONTRACT_VERSION


SLIME_STUB = '''import json, pathlib, sys
args = sys.argv[1:]
out = pathlib.Path(args[args.index("--save") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": "slime.train", "args": args}))
(out / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}))
(out / "adapter_model.safetensors").write_bytes(b"slime-lora-weights")
(out / "latest").symlink_to(out / "adapter_config.json")
(out / "rl_metrics.json").write_text(json.dumps({"steps": 2, "final_loss": -0.08, "mean_reward": 0.5, "mean_kl": 0.03}))
'''

DARE_STUB = '''import json, pathlib, sys
kv = dict(item.split("=", 1) for item in sys.argv[1:] if "=" in item)
out = pathlib.Path(kv["trainer.default_local_dir"])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": "dare_verl", "kv": kv}, sort_keys=True))
(out / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8}))
(out / "adapter_model.safetensors").write_bytes(b"dare-lora-weights")
(out / "rl_metrics.json").write_text(json.dumps({"steps": 2, "final_loss": 0.001, "mean_reward": 0.5, "mean_kl": 0.01}))
'''

ROLL_STUB = '''import json, pathlib, sys
args = sys.argv[1:]
cfg_dir = pathlib.Path(args[args.index("--config_path") + 1])
cfg_name = args[args.index("--config_name") + 1]
cfg = json.loads((cfg_dir / cfg_name).read_text(encoding="utf-8"))
out = pathlib.Path(cfg["output_dir"])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": "roll.pipeline", "cfg": cfg}, sort_keys=True))
(out / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": cfg.get("lora_rank", 8)}))
(out / "adapter_model.safetensors").write_bytes(b"roll-lora-weights")
(out / "rl_metrics.json").write_text(json.dumps({"steps": 1, "final_loss": -0.04, "mean_reward": 0.6, "mean_kl": 0.02}))
'''


def _make_host(tmp_path: Path, name: str):
    task = TaskSpec(
        task_id=name,
        run_id=name,
        goal='Verify Wave 2 RL adapter contract',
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
    (model / 'model.safetensors').write_bytes(b'base')
    prompts = tmp_path / 'prompts.jsonl'
    prompts.write_text('{"prompt": "Solve 2+2", "ground_truth": "4"}\n', encoding='utf-8')
    reward_py = tmp_path / 'reward.py'
    reward_py.write_text('def compute_score(p, c, r):\n    return 1.0\n', encoding='utf-8')
    refs = {
        'model': host.artifacts.add_path(model),
        'prompts': host.artifacts.add_path(prompts),
        'reward': host.artifacts.add_path(reward_py),
    }
    return host, refs


def test_wave2_rl_entry_points_registered():
    names = set(default_training_registry().names('training'))
    assert {'slime', 'dare', 'roll', 'verl', 'openrlhf'} <= names


def test_slime_cli_grpo_with_symlink_strip_and_policy(tmp_path: Path):
    host, refs = _make_host(tmp_path, 'slime-cli')
    try:
        fixture = tmp_path / 'slime_fix'
        (fixture / 'slime').mkdir(parents=True)
        (fixture / 'slime' / '__init__.py').write_text('__version__ = "0.4.0"\n')
        (fixture / 'slime' / 'train.py').write_text(SLIME_STUB, encoding='utf-8')
        meta = fixture / 'slime-0.4.0.dist-info'
        meta.mkdir()
        (meta / 'METADATA').write_text('Metadata-Version: 2.1\nName: slime\nVersion: 0.4.0\n')
        fix_ref = host.artifacts.add_path(fixture)

        adapter = training_adapter_from_config({
            'adapter': 'slime',
            'version': '0.4.0',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
            'required_algorithms': ['grpo', 'gspo'],
        })
        policy = TrainingRecipePolicy(
            base_recipe={
                'algorithm': 'grpo',
                'execution_mode': 'cli',
                'lora': {'r': 8, 'alpha': 16},
                'reward': {'kind': 'builtin', 'rule': 'boxed_math'},
                'resources': {'rollout_engine': 'sglang', 'colocate': True},
                'learning_rate': 1e-5,
            },
            mutable_fields=('/learning_rate',),
        )
        plan = prepare_training_request(
            adapter, policy=policy, changes={'/learning_rate': 2e-5},
            model=refs['model'], data=refs['prompts'], artifacts=host.artifacts,
        )
        assert plan.metadata['rl_contract_version'] == RL_CONTRACT_VERSION
        assert TrainingPlan.from_dict(plan.to_dict()).sha256 == plan.sha256
        adapter.validate_authorized_recipe(plan, policy.apply({'/learning_rate': 2e-5}), artifacts=host.artifacts)

        result = adapter.train(
            replace(plan, inputs={**plan.input_refs(), 'fixture': fix_ref}),
            service=host.agent_context().train,
            artifacts=host.artifacts,
        )
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        assert not (out_root / 'latest').exists()
        invoked = json.loads((out_root / 'invoked.json').read_text())
        assert '--colocate' in invoked['args'] and 'grpo' in invoked['args']
        assert (out_root / 'adapter_model.safetensors').read_bytes() == b'slime-lora-weights'
    finally:
        host.close()


def test_dare_cli_bgpo_diffusion_family_and_refusals(tmp_path: Path):
    host, refs = _make_host(tmp_path, 'dare-cli')
    try:
        fixture = tmp_path / 'dare_fix'
        (fixture / 'verl' / 'trainer').mkdir(parents=True)
        (fixture / 'verl' / '__init__.py').write_text('')
        (fixture / 'verl' / 'trainer' / '__init__.py').write_text('')
        (fixture / 'verl' / 'trainer' / 'main_ppo.py').write_text(DARE_STUB, encoding='utf-8')
        fix_ref = host.artifacts.add_path(fixture)

        adapter = training_adapter_from_config({
            'adapter': 'dare',
            'version': 'a464293a',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
            'required_algorithms': ['bgpo', 'mdpo'],
        })
        with pytest.raises(TrainingInputError, match='diffusion_family'):
            adapter.prepare(
                model=refs['model'], data=refs['prompts'],
                recipe={'algorithm': 'bgpo', 'diffusion_family': 'invalid', 'reward': {'kind': 'builtin', 'rule': 'exact_match'}},
                artifacts=host.artifacts,
            )
        plan = adapter.prepare(
            model=refs['model'],
            data=refs['prompts'],
            recipe={
                'algorithm': 'bgpo',
                'execution_mode': 'cli',
                'diffusion_family': 'llada',
                'lora': {'r': 8, 'alpha': 16},
                'reward': {'kind': 'function', 'path': '{input:reward}', 'function': 'compute_score'},
            },
            artifacts=host.artifacts,
        )
        result = adapter.train(
            replace(plan, inputs={**plan.input_refs(), 'reward': refs['reward'], 'fixture': fix_ref}),
            service=host.agent_context().train,
            artifacts=host.artifacts,
        )
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        invoked = json.loads((out_root / 'invoked.json').read_text())
        assert invoked['kv']['algorithm.adv_estimator'] == 'bgpo'
        assert invoked['kv']['+dare.diffusion_family'] == 'llada'
        assert (out_root / 'adapter_model.safetensors').read_bytes() == b'dare-lora-weights'
    finally:
        host.close()


def test_roll_cli_rlvr_and_managed_pipeline_key_refusal(tmp_path: Path):
    host, refs = _make_host(tmp_path, 'roll-cli')
    try:
        fixture = tmp_path / 'roll_fix'
        (fixture / 'roll' / 'pipeline' / 'rlvr').mkdir(parents=True)
        (fixture / 'roll' / '__init__.py').write_text('__version__ = "0.3.0"\n')
        (fixture / 'roll' / 'pipeline' / '__init__.py').write_text('')
        (fixture / 'roll' / 'pipeline' / 'rlvr' / '__init__.py').write_text('')
        (fixture / 'roll' / 'pipeline' / 'rlvr' / 'rlvr_pipeline.py').write_text(ROLL_STUB, encoding='utf-8')
        meta = fixture / 'roll-0.3.0.dist-info'
        meta.mkdir()
        (meta / 'METADATA').write_text('Metadata-Version: 2.1\nName: roll\nVersion: 0.3.0\n')
        fix_ref = host.artifacts.add_path(fixture)

        adapter = training_adapter_from_config({
            'adapter': 'roll',
            'version': '0.3.0',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
            'required_algorithms': ['rlvr', 'agentic'],
        })
        with pytest.raises(TrainingInputError, match='cannot rebind managed keys'):
            adapter.prepare(
                model=refs['model'], data=refs['prompts'],
                recipe={'algorithm': 'rlvr', 'reward': {'kind': 'builtin', 'rule': 'exact_match'}, 'pipeline_config': {'pretrain': '/tmp/evil'}},
                artifacts=host.artifacts,
            )
        plan = adapter.prepare(
            model=refs['model'],
            data=refs['prompts'],
            recipe={
                'algorithm': 'rlvr',
                'execution_mode': 'cli',
                'lora': {'r': 8, 'alpha': 16},
                'reward': {'kind': 'builtin', 'rule': 'boxed_math'},
                'resources': {'rollout_engine': 'vllm', 'colocate': True},
            },
            artifacts=host.artifacts,
        )
        result = adapter.train(
            replace(plan, inputs={**plan.input_refs(), 'fixture': fix_ref}),
            service=host.agent_context().train,
            artifacts=host.artifacts,
        )
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        invoked = json.loads((out_root / 'invoked.json').read_text())
        assert invoked['cfg']['exp_name'] == 'roll_rlvr'
        assert invoked['cfg']['lora_rank'] == 8
        assert (out_root / 'adapter_model.safetensors').read_bytes() == b'roll-lora-weights'
    finally:
        host.close()


NEMO_RL_STUB = '''import json, pathlib, sys
args = sys.argv[1:]
cfg_path = pathlib.Path(args[args.index("--config") + 1])
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
out = pathlib.Path(cfg["checkpointing"]["checkpoint_dir"])
out.mkdir(parents=True, exist_ok=True)
(out / "invoked.json").write_text(json.dumps({"module": "nemo_rl.algorithms.grpo", "cfg": cfg, "args": args}, sort_keys=True))
(out / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": cfg["policy"]["lora"]["r"]}))
(out / "adapter_model.safetensors").write_bytes(b"nemo-rl-lora-weights")
(out / "rl_metrics.json").write_text(json.dumps({"steps": 1, "final_loss": -0.02, "mean_reward": 0.5, "mean_kl": 0.01}))
'''


def test_nemo_rl_cli_grpo_and_managed_hydra_refusal(tmp_path: Path):
    host, refs = _make_host(tmp_path, 'nemo-rl-cli')
    try:
        fixture = tmp_path / 'nemo_fix'
        (fixture / 'nemo_rl' / 'algorithms').mkdir(parents=True)
        (fixture / 'nemo_rl' / '__init__.py').write_text('__version__ = "0.5.0"\n')
        (fixture / 'nemo_rl' / 'algorithms' / '__init__.py').write_text('')
        (fixture / 'nemo_rl' / 'algorithms' / 'grpo.py').write_text(NEMO_RL_STUB, encoding='utf-8')
        meta = fixture / 'nemo_rl-0.5.0.dist-info'
        meta.mkdir()
        (meta / 'METADATA').write_text('Metadata-Version: 2.1\nName: nemo-rl\nVersion: 0.5.0\n')
        fix_ref = host.artifacts.add_path(fixture)

        assert 'nemo_rl' in set(default_training_registry().names('training'))
        adapter = training_adapter_from_config({
            'adapter': 'nemo_rl',
            'version': '0.5.0',
            'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'env': {'PYTHONPATH': '{input:fixture}'},
            'required_algorithms': ['grpo', 'dpo'],
        })
        with pytest.raises(TrainingInputError, match='cannot rebind managed key'):
            adapter.prepare(
                model=refs['model'], data=refs['prompts'],
                recipe={
                    'algorithm': 'grpo',
                    'reward': {'kind': 'builtin', 'rule': 'exact_match'},
                    'hydra_overrides': ['policy.model_name=/tmp/evil'],
                },
                artifacts=host.artifacts,
            )
        plan = adapter.prepare(
            model=refs['model'],
            data=refs['prompts'],
            recipe={
                'algorithm': 'grpo',
                'execution_mode': 'cli',
                'lora': {'r': 8, 'alpha': 16},
                'reward': {'kind': 'builtin', 'rule': 'boxed_math'},
                'resources': {'rollout_engine': 'hf', 'colocate': True},
            },
            artifacts=host.artifacts,
        )
        result = adapter.train(
            replace(plan, inputs={**plan.input_refs(), 'fixture': fix_ref}),
            service=host.agent_context().train,
            artifacts=host.artifacts,
        )
        assert result.ok
        out_root = host.artifacts.resolve(result.candidate.artifacts[0])
        invoked = json.loads((out_root / 'invoked.json').read_text())
        assert invoked['cfg']['algorithm'] == 'grpo'
        assert invoked['cfg']['logger']['wandb_enabled'] is False
        assert (out_root / 'adapter_model.safetensors').read_bytes() == b'nemo-rl-lora-weights'
    finally:
        host.close()


def test_dare_core_rl_signature_contract_matches_dllm_core_algos():
    """Guard against signature drift on DARE a464293a dllm_core_algos."""
    from multivac_rsi_trainers_builtin.dare import _DARE_RUN
    assert "attn_1d = torch.ones(gen_ids.shape[1], dtype=torch.long, device=device)" in _DARE_RUN
    assert "fwd_fn(gen_ids, attn_1d, prompt_len, p=0.15, MASK_TOKEN_ID=mask_token_id)" in _DARE_RUN
    assert "old_l_theta=old_log_probs" in _DARE_RUN
    assert "l_theta=new_log_probs" in _DARE_RUN
    assert "ref_l_theta=ref_log_probs" in _DARE_RUN


def test_roll_core_rl_bypasses_network_probe_for_local_model_dir():
    """Guard against ROLL download_model() external network socket probe in offline pods."""
    from multivac_rsi_trainers_builtin.roll import _ROLL_RUN
    assert 'if os.path.isdir(recipe["model_path"]) and hasattr(roll_mp, "download_model"):' in _ROLL_RUN
    assert "roll_mp.download_model = lambda path, *a, **k: path" in _ROLL_RUN
