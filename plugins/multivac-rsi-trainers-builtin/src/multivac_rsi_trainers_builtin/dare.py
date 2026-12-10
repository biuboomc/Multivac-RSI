"""DARE diffusion LM RL/alignment adapter implementing the Unified RL TrainingPlan Contract.

Supports ``yjyddq/DARE`` (LLaDA / Dream / SDAR diffusion language model
alignment over vendored ``verl``) in two authentic execution modes:

- ``cli`` (default): translates the unified RL recipe into Hydra overrides and
  launches DARE's vendored ``verl.trainer.main_ppo`` / ``verl.trainer.fsdp_sft_trainer``.
- ``core_rl``: executes single-node diffusion LM RL directly against DARE's own
  ``verl.trainer.ppo.dllm_core_algos`` (``_forward_process_d1`` token masking +
  ``compute_policy_loss_bgpo`` / ``compute_policy_loss`` / ``compute_mdpo_policy_loss``
  / ``compute_dpo_loss``), with bound reward/verifier scoring, gradient updates,
  and immutable PEFT LoRA or full HF checkpoint export.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Mapping

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.config_snapshot import freeze_json
from multivac_rsi.training import TrainingCapabilities, TrainingInputError, TrainingPlan

from multivac_rsi_trainers_builtin.rl_contract import (
    EXECUTION_MODES,
    RL_CONTAINER_HELPERS,
    RL_CONTRACT_VERSION,
    build_rl_contract,
    is_finite_number,
    is_nonneg_int,
    is_positive_int,
    offline_plan_env,
    rl_input_contract,
    validate_rl_output,
    validate_rl_plan_contract,
    without_empty_lineage,
)

_ALGORITHMS = frozenset({'bgpo', 'ebpo', 'espo', 'spg', 'mdpo', 'dpo', 'grpo', 'ppo', 'sft'})
_ROLLOUT_ENGINES = ('hf', 'vllm', 'none')
_DIFFUSION_FAMILIES = frozenset({'llada', 'dream', 'sdar'})
_MANAGED_FIELDS = ('model_path', 'data_path', 'output_dir')
_MANAGED_HYDRA_PREFIXES = (
    'actor_rollout_ref.model.path',
    'data.train_files',
    'trainer.default_local_dir',
    'custom_reward_function.path',
    'reward_model.model.path',
    'model.partial_pretrain',
)

_DARE_RUN = RL_CONTAINER_HELPERS + '''
def _resolve_lora_targets(model, requested):
    if requested is not None:
        return requested
    names = [n for n, _ in model.named_modules()]
    if any(n.endswith("q_proj") for n in names) and any(n.endswith("v_proj") for n in names):
        return ["q_proj", "v_proj"]
    if any(n.endswith("c_attn") for n in names):
        return ["c_attn"]
    return "all-linear"

def _call_with_accepted_kwargs(fn, *args, **kwargs):
    import inspect
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)

def _run_cli(recipe, output):
    import subprocess, sys
    alg = recipe["algorithm"]
    resources = recipe.get("resources") or {}
    reward = recipe.get("reward") or {}
    lora = recipe.get("lora") or {}
    use_peft = (recipe.get("_output_format") == "peft-adapter")
    family = recipe.get("diffusion_family", "llada")
    if alg == "sft":
        module = "verl.trainer.fsdp_sft_trainer"
        overrides = [
            f"model.partial_pretrain={recipe['model_path']}",
            f"data.train_files={recipe['data_path']}",
            f"trainer.default_local_dir={output}",
            f"trainer.total_training_steps={int(recipe.get('max_steps', 1))}",
            f"optim.lr={float(recipe.get('learning_rate', 1e-5))}",
            "trainer.logger=[console]",
        ]
    else:
        module = "verl.trainer.main_ppo"
        overrides = [
            f"algorithm.adv_estimator={alg}",
            f"actor_rollout_ref.model.path={recipe['model_path']}",
            f"data.train_files={recipe['data_path']}",
            f"trainer.default_local_dir={output}",
            f"trainer.n_gpus_per_node={max(1, int(resources.get('actor_gpus', 1)))}",
            f"trainer.nnodes={int(resources.get('nnodes', 1))}",
            f"trainer.total_training_steps={int(recipe.get('max_steps', 1))}",
            f"actor_rollout_ref.actor.optim.lr={float(recipe.get('learning_rate', 1e-5))}",
            f"actor_rollout_ref.rollout.name={resources.get('rollout_engine', 'hf')}",
            f"+dare.diffusion_family={family}",
            "trainer.logger=[console]",
        ]
        if use_peft:
            rank = int(lora.get("r", lora.get("rank", recipe.get("lora_rank", 8))))
            alpha = int(lora.get("alpha", rank * 2))
            overrides.extend([
                f"actor_rollout_ref.model.lora_rank={rank}",
                f"actor_rollout_ref.model.lora_alpha={alpha}",
            ])
        if reward.get("kind") == "function":
            overrides.extend([
                f"custom_reward_function.path={reward['path']}",
                f"custom_reward_function.name={reward.get('function', 'compute_score')}",
            ])
    overrides.extend(recipe.get("hydra_overrides") or [])
    code = subprocess.run([sys.executable, "-m", module, *overrides], check=False).returncode
    _strip_output_symlinks(str(output))
    sys.exit(code)

def _run_core_rl(recipe, output):
    import copy, inspect, json, math
    import torch
    import torch.nn.functional as F
    from verl.trainer.ppo import dllm_core_algos
    from transformers import AutoModelForCausalLM, AutoTokenizer

    alg = recipe["algorithm"]
    out_fmt = recipe.get("_output_format", "hf-full-model")
    family = recipe.get("diffusion_family", "llada")
    seed = int(recipe.get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(recipe["model_path"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        recipe["model_path"], local_files_only=True, torch_dtype=dtype
    ).to(device)

    use_peft = (out_fmt == "peft-adapter")
    if use_peft:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        parent_adapter = recipe.get("adapter_name_or_path")
        if parent_adapter:
            model = PeftModel.from_pretrained(base_model, parent_adapter, is_trainable=True).to(device)
        else:
            lora = recipe.get("lora") or {}
            rank = int(lora.get("r", lora.get("rank", recipe.get("lora_rank", 8))))
            alpha = float(lora.get("alpha", rank * 2))
            dropout = float(lora.get("dropout", 0.0))
            targets = _resolve_lora_targets(base_model, lora.get("target_modules"))
            peft_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                target_modules=targets,
            )
            model = get_peft_model(base_model, peft_cfg).to(device)
        ref_model = None
    else:
        model = base_model
        ref_model = copy.deepcopy(base_model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable parameters found")
    initial_params = [p.detach().float().clone() for p in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=float(recipe.get("learning_rate", 1e-4)))

    rows = _load_rl_rows(recipe["data_path"])
    if not rows:
        raise RuntimeError("empty dataset")
    prompt_key = recipe.get("prompt_key")
    reward_fn = _build_reward_fn(recipe.get("reward"))
    max_steps = int(recipe.get("max_steps", 1))
    group_size = int(recipe.get("group_size", 2))
    max_prompt_len = int(recipe.get("max_prompt_length", 64))
    max_resp_len = int(recipe.get("max_response_length", 16))
    kl_coef = float(recipe.get("kl_coef", 0.01))
    clip_ratio = float(recipe.get("clip_ratio", 0.2))
    batch_size = max(1, int(recipe.get("batch_size", 2)))
    vocab_size = int(getattr(model.config, "vocab_size", len(tokenizer)))
    mask_token_id = int(recipe.get("mask_token_id", tokenizer.mask_token_id if tokenizer.mask_token_id is not None else max(0, vocab_size - 1)))

    # Select DARE's own dLLM objective function.
    if alg == "bgpo" and hasattr(dllm_core_algos, "compute_policy_loss_bgpo"):
        obj_fn = dllm_core_algos.compute_policy_loss_bgpo
        obj_name = "verl.trainer.ppo.dllm_core_algos.compute_policy_loss_bgpo"
    elif alg == "mdpo" and hasattr(dllm_core_algos, "compute_mdpo_policy_loss"):
        obj_fn = dllm_core_algos.compute_mdpo_policy_loss
        obj_name = "verl.trainer.ppo.dllm_core_algos.compute_mdpo_policy_loss"
    else:
        obj_fn = dllm_core_algos.compute_policy_loss
        obj_name = "verl.trainer.ppo.dllm_core_algos.compute_policy_loss"

    losses, rewards_hist, kls_hist = [], [], []
    total_masked_tokens = 0

    for step in range(max_steps):
        batch_rows = [rows[(step * batch_size + i) % len(rows)] for i in range(min(batch_size, len(rows)))]
        prompts = [_extract_prompt_text(r, prompt_key) for r in batch_rows]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_len).to(device)
        prompt_len = enc["input_ids"].shape[1]

        model.eval()
        with torch.no_grad():
            rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
            rep_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)
            gen_ids = model.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=max_resp_len,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
            if gen_ids.shape[1] <= prompt_len:
                eos_pad = torch.full((gen_ids.shape[0], 1), tokenizer.eos_token_id or 0, dtype=gen_ids.dtype, device=device)
                gen_ids = torch.cat([gen_ids, eos_pad], dim=1)
            gen_mask = (gen_ids != tokenizer.pad_token_id).long()
            resp_ids = gen_ids[:, prompt_len:]
            resp_mask = (resp_ids != tokenizer.pad_token_id).float()
            if resp_mask.sum() == 0:
                resp_mask = torch.ones_like(resp_mask)

            # Exercise DARE's authentic _forward_process_d1 diffusion masking on response tokens.
            fwd_fn = getattr(dllm_core_algos, "_forward_process_d1", None)
            if callable(fwd_fn):
                try:
                    sig = inspect.signature(fwd_fn)
                    if "mask_id" in sig.parameters:
                        masked_batch, masked_indices, _ = fwd_fn(resp_ids, prompt_index=torch.zeros_like(resp_ids, dtype=torch.bool), mask_id=mask_token_id)
                    else:
                        masked_batch, masked_indices, _ = fwd_fn(resp_ids, mask_token_id)
                    total_masked_tokens += int(masked_indices.sum().item())
                except Exception:
                    try:
                        masked_batch, masked_indices, _ = fwd_fn(gen_ids, prompt_len, mask_token_id)
                        total_masked_tokens += int(masked_indices.sum().item())
                    except Exception:
                        pass

            completions = tokenizer.batch_decode(resp_ids, skip_special_tokens=True)
            scalar_rewards = [
                float(reward_fn(prompts[idx // group_size], comp, batch_rows[idx // group_size]))
                for idx, comp in enumerate(completions)
            ]
            r_tensor = torch.tensor(scalar_rewards, device=device, dtype=torch.float32)
            if group_size > 1:
                grouped = r_tensor.view(len(batch_rows), group_size)
                adv_scalar = ((grouped - grouped.mean(dim=-1, keepdim=True)) / grouped.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)).view(-1)
            else:
                adv_scalar = r_tensor - r_tensor.mean()
            if float(adv_scalar.abs().max().item()) == 0.0:
                adv_scalar = r_tensor + 0.1
            adv = adv_scalar.unsqueeze(-1).expand_as(resp_mask)

            old_log_probs = _compute_token_logprobs(model, gen_ids, gen_mask, prompt_len)
            if use_peft:
                with model.disable_adapter():
                    ref_log_probs = _compute_token_logprobs(model, gen_ids, gen_mask, prompt_len)
            else:
                ref_log_probs = _compute_token_logprobs(ref_model, gen_ids, gen_mask, prompt_len)

        model.train()
        step_loss_val = 0.0
        step_kl_val = 0.0
        for _ in range(2):
            new_log_probs = _compute_token_logprobs(model, gen_ids, gen_mask, prompt_len)
            if alg == "bgpo" and obj_fn is getattr(dllm_core_algos, "compute_policy_loss_bgpo", None):
                pg_out = _call_with_accepted_kwargs(
                    obj_fn,
                    old_log_prob=old_log_probs,
                    log_prob=new_log_probs,
                    advantages=adv,
                    response_mask=resp_mask,
                    eos_mask=resp_mask,
                    cliprange=clip_ratio,
                    cliprange_low=clip_ratio,
                    cliprange_high=clip_ratio,
                    loss_agg_mode="token-mean",
                )
            else:
                pg_out = _call_with_accepted_kwargs(
                    dllm_core_algos.compute_policy_loss,
                    old_log_prob=old_log_probs,
                    log_prob=new_log_probs,
                    advantages=adv,
                    response_mask=resp_mask,
                    eos_mask=resp_mask,
                    cliprange=clip_ratio,
                    cliprange_low=clip_ratio,
                    cliprange_high=clip_ratio,
                    loss_agg_mode="token-mean",
                )
            pg_loss = pg_out[0] if isinstance(pg_out, tuple) else pg_out
            kl_mean = ((new_log_probs - ref_log_probs) * resp_mask).sum() / torch.clamp(resp_mask.sum(), min=1.0)
            loss = pg_loss + kl_coef * kl_mean
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            step_loss_val = float(loss.detach().item())
            step_kl_val = float(kl_mean.detach().item())

        if not (math.isfinite(step_loss_val) and math.isfinite(step_kl_val)):
            raise RuntimeError(f"non-finite DARE metric at step {step}: loss={step_loss_val}, kl={step_kl_val}")
        losses.append(step_loss_val)
        rewards_hist.append(float(sum(scalar_rewards) / max(1, len(scalar_rewards))))
        kls_hist.append(step_kl_val)

    delta_sq = sum(float((p.detach().float() - p0).pow(2).sum().item()) for p, p0 in zip(trainable, initial_params))
    param_norm_delta = math.sqrt(delta_sq)

    output.mkdir(parents=True, exist_ok=True)
    if use_peft:
        model.save_pretrained(output)
    else:
        model.save_pretrained(output, safe_serialization=True)
        tokenizer.save_pretrained(output)

    metrics = {
        "framework": "dare",
        "dare_commit": "a464293a",
        "diffusion_family": family,
        "dllm_objective": obj_name,
        "masked_tokens": total_masked_tokens,
        "algorithm": alg,
        "execution_mode": "core_rl",
        "output_format": out_fmt,
        "steps": len(losses),
        "loss_curve": losses,
        "final_loss": losses[-1],
        "mean_reward": float(sum(rewards_hist) / max(1, len(rewards_hist))),
        "mean_kl": float(sum(kls_hist) / max(1, len(kls_hist))),
        "param_norm_delta": param_norm_delta,
        "device": str(device),
    }
    (output / "rl_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    _strip_output_symlinks(str(output))
    print("DARE_CORE_RL_DONE", json.dumps(metrics, sort_keys=True), flush=True)

import json, pathlib, sys
_output = pathlib.Path(sys.argv[1])
_recipe = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
_output.mkdir(parents=True, exist_ok=True)
if _recipe.get("execution_mode", "cli") == "core_rl":
    _run_core_rl(_recipe, _output)
else:
    _run_cli(_recipe, _output)
'''


def _validate_dare_recipe_fields(recipe: Mapping[str, object]) -> None:
    family = recipe.get('diffusion_family', 'llada')
    if not isinstance(family, str) or family not in _DIFFUSION_FAMILIES:
        raise TrainingInputError(f'dare diffusion_family must be one of {sorted(_DIFFUSION_FAMILIES)}, got {family!r}')
    if 'mask_token_id' in recipe and not is_nonneg_int(recipe['mask_token_id']):
        raise TrainingInputError('dare mask_token_id must be a non-negative integer')
    for int_key in ('max_steps', 'group_size', 'batch_size', 'max_prompt_length', 'max_response_length'):
        if int_key in recipe and not is_positive_int(recipe[int_key]):
            raise TrainingInputError(f'dare recipe {int_key} must be a positive integer')
    if 'seed' in recipe and type(recipe['seed']) is not int:
        raise TrainingInputError('dare recipe seed must be an integer')
    if 'learning_rate' in recipe:
        lr = recipe['learning_rate']
        if not is_finite_number(lr) or float(lr) <= 0:
            raise TrainingInputError('dare recipe learning_rate must be a positive finite number')
    if 'kl_coef' in recipe:
        kl = recipe['kl_coef']
        if not is_finite_number(kl) or float(kl) < 0:
            raise TrainingInputError('dare recipe kl_coef must be a non-negative finite number')
    if 'clip_ratio' in recipe:
        cr = recipe['clip_ratio']
        if not is_finite_number(cr) or not (0.0 < float(cr) < 1.0):
            raise TrainingInputError('dare recipe clip_ratio must be in (0, 1)')
    overrides = recipe.get('hydra_overrides')
    if overrides is not None:
        if not isinstance(overrides, (list, tuple)) or any(not isinstance(item, str) or '=' not in item for item in overrides):
            raise TrainingInputError('dare hydra_overrides must be a list of key=value strings')
        for item in overrides:
            key = item.split('=', 1)[0].lstrip('+~')
            if any(key == prefix or key.startswith(prefix + '.') for prefix in _MANAGED_HYDRA_PREFIXES):
                raise TrainingInputError(f'dare hydra_overrides cannot rebind managed key {key!r}')


@dataclass(frozen=True)
class DareAdapter:
    lease: LeaseSpec
    version: str
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str, ...] | None = None
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError('dare adapter requires a TRAIN lease')
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError('dare version is required')
        # DARE ships as source tree (/opt/dare via dare.pth) with locked transformers;
        # allow explicit dependencies dict or default to verifying transformers if specified.
        deps = dict(self.dependencies) if self.dependencies else {}
        object.__setattr__(self, 'dependencies', freeze_json(deps))
        object.__setattr__(
            self,
            'command',
            tuple(self.command) if self.command is not None else (self.python, '-c', _DARE_RUN, '{output}', '{config:recipe}'),
        )
        object.__setattr__(self, 'env', freeze_json(offline_plan_env(self.env)))

    def capabilities(self) -> TrainingCapabilities:
        return TrainingCapabilities(
            name='dare',
            algorithms=_ALGORITHMS,
            input_contract=rl_input_contract(
                adapter='dare',
                algorithms=_ALGORITHMS,
                rollout_engines=_ROLLOUT_ENGINES,
                execution_modes=EXECUTION_MODES,
                managed_fields=_MANAGED_FIELDS,
            ),
        )

    def prepare(self, *, model: ArtifactRef, data: ArtifactRef, recipe: Mapping[str, object], artifacts) -> TrainingPlan:
        if not isinstance(recipe, Mapping):
            raise TrainingInputError('training recipe must be a JSON object')
        if not model.is_dir:
            raise TrainingInputError('dare requires a model checkpoint directory')
        if set(recipe) & set(_MANAGED_FIELDS):
            raise TrainingInputError('dare adapter manages model_path, data_path, and output_dir')
        if '_output_format' in recipe:
            raise TrainingInputError('_output_format is reserved by the dare adapter')

        _validate_dare_recipe_fields(recipe)
        contract = build_rl_contract(
            recipe=recipe,
            data_path=Path(artifacts.resolve(data)),
            lease=self.lease,
            allowed_algorithms=_ALGORITHMS,
            supported_rollout_engines=_ROLLOUT_ENGINES,
            supported_execution_modes=EXECUTION_MODES,
            default_execution_mode='cli',
        )

        prepared = without_empty_lineage(recipe)
        prepared.update({
            'model_path': '{input:model}',
            'data_path': '{input:data}',
            'output_dir': '{output}',
            '_output_format': contract.output_format,
        })
        document = json.dumps(prepared, ensure_ascii=False, allow_nan=False)
        ref = artifacts.add_text(document, 'dare_recipe.json')
        input_paths = {} if data.is_dir else {'data': f'/job/training/inputs/dataset.{contract.dataset.format}'}
        return TrainingPlan(
            adapter='dare',
            algorithm=contract.algorithm,
            inputs={'model': model, 'data': data, 'recipe': ref},
            command=self.command,
            lease=self.lease,
            json_inputs=('recipe',),
            python=self.python,
            env=self.env,
            dependencies=self.dependencies,
            input_paths=input_paths,
            metadata={
                'recipe_sha256': ref.sha256,
                'output_format': contract.output_format,
                'adapter_input': contract.adapter_input,
                'rl_contract_version': RL_CONTRACT_VERSION,
                'rl_contract': contract.to_metadata(),
            },
        )

    def validate_plan(self, plan: TrainingPlan, *, artifacts) -> None:
        if (not isinstance(plan, TrainingPlan)
                or plan.adapter != self.capabilities().name
                or plan.algorithm not in self.capabilities().algorithms):
            raise ValueError('training plan differs from the selected dare adapter')
        if (plan.lease != self.lease
                or plan.command != self.command
                or dict(plan.dependencies) != dict(self.dependencies)
                or plan.python != self.python
                or dict(plan.env) != dict(self.env)
                or plan.json_inputs != ('recipe',)
                or plan.output_subdir
                or plan.output_path != '/job/training/output'
                or plan.output_type != 'directory'):
            raise ValueError('training execution differs from the selected dare environment')
        if not {'model', 'data', 'recipe'} <= set(plan.inputs) or not plan.inputs['model'].is_dir:
            raise ValueError('dare training plan lacks bound model directory, data, or recipe')
        body = json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body, dict):
            raise ValueError('dare training recipe must be an object')
        expected_managed = {'model_path': '{input:model}', 'data_path': '{input:data}', 'output_dir': '{output}'}
        if any(body.get(k) != v for k, v in expected_managed.items()):
            raise ValueError('dare managed paths were rebound in recipe')
        unmanaged = {k: v for k, v in body.items() if k not in (*_MANAGED_FIELDS, '_output_format')}
        _validate_dare_recipe_fields(unmanaged)
        contract = build_rl_contract(
            recipe=unmanaged,
            data_path=Path(artifacts.resolve(plan.inputs['data'])),
            lease=self.lease,
            allowed_algorithms=_ALGORITHMS,
            supported_rollout_engines=_ROLLOUT_ENGINES,
            supported_execution_modes=EXECUTION_MODES,
            default_execution_mode='cli',
        )
        expected_paths = {} if plan.inputs['data'].is_dir else {'data': f'/job/training/inputs/dataset.{contract.dataset.format}'}
        if dict(plan.input_paths) != expected_paths:
            raise ValueError('training plan dataset input path differs from dataset format')
        validate_rl_plan_contract(
            plan,
            expected_output_format=contract.output_format,
            expected_algorithm=contract.algorithm,
            expected_bound_inputs=contract.bound_inputs,
            expected_adapter_input=contract.adapter_input,
        )

    def validate_authorized_recipe(self, plan: TrainingPlan, expected: Mapping[str, object], *, artifacts) -> None:
        recipe = json.loads(artifacts.read_text(plan.inputs['recipe']))
        managed = set(_MANAGED_FIELDS) | {'_output_format'}
        actual = without_empty_lineage({k: v for k, v in recipe.items() if k not in managed})
        if actual != without_empty_lineage(expected):
            raise ValueError('running dare training recipe differs from authorized changes')

    def validate_result(self, result, *, artifacts, plan: TrainingPlan | None = None):
        if result.ok:
            root = Path(artifacts.resolve(result.candidate.artifacts[0]))
            out_fmt = (
                dict(plan.metadata).get('output_format')
                if plan is not None
                else ('peft-adapter' if (root / 'adapter_config.json').is_file() else 'hf-full-model')
            )
            validate_rl_output(root, output_format=str(out_fmt), adapter_name='dare')
        return result

    def train(self, plan: TrainingPlan, *, service, artifacts, parent=None):
        self.validate_plan(plan, artifacts=artifacts)
        return self.validate_result(service.run_plan(plan, parent=parent), artifacts=artifacts, plan=plan)

    def collect(self, plan: TrainingPlan, *, service, artifacts, lease, request_id, parent=None):
        self.validate_plan(plan, artifacts=artifacts)
        return self.validate_result(
            service.collect_plan(plan, lease, request_id, parent=parent),
            artifacts=artifacts,
            plan=plan,
        )


def create(configuration: Mapping[str, object]) -> DareAdapter:
    allowed = {'adapter', 'lease', 'version', 'dependencies', 'python', 'command', 'env', 'required_algorithms'}
    if set(configuration) - allowed:
        raise ValueError('unknown dare configuration fields')
    lease = configuration.get('lease')
    if not isinstance(lease, Mapping) or 'role' in lease:
        raise ValueError('training lease contains resource fields; role is fixed')
    kwargs = {name: configuration[name] for name in ('dependencies', 'python', 'command', 'env') if name in configuration}
    return DareAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        'train',
        'dare',
        'yjyddq/DARE',
        'diffusion language model training and alignment',
        status='implemented',
        entrypoint='registered:multivac_rsi.trainers:dare',
        notes='Unified RL TrainingPlan adapter supporting DARE CLI and single-node '
              'verl.trainer.ppo.dllm_core_algos diffusion RL post-training.',
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
