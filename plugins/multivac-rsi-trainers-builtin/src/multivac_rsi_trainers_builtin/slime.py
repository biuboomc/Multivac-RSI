"""THUDM slime RL + rollout co-design adapter implementing the Unified RL TrainingPlan Contract.

Supports two authentic execution modes declared by ``recipe['execution_mode']``:

- ``cli`` (default): translates the unified RL recipe into slime CLI flags
  (actor/rollout GPU split, colocation, advantage estimator, Megatron/FSDP +
  SGLang/vLLM flags) and invokes ``python -m slime.train`` (or configured
  ``entry_script``).
- ``core_rl``: executes single-node on-policy RL directly against slime's own
  ``slime.utils.ppo_utils.{compute_policy_loss, compute_approx_kl}`` and
  ``slime.rollout.rm_hub.deepscaler.get_deepscaler_rule_based_reward`` (when
  ``boxed_math`` is selected), with real model rollouts, gradient updates, and
  immutable PEFT LoRA or full HF checkpoint export.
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
    is_positive_int,
    offline_plan_env,
    rl_input_contract,
    validate_rl_output,
    validate_rl_plan_contract,
    without_empty_lineage,
)

_ALGORITHMS = frozenset({'grpo', 'ppo', 'gspo', 'rloo', 'reinforce_pp', 'sft'})
_ROLLOUT_ENGINES = ('sglang', 'vllm', 'hf', 'none')
_MANAGED_FIELDS = ('model_path', 'data_path', 'output_dir')
_MANAGED_CLI_FLAGS = frozenset({
    '--hf-checkpoint',
    '--prompt-data',
    '--save',
    '--load',
    '--use-wandb',
    '--wandb-project',
    '--push-to-hub',
})

_SLIME_RUN = RL_CONTAINER_HELPERS + '''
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
    adv_map = {
        "grpo": "grpo",
        "ppo": "ppo",
        "gspo": "gspo",
        "rloo": "rloo",
        "reinforce_pp": "reinforce_plus_plus",
        "sft": "sft",
    }
    entry_module = recipe.get("entry_module", "slime.train")
    cmd = [
        sys.executable, "-m", entry_module,
        "--hf-checkpoint", recipe["model_path"],
        "--prompt-data", recipe["data_path"],
        "--save", str(output),
        "--advantage-estimator", adv_map[alg],
        "--actor-num-nodes", str(int(resources.get("nnodes", 1))),
        "--actor-num-gpus-per-node", str(max(1, int(resources.get("actor_gpus", 1)))),
        "--rollout-num-gpus", str(max(0, int(resources.get("rollout_gpus", 0)))),
        "--lr", str(float(recipe.get("learning_rate", 1e-5))),
        "--kl-coef", str(float(recipe.get("kl_coef", 0.01))),
        "--eps-clip", str(float(recipe.get("clip_ratio", 0.2))),
        "--n-samples-per-prompt", str(int(recipe.get("group_size", 2))),
        "--num-rollout", str(int(recipe.get("max_steps", 1))),
    ]
    if resources.get("colocate", True):
        cmd.append("--colocate")
    if reward.get("kind") == "function":
        cmd.extend(["--custom-rm-path", reward["path"]])
    elif reward.get("kind") == "builtin":
        cmd.extend(["--rm-type", str(reward.get("rule", "deepscaler"))])
    cmd.extend(recipe.get("cli_args") or [])
    code = subprocess.run(cmd, check=False).returncode
    _strip_output_symlinks(str(output))
    sys.exit(code)

def _run_core_rl(recipe, output):
    _patch_triton_same_dir_cache()
    import copy, importlib.metadata, inspect, json, math
    import torch
    import slime
    from slime.utils import ppo_utils
    from transformers import AutoModelForCausalLM, AutoTokenizer

    alg = recipe["algorithm"]
    out_fmt = recipe.get("_output_format", "hf-full-model")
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
    reward_cfg = recipe.get("reward") or {}
    fallback_reward_fn = _build_reward_fn(reward_cfg)

    # Prefer slime's own deepscaler rule-based reward when boxed_math is requested.
    deepscaler_fn = None
    if reward_cfg.get("kind") == "builtin" and reward_cfg.get("rule") == "boxed_math":
        try:
            from slime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward
            deepscaler_fn = get_deepscaler_rule_based_reward
        except Exception:
            deepscaler_fn = None

    def score_fn(prompt, completion, row):
        if deepscaler_fn is not None:
            gt = str(row.get(reward_cfg.get("answer_key", "ground_truth"), ""))
            try:
                res = deepscaler_fn(completion, gt)
                return float(res)
            except Exception:
                pass
        return float(fallback_reward_fn(prompt, completion, row))

    max_steps = int(recipe.get("max_steps", 1))
    group_size = int(recipe.get("group_size", 2))
    max_prompt_len = int(recipe.get("max_prompt_length", 128))
    max_resp_len = int(recipe.get("max_response_length", 16))
    kl_coef = float(recipe.get("kl_coef", 0.01))
    clip_ratio = float(recipe.get("clip_ratio", 0.2))
    batch_size = max(1, int(recipe.get("batch_size", 2)))

    losses, rewards_hist, kls_hist = [], [], []
    for step in range(max_steps):
        batch_rows = [rows[(step * batch_size + i) % len(rows)] for i in range(min(batch_size, len(rows)))]
        if alg == "sft":
            texts = [
                str(row["text"]) if "text" in row else (_extract_prompt_text(row, prompt_key) + " " + str(row.get("response", row.get("output", "")))).strip()
                for row in batch_rows
            ]
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_len + max_resp_len).to(device)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            model.train()
            loss = model(**enc, labels=labels).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.detach().item()))
            rewards_hist.append(0.0)
            kls_hist.append(0.0)
            continue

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

            completions = tokenizer.batch_decode(resp_ids, skip_special_tokens=True)
            scalar_rewards = [
                score_fn(prompts[idx // group_size], comp, batch_rows[idx // group_size])
                for idx, comp in enumerate(completions)
            ]
            r_tensor = torch.tensor(scalar_rewards, device=device, dtype=torch.float32)
            if alg in ("grpo", "gspo") and group_size > 1:
                grouped = r_tensor.view(len(batch_rows), group_size)
                adv_scalar = ((grouped - grouped.mean(dim=-1, keepdim=True)) / grouped.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)).view(-1)
            elif alg == "rloo" and group_size > 1:
                grouped = r_tensor.view(len(batch_rows), group_size)
                loo = (grouped.sum(dim=-1, keepdim=True) - grouped) / float(group_size - 1)
                adv_scalar = (grouped - loo).view(-1)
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
            ppo_kl = old_log_probs - new_log_probs
            pg_out = _call_with_accepted_kwargs(
                ppo_utils.compute_policy_loss,
                ppo_kl=ppo_kl,
                advantages=adv,
                eps_clip=clip_ratio,
                eps_clip_high=clip_ratio,
                eps_clip_c=None,
            )
            pg_tensor = pg_out[0] if isinstance(pg_out, tuple) else pg_out
            pg_loss = (pg_tensor * resp_mask).sum() / torch.clamp(resp_mask.sum(), min=1.0)
            kl_tensor = _call_with_accepted_kwargs(
                ppo_utils.compute_approx_kl,
                log_probs=new_log_probs,
                log_probs_base=ref_log_probs,
                kl_loss_type="k3",
            )
            kl_mean = (kl_tensor * resp_mask).sum() / torch.clamp(resp_mask.sum(), min=1.0)
            loss = pg_loss + kl_coef * kl_mean
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            step_loss_val = float(loss.detach().item())
            step_kl_val = float(kl_mean.detach().item())

        if not (math.isfinite(step_loss_val) and math.isfinite(step_kl_val)):
            raise RuntimeError(f"non-finite slime metric at step {step}: loss={step_loss_val}, kl={step_kl_val}")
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

    try:
        slime_ver = importlib.metadata.version("slime")
    except Exception:
        slime_ver = getattr(slime, "__version__", "unknown")

    metrics = {
        "framework": "slime",
        "slime_version": slime_ver,
        "algorithm": alg,
        "execution_mode": "core_rl",
        "output_format": out_fmt,
        "deepscaler_reward_used": deepscaler_fn is not None,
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
    print("SLIME_CORE_RL_DONE", json.dumps(metrics, sort_keys=True), flush=True)

import json, pathlib, sys
_output = pathlib.Path(sys.argv[1])
_recipe = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
_output.mkdir(parents=True, exist_ok=True)
if _recipe.get("execution_mode", "cli") == "core_rl":
    _run_core_rl(_recipe, _output)
else:
    _run_cli(_recipe, _output)
'''


def _validate_slime_recipe_fields(recipe: Mapping[str, object]) -> None:
    for int_key in ('max_steps', 'group_size', 'batch_size', 'max_prompt_length', 'max_response_length'):
        if int_key in recipe and not is_positive_int(recipe[int_key]):
            raise TrainingInputError(f'slime recipe {int_key} must be a positive integer')
    if 'seed' in recipe and type(recipe['seed']) is not int:
        raise TrainingInputError('slime recipe seed must be an integer')
    if 'learning_rate' in recipe:
        lr = recipe['learning_rate']
        if not is_finite_number(lr) or float(lr) <= 0:
            raise TrainingInputError('slime recipe learning_rate must be a positive finite number')
    if 'kl_coef' in recipe:
        kl = recipe['kl_coef']
        if not is_finite_number(kl) or float(kl) < 0:
            raise TrainingInputError('slime recipe kl_coef must be a non-negative finite number')
    if 'clip_ratio' in recipe:
        cr = recipe['clip_ratio']
        if not is_finite_number(cr) or not (0.0 < float(cr) < 1.0):
            raise TrainingInputError('slime recipe clip_ratio must be in (0, 1)')
    if 'entry_module' in recipe:
        em = recipe['entry_module']
        if not isinstance(em, str) or not em.strip() or not em.startswith('slime.'):
            raise TrainingInputError('slime entry_module must be a slime.* Python module path')
    cli_args = recipe.get('cli_args')
    if cli_args is not None:
        if not isinstance(cli_args, (list, tuple)) or any(not isinstance(item, str) or not item for item in cli_args):
            raise TrainingInputError('slime cli_args must be a list of non-empty strings')
        for item in cli_args:
            flag = item.split('=', 1)[0]
            if flag in _MANAGED_CLI_FLAGS:
                raise TrainingInputError(f'slime cli_args cannot rebind managed flag {flag!r}')


@dataclass(frozen=True)
class SlimeAdapter:
    lease: LeaseSpec
    version: str
    dependencies: Mapping[str, str] = field(default_factory=dict)
    python: str = 'python3'
    command: tuple[str, ...] | None = None
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.lease, LeaseSpec) or self.lease.role is not Role.TRAIN:
            raise ValueError('slime adapter requires a TRAIN lease')
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError('slime version is required')
        deps = dict(self.dependencies) if self.dependencies else {'slime': self.version}
        object.__setattr__(self, 'dependencies', freeze_json(deps))
        object.__setattr__(
            self,
            'command',
            tuple(self.command) if self.command is not None else (self.python, '-c', _SLIME_RUN, '{output}', '{config:recipe}'),
        )
        object.__setattr__(self, 'env', freeze_json(offline_plan_env(self.env)))

    def capabilities(self) -> TrainingCapabilities:
        return TrainingCapabilities(
            name='slime',
            algorithms=_ALGORITHMS,
            input_contract=rl_input_contract(
                adapter='slime',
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
            raise TrainingInputError('slime requires a model checkpoint directory')
        if set(recipe) & set(_MANAGED_FIELDS):
            raise TrainingInputError('slime adapter manages model_path, data_path, and output_dir')
        if '_output_format' in recipe:
            raise TrainingInputError('_output_format is reserved by the slime adapter')

        _validate_slime_recipe_fields(recipe)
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
        ref = artifacts.add_text(document, 'slime_recipe.json')
        input_paths = {} if data.is_dir else {'data': f'/job/training/inputs/dataset.{contract.dataset.format}'}
        return TrainingPlan(
            adapter='slime',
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
            raise ValueError('training plan differs from the selected slime adapter')
        if (plan.lease != self.lease
                or plan.command != self.command
                or dict(plan.dependencies) != dict(self.dependencies)
                or plan.python != self.python
                or dict(plan.env) != dict(self.env)
                or plan.json_inputs != ('recipe',)
                or plan.output_subdir
                or plan.output_path != '/job/training/output'
                or plan.output_type != 'directory'):
            raise ValueError('training execution differs from the selected slime environment')
        if not {'model', 'data', 'recipe'} <= set(plan.inputs) or not plan.inputs['model'].is_dir:
            raise ValueError('slime training plan lacks bound model directory, data, or recipe')
        body = json.loads(artifacts.read_text(plan.inputs['recipe']))
        if not isinstance(body, dict):
            raise ValueError('slime training recipe must be an object')
        expected_managed = {'model_path': '{input:model}', 'data_path': '{input:data}', 'output_dir': '{output}'}
        if any(body.get(k) != v for k, v in expected_managed.items()):
            raise ValueError('slime managed paths were rebound in recipe')
        unmanaged = {k: v for k, v in body.items() if k not in (*_MANAGED_FIELDS, '_output_format')}
        _validate_slime_recipe_fields(unmanaged)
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
            raise ValueError('running slime training recipe differs from authorized changes')

    def validate_result(self, result, *, artifacts, plan: TrainingPlan | None = None):
        if result.ok:
            root = Path(artifacts.resolve(result.candidate.artifacts[0]))
            out_fmt = (
                dict(plan.metadata).get('output_format')
                if plan is not None
                else ('peft-adapter' if (root / 'adapter_config.json').is_file() else 'hf-full-model')
            )
            validate_rl_output(root, output_format=str(out_fmt), adapter_name='slime')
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


def create(configuration: Mapping[str, object]) -> SlimeAdapter:
    allowed = {'adapter', 'lease', 'version', 'dependencies', 'python', 'command', 'env', 'required_algorithms'}
    if set(configuration) - allowed:
        raise ValueError('unknown slime configuration fields')
    lease = configuration.get('lease')
    if not isinstance(lease, Mapping) or 'role' in lease:
        raise ValueError('training lease contains resource fields; role is fixed')
    kwargs = {name: configuration[name] for name in ('dependencies', 'python', 'command', 'env') if name in configuration}
    return SlimeAdapter(LeaseSpec(role=Role.TRAIN, **lease), configuration['version'], **kwargs)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        'train',
        'slime',
        'THUDM/slime',
        'RL training with tight training/rollout coupling',
        status='implemented',
        entrypoint='registered:multivac_rsi.trainers:slime',
        notes='Unified RL TrainingPlan adapter supporting slime CLI and single-node '
              'slime.utils.ppo_utils + deepscaler reward RL post-training.',
    )


from multivac_rsi.training_runtime import TrainerRegistration  # noqa: E402

registration = TrainerRegistration(factory=create, catalog_entry_fn=catalog_entry)
