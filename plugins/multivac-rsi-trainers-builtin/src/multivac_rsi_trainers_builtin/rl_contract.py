"""Unified RL TrainingPlan contract shared across builtin RL training adapters.

All six RL post-training adapters (``verl``, ``openrlhf``, ``dare``, ``roll``,
``slime``, ``nemo_rl``) build standard ``TrainingPlan`` objects
(``multivac_rsi.training_plan.v3``) without altering core platform schemas, and
attach a uniform, schema-versioned ``rl_contract`` metadata record describing:

- **Algorithm selector**: canonical RL/alignment algorithm name validated
  against each adapter's declared ``TrainingCapabilities.algorithms``.
- **Prompt / RL dataset input**: pre-lease validation of local prompt,
  preference, or supervised files/directories (JSONL, JSON, Parquet) with
  symlink refusal and row-schema checking.
- **Reward / verifier spec**: offline-safe deterministic builtin verifier rule,
  digest-verified custom Python reward function (``{input:<asset>}``), or
  digest-verified reward model checkpoint (``{input:<asset>}``).
- **Actor / rollout resource config**: typed GPU topology and rollout engine
  validated against the training ``LeaseSpec`` before any GPU is leased.
- **Immutable checkpoint / LoRA output contract**: strict verification of
  either a PEFT adapter (``peft-adapter``) or full HF checkpoint
  (``hf-full-model``) plus optional finite ``rl_metrics.json`` telemetry and
  symlink removal for confined artifact transfer.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from multivac_rsi.compute.lease import LeaseSpec
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.training import TrainingInputError, TrainingPlan

#: Metadata schema version carried in ``TrainingPlan.metadata['rl_contract_version']``.
RL_CONTRACT_VERSION = 'multivac_rsi.rl_training_plan.v1'

#: Online RL algorithms that require a reward/verifier specification.
ONLINE_RL_ALGORITHMS = frozenset({
    'grpo',
    'ppo',
    'rloo',
    'remax',
    'reinforce_pp',
    'gspo',
    'rlvr',
    'agentic',
    'bgpo',
    'ebpo',
    'espo',
    'spg',
    'mdpo',
})

#: Preference / reward-modeling algorithms that consume chosen/rejected pairs.
PREFERENCE_ALGORITHMS = frozenset({'dpo', 'rm'})

#: Supervised stage algorithms supported by RL frameworks.
SUPERVISED_ALGORITHMS = frozenset({'sft'})

#: Complete canonical RL/alignment algorithm vocabulary.
ALL_RL_ALGORITHMS = ONLINE_RL_ALGORITHMS | PREFERENCE_ALGORITHMS | SUPERVISED_ALGORITHMS

#: Built-in offline deterministic reward/verifier rules.
BUILTIN_REWARD_RULES = frozenset({
    'exact_match',
    'boxed_math',
    'substring_match',
    'keyword_match',
    'length_target',
})

#: Validated output artifact contracts matching existing builtin trainers.
OUTPUT_FORMATS = ('peft-adapter', 'hf-full-model')

#: Supported rollout backend identifiers.
ROLLOUT_ENGINES = ('hf', 'vllm', 'sglang', 'none')

#: Execution modes: upstream distributed CLI or single-node authentic library core.
EXECUTION_MODES = ('cli', 'core_rl')

#: Adapter lineage field name matching ``llamafactory`` convention.
ADAPTER_LINEAGE_FIELD = 'adapter_name_or_path'

#: Exact match for a bound training input reference ``{input:<name>}``.
INPUT_REF_RE = re.compile(r'^\{input:([A-Za-z0-9][A-Za-z0-9_-]{0,63})\}$')

#: Common prompt / supervised / preference column names recognized across RL datasets.
PROMPT_COLUMNS = ('prompt', 'messages', 'query', 'question', 'problem', 'input', 'instruction')
RESPONSE_COLUMNS = ('response', 'completion', 'output', 'answer', 'solution', 'target', 'text')
CHOSEN_COLUMNS = ('chosen', 'chosen_response', 'positive')
REJECTED_COLUMNS = ('rejected', 'rejected_response', 'negative')

_DATA_SUFFIXES = ('.jsonl', '.json', '.parquet')
_RESERVED_INPUT_NAMES = frozenset({'model', 'data', 'recipe'})


def is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def extract_input_ref(value: object) -> str | None:
    """Return the bound input name if ``value`` is ``{input:<name>}``, else None."""
    if not isinstance(value, str):
        return None
    match = INPUT_REF_RE.fullmatch(value)
    return match.group(1) if match is not None else None


def without_empty_lineage(recipe: Mapping[str, object], field: str = ADAPTER_LINEAGE_FIELD) -> dict[str, object]:
    """Drop an empty parent-adapter lineage field so generation 0/k+1 share one recipe."""
    return {k: v for k, v in recipe.items() if not (k == field and not v)}


@dataclass(frozen=True)
class RLRewardSpec:
    kind: str
    rule: str | None = None
    path: str | None = None
    function: str | None = None
    model: str | None = None
    answer_key: str = 'ground_truth'
    positive_reward: float = 1.0
    negative_reward: float = 0.0
    target_tokens: int | None = None
    keywords: tuple[str, ...] = ()

    @property
    def bound_input_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for raw in (self.path, self.model):
            ref = extract_input_ref(raw)
            if ref is not None and ref not in names:
                names.append(ref)
        return tuple(names)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {'kind': self.kind}
        if self.kind == 'builtin':
            out.update({
                'rule': self.rule,
                'answer_key': self.answer_key,
                'positive_reward': self.positive_reward,
                'negative_reward': self.negative_reward,
            })
            if self.target_tokens is not None:
                out['target_tokens'] = self.target_tokens
            if self.keywords:
                out['keywords'] = list(self.keywords)
        elif self.kind == 'function':
            out.update({'path': self.path, 'function': self.function})
        elif self.kind == 'model':
            out.update({'model': self.model})
        return out


@dataclass(frozen=True)
class RLResourceSpec:
    actor_gpus: int
    rollout_gpus: int
    ref_gpus: int
    critic_gpus: int
    reward_gpus: int
    colocate: bool
    rollout_engine: str
    tp_size: int
    nnodes: int

    def to_dict(self) -> dict[str, object]:
        return {
            'actor_gpus': self.actor_gpus,
            'rollout_gpus': self.rollout_gpus,
            'ref_gpus': self.ref_gpus,
            'critic_gpus': self.critic_gpus,
            'reward_gpus': self.reward_gpus,
            'colocate': self.colocate,
            'rollout_engine': self.rollout_engine,
            'tp_size': self.tp_size,
            'nnodes': self.nnodes,
        }


@dataclass(frozen=True)
class RLDatasetSpec:
    kind: str
    format: str
    prompt_key: str | None
    sample_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            'kind': self.kind,
            'format': self.format,
            'prompt_key': self.prompt_key,
            'sample_keys': list(self.sample_keys),
        }


@dataclass(frozen=True)
class RLContractSpec:
    algorithm: str
    execution_mode: str
    output_format: str
    dataset: RLDatasetSpec
    reward: RLRewardSpec
    resources: RLResourceSpec
    adapter_input: str | None = None

    @property
    def bound_inputs(self) -> tuple[str, ...]:
        names = list(self.reward.bound_input_names)
        if self.adapter_input is not None:
            ref = extract_input_ref(self.adapter_input)
            if ref is not None and ref not in names:
                names.append(ref)
        return tuple(names)

    def to_metadata(self) -> dict[str, object]:
        return {
            'algorithm': self.algorithm,
            'execution_mode': self.execution_mode,
            'output_format': self.output_format,
            'prompt_dataset': self.dataset.to_dict(),
            'reward': self.reward.to_dict(),
            'resources': self.resources.to_dict(),
            'adapter_input': self.adapter_input,
            'bound_inputs': list(self.bound_inputs),
        }


def validate_rl_algorithm(recipe: Mapping[str, object], *, allowed_algorithms: Iterable[str]) -> str:
    allowed = frozenset(allowed_algorithms)
    algorithm = recipe.get('algorithm')
    if not isinstance(algorithm, str) or algorithm not in allowed:
        raise TrainingInputError(
            f'recipe algorithm must be one of {sorted(allowed)}, got {algorithm!r}'
        )
    return algorithm


def validate_rl_execution_mode(
    recipe: Mapping[str, object],
    *,
    supported_modes: Iterable[str] = EXECUTION_MODES,
    default: str = 'cli',
) -> str:
    allowed = tuple(supported_modes)
    mode = recipe.get('execution_mode', default)
    if not isinstance(mode, str) or mode not in allowed:
        raise TrainingInputError(
            f'recipe execution_mode must be one of {list(allowed)}, got {mode!r}'
        )
    return mode


def validate_rl_output_format(recipe: Mapping[str, object]) -> tuple[str, str | None]:
    """Validate PEFT vs full-model output contract and optional parent adapter lineage."""
    explicit = recipe.get('output_format')
    if explicit is not None and (not isinstance(explicit, str) or explicit not in OUTPUT_FORMATS):
        raise TrainingInputError(f'output_format must be one of {list(OUTPUT_FORMATS)}')

    lora_cfg = recipe.get('lora')
    if lora_cfg is not None and not isinstance(lora_cfg, Mapping):
        raise TrainingInputError('recipe lora configuration must be an object when present')

    use_peft = recipe.get('use_peft')
    if use_peft is not None and type(use_peft) is not bool:
        raise TrainingInputError('recipe use_peft must be a boolean')

    lora_rank = recipe.get('lora_rank')
    if lora_rank is not None and not is_nonneg_int(lora_rank):
        raise TrainingInputError('recipe lora_rank must be a non-negative integer')

    inferred_peft = False
    if lora_cfg is not None:
        enabled = lora_cfg.get('enabled', True)
        if type(enabled) is not bool:
            raise TrainingInputError('recipe lora.enabled must be a boolean')
        if enabled:
            rank = lora_cfg.get('r', lora_cfg.get('rank', 8))
            if not is_positive_int(rank):
                raise TrainingInputError('recipe lora.r must be a positive integer')
            alpha = lora_cfg.get('alpha', rank * 2)
            if not is_finite_number(alpha) or float(alpha) <= 0:
                raise TrainingInputError('recipe lora.alpha must be a positive finite number')
            dropout = lora_cfg.get('dropout', 0.0)
            if not is_finite_number(dropout) or not (0.0 <= float(dropout) < 1.0):
                raise TrainingInputError('recipe lora.dropout must be in [0, 1)')
            target_modules = lora_cfg.get('target_modules')
            if target_modules is not None:
                if isinstance(target_modules, str):
                    if not target_modules.strip():
                        raise TrainingInputError('recipe lora.target_modules cannot be empty')
                elif (not isinstance(target_modules, (list, tuple))
                      or not target_modules
                      or any(not isinstance(m, str) or not m.strip() for m in target_modules)):
                    raise TrainingInputError('recipe lora.target_modules must be a non-empty string or list of strings')
            inferred_peft = True
    if use_peft is True or (isinstance(lora_rank, int) and lora_rank > 0):
        inferred_peft = True

    if explicit is not None:
        if explicit == 'hf-full-model' and inferred_peft:
            raise TrainingInputError('output_format hf-full-model contradicts enabled LoRA/PEFT settings')
        if explicit == 'peft-adapter' and use_peft is False:
            raise TrainingInputError('output_format peft-adapter contradicts use_peft=false')
        output_format = explicit
    else:
        output_format = 'peft-adapter' if inferred_peft else 'hf-full-model'

    raw_lineage = recipe.get(ADAPTER_LINEAGE_FIELD)
    adapter_input: str | None = None
    if raw_lineage is not None and raw_lineage != '':
        if output_format != 'peft-adapter':
            raise TrainingInputError(f'{ADAPTER_LINEAGE_FIELD} requires a peft-adapter output contract')
        ref_name = extract_input_ref(raw_lineage)
        if ref_name is None or ref_name in _RESERVED_INPUT_NAMES:
            raise TrainingInputError(
                f'{ADAPTER_LINEAGE_FIELD} must bind a non-reserved training input as {{input:<asset>}}'
            )
        adapter_input = str(raw_lineage)

    return output_format, adapter_input


def validate_rl_reward(
    recipe: Mapping[str, object],
    *,
    algorithm: str,
) -> RLRewardSpec:
    """Validate reward/verifier spec before any compute unit is leased."""
    raw = recipe.get('reward')
    needs_reward = algorithm in ONLINE_RL_ALGORITHMS
    if raw is None:
        if needs_reward:
            raise TrainingInputError(
                f'online RL algorithm {algorithm!r} requires a reward spec '
                '(kind: builtin, function, or model)'
            )
        return RLRewardSpec(kind='none')

    if not isinstance(raw, Mapping):
        raise TrainingInputError('recipe reward must be an object')

    kind = raw.get('kind')
    if kind not in ('builtin', 'function', 'model', 'none'):
        raise TrainingInputError(
            f'reward.kind must be one of builtin, function, model, none; got {kind!r}'
        )
    if kind == 'none':
        if needs_reward:
            raise TrainingInputError(f'online RL algorithm {algorithm!r} cannot use reward.kind="none"')
        return RLRewardSpec(kind='none')

    if kind == 'builtin':
        rule = raw.get('rule')
        if not isinstance(rule, str) or rule not in BUILTIN_REWARD_RULES:
            raise TrainingInputError(
                f'reward.rule must be one of {sorted(BUILTIN_REWARD_RULES)}, got {rule!r}'
            )
        answer_key = raw.get('answer_key', 'ground_truth')
        if not isinstance(answer_key, str) or not answer_key.strip():
            raise TrainingInputError('reward.answer_key must be a non-empty string')
        pos = raw.get('positive_reward', 1.0)
        neg = raw.get('negative_reward', 0.0)
        if not is_finite_number(pos) or not is_finite_number(neg):
            raise TrainingInputError('reward positive_reward and negative_reward must be finite numbers')
        target_tokens = raw.get('target_tokens')
        if rule == 'length_target':
            if not is_positive_int(target_tokens):
                raise TrainingInputError('reward.rule="length_target" requires positive integer target_tokens')
        elif target_tokens is not None and not is_positive_int(target_tokens):
            raise TrainingInputError('reward.target_tokens must be a positive integer')
        raw_keywords = raw.get('keywords', ())
        if rule == 'keyword_match':
            if (not isinstance(raw_keywords, (list, tuple)) or not raw_keywords
                    or any(not isinstance(k, str) or not k for k in raw_keywords)):
                raise TrainingInputError('reward.rule="keyword_match" requires a non-empty list of strings')
            keywords = tuple(raw_keywords)
        else:
            if not isinstance(raw_keywords, (list, tuple)) or any(not isinstance(k, str) for k in raw_keywords):
                raise TrainingInputError('reward.keywords must be a list of strings')
            keywords = tuple(raw_keywords)
        return RLRewardSpec(
            kind='builtin',
            rule=rule,
            answer_key=answer_key,
            positive_reward=float(pos),
            negative_reward=float(neg),
            target_tokens=target_tokens,
            keywords=keywords,
        )

    if kind == 'function':
        path = raw.get('path')
        ref_name = extract_input_ref(path)
        if ref_name is None or ref_name in _RESERVED_INPUT_NAMES:
            raise TrainingInputError(
                'reward.path must reference a bound input asset as {input:<asset>}, not a raw host path'
            )
        function = raw.get('function', 'compute_score')
        if not isinstance(function, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', function):
            raise TrainingInputError('reward.function must be a valid Python identifier')
        return RLRewardSpec(kind='function', path=str(path), function=function)

    model_ref = raw.get('model')
    ref_name = extract_input_ref(model_ref)
    if ref_name is None or ref_name in _RESERVED_INPUT_NAMES:
        raise TrainingInputError(
            'reward.model must reference a bound reward model asset as {input:<asset>}'
        )
    return RLRewardSpec(kind='model', model=str(model_ref))


def validate_rl_resources(
    recipe: Mapping[str, object],
    *,
    lease: LeaseSpec,
    algorithm: str,
    supported_rollout_engines: Iterable[str] = ROLLOUT_ENGINES,
) -> RLResourceSpec:
    """Validate actor/rollout/ref/critic/reward GPU topology against the lease."""
    raw = recipe.get('resources', {})
    if not isinstance(raw, Mapping):
        raise TrainingInputError('recipe resources must be an object')

    supported = tuple(supported_rollout_engines)
    default_engine = 'hf' if algorithm in ONLINE_RL_ALGORITHMS and 'hf' in supported else (
        'none' if 'none' in supported else supported[0]
    )
    rollout_engine = raw.get('rollout_engine', default_engine)
    if not isinstance(rollout_engine, str) or rollout_engine not in supported:
        raise TrainingInputError(
            f'resources.rollout_engine must be one of {list(supported)}, got {rollout_engine!r}'
        )

    colocate = raw.get('colocate', True)
    if type(colocate) is not bool:
        raise TrainingInputError('resources.colocate must be a boolean')

    nnodes = raw.get('nnodes', 1)
    if not is_positive_int(nnodes):
        raise TrainingInputError('resources.nnodes must be a positive integer')

    tp_size = raw.get('tp_size', 1)
    if not is_positive_int(tp_size):
        raise TrainingInputError('resources.tp_size must be a positive integer')

    total_gpus = lease.gpu * nnodes
    actor_gpus = raw.get('actor_gpus', lease.gpu)
    rollout_gpus = raw.get('rollout_gpus', 0)
    ref_gpus = raw.get('ref_gpus', 0)
    critic_gpus = raw.get('critic_gpus', 0)
    reward_gpus = raw.get('reward_gpus', 0)

    for label, count in (
        ('actor_gpus', actor_gpus),
        ('rollout_gpus', rollout_gpus),
        ('ref_gpus', ref_gpus),
        ('critic_gpus', critic_gpus),
        ('reward_gpus', reward_gpus),
    ):
        if not is_nonneg_int(count):
            raise TrainingInputError(f'resources.{label} must be a non-negative integer')

    if lease.gpu > 0:
        if actor_gpus <= 0:
            raise TrainingInputError('resources.actor_gpus must be >= 1 when lease allocates GPUs')
        if tp_size > lease.gpu:
            raise TrainingInputError(
                f'resources.tp_size ({tp_size}) exceeds GPUs per node in lease ({lease.gpu})'
            )
        if colocate:
            peak = max(actor_gpus, rollout_gpus, ref_gpus, critic_gpus, reward_gpus)
            if peak > total_gpus:
                raise TrainingInputError(
                    f'colocated role GPU request ({peak}) exceeds total leased GPUs ({total_gpus})'
                )
        else:
            needed = actor_gpus + rollout_gpus + ref_gpus + critic_gpus + reward_gpus
            if needed > total_gpus:
                raise TrainingInputError(
                    f'non-colocated GPU sum ({needed}) exceeds total leased GPUs ({total_gpus})'
                )
    else:
        if any(c > 0 for c in (actor_gpus, rollout_gpus, ref_gpus, critic_gpus, reward_gpus)):
            raise TrainingInputError('GPU role counts must be 0 when training lease has gpu=0')
        if tp_size > 1:
            raise TrainingInputError('resources.tp_size must be 1 when training lease has gpu=0')

    return RLResourceSpec(
        actor_gpus=actor_gpus,
        rollout_gpus=rollout_gpus,
        ref_gpus=ref_gpus,
        critic_gpus=critic_gpus,
        reward_gpus=reward_gpus,
        colocate=colocate,
        rollout_engine=rollout_engine,
        tp_size=tp_size,
        nnodes=nnodes,
    )


def _check_no_symlinks(path: Path) -> None:
    if path.is_symlink():
        raise TrainingInputError(f'dataset path cannot be a symlink: {path.name}')
    if path.is_dir():
        for item in path.rglob('*'):
            if item.is_symlink():
                raise TrainingInputError(f'dataset directory cannot contain symlink: {item.name}')


def _read_first_record(path: Path) -> tuple[str, Mapping[str, object] | None, tuple[str, ...]]:
    suffix = path.suffix.lower()
    if suffix == '.jsonl':
        try:
            with path.open(encoding='utf-8') as stream:
                line = next((ln for ln in stream if ln.strip()), None)
        except UnicodeDecodeError:
            raise TrainingInputError(f'dataset {path.name} is not valid UTF-8 JSON Lines') from None
        if line is None:
            raise TrainingInputError(f'dataset {path.name} is empty')
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise TrainingInputError(f'dataset {path.name} must contain one JSON object per line') from None
        if not isinstance(record, Mapping):
            raise TrainingInputError(f'dataset {path.name} records must be JSON objects')
        return 'jsonl', record, tuple(sorted(str(k) for k in record.keys()))

    if suffix == '.json':
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise TrainingInputError(f'dataset {path.name} must be valid UTF-8 JSON') from None
        if isinstance(payload, list):
            if not payload or not isinstance(payload[0], Mapping):
                raise TrainingInputError(f'dataset {path.name} must hold a non-empty list of JSON objects')
            record = payload[0]
        elif isinstance(payload, Mapping):
            record = payload
        else:
            raise TrainingInputError(f'dataset {path.name} must hold JSON object records')
        return 'json', record, tuple(sorted(str(k) for k in record.keys()))

    if suffix == '.parquet':
        size = path.stat().st_size
        if size < 12:
            raise TrainingInputError(f'parquet dataset {path.name} is truncated or empty')
        with path.open('rb') as stream:
            head = stream.read(4)
            stream.seek(-4, 2)
            tail = stream.read(4)
        if head != b'PAR1' or tail != b'PAR1':
            raise TrainingInputError(f'dataset {path.name} is not a valid Parquet file')
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError:
            return 'parquet', None, ()
        pf = pq.ParquetFile(path)
        if pf.metadata.num_rows <= 0:
            raise TrainingInputError(f'parquet dataset {path.name} has zero rows')
        cols = tuple(sorted(str(name) for name in pf.schema_arrow.names))
        batch = next(pf.iter_batches(batch_size=1), None)
        first = {k: v[0] for k, v in batch.to_pydict().items()} if batch is not None else None
        return 'parquet', first, cols

    raise TrainingInputError(f'unsupported dataset file suffix {suffix!r}')


def validate_rl_dataset(
    path: Path,
    *,
    algorithm: str,
    prompt_key: str | None = None,
    chosen_key: str | None = None,
    rejected_key: str | None = None,
    allow_file: bool = True,
    allow_dir: bool = True,
    allowed_suffixes: tuple[str, ...] = _DATA_SUFFIXES,
) -> RLDatasetSpec:
    """Validate an RL prompt, preference, or SFT dataset before leasing compute."""
    if not path.exists():
        raise TrainingInputError('dataset artifact path does not exist')
    _check_no_symlinks(path)

    if path.is_file():
        if not allow_file:
            raise TrainingInputError('this adapter requires a dataset directory, not a single file')
        if path.suffix.lower() not in allowed_suffixes:
            raise TrainingInputError(
                f'dataset file {path.name} must have one of {list(allowed_suffixes)} suffixes'
            )
        target = path
        kind = 'file'
    elif path.is_dir():
        if not allow_dir:
            raise TrainingInputError('this adapter requires a single dataset file, not a directory')
        candidates = sorted(
            item for item in path.iterdir()
            if item.is_file() and item.suffix.lower() in allowed_suffixes
        )
        if not candidates:
            raise TrainingInputError(
                f'dataset directory must contain at least one {"/".join(allowed_suffixes)} file'
            )
        target = candidates[0]
        kind = 'directory'
    else:
        raise TrainingInputError('dataset artifact must be a regular file or directory')

    fmt, record, keys = _read_first_record(target)
    key_set = set(keys)

    if record is not None or key_set:
        if algorithm in ONLINE_RL_ALGORITHMS:
            if prompt_key is not None:
                if prompt_key not in key_set:
                    raise TrainingInputError(
                        f'dataset {target.name} missing configured prompt_key {prompt_key!r}'
                    )
                resolved_prompt = prompt_key
            else:
                resolved_prompt = next((k for k in PROMPT_COLUMNS if k in key_set), None)
                if resolved_prompt is None:
                    raise TrainingInputError(
                        f'RL prompt dataset {target.name} must carry one of {list(PROMPT_COLUMNS)} '
                        f'or declare prompt_key; found {sorted(key_set)}'
                    )
            return RLDatasetSpec(kind=kind, format=fmt, prompt_key=resolved_prompt, sample_keys=keys)

        if algorithm in PREFERENCE_ALGORITHMS:
            c_key = chosen_key or next((k for k in CHOSEN_COLUMNS if k in key_set), None)
            r_key = rejected_key or next((k for k in REJECTED_COLUMNS if k in key_set), None)
            if c_key is None or c_key not in key_set or r_key is None or r_key not in key_set:
                raise TrainingInputError(
                    f'preference dataset {target.name} for {algorithm!r} requires chosen and rejected columns; '
                    f'found {sorted(key_set)}'
                )
            resolved_prompt = prompt_key if (prompt_key and prompt_key in key_set) else next(
                (k for k in PROMPT_COLUMNS if k in key_set), None
            )
            return RLDatasetSpec(kind=kind, format=fmt, prompt_key=resolved_prompt, sample_keys=keys)

        has_messages = any(k in key_set for k in ('messages', 'conversations', 'conversation'))
        has_pair = (
            any(k in key_set for k in PROMPT_COLUMNS)
            and any(k in key_set for k in RESPONSE_COLUMNS)
        )
        if not (has_messages or has_pair or 'text' in key_set):
            raise TrainingInputError(
                f'SFT dataset {target.name} must contain messages/conversations, a prompt+response pair, or text'
            )
        resolved_prompt = prompt_key if (prompt_key and prompt_key in key_set) else next(
            (k for k in PROMPT_COLUMNS if k in key_set), None
        )
        return RLDatasetSpec(kind=kind, format=fmt, prompt_key=resolved_prompt, sample_keys=keys)

    return RLDatasetSpec(kind=kind, format=fmt, prompt_key=prompt_key, sample_keys=())


def build_rl_contract(
    *,
    recipe: Mapping[str, object],
    data_path: Path,
    lease: LeaseSpec,
    allowed_algorithms: Iterable[str],
    supported_rollout_engines: Iterable[str],
    supported_execution_modes: Iterable[str] = EXECUTION_MODES,
    default_execution_mode: str = 'cli',
    allow_file: bool = True,
    allow_dir: bool = True,
    allowed_suffixes: tuple[str, ...] = _DATA_SUFFIXES,
) -> RLContractSpec:
    """Validate and construct a complete Unified RL Contract for ``prepare()``."""
    algorithm = validate_rl_algorithm(recipe, allowed_algorithms=allowed_algorithms)
    execution_mode = validate_rl_execution_mode(
        recipe, supported_modes=supported_execution_modes, default=default_execution_mode
    )
    output_format, adapter_input = validate_rl_output_format(recipe)
    reward = validate_rl_reward(recipe, algorithm=algorithm)
    resources = validate_rl_resources(
        recipe,
        lease=lease,
        algorithm=algorithm,
        supported_rollout_engines=supported_rollout_engines,
    )
    prompt_key = recipe.get('prompt_key')
    if prompt_key is not None and (not isinstance(prompt_key, str) or not prompt_key.strip()):
        raise TrainingInputError('recipe prompt_key must be a non-empty string')
    chosen_key = recipe.get('chosen_key')
    if chosen_key is not None and (not isinstance(chosen_key, str) or not chosen_key.strip()):
        raise TrainingInputError('recipe chosen_key must be a non-empty string')
    rejected_key = recipe.get('rejected_key')
    if rejected_key is not None and (not isinstance(rejected_key, str) or not rejected_key.strip()):
        raise TrainingInputError('recipe rejected_key must be a non-empty string')

    dataset = validate_rl_dataset(
        data_path,
        algorithm=algorithm,
        prompt_key=prompt_key,
        chosen_key=chosen_key,
        rejected_key=rejected_key,
        allow_file=allow_file,
        allow_dir=allow_dir,
        allowed_suffixes=allowed_suffixes,
    )
    return RLContractSpec(
        algorithm=algorithm,
        execution_mode=execution_mode,
        output_format=output_format,
        dataset=dataset,
        reward=reward,
        resources=resources,
        adapter_input=adapter_input,
    )


def offline_plan_env(
    env: Mapping[str, str],
    *,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Pin offline HuggingFace/Transformers flags and refuse conflicting overrides."""
    merged = {str(k): str(v) for k, v in env.items()}
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        if key in merged and merged[key] != '1':
            raise ValueError(f'{key} must be "1" (or omitted) for offline training units')
        merged[key] = '1'
    # Avoid EXDEV cross-device link errors from Triton/Inductor FileCacheManager on
    # overlay/GPFS $HOME mounts when RL kernels use @torch.compile (e.g. slime).
    merged.setdefault('TRITON_CACHE_DIR', '/tmp/rsi_triton_cache')
    merged.setdefault('TORCHINDUCTOR_CACHE_DIR', '/tmp/rsi_inductor_cache')
    if extra:
        for k, v in extra.items():
            merged.setdefault(str(k), str(v))
    return merged


def validate_rl_plan_contract(
    plan: TrainingPlan,
    *,
    expected_output_format: str,
    expected_algorithm: str,
    expected_bound_inputs: Iterable[str],
    expected_adapter_input: str | None = None,
) -> None:
    """Verify ``TrainingPlan.metadata`` and bound inputs agree with the RL contract."""
    if plan.metadata.get('rl_contract_version') != RL_CONTRACT_VERSION:
        raise ValueError('training plan is missing unified RL contract metadata version')
    contract = thaw_json(plan.metadata.get('rl_contract'))
    if not isinstance(contract, Mapping):
        raise ValueError('training plan rl_contract metadata must be an object')
    if (plan.algorithm != expected_algorithm
            or contract.get('algorithm') != expected_algorithm
            or plan.metadata.get('output_format') != expected_output_format
            or contract.get('output_format') != expected_output_format):
        raise ValueError('training plan RL contract disagrees with recipe algorithm or output format')
    if plan.metadata.get('adapter_input') != expected_adapter_input:
        raise ValueError('training plan and recipe disagree about parent adapter lineage')
    expected_set = set(expected_bound_inputs)
    declared_bound = contract.get('bound_inputs')
    if not isinstance(declared_bound, list) or set(declared_bound) != expected_set:
        raise ValueError('training plan RL bound_inputs metadata disagrees with recipe references')
    missing = expected_set - set(plan.inputs)
    if missing:
        raise ValueError(f'training plan is missing RL bound input(s): {sorted(missing)}')


def _step_number(path: Path) -> tuple[int, str]:
    match = re.search(r'(\d+)$', path.name)
    return (int(match.group(1)) if match else -1, path.name)


def _has_peft_files(directory: Path) -> bool:
    return (directory / 'adapter_config.json').is_file() and any(
        item.is_file() and item.stat().st_size > 0
        for item in (*directory.glob('adapter_model.safetensors'), *directory.glob('adapter_model.bin'))
    )


def _has_full_model_files(directory: Path) -> bool:
    weights = (*directory.glob('model*.safetensors'), *directory.glob('pytorch_model*.bin'))
    return (directory / 'config.json').is_file() and any(
        item.is_file() and item.stat().st_size > 0 for item in weights
    )


def locate_checkpoint_root(output_root: Path, *, output_format: str) -> Path:
    """Locate the checkpoint/adapter directory inside a training output tree."""
    matcher = _has_peft_files if output_format == 'peft-adapter' else _has_full_model_files
    if matcher(output_root):
        return output_root
    candidates: list[Path] = []
    candidates.extend(sorted((p for p in output_root.glob('checkpoint-*') if p.is_dir()), key=_step_number, reverse=True))
    for gs in sorted((p for p in output_root.glob('global_step_*') if p.is_dir()), key=_step_number, reverse=True):
        for sub in (gs / 'actor' / 'huggingface', gs / 'actor' / 'lora_adapter', gs / 'actor', gs):
            if sub.is_dir():
                candidates.append(sub)
    for name in ('actor', 'policy', 'hf_ckpt', 'final', 'lora_adapter'):
        sub = output_root / name
        if sub.is_dir():
            candidates.append(sub)
    for candidate in candidates:
        if matcher(candidate):
            return candidate
    return output_root


def validate_rl_output(
    output_root: Path,
    *,
    output_format: str,
    adapter_name: str,
    check_metrics: bool = True,
) -> Path:
    """Verify the produced immutable checkpoint or PEFT LoRA adapter tree."""
    if not output_root.is_dir():
        raise ValueError(f'{adapter_name} training output is not a directory')
    ckpt = locate_checkpoint_root(output_root, output_format=output_format)
    if output_format == 'peft-adapter':
        if not _has_peft_files(ckpt):
            raise ValueError(
                f'{adapter_name} PEFT output is missing adapter_config.json and non-empty '
                'adapter_model.safetensors/.bin'
            )
        if any(ckpt.glob('model*.safetensors')) or any(ckpt.glob('pytorch_model*.bin')):
            raise ValueError(f'{adapter_name} PEFT adapter directory also holds full model weights')
    elif output_format == 'hf-full-model':
        if not _has_full_model_files(ckpt):
            raise ValueError(
                f'{adapter_name} full-model output is missing config.json and non-empty '
                'model*.safetensors or pytorch_model*.bin'
            )
    else:
        raise ValueError(f'unknown RL output_format: {output_format!r}')

    if check_metrics:
        metrics_path = output_root / 'rl_metrics.json'
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f'{adapter_name} rl_metrics.json is malformed') from exc
            if not isinstance(metrics, Mapping):
                raise ValueError(f'{adapter_name} rl_metrics.json must be a JSON object')
            steps = metrics.get('steps')
            if steps is not None and (not is_positive_int(steps)):
                raise ValueError(f'{adapter_name} rl_metrics.json steps must be a positive integer')
            for numeric_key in ('final_loss', 'mean_reward', 'mean_kl'):
                val = metrics.get(numeric_key)
                if val is not None and not is_finite_number(val):
                    raise ValueError(f'{adapter_name} rl_metrics.json {numeric_key} must be finite')
    return ckpt


def rl_input_contract(
    *,
    adapter: str,
    algorithms: Iterable[str],
    rollout_engines: Iterable[str],
    execution_modes: Iterable[str],
    managed_fields: Iterable[str],
) -> dict[str, object]:
    """Structured ``TrainingCapabilities.input_contract`` exported to agents."""
    return {
        'rl_contract_version': RL_CONTRACT_VERSION,
        'adapter': adapter,
        'algorithms': sorted(algorithms),
        'execution_modes': list(execution_modes),
        'output_formats': list(OUTPUT_FORMATS),
        'reward_kinds': ['builtin', 'function', 'model', 'none'],
        'builtin_reward_rules': sorted(BUILTIN_REWARD_RULES),
        'rollout_engines': list(rollout_engines),
        'managed_fields': sorted(managed_fields),
        'dataset_formats': ['jsonl', 'json', 'parquet'],
    }


#: Shared container-side helper snippet embedded into RL adapter preludes.
RL_CONTAINER_HELPERS = '''
def _patch_triton_same_dir_cache():
    try:
        import os, pathlib, tempfile
        from triton.runtime.cache import FileCacheManager
    except Exception:
        return
    if getattr(FileCacheManager, "_rsi_same_dir_patched", False):
        return
    def _same_dir_put(self, data, filename, binary=True):
        if not self.cache_dir:
            raise RuntimeError("Triton cache directory is unavailable")
        binary = isinstance(data, bytes)
        if not binary:
            data = str(data)
        destination = pathlib.Path(self._make_path(filename))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb" if binary else "w",
                dir=destination.parent,
                prefix=".rsi-triton-",
                delete=False,
                **({} if binary else {"encoding": "utf-8"}),
            ) as stream:
                temporary = pathlib.Path(stream.name)
                stream.write(data)
            os.replace(temporary, destination)
            return str(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    FileCacheManager.put = _same_dir_put
    FileCacheManager._rsi_same_dir_patched = True

def _strip_output_symlinks(root):
    import os
    for cur, dirs, files in os.walk(root):
        for name in list(dirs) + list(files):
            candidate = os.path.join(cur, name)
            if os.path.islink(candidate):
                os.unlink(candidate)
                print("removed output link", os.path.relpath(candidate, root), flush=True)
                if name in dirs:
                    dirs.remove(name)

def _load_rl_rows(data_path):
    import json, pathlib
    p = pathlib.Path(data_path)
    target = p
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".parquet"))
        if not files:
            raise RuntimeError("no supported dataset files in " + str(p))
        target = files[0]
    suf = target.suffix.lower()
    head = target.read_bytes()[:4]
    if suf == ".parquet" or head == b"PAR1":
        import pyarrow.parquet as pq
        return pq.read_table(target).to_pylist()
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if suf == ".json" or text[0] == "[":
        obj = json.loads(text)
        return obj if isinstance(obj, list) else [obj]
    return [json.loads(line) for line in text.splitlines() if line.strip()]

def _extract_prompt_text(row, prompt_key=None):
    if prompt_key and prompt_key in row:
        val = row[prompt_key]
    else:
        val = None
        for k in ("prompt", "messages", "query", "question", "problem", "input", "instruction"):
            if k in row:
                val = row[k]
                break
    if isinstance(val, list):
        parts = []
        for msg in val:
            if isinstance(msg, dict):
                parts.append(str(msg.get("content", "")))
            else:
                parts.append(str(msg))
        return "\\n".join(parts)
    return "" if val is None else str(val)

def _build_reward_fn(reward_cfg):
    import importlib.util, re
    kind = (reward_cfg or {}).get("kind", "none")
    if kind == "function":
        spec = importlib.util.spec_from_file_location("rsi_rl_reward", reward_cfg["path"])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, reward_cfg.get("function", "compute_score"))
        return lambda prompt, completion, row: float(fn(prompt, completion, row))
    if kind == "builtin":
        rule = reward_cfg["rule"]
        answer_key = reward_cfg.get("answer_key", "ground_truth")
        pos = float(reward_cfg.get("positive_reward", 1.0))
        neg = float(reward_cfg.get("negative_reward", 0.0))
        def _score(prompt, completion, row):
            gt = row.get(answer_key)
            if gt is None and isinstance(row.get("reward_model"), dict):
                gt = row["reward_model"].get("ground_truth")
            if gt is None:
                gt = row.get("answer", row.get("solution", ""))
            gt_s = str(gt).strip()
            comp_s = str(completion).strip()
            if rule == "exact_match":
                return pos if (gt_s and comp_s == gt_s) else neg
            if rule == "substring_match":
                return pos if (gt_s and gt_s in comp_s) else neg
            if rule == "boxed_math":
                m = re.findall(r"\\\\boxed\\{([^}]*)\\}", comp_s)
                ans = m[-1].strip() if m else comp_s
                return pos if (gt_s and ans == gt_s) else neg
            if rule == "keyword_match":
                kws = reward_cfg.get("keywords") or []
                return pos if any(kw in comp_s for kw in kws) else neg
            if rule == "length_target":
                target = int(reward_cfg["target_tokens"])
                n_toks = max(1, len(comp_s.split()))
                return pos - abs(n_toks - target) / float(max(1, target))
            raise RuntimeError("unknown builtin reward rule: " + str(rule))
        return _score
    return lambda prompt, completion, row: 0.0

def _compute_token_logprobs(model, input_ids, attention_mask, prompt_len):
    import torch
    import torch.nn.functional as F
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    start = max(0, prompt_len - 1)
    return token_lp[:, start:]
'''
