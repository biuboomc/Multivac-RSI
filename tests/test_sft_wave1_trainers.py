"""Contract and protocol tests for Wave 1 SFT/Pretrain trainers (unsloth,
megatron_lm, litgpt) and the Host-pinned FSDP base verification harness.

All tests execute on real ``LocalProcessBackend`` CPU leases with lightweight
stub packages injected via ``PYTHONPATH`` + ``.dist-info/METADATA``, matching
``test_ms_swift_training.py`` and ``test_trl_training.py`` with zero GPUs.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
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
from multivac_rsi.training import (
    TrainingInputError,
    TrainingRecipePolicy,
    check_training_sequence_length,
    prepare_training_request,
)
from multivac_rsi.training_runtime import (
    default_training_registry,
    training_adapter_from_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_host(tmp_path: Path, name: str, train_gpu: int = 0) -> Host:
    task = TaskSpec(
        task_id=name,
        run_id=name,
        goal=f"Validate {name} training protocol",
        domain="training-protocol",
        feedback=FeedbackGranularity.AGGREGATE,
        budget=BudgetSpec(wall_s=300, gpu_s=0, llm_tokens=0),
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        roles=dev_open_role_table(train_gpu=train_gpu),
        isolation_label="dev-open",
    )
    return Host.create(task, LocalProcessBackend(tmp_path / f"{name}-units"), tmp_path / f"{name}-run")


def _write_dist_info(root: Path, dist_name: str, version: str) -> None:
    norm = dist_name.replace("-", "_")
    meta = root / f"{norm}-{version}.dist-info"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Entry-point discovery
# ---------------------------------------------------------------------------

def test_wave1_sft_trainers_registered_as_entry_points():
    registry = default_training_registry()
    names = set(registry.names("training"))
    assert {"unsloth", "megatron_lm", "litgpt"} <= names

    from multivac_rsi_trainers_builtin import litgpt, megatron_lm, unsloth

    for mod, expected_id in ((unsloth, "unsloth"), (megatron_lm, "megatron_lm"), (litgpt, "litgpt")):
        entry = mod.registration.catalog_entry()
        assert entry.role == "train"
        assert entry.id == expected_id
        assert entry.entrypoint == f"registered:multivac_rsi.trainers:{expected_id}"


# ---------------------------------------------------------------------------
# Unsloth adapter tests
# ---------------------------------------------------------------------------

_UNSLOTH_STUB = r'''
import json, pathlib

class _Param:
    def __init__(self):
        self.requires_grad = True
        self.device = "cpu"
        self.grad = None

class _Loss:
    def __init__(self, val):
        self._val = val
    def __truediv__(self, other):
        return _Loss(self._val / other)
    def backward(self):
        pass
    def detach(self):
        return self
    def item(self):
        return self._val

class _FakeModel:
    def __init__(self, is_lora=False, parent=None, cfg=None):
        self.is_lora = is_lora
        self.parent = parent
        self.cfg = cfg or {}
        self._p = _Param()
    def parameters(self):
        return [self._p]
    def train(self):
        return self
    def __call__(self, **kwargs):
        return type("Out", (), {"loss": _Loss(1.25)})()
    def save_pretrained(self, out):
        root = pathlib.Path(out)
        root.mkdir(parents=True, exist_ok=True)
        # Create a symlink to verify the prelude strips it before download.
        target = root / "marker.txt"
        target.write_text("ok", encoding="utf-8")
        link = root / "last-link"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target.name)
        if self.is_lora:
            (root / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": self.cfg.get("r", 8), "parent": self.parent}),
                encoding="utf-8",
            )
            (root / "adapter_model.safetensors").write_bytes(b"fake-unsloth-lora")
        else:
            (root / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            (root / "model.safetensors").write_bytes(b"fake-unsloth-full")

class _FakeEnc(dict):
    def to(self, device):
        return self

class _FakeIds:
    def clone(self):
        return self
    def __setitem__(self, k, v):
        pass

class _FakeTok:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    chat_template = None
    def __call__(self, texts, **kwargs):
        return _FakeEnc(input_ids=_FakeIds(), attention_mask=_FakeIds())
    def save_pretrained(self, out):
        pathlib.Path(out, "tokenizer_config.json").write_text("{}", encoding="utf-8")

class FastLanguageModel:
    @classmethod
    def from_pretrained(cls, model_name, max_seq_length=2048, dtype=None, load_in_4bit=False, local_files_only=True):
        assert pathlib.Path(model_name, "config.json").is_file()
        return _FakeModel(is_lora=False), _FakeTok()
    @classmethod
    def get_peft_model(cls, model, **kwargs):
        return _FakeModel(is_lora=True, cfg=kwargs)
'''

_TORCH_STUB = r'''
bfloat16 = "bfloat16"
float16 = "float16"
float32 = "float32"
long = "long"
bool = "bool"

class _Cuda:
    @staticmethod
    def is_available():
        return False
    @staticmethod
    def manual_seed_all(seed):
        pass
    @staticmethod
    def set_device(idx):
        pass
    @staticmethod
    def reset_peak_memory_stats(idx):
        pass
    @staticmethod
    def max_memory_allocated(idx):
        return 0

cuda = _Cuda()

def manual_seed(seed):
    pass

def device(name):
    return name

class _Tensor:
    def __init__(self, data=None, ndim=0):
        self.data = data
        self.ndim = ndim
    def float(self):
        return self
    def mean(self):
        return self
    def backward(self):
        pass
    def detach(self):
        return self
    def cpu(self):
        return self
    def item(self):
        return 0.75
    def __truediv__(self, other):
        return self
    def unsqueeze(self, d):
        return self
    def expand(self, *args):
        return self
    def contiguous(self):
        return self
    def reshape(self, *args):
        return self
    def size(self, dim=-1):
        return 16
    def __getitem__(self, item):
        return self
    def clone(self):
        return self
    def __setitem__(self, k, v):
        pass

def tensor(data, **kwargs):
    return _Tensor(data)

def triu(t, diagonal=1):
    return t

def ones(shape, **kwargs):
    return _Tensor(shape)

def arange(n, **kwargs):
    return _Tensor(list(range(n)))

def save(obj, path):
    import json, pathlib
    pathlib.Path(path).write_bytes(b"FAKE_TORCH_PT:" + json.dumps(str(type(obj))).encode())

def load(path, **kwargs):
    return {"model": {}}

class _Optim:
    class AdamW:
        def __init__(self, params, lr=1e-4, weight_decay=0.0):
            self.params = list(params)
            self.lr = lr
        def zero_grad(self, set_to_none=True):
            pass
        def step(self):
            pass

optim = _Optim()

class _Func:
    @staticmethod
    def logsigmoid(x):
        return _Tensor(0.5)
    @staticmethod
    def cross_entropy(logits, targets):
        return _Tensor(0.5)

class _Utils:
    @staticmethod
    def clip_grad_norm_(params, max_norm):
        return 0.0

class _NN:
    functional = _Func()
    utils = _Utils()

nn = _NN()

class _Dist:
    _init = False
    class ReduceOp:
        SUM = "SUM"
    @classmethod
    def is_initialized(cls):
        return cls._init
    @classmethod
    def init_process_group(cls, backend="gloo", rank=0, world_size=1):
        cls._init = True
    @classmethod
    def destroy_process_group(cls):
        cls._init = False
    @classmethod
    def barrier(cls):
        pass
    @classmethod
    def all_reduce(cls, tensor, op=None, group=None):
        pass

distributed = _Dist()
'''

_TRL_STUB = r'''
class SFTConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

class DPOConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

class _State:
    def __init__(self, max_steps):
        self.global_step = max_steps
        self.log_history = [{"step": i, "loss": round(2.0 - 0.1 * i, 4)} for i in range(1, max_steps + 1)]

class SFTTrainer:
    def __init__(self, model, train_dataset, args, processing_class=None):
        self.model = model
        self.train_dataset = train_dataset
        self.args = args
        self.state = _State(args.kwargs["max_steps"])
    def train(self):
        return None

class DPOTrainer(SFTTrainer):
    def __init__(self, model, ref_model, train_dataset, args, processing_class=None):
        super().__init__(model, train_dataset, args, processing_class=processing_class)
'''

_DATASETS_STUB = r'''
class Dataset:
    def __init__(self, rows):
        self.rows = rows
    @classmethod
    def from_list(cls, rows):
        return cls(list(rows))
    def __len__(self):
        return len(self.rows)
'''

_PEFT_STUB = r'''
import pathlib
from unsloth import _FakeModel

class PeftModel:
    @classmethod
    def from_pretrained(cls, model, adapter_path, is_trainable=True):
        assert pathlib.Path(adapter_path, "adapter_config.json").is_file()
        return _FakeModel(is_lora=True, parent=str(adapter_path))
'''


@pytest.fixture
def unsloth_env(tmp_path):
    host = _make_host(tmp_path, "unsloth-proto")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"base-weights")

    data = tmp_path / "sft.jsonl"
    data.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}) + "\n",
        encoding="utf-8",
    )
    dpo_data = tmp_path / "dpo.jsonl"
    dpo_data.write_text(
        json.dumps({"prompt": "1+1=", "chosen": "2", "rejected": "3"}) + "\n",
        encoding="utf-8",
    )

    parent_adapter = tmp_path / "parent_adapter"
    parent_adapter.mkdir()
    (parent_adapter / "adapter_config.json").write_text('{"peft_type":"LORA","r":8}\n', encoding="utf-8")
    (parent_adapter / "adapter_model.safetensors").write_bytes(b"parent-lora")

    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "unsloth.py").write_text(_UNSLOTH_STUB, encoding="utf-8")
    (fixture / "torch/distributed").mkdir(parents=True, exist_ok=True)
    (fixture / "torch/__init__.py").write_text(_TORCH_STUB, encoding="utf-8")
    (fixture / "torch/distributed/__init__.py").write_text(
        "_init = False\n"
        "class ReduceOp: SUM = 'SUM'\n"
        "def is_initialized(): return _init\n"
        "def init_process_group(backend='gloo', rank=0, world_size=1):\n"
        "    global _init; _init = True\n"
        "def destroy_process_group():\n"
        "    global _init; _init = False\n"
        "def barrier(): pass\n"
        "def all_reduce(tensor, op=None, group=None): pass\n",
        encoding="utf-8",
    )
    (fixture / "trl.py").write_text(_TRL_STUB, encoding="utf-8")
    (fixture / "datasets.py").write_text(_DATASETS_STUB, encoding="utf-8")
    (fixture / "peft.py").write_text(_PEFT_STUB, encoding="utf-8")
    _write_dist_info(fixture, "unsloth", "2026.10.11")

    store = host.artifacts
    refs = {
        "model": store.add_path(model),
        "data": store.add_path(data),
        "dpo_data": store.add_path(dpo_data),
        "parent_adapter": store.add_path(parent_adapter),
        "fixture": store.add_path(fixture),
    }
    adapter = training_adapter_from_config({
        "adapter": "unsloth",
        "version": "2026.10.11",
        "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 60},
        "env": {"PYTHONPATH": "{input:fixture}"},
        "required_algorithms": ["sft", "dpo"],
    })
    try:
        yield host, adapter, refs, fixture
    finally:
        host.close()


def test_unsloth_lora_trl_and_torch_backends_produce_verified_adapter(unsloth_env):
    host, adapter, refs, _ = unsloth_env
    for backend in ("trl", "torch"):
        recipe = {"stage": "sft", "finetuning_type": "lora", "trainer_backend": backend,
                  "lora_r": 8, "lora_alpha": 16, "max_steps": 3, "max_seq_length": 128}
        plan = adapter.prepare(model=refs["model"], data=refs["data"], recipe=recipe, artifacts=host.artifacts)
        plan = replace(plan, inputs={**plan.input_refs(), "fixture": refs["fixture"]})
        result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
        assert result.ok, result.exec.stderr
        out = Path(host.artifacts.resolve(result.candidate.artifacts[0]))
        assert (out / "adapter_config.json").is_file()
        assert (out / "adapter_model.safetensors").is_file()
        assert not (out / "last-link").exists()
        state = json.loads((out / "trainer_state.json").read_text(encoding="utf-8"))
        assert state["global_step"] == 3
        assert state["trainer_backend"] == backend


def test_unsloth_full_finetune_and_dpo_and_parent_lineage(unsloth_env):
    host, adapter, refs, _ = unsloth_env
    # Full fine-tune
    full_plan = adapter.prepare(
        model=refs["model"],
        data=refs["data"],
        recipe={"stage": "sft", "finetuning_type": "full", "trainer_backend": "trl", "max_steps": 2},
        artifacts=host.artifacts,
    )
    full_plan = replace(full_plan, inputs={**full_plan.input_refs(), "fixture": refs["fixture"]})
    full_res = adapter.train(full_plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert full_res.ok, full_res.exec.stderr
    assert (Path(host.artifacts.resolve(full_res.candidate.artifacts[0])) / "model.safetensors").is_file()

    # DPO
    dpo_plan = adapter.prepare(
        model=refs["model"],
        data=refs["dpo_data"],
        recipe={"stage": "dpo", "finetuning_type": "lora", "trainer_backend": "trl", "max_steps": 2},
        artifacts=host.artifacts,
    )
    dpo_plan = replace(dpo_plan, inputs={**dpo_plan.input_refs(), "fixture": refs["fixture"]})
    dpo_res = adapter.train(dpo_plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert dpo_res.ok, dpo_res.exec.stderr

    # Parent adapter continuation
    lin_plan = adapter.prepare(
        model=refs["model"],
        data=refs["data"],
        recipe={"stage": "sft", "finetuning_type": "lora", "adapter_name_or_path": "{input:parent_adapter}", "max_steps": 2},
        artifacts=host.artifacts,
    )
    lin_plan = replace(
        lin_plan,
        inputs={**lin_plan.input_refs(), "parent_adapter": refs["parent_adapter"], "fixture": refs["fixture"]},
    )
    lin_res = adapter.train(lin_plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert lin_res.ok, lin_res.exec.stderr
    cfg = json.loads((Path(host.artifacts.resolve(lin_res.candidate.artifacts[0])) / "adapter_config.json").read_text())
    assert cfg["parent"]


@pytest.mark.parametrize("field", ["model_name_or_path", "dataset_path", "output_dir", "push_to_hub"])
def test_unsloth_refuses_managed_fields_before_lease(unsloth_env, field):
    host, adapter, refs, _ = unsloth_env
    with pytest.raises(TrainingInputError, match="bound by the adapter"):
        adapter.prepare(model=refs["model"], data=refs["data"], recipe={field: "override"}, artifacts=host.artifacts)
    assert not host.gateway._live


def test_unsloth_input_validation_policy_and_sequence_hook(unsloth_env, tmp_path):
    host, adapter, refs, _ = unsloth_env
    with pytest.raises(TrainingInputError, match="not a directory"):
        adapter.prepare(model=refs["model"], data=refs["model"], recipe={}, artifacts=host.artifacts)
    with pytest.raises(TrainingInputError, match="only valid when finetuning_type is lora"):
        adapter.prepare(
            model=refs["model"],
            data=refs["data"],
            recipe={"finetuning_type": "full", "adapter_name_or_path": "{input:parent_adapter}"},
            artifacts=host.artifacts,
        )
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"unrelated": 1}\n', encoding="utf-8")
    with pytest.raises(TrainingInputError, match="supported shapes"):
        adapter.prepare(model=refs["model"], data=host.artifacts.add_path(bad), recipe={}, artifacts=host.artifacts)

    base = {"stage": "sft", "finetuning_type": "lora", "max_seq_length": 4096, "max_steps": 4}
    policy = TrainingRecipePolicy(base_recipe=base, mutable_fields=("/max_steps", "/max_seq_length"))
    bound = {"floor": 2048, "prompt_headroom_tokens": 512, "output_cap_tokens": 1536, "output_cap_from": "test"}
    assert check_training_sequence_length(base, bound=bound, adapter=adapter) == 4096
    with pytest.raises(TrainingInputError, match="below the 2048"):
        prepare_training_request(
            adapter, policy=policy, changes={"/max_seq_length": 512},
            model=refs["model"], data=refs["data"], artifacts=host.artifacts, sequence_bound=bound,
        )
    plan = prepare_training_request(
        adapter, policy=policy, changes={"/max_steps": 8},
        model=refs["model"], data=refs["data"], artifacts=host.artifacts, sequence_bound=bound,
    )
    adapter.validate_authorized_recipe(plan, {**base, "max_steps": 8}, artifacts=host.artifacts)
    with pytest.raises(ValueError, match="differs from authorized changes"):
        adapter.validate_authorized_recipe(plan, {**base, "max_steps": 99}, artifacts=host.artifacts)


# ---------------------------------------------------------------------------
# Megatron-LM adapter tests
# ---------------------------------------------------------------------------

_MEGATRON_PARALLEL_STUB = r'''
_tp = 1
_pp = 1
_cp = 1

def initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1):
    global _tp, _pp, _cp
    _tp = tensor_model_parallel_size
    _pp = pipeline_model_parallel_size
    _cp = context_parallel_size

def destroy_model_parallel():
    pass

def is_pipeline_first_stage():
    return True

def is_pipeline_last_stage():
    return True

def get_tensor_model_parallel_rank():
    return 0

def get_pipeline_model_parallel_rank():
    return 0

def get_data_parallel_rank():
    return 0

def get_data_parallel_world_size():
    return 1

def get_data_parallel_group():
    return None
'''

_MEGATRON_GPT_STUB = r'''
import torch

class GPTModel:
    def __init__(self, config, transformer_layer_spec, vocab_size, max_sequence_length, pre_process=True, post_process=True):
        self.config = config
        self.spec = transformer_layer_spec
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self._w = torch._Tensor([1.0])
    def to(self, device=None, dtype=None):
        return self
    def train(self):
        return self
    def parameters(self):
        return [self._w]
    def state_dict(self):
        return {"embedding.weight": self._w, "decoder._extra_state": None}
    def load_state_dict(self, state, strict=False):
        return None
    def __call__(self, input_ids, position_ids, attention_mask, labels=None):
        return torch._Tensor(0.42, ndim=0)
'''


@pytest.fixture
def megatron_env(tmp_path):
    host = _make_host(tmp_path, "megatron-proto")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 2, "vocab_size": 256}),
        encoding="utf-8",
    )
    data = tmp_path / "pretrain.jsonl"
    data.write_text(json.dumps({"text": "hello megatron core world"}) + "\n", encoding="utf-8")

    fixture = tmp_path / "fixture"
    (fixture / "megatron/core/models/gpt").mkdir(parents=True)
    (fixture / "megatron/core/transformer").mkdir(parents=True)
    (fixture / "megatron/core/tensor_parallel").mkdir(parents=True)
    (fixture / "megatron/__init__.py").write_text("", encoding="utf-8")
    (fixture / "megatron/core/__init__.py").write_text("", encoding="utf-8")
    (fixture / "megatron/core/parallel_state.py").write_text(_MEGATRON_PARALLEL_STUB, encoding="utf-8")
    (fixture / "megatron/core/models/__init__.py").write_text("", encoding="utf-8")
    (fixture / "megatron/core/models/gpt/__init__.py").write_text(_MEGATRON_GPT_STUB, encoding="utf-8")
    (fixture / "megatron/core/models/gpt/gpt_layer_specs.py").write_text(
        "def get_gpt_layer_local_spec(): return 'local_spec'\n"
        "def get_gpt_layer_with_transformer_engine_spec(): return 'te_spec'\n",
        encoding="utf-8",
    )
    (fixture / "megatron/core/transformer/__init__.py").write_text("", encoding="utf-8")
    (fixture / "megatron/core/transformer/transformer_config.py").write_text(
        "class TransformerConfig:\n    def __init__(self, **kw): self.__dict__.update(kw)\n",
        encoding="utf-8",
    )
    (fixture / "megatron/core/tensor_parallel/__init__.py").write_text("", encoding="utf-8")
    (fixture / "megatron/core/tensor_parallel/random.py").write_text(
        "def model_parallel_cuda_manual_seed(seed): pass\n",
        encoding="utf-8",
    )
    (fixture / "torch/distributed").mkdir(parents=True, exist_ok=True)
    (fixture / "torch/__init__.py").write_text(_TORCH_STUB, encoding="utf-8")
    (fixture / "torch/distributed/__init__.py").write_text(
        "_init = False\n"
        "class ReduceOp: SUM = 'SUM'\n"
        "def is_initialized(): return _init\n"
        "def init_process_group(backend='gloo', rank=0, world_size=1):\n"
        "    global _init; _init = True\n"
        "def destroy_process_group():\n"
        "    global _init; _init = False\n"
        "def barrier(): pass\n"
        "def all_reduce(tensor, op=None, group=None): pass\n",
        encoding="utf-8",
    )
    _write_dist_info(fixture, "megatron-core", "0.20.0")

    store = host.artifacts
    refs = {
        "model": store.add_path(model),
        "data": store.add_path(data),
        "fixture": store.add_path(fixture),
    }
    adapter = training_adapter_from_config({
        "adapter": "megatron_lm",
        "version": "0.20.0",
        "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 60},
        "env": {"PYTHONPATH": "{input:fixture}"},
        "required_algorithms": ["pretrain", "sft"],
    })
    try:
        yield host, adapter, refs, fixture
    finally:
        host.close()


def test_megatron_pretrain_and_checkpoint_continuation(megatron_env):
    host, adapter, refs, _ = megatron_env
    recipe = {
        "algorithm": "pretrain",
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "layer_spec": "local",
        "dtype": "bfloat16",
        "max_steps": 3,
        "seq_length": 32,
        "micro_batch_size": 2,
    }
    plan = adapter.prepare(model=refs["model"], data=refs["data"], recipe=recipe, artifacts=host.artifacts)
    plan = replace(plan, inputs={**plan.input_refs(), "fixture": refs["fixture"]})
    res1 = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert res1.ok, res1.exec.stderr
    ckpt1 = Path(host.artifacts.resolve(res1.candidate.artifacts[0]))
    assert (ckpt1 / "latest_checkpointed_iteration.txt").read_text().strip() == "3"
    assert (ckpt1 / "iter_0000003" / "mp_rank_00" / "model_optim_rng.pt").is_file()
    state1 = json.loads((ckpt1 / "trainer_state.json").read_text())
    assert state1["global_step"] == 3

    # Continue from checkpoint 1 -> iteration 6
    plan2 = adapter.prepare(model=res1.candidate.artifacts[0], data=refs["data"], recipe=recipe, artifacts=host.artifacts)
    plan2 = replace(plan2, inputs={**plan2.input_refs(), "fixture": refs["fixture"]})
    res2 = adapter.train(plan2, service=host.agent_context().train, artifacts=host.artifacts)
    assert res2.ok, res2.exec.stderr
    ckpt2 = Path(host.artifacts.resolve(res2.candidate.artifacts[0]))
    assert (ckpt2 / "latest_checkpointed_iteration.txt").read_text().strip() == "6"
    assert (ckpt2 / "iter_0000006" / "mp_rank_00" / "model_optim_rng.pt").is_file()


def test_megatron_topology_validation_refuses_bad_parallelism_before_lease(megatron_env):
    host, adapter, refs, _ = megatron_env
    # TP=2 on world_size=1
    with pytest.raises(TrainingInputError, match="must divide allocated world_size"):
        adapter.prepare(
            model=refs["model"], data=refs["data"],
            recipe={"tensor_model_parallel_size": 2},
            artifacts=host.artifacts,
        )
    # SP=True with TP=1
    with pytest.raises(TrainingInputError, match="sequence_parallel requires tensor_model_parallel_size > 1"):
        adapter.prepare(
            model=refs["model"], data=refs["data"],
            recipe={"sequence_parallel": True, "tensor_model_parallel_size": 1},
            artifacts=host.artifacts,
        )
    # hidden_size not divisible by num_attention_heads
    with pytest.raises(TrainingInputError, match="divisible by num_attention_heads"):
        adapter.prepare(
            model=refs["model"], data=refs["data"],
            recipe={"hidden_size": 100, "num_attention_heads": 3},
            artifacts=host.artifacts,
        )
    assert not host.gateway._live

    # 4-GPU adapter validates TP=2, PP=2 -> DP=1 cleanly
    adapter4 = training_adapter_from_config({
        "adapter": "megatron_lm",
        "version": "0.20.0",
        "lease": {"image": "gpu-label", "gpu": 4, "cpu": 4, "mem_gb": 32, "timeout_s": 60},
    })
    plan4 = adapter4.prepare(
        model=refs["model"],
        data=refs["data"],
        recipe={"tensor_model_parallel_size": 2, "pipeline_model_parallel_size": 2,
                "sequence_parallel": True, "num_layers": 4, "num_attention_heads": 4, "hidden_size": 128},
        artifacts=host.artifacts,
    )
    assert plan4.metadata["parallel_topology"]["data_parallel_size"] == 1
    assert plan4.metadata["parallel_topology"]["world_size"] == 4
    with pytest.raises(TrainingInputError, match="must divide allocated world_size"):
        adapter4.prepare(
            model=refs["model"], data=refs["data"],
            recipe={"tensor_model_parallel_size": 3},
            artifacts=host.artifacts,
        )


# ---------------------------------------------------------------------------
# LitGPT adapter tests
# ---------------------------------------------------------------------------

_LITGPT_MAIN_STUB = r'''
import pathlib, sys

mode = sys.argv[1]
out_idx = sys.argv.index("--out_dir")
out_dir = pathlib.Path(sys.argv[out_idx + 1])
final_dir = out_dir / "final"
final_dir.mkdir(parents=True, exist_ok=True)
(final_dir / "model_config.yaml").write_text("name: pythia-14m\nvocab_size: 256\n", encoding="utf-8")
if mode == "finetune_lora":
    (final_dir / "lit_model.pth.lora").write_bytes(b"fake-litgpt-lora-weights")
    (final_dir / "lit_model.pth").write_bytes(b"fake-litgpt-merged-weights")
else:
    (final_dir / "lit_model.pth").write_bytes(b"fake-litgpt-full-weights")
# Symlink to confirm cleanup
link = out_dir / "latest"
if not link.exists() and not link.is_symlink():
    link.symlink_to("final")
'''

_LITGPT_CONFIG_STUB = r'''
class Config:
    def __init__(self, name="custom", vocab_size=256, padded_vocab_size=256, n_layer=2, n_head=2, n_embd=64, block_size=64, **kw):
        self.name = name
        self.vocab_size = vocab_size
        self.padded_vocab_size = padded_vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.block_size = block_size
    @classmethod
    def from_name(cls, name):
        return cls(name=name)
'''

_LITGPT_MODEL_STUB = r'''
import torch

class GPT:
    def __init__(self, config):
        self.config = config
        self.max_seq_length = config.block_size
        self._p = type("P", (), {"requires_grad": True})()
    def parameters(self):
        return [self._p]
    def train(self):
        return self
    def load_state_dict(self, sd, strict=True):
        return None
    def state_dict(self):
        return {"lm_head.weight": torch._Tensor([1.0]), "lora_a": torch._Tensor([0.5])}
    def __call__(self, x):
        return torch._Tensor([0.1])
'''

_LITGPT_LORA_STUB = r'''
from litgpt.config import Config as BaseConfig
from litgpt.model import GPT as BaseGPT

class Config(BaseConfig):
    def __init__(self, lora_r=8, lora_alpha=16, lora_dropout=0.0, **kw):
        super().__init__(**kw)
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout

class GPT(BaseGPT):
    pass

def mark_only_lora_as_trainable(model):
    pass

def lora_filter(key, value):
    return "lora" in key
'''

_LIGHTNING_STUB = r'''
class Fabric:
    def __init__(self, accelerator="cpu", devices=1, precision="32-true"):
        self.device = "cpu"
    def seed_everything(self, seed):
        pass
    def setup(self, model, optimizer):
        return model, optimizer
    def backward(self, loss):
        pass
    def clip_gradients(self, model, optimizer, max_norm=1.0):
        pass
'''

_YAML_STUB = r'''
import json

def safe_load(text):
    out = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            v = v.strip()
            if v.isdigit():
                v = int(v)
            out[k.strip()] = v
    return out

def safe_dump(obj, sort_keys=True):
    return "".join(f"{k}: {v}\n" for k, v in sorted(obj.items()))
'''


@pytest.fixture
def litgpt_env(tmp_path):
    host = _make_host(tmp_path, "litgpt-proto")
    model = tmp_path / "lit_ckpt"
    model.mkdir()
    (model / "model_config.yaml").write_text("name: custom\nvocab_size: 256\npadded_vocab_size: 256\nn_layer: 2\nn_head: 2\nn_embd: 64\nblock_size: 64\n", encoding="utf-8")
    (model / "lit_model.pth").write_bytes(b"base-litgpt-weights")

    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"instruction": "2+2?", "input": "", "output": "4"}) + "\n", encoding="utf-8")

    fixture = tmp_path / "fixture"
    (fixture / "litgpt").mkdir(parents=True)
    (fixture / "litgpt/__init__.py").write_text("", encoding="utf-8")
    (fixture / "litgpt/__main__.py").write_text(_LITGPT_MAIN_STUB, encoding="utf-8")
    (fixture / "litgpt/config.py").write_text(_LITGPT_CONFIG_STUB, encoding="utf-8")
    (fixture / "litgpt/model.py").write_text(_LITGPT_MODEL_STUB, encoding="utf-8")
    (fixture / "litgpt/lora.py").write_text(_LITGPT_LORA_STUB, encoding="utf-8")
    (fixture / "lightning.py").write_text(_LIGHTNING_STUB, encoding="utf-8")
    (fixture / "yaml.py").write_text(_YAML_STUB, encoding="utf-8")
    (fixture / "torch/distributed").mkdir(parents=True, exist_ok=True)
    (fixture / "torch/__init__.py").write_text(_TORCH_STUB, encoding="utf-8")
    (fixture / "torch/distributed/__init__.py").write_text(
        "_init = False\n"
        "class ReduceOp: SUM = 'SUM'\n"
        "def is_initialized(): return _init\n"
        "def init_process_group(backend='gloo', rank=0, world_size=1):\n"
        "    global _init; _init = True\n"
        "def destroy_process_group():\n"
        "    global _init; _init = False\n"
        "def barrier(): pass\n"
        "def all_reduce(tensor, op=None, group=None): pass\n",
        encoding="utf-8",
    )
    _write_dist_info(fixture, "litgpt", "0.5.13")

    store = host.artifacts
    refs = {
        "model": store.add_path(model),
        "data": store.add_path(data),
        "fixture": store.add_path(fixture),
    }
    adapter = training_adapter_from_config({
        "adapter": "litgpt",
        "version": "0.5.13",
        "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 60},
        "env": {"PYTHONPATH": "{input:fixture}"},
        "required_algorithms": ["finetune_lora", "finetune_full", "pretrain", "sft"],
    })
    try:
        yield host, adapter, refs, fixture
    finally:
        host.close()


@pytest.mark.parametrize("algorithm,exec_mode,expected_file", [
    ("finetune_lora", "cli", "lit_model.pth.lora"),
    ("finetune_full", "cli", "lit_model.pth"),
    ("finetune_lora", "fabric", "lit_model.pth.lora"),
    ("pretrain", "fabric", "lit_model.pth"),
    ("sft", "cli", "lit_model.pth.lora"),
])
def test_litgpt_cli_and_fabric_modes(litgpt_env, algorithm, exec_mode, expected_file):
    host, adapter, refs, _ = litgpt_env
    recipe = {
        "algorithm": algorithm,
        "execution_mode": exec_mode,
        "precision": "32-true",
        "max_steps": 3,
        "micro_batch_size": 1,
        "global_batch_size": 2,
        "max_seq_length": 32,
    }
    plan = adapter.prepare(model=refs["model"], data=refs["data"], recipe=recipe, artifacts=host.artifacts)
    plan = replace(plan, inputs={**plan.input_refs(), "fixture": refs["fixture"]})
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr
    out = Path(host.artifacts.resolve(result.candidate.artifacts[0]))
    assert (out / "final" / "model_config.yaml").is_file()
    assert (out / "final" / expected_file).is_file()
    assert not (out / "latest").exists()


def test_litgpt_refuses_invalid_inputs_before_lease(litgpt_env, tmp_path):
    host, adapter, refs, _ = litgpt_env
    with pytest.raises(TrainingInputError, match="bound by the adapter"):
        adapter.prepare(model=refs["model"], data=refs["data"], recipe={"out_dir": "/tmp/x"}, artifacts=host.artifacts)
    with pytest.raises(TrainingInputError, match="multiple of micro_batch_size"):
        adapter.prepare(
            model=refs["model"], data=refs["data"],
            recipe={"micro_batch_size": 4, "global_batch_size": 6},
            artifacts=host.artifacts,
        )
    no_weights = tmp_path / "empty_ckpt"
    no_weights.mkdir()
    (no_weights / "model_config.yaml").write_text("name: x\n", encoding="utf-8")
    with pytest.raises(TrainingInputError, match="requires checkpoint weights"):
        adapter.prepare(
            model=host.artifacts.add_path(no_weights),
            data=refs["data"],
            recipe={"algorithm": "finetune_lora"},
            artifacts=host.artifacts,
        )
    assert not host.gateway._live


# ---------------------------------------------------------------------------
# FSDP base verification harness test (via built-in pinned_program adapter)
# ---------------------------------------------------------------------------

_FSDP_TORCH_STUB = _TORCH_STUB + r'''
class _FSDPMod:
    class ShardingStrategy:
        FULL_SHARD = "FULL_SHARD"
        SHARD_GRAD_OP = "SHARD_GRAD_OP"
        NO_SHARD = "NO_SHARD"
        HYBRID_SHARD = "HYBRID_SHARD"
    class StateDictType:
        FULL_STATE_DICT = "FULL_STATE_DICT"
    class FullStateDictConfig:
        def __init__(self, offload_to_cpu=True, rank0_only=True):
            pass
    class MixedPrecision:
        def __init__(self, param_dtype=None, reduce_dtype=None, buffer_dtype=None):
            pass
    class FullyShardedDataParallel:
        def __init__(self, module, **kw):
            self.module = module
            self.kw = kw
        def train(self):
            return self
        def parameters(self):
            return self.module.parameters()
        def __call__(self, **kw):
            return self.module(**kw)
        def clip_grad_norm_(self, max_norm):
            return 0.0
        def state_dict(self):
            return {"weight": _Tensor([1.0])}
        @staticmethod
        def state_dict_type(model, state_dict_type, config):
            class _Ctx:
                def __enter__(self): return None
                def __exit__(self, *a): return False
            return _Ctx()

distributed.fsdp = _FSDPMod()
'''

_TRANSFORMERS_STUB = r'''
import json, pathlib
import torch

class _FakeModel:
    def to(self, device):
        return self
    def parameters(self):
        return [torch._Tensor([1.0])]
    def __call__(self, **kw):
        return type("Out", (), {"loss": torch._Tensor(0.55)})()
    def save_pretrained(self, out, state_dict=None, safe_serialization=True):
        p = pathlib.Path(out)
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text(json.dumps({"model_type": "gpt2"}), encoding="utf-8")
        (p / "model.safetensors").write_bytes(b"fake-fsdp-checkpoint")

class _FakeEnc(dict):
    def to(self, device):
        return self

class _FakeTok:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    chat_template = None
    def __call__(self, texts, **kw):
        return _FakeEnc(input_ids=torch._Tensor([1, 2]), attention_mask=torch._Tensor([1, 1]))
    def save_pretrained(self, out):
        pathlib.Path(out, "tokenizer_config.json").write_text("{}", encoding="utf-8")

class AutoModelForCausalLM:
    @classmethod
    def from_pretrained(cls, path, **kw):
        return _FakeModel()

class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, path, **kw):
        return _FakeTok()
'''


def test_fsdp_smoke_harness_runs_via_pinned_program_adapter(tmp_path):
    program = REPO_ROOT / "examples" / "adapter_smoke" / "fsdp_train_smoke.py"
    assert program.is_file()
    program_sha = hashlib.sha256(program.read_bytes()).hexdigest()

    host = _make_host(tmp_path, "fsdp-proto")
    try:
        model = tmp_path / "model"
        model.mkdir()
        (model / "config.json").write_text('{"model_type":"gpt2"}\n', encoding="utf-8")
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "train.jsonl").write_text(
            json.dumps({"instruction": "1+1?", "input": "", "output": "2"}) + "\n",
            encoding="utf-8",
        )
        fixture = tmp_path / "fixture"
        (fixture / "torch/distributed").mkdir(parents=True)
        (fixture / "torch/__init__.py").write_text(_TORCH_STUB + "\n__version__ = '2.10.0+stub'\n", encoding="utf-8")
        (fixture / "torch/distributed/__init__.py").write_text(
            "_init = False\n"
            "def is_initialized(): return _init\n"
            "def init_process_group(backend='gloo', rank=0, world_size=1):\n"
            "    global _init; _init = True\n"
            "def destroy_process_group():\n"
            "    global _init; _init = False\n",
            encoding="utf-8",
        )
        (fixture / "torch/distributed/fsdp.py").write_text(
            "import torch\n"
            "class ShardingStrategy:\n"
            "    FULL_SHARD = 'FULL_SHARD'\n"
            "    SHARD_GRAD_OP = 'SHARD_GRAD_OP'\n"
            "    NO_SHARD = 'NO_SHARD'\n"
            "    HYBRID_SHARD = 'HYBRID_SHARD'\n"
            "class StateDictType:\n"
            "    FULL_STATE_DICT = 'FULL_STATE_DICT'\n"
            "class FullStateDictConfig:\n"
            "    def __init__(self, offload_to_cpu=True, rank0_only=True): pass\n"
            "class MixedPrecision:\n"
            "    def __init__(self, param_dtype=None, reduce_dtype=None, buffer_dtype=None): pass\n"
            "class FullyShardedDataParallel:\n"
            "    def __init__(self, module, **kw): self.module = module; self.kw = kw\n"
            "    def train(self): return self\n"
            "    def parameters(self): return self.module.parameters()\n"
            "    def __call__(self, **kw): return self.module(**kw)\n"
            "    def clip_grad_norm_(self, max_norm): return 0.0\n"
            "    def state_dict(self): return {'weight': torch._Tensor([1.0])}\n"
            "    @staticmethod\n"
            "    def state_dict_type(model, state_dict_type, config):\n"
            "        class _Ctx:\n"
            "            def __enter__(self): return None\n"
            "            def __exit__(self, *a): return False\n"
            "        return _Ctx()\n",
            encoding="utf-8",
        )
        (fixture / "transformers.py").write_text(_TRANSFORMERS_STUB, encoding="utf-8")

        store = host.artifacts
        model_ref = store.add_path(model)
        data_ref = store.add_path(data_dir)
        adapter = training_adapter_from_config({
            "adapter": "pinned_program",
            "algorithm": "fsdp_sft",
            "program": str(program),
            "program_sha256": program_sha,
            "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 60},
            "env": {"PYTHONPATH": str(fixture), "FSDP_FORCE_CPU": "1"},
            "required_output_files": ["config.json", "trainer_state.json"],
            "nonempty_output_globs": ["model*.safetensors"],
        })
        plan = adapter.prepare(
            model=model_ref,
            data=data_ref,
            recipe={"max_steps": 3, "sharding_strategy": "FULL_SHARD", "dtype": "float32"},
            artifacts=store,
        )
        result = adapter.train(plan, service=host.agent_context().train, artifacts=store)
        assert result.ok, result.exec.stderr
        out = Path(store.resolve(result.candidate.artifacts[0]))
        state = json.loads((out / "trainer_state.json").read_text(encoding="utf-8"))
        assert state["global_step"] == 3
        assert state["fsdp_sharding_strategy"] == "FULL_SHARD"
        assert (out / "model.safetensors").is_file()
    finally:
        host.close()


def test_unsloth_validate_result_refuses_mismatched_output_shapes(unsloth_env, tmp_path):
    host, adapter, refs, _ = unsloth_env
    from multivac_rsi.candidate import Candidate, CandidateKind
    from multivac_rsi.services import TrainResult

    # LoRA plan whose output also contains full weights must be refused
    plan = adapter.prepare(
        model=refs["model"], data=refs["data"],
        recipe={"stage": "sft", "finetuning_type": "lora", "max_steps": 1},
        artifacts=host.artifacts,
    )
    bad_out = tmp_path / "bad_unsloth_out"
    bad_out.mkdir()
    (bad_out / "adapter_config.json").write_text("{}", encoding="utf-8")
    (bad_out / "adapter_model.safetensors").write_bytes(b"lora")
    (bad_out / "model.safetensors").write_bytes(b"full")
    cand = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(bad_out)])
    fake_res = type("R", (), {"ok": True, "candidate": cand})()
    with pytest.raises(ValueError, match="unexpectedly contains full model weights"):
        adapter.validate_result(fake_res, artifacts=host.artifacts, plan=plan)

    # Full plan missing model weights must be refused
    full_plan = adapter.prepare(
        model=refs["model"], data=refs["data"],
        recipe={"stage": "sft", "finetuning_type": "full", "max_steps": 1},
        artifacts=host.artifacts,
    )
    empty_full = tmp_path / "empty_full"
    empty_full.mkdir()
    (empty_full / "config.json").write_text("{}", encoding="utf-8")
    cand2 = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(empty_full)])
    fake_res2 = type("R", (), {"ok": True, "candidate": cand2})()
    with pytest.raises(ValueError, match="not a saved HuggingFace model checkpoint"):
        adapter.validate_result(fake_res2, artifacts=host.artifacts, plan=full_plan)


def test_megatron_validate_result_refuses_missing_tracker_or_weights(megatron_env, tmp_path):
    host, adapter, refs, _ = megatron_env
    from multivac_rsi.candidate import Candidate, CandidateKind

    bad1 = tmp_path / "meg_bad1"
    bad1.mkdir()
    cand1 = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(bad1)])
    with pytest.raises(ValueError, match="latest_checkpointed_iteration.txt"):
        adapter.validate_result(type("R", (), {"ok": True, "candidate": cand1})(), artifacts=host.artifacts)

    bad2 = tmp_path / "meg_bad2"
    bad2.mkdir()
    (bad2 / "latest_checkpointed_iteration.txt").write_text("5\n", encoding="utf-8")
    (bad2 / "iter_0000005" / "mp_rank_00").mkdir(parents=True)
    cand2 = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(bad2)])
    with pytest.raises(ValueError, match="no non-empty model_optim_rng.pt"):
        adapter.validate_result(type("R", (), {"ok": True, "candidate": cand2})(), artifacts=host.artifacts)


def test_litgpt_validate_result_refuses_missing_lora_or_full_weights(litgpt_env, tmp_path):
    host, adapter, refs, _ = litgpt_env
    from multivac_rsi.candidate import Candidate, CandidateKind

    lora_plan = adapter.prepare(
        model=refs["model"], data=refs["data"],
        recipe={"algorithm": "finetune_lora", "max_steps": 1},
        artifacts=host.artifacts,
    )
    bad_lora = tmp_path / "lit_bad_lora"
    (bad_lora / "final").mkdir(parents=True)
    (bad_lora / "final" / "model_config.yaml").write_text("name: x\n", encoding="utf-8")
    cand1 = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(bad_lora)])
    with pytest.raises(ValueError, match="lit_model.pth.lora"):
        adapter.validate_result(type("R", (), {"ok": True, "candidate": cand1})(), artifacts=host.artifacts, plan=lora_plan)

    full_plan = adapter.prepare(
        model=refs["model"], data=refs["data"],
        recipe={"algorithm": "finetune_full", "max_steps": 1},
        artifacts=host.artifacts,
    )
    cand2 = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(bad_lora)])
    with pytest.raises(ValueError, match="lit_model.pth"):
        adapter.validate_result(type("R", (), {"ok": True, "candidate": cand2})(), artifacts=host.artifacts, plan=full_plan)
