"""Contract and protocol tests for the Axolotl training adapter on real CPU leases."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from multivac_rsi.candidate import Candidate, CandidateKind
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

_AXOLOTL_CLI_STUB = r'''
import json, pathlib, sys

cfg_path = pathlib.Path(sys.argv[1])
raw = cfg_path.read_text(encoding="utf-8")
try:
    import yaml
    cfg = yaml.safe_load(raw)
except ImportError:
    cfg = json.loads(raw)
assert cfg["push_to_hub"] is False
assert pathlib.Path(cfg["base_model"], "config.json").is_file()
assert len(cfg["datasets"]) == 1
assert pathlib.Path(cfg["datasets"][0]["path"]).is_file()

out_dir = pathlib.Path(cfg["output_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "trainer_state.json").write_text(
    json.dumps({
        "global_step": int(cfg.get("max_steps", 1)),
        "log_history": [{"step": 1, "loss": 2.0}, {"step": int(cfg.get("max_steps", 1)), "loss": 1.1}],
        "rl": cfg.get("rl"),
        "lora_model_dir": cfg.get("lora_model_dir"),
    }),
    encoding="utf-8",
)
# Create a symlink to confirm the adapter strips it before download
link = out_dir / "latest"
if not link.exists() and not link.is_symlink():
    link.symlink_to("trainer_state.json")

if cfg.get("adapter") in ("lora", "qlora"):
    (out_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": cfg.get("lora_r", 8), "adapter": cfg["adapter"],
                    "lora_model_dir": cfg.get("lora_model_dir")}),
        encoding="utf-8",
    )
    (out_dir / "adapter_model.safetensors").write_bytes(b"fake-axolotl-lora")
else:
    (out_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (out_dir / "model.safetensors").write_bytes(b"fake-axolotl-full")
'''


@pytest.fixture
def axolotl_env(tmp_path):
    task = TaskSpec(
        task_id="axolotl-proto",
        run_id="axolotl-proto",
        goal="Validate Axolotl training protocol",
        domain="training-protocol",
        feedback=FeedbackGranularity.AGGREGATE,
        budget=BudgetSpec(wall_s=300, gpu_s=0, llm_tokens=0),
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"base")

    sft_data = tmp_path / "sft.jsonl"
    sft_data.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}) + "\n",
        encoding="utf-8",
    )
    dpo_data = tmp_path / "dpo.jsonl"
    dpo_data.write_text(
        json.dumps({"prompt": "1+1?", "chosen": "2", "rejected": "3"}) + "\n",
        encoding="utf-8",
    )
    parent = tmp_path / "parent_lora"
    parent.mkdir()
    (parent / "adapter_config.json").write_text('{"peft_type":"LORA"}\n', encoding="utf-8")
    (parent / "adapter_model.safetensors").write_bytes(b"parent")

    fixture = tmp_path / "fixture"
    (fixture / "axolotl/cli").mkdir(parents=True)
    (fixture / "axolotl/__init__.py").write_text("", encoding="utf-8")
    (fixture / "axolotl/cli/__init__.py").write_text("", encoding="utf-8")
    (fixture / "axolotl/cli/train.py").write_text(_AXOLOTL_CLI_STUB, encoding="utf-8")
    meta = fixture / "axolotl-0.21.1.dist-info"
    meta.mkdir()
    (meta / "METADATA").write_text("Metadata-Version: 2.1\nName: axolotl\nVersion: 0.21.1\n", encoding="utf-8")

    store = host.artifacts
    refs = {
        "model": store.add_path(model),
        "data": store.add_path(sft_data),
        "dpo_data": store.add_path(dpo_data),
        "parent": store.add_path(parent),
        "fixture": store.add_path(fixture),
    }
    adapter = training_adapter_from_config({
        "adapter": "axolotl",
        "version": "0.21.1",
        "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 60},
        "env": {"PYTHONPATH": "{input:fixture}"},
        "required_algorithms": ["sft", "dpo", "orpo"],
    })
    try:
        yield host, adapter, refs
    finally:
        host.close()


def test_axolotl_entry_point_and_catalog():
    assert "axolotl" in default_training_registry().names("training")
    from multivac_rsi_trainers_builtin import axolotl

    entry = axolotl.registration.catalog_entry()
    assert entry.role == "train" and entry.id == "axolotl"
    assert entry.entrypoint == "registered:multivac_rsi.trainers:axolotl"


@pytest.mark.parametrize("algorithm,tuning,data_key,expected_file", [
    ("sft", "lora", "data", "adapter_model.safetensors"),
    ("sft", "qlora", "data", "adapter_model.safetensors"),
    ("sft", "full", "data", "model.safetensors"),
    ("dpo", "lora", "dpo_data", "adapter_model.safetensors"),
    ("orpo", "lora", "dpo_data", "adapter_model.safetensors"),
])
def test_axolotl_executes_cli_for_sft_dpo_orpo_and_full_or_lora(axolotl_env, algorithm, tuning, data_key, expected_file):
    host, adapter, refs = axolotl_env
    recipe = {
        "algorithm": algorithm,
        "finetuning_type": tuning,
        "sequence_len": 128,
        "micro_batch_size": 1,
        "max_steps": 3,
        "lora_r": 8,
    }
    plan = adapter.prepare(model=refs["model"], data=refs[data_key], recipe=recipe, artifacts=host.artifacts)
    plan = replace(plan, inputs={**plan.input_refs(), "fixture": refs["fixture"]})
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr
    out = Path(host.artifacts.resolve(result.candidate.artifacts[0]))
    assert (out / expected_file).is_file()
    assert not (out / "latest").exists()


def test_axolotl_parent_adapter_lineage(axolotl_env):
    host, adapter, refs = axolotl_env
    recipe = {"algorithm": "sft", "finetuning_type": "lora", "lora_model_dir": "{input:parent}", "max_steps": 2}
    plan = adapter.prepare(model=refs["model"], data=refs["data"], recipe=recipe, artifacts=host.artifacts)
    plan = replace(plan, inputs={**plan.input_refs(), "parent": refs["parent"], "fixture": refs["fixture"]})
    result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr
    out = Path(host.artifacts.resolve(result.candidate.artifacts[0]))
    cfg = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["lora_model_dir"]


@pytest.mark.parametrize("field", ["base_model", "output_dir", "datasets", "dataset_prepared_path", "push_to_hub"])
def test_axolotl_refuses_managed_fields_before_lease(axolotl_env, field):
    host, adapter, refs = axolotl_env
    with pytest.raises(TrainingInputError, match="bound by the adapter"):
        adapter.prepare(model=refs["model"], data=refs["data"], recipe={field: "bad"}, artifacts=host.artifacts)
    assert not host.gateway._live


def test_axolotl_validation_policy_and_output_refusals(axolotl_env, tmp_path):
    host, adapter, refs = axolotl_env
    with pytest.raises(TrainingInputError, match="only valid when finetuning_type is lora or qlora"):
        adapter.prepare(
            model=refs["model"], data=refs["data"],
            recipe={"finetuning_type": "full", "lora_model_dir": "{input:parent}"},
            artifacts=host.artifacts,
        )
    base = {"algorithm": "sft", "finetuning_type": "lora", "sequence_len": 4096, "max_steps": 4}
    policy = TrainingRecipePolicy(base_recipe=base, mutable_fields=("/max_steps", "/sequence_len"))
    bound = {"floor": 2048, "prompt_headroom_tokens": 512, "output_cap_tokens": 1536, "output_cap_from": "test"}
    assert check_training_sequence_length(base, bound=bound, adapter=adapter) == 4096
    with pytest.raises(TrainingInputError, match="below the 2048"):
        prepare_training_request(
            adapter, policy=policy, changes={"/sequence_len": 512},
            model=refs["model"], data=refs["data"], artifacts=host.artifacts, sequence_bound=bound,
        )
    plan = prepare_training_request(
        adapter, policy=policy, changes={"/max_steps": 8},
        model=refs["model"], data=refs["data"], artifacts=host.artifacts, sequence_bound=bound,
    )
    adapter.validate_authorized_recipe(plan, {**base, "max_steps": 8}, artifacts=host.artifacts)
    with pytest.raises(ValueError, match="differs from authorized changes"):
        adapter.validate_authorized_recipe(plan, {**base, "max_steps": 99}, artifacts=host.artifacts)

    # Output refusal: LoRA output containing full weights
    bad = tmp_path / "bad_out"
    bad.mkdir()
    (bad / "adapter_config.json").write_text("{}", encoding="utf-8")
    (bad / "adapter_model.safetensors").write_bytes(b"lora")
    (bad / "model.safetensors").write_bytes(b"full")
    cand = Candidate.new(CandidateKind.WEIGHTS, [host.artifacts.add_path(bad)])
    with pytest.raises(ValueError, match="unexpectedly contains full model weights"):
        adapter.validate_result(type("R", (), {"ok": True, "candidate": cand})(), artifacts=host.artifacts, plan=plan)
