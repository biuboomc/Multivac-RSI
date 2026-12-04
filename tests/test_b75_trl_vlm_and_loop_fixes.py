"""Tests for Batch 75: TRL VLM + assistant_only_loss, max-tokens nudges, and loop fixes."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.improvement_object import ObjectDeclaration, ObjectKind, ObjectPart, PartRole, VersionLedger
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.loop_operations import declared, panel
from multivac_rsi_algo_flashrsi import operations as flashrsi
from multivac_rsi_algo_gepa import operations as gepa
from multivac_rsi_algo_rsihub import operations as rsihub
from multivac_rsi.loop_operations.part_edit import strip_markdown_code_fence
from multivac_rsi.op_definitions import OpDefStore
from multivac_rsi.runner.engines import (
    DSH_MAX_TOKENS_NUDGE_LIMIT,
    DSH_MAX_TOKENS_NUDGE_PROMPT,
    DshHarness,
    _dsh_last_step_had_tool_call,
)
from multivac_rsi.runner.harness import HarnessMessage, HarnessTurnResult
from multivac_rsi.runner.own_loop import MAX_TOKENS_NUDGE_PROMPT, run_owned_session
from multivac_rsi_trainers_builtin.trl import TrlSftAdapter
from multivac_rsi.training import LENGTH_FILTER_SOURCE, TrainingInputError


# ---------------------------------------------------------------------------
# 1. TRL VLM LENGTH_FILTER_SOURCE + TrlSftAdapter + assistant_only_loss
# ---------------------------------------------------------------------------

_VLM_PROCESSOR_STUB = """
import json

class _Encoding(dict):
    pass

class _Tokenizer:
    chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    def get_vocab(self):
        return {"a" * 16: 0, "tok": 1}
    def get_added_vocab(self):
        return {}
    all_special_tokens = ("<|endoftext|>",)
    def __call__(self, text, add_special_tokens=True):
        return _Encoding({"input_ids": list(range(len(str(text))))})
    def apply_chat_template(self, messages, tokenize=True, return_dict=True,
                            add_generation_prompt=False, chat_template=None):
        total = 0
        for m in messages:
            c = m.get("content", "")
            total += len(c) if isinstance(c, str) else sum(len(str(p.get("text", ""))) for p in c if isinstance(p, dict))
        if chat_template and "{% generation %}" in chat_template:
            total += 500
        if not tokenize:
            return "rendered:" + str(total)
        return _Encoding({"input_ids": list(range(total))})

class _Processor:
    min_pixels = 28 * 28 * 4
    patch_size = 14
    merge_size = 2
    def __init__(self):
        self.tokenizer = _Tokenizer()
    def apply_chat_template(self, messages, tokenize=True, return_dict=True,
                            add_generation_prompt=False, chat_template=None):
        if tokenize:
            raise TypeError("apply_chat_template(tokenize=True) does not accept path strings")
        text_len = 0
        img_count = 0
        for m in messages:
            c = m.get("content", "")
            if isinstance(c, str):
                text_len += len(c)
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, dict):
                        if str(p.get("type", "")).startswith("image") or "image" in p:
                            img_count += 1
                        else:
                            text_len += len(str(p.get("text", "")))
        extra = 500 if (chat_template and "{% generation %}" in chat_template) else 0
        return json.dumps({"text_len": text_len + extra, "img_count": img_count})
    def __call__(self, text, images=None):
        meta = json.loads(text)
        img_tokens = sum((img.size[0] * img.size[1]) for img in (images or []))
        total = meta["text_len"] + img_tokens
        return _Encoding({"input_ids": list(range(total))})

class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        return _Tokenizer()

class AutoProcessor:
    @staticmethod
    def from_pretrained(path):
        return _Processor()
"""


def _write_png(path: Path, size: tuple[int, int] = (20, 20)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(10, 20, 30))
    img.save(path, format="PNG")


def _run_vlm_filter(tmp_path: Path, rows: list[dict], *, max_length: int,
                    fraction: float = 0.0, assistant_only_loss: bool = False,
                    with_trl_stub: bool = False, extra_stub: str = ""):
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "transformers.py").write_text(_VLM_PROCESSOR_STUB + extra_stub, encoding="utf-8")
    if with_trl_stub:
        trl_dir = stub / "trl" / "trainer"
        trl_dir.mkdir(parents=True, exist_ok=True)
        (stub / "trl" / "__init__.py").write_text("", encoding="utf-8")
        (trl_dir / "__init__.py").write_text("", encoding="utf-8")
        (trl_dir / "sft_trainer.py").write_text(
            "def get_training_chat_template(tok):\n"
            "    return '{% generation %}{{ messages }}{% endgeneration %}'\n",
            encoding="utf-8",
        )
    dataset = tmp_path / "data"
    dataset.mkdir(exist_ok=True)
    (dataset / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    filtered = tmp_path / "filtered"
    note = tmp_path / "length_filter.json"
    spec: dict[str, object] = {
        "dataset_input": "data",
        "tokenizer_input": "model",
        "max_length": max_length,
        "text_field": "text",
        "max_dropped_fraction": fraction,
    }
    if assistant_only_loss:
        spec["assistant_only_loss"] = True
        spec["chat_template_resolvers"] = [
            "trl.trainer.sft_trainer:get_training_chat_template",
            "trl:get_training_chat_template",
        ]
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(filtered), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"},
    )
    body = json.loads(note.read_text(encoding="utf-8")) if note.exists() else None
    copy = filtered / "train.jsonl"
    kept = (
        [json.loads(line) for line in copy.read_text(encoding="utf-8").splitlines() if line.strip()]
        if copy.exists() else None
    )
    return completed, body, kept


def test_vlm_top_level_images_with_placeholders_and_prompt_completion(tmp_path):
    dataset = tmp_path / "data"
    _write_png(dataset / "images" / "small.png", size=(10, 10))
    _write_png(dataset / "images" / "large.png", size=(100, 100))
    rows = [
        {
            "messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]}],
            "images": ["images/small.png"],
        },
        {
            "prompt": "describe",
            "completion": "a large screenshot",
            "image": "images/large.png",
        },
    ]
    completed, body, kept = _run_vlm_filter(tmp_path, rows, max_length=500, fraction=0.5)
    assert completed.returncode == 0, completed.stderr
    assert body["samples"] == 2
    assert body["kept"] == 1
    assert body["dropped_over_length"]["count"] == 1
    assert body["dropped_over_length"]["longest_dropped_tokens"] == (
        10000 + len("describe") + len("a large screenshot")
    )
    assert body["rebound"] is True
    assert "images" in body["carried_over"]
    assert (tmp_path / "filtered" / "images").is_symlink()
    assert kept == [rows[0]]


def test_vlm_rejects_traversal_symlink_and_missing_images(tmp_path):
    dataset = tmp_path / "data"
    dataset.mkdir()
    outside = tmp_path / "outside.png"
    _write_png(outside)

    rows_trav = [{"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": ["../outside.png"]}]
    res, _, _ = _run_vlm_filter(tmp_path, rows_trav, max_length=4096)
    assert res.returncode == 4
    assert "traverses outside" in res.stderr

    rows_abs = [{"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": [str(outside)]}]
    res, _, _ = _run_vlm_filter(tmp_path, rows_abs, max_length=4096)
    assert res.returncode == 4
    assert "must be relative" in res.stderr

    (dataset / "images").mkdir(exist_ok=True)
    link_path = dataset / "images" / "sym.png"
    link_path.symlink_to(outside)
    rows_sym = [{"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": ["images/sym.png"]}]
    res, _, _ = _run_vlm_filter(tmp_path, rows_sym, max_length=4096)
    assert res.returncode == 4
    assert "symlink" in res.stderr
    link_path.unlink()

    rows_missing = [{"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": ["images/nope.png"]}]
    res, _, _ = _run_vlm_filter(tmp_path, rows_missing, max_length=4096)
    assert res.returncode == 4
    assert "does not exist" in res.stderr


def test_assistant_only_loss_measurement_via_trl_template_and_refusal_when_missing(tmp_path):
    rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}]
    res_fail, _, _ = _run_vlm_filter(
        tmp_path, rows, max_length=4096, assistant_only_loss=True, with_trl_stub=False,
    )
    assert res_fail.returncode == 4
    assert "assistant_only_loss" in res_fail.stderr

    res_ok, body, _ = _run_vlm_filter(
        tmp_path, rows, max_length=4096, assistant_only_loss=True, with_trl_stub=True,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert body["longest_sample_tokens"] == 4 + 500


def test_trl_adapter_check_local_dataset_vlm_and_describe(tmp_path):
    from multivac_rsi.artifacts import ArtifactStore

    adapter = TrlSftAdapter(
        lease=LeaseSpec(role=Role.TRAIN, image="img@sha256:" + "a" * 64, gpu=1, cpu=4, mem_gb=32, timeout_s=600),
        version="1.17.1",
        max_dropped_fraction=0.1,
    )
    caps = adapter.capabilities()
    data_doc = caps.input_contract["data"]["multimodal"]
    assert "images" in data_doc and "max_length" in data_doc
    assert "assistant_only_loss" in caps.input_contract["recipe"]

    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    model_ref = artifacts.add_path(model_dir, "model")

    good_dir = tmp_path / "good_data"
    _write_png(good_dir / "images" / "shot.png")
    (good_dir / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": ["images/shot.png"]}) + "\n",
        encoding="utf-8",
    )
    good_ref = artifacts.add_path(good_dir, "good_data")
    plan = adapter.prepare(
        model=model_ref, data=good_ref,
        recipe={"max_length": 4096, "assistant_only_loss": True},
        artifacts=artifacts,
    )
    assert dict(plan.length_filter)["assistant_only_loss"] is True
    plan_default = adapter.prepare(
        model=model_ref, data=good_ref,
        recipe={"max_length": 4096},
        artifacts=artifacts,
    )
    assert "assistant_only_loss" not in dict(plan_default.length_filter)

    bad_dir = tmp_path / "bad_data"
    bad_dir.mkdir()
    (bad_dir / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": ["images/missing.png"]}) + "\n",
        encoding="utf-8",
    )
    bad_ref = artifacts.add_path(bad_dir, "bad_data")
    with pytest.raises(TrainingInputError, match="missing file"):
        adapter.prepare(model=model_ref, data=bad_ref, recipe={"max_length": 4096}, artifacts=artifacts)

    trav_dir = tmp_path / "trav_data"
    trav_dir.mkdir()
    (trav_dir / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": ["../escape.png"]}) + "\n",
        encoding="utf-8",
    )
    trav_ref = artifacts.add_path(trav_dir, "trav_data")
    with pytest.raises(TrainingInputError, match="escapes"):
        adapter.prepare(model=model_ref, data=trav_ref, recipe={"max_length": 4096}, artifacts=artifacts)

    with pytest.raises(TrainingInputError, match="boolean"):
        adapter.prepare(
            model=model_ref, data=good_ref,
            recipe={"max_length": 4096, "assistant_only_loss": "yes"},
            artifacts=artifacts,
        )


# ---------------------------------------------------------------------------
# 2. DSH & own_loop max-tokens continuation nudge
# ---------------------------------------------------------------------------

def _install_dsh_sdk(monkeypatch, responses):
    prompts = []

    class SDK:
        def __init__(self, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def run(self, prompt, session_id=None):
            prompts.append(prompt)
            idx = min(len(prompts) - 1, len(responses) - 1)
            return responses[idx]

    mod = types.ModuleType("deepseek_harness")
    mod.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", mod)
    return prompts


def test_dsh_max_tokens_nudge_recovers_within_limit(tmp_path, monkeypatch):
    (tmp_path / ".rsi").mkdir()
    responses = [
        SimpleNamespace(final_response="", finish_reason="max-tokens", events=[{"type": "step/start"}]),
        SimpleNamespace(final_response="final answer", finish_reason="stop", events=[{"type": "turn/end"}]),
    ]
    prompts = _install_dsh_sdk(monkeypatch, responses)
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        res = harness.run_turn("solve it", session_id="s1")
        assert res.status == "ok"
        assert res.messages[1].content == "final answer"
        assert res.messages[1].meta["max_tokens_nudges"] == 1
        assert res.messages[1].meta["empty_final_response"] is False
        assert prompts == ["solve it", DSH_MAX_TOKENS_NUDGE_PROMPT]
    finally:
        harness.stop()


def test_dsh_max_tokens_nudge_respects_limit_tool_call_and_deadline(tmp_path, monkeypatch):
    (tmp_path / ".rsi").mkdir()

    responses = [
        SimpleNamespace(final_response="", finish_reason="length", events=[]),
        SimpleNamespace(final_response="", finish_reason="length", events=[]),
        SimpleNamespace(final_response="", finish_reason="length", events=[]),
    ]
    prompts = _install_dsh_sdk(monkeypatch, responses)
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        r1 = harness.run_turn("turn1", session_id="s-limit")
        assert r1.messages[1].meta["max_tokens_nudges"] == DSH_MAX_TOKENS_NUDGE_LIMIT
        assert r1.messages[1].meta["max_tokens_nudges_exhausted"] is True
        assert "[dsh] finish_reason='length' (empty final_response)" in r1.messages[1].content
        assert len(prompts) == 3
        r2 = harness.run_turn("turn2", session_id="s-limit")
        assert len(prompts) == 4
        assert "max_tokens_nudges" not in r2.messages[1].meta
        assert r2.messages[1].meta["max_tokens_nudges_exhausted"] is True
    finally:
        harness.stop()

    tool_events = [{"type": "step/start"}, {"type": "tool/call", "data": {"name": "bash"}}]
    assert _dsh_last_step_had_tool_call(tool_events) is True
    assert _dsh_last_step_had_tool_call([*tool_events, {"type": "step/start"}, {"type": "assistant/message"}]) is False
    prompts_tool = _install_dsh_sdk(
        monkeypatch,
        [SimpleNamespace(final_response="", finish_reason="length", events=tool_events)],
    )
    h2 = DshHarness()
    h2.start(workdir=tmp_path, config={})
    try:
        rt = h2.run_turn("with tool", session_id="s-tool")
        assert len(prompts_tool) == 1
        assert rt.messages[1].meta["max_tokens_nudges_exhausted"] is True
    finally:
        h2.stop()

    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", str(time.time() + 30.0))
    prompts_dl = _install_dsh_sdk(
        monkeypatch,
        [SimpleNamespace(final_response="", finish_reason="length", events=[])],
    )
    h3 = DshHarness()
    h3.start(workdir=tmp_path, config={})
    try:
        h3.run_turn("tight deadline", session_id="s-dl")
        assert len(prompts_dl) == 1
    finally:
        h3.stop()
    monkeypatch.delenv("RSI_SESSION_DEADLINE_AT", raising=False)

    monkeypatch.setenv("RSI_DSH_MAX_TOKENS_NUDGES", "0")
    prompts_off = _install_dsh_sdk(
        monkeypatch,
        [SimpleNamespace(final_response="", finish_reason="max_tokens", events=[])],
    )
    h4 = DshHarness()
    h4.start(workdir=tmp_path, config={})
    try:
        h4.run_turn("disabled", session_id="s-off")
        assert len(prompts_off) == 1
    finally:
        h4.stop()


def test_own_loop_generic_max_tokens_nudge_and_no_double_nudge(tmp_path):
    (tmp_path / ".rsi").mkdir()
    seen_prompts = []

    class FakeHarness:
        def run_turn(self, prompt, *, session_id=None):
            seen_prompts.append(prompt)
            if len(seen_prompts) == 1:
                return HarnessTurnResult(
                    messages=(
                        HarnessMessage(role="user", content=prompt),
                        HarnessMessage(role="assistant", content="", meta={"finish_reason": "length", "empty_final_response": True}),
                    ),
                    status="ok",
                )
            return HarnessTurnResult(
                messages=(
                    HarnessMessage(role="user", content=prompt),
                    HarnessMessage(role="assistant", content="done", meta={"stop": True, "finish_reason": "stop", "empty_final_response": False}),
                ),
                status="ok",
            )

    report = run_owned_session(
        FakeHarness(),
        prompt="start",
        workdir=tmp_path,
        stop=IterationStop.from_mapping({"mode": "agent_decides"}),
        progress_reader=lambda: {"completed_attempts": 0},
        continuation_retries=0,
    )
    assert report["stop"] == "agent"
    assert report["turns"] == 2
    assert seen_prompts == ["start", MAX_TOKENS_NUDGE_PROMPT]

    seen2 = []

    class ExhaustedHarness:
        def run_turn(self, prompt, *, session_id=None):
            seen2.append(prompt)
            return HarnessTurnResult(
                messages=(
                    HarnessMessage(role="user", content=prompt),
                    HarnessMessage(
                        role="assistant", content="",
                        meta={"finish_reason": "length", "empty_final_response": True, "max_tokens_nudges_exhausted": True},
                    ),
                ),
                status="ok",
            )

    report2 = run_owned_session(
        ExhaustedHarness(),
        prompt="start",
        workdir=tmp_path,
        stop=IterationStop.from_mapping({"mode": "agent_decides"}),
        progress_reader=lambda: {"completed_attempts": 0},
        continuation_retries=0,
    )
    assert report2["stop"] == "continuation_missing"
    assert len(seen2) == 1


# ---------------------------------------------------------------------------
# 3. Loop fixes: GEPA scalar elitist, FlashRSI elitist + round-unique, code fences
# ---------------------------------------------------------------------------

def _make_world(tmp_path: Path, *, filename: str = "solve.py", content: str = "def f():\n    return 0\n"):
    root = tmp_path / "workspace"
    (root / "solver").mkdir(parents=True)
    (root / "solver" / filename).write_text(content, encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="obj-1",
        kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver", mutable=True),),
    )
    workroot = tmp_path / "workroot"
    workroot.mkdir()
    return {
        "root": root,
        "declaration": declaration,
        "workspace": workroot,
        "ledger": VersionLedger(tmp_path / "versions"),
    }


def _loop_call(world, *, options, inputs=None, state=None, model=None, evaluate=None,
               levels=("gate", "probe"), round_=1, run_dir=None):
    ledger = world["ledger"]
    return {
        "step": f"round/{round_}/change/0",
        "position": "change",
        "round": round_,
        "options": dict(options),
        "inputs": dict(inputs or {}),
        "run_dir": run_dir,
        "evaluate": evaluate,
        "model": model,
        "levels": tuple(levels),
        "workspace": world["workspace"],
        "ledger": ledger,
        "objects": {world["declaration"].object_id: world["declaration"]},
        "object_roots": {world["declaration"].object_id: world["root"]},
        "declaration": world["declaration"],
        "record_result": ledger.record_result,
        "state": {} if state is None else state,
    }


def test_gepa_scalar_elitist_fallback_minimize_and_maximize(tmp_path):
    world = _make_world(tmp_path)
    state: dict = {}
    opts = {"file": "solve.py", "metric": "score", "objective": "minimize", "instance_objective": "minimize"}

    first = gepa.pareto_select(_loop_call(world, options=opts, state=state, round_=1))
    assert first["parent"]["origin"] == "part"
    assert first["frontier"]["performed"] is False

    for rnd, mark, val in [(1, "a" * 64, 0.9), (2, "b" * 64, 0.3), (3, "c" * 64, 0.6)]:
        gepa.pool_update(_loop_call(
            world, options=opts, state=state, round_=rnd,
            inputs={
                "gate": {"accepted": True, "result": {"primary_metric": "score", "metrics": {"score": val}}},
                "candidate": {"path": f"gepa-candidate-r{rnd}", "digest": mark},
                "mutation": {"digest": mark},
                "validation": {"ok": True},
            },
        ))
    assert len(state[gepa.POOL]) == 3

    sel_min = gepa.pareto_select(_loop_call(world, options=opts, state=state, round_=4))
    assert sel_min["parent"]["origin"] == "pool"
    assert sel_min["parent"]["selection_mode"] == "scalar_elitist"
    assert sel_min["parent"]["digest"] == "b" * 64
    assert sel_min["parent"]["scalar_value"] == 0.3
    assert sel_min["frontier"]["performed"] is False
    assert sel_min["frontier"]["fallback"] == "scalar_elitist"
    assert "per_task" in sel_min["frontier"]["reason"]

    opts_max = {**opts, "objective": "maximize", "instance_objective": "maximize"}
    sel_max = gepa.pareto_select(_loop_call(world, options=opts_max, state=state, round_=4))
    assert sel_max["parent"]["origin"] == "pool"
    assert sel_max["parent"]["digest"] == "a" * 64
    assert sel_max["parent"]["scalar_value"] == 0.9


def test_flashrsi_evolve_elitist_parent_and_round_unique_dirs(tmp_path):
    world = _make_world(tmp_path)
    state: dict = {}
    opts = {"part_role": "tool", "file": "solve.py", "metric": "loss", "objective": "minimize", "population": 2}
    seen_prompts = []

    class SeqModel:
        def __init__(self):
            self.i = 0
        def complete(self, prompt, *, system=None, max_tokens=256):
            seen_prompts.append(prompt)
            self.i += 1
            return f"def f():\n    return {self.i}\n"

    eval_table = {
        "flashrsi-variant-r1-baseline": 1.0,
        "flashrsi-variant-r1-00": 0.4,
        "flashrsi-variant-r1-01": 0.8,
        "flashrsi-variant-r2-baseline": 0.4,
        "flashrsi-variant-r2-00": 0.9,
        "flashrsi-variant-r2-01": 0.7,
        "flashrsi-variant-r3-baseline": 0.4,
        "flashrsi-variant-r3-00": 0.2,
        "flashrsi-variant-r3-01": 0.5,
    }

    def evaluate(*, candidates, level, changed_surface=None, rationale=None):
        return {"billed": False, "candidates": [{"path": c, "metrics": {"loss": eval_table[c]}} for c in candidates]}

    model = SeqModel()
    r1 = flashrsi.evolve(_loop_call(world, options=opts, state=state, model=model, evaluate=evaluate, round_=1))
    assert r1["candidate"]["path"] == "flashrsi-variant-r1-00"
    assert r1["population"]["parent_origin"] == "part"
    assert r1["population"]["elite_score"] == 0.4
    assert (world["workspace"] / "flashrsi-variant-r1-00").is_dir()

    r2 = flashrsi.evolve(_loop_call(world, options=opts, state=state, model=model, evaluate=evaluate, round_=2))
    assert r2["population"]["parent_origin"] == "elite"
    assert r2["population"]["baseline_score"] == 0.4
    assert r2["population"]["elite_score"] == 0.4
    assert r2["population"]["elite_round"] == 1
    assert "return 1" in seen_prompts[2]
    assert (world["workspace"] / "flashrsi-variant-r1-00").is_dir()
    assert (world["workspace"] / "flashrsi-variant-r2-00").is_dir()

    r3 = flashrsi.evolve(_loop_call(world, options=opts, state=state, model=model, evaluate=evaluate, round_=3))
    assert r3["population"]["elite_score"] == 0.2
    assert r3["population"]["elite_round"] == 3


def test_strip_markdown_code_fence_and_embedded_backticks_and_callers(tmp_path):
    embedded = 'def f():\n    doc = """Example:\n```\nhi\n```\n"""\n    return doc\n'
    assert strip_markdown_code_fence(embedded, target="solve.py") == embedded

    outer_wrapped = f"```python\n{embedded}```\n"
    assert strip_markdown_code_fence(outer_wrapped, target="solve.py") == embedded

    preamble = "Here is the fixed code:\n```python\ndef f():\n    return 99\n```\n"
    assert strip_markdown_code_fence(preamble, target="solve.py") == "def f():\n    return 99\n"

    md_text = "```python\nprint('example')\n```\n"
    assert strip_markdown_code_fence(md_text, target="AGENTS.md") == md_text
    assert strip_markdown_code_fence(md_text, target="notes.txt") == md_text

    world = _make_world(tmp_path)
    fenced_reply = "```python\ndef f():\n    return 77\n```\n"
    clean_body = "def f():\n    return 77\n"

    class ConstModel:
        def __init__(self, txt):
            self.txt = txt
        def complete(self, prompt, *, system=None, max_tokens=256):
            return self.txt
        def session(self, name):
            return self

    g_out = gepa.reflect_mutate(_loop_call(
        world,
        options={"file": "solve.py", "metric": "m", "objective": "minimize", "instance_objective": "minimize"},
        inputs={"parent": {"origin": "part"}, "evidence": {}},
        model=ConstModel(fenced_reply),
        round_=1,
    ))
    assert (world["workspace"] / g_out["candidate"]["path"] / "solve.py").read_text(encoding="utf-8") == clean_body

    r_out = rsihub.mutate(_loop_call(
        world,
        options={"file": "solve.py"},
        inputs={"parent": {}, "analysis": {}, "evidence": {}},
        model=ConstModel(fenced_reply),
        round_=1,
    ))
    assert (world["workspace"] / r_out["candidate"]["path"] / "solve.py").read_text(encoding="utf-8") == clean_body

    def fr_eval(*, candidates, level, changed_surface=None, rationale=None):
        return {"billed": False, "candidates": [{"path": c, "metrics": {"m": 0.5}} for c in candidates]}
    f_out = flashrsi.evolve(_loop_call(
        world,
        options={"part_role": "tool", "file": "solve.py", "metric": "m", "objective": "minimize", "population": 2},
        model=ConstModel(fenced_reply),
        evaluate=fr_eval,
        round_=1,
    ))
    assert (world["workspace"] / f_out["candidate"]["path"] / "solve.py").read_text(encoding="utf-8") == clean_body

    p_out = panel.deliberate(_loop_call(
        world,
        options={"file": "solve.py", "metric": "m", "objective": "minimize", "sessions": ["a", "b"]},
        model=ConstModel(fenced_reply),
        evaluate=fr_eval,
        round_=1,
    ))
    assert (world["workspace"] / p_out["candidate"]["path"] / "solve.py").read_text(encoding="utf-8") == clean_body

    run_dir = tmp_path / "run_dir"
    store = OpDefStore(run_dir / declared.STORE)
    defn = {
        "schema_version": "multivac_rsi.opdef.v1",
        "name": "edit1",
        "kind": "prompt_edit",
        "template": "Rewrite {{file_name}}:\n{{file_text}}",
        "inputs": ["candidate"],
        "outputs": ["candidate", "edit"],
        "max_tokens": 2000,
    }
    ref, _ = store.put(defn, author="L1", round_=1)
    d_out = declared.prompt_edit(_loop_call(
        world,
        options={"definition": ref, "file": "solve.py", "part_role": "solver"},
        model=ConstModel(fenced_reply),
        run_dir=run_dir,
        round_=1,
    ))
    assert (world["workspace"] / d_out["candidate"]["path"] / "solve.py").read_text(encoding="utf-8") == clean_body


def test_vlm_rejects_inline_absolute_and_dict_paths_on_later_rows_and_preserves_bare_placeholder(tmp_path):
    dataset = tmp_path / "data"
    _write_png(dataset / "images" / "ok.png", size=(10, 10))
    outside = tmp_path / "outside.png"
    _write_png(outside)

    # Row #1 is valid, row #2 has inline absolute path string -> rejected with EXIT_CANNOT_MEASURE (4)
    rows_abs_row2 = [
        {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "ok"}]}], "images": ["images/ok.png"]},
        {"messages": [{"role": "user", "content": [{"type": "image", "image": str(outside)}]}]},
    ]
    res_abs, _, _ = _run_vlm_filter(tmp_path, rows_abs_row2, max_length=4096)
    assert res_abs.returncode == 4
    assert "must be relative" in res_abs.stderr

    # Row #2 has inline mapping path outside dataset_root -> rejected with EXIT_CANNOT_MEASURE (4)
    rows_dict_row2 = [
        {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "ok"}]}], "images": ["images/ok.png"]},
        {"messages": [{"role": "user", "content": [{"type": "image", "image": {"path": str(outside)}}]}]},
    ]
    res_dict, _, _ = _run_vlm_filter(tmp_path, rows_dict_row2, max_length=4096)
    assert res_dict.returncode == 4
    assert "must be relative" in res_dict.stderr

    # Bare {"type": "image"} without top-level images stays compatible with stub AutoProcessor
    stub_dir = tmp_path / "stub_bare"
    stub_dir.mkdir()
    (stub_dir / "transformers.py").write_text(
        """
class _Encoding(dict):
    pass
class _Tokenizer:
    def get_vocab(self): return {"a" * 16: 0}
    def get_added_vocab(self): return {}
    all_special_tokens = ()
    def apply_chat_template(self, messages, tokenize=True, return_dict=True, add_generation_prompt=False):
        return _Encoding({"input_ids": [0, 1, 2]})
class _Processor:
    def apply_chat_template(self, messages, tokenize=True, return_dict=True, add_generation_prompt=False):
        return {"input_ids": [[0] * 2500]}
class AutoTokenizer:
    @staticmethod
    def from_pretrained(path): return _Tokenizer()
class AutoProcessor:
    @staticmethod
    def from_pretrained(path): return _Processor()
""",
        encoding="utf-8",
    )
    bare_data = tmp_path / "bare_data"
    bare_data.mkdir()
    (bare_data / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]}]}) + "\n",
        encoding="utf-8",
    )
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.0}
    bare_res = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(bare_data),
         str(tmp_path / "bare_filtered"), str(tmp_path / "bare_note.json"), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub_dir), "PATH": "/usr/bin:/bin"},
    )
    assert bare_res.returncode == 0, bare_res.stderr


def test_strip_markdown_code_fence_on_single_file_python_part(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "solver.py").write_text("def f():\n    return 0\n", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="obj-single",
        kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver.py", mutable=True),),
    )
    workroot = tmp_path / "workroot"
    workroot.mkdir()
    world = {
        "root": root,
        "declaration": declaration,
        "workspace": workroot,
        "ledger": VersionLedger(tmp_path / "versions"),
    }
    fenced_reply = "```python\ndef f():\n    return 123\n```\n"
    clean_body = "def f():\n    return 123\n"

    class ConstModel:
        def complete(self, prompt, *, system=None, max_tokens=256):
            return fenced_reply
        def session(self, name):
            return self

    def eval_fn(*, candidates, level, changed_surface=None, rationale=None):
        return {"billed": False, "candidates": [{"path": c, "metrics": {"m": 0.5}} for c in candidates]}

    r_out = rsihub.mutate(_loop_call(
        world, options={}, inputs={"parent": {}, "analysis": {}, "evidence": {}},
        model=ConstModel(), round_=1,
    ))
    assert (workroot / r_out["candidate"]["path"]).read_text(encoding="utf-8") == clean_body

    g_out = gepa.reflect_mutate(_loop_call(
        world, options={"metric": "m", "objective": "minimize", "instance_objective": "minimize"},
        inputs={"parent": {"origin": "part"}, "evidence": {}}, model=ConstModel(), round_=1,
    ))
    assert (workroot / g_out["candidate"]["path"]).read_text(encoding="utf-8") == clean_body

    f_out = flashrsi.evolve(_loop_call(
        world, options={"part_role": "tool", "metric": "m", "objective": "minimize", "population": 2},
        model=ConstModel(), evaluate=eval_fn, round_=1,
    ))
    assert (workroot / f_out["candidate"]["path"]).read_text(encoding="utf-8") == clean_body

    p_out = panel.deliberate(_loop_call(
        world, options={"metric": "m", "objective": "minimize", "sessions": ["a", "b"]},
        model=ConstModel(), evaluate=eval_fn, round_=1,
    ))
    assert (workroot / p_out["candidate"]["path"]).read_text(encoding="utf-8") == clean_body

    run_dir = tmp_path / "run_dir"
    store = OpDefStore(run_dir / declared.STORE)
    defn = {
        "schema_version": "multivac_rsi.opdef.v1",
        "name": "edit_single",
        "kind": "prompt_edit",
        "template": "Rewrite {{file_name}}:\n{{file_text}}",
        "inputs": ["candidate"],
        "outputs": ["candidate", "edit"],
        "max_tokens": 2000,
    }
    ref, _ = store.put(defn, author="L1", round_=1)
    d_out = declared.prompt_edit(_loop_call(
        world, options={"definition": ref, "part_role": "solver"},
        model=ConstModel(), run_dir=run_dir, round_=1,
    ))
    assert (workroot / d_out["candidate"]["path"]).read_text(encoding="utf-8") == clean_body


def test_trl_adapter_rejects_inline_image_part_with_valid_image_and_escaping_alias(tmp_path):
    from multivac_rsi.artifacts import ArtifactStore

    adapter = TrlSftAdapter(
        lease=LeaseSpec(role=Role.TRAIN, image="img@sha256:" + "a" * 64, gpu=1, cpu=4, mem_gb=32, timeout_s=600),
        version="1.17.1",
        max_dropped_fraction=0.1,
    )
    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    model_ref = artifacts.add_path(model_dir, "model")

    bad_dir = tmp_path / "alias_data"
    _write_png(bad_dir / "images" / "shot.png")
    (bad_dir / "train.jsonl").write_text(
        json.dumps({
            "messages": [{"role": "user", "content": [
                {"type": "image", "image": "images/shot.png", "image_url": "../escape.png"}
            ]}]
        }) + "\n",
        encoding="utf-8",
    )
    bad_ref = artifacts.add_path(bad_dir, "alias_data")
    with pytest.raises(TrainingInputError, match="escapes"):
        adapter.prepare(model=model_ref, data=bad_ref, recipe={"max_length": 4096}, artifacts=artifacts)
