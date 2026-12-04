"""Batch 76c tests: mu-Bench Sage-Interaction docs, truthful audio receipt, timing overlay & concurrency."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/mu_bench_minicpmo45"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_agent_protocol_and_brief_document_sage_duplex_and_training_contracts():
    protocol = (PACKAGE / "agent_protocol.md").read_text(encoding="utf-8")
    brief = (PACKAGE / "opening_brief.md").read_text(encoding="utf-8")

    for required in (
        "prepare_processor()",
        "AutoProcessor.from_pretrained",
        "RSI_TRAINING_BUNDLE",
        "/job/training",
        "<unit><|audio_start|><audio_emb><|audio_end|>",
        "<|turn_eos|>",
        "<|delegate|>",
        "audio_modules_trained",
        "named_parameters()",
    ):
        assert required in protocol, f"missing {required!r} in agent_protocol.md"

    for required in (
        "<unit><|audio_start|><audio_emb><|audio_end|>",
        "<|turn_eos|>",
        "prepare_processor()",
        "RSI_TRAINING_BUNDLE",
        "audio_modules_trained",
    ):
        assert required in brief, f"missing {required!r} in opening_brief.md"


def test_baseline_resolve_bundle_path_uses_bundle_root_not_cwd(tmp_path, monkeypatch):
    run_mod = _load_module("b76c_baseline_run", PACKAGE / "baseline/run.py")
    bundle = tmp_path / "bundle"
    (bundle / "audio").mkdir(parents=True)
    wav = bundle / "audio/sample.wav"
    wav.write_bytes(b"RIFFdata")

    other_cwd = tmp_path / "job_training"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    monkeypatch.setenv("RSI_TRAINING_BUNDLE", str(bundle))

    resolved = run_mod.resolve_bundle_path("audio/sample.wav")
    assert resolved == wav

    with pytest.raises(FileNotFoundError, match="training bundle asset not found"):
        run_mod.resolve_bundle_path("audio/missing.wav")


def test_baseline_summarize_trainable_modules_derives_audio_flag_truthfully():
    run_mod = _load_module("b76c_baseline_run_summary", PACKAGE / "baseline/run.py")

    class _LlmOnlyModel:
        def named_parameters(self):
            return [
                ("llm.layers.0.q_proj.lora_A.weight", SimpleNamespace(requires_grad=True)),
                ("apm.encoder.layers.0.weight", SimpleNamespace(requires_grad=False)),
                ("audio_projection_layer.weight", SimpleNamespace(requires_grad=False)),
                ("tts.decoder.weight", SimpleNamespace(requires_grad=False)),
            ]

    llm_only = run_mod.summarize_trainable_modules(_LlmOnlyModel())
    assert llm_only["audio_modules_trained"] is False
    assert llm_only["trainable_top_modules"] == ["llm"]

    class _MultimodalModel:
        def named_parameters(self):
            return [
                ("llm.layers.0.q_proj.lora_A.weight", SimpleNamespace(requires_grad=True)),
                ("audio_projection_layer.weight", SimpleNamespace(requires_grad=True)),
                ("tts.decoder.weight", SimpleNamespace(requires_grad=False)),
            ]

    multimodal = run_mod.summarize_trainable_modules(_MultimodalModel())
    assert multimodal["audio_modules_trained"] is True
    assert multimodal["trainable_top_modules"] == ["audio_projection_layer", "llm"]


def test_baseline_main_records_truthful_trainable_modules_in_receipt(tmp_path, monkeypatch):
    model_dir = tmp_path / "sealed_base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"arch": "minicpmo"}), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"base")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "data.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}) + "\n",
        encoding="utf-8",
    )
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"steps": 1, "rank": 4, "learning_rate": 1e-4, "max_length": 64, "seed": 1}), encoding="utf-8")
    output_dir = tmp_path / "out"

    class _FakeTensor:
        def __init__(self, data):
            self.data = data
        def clone(self):
            return _FakeTensor(list(self.data))
        def __setitem__(self, idx, val):
            pass
        def item(self):
            return 0.1

    class _FakeLLM:
        def parameters(self):
            return [SimpleNamespace(requires_grad=True)]
        def cuda(self):
            return self
        def train(self):
            return self
        def __call__(self, input_ids=None, labels=None):
            return SimpleNamespace(loss=SimpleNamespace(detach=lambda: _FakeTensor([0.1]), backward=lambda: None))
        def merge_and_unload(self):
            return self
        def cpu(self):
            return self

    class _FakeModel:
        def __init__(self):
            self.llm = _FakeLLM()
        def parameters(self):
            return [SimpleNamespace(requires_grad_=lambda v: None)]
        def named_parameters(self):
            return [
                ("llm.layers.0.q_proj.lora_A", SimpleNamespace(requires_grad=True)),
                ("apm.layers.0.weight", SimpleNamespace(requires_grad=True)),
            ]
        def save_pretrained(self, out, safe_serialization=True):
            (Path(out) / "model.safetensors").write_bytes(b"merged")

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True)
    fake_torch.manual_seed = lambda seed: None
    fake_torch.tensor = lambda data, device=None: _FakeTensor(data)
    fake_torch.isfinite = lambda loss: True
    fake_torch.optim = SimpleNamespace(AdamW=lambda params, lr=1e-4: SimpleNamespace(
        step=lambda: None, zero_grad=lambda set_to_none=True: None
    ))

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModel = SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel())
    fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(
        apply_chat_template=lambda msgs, **kw: [1, 2] if len(msgs) == 1 else [1, 2, 3, 4]
    ))
    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kw: kw
    fake_peft.get_peft_model = lambda llm, cfg: llm

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setenv("RSI_TRAINING_BUNDLE", str(bundle))
    monkeypatch.setattr(sys, "argv", [
        str(PACKAGE / "baseline/run.py"), "--model", str(model_dir), "--recipe", str(recipe), "--output", str(output_dir),
    ])

    run_mod = _load_module("b76c_baseline_main", PACKAGE / "baseline/run.py")
    run_mod.main()
    receipt = json.loads((output_dir / "training_receipt.json").read_text(encoding="utf-8"))
    assert receipt["audio_modules_trained"] is True
    assert receipt["trainable_top_modules"] == ["apm", "llm"]


def test_evaluation_protocol_extras_and_timing_validation():
    ev_mod = _load_module("b76c_eval", PACKAGE / "adapters/evaluation.py")
    assert ev_mod.protocol_extras({}) == {}
    assert ev_mod.protocol_extras({}, 1, bilateral_silence_seconds=None, logical_max_seconds=None) == {}
    assert ev_mod.protocol_extras({}, 2, bilateral_silence_seconds=120) == {
        "workers": 2,
        "bilateral_silence_seconds": 120,
    }
    assert ev_mod.protocol_extras({"validation": 8}, 3, bilateral_silence_seconds=90, logical_max_seconds=900) == {
        "max_cases_per_subset": {"validation": 8},
        "workers": 3,
        "bilateral_silence_seconds": 90,
        "logical_max_seconds": 900,
    }

    kwargs = dict(
        image="example.invalid/repo/img@sha256:" + "a" * 64,
        tts_endpoint="/tmp/tts.json",
        asr_base_url="http://127.0.0.1:22987/v1",
        text_driver={"kind": "openai_compatible", "base_url": "http://127.0.0.1:8000/v1",
                     "model": "m", "api_key_env": "K", "api_protocol": "chat_completions"},
        driver_transport={"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits",
                          "options": {"max_output_tokens": 1024},
                          "listen_host": "127.0.0.1", "advertise_host": "127.0.0.1", "port": 0},
    )
    ev = ev_mod.MuBenchWeightsEvaluation(workers=2, bilateral_silence_seconds=120, logical_max_seconds=1200, **kwargs)
    assert ev.workers == 2
    assert ev.bilateral_silence_seconds == 120
    assert ev.logical_max_seconds == 1200

    for bad_silence in (0, 9, 3601, True, "120"):
        with pytest.raises(ValueError, match="bilateral_silence_seconds"):
            ev_mod.MuBenchWeightsEvaluation(bilateral_silence_seconds=bad_silence, **kwargs)
    for bad_logical in (0, 59, 7201, False, "900"):
        with pytest.raises(ValueError, match="logical_max_seconds"):
            ev_mod.MuBenchWeightsEvaluation(logical_max_seconds=bad_logical, **kwargs)


def _write_minimal_overlay_tree(tmp_path: Path, include_cli: bool = False):
    native = "adapters/native/minicpm/src/experiments/mu_bench/logical_time/openweight/"
    files = {
        "runtime/runners/tool_augmented_audio/run_mu_logical_voice.py": "\n".join([
            'openweight = getattr(args, "openweight_endpoint", None) is not None',
            'verify_transport(case, openweight=openweight)',
            'if not openweight:\n        from experiments.tau_multiuser_voice.spoken_protocol import with_spoken_session_rules',
            'separate_session_protocol=not openweight,',
            'if not openweight:\n        from experiments.tau_multiuser_voice.spoken_protocol import receipt',
            'if openweight and tool_names:',
            'if tool_names and not openweight:',
            'tools = create_tools(environment, tool_names) if not openweight else []',
            'build_system_prompt(case, environment, enrollment, tool_names) if not openweight else ""',
            '"policy": "native_official_defaults_only" if openweight else "closed_source_attribution_alias_revision_v4_20261114",',
            '"custom_system_prompt_sent": not openweight,',
            'from experiments.mu_bench.logical_time.openweight_bridge import OpenweightLogicalAdapter\n        adapter =',
            'if not openweight:\n        enforce_hybrid_rule_assertions(case, trace)',
            'if openweight:\n        # Keep the previous openweight eligibility policy',
            '"task_contract_supported": True, "attribution_supported": not openweight,',
            'if openweight:\n        for key in ("speaker_attribution_accuracy",',
        ]),
        "services/gateway.py": "x = KEY if kind=='asr' else TEXT_KEY\n",
        native + "session.py": "MODES = ['trusted_routing','structured_user_input','ablation_protocol']\n",
        native + "native.py": "def build_native_backend(config):\n    return config\n",
    }
    if include_cli:
        files["mubench/cli.py"] = (
            "def build(cfg):\n"
            "    return ['--logical-max-seconds','1800','--bilateral-silence-seconds','600','--final-drain-seconds','30']\n"
        )
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def test_overlay_cli_timing_patch_is_opt_in_and_hash_recorded(tmp_path):
    ov_mod = _load_module("b76c_overlay", PACKAGE / "adapters/overlay.py")

    t_default = tmp_path / "default"
    _write_minimal_overlay_tree(t_default, include_cli=False)
    changes_default = ov_mod.apply(t_default)
    assert "mubench/cli.py" not in changes_default

    t_timed = tmp_path / "timed"
    _write_minimal_overlay_tree(t_timed, include_cli=True)
    changes_timed = ov_mod.apply(t_timed, patch_cli_timing=True)
    assert "mubench/cli.py" in changes_timed
    assert changes_timed["mubench/cli.py"]["upstream_sha256"] != changes_timed["mubench/cli.py"]["adapted_sha256"]

    ns = {}
    exec((t_timed / "mubench/cli.py").read_text(encoding="utf-8"), ns)
    assert ns["build"]({}) == ["--logical-max-seconds", "1800", "--bilateral-silence-seconds", "600", "--final-drain-seconds", "30"]
    assert ns["build"]({"bilateral_silence_seconds": 120, "logical_max_seconds": 900}) == [
        "--logical-max-seconds", "900", "--bilateral-silence-seconds", "120", "--final-drain-seconds", "30"
    ]

    with pytest.raises(ValueError, match="does not match"):
        ov_mod.apply(t_timed, patch_cli_timing=True)


def test_overlay_cli_timing_on_pinned_upstream_source(tmp_path):
    source = os.environ.get("MUBENCH_TEST_SOURCE")
    if not source:
        pytest.skip("set MUBENCH_TEST_SOURCE for pinned upstream cli.py verification")
    ov_mod = _load_module("b76c_overlay_pinned", PACKAGE / "adapters/overlay.py")
    rn_mod = _load_module("b76c_runner_pinned", PACKAGE / "adapters/runner.py")
    native = "adapters/native/minicpm/src/experiments/mu_bench/logical_time/openweight/"
    paths = [
        "runtime/runners/tool_augmented_audio/run_mu_logical_voice.py",
        "services/gateway.py",
        native + "native.py",
        native + "session.py",
        "mubench/cli.py",
    ]
    for rel in paths:
        data = subprocess.check_output(["git", "-C", source, "show", rn_mod.REVISION + ":" + rel])
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    changes = ov_mod.apply(tmp_path, patch_cli_timing=True)
    assert "mubench/cli.py" in changes
    compile((tmp_path / "mubench/cli.py").read_text(encoding="utf-8"), "mubench/cli.py", "exec")


def test_weights_accept_config_sets_bounded_concurrency_and_silence():
    cfg = json.loads((ROOT / "examples/run_configs/mu_bench_minicpmo45_weights_accept.json").read_text(encoding="utf-8"))
    opts = cfg["task_setup"]["options"]["evaluation"]["options"]
    assert 2 <= opts["workers"] <= 4
    assert 60 <= opts["bilateral_silence_seconds"] <= 120

    runner_src = (PACKAGE / "adapters/runner.py").read_text(encoding="utf-8")
    assert '"bilateral_silence_seconds"' in runner_src
    assert 'patch_cli_timing=True' in runner_src
