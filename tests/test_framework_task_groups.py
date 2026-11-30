"""Red-first tests for Batch P0-D: 14/14 framework task groups, lm-eval endpoint scoring,
and dynamic zero-static-task-ID discovery in eval_config and library_catalog.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from multivac_rsi import eval_config, library_catalog, plugin_reference
from multivac_rsi.evaluation_backend import EvaluationCapabilities
from multivac_rsi.task_evaluation import (
    ENTRY_POINT_GROUP,
    load_task_evaluation,
    registered_roles,
    resolve_task_evaluation,
)

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "framework-image@sha256:" + "a" * 64


def _make_context(tmp_path, metrics=None):
    run_intent = SimpleNamespace(
        to_dict=lambda: {
            "evaluation": {
                "metrics": metrics or [{"id": "score", "direction": "maximize"}]
            }
        }
    )
    host = SimpleNamespace(run_intent=run_intent)
    package = SimpleNamespace(host=host)
    return SimpleNamespace(package=package)


def _touch(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _all_14_cases(tmp_path: Path):
    inspect_task = _touch(tmp_path / "inspect_task.py", "def task(): pass\n")
    vlmeval_script = _touch(tmp_path / "vlm_run.py", "print('ok')\n")
    opencompass_data = _touch(tmp_path / "oc_data.jsonl", '{"q": "hi", "a": "ok"}\n')
    tokenizer_dir = tmp_path / "tok"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    return [
        (
            "lm-eval", "arc_easy", "lm_eval_harness", "lm_eval",
            {"lm_eval": {"model": "hf", "limit": 2}},
            ["arc_easy.acc,none"],
            "compute", 1,
            lambda target: target["suite"] == "arc_easy",
        ),
        (
            "lmms-eval", "mmbench", "lmms_eval", "lmms_eval",
            {"lmms_eval": {"model": "qwen2_vl", "limit": 2}},
            ["mmbench.acc,none"],
            "compute", 1,
            lambda target: target["suite"] == "mmbench",
        ),
        (
            "evalscope", "gsm8k", "evalscope", "evalscope",
            {"evalscope": {"model": "m", "api_url": "https://ep.example/v1", "api_key_env": "K"}},
            ["gsm8k.acc"],
            "local", 0,
            lambda target: target["evaluator_runtime"]["datasets"] == ["gsm8k"],
        ),
        (
            "lighteval", "gsm8k|0", "lighteval", "lighteval",
            {"lighteval": {"model_args": {"model_name": "m", "base_url": "https://ep.example/v1"}, "api_key_env": "K"}},
            ["gsm8k.acc"],
            "local", 0,
            lambda target: target["evaluator_runtime"]["tasks"] == "gsm8k|0",
        ),
        (
            "opencompass", "custom_ds", "opencompass", "opencompass",
            {"opencompass": {
                "model": "m", "api_base": "https://ep.example/v1", "api_key_env": "K",
                "dataset_path": str(opencompass_data), "input_columns": ["q"],
                "output_column": "a", "prompt": "Q: {q}", "think_re_pattern": r"(.*)",
            }},
            ["custom_ds.accuracy"],
            "local", 0,
            lambda target: target["evaluator_runtime"]["dataset_abbr"] == "custom_ds",
        ),
        (
            "inspect-ai", "math_suite", "inspect_ai", "inspect_ai",
            {"version": "0.3.0", "candidate_kind": "code", "inspect_ai": {
                "model": "openai/gpt-4", "task": f"{inspect_task}@task",
            }},
            ["accuracy"],
            "compute", 0,
            lambda target: target["suite"] == "math_suite" and target["evaluator_runtime"]["fingerprint"].startswith("inspect-ai@sha256:"),
        ),
        (
            "vlmevalkit", "MMBench_dev", "vlmevalkit", "vlmevalkit",
            {"version": "0.1.0", "vlmevalkit": {
                "commit": "abc123", "script": str(vlmeval_script),
                "models": ["qwen-vl"], "judge": "gpt-4o",
                "judge_base_url": "https://ep.example/v1", "api_key_env": "K",
            }},
            ["MMBench_dev.Overall"],
            "local", 0,
            lambda target: target["evaluator_runtime"]["datasets"] == ["MMBench_dev"] and target["evaluator_runtime"]["fingerprint"].startswith("vlmevalkit@sha256:"),
        ),
        (
            "swebench", "SWE-bench/SWE-bench_Lite", "swebench", "swebench",
            {"version": "2.1.0", "candidate_kind": "code", "swebench": {"split": "test"}},
            ["resolved_rate"],
            "compute", 0,
            lambda target: target["evaluator_runtime"]["dataset"] == "SWE-bench/SWE-bench_Lite" and target["evaluator_runtime"]["fingerprint"].startswith("swebench-grading-"),
        ),
        (
            "tau-bench", "retail", "tau_bench", "tau_bench",
            {"tau_bench": {
                "api_base": "https://ep.example/v1", "api_key_env": "K",
                "model": "gpt-4o", "model_provider": "openai",
                "user_model": "gpt-4o-mini", "user_model_provider": "openai",
                "start_index": 0, "end_index": 5,
            }},
            ["retail.reward"],
            "local", 0,
            lambda target: target["evaluator_runtime"]["environment"] == "retail",
        ),
        (
            "ragas", "faithfulness", "ragas", "ragas",
            {"version": "0.4.3", "candidate_kind": "code", "ragas": {
                "model": "gpt-4o", "base_url": "https://ep.example/v1", "api_key_env": "K",
            }},
            ["faithfulness_mean"],
            "local", 0,
            lambda target: target["evaluator_runtime"]["metric"] == "faithfulness" and target["evaluator_runtime"]["fingerprint"].startswith("ragas@sha256:"),
        ),
        (
            "deepeval", "answer_relevancy", "deepeval", "deepeval",
            {"version": "1.0.0", "candidate_kind": "code", "deepeval": {
                "model": "gpt-4o", "base_url": "https://ep.example/v1", "api_key_env": "K",
            }},
            ["answer_relevancy_mean"],
            "local", 0,
            lambda target: target["evaluator_runtime"]["metric"] == "answer_relevancy" and target["evaluator_runtime"]["fingerprint"].startswith("deepeval@sha256:"),
        ),
        (
            "promptfoo", "arith_suite", "promptfoo", "promptfoo",
            {"version": "0.125.1", "candidate_kind": "code", "promptfoo": {
                "providers": ["exec:/bin/echo"],
                "tests": [{"assert": [{"type": "equals", "value": "ok"}]}],
            }},
            ["pass_rate"],
            "compute", 0,
            lambda target: target["suite"] == "arith_suite" and target["evaluator_runtime"]["fingerprint"].startswith("promptfoo-prompts-"),
        ),
        (
            "guidellm", "concurrent", "guidellm", "guidellm",
            {"version": "0.2.0", "candidate_kind": "code", "guidellm": {
                "requests": 10, "data": {"prompt_tokens": 16, "output_tokens": 8},
                "tokenizer": str(tokenizer_dir),
            }},
            ["request_latency.successful.mean"],
            "compute", 0,
            lambda target: target["evaluator_runtime"]["profile"]["kind"] == "concurrent" and len(target["evaluator_runtime"]["fingerprint"]) == 64,
        ),
        (
            "genai-perf", "chat", "genai_perf", "genai_perf",
            {"version": "0.0.10", "candidate_kind": "code", "genai_perf": {
                "requests": 10, "data": {"prompt_tokens": 16, "output_tokens": 8},
                "tokenizer": str(tokenizer_dir),
                "dependencies": {"genai-perf": "0.0.10"},
            }},
            ["request_latency.avg"],
            "compute", 0,
            lambda target: target["evaluator_runtime"]["endpoint_type"] == "chat" and len(target["evaluator_runtime"]["fingerprint"]) == 64,
        ),
    ]


def test_all_14_frameworks_are_registered_and_prepare_end_to_end(tmp_path):
    roles = registered_roles()
    cases = _all_14_cases(tmp_path)
    assert len(cases) == 14
    for group, member, adapter_name, native_key, extra_opts, metrics, expected_exec, gpu, check_fn in cases:
        assert roles.get(group) == "scorer", group
        opts = {
            "metrics": metrics,
            "lease": {"gpu": gpu, "cpu": 1, "mem_gb": 1, "timeout_s": 120},
            "timeout_s": 60,
            "ready_timeout_s": 60,
            **extra_opts,
        }
        if expected_exec == "compute":
            opts["image"] = IMAGE
        plugin = load_task_evaluation(f"{group}:{member}", opts)
        assert plugin.execution == expected_exec, group
        caps = plugin.evaluation_capabilities()
        assert caps.name == adapter_name, group
        fields = plugin.evaluation_fields()
        assert fields["adapter"] == adapter_name, group
        prepared = plugin.prepare(_make_context(tmp_path, metrics=[{"id": m, "direction": "maximize"} for m in metrics]))
        assert check_fn(prepared), (group, prepared)
        plugin.check_runtime(prepared["evaluator_runtime"])
        if expected_exec == "compute" and gpu > 0:
            assert plugin.required_gpu_leases() == (
                {"gpu": gpu, "role": "heval", "label": "the scoring lease (execution compute)"},
            )
        else:
            assert plugin.required_gpu_leases() == ()
        # Class-level evaluation_shape without instantiation
        shape = type(plugin).evaluation_shape()
        assert shape[0] == adapter_name
        # Generic 'runtime' alias works, and passing both native_key and 'runtime' is refused
        alt_opts = dict(opts)
        alt_opts["runtime"] = alt_opts.pop(native_key)
        alt_plugin = load_task_evaluation(f"{group}:{member}", alt_opts)
        assert alt_plugin.adapter == adapter_name
        both_opts = {**opts, "runtime": opts[native_key]}
        with pytest.raises(ValueError, match="both|runtime"):
            load_task_evaluation(f"{group}:{member}", both_opts)


def test_guardrail_1_strict_isolation_on_local_execution_and_api_key_env(tmp_path):
    # Weights / code frameworks refuse execution="local"
    for group, opts in [
        ("lm-eval", {"tasks": ["arc"], "image": IMAGE, "candidate_kind": "final_model", "execution": "local"}),
        ("lm-eval", {"tasks": ["arc"], "image": IMAGE, "candidate_kind": "weights", "execution": "local"}),
        ("lmms-eval", {"tasks": ["mmbench"], "image": IMAGE, "execution": "local"}),
        ("inspect-ai", {"tasks": ["t"], "image": IMAGE, "version": "0.3.0", "candidate_kind": "code",
                         "inspect_ai": {"model": "m", "task": str(_touch(tmp_path / "t.py"))}, "execution": "local"}),
        ("swebench", {"tasks": ["SWE-bench/Lite"], "image": IMAGE, "version": "2.1.0", "candidate_kind": "code",
                       "execution": "local"}),
        ("promptfoo", {"tasks": ["s"], "image": IMAGE, "version": "0.125.1", "candidate_kind": "code",
                        "promptfoo": {"providers": ["exec:/bin/echo"], "tests": [{}]}, "execution": "local"}),
    ]:
        with pytest.raises(ValueError, match="local|compute"):
            load_task_evaluation(group, opts)

    # api_key_env is ALWAYS refused with execution="compute"
    with pytest.raises(ValueError, match="api_key_env"):
        load_task_evaluation("evalscope:gsm8k", {
            "image": IMAGE, "execution": "compute",
            "evalscope": {"model": "m", "api_url": "https://ep.example/v1", "api_key_env": "K"},
        })
    with pytest.raises(ValueError, match="api_key_env"):
        load_task_evaluation("lm-eval:arc", {
            "image": IMAGE, "candidate_kind": "endpoint", "execution": "compute",
            "lm_eval": {"api_key_env": "K", "model_args": {"base_url": "https://ep.example/v1"}},
        })

    # Digest-pinned image required for compute; optional for allowed local; still digest-validated if given
    with pytest.raises(ValueError, match="digest"):
        load_task_evaluation("lmms-eval:mmbench", {"image": "not-pinned:latest"})
    with pytest.raises(ValueError, match="digest"):
        load_task_evaluation("evalscope:gsm8k", {
            "image": "not-pinned:latest", "execution": "local",
            "evalscope": {"model": "m", "api_url": "https://ep.example/v1", "api_key_env": "K"},
        })
    ok_local = load_task_evaluation("evalscope:gsm8k", {
        "execution": "local",
        "evalscope": {"model": "m", "api_url": "https://ep.example/v1", "api_key_env": "K"},
    })
    assert ok_local.image is None


@pytest.mark.parametrize("bad_member", [
    "../escape",
    "a..b",
    "/abs/path",
    "|pipe",
    "trail/",
    "trail|",
    "a//b",
    "a||b",
    "a/|b",
    "a|/b",
    "bad name",
    "bad\tname",
    "bad'quote",
    'bad"quote',
    "bad;cmd",
    "bad&cmd",
    "bad$var",
    "bad`cmd`",
    "bad\nline",
    "bad\rline",
    "bad\x00null",
])
def test_guardrail_2_member_pattern_rejects_traversal_and_shell_metacharacters(tmp_path, bad_member):
    with pytest.raises(ValueError):
        load_task_evaluation("lm-eval", {"tasks": [bad_member], "image": IMAGE})
    with pytest.raises(ValueError):
        load_task_evaluation("lighteval", {
            "tasks": [bad_member], "execution": "local",
            "lighteval": {"model_args": {"model_name": "m", "base_url": "https://ep/v1"}},
        })
    with pytest.raises(ValueError):
        load_task_evaluation("swebench", {
            "tasks": [bad_member], "image": IMAGE, "version": "2.1.0", "candidate_kind": "code",
        })


def test_lm_eval_endpoint_scoring_capabilities_validation_and_secret_hygiene(tmp_path, monkeypatch):
    from multivac_rsi_evals_frameworks.lm_eval_harness import (
        LmEvalHarnessAdapter,
        LmEvalRuntimeError,
        capabilities,
    )
    from multivac_rsi.monitor import payload_digest

    assert "endpoint" in capabilities().candidate_kinds

    # Stub lm_eval that reads base_url & model from --model_args, verifies OPENAI_API_KEY env,
    # and prints secret to stderr on failure when STUB_LEAK=1 to verify redaction.
    stub_pkg = tmp_path / "stub" / "lm_eval"
    stub_pkg.mkdir(parents=True)
    (stub_pkg / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "__main__.py").write_text('''
import argparse, json, os, pathlib, sys
p = argparse.ArgumentParser()
for f in ("--model", "--model_args", "--tasks", "--output_path", "--limit", "--batch_size", "--num_fewshot", "--seed", "--device"):
    p.add_argument(f)
args, _ = p.parse_known_args()
ma = json.loads(args.model_args)
assert "pretrained" not in ma, ma
assert "api_key" not in ma, ma
assert args.model in ("local-completions", "local-chat-completions", "openai-completions", "openai-chat-completions")
key = os.environ.get("OPENAI_API_KEY", "")
if os.environ.get("STUB_FAIL") == "1":
    print(f"auth failure with token={key}", file=sys.stderr)
    sys.exit(2)
out = pathlib.Path(args.output_path) / "m"
out.mkdir(parents=True, exist_ok=True)
score = 0.875 if key == "super-secret-token" and ma.get("base_url") == "https://api.example/v1" else 0.0
json.dump({"results": {args.tasks: {"acc,none": score}}, "configs": {args.tasks: {"test_split": "test"}}}, open(out / "results.json", "w"))
''', encoding="utf-8")

    # Group defaults for endpoint
    grp = load_task_evaluation("lm-eval:demo", {
        "candidate_kind": "endpoint",
        "lm_eval": {"api_key_env": "MY_ENDPOINT_KEY"},
    })
    assert grp.execution == "local"
    assert grp.native["model"] == "local-completions"
    assert grp.required_gpu_leases() == ()

    # Keyless CPU compute endpoint
    cpu_grp = load_task_evaluation("lm-eval:demo", {
        "candidate_kind": "endpoint",
        "execution": "compute",
        "image": IMAGE,
        "lease": {"gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 120},
        "timeout_s": 60,
        "lm_eval": {"model_args": {"base_url": "http://127.0.0.1:8000/v1"}},
    })
    assert cpu_grp.required_gpu_leases() == ()

    # Refusals
    for bad_target in [
        # weights-only model for endpoint
        {"adapter": "lm_eval_harness", "suite": "demo", "candidate_kind": "endpoint",
         "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "a" * 64, "model": "hf", "api_key_env": "MY_ENDPOINT_KEY"}},
        # endpoint model for final_model
        {"adapter": "lm_eval_harness", "suite": "demo", "candidate_kind": "final_model",
         "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "a" * 64, "model": "local-completions"}},
        # raw api_key in runtime
        {"adapter": "lm_eval_harness", "suite": "demo", "candidate_kind": "endpoint",
         "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "a" * 64, "api_key": "raw"}},
        # raw api_key in model_args
        {"adapter": "lm_eval_harness", "suite": "demo", "candidate_kind": "endpoint",
         "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "a" * 64, "api_key_env": "MY_ENDPOINT_KEY",
                                 "model_args": {"api_key": "raw", "base_url": "https://api.example/v1"}}},
        # OPENAI_API_KEY in env
        {"adapter": "lm_eval_harness", "suite": "demo", "candidate_kind": "endpoint",
         "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "a" * 64, "api_key_env": "MY_ENDPOINT_KEY",
                                 "env": {"OPENAI_API_KEY": "raw"}}},
        # bad base_url scheme / userinfo
        {"adapter": "lm_eval_harness", "suite": "demo", "candidate_kind": "endpoint",
         "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "a" * 64, "api_key_env": "MY_ENDPOINT_KEY",
                                 "model_args": {"base_url": "ftp://api.example/v1"}}},
        {"adapter": "lm_eval_harness", "suite": "demo", "candidate_kind": "endpoint",
         "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "a" * 64, "api_key_env": "MY_ENDPOINT_KEY",
                                 "model_args": {"base_url": "https://user:pass@api.example/v1"}}},
    ]:
        with pytest.raises(LmEvalRuntimeError):
            LmEvalHarnessAdapter.from_target(bad_target)

    # Frozen endpoint JSON candidate (nested {"endpoint": ...}) + Guardrail #3 secret hygiene
    cand_file = tmp_path / "candidate_endpoint.json"
    cand_file.write_text(json.dumps({"endpoint": {"model": "ep-model", "base_url": "https://api.example/v1"}}), encoding="utf-8")
    digest = payload_digest(kind="endpoint", answers={}, path=cand_file)
    target = {
        "adapter": "lm_eval_harness",
        "suite": "demo",
        "candidate_kind": "endpoint",
        "execution_context": {"candidate_sha256": digest},
        "evaluator_runtime": {
            "fingerprint": "lm-eval@sha256:" + "a" * 64,
            "python": sys.executable,
            "api_key_env": "MY_ENDPOINT_KEY",
            "env": {"PYTHONPATH": str(stub_pkg.parent)},
        },
    }
    monkeypatch.setenv("MY_ENDPOINT_KEY", "super-secret-token")
    adapter = LmEvalHarnessAdapter.from_target(target)
    run_ok = tmp_path / "run_ok"
    receipt = adapter.score(cand_file, target, run_dir=run_ok)
    assert receipt.metrics == {"demo.acc,none": 0.875}
    assert receipt.model_fingerprint == digest
    for artifact_name in ("receipt.json", "evaluation_target.json", "stdout.log", "stderr.log"):
        p = run_ok / artifact_name
        if p.exists():
            assert "super-secret-token" not in p.read_text(encoding="utf-8")

    # Redaction in stderr / exception on non-zero exit
    target_fail = {
        **target,
        "evaluator_runtime": {
            **target["evaluator_runtime"],
            "env": {"PYTHONPATH": str(stub_pkg.parent), "STUB_FAIL": "1"},
        },
    }
    adapter_fail = LmEvalHarnessAdapter.from_target(target_fail)
    run_fail = tmp_path / "run_fail"
    with pytest.raises(LmEvalRuntimeError) as exc_info:
        adapter_fail.score(cand_file, target_fail, run_dir=run_fail)
    assert "super-secret-token" not in str(exc_info.value)
    assert "super-secret-token" not in (run_fail / "stderr.log").read_text(encoding="utf-8")


def test_zero_static_task_ids_and_dynamic_discovery_with_core_only_resilience(monkeypatch):
    eval_cfg_src = (ROOT / "src/multivac_rsi/eval_config.py").read_text(encoding="utf-8")
    lib_cat_src = (ROOT / "src/multivac_rsi/library_catalog.py").read_text(encoding="utf-8")
    for task_id in ("rsibench_gpqa_heval", "posttrain_aime2025", "ai4ai_formal", "godel_host_eval", "aar_sycophancy"):
        assert task_id not in eval_cfg_src, f"{task_id} still in eval_config.py"
        assert task_id not in lib_cat_src, f"{task_id} still in library_catalog.py"

    # Core-only resilience: empty entry points must never crash
    monkeypatch.setattr(plugin_reference, "installed", lambda group: [])
    cat = library_catalog.catalog()
    assert isinstance(cat, tuple) and len(cat) > 0
    adapters = eval_config.adapter_catalog()
    assert {item.id for item in adapters} >= {"agentbench", "browsergym"}
    assert len(eval_config.OPEN_SOURCE_ADAPTERS) == len(adapters)

    # Dynamic third-party EP discovery (no stale cache!)
    class ThirdPartyTask:
        @classmethod
        def evaluation_shape(cls):
            return ("third_party_eval", ("llm",), ("code",))

        @classmethod
        def catalog_entry(cls):
            return library_catalog.LibraryEntry(
                "eval", "third_party_eval", "acme/eval", "dynamic test eval",
                status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:third-party",
            )

    class ThirdPartyAdapterReg:
        @staticmethod
        def capabilities():
            return EvaluationCapabilities(name="third_party_adapter", modalities=frozenset({"vlm"}), candidate_kinds=frozenset({"endpoint"}))

    ep_task = SimpleNamespace(name="third-party", extras=["scorer"], load=lambda: ThirdPartyTask, dist=None)
    ep_adapter = SimpleNamespace(name="third_party_adapter", extras=[], load=lambda: ThirdPartyAdapterReg, dist=None)

    def fake_installed(group):
        if group == ENTRY_POINT_GROUP:
            return [ep_task]
        if group == "multivac_rsi.evaluation_adapters":
            return [ep_adapter]
        return []

    monkeypatch.setattr(plugin_reference, "installed", fake_installed)
    assert any(item.id == "third_party_eval" for item in library_catalog.CATALOG)
    assert any(item.id == "third_party_eval" for item in eval_config.adapter_catalog())
    assert any(item.id == "third_party_adapter" for item in eval_config.OPEN_SOURCE_ADAPTERS)


def test_lm_eval_endpoint_static_model_args_when_candidate_is_none(tmp_path, monkeypatch):
    from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalHarnessAdapter

    stub_pkg = tmp_path / "stub" / "lm_eval"
    stub_pkg.mkdir(parents=True)
    (stub_pkg / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "__main__.py").write_text(
        "import argparse, json, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "for f in ('--model', '--model_args', '--tasks', '--output_path'):\n"
        "    p.add_argument(f)\n"
        "args, _ = p.parse_known_args()\n"
        "ma = json.loads(args.model_args)\n"
        "assert 'pretrained' not in ma\n"
        "assert ma == {'model': 'static-ep', 'base_url': 'http://127.0.0.1:9000/v1'}\n"
        "out = pathlib.Path(args.output_path) / 'm'\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "json.dump({'results': {'demo': {'acc,none': 0.5}}, 'configs': {'demo': {'test_split': 'test'}}}, open(out / 'results.json', 'w'))\n",
        encoding="utf-8",
    )

    target = {
        "adapter": "lm_eval_harness",
        "suite": "demo",
        "candidate_kind": "endpoint",
        "evaluator_runtime": {
            "fingerprint": "lm-eval@sha256:" + "b" * 64,
            "python": sys.executable,
            "api_key_env": "MY_STATIC_KEY",
            "model_args": {"model": "static-ep", "base_url": "http://127.0.0.1:9000/v1"},
            "env": {"PYTHONPATH": str(stub_pkg.parent)},
        },
    }
    monkeypatch.setenv("MY_STATIC_KEY", "static-secret-xyz")
    adapter = LmEvalHarnessAdapter.from_target(target)
    receipt = adapter.score(None, target, run_dir=tmp_path / "run_static")
    assert receipt.metrics == {"demo.acc,none": 0.5}
    assert "static-secret-xyz" not in (tmp_path / "run_static" / "receipt.json").read_text(encoding="utf-8")


def test_fingerprint_validation_and_single_member_enforcement(tmp_path):
    # single_member=True refuses multiple comma-separated members
    with pytest.raises(ValueError, match="single member"):
        load_task_evaluation("swebench:SWE-bench/A,SWE-bench/B", {
            "image": IMAGE, "version": "2.1.0", "candidate_kind": "code",
            "metrics": ["resolved_rate"],
        })

    # Explicit fingerprint matching auto-computed fingerprint passes; mismatched fails closed
    plugin = load_task_evaluation("swebench:SWE-bench/SWE-bench_Lite", {
        "image": IMAGE, "version": "2.1.0", "candidate_kind": "code",
        "metrics": ["resolved_rate"],
        "swebench": {"split": "test"},
    })
    expected_fp = plugin.runtime(fingerprint="ignored")["fingerprint"]
    ok_plugin = load_task_evaluation("swebench:SWE-bench/SWE-bench_Lite", {
        "image": IMAGE, "version": "2.1.0", "candidate_kind": "code",
        "metrics": ["resolved_rate"],
        "swebench": {"split": "test", "fingerprint": expected_fp},
    })
    assert ok_plugin.runtime(fingerprint="ignored")["fingerprint"] == expected_fp

    with pytest.raises(ValueError, match="fingerprint"):
        load_task_evaluation("swebench:SWE-bench/SWE-bench_Lite", {
            "image": IMAGE, "version": "2.1.0", "candidate_kind": "code",
            "metrics": ["resolved_rate"],
            "swebench": {"split": "test", "fingerprint": "swebench-grading-" + "0" * 32},
        })


def test_all_out_of_core_task_evaluations_expose_shape_and_catalog_without_instantiation():
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    from multivac_rsi_evals_aar.aar import AarSycophancyEvaluation
    from multivac_rsi_evals_ai4ai.ai4ai import Ai4aiDpoEvaluation
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    from multivac_rsi_evals_posttrain.aime import AimeOfficialEvaluation
    from multivac_rsi_evals_rsibench.gpqa import GpqaWeightsEvaluation
    from multivac_rsi_evals_solvers.godel import GodelSolverEvaluation
    from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation

    expected_ids = {
        GpqaWeightsEvaluation: "rsibench_gpqa_heval",
        AimeOfficialEvaluation: "posttrain_aime2025",
        Ai4aiDpoEvaluation: "ai4ai_formal",
        AarSycophancyEvaluation: "aar_sycophancy",
        SolverCheckerEvaluation: "solver_checker",
        PlanHarnessEvaluation: "checked_plan_harness",
        GodelSolverEvaluation: "godel_host_eval",
        HarborWeightsEvaluation: "harbor",
        LayerEvaluation: "layer",
    }
    for cls, expected_id in expected_ids.items():
        shape = cls.evaluation_shape()
        entry = cls.catalog_entry()
        assert shape[0] == expected_id
        assert entry.id == expected_id
        assert entry.role == "eval"


def test_lm_eval_endpoint_timeout_and_straddle_secret_redaction(tmp_path, monkeypatch):
    from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalHarnessAdapter, LmEvalRuntimeError
    from multivac_rsi.monitor import payload_digest

    stub_pkg = tmp_path / "stub_redact" / "lm_eval"
    stub_pkg.mkdir(parents=True)
    (stub_pkg / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "__main__.py").write_text(
        "import os, sys, time\n"
        "key = os.environ.get('OPENAI_API_KEY', '')\n"
        "mode = os.environ.get('STUB_MODE', '')\n"
        "if mode == 'timeout':\n"
        "    print('out token=' + key, flush=True)\n"
        "    print('err token=' + key, file=sys.stderr, flush=True)\n"
        "    time.sleep(5)\n"
        "elif mode == 'straddle':\n"
        "    # Place secret straddling the -1000 slice boundary (len(key)==22: 11 chars before -1000, 11 inside)\n"
        "    sys.stderr.write(('a' * 50) + key + ('z' * 989))\n"
        "    sys.stderr.flush()\n"
        "    sys.exit(3)\n",
        encoding="utf-8",
    )

    cand_file = tmp_path / "endpoint.json"
    cand_file.write_text(json.dumps({"model": "ep-model", "base_url": "https://api.example/v1"}), encoding="utf-8")
    digest = payload_digest(kind="endpoint", answers={}, path=cand_file)
    secret = "SECRET_BOUNDARY_123456"
    monkeypatch.setenv("MY_STRADDLE_KEY", secret)

    # TimeoutExpired redaction in stdout.log and stderr.log
    target_timeout = {
        "adapter": "lm_eval_harness",
        "suite": "demo",
        "candidate_kind": "endpoint",
        "execution_context": {"candidate_sha256": digest},
        "evaluator_runtime": {
            "fingerprint": "lm-eval@sha256:" + "c" * 64,
            "python": sys.executable,
            "timeout_s": 1,
            "api_key_env": "MY_STRADDLE_KEY",
            "env": {"PYTHONPATH": str(stub_pkg.parent), "STUB_MODE": "timeout"},
        },
    }
    run_timeout = tmp_path / "run_timeout"
    with pytest.raises(LmEvalRuntimeError, match="timed out"):
        LmEvalHarnessAdapter.from_target(target_timeout).score(cand_file, target_timeout, run_dir=run_timeout)
    assert secret not in (run_timeout / "stdout.log").read_text(encoding="utf-8")
    assert secret not in (run_timeout / "stderr.log").read_text(encoding="utf-8")
    assert "<redacted>" in (run_timeout / "stderr.log").read_text(encoding="utf-8")

    # Secret straddling the 1000-char error tail boundary must be redacted before slicing
    target_straddle = {
        "adapter": "lm_eval_harness",
        "suite": "demo",
        "candidate_kind": "endpoint",
        "execution_context": {"candidate_sha256": digest},
        "evaluator_runtime": {
            "fingerprint": "lm-eval@sha256:" + "c" * 64,
            "python": sys.executable,
            "api_key_env": "MY_STRADDLE_KEY",
            "env": {"PYTHONPATH": str(stub_pkg.parent), "STUB_MODE": "straddle"},
        },
    }
    run_straddle = tmp_path / "run_straddle"
    with pytest.raises(LmEvalRuntimeError) as exc_info:
        LmEvalHarnessAdapter.from_target(target_straddle).score(cand_file, target_straddle, run_dir=run_straddle)
    msg = str(exc_info.value)
    assert secret not in msg
    assert "ARY_123456" not in msg
    assert "<redacted>" in msg
    assert secret not in (run_straddle / "stderr.log").read_text(encoding="utf-8")


def test_lm_eval_endpoint_comma_equals_encoding_and_invalid_candidates(tmp_path, monkeypatch):
    from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalHarnessAdapter, LmEvalRuntimeError
    from multivac_rsi.monitor import payload_digest

    stub_pkg = tmp_path / "stub_argv" / "lm_eval"
    stub_pkg.mkdir(parents=True)
    (stub_pkg / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "__main__.py").write_text(
        "import argparse, json, pathlib, sys\n"
        "p = argparse.ArgumentParser()\n"
        "for f in ('--model', '--model_args', '--tasks', '--output_path'):\n"
        "    p.add_argument(f)\n"
        "args, _ = p.parse_known_args()\n"
        "ma = json.loads(args.model_args)\n"
        "assert ma['model'] == 'org/model,rev=main,tp=2'\n"
        "assert ma['base_url'] == 'https://api.example/v1?x=1,2&k=v'\n"
        "out = pathlib.Path(args.output_path) / 'm'\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "json.dump({'results': {'demo': {'acc,none': 0.9}}, 'configs': {'demo': {'test_split': 'test'}}}, open(out / 'results.json', 'w'))\n",
        encoding="utf-8",
    )

    cand_special = tmp_path / "special_endpoint.json"
    cand_special.write_text(
        json.dumps({"model": "org/model,rev=main,tp=2", "base_url": "https://api.example/v1?x=1,2&k=v"}),
        encoding="utf-8",
    )
    digest = payload_digest(kind="endpoint", answers={}, path=cand_special)
    target = {
        "adapter": "lm_eval_harness",
        "suite": "demo",
        "candidate_kind": "endpoint",
        "execution_context": {"candidate_sha256": digest},
        "evaluator_runtime": {
            "fingerprint": "lm-eval@sha256:" + "d" * 64,
            "python": sys.executable,
            "api_key_env": "MY_SPECIAL_KEY",
            "env": {"PYTHONPATH": str(stub_pkg.parent)},
        },
    }
    monkeypatch.setenv("MY_SPECIAL_KEY", "tok")
    adapter = LmEvalHarnessAdapter.from_target(target)
    argv = adapter._argv(
        candidate=cand_special,
        target_path=tmp_path / "t.json",
        results_path=tmp_path / "r.json",
        run_dir=tmp_path,
        target=target,
        endpoint_args={"model": "org/model,rev=main,tp=2", "base_url": "https://api.example/v1?x=1,2&k=v"},
    )
    ma_idx = argv.index("--model_args")
    assert json.loads(argv[ma_idx + 1]) == {
        "model": "org/model,rev=main,tp=2",
        "base_url": "https://api.example/v1?x=1,2&k=v",
    }
    receipt = adapter.score(cand_special, target, run_dir=tmp_path / "run_special")
    assert receipt.metrics == {"demo.acc,none": 0.9}

    # Invalid endpoint candidate JSON payloads
    for idx, bad_payload in enumerate([
        {"model": "m", "base_url": "https://api.example/v1", "api_key": "raw"},
        {"model": "m", "base_url": "https://api.example/v1", "pretrained": "/tmp/m"},
        {"endpoint": {"model": "m", "base_url": "https://api.example/v1", "api_key": "raw"}},
        {"endpoint": {"model": "m", "base_url": "https://api.example/v1", "pretrained": "/tmp/m"}},
        {"model": "   ", "base_url": "https://api.example/v1"},
        {"model": 123, "base_url": "https://api.example/v1"},
        {"endpoint": {"model": "", "base_url": "https://api.example/v1"}},
    ]):
        bad_file = tmp_path / f"bad_{idx}.json"
        bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
        bad_target = {
            "adapter": "lm_eval_harness",
            "suite": "demo",
            "candidate_kind": "endpoint",
            "evaluator_runtime": {
                "fingerprint": "lm-eval@sha256:" + "d" * 64,
                "python": sys.executable,
                "api_key_env": "MY_SPECIAL_KEY",
            },
        }
        with pytest.raises(LmEvalRuntimeError):
            LmEvalHarnessAdapter.from_target(bad_target).score(bad_file, bad_target, run_dir=tmp_path / f"run_bad_{idx}")

    # Blank / non-string native_model_args["model"] when candidate is None
    for idx, bad_model in enumerate(["", "   ", 123, None]):
        static_target = {
            "adapter": "lm_eval_harness",
            "suite": "demo",
            "candidate_kind": "endpoint",
            "evaluator_runtime": {
                "fingerprint": "lm-eval@sha256:" + "d" * 64,
                "python": sys.executable,
                "api_key_env": "MY_SPECIAL_KEY",
                "model_args": {"model": bad_model, "base_url": "http://127.0.0.1:9000/v1"},
            },
        }
        with pytest.raises(LmEvalRuntimeError, match="nonempty model"):
            LmEvalHarnessAdapter.from_target(static_target).score(None, static_target, run_dir=tmp_path / f"run_static_bad_{idx}")


def test_lm_eval_endpoint_gpu_lease_refusal_and_signature_without_self():
    from multivac_rsi.run_config import _check_task_evaluation_options
    from multivac_rsi_evals_frameworks.lm_eval_group import LmEvalTaskGroup

    for exec_mode, extra in [
        ("compute", {"image": IMAGE, "lm_eval": {"model_args": {"base_url": "http://127.0.0.1:8000/v1"}}}),
        ("local", {"lm_eval": {"api_key_env": "K"}}),
    ]:
        with pytest.raises(ValueError, match="GPU lease"):
            load_task_evaluation("lm-eval:demo", {
                "candidate_kind": "endpoint",
                "execution": exec_mode,
                "lease": {"gpu": 1, "cpu": 1, "mem_gb": 1, "timeout_s": 120},
                "timeout_s": 60,
                **extra,
            })

    sig = inspect.signature(LmEvalTaskGroup)
    assert "self" not in sig.parameters
    sig.bind(tasks=["mc_demo"], image=IMAGE)
    _check_task_evaluation_options({"evaluation": {"plugin": "lm-eval:mc_demo", "options": {"image": IMAGE}}})
    with pytest.raises(ValueError, match="do not fit"):
        _check_task_evaluation_options({"evaluation": {"plugin": "lm-eval:mc_demo", "options": {"imaeg": IMAGE}}})


def test_vlmevalkit_non_endpoint_refusal_and_non_mapping_env_refusal(tmp_path):
    script = _touch(tmp_path / "r.py", "print('ok')\n")
    for bad_kind in ("weights", "final_model", "code"):
        with pytest.raises(ValueError, match="unsupported candidate_kind"):
            load_task_evaluation("vlmevalkit:MMBench", {
                "image": IMAGE,
                "version": "0.1.0",
                "candidate_kind": bad_kind,
                "vlmevalkit": {
                    "commit": "c", "script": str(script), "models": ["m"],
                    "judge": "j", "judge_base_url": "https://ep/v1", "api_key_env": "K",
                },
            })

    # Non-mapping falsy env=[] must fail closed rather than coercing to {}
    with pytest.raises(ValueError, match="env must map"):
        load_task_evaluation("lm-eval:demo", {"image": IMAGE, "env": []})


def test_dynamic_catalog_frozenset_sorting_and_single_scan_sequence_ops(monkeypatch):
    class FrozensetShapeTask:
        @classmethod
        def evaluation_shape(cls):
            return ("frozenset_eval", frozenset({"vlm", "llm", "agent"}), frozenset({"weights", "code", "endpoint"}))

        @classmethod
        def catalog_entry(cls):
            return library_catalog.LibraryEntry(
                "eval", "frozenset_eval", "acme/frozenset", "frozenset test eval",
                status="implemented", entrypoint="registered:multivac_rsi.task_evaluations:frozenset-eval",
            )

    ep_task = SimpleNamespace(name="frozenset-eval", extras=["scorer"], load=lambda: FrozensetShapeTask, dist=None)
    calls = {ENTRY_POINT_GROUP: 0, "multivac_rsi.evaluation_adapters": 0}

    def fake_installed(group):
        if group in calls:
            calls[group] += 1
        if group == ENTRY_POINT_GROUP:
            return [ep_task]
        return []

    monkeypatch.setattr(plugin_reference, "installed", fake_installed)

    adapters = eval_config.adapter_catalog()
    row = next(item for item in adapters if item.id == "frozenset_eval")
    assert row.modalities == ("agent", "llm", "vlm")
    assert row.candidate_kinds == ("code", "endpoint", "weights")

    # Verify _DynamicCatalog sequence operations do a single EP scan per call (no O(N^2))
    cat_entry = FrozensetShapeTask.catalog_entry()
    for op in (
        lambda: list(reversed(library_catalog.CATALOG)),
        lambda: cat_entry in library_catalog.CATALOG,
        lambda: library_catalog.CATALOG.index(cat_entry),
        lambda: library_catalog.CATALOG.count(cat_entry),
    ):
        calls[ENTRY_POINT_GROUP] = 0
        op()
        assert calls[ENTRY_POINT_GROUP] == 1

    # Verify _DynamicAdapterCatalog sequence operations do a single scan per group
    for op in (
        lambda: list(reversed(eval_config.OPEN_SOURCE_ADAPTERS)),
        lambda: row in eval_config.OPEN_SOURCE_ADAPTERS,
        lambda: eval_config.OPEN_SOURCE_ADAPTERS.index(row),
        lambda: eval_config.OPEN_SOURCE_ADAPTERS.count(row),
    ):
        calls[ENTRY_POINT_GROUP] = 0
        calls["multivac_rsi.evaluation_adapters"] = 0
        op()
        assert calls[ENTRY_POINT_GROUP] == 2  # 1 from library_catalog.CATALOG + 1 from adapter_catalog loop 2
        assert calls["multivac_rsi.evaluation_adapters"] == 1
