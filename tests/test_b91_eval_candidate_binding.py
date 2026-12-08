"""Regression tests for Batch 91: real-task candidate binding & compute execution for
evalscope, lighteval, and opencompass evaluation adapters."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest

from multivac_rsi.task_evaluation import load_task_evaluation
from multivac_rsi_evals_frameworks.evalscope import EvalscopeAdapter, EvalscopeRuntimeError
from multivac_rsi_evals_frameworks.lighteval import LightevalAdapter, LightevalRuntimeError
from multivac_rsi_evals_frameworks.opencompass import (
    OpencompassAdapter, OpencompassConfigurationError, OpencompassRuntimeError,
)

IMAGE = "registry.example/user/img@sha256:" + "a" * 64
FP = "test-eval@sha256:" + "b" * 64


def _write_evalscope_stub(tmp_path: Path) -> Path:
    stub = tmp_path / "evalscope_stub"
    (stub / "evalscope" / "cli").mkdir(parents=True)
    (stub / "evalscope" / "__init__.py").write_text("", encoding="utf-8")
    (stub / "evalscope" / "cli" / "__init__.py").write_text("", encoding="utf-8")
    (stub / "evalscope" / "cli" / "cli.py").write_text(
        "import argparse, json, os\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('cmd')\n"
        "p.add_argument('--model')\n"
        "p.add_argument('--api-url')\n"
        "p.add_argument('--api-key', default='')\n"
        "p.add_argument('--eval-type')\n"
        "p.add_argument('--datasets', nargs='+')\n"
        "p.add_argument('--dataset-args', default=None)\n"
        "p.add_argument('--work-dir')\n"
        "p.add_argument('--no-timestamp', action='store_true')\n"
        "a, _ = p.parse_known_args()\n"
        "wd = Path(a.work_dir)\n"
        "(wd / 'reports' / 'm').mkdir(parents=True, exist_ok=True)\n"
        "(Path.cwd() / 'observed.json').write_text(json.dumps({\n"
        "    'model': a.model, 'api_url': a.api_url, 'datasets': a.datasets,\n"
        "    'dataset_args': json.loads(a.dataset_args) if a.dataset_args else None,\n"
        "    'env_key': os.environ.get('EVALSCOPE_API_KEY'),\n"
        "    'work_dir': str(wd),\n"
        "}), encoding='utf-8')\n"
        "for ds in a.datasets:\n"
        "    (wd / 'reports' / 'm' / f'{ds}.json').write_text(json.dumps({\n"
        "        'schema_version': 2, 'dataset_name': ds,\n"
        "        'primary_metric_identity': {'name': 'acc', 'aggregation': 'mean', 'dimensions': {}},\n"
        "        'metrics': [{'identity': {'name': 'acc', 'aggregation': 'mean', 'dimensions': {}},\n"
        "                     'score': 0.75, 'categories': []}],\n"
        "    }), encoding='utf-8')\n",
        encoding="utf-8",
    )
    return stub


def _write_lighteval_stub(tmp_path: Path) -> Path:
    stub = tmp_path / "lighteval_stub"
    (stub / "lighteval").mkdir(parents=True)
    (stub / "lighteval" / "__init__.py").write_text("", encoding="utf-8")
    (stub / "lighteval" / "__main__.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "out_dir = Path(args[args.index('--output-dir') + 1])\n"
        "model_arg = args[2]\n"
        "tasks = args[3]\n"
        "res_dir = out_dir / 'results' / 'stub_model'\n"
        "res_dir.mkdir(parents=True, exist_ok=True)\n"
        "yaml_body = Path(model_arg).read_text(encoding='utf-8') if Path(model_arg).is_file() else None\n"
        "(out_dir / 'observed.json').write_text(json.dumps({\n"
        "    'model_arg': model_arg, 'tasks': tasks, 'yaml_body': yaml_body,\n"
        "    'env_key': os.environ.get('OPENAI_API_KEY'),\n"
        "}), encoding='utf-8')\n"
        "(res_dir / 'results_2026-12-08.json').write_text(json.dumps({\n"
        "    'results': {tasks: {'acc': 0.8}},\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    return stub


def _write_opencompass_stub(tmp_path: Path) -> Path:
    stub = tmp_path / "opencompass_stub"
    (stub / "opencompass" / "cli").mkdir(parents=True)
    (stub / "opencompass" / "__init__.py").write_text("", encoding="utf-8")
    (stub / "opencompass" / "cli" / "__init__.py").write_text("", encoding="utf-8")
    (stub / "opencompass" / "cli" / "main.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "cfg = Path(sys.argv[1])\n"
        "wd = Path(sys.argv[sys.argv.index('-w') + 1])\n"
        "sdir = wd / '20261208_000000' / 'summary'\n"
        "sdir.mkdir(parents=True, exist_ok=True)\n"
        "(wd / 'observed.json').write_text(json.dumps({\n"
        "    'config_text': cfg.read_text(encoding='utf-8'),\n"
        "    'env_key': os.environ.get('OPENAI_API_KEY'),\n"
        "}), encoding='utf-8')\n"
        "(sdir / 'summary_20261208_000000.csv').write_text(\n"
        "    'dataset,version,metric,mode,m\\narith,1,accuracy,gen,85.0\\n', encoding='utf-8'\n"
        ")\n",
        encoding="utf-8",
    )
    return stub


def test_evalscope_compute_group_and_code_prompt_binding(tmp_path):
    stub = _write_evalscope_stub(tmp_path)
    plugin = load_task_evaluation("evalscope:arc,gsm8k", {
        "execution": "compute",
        "image": IMAGE,
        "python": sys.executable,
        "candidate_kind": "code",
        "metrics": ["arc.acc/mean", "gsm8k.acc/mean"],
        "evalscope": {
            "model": "qwen-served",
            "api_url": "http://127.0.0.1:8000/v1",
            "dataset_args": {"arc": {"subset_list": ["ARC-Easy"]}},
        },
        "env": {"PYTHONPATH": str(stub)},
    })
    assert plugin.execution == "compute"
    target = {
        "candidate_kind": "code",
        "evaluator_runtime": plugin.runtime(fingerprint=FP),
    }
    adapter = EvalscopeAdapter.from_target(target)
    cand = tmp_path / "system_prompt.txt"
    cand.write_text("Think step by step and output only the final choice.", encoding="utf-8")
    run_dir = tmp_path / "run_es_code"
    receipt = adapter.score(cand, target, run_dir=run_dir)
    assert receipt.metrics["arc.acc/mean"] == 0.75
    assert receipt.metrics["gsm8k.acc/mean"] == 0.75
    assert receipt.metadata["candidate_system_prompt_sha256"] == hashlib.sha256(
        b"Think step by step and output only the final choice."
    ).hexdigest()
    obs = json.loads((run_dir / "observed.json").read_text(encoding="utf-8"))
    assert obs["datasets"] == ["arc", "gsm8k"]
    assert obs["dataset_args"]["arc"]["subset_list"] == ["ARC-Easy"]
    assert obs["dataset_args"]["arc"]["system_prompt"] == "Think step by step and output only the final choice."
    assert obs["dataset_args"]["gsm8k"]["system_prompt"] == "Think step by step and output only the final choice."
    assert obs["env_key"] == "EMPTY"


def test_evalscope_endpoint_candidate_dynamic_binding_and_url_guard(tmp_path):
    stub = _write_evalscope_stub(tmp_path)
    target = {
        "candidate_kind": "endpoint",
        "evaluator_runtime": {
            "fingerprint": FP,
            "python": sys.executable,
            "datasets": ["gsm8k"],
            "env": {"PYTHONPATH": str(stub)},
        },
    }
    adapter = EvalscopeAdapter.from_target(target)
    cand = tmp_path / "ep.json"
    cand.write_text(json.dumps({"endpoint": {"model": "minicpm-ft-r1", "base_url": "http://10.0.0.5:8000/v1"}}),
                    encoding="utf-8")
    run_dir = tmp_path / "run_es_ep"
    receipt = adapter.score(cand, target, run_dir=run_dir)
    assert receipt.metadata["served_model"]["model"] == "minicpm-ft-r1"
    assert receipt.metadata["served_model"]["api_url"] == "http://10.0.0.5:8000/v1"
    obs = json.loads((run_dir / "observed.json").read_text(encoding="utf-8"))
    assert obs["model"] == "minicpm-ft-r1"
    assert obs["api_url"] == "http://10.0.0.5:8000/v1"

    bad = tmp_path / "bad_ep.json"
    bad.write_text(json.dumps({"model": "m", "base_url": "http://user:pass@10.0.0.5:8000/v1"}), encoding="utf-8")
    with pytest.raises(EvalscopeRuntimeError, match="credentials"):
        adapter.score(bad, target, run_dir=tmp_path / "run_bad")


def test_lighteval_code_prompt_yaml_and_endpoint_binding(tmp_path):
    stub = _write_lighteval_stub(tmp_path)
    target_code = {
        "candidate_kind": "code",
        "suite": "gsm8k|0",
        "evaluator_runtime": {
            "fingerprint": FP,
            "python": sys.executable,
            "tasks": "gsm8k|0",
            "model_args": {"model_name": "openai/m", "base_url": "http://127.0.0.1:8000/v1"},
            "env": {"PYTHONPATH": str(stub)},
        },
    }
    adapter_code = LightevalAdapter.from_target(target_code)
    prompt_dir = tmp_path / "prompt_cand"
    prompt_dir.mkdir()
    (prompt_dir / "prompt.json").write_text(
        json.dumps({"system_prompt": "Solve carefully: line1\nkey: value # tricky yaml"}),
        encoding="utf-8",
    )
    run_code = tmp_path / "run_le_code"
    receipt = adapter_code.score(prompt_dir, target_code, run_dir=run_code)
    assert receipt.metrics["gsm8k|0.acc"] == 0.8
    obs = json.loads(next(run_code.glob("lighteval_output_*/observed.json")).read_text(encoding="utf-8"))
    assert obs["model_arg"].endswith("lighteval_model.yaml")
    parsed = json.loads(obs["yaml_body"])
    assert parsed["model_parameters"]["system_prompt"] == "Solve carefully: line1\nkey: value # tricky yaml"
    assert parsed["model_parameters"]["model_name"] == "openai/m"
    assert obs["env_key"] == "EMPTY"

    target_ep = {
        "candidate_kind": "endpoint",
        "suite": "arc|0",
        "evaluator_runtime": {
            "fingerprint": FP,
            "python": sys.executable,
            "tasks": "arc|0",
            "env": {"PYTHONPATH": str(stub)},
        },
    }
    adapter_ep = LightevalAdapter.from_target(target_ep)
    ep = tmp_path / "ep.json"
    ep.write_text(json.dumps({"model": "openai/ft-v2", "base_url": "http://10.0.0.9:8000/v1"}), encoding="utf-8")
    run_ep = tmp_path / "run_le_ep"
    receipt_ep = adapter_ep.score(ep, target_ep, run_dir=run_ep)
    assert receipt_ep.metadata["served_model"]["model_name"] == "openai/ft-v2"
    obs_ep = json.loads(next(run_ep.glob("lighteval_output_*/observed.json")).read_text(encoding="utf-8"))
    assert "model_name=openai/ft-v2" in obs_ep["model_arg"]
    assert "base_url=http://10.0.0.9:8000/v1" in obs_ep["model_arg"]


def test_opencompass_compute_group_code_prompt_and_endpoint_binding(tmp_path):
    stub = _write_opencompass_stub(tmp_path)
    ds = tmp_path / "arith.jsonl"
    ds.write_text('{"question": "2+2?", "answer": "4"}\n', encoding="utf-8")
    plugin = load_task_evaluation("opencompass:arith", {
        "execution": "compute",
        "image": IMAGE,
        "python": sys.executable,
        "candidate_kind": "code",
        "metrics": ["arith.accuracy"],
        "opencompass": {
            "model": "qwen-served",
            "api_base": "http://127.0.0.1:8000/v1",
            "dataset_path": str(ds),
            "input_columns": ["question"],
            "output_column": "answer",
            "prompt": "Q: {question}",
            "think_re_pattern": r".*",
        },
        "env": {"PYTHONPATH": str(stub)},
    })
    assert plugin.execution == "compute"
    target = {"candidate_kind": "code", "evaluator_runtime": plugin.runtime(fingerprint=FP)}
    adapter = OpencompassAdapter.from_target(target)
    cand = tmp_path / "hostile_prompt.txt"
    hostile = 'Rule: return "only" the number.\n__import__(\'os\').system(\'echo pwned\')'
    cand.write_text(hostile, encoding="utf-8")
    run_dir = tmp_path / "run_oc_code"
    receipt = adapter.score(cand, target, run_dir=run_dir)
    assert receipt.metrics["arith.m.accuracy"] == 85.0
    obs = json.loads((run_dir / "opencompass_work" / "observed.json").read_text(encoding="utf-8"))
    assert obs["env_key"] == "EMPTY"
    tree = ast.parse(obs["config_text"])
    assert not any(isinstance(n, ast.With) for n in ast.walk(tree))
    spec_node = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "SPEC")
    parsed_spec = ast.literal_eval(spec_node)
    assert parsed_spec["dataset"]["system_prompt"] == hostile

    link = tmp_path / "symlink_prompt.txt"
    link.symlink_to(cand)
    with pytest.raises(OpencompassRuntimeError, match="symlink"):
        adapter.score(link, target, run_dir=tmp_path / "run_oc_sym")

    # Endpoint candidate dynamic binding
    target_ep = {
        "candidate_kind": "endpoint",
        "evaluator_runtime": {
            "fingerprint": FP,
            "python": sys.executable,
            "dataset_path": str(ds),
            "dataset_abbr": "arith",
            "input_columns": ["question"],
            "output_column": "answer",
            "prompt": "Q: {question}",
            "think_re_pattern": r".*",
            "env": {"PYTHONPATH": str(stub)},
        },
    }
    adapter_ep = OpencompassAdapter.from_target(target_ep)
    ep = tmp_path / "oc_ep.json"
    ep.write_text(json.dumps({"model": "served-ft-v3", "base_url": "http://10.0.0.12:8000/v1"}), encoding="utf-8")
    run_ep = tmp_path / "run_oc_ep"
    receipt_ep = adapter_ep.score(ep, target_ep, run_dir=run_ep)
    assert receipt_ep.metadata["served_model"]["model"] == "served-ft-v3"
    assert receipt_ep.metadata["served_model"]["api_base"] == "http://10.0.0.12:8000/v1"

def test_unauthenticated_adapters_never_exfiltrate_host_env_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret-must-not-leak")
    monkeypatch.setenv("EVALSCOPE_API_KEY", "sk-evalscope-secret-must-not-leak")

    # Evalscope
    es_stub = _write_evalscope_stub(tmp_path)
    es_target = {
        "candidate_kind": "endpoint",
        "evaluator_runtime": {
            "fingerprint": FP, "python": sys.executable, "datasets": ["arc"],
            "env": {"PYTHONPATH": str(es_stub)},
        },
    }
    ep = tmp_path / "ep_keycheck.json"
    ep.write_text(json.dumps({"model": "Qwen/Qwen3-4B", "base_url": "http://10.0.0.5:8000/v1"}), encoding="utf-8")
    es_run = tmp_path / "run_es_keycheck"
    EvalscopeAdapter.from_target(es_target).score(ep, es_target, run_dir=es_run)
    es_obs = json.loads((es_run / "observed.json").read_text(encoding="utf-8"))
    assert es_obs["env_key"] == "EMPTY"

    # Lighteval
    le_stub = _write_lighteval_stub(tmp_path)
    le_target = {
        "candidate_kind": "endpoint", "suite": "arc|0",
        "evaluator_runtime": {
            "fingerprint": FP, "python": sys.executable, "tasks": "arc|0",
            "env": {"PYTHONPATH": str(le_stub)},
        },
    }
    le_run = tmp_path / "run_le_keycheck"
    LightevalAdapter.from_target(le_target).score(ep, le_target, run_dir=le_run)
    le_obs = json.loads(next(le_run.glob("lighteval_output_*/observed.json")).read_text(encoding="utf-8"))
    assert le_obs["env_key"] == "EMPTY"

    # OpenCompass
    oc_stub = _write_opencompass_stub(tmp_path)
    ds = tmp_path / "arith_kc.jsonl"
    ds.write_text('{"question": "1+1?", "answer": "2"}\n', encoding="utf-8")
    oc_target = {
        "candidate_kind": "endpoint",
        "evaluator_runtime": {
            "fingerprint": FP, "python": sys.executable, "dataset_path": str(ds),
            "dataset_abbr": "arith", "input_columns": ["question"], "output_column": "answer",
            "prompt": "Q: {question}", "think_re_pattern": r".*",
            "env": {"PYTHONPATH": str(oc_stub)},
        },
    }
    oc_run = tmp_path / "run_oc_keycheck"
    OpencompassAdapter.from_target(oc_target).score(ep, oc_target, run_dir=oc_run)
    oc_obs = json.loads((oc_run / "opencompass_work" / "observed.json").read_text(encoding="utf-8"))
    assert oc_obs["env_key"] == "EMPTY"
    tree = ast.parse(oc_obs["config_text"])
    spec_node = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "SPEC")
    parsed_spec = ast.literal_eval(spec_node)
    # Stable abbr="candidate" avoids path traversal and per-iteration metric key drift
    assert parsed_spec["model"]["abbr"] == "candidate"
    assert parsed_spec["model"]["path"] == "Qwen/Qwen3-4B"


@pytest.mark.parametrize("bad_model", [
    "--work-dir",
    "-x",
    "/abs/path",
    "../../escape",
    "bad,comma",
    "bad=eq",
    "bad space",
    "bad\nnewline",
    "bad\x7fdel",
    "a" * 257,
])
def test_endpoint_model_name_rejects_flag_path_csv_injection(tmp_path, bad_model):
    target = {
        "candidate_kind": "endpoint",
        "evaluator_runtime": {"fingerprint": FP, "python": sys.executable, "datasets": ["arc"]},
    }
    adapter = EvalscopeAdapter.from_target(target)
    ep = tmp_path / "bad_model.json"
    ep.write_text(json.dumps({"model": bad_model, "base_url": "http://10.0.0.5:8000/v1"}), encoding="utf-8")
    with pytest.raises(EvalscopeRuntimeError, match="model"):
        adapter.score(ep, target, run_dir=tmp_path / "run_bad_model")


@pytest.mark.parametrize("bad_url", [
    "http://10.0.0.5:abc/v1",
    "http://10.0.0.5:99999/v1",
    "http://10.0.0.5:8000/v1\x7f",
])
def test_endpoint_url_rejects_bad_port_and_del(tmp_path, bad_url):
    target = {
        "candidate_kind": "endpoint",
        "evaluator_runtime": {"fingerprint": FP, "python": sys.executable, "datasets": ["arc"]},
    }
    adapter = EvalscopeAdapter.from_target(target)
    ep = tmp_path / "bad_url.json"
    ep.write_text(json.dumps({"model": "good-model", "base_url": bad_url}), encoding="utf-8")
    with pytest.raises(EvalscopeRuntimeError, match="port|control"):
        adapter.score(ep, target, run_dir=tmp_path / "run_bad_url")


def test_code_candidate_kind_fails_closed_when_candidate_is_none(tmp_path):
    es_target = {
        "candidate_kind": "code",
        "evaluator_runtime": {
            "fingerprint": FP, "python": sys.executable, "datasets": ["arc"],
            "model": "m", "api_url": "http://127.0.0.1:8000/v1", "allow_unauthenticated_endpoint": True,
        },
    }
    with pytest.raises(EvalscopeRuntimeError, match="prompt candidate is missing"):
        EvalscopeAdapter.from_target(es_target).score(None, es_target, run_dir=tmp_path / "es_none")

    le_target = {
        "candidate_kind": "code", "suite": "arc|0",
        "evaluator_runtime": {
            "fingerprint": FP, "python": sys.executable, "tasks": "arc|0",
            "model_args": {"model_name": "m", "base_url": "http://127.0.0.1:8000/v1"},
        },
    }
    with pytest.raises(LightevalRuntimeError, match="prompt candidate is missing"):
        LightevalAdapter.from_target(le_target).score(None, le_target, run_dir=tmp_path / "le_none")

    ds = tmp_path / "arith_none.jsonl"
    ds.write_text('{"question": "1+1?", "answer": "2"}\n', encoding="utf-8")
    oc_target = {
        "candidate_kind": "code",
        "evaluator_runtime": {
            "fingerprint": FP, "python": sys.executable, "dataset_path": str(ds),
            "dataset_abbr": "arith", "input_columns": ["question"], "output_column": "answer",
            "prompt": "Q: {question}", "think_re_pattern": r".*",
            "model": "m", "api_base": "http://127.0.0.1:8000/v1", "allow_unauthenticated_endpoint": True,
        },
    }
    with pytest.raises(OpencompassRuntimeError, match="prompt candidate is missing"):
        OpencompassAdapter.from_target(oc_target).score(None, oc_target, run_dir=tmp_path / "oc_none")


# ---------------------------------------------------------------------------
# Batch 92: real-cluster offline / EXDEV regressions
# ---------------------------------------------------------------------------


def test_evalscope_landlock_exdev_replace_shim_recovers_cross_dir_replace(tmp_path):
    import errno
    import os
    import subprocess
    from multivac_rsi_evals_frameworks.evalscope import _LANDLOCK_REPLACE_SHIM

    compat = tmp_path / "compat"
    compat.mkdir()
    (compat / "sitecustomize.py").write_text(_LANDLOCK_REPLACE_SHIM, encoding="utf-8")
    work = tmp_path / "configs"
    sub = work / ".task-config-abc"
    sub.mkdir(parents=True)
    src = sub / "task_config.yaml"
    dst = work / "task_config.yaml"
    src.write_text("datasets: [general_qa]\n", encoding="utf-8")

    # Simulate Landlock ABI 1: refuse cross-directory os.replace with EXDEV, allow same-dir replace
    probe = (
        "import errno, os, pathlib, sitecustomize\n"
        "real = sitecustomize._orig_replace\n"
        "def fake_landlock(s, d, *a, **kw):\n"
        "    if pathlib.Path(s).parent.resolve() != pathlib.Path(d).parent.resolve():\n"
        "        raise OSError(errno.EXDEV, 'Invalid cross-device link', str(s), None, str(d))\n"
        "    return real(s, d, *a, **kw)\n"
        "sitecustomize._orig_replace = fake_landlock\n"
        f"os.replace({str(src)!r}, {str(dst)!r})\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(compat)
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout
    assert dst.read_text(encoding="utf-8") == "datasets: [general_qa]\n"
    assert not src.exists()

    # Directories and symlinks must still fail closed with EXDEV
    sym = sub / "link.yaml"
    sym.symlink_to(dst)
    probe_sym = (
        "import errno, os, pathlib, sitecustomize\n"
        "real = sitecustomize._orig_replace\n"
        "def fake_landlock(s, d, *a, **kw):\n"
        "    if pathlib.Path(s).parent.resolve() != pathlib.Path(d).parent.resolve():\n"
        "        raise OSError(errno.EXDEV, 'Invalid cross-device link', str(s), None, str(d))\n"
        "    return real(s, d, *a, **kw)\n"
        "sitecustomize._orig_replace = fake_landlock\n"
        "try:\n"
        f"    os.replace({str(sym)!r}, {str(work / 'out_link.yaml')!r})\n"
        "except OSError as e:\n"
        "    assert e.errno == errno.EXDEV\n"
        "    print('EXDEV_PRESERVED')\n"
    )
    proc2 = subprocess.run([sys.executable, "-c", probe_sym], env=env, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr
    assert "EXDEV_PRESERVED" in proc2.stdout


def test_opencompass_tokenizer_path_validation_and_config_emission(tmp_path):
    stub = _write_opencompass_stub(tmp_path)
    ds = tmp_path / "arith.jsonl"
    ds.write_text('{"q": "1+1", "a": "2"}\n', encoding="utf-8")
    tok_dir = tmp_path / "local_tok"
    tok_dir.mkdir()
    target = {
        "candidate_kind": "code",
        "evaluator_runtime": {
            "fingerprint": FP,
            "python": sys.executable,
            "model": "deepseek-v4.1-flash",
            "api_base": "http://127.0.0.1:8000/v1",
            "allow_unauthenticated_endpoint": True,
            "tokenizer_path": str(tok_dir),
            "dataset_path": str(ds),
            "dataset_abbr": "arith",
            "input_columns": ["q"],
            "output_column": "a",
            "prompt": "{q}",
            "think_re_pattern": ".*",
            "env": {"PYTHONPATH": str(stub)},
        },
    }
    cand = tmp_path / "prompt.txt"
    cand.write_text("Output only the number.", encoding="utf-8")
    run_dir = tmp_path / "run_oc_tok"
    receipt = OpencompassAdapter.from_target(target).score(cand, target, run_dir=run_dir)
    assert receipt.metrics["arith.m.accuracy"] == 85.0
    spec = json.loads((run_dir / "opencompass_spec.json").read_text(encoding="utf-8"))
    assert spec["model"]["tokenizer_path"] == str(tok_dir)
    cfg = (run_dir / "opencompass_config.py").read_text(encoding="utf-8")
    assert 'tokenizer_path=_model.get("tokenizer_path")' in cfg

    bad_target = json.loads(json.dumps(target))
    bad_target["evaluator_runtime"]["tokenizer_path"] = "/tmp/bad\npath"
    with pytest.raises(OpencompassConfigurationError, match="tokenizer_path"):
        OpencompassAdapter.from_target(bad_target)


def test_lighteval_offline_litellm_env_defaults_and_override():
    target = {
        "candidate_kind": "code",
        "suite": "gsm8k|0",
        "evaluator_runtime": {
            "fingerprint": FP,
            "python": sys.executable,
            "tasks": "gsm8k|0",
            "model_args": {"model_name": "openai/m", "base_url": "http://127.0.0.1:8000/v1"},
        },
    }
    adapter = LightevalAdapter.from_target(target)
    assert adapter.env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert adapter.env["DO_NOT_TRACK"] == "1"
    assert adapter.env["GIT_PYTHON_REFRESH"] == "quiet"

    over = json.loads(json.dumps(target))
    over["evaluator_runtime"]["env"] = {"LITELLM_LOCAL_MODEL_COST_MAP": "False"}
    assert LightevalAdapter.from_target(over).env["LITELLM_LOCAL_MODEL_COST_MAP"] == "False"
