"""Batch 80b guardrails: trainer framework decoupling, dynamic EPs, compat staging, and security."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from multivac_rsi import library_catalog, plugin_reference, plugin_trees, snapshot_metadata, training_runtime
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.training import (
    LENGTH_FILTER_SOURCE,
    TrainingCapabilities,
    TrainingInputError,
    TrainingPlan,
    TrainingRecipePolicy,
    check_training_sequence_length,
    prepare_training_request,
)

ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = ROOT / "src" / "multivac_rsi"
TRAINERS_DIR = CORE_ROOT / "trainers"

FORBIDDEN_IMPORT_RE = re.compile(
    r"(?:(?<![A-Za-z])(?:trl|TRL|Trl)(?![a-z])|(?i:llamafactory|llama_factory|ms_swift|ms-swift|multivac_rsi_trainers_builtin))",
)
FORBIDDEN_IDENT_RE = FORBIDDEN_IMPORT_RE
FORBIDDEN_TOKEN_RE = re.compile(
    r"\b(trl|llamafactory|llama_factory|ms_swift|ms-swift|multivac_rsi_trainers_builtin)\b",
    re.IGNORECASE,
)


def _scan_core_ast_and_tokens() -> list[str]:
    violations: list[str] = []
    for path in sorted(CORE_ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if FORBIDDEN_IMPORT_RE.search(alias.name) or (
                        alias.asname and FORBIDDEN_IMPORT_RE.search(alias.asname)
                    ):
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if FORBIDDEN_IMPORT_RE.search(mod):
                    violations.append(f"{rel}:{node.lineno} from {mod} import ...")
                for alias in node.names:
                    if FORBIDDEN_IMPORT_RE.search(alias.name) or (
                        alias.asname and FORBIDDEN_IMPORT_RE.search(alias.asname)
                    ):
                        violations.append(f"{rel}:{node.lineno} from {mod} import {alias.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if FORBIDDEN_IDENT_RE.search(node.name):
                    violations.append(f"{rel}:{node.lineno} {type(node).__name__} {node.name}")
            elif isinstance(node, ast.arg):
                if FORBIDDEN_IDENT_RE.search(node.arg):
                    violations.append(f"{rel}:{node.lineno} arg {node.arg}")
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if FORBIDDEN_IDENT_RE.search(node.id):
                    violations.append(f"{rel}:{node.lineno} name {node.id}")
            elif isinstance(node, ast.Attribute):
                if FORBIDDEN_IDENT_RE.search(node.attr):
                    violations.append(f"{rel}:{node.lineno} attr .{node.attr}")
        for lineno, line in enumerate(text.splitlines(), 1):
            match = FORBIDDEN_TOKEN_RE.search(line)
            if match:
                violations.append(f"{rel}:{lineno} token {match.group(0)!r}")
    return violations


def test_core_trainers_directory_has_zero_framework_shims():
    files = {p.name for p in TRAINERS_DIR.glob("*.py")}
    assert files == {"__init__.py", "pinned_program.py", "python_method.py"}


def test_core_ast_and_tokens_have_zero_trainer_framework_references():
    assert _scan_core_ast_and_tokens() == []


def test_core_only_isolation_without_trainer_plugin_eps(monkeypatch):
    assert training_runtime.TRAINER_ENTRY_POINT_GROUP == "multivac_rsi.trainers"
    assert training_runtime.CORE_TRAINERS == frozenset({"python_method", "pinned_program"})

    orig_installed = plugin_reference.installed

    def without_trainers(group):
        if group == training_runtime.TRAINER_ENTRY_POINT_GROUP:
            return []
        return orig_installed(group)

    monkeypatch.setattr(plugin_reference, "installed", without_trainers)
    registry = training_runtime.default_training_registry()
    assert registry.names("training") == ("pinned_program", "python_method")

    entries = list(library_catalog.CATALOG)
    assert entries
    ids = {item.id for item in entries}
    assert not (ids & {"llamafactory", "ms_swift", "trl"})


def test_builtin_trainer_plugin_discovery_and_catalog_resolution():
    plugin_trees.activate()
    plugin_dir = ROOT / "plugins" / "multivac-rsi-trainers-builtin"
    assert plugin_dir in plugin_trees.plugin_trees(ROOT)
    assert str(plugin_dir / "src") in sys.path

    generated = snapshot_metadata.generated_files(ROOT)
    ep_rel = "plugins/multivac-rsi-trainers-builtin/src/multivac_rsi_trainers_builtin.egg-info/entry_points.txt"
    assert ep_rel in generated
    ep_text = generated[ep_rel].decode("utf-8")
    assert "[multivac_rsi.trainers]" in ep_text
    for expected in ("llamafactory", "ms_swift", "trl"):
        assert f"{expected} =" in ep_text

    names = set(training_runtime.default_training_registry().names("training"))
    assert {"llamafactory", "ms_swift", "pinned_program", "python_method", "trl"} <= names

    for expected in ("llamafactory", "ms_swift", "trl"):
        item = library_catalog.entry(expected)
        assert item.entrypoint == f"registered:multivac_rsi.trainers:{expected}"
        assert library_catalog.resolve_entrypoint(item) is not None


def test_third_party_trainer_ep_dynamic_and_fail_closed(monkeypatch):
    class CustomAdapter:
        def capabilities(self):
            return TrainingCapabilities(name="custom_trainer", algorithms=frozenset({"sft"}))

        def prepare(self, *, model, data, recipe, artifacts):
            raise NotImplementedError

        def train(self, plan, *, service, artifacts, parent=None):
            raise NotImplementedError

    def make_custom(configuration):
        return CustomAdapter()

    orig_installed = plugin_reference.installed

    def with_eps(fake_eps):
        def _installed(group):
            if group == training_runtime.TRAINER_ENTRY_POINT_GROUP:
                return list(fake_eps)
            return orig_installed(group)

        return _installed

    custom_ep = types.SimpleNamespace(name="custom_trainer", value="third_party:make_custom", load=lambda: make_custom)
    monkeypatch.setattr(plugin_reference, "installed", with_eps([custom_ep]))
    registry = training_runtime.default_training_registry()
    assert "custom_trainer" in registry.names("training")
    adapter = training_runtime.training_adapter_from_config(
        {"adapter": "custom_trainer", "required_algorithms": ["sft"]},
        registry=registry,
    )
    assert adapter.capabilities().name == "custom_trainer"

    # No stale cache: removing the EP removes it on next call
    monkeypatch.setattr(plugin_reference, "installed", with_eps([]))
    assert "custom_trainer" not in training_runtime.default_training_registry().names("training")

    # Fail closed on empty EP name
    empty_ep = types.SimpleNamespace(name="  ", value="third_party:empty", load=lambda: make_custom)
    monkeypatch.setattr(plugin_reference, "installed", with_eps([empty_ep]))
    with pytest.raises(ValueError):
        training_runtime.default_training_registry()

    # Fail closed on shadowing CORE_TRAINERS
    for core_name in ("python_method", "pinned_program"):
        shadow_ep = types.SimpleNamespace(name=core_name, value="third_party:shadow", load=lambda: make_custom)
        monkeypatch.setattr(plugin_reference, "installed", with_eps([shadow_ep]))
        with pytest.raises(ValueError):
            training_runtime.default_training_registry()

    # Fail closed on duplicate EP name
    dup1 = types.SimpleNamespace(name="dup_trainer", value="third_party:a", load=lambda: make_custom)
    dup2 = types.SimpleNamespace(name="dup_trainer", value="third_party:b", load=lambda: make_custom)
    monkeypatch.setattr(plugin_reference, "installed", with_eps([dup1, dup2]))
    with pytest.raises(ValueError):
        training_runtime.default_training_registry()

    # Fail closed on non-callable registration
    bad_ep = types.SimpleNamespace(name="bad_trainer", value="third_party:bad", load=lambda: 12345)
    monkeypatch.setattr(plugin_reference, "installed", with_eps([bad_ep]))
    with pytest.raises((TypeError, ValueError)):
        training_runtime.default_training_registry()


def test_trl_prepare_stages_compat_via_package_file(tmp_path):
    from multivac_rsi_trainers_builtin.trl import TrlSftAdapter

    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    model_ref = artifacts.add_path(model_dir, "model")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text(json.dumps({"text": "hello world"}) + "\n", encoding="utf-8")
    data_ref = artifacts.add_path(data_dir, "data")

    adapter = TrlSftAdapter(
        lease=LeaseSpec(role=Role.TRAIN, image="img@sha256:" + "a" * 64, gpu=1, cpu=4, mem_gb=32, timeout_s=600),
        version="1.17.1",
        max_dropped_fraction=0.0,
        triton_cache_manager="same_directory",
    )
    plan = adapter.prepare(model=model_ref, data=data_ref, recipe={"max_length": 1024}, artifacts=artifacts)
    compat_dir = Path(artifacts.resolve(plan.inputs["compat"]))
    assert (compat_dir / "sitecustomize.py").read_bytes() == plugin_trees.package_file(
        "multivac_rsi/runtime_compat/fla_device.py"
    ).read_bytes()
    assert (compat_dir / "triton_same_directory.py").read_bytes() == plugin_trees.package_file(
        "multivac_rsi/runtime_compat/triton_cache.py"
    ).read_bytes()


def test_chat_template_resolvers_validation_and_execution(tmp_path):
    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}) + "\n",
        encoding="utf-8",
    )
    model_ref = artifacts.add_path(model_dir, "model")
    data_ref = artifacts.add_path(data_dir, "data")
    lease = LeaseSpec(role=Role.TRAIN, image="img@sha256:" + "a" * 64, gpu=1, cpu=4, mem_gb=32, timeout_s=600)
    base_spec = {
        "dataset_input": "data",
        "tokenizer_input": "model",
        "max_length": 4096,
        "text_field": "text",
        "max_dropped_fraction": 0.0,
    }

    # Valid resolvers pass TrainingPlan validation
    plan = TrainingPlan(
        "custom",
        "sft",
        {"model": model_ref, "data": data_ref},
        ("python3", "-c", "pass"),
        lease,
        length_filter={**base_spec, "assistant_only_loss": True, "chat_template_resolvers": ["pkg.mod:getter"]},
    )
    assert list(plan.length_filter["chat_template_resolvers"]) == ["pkg.mod:getter"]

    # Invalid resolvers fail closed on TrainingPlan
    for bad in (
        "pkg.mod:getter",
        {"a": "b"},
        [123],
        ["os;system"],
        [""],
        ["no_colon"],
        ["a.b:"],
        [":attr"],
        ["1bad:attr"],
        ["a..b:attr"],
    ):
        with pytest.raises(ValueError):
            TrainingPlan(
                "custom",
                "sft",
                {"model": model_ref, "data": data_ref},
                ("python3", "-c", "pass"),
                lease,
                length_filter={**base_spec, "chat_template_resolvers": bad},
            )

    # LENGTH_FILTER_SOURCE executes valid custom resolver and fails closed on bad specs
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(
        "class _Tok:\n"
        "    chat_template = \"{% for m in messages %}{{ m['content'] }}{% endfor %}\"\n"
        "    def get_vocab(self): return {'a': 0}\n"
        "    def get_added_vocab(self): return {}\n"
        "    def apply_chat_template(self, msgs, chat_template=None, tokenize=True, **kw):\n"
        "        assert chat_template and 'generation' in chat_template\n"
        "        return {'input_ids': [1, 2, 3, 4]}\n"
        "class AutoTokenizer:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path): return _Tok()\n"
        "class AutoProcessor:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path): raise RuntimeError('no proc')\n",
        encoding="utf-8",
    )
    (stub / "custom_tpl.py").write_text(
        "def resolve(tok): return '{% generation %}{{ messages }}{% endgeneration %}'\n",
        encoding="utf-8",
    )
    filtered = tmp_path / "filtered"
    note = tmp_path / "note.json"
    good_spec = {
        **base_spec,
        "assistant_only_loss": True,
        "chat_template_resolvers": ["custom_tpl:resolve"],
    }
    res = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(good_spec), str(data_dir), str(filtered), str(note), str(model_dir)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"},
    )
    assert res.returncode == 0, res.stderr

    for bad in ("custom_tpl:resolve", ["os;system"], [""], ["no_colon"], ["a.b:"], [123], {"k": "v"}):
        bad_spec = {**base_spec, "assistant_only_loss": True, "chat_template_resolvers": bad}
        res_bad = subprocess.run(
            [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(bad_spec), str(data_dir), str(tmp_path / "f2"), str(tmp_path / "n2"), str(model_dir)],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"},
        )
        assert res_bad.returncode != 0

    # Untrusted recipe.json cannot inject chat_template_resolvers into TrlSftAdapter.prepare()
    from multivac_rsi_trainers_builtin.trl import TrlSftAdapter

    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    model_ref2 = artifacts.add_path(model_dir, "model2")
    data_ref2 = artifacts.add_path(data_dir, "data2")
    adapter = TrlSftAdapter(lease=lease, version="1.17.1", max_dropped_fraction=0.0)
    with pytest.raises(TrainingInputError, match="chat_template_resolvers"):
        adapter.prepare(
            model=model_ref2,
            data=data_ref2,
            recipe={"max_length": 4096, "chat_template_resolvers": ["evil:fn"]},
            artifacts=artifacts,
        )


def test_optional_sequence_length_hook_on_adapter(tmp_path):
    class HookAdapter:
        def capabilities(self):
            return TrainingCapabilities(name="hook", algorithms=frozenset({"sft"}))

        def sequence_length_from_recipe(self, recipe):
            return recipe.get("cutoff_len")

        def prepare(self, *, model, data, recipe, artifacts):
            lease = LeaseSpec(role=Role.TRAIN, image="img@sha256:" + "a" * 64, gpu=1, cpu=4, mem_gb=32, timeout_s=600)
            return TrainingPlan("hook", "sft", {"model": model, "data": data}, ("python3", "-c", "pass"), lease)

        def train(self, plan, *, service, artifacts, parent=None):
            raise NotImplementedError

    adapter = HookAdapter()
    bound = {"floor": 4096, "prompt_headroom_tokens": 1024, "output_cap_tokens": 3072, "output_cap_from": "test"}
    assert check_training_sequence_length({"cutoff_len": 4096}, bound=bound, adapter=adapter) == 4096
    with pytest.raises(TrainingInputError, match="below the 4096"):
        check_training_sequence_length({"cutoff_len": 2048}, bound=bound, adapter=adapter)

    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    model_ref = artifacts.add_path(model_dir, "model")
    data_ref = artifacts.add_path(data_dir, "data")
    policy = TrainingRecipePolicy(base_recipe={"cutoff_len": 4096}, mutable_fields=("/cutoff_len",))
    with pytest.raises(TrainingInputError, match="below the 4096"):
        prepare_training_request(
            adapter,
            policy=policy,
            changes={"/cutoff_len": 1024},
            model=model_ref,
            data=data_ref,
            artifacts=artifacts,
            sequence_bound=bound,
        )
    plan = prepare_training_request(
        adapter,
        policy=policy,
        changes={"/cutoff_len": 8192},
        model=model_ref,
        data=data_ref,
        artifacts=artifacts,
        sequence_bound=bound,
    )
    assert plan.adapter == "hook"
