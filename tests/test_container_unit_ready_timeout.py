"""Tests for generic container_unit.ready_timeout_s precedence, receipts, and preflight_notes() surfacing."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "plugins/multivac-rsi-evals-harness-support/src") not in sys.path:
    sys.path.insert(0, str(ROOT / "plugins/multivac-rsi-evals-harness-support/src"))

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.run_config import RunConfig, main as run_config_main
from multivac_rsi_evals_harness_support import unit_pool
from test_launch_example import launcher
from test_run_config import setup_config


def _load_pkg_module(package_name: str, module_name: str):
    plugin_pkg = {
        "osworld_harness": "multivac_rsi_evals_osworld",
        "wildclawbench_openclaw": "multivac_rsi_evals_wildclaw",
    }[package_name]
    return importlib.import_module(f"{plugin_pkg}.{module_name}")


def _osworld_driver():
    return {
        "kind": "openai_compatible",
        "base_url": "http://t.invalid/v1",
        "model": "osworld-target",
        "timeout_s": 60,
    }


def _osworld_transport():
    return {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits"}


def _wildclaw_driver():
    return {
        "kind": "openai_compatible",
        "base_url": "http://t.invalid/v1",
        "model": "wildclaw-target",
        "timeout_s": 60,
    }


def _wildclaw_transport():
    return {
        "kind": "budgeted_proxy",
        "bounds_plugin": "declared-api-limits",
        "listen_host": "0.0.0.0",
        "advertise_host": "host.docker.internal",
        "port": 0,
    }


# ---------------------------------------------------------------------------
# (a) & (b): unit_pool 4-tier precedence, fail-closed validation, metadata
# ---------------------------------------------------------------------------

def test_resolve_ready_timeout_four_tier_precedence():
    # Tier 1: container_unit overrides container_compute.options, defaults, and unit_pool.default
    assert unit_pool.resolve_ready_timeout(
        {"backend": "fake", "options": {"ready_timeout_s": 7200}},
        {"image": "registry.secret/unit@sha256:" + "a" * 64, "ready_timeout_s": 21600},
        defaults={"ready_timeout_s": 4800},
    ) == (21600, "container_unit")

    # Tier 2: container_compute.options overrides defaults and unit_pool.default
    assert unit_pool.resolve_ready_timeout(
        {"backend": "fake", "options": {"ready_timeout_s": 7200}},
        {"image": "registry.secret/unit@sha256:" + "a" * 64},
        defaults={"ready_timeout_s": 3600},
    ) == (7200, "container_compute.options")

    # Tier 3: defaults overrides unit_pool.default
    assert unit_pool.resolve_ready_timeout(
        {"backend": "fake", "options": {}},
        {"image": "registry.secret/unit@sha256:" + "a" * 64},
        defaults={"ready_timeout_s": 5400},
    ) == (5400, "defaults")

    # Tier 4: unit_pool.default fallback
    assert unit_pool.resolve_ready_timeout(
        {"backend": "fake", "options": {}},
        {"image": "registry.secret/unit@sha256:" + "a" * 64},
        defaults=None,
    ) == (unit_pool.DEFAULT_UNIT_CONFIG["ready_timeout_s"], "unit_pool.default")


@pytest.mark.parametrize("bad_value", [None, True, False, 0, -1, -0.5, "7200", float("nan"), float("inf")])
def test_resolve_ready_timeout_and_device_config_fail_closed_on_invalid(bad_value):
    with pytest.raises(ValueError, match="ready_timeout_s"):
        unit_pool.resolve_ready_timeout(
            {"backend": "fake", "options": {"ready_timeout_s": 7200}},
            {"image": "u", "ready_timeout_s": bad_value},
        )
    with pytest.raises(ValueError, match="ready_timeout_s"):
        unit_pool.resolve_ready_timeout(
            {"backend": "fake", "options": {"ready_timeout_s": bad_value}},
            {"image": "u"},
        )
    with pytest.raises(ValueError, match="ready_timeout_s"):
        unit_pool.container_device_config(
            {"backend": "fake", "options": {"ready_timeout_s": 7200}},
            {"image": "u", "ready_timeout_s": bad_value},
        )
    with pytest.raises(ValueError, match="ready_timeout_s"):
        unit_pool.container_device_config(
            {"backend": "fake", "options": {"ready_timeout_s": bad_value}},
            {"image": "u"},
        )


def test_container_device_config_preserves_signature_and_keys():
    compute, merged = unit_pool.container_device_config(
        {"backend": "fake", "options": {"ready_timeout_s": 7200}},
        {"image": "registry.secret/unit@sha256:" + "a" * 64, "cpu": 8, "mem_gb": 16, "wall_s": 75600},
        defaults={"cpu": 4, "mem_gb": 16, "wall_s": 12 * 3600, "ready_timeout_s": 3600, "max_leases": 64},
    )
    assert compute == {"backend": "fake", "options": {"ready_timeout_s": 7200}}
    assert set(merged) == unit_pool.CONTAINER_UNIT_KEYS
    assert merged["ready_timeout_s"] == 7200


def test_container_unit_metadata_is_secret_free():
    unit = {
        "image": "registry.secret.internal/ns/unit@sha256:" + "a" * 64,
        "cpu": 8,
        "mem_gb": 16,
        "wall_s": 75600,
        "ready_timeout_s": 7200,
        "max_leases": 64,
    }
    meta = unit_pool.container_unit_metadata(unit, ready_timeout_source="container_compute.options")
    assert meta == {
        "ready_timeout_s": 7200,
        "ready_timeout_source": "container_compute.options",
        "wall_s": 75600,
        "cpu": 8,
        "mem_gb": 16,
        "max_leases": 64,
    }
    assert "image" not in meta
    assert "registry.secret.internal" not in json.dumps(meta)


# ---------------------------------------------------------------------------
# (c): All 6 OSWorld & WildClaw adapters: precedence, preflight_notes, receipts
# ---------------------------------------------------------------------------

def _build_plugin(kind: str, tmp_path: Path, *, compute_ready: int | None, unit_ready: int | None):
    container_options = {"devices": ["container", "kvm"], "privileged": True}
    if compute_ready is not None:
        container_options["ready_timeout_s"] = compute_ready
    container_unit = {
        "image": "registry.example/unit@sha256:" + "d" * 64,
        "cpu": 8,
        "mem_gb": 16,
        "wall_s": 75600,
    }
    if unit_ready is not None:
        container_unit["ready_timeout_s"] = unit_ready

    if kind == "osworld_harness":
        mod = _load_pkg_module("osworld_harness", "evaluation")
        return mod.OsWorldHarnessEvaluation(
            source="osworld",
            split="domains_n3_v1",
            driver=_osworld_driver(),
            driver_transport=_osworld_transport(),
            vm_image="registry.example/vm@sha256:" + "b" * 64,
            env_image="registry.example/env@sha256:" + "c" * 64,
            path_to_vm=str(tmp_path / "Ubuntu.qcow2"),
            container_compute={"backend": "fake-container", "options": container_options},
            container_unit=container_unit,
            package_root=ROOT / "examples/task_packages/osworld_harness",
        )
    if kind == "osworld_weights":
        mod = _load_pkg_module("osworld_harness", "weights_evaluation")
        return mod.OsWorldWeightsEvaluation(
            source="osworld",
            split="practice_n1_v1",
            harness_source="target_harness",
            base_model="/models/base",
            task_profiles=("practice_n1_v1", "domains_n3_v1"),
            driver=_osworld_driver(),
            driver_transport=_osworld_transport(),
            serve={"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 4096},
            vm_image="registry.example/vm@sha256:" + "b" * 64,
            env_image="registry.example/env@sha256:" + "c" * 64,
            path_to_vm=str(tmp_path / "Ubuntu.qcow2"),
            container_compute={"backend": "fake-container", "options": container_options},
            container_unit=container_unit,
            package_root=ROOT / "examples/task_packages/osworld_harness",
        )
    if kind == "osworld_outer":
        mod = _load_pkg_module("osworld_harness", "outer_harness_evaluation")
        return mod.OsWorldOuterHarnessEvaluation(
            source="osworld",
            inner_seed_source="seed",
            split="domains_n3_v1",
            driver=_osworld_driver(),
            driver_transport=_wildclaw_transport(),
            outer_driver=_osworld_driver(),
            outer_driver_transport=_wildclaw_transport(),
            outer_worker_image="registry.example/worker@sha256:" + "1" * 64,
            runtime_source_root=ROOT,
            vm_image="registry.example/vm@sha256:" + "b" * 64,
            env_image="registry.example/env@sha256:" + "c" * 64,
            path_to_vm=str(tmp_path / "Ubuntu.qcow2"),
            container_compute={"backend": "fake-container", "options": container_options},
            container_unit=container_unit,
            package_root=ROOT / "examples/task_packages/osworld_harness",
        )
    if kind == "wildclaw_harness":
        mod = _load_pkg_module("wildclawbench_openclaw", "evaluation")
        return mod.WildClawBenchEvaluation(
            source="wildclawbench",
            task_profile="domains_n2_v1",
            split="domains_n2_v1",
            image="registry.example/wcw@sha256:" + "3" * 64,
            proxy_advertise_host="host.docker.internal",
            driver=_wildclaw_driver(),
            driver_transport=_wildclaw_transport(),
            container_compute={"backend": "fake-container", "options": {"ready_timeout_s": compute_ready} if compute_ready is not None else {}},
            container_unit=container_unit,
            package_root=ROOT / "examples/task_packages/wildclawbench_openclaw",
        )
    if kind == "wildclaw_weights":
        mod = _load_pkg_module("wildclawbench_openclaw", "weights_evaluation")
        return mod.WildClawBenchWeightsEvaluation(
            source="wildclawbench",
            harness_source="target_harness",
            base_model="/models/base",
            split="domains_n2_v1",
            task_profiles=("domains_n2_v1", "all_tasks_v1"),
            image="registry.example/wcw@sha256:" + "3" * 64,
            proxy_advertise_host="host.docker.internal",
            serve={"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 32768},
            driver=_wildclaw_driver(),
            driver_transport=_wildclaw_transport(),
            container_compute={"backend": "fake-container", "options": {"ready_timeout_s": compute_ready} if compute_ready is not None else {}},
            container_unit=container_unit,
            package_root=ROOT / "examples/task_packages/wildclawbench_openclaw",
        )
    if kind == "wildclaw_outer":
        mod = _load_pkg_module("wildclawbench_openclaw", "outer_harness_evaluation")
        return mod.WildClawBenchOuterHarnessEvaluation(
            source="wildclawbench",
            inner_seed_source="inner_seed",
            task_paths=["tasks/06_Safety_Alignment/task.md"],
            split="domains_n2_v1",
            image="registry.example/wcw@sha256:" + "3" * 64,
            proxy_advertise_host="host.docker.internal",
            driver=_wildclaw_driver(),
            driver_transport=_wildclaw_transport(),
            container_compute={"backend": "fake-container", "options": {"ready_timeout_s": compute_ready} if compute_ready is not None else {}},
            container_unit=container_unit,
            outer_driver=_wildclaw_driver(),
            outer_driver_transport=_wildclaw_transport(),
            outer_worker_image="registry.example/worker@sha256:" + "1" * 64,
            runtime_source_root=ROOT,
            package_root=ROOT / "examples/task_packages/wildclawbench_openclaw",
        )
    raise AssertionError(kind)


ALL_ADAPTER_KINDS = (
    "osworld_harness",
    "osworld_weights",
    "osworld_outer",
    "wildclaw_harness",
    "wildclaw_weights",
    "wildclaw_outer",
)


@pytest.mark.parametrize("kind", ALL_ADAPTER_KINDS)
def test_all_six_adapters_ready_timeout_precedence_and_preflight_notes(tmp_path, kind):
    # Case 1: container_compute.options.ready_timeout_s = 7200 and container_unit omits ready_timeout_s
    plugin_opt = _build_plugin(kind, tmp_path, compute_ready=7200, unit_ready=None)
    assert plugin_opt.container_unit["ready_timeout_s"] == 7200
    notes_opt = plugin_opt.preflight_notes()
    assert notes_opt == {
        "container_unit": {
            "ready_timeout_s": 7200,
            "ready_timeout_source": "container_compute.options",
            "wall_s": 75600,
            "cpu": 8,
            "mem_gb": 16,
            "max_leases": 64,
        }
    }

    # Case 2: container_unit.ready_timeout_s = 21600 overrides container_compute.options = 7200
    plugin_unit = _build_plugin(kind, tmp_path, compute_ready=7200, unit_ready=21600)
    assert plugin_unit.container_unit["ready_timeout_s"] == 21600
    notes_unit = plugin_unit.preflight_notes()
    assert notes_unit == {
        "container_unit": {
            "ready_timeout_s": 21600,
            "ready_timeout_source": "container_unit",
            "wall_s": 75600,
            "cpu": 8,
            "mem_gb": 16,
            "max_leases": 64,
        }
    }


def _fake_bind_context(tmp_path: Path):
    host = SimpleNamespace(
        run_dir=tmp_path / "run",
        training_action=lambda: None,
    )
    host.run_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(host=host)


@pytest.mark.parametrize("kind", ALL_ADAPTER_KINDS)
@pytest.mark.parametrize(
    ("compute_ready", "unit_ready", "expected_timeout", "expected_source"),
    [
        (7200, None, 7200, "container_compute.options"),
        (7200, 21600, 21600, "container_unit"),
    ],
)
def test_all_six_adapters_emit_container_unit_in_real_receipt_metadata(
    tmp_path, monkeypatch, kind, compute_ready, unit_ready, expected_timeout, expected_source,
):
    plugin = _build_plugin(kind, tmp_path, compute_ready=compute_ready, unit_ready=unit_ready)
    monkeypatch.setattr(unit_pool, "bind_container_host", lambda *a, **k: object())

    source = tmp_path / "source"
    source.mkdir(parents=True, exist_ok=True)
    (source / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    (source / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (source / "AGENTS.md").write_text("target harness\n", encoding="utf-8")
    candidate = tmp_path / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    (candidate / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    (candidate / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    plugin.source_root = source
    plugin.fingerprint = "unit-fp@sha256:" + "e" * 64
    if hasattr(plugin, "inner_seed"):
        plugin.inner_seed = source
    if hasattr(plugin, "harness_path"):
        plugin.harness_path = source
    if hasattr(plugin, "base_model"):
        plugin.base_model = source
    if hasattr(plugin, "harness_sha256"):
        plugin.harness_sha256 = "f" * 64
    if hasattr(plugin, "input_manifest"):
        plugin.input_manifest = {"files": [], "sha256": "a" * 64}
    if hasattr(plugin, "task_profile") and getattr(plugin, "task_profile", None) is None:
        plugin.task_profile = {
            "id": plugin.split,
            "selection": (),
            "coverage": {"task_count": 0, "category_counts": {}},
            "upstream_git_commit": "unit-pin",
            "sha256": "a" * 64,
        }
    if hasattr(plugin, "tasks") and not getattr(plugin, "tasks", ()):
        plugin.tasks = ()
    if hasattr(plugin, "task_sets"):
        split = getattr(plugin, "split")
        plugin.task_sets.tasks[split] = ()
        plugin.task_sets.manifests[split] = {"files": [], "sha256": "b" * 64}

    runner_mod = _load_pkg_module(
        "osworld_harness" if kind.startswith("osworld") else "wildclawbench_openclaw",
        "runner",
    )
    fake_res = (
        runner_mod.TaskResult("cat", "t1", 1.0, True, 1, 0.1, None)
        if kind.startswith("osworld")
        else runner_mod.TaskResult("t1", 1.0, True, 0, False, None, 0.1)
    )
    if kind == "wildclaw_outer":
        outer_mod = sys.modules[type(plugin).__module__]
        monkeypatch.setattr(
            outer_mod,
            "WildClawBenchOuterHarnessScorer",
            lambda *a, **k: type(
                "FakeOuterScorer",
                (),
                {
                    "candidate_digest": lambda self, p: "cand-sha",
                    "__call__": lambda self, *a, **k: outer_mod.OuterHarnessScore(
                        (fake_res,),
                        {"status": "ok", "turn_status": "ok", "generated_harness": {"files": [], "size_bytes": 0}},
                    ),
                },
            )(),
        )

    registry = AdapterRegistry()
    context = _fake_bind_context(tmp_path)
    plugin.bind(context, registry, tmp_path / "workspace")

    adapter_name = getattr(sys.modules[type(plugin).__module__], "ADAPTER")
    candidate_kind = getattr(sys.modules[type(plugin).__module__], "CANDIDATE_KIND")
    adapter = registry.create("evaluation", adapter_name, target={
        "adapter": adapter_name,
        "candidate_kind": candidate_kind,
        "split": plugin.split,
        "evaluator_runtime": {"fingerprint": plugin.fingerprint},
        "metrics": [{"id": "overall_score"}],
    })

    if kind == "osworld_outer":
        outer_mod = sys.modules[type(plugin).__module__]
        monkeypatch.setattr(
            adapter,
            "scorer",
            type(
                "FakeOuterScorer",
                (),
                {
                    "candidate_digest": lambda self, p: "cand-sha",
                    "__call__": lambda self, *a, **k: outer_mod.OuterHarnessScore(
                        (fake_res,),
                        {"status": "ok", "turn_status": "ok", "generated_harness": {"files": [], "size_bytes": 0}},
                    ),
                },
            )(),
        )
    elif kind == "osworld_weights":
        monkeypatch.setattr(
            adapter,
            "scorer",
            type(
                "FakeOsWorldWeightsScorer",
                (),
                {
                    "candidate_digest": lambda self, p: "cand-sha",
                    "facts_for": lambda self, run_dir, name: {},
                    "__call__": lambda self, *a, **k: [fake_res],
                },
            )(),
        )
    elif kind == "wildclaw_weights":
        monkeypatch.setattr(
            adapter,
            "scorer",
            type(
                "FakeWildClawWeightsScorer",
                (),
                {
                    "candidate_digest": lambda self, p: "cand-sha",
                    "__call__": lambda self, *a, **k: ([fake_res], None, {"form": "adapter", "adapter_rank": 8, "served_model": "m", "gpu": 1}),
                },
            )(),
        )
    elif kind != "wildclaw_outer":
        monkeypatch.setattr(
            adapter,
            "scorer",
            type(
                "FakeHarnessScorer",
                (),
                {
                    "candidate_digest": lambda self, p: "cand-sha",
                    "last_serving": {},
                    "__call__": lambda self, *a, **k: [fake_res],
                },
            )(),
        )

    run_dir = tmp_path / "eval_ref"
    receipt = adapter.score(
        candidate,
        {
            "split": plugin.split,
            "execution_context": {"purpose": "reference", "candidate_sha256": "cand-sha"},
        },
        run_dir=run_dir,
    )
    expected_meta = {
        "ready_timeout_s": expected_timeout,
        "ready_timeout_source": expected_source,
        "wall_s": 75600,
        "cpu": 8,
        "mem_gb": 16,
        "max_leases": 64,
    }
    assert receipt.metadata["container_unit"] == expected_meta
    disk_receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    assert disk_receipt["metadata"]["container_unit"] == expected_meta


# ---------------------------------------------------------------------------
# (d): Generic RunConfig.check_plugins & launch_example.py --check-only surfacing
# ---------------------------------------------------------------------------

def _write_notes_plugin_package(pkg_dir: Path, *, notes_body: str, candidate_kind: str = "agent_harness"):
    adapters_dir = pkg_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    (adapters_dir / "__init__.py").write_text("", encoding="utf-8")
    (adapters_dir / "notes_eval.py").write_text(
        f"""from __future__ import annotations
from multivac_rsi.evaluation_backend import EvaluationCapabilities

class NotesEvaluation:
    def __init__(self, *, ready_timeout_s=None, compute_ready_timeout_s=None):
        self.ready_timeout_s = ready_timeout_s
        self.compute_ready_timeout_s = compute_ready_timeout_s

    def evaluation_capabilities(self):
        return EvaluationCapabilities(
            name="notes_eval",
            modalities=frozenset({{"agent"}}),
            candidate_kinds=frozenset({{{candidate_kind!r}}}),
        )

    def evaluation_fields(self):
        return {{"adapter": "notes_eval", "candidate_kind": {candidate_kind!r}}}

    def preflight_notes(self):
        {notes_body}

    def prepare(self, context):
        return {{"adapter": "notes_eval", "candidate_kind": {candidate_kind!r}}}

    def bind(self, context, registry, workspace):
        return None
""",
        encoding="utf-8",
    )


def _configure_package_with_notes(tmp_path: Path, *, notes_body: str, eval_options: dict | None = None):
    cfg_path, raw = setup_config(tmp_path)
    pkg_dir = tmp_path / raw["package"]
    _write_notes_plugin_package(pkg_dir, notes_body=notes_body)
    raw["task_setup"] = {
        "plugin": "configured",
        "options": {
            "evaluation": {
                "plugin": "notes_eval = package:adapters/notes_eval.py:NotesEvaluation",
                "options": dict(eval_options or {}),
            }
        },
    }
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    return cfg_path, raw


def test_single_layer_check_plugins_and_main_surface_evaluation_notes(tmp_path, capsys):
    notes_body = (
        'return {"container_unit": {"ready_timeout_s": 7200, '
        '"ready_timeout_source": "container_compute.options"}}'
    )
    cfg_path, _ = _configure_package_with_notes(tmp_path, notes_body=notes_body)
    cfg = RunConfig.load(cfg_path)
    findings = {}
    cfg.check_plugins(findings)
    assert findings["evaluation_notes"] == {
        "container_unit": {
            "ready_timeout_s": 7200,
            "ready_timeout_source": "container_compute.options",
        }
    }

    rc = run_config_main(["--check-plugins", str(cfg_path)])
    assert rc == 0
    captured = capsys.readouterr().out
    module = launcher()
    notes = module.check_notes(captured)
    assert notes["evaluation_notes"] == findings["evaluation_notes"]


def test_two_layer_check_plugins_propagates_lower_evaluation_notes(tmp_path, capsys):
    lower_dir = tmp_path / "lower"
    lower_dir.mkdir()
    notes_body = (
        'val = self.ready_timeout_s if self.ready_timeout_s is not None else self.compute_ready_timeout_s\n'
        '        src = "container_unit" if self.ready_timeout_s is not None else "container_compute.options"\n'
        '        return {"container_unit": {"ready_timeout_s": val, "ready_timeout_source": src}}'
    )
    lower_cfg_path, _ = _configure_package_with_notes(
        lower_dir,
        notes_body=notes_body,
        eval_options={"compute_ready_timeout_s": 7200},
    )

    upper_dir = tmp_path / "upper"
    upper_dir.mkdir()
    upper_cfg_path, upper_raw = setup_config(upper_dir)
    upper_raw["task_setup"] = {
        "plugin": "configured",
        "options": {
            "evaluation": {
                "plugin": "layer",
                "options": {
                    "base_config": str(lower_cfg_path),
                    "layers": [{}],
                },
            }
        },
    }
    upper_cfg_path.write_text(json.dumps(upper_raw), encoding="utf-8")

    # Unpatched lower -> 7200 / container_compute.options
    findings = {}
    RunConfig.load(upper_cfg_path).check_plugins(findings)
    assert findings["layers"]["lower"]["checked"] == "check_plugins"
    assert findings["layers"]["lower"]["evaluation_notes"] == {
        "container_unit": {
            "ready_timeout_s": 7200,
            "ready_timeout_source": "container_compute.options",
        }
    }

    # Patched lower -> 21600 / container_unit
    upper_raw["task_setup"]["options"]["evaluation"]["options"]["base_patch"] = [
        {"task_setup": {"options": {"evaluation": {"options": {"ready_timeout_s": 21600}}}}}
    ]
    upper_cfg_path.write_text(json.dumps(upper_raw), encoding="utf-8")
    assert run_config_main(["--check-plugins", str(upper_cfg_path)]) == 0
    captured = capsys.readouterr().out
    module = launcher()
    notes = module.check_notes(captured)
    assert notes["layers"]["lower"]["evaluation_notes"] == {
        "container_unit": {
            "ready_timeout_s": 21600,
            "ready_timeout_source": "container_unit",
        }
    }


@pytest.mark.parametrize("bad_return", ['["bad"]', '"bad"', "42"])
def test_check_plugins_fail_closed_on_non_mapping_preflight_notes(tmp_path, bad_return):
    cfg_path, _ = _configure_package_with_notes(tmp_path, notes_body=f"return {bad_return}")
    cfg = RunConfig.load(cfg_path)
    with pytest.raises(TypeError, match="preflight_notes"):
        cfg.check_plugins({})
    with pytest.raises(TypeError, match="preflight_notes"):
        cfg.check_plugins()
