"""P1-B Guardrail #2 & #4: deployment hook registry, site profile duality, and third-party scheduler proof."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, check_unit_outlives_session
from multivac_rsi.compute.deployment_hooks import (
    ENTRY_POINT_GROUP,
    deployment_hook_for,
    deployment_hooks,
    deployment_medium_aliases,
    deployment_site_fields,
)
from multivac_rsi.placement import apply_placement, lower_patch
from multivac_rsi.plan_compile import normalize_medium
from multivac_rsi.run_config import pty_device_refusal
from multivac_rsi.site_profile import SITE_SCHEMA, backend_site_options, load_site

ROOT = Path(__file__).resolve().parents[1]


class _Entry:
    def __init__(self, name: str, value):
        self.name = name
        self.value = value

    def load(self):
        return self.value


def _core_site_payload(**extra) -> dict:
    return {
        "schema_version": SITE_SCHEMA,
        "control_host": "10.0.0.1",
        "snapshots_root": "/srv/snapshots",
        "runs_root": "/srv/runs",
        "records_root": "/srv/records",
        "python": "/usr/bin/python3",
        "tmp_root": "/tmp",
        **extra,
    }


def _launch_example_module():
    spec = importlib.util.spec_from_file_location("launch_example_hook_test", ROOT / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_core_only_site_profile_accepts_backends_and_refuses_legacy_keys(tmp_path, monkeypatch):
    """Guardrail #2: without deployment plugins, core accepts SITE_FIELDS+backends and refuses legacy rjob_*."""
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    assert deployment_hooks() == ()
    assert deployment_site_fields() == frozenset()

    path = tmp_path / "core_site.json"
    path.write_text(
        json.dumps(
            _core_site_payload(
                placeholder_max_s=7200,
                placement_timeout_s=900,
                backends={"acme": {"queue": "gpu", "timeout_s": 120}},
            )
        ),
        encoding="utf-8",
    )
    loaded = load_site(path)
    assert backend_site_options("acme", loaded) == {
        "placeholder_max_s": 7200,
        "site_placement_timeout_s": 900,
        "queue": "gpu",
        "timeout_s": 120,
    }

    legacy_path = tmp_path / "legacy_site.json"
    legacy_path.write_text(
        json.dumps(_core_site_payload(rjob_charged_group="legacy_group")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="rjob_charged_group"):
        load_site(legacy_path)

    unknown_path = tmp_path / "unknown_site.json"
    unknown_path.write_text(
        json.dumps(_core_site_payload(unexpected_scheduler_flag=True)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unexpected_scheduler_flag"):
        load_site(unknown_path)


def test_plugin_installed_site_profile_loads_example_and_merges_overrides(tmp_path):
    """Guardrail #2: with runtime-rjob installed, example.json loads and backends.rjob overrides merge."""
    example_site = load_site(ROOT / "examples/sites/example.json")
    merged = backend_site_options("rjob", example_site)
    assert merged["charged_group"] == example_site["rjob_charged_group"]
    assert merged["image"] == example_site["rjob_image"]

    override_path = tmp_path / "site_override.json"
    override_payload = {
        **example_site,
        "placeholder_max_s": 86400,
        "placement_timeout_s": 1800,
        "backends": {
            "rjob": {
                "charged_group": "override_pool",
                "extra_opt": "yes",
            }
        },
    }
    override_path.write_text(json.dumps(override_payload), encoding="utf-8")
    loaded = load_site(override_path)
    merged_override = backend_site_options("rjob", loaded)
    assert merged_override["charged_group"] == "override_pool"
    assert merged_override["extra_opt"] == "yes"
    assert merged_override["image"] == example_site["rjob_image"]
    assert merged_override["placeholder_max_s"] == 86400
    assert merged_override["site_placement_timeout_s"] == 1800


class _AcmeBatchHook:
    name = "acme-batch"
    backend_names = ("acme-batch",)
    site_fields = MappingProxyType({"acme_queue": "queue"})
    optional_site_fields = MappingProxyType({"acme_partition": "partition"})
    medium_aliases = MappingProxyType({"acme": "acme-batch-v1"})

    def site_options(self, site):
        opts = {"queue": site["acme_queue"]}
        if site.get("acme_partition") is not None:
            opts["partition"] = site["acme_partition"]
        return opts

    def bind_site_section(self, section, site):
        opts = section.setdefault("options", {})
        for k, v in backend_site_options("acme-batch", site).items():
            opts.setdefault(k, v)

    def apply_placement(self, config, inherited=None):
        out = json.loads(json.dumps(config))
        effective = {**(inherited or {}), **(out.get("placement") or {})}
        if effective:
            out["placement"] = effective

        def _walk(node):
            if isinstance(node, dict):
                if node.get("backend") == "acme-batch":
                    opts = node.setdefault("options", {})
                    for k, v in effective.items():
                        opts.setdefault(k, v)
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                for item in node:
                    _walk(item)

        _walk({k: v for k, v in out.items() if k != "placement"})
        return out

    def lower_patch(self, placement, lower_raw=None):
        own = (lower_raw or {}).get("placement") or {}
        merged = {**placement, **own}
        return [{"placement": merged}] if merged else []

    def validate_run_options(self, *, harness=None, backend=None, options=None):
        if backend == "acme-batch" and harness == "dsh" and not (options or {}).get("pty_ready"):
            return "acme-batch requires pty_ready for dsh"
        return None

    def unit_lifetime_cap_s(self, compute_options):
        return (compute_options or {}).get("acme_wall_cap_s")


def test_synthetic_third_party_scheduler_hook_end_to_end(tmp_path, monkeypatch):
    """Guardrail #4: synthetic 'acme-batch' hook works across all core modules with zero core edits."""
    hook = _AcmeBatchHook()
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("acme-batch", hook)]},
    )

    # 1. site_profile
    site_path = tmp_path / "acme_site.json"
    site_path.write_text(
        json.dumps(
            _core_site_payload(
                acme_queue="main-q",
                acme_partition="gpu-a100",
                backends={"acme-batch": {"partition": "override-p"}},
            )
        ),
        encoding="utf-8",
    )
    site = load_site(site_path)
    assert backend_site_options("acme-batch", site) == {"queue": "main-q", "partition": "override-p"}

    # 2. placement.apply_placement (claims acme-batch + fills generic placement_timeout_s on others)
    cfg = {
        "placement": {"account": "acct-1", "placement_timeout_s": 420},
        "compute": {"backend": "acme-batch", "options": {}},
        "other": {"backend": "local", "options": {"root": "/tmp/x"}},
    }
    placed = apply_placement(cfg)
    assert placed["compute"]["options"]["account"] == "acct-1"
    assert placed["compute"]["options"]["placement_timeout_s"] == 420
    assert placed["other"]["options"]["placement_timeout_s"] == 420

    # 3. placement.lower_patch
    assert lower_patch({"account": "acct-1"}, {"placement": {"qos": "high"}}) == [
        {"placement": {"account": "acct-1", "qos": "high"}}
    ]

    # 4. agent_process.check_unit_outlives_session
    spec = AgentProcessSpec(
        harness="dsh",
        driver=AgentDriverSpec(kind="openai_compatible", base_url="http://127.0.0.1:1/v1", model="m"),
        timeout_s=1000,
        session_grace_s=100,
    )
    with pytest.raises(ValueError, match="exceeds the unit's placeholder cap"):
        check_unit_outlives_session(spec, {"acme_wall_cap_s": 500}, backend="acme-batch")
    check_unit_outlives_session(spec, {"acme_wall_cap_s": 2000}, backend="acme-batch")

    # 5. run_config.pty_device_refusal
    assert pty_device_refusal("dsh", "acme-batch", {}) == "acme-batch requires pty_ready for dsh"
    assert pty_device_refusal("dsh", "acme-batch", {"pty_ready": True}) is None

    # 6. plan_compile.normalize_medium
    assert normalize_medium("acme") == "acme-batch-v1"

    # 7. launch_example._walk_compute
    launch_example = _launch_example_module()
    section = {"compute": {"backend": "acme-batch", "options": {"account": "acct-1"}}}
    launch_example._walk_compute(section, site)
    assert section["compute"]["options"] == {
        "account": "acct-1",
        "queue": "main-q",
        "partition": "override-p",
    }


def test_deployment_hooks_fail_closed_and_never_cache_stale_entries(monkeypatch):
    """Guardrail #4: invalid/empty/duplicate/colliding hooks fail closed, and updates apply live."""

    class _ValidHook:
        def __init__(self, name, backend_names, *, site_fields=None, medium_aliases=None):
            self.name = name
            self.backend_names = backend_names
            if site_fields is not None:
                self.site_fields = site_fields
            if medium_aliases is not None:
                self.medium_aliases = medium_aliases

    # Empty EP name
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("   ", _ValidHook("a", ("a",)))]},
    )
    with pytest.raises(ValueError, match="no name"):
        deployment_hooks()

    # Empty hook.name
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("ep", _ValidHook(" ", ("a",)))]},
    )
    with pytest.raises(ValueError, match="hook.name must be a non-empty string"):
        deployment_hooks()

    # Duplicate EP name
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("dup", _ValidHook("a", ("a",))), _Entry("dup", _ValidHook("b", ("b",)))]},
    )
    with pytest.raises(ValueError, match="twice"):
        deployment_hooks()

    # Duplicate hook.name across distinct EP names
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("ep1", _ValidHook("same", ("a",))), _Entry("ep2", _ValidHook("same", ("b",)))]},
    )
    with pytest.raises(ValueError, match="hook name 'same' twice"):
        deployment_hooks()

    # Colliding backend_names within one hook and across hooks
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("ep1", _ValidHook("h1", ("dup-b", "dup-b")))]},
    )
    with pytest.raises(ValueError, match="lists backend 'dup-b' twice"):
        deployment_hooks()

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            ENTRY_POINT_GROUP: [
                _Entry("ep1", _ValidHook("h1", ("shared-b",))),
                _Entry("ep2", _ValidHook("h2", ("shared-b",))),
            ]
        },
    )
    with pytest.raises(ValueError, match="registers backend 'shared-b' in both 'h1' and 'h2'"):
        deployment_hooks()

    # Non-hook / malformed EP objects
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("bad", object())]},
    )
    with pytest.raises(ValueError, match="BackendDeploymentHook"):
        deployment_hooks()

    bad_fields = _ValidHook("h1", ("b1",), site_fields="not-a-mapping")
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("bad", bad_fields)]},
    )
    with pytest.raises(ValueError, match="hook.site_fields must be a mapping"):
        deployment_hooks()

    # No stale cache across dynamic EP swaps
    h_one = _ValidHook("one", ("b-one",), site_fields={"one_field": "x"}, medium_aliases={"m1": "b-one"})
    h_two = _ValidHook("two", ("b-two",), site_fields={"two_field": "y"}, medium_aliases={"m2": "b-two"})

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("one", h_one)]},
    )
    assert deployment_hook_for("b-one") is h_one
    assert deployment_hook_for("b-two") is None
    assert deployment_site_fields() == frozenset({"one_field"})
    assert deployment_medium_aliases() == {"m1": "b-one"}

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: [_Entry("two", h_two)]},
    )
    assert deployment_hook_for("b-one") is None
    assert deployment_hook_for("b-two") is h_two
    assert deployment_site_fields() == frozenset({"two_field"})
    assert deployment_medium_aliases() == {"m2": "b-two"}

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    assert deployment_hooks() == ()
def test_multi_hook_coexistence_routes_apply_placement_and_lower_patch(monkeypatch):
    """Installing rjob and another scheduler hook simultaneously routes placement by backend."""
    from multivac_rsi_runtime_rjob.deployment import RJOB_DEPLOYMENT_HOOK

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {
            ENTRY_POINT_GROUP: [
                _Entry("rjob", RJOB_DEPLOYMENT_HOOK),
                _Entry("acme-batch", _AcmeBatchHook()),
            ]
        },
    )

    placed_acme = apply_placement(
        {"compute": {"backend": "acme-batch", "options": {}}, "placement": {"acme_queue": "h100"}}
    )
    assert placed_acme["compute"]["options"]["acme_queue"] == "h100"

    placed_docker = apply_placement(
        {"compute": {"backend": "docker", "options": {}}, "placement": {"placement_timeout_s": 900}}
    )
    assert placed_docker["compute"]["options"]["placement_timeout_s"] == 900

    assert lower_patch({"acme_queue": "h100"}, {"compute": {"backend": "acme-batch"}}) == [
        {"placement": {"acme_queue": "h100"}}
    ]
    assert lower_patch({"placement_timeout_s": 900}, {"compute": {"backend": "docker"}}) == [
        {"placement": {"placement_timeout_s": 900}}
    ]

    placed_rjob = apply_placement(
        {"compute": {"backend": "rjob", "options": {}}, "placement": {"charged_group": "pool-a"}}
    )
    assert placed_rjob["compute"]["options"]["charged_group"] == "pool-a"
    assert lower_patch({"charged_group": "pool-a"}, {"compute": {"backend": "rjob"}}) == [
        {"placement": {"charged_group": "pool-a"}}
    ]
