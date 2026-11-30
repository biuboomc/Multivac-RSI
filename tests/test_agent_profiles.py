"""Tests for declarative agent.profile presets and foreign-env auto-scrub."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_run_config import setup_config

ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = ROOT / "examples" / "agent_profiles"
RUN_CONFIGS_DIR = ROOT / "examples" / "run_configs"

EXPECTED_PROFILE_FILES = (
    "deepseek_dsh.json",
    "gpt_codex.json",
    "claude_code.json",
    "gemini_opencode.json",
    "deepseek_pi.json",
)


def _compute_worker_base(tmp_path: Path, *, harness: str = "dsh", env: dict | None = None,
                         image: str = "registry.example.test/agent@sha256:" + "a" * 64) -> tuple[Path, dict]:
    path, raw = setup_config(tmp_path)
    raw["compute"] = {"backend": "docker", "options": {"workspace_root": "{run_dir}"}}
    raw["agent"] = {
        "transport": "compute_worker",
        "harness": harness,
        "python": "python3",
        "timeout_s": 7200,
        "session_id": "test-agent",
        "evidence": {"native_trace": "optional", "native_checkpoint": "optional", "max_bytes": 67108864},
        "driver": {
            "kind": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "model": "deepseek-v4.1-flash",
            "api_key_env": "RSI_DRIVER_KEY",
            "timeout_s": 7200,
            "api_protocol": "chat_completions",
            "output_limit_parameter": "max_tokens",
        },
        "env": dict(env or {
            "NO_PROXY": "localhost,127.0.0.1",
            "RSI_MAX_TOKENS": "65536",
            "DSH_PERMISSION_MODE": "danger-full-access",
            "RSI_DSH_FILE_TOOLS": "shell",
            "RSI_DSH_ESCALATION_FIELDS": "disabled",
            "RSI_DSH_CONTEXT_WINDOW": "262144",
        }),
        "worker": {
            "image": image,
            "resources": {"cpu": 2, "mem_gb": 8, "disk_gb": 20},
            "workdir": "/workspace",
            "tool_gate_transport": "unix_relay",
            "gate": {"listen": "tcp://0.0.0.0:0", "advertise_host": "control.example.test"},
        },
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path, raw


def test_builtin_agent_profiles_are_engine_only_and_fail_closed():
    from multivac_rsi.agent_profiles import BUILTIN_AGENT_PROFILES, AgentProfile

    assert set(BUILTIN_AGENT_PROFILES) == {"dsh", "codex", "claude-code", "opencode", "pi"}

    for name, profile in BUILTIN_AGENT_PROFILES.items():
        assert isinstance(profile, AgentProfile)
        assert profile.name == name
        assert profile.harness == name
        assert profile.worker.get("image") == "{site:agent_runner_image}"
        assert "model" not in profile.driver
        assert "base_url" not in profile.driver
        serialized = json.dumps({
            "harness": profile.harness,
            "driver": dict(profile.driver),
            "env": dict(profile.env),
            "evidence": dict(profile.evidence),
            "worker": dict(profile.worker),
            "description": profile.description,
        })
        for forbidden in ("http://", "https://", "rjob", "rlaunch", "charged_group", "ssh_namespace"):
            assert forbidden not in serialized, (name, forbidden)

    assert BUILTIN_AGENT_PROFILES["dsh"].env == {
        "DSH_PERMISSION_MODE": "danger-full-access",
        "RSI_DSH_FILE_TOOLS": "shell",
        "RSI_DSH_ESCALATION_FIELDS": "disabled",
        "RSI_DSH_CONTEXT_WINDOW": "262144",
    }
    assert BUILTIN_AGENT_PROFILES["dsh"].evidence == {"native_checkpoint": "optional"}
    assert BUILTIN_AGENT_PROFILES["codex"].driver == {
        "api_protocol": "responses",
        "output_limit_parameter": "max_output_tokens",
    }
    assert BUILTIN_AGENT_PROFILES["codex"].env == {
        "RSI_CODEX_COMPUTE_HINT": "0",
        "RSI_CODEX_RESUME": "1",
        "RSI_CODEX_SANDBOX": "danger-full-access",
        "RSI_CODEX_AUTO_COMPACT_TOKEN_LIMIT": "200000",
        "RSI_CODEX_REQUEST_MAX_RETRIES": "12",
        "RSI_CODEX_STREAM_MAX_RETRIES": "12",
    }
    assert BUILTIN_AGENT_PROFILES["claude-code"].driver == {
        "api_protocol": "messages",
        "output_limit_parameter": "max_tokens",
    }
    # Fail-closed: built-in claude-code preset never implicitly accepts proprietary harnesses.
    assert dict(BUILTIN_AGENT_PROFILES["claude-code"].env) == {}
    assert "RSI_ACCEPTED_PROPRIETARY_HARNESSES" not in BUILTIN_AGENT_PROFILES["claude-code"].env

    assert BUILTIN_AGENT_PROFILES["opencode"].needs_pty is True
    assert BUILTIN_AGENT_PROFILES["pi"].needs_pty is True
    assert BUILTIN_AGENT_PROFILES["dsh"].needs_pty is False
    assert BUILTIN_AGENT_PROFILES["codex"].needs_pty is False
    assert BUILTIN_AGENT_PROFILES["claude-code"].needs_pty is False

    with pytest.raises(FrozenInstanceError):
        BUILTIN_AGENT_PROFILES["codex"].harness = "dsh"  # type: ignore[misc]


def test_agent_profile_dataclass_validation():
    from multivac_rsi.agent_profiles import AgentProfile

    with pytest.raises(ValueError):
        AgentProfile(name="", harness="codex", worker={"image": "{site:agent_runner_image}"})
    with pytest.raises(ValueError):
        AgentProfile(name="custom", harness="", worker={"image": "{site:agent_runner_image}"})
    # F58: worker.image is always pinned with @sha256: or {site:...} when harness is set.
    with pytest.raises(ValueError):
        AgentProfile(name="custom", harness="codex", worker={})
    for bad_image in (
        "ubuntu:latest",
        "ubuntu:22.04",
        "img@sha256:short",
        "@sha256:" + "a" * 64,
        "img@sha256:" + "a" * 64 + "\n",
    ):
        with pytest.raises(ValueError, match="pinned"):
            AgentProfile(name="custom", harness="codex", worker={"image": bad_image})
    pinned = AgentProfile(name="custom", harness="codex", worker={"image": "registry.example.test/agent@sha256:" + "a" * 64})
    assert pinned.worker["image"].endswith("@sha256:" + "a" * 64)
    with pytest.raises(ValueError):
        AgentProfile(name="custom", harness="codex", env={"K": 123},  # type: ignore[dict-item]
                     worker={"image": "{site:agent_runner_image}"})
    for bad_worker in (
        {"image": "{site:agent_runner_image}", "charged_group": "g"},
        {"image": "{site:agent_runner_image}", "scheduler": {}},
        {"image": "{site:agent_runner_image}", "runtime": "gpu"},
        {"image": "{site:agent_runner_image}", "namespace": "ns"},
    ):
        with pytest.raises(ValueError):
            AgentProfile(name="custom", harness="codex", worker=bad_worker)


def test_example_agent_profiles_load_and_extend_builtins():
    from multivac_rsi.agent_profiles import load_agent_profile

    assert sorted(p.name for p in PROFILES_DIR.glob("*.json")) == sorted(EXPECTED_PROFILE_FILES)

    expected = {
        "deepseek_dsh.json": ("dsh", "chat_completions", "max_tokens", False),
        "gpt_codex.json": ("codex", "responses", "max_output_tokens", False),
        "claude_code.json": ("claude-code", "messages", "max_tokens", False),
        "gemini_opencode.json": ("opencode", "chat_completions", "max_tokens", True),
        "deepseek_pi.json": ("pi", "chat_completions", "max_tokens", True),
    }
    for filename, (harness, protocol, output_param, needs_pty) in expected.items():
        raw = json.loads((PROFILES_DIR / filename).read_text(encoding="utf-8"))
        assert "extends" in raw
        profile = load_agent_profile(f"examples/agent_profiles/{filename}")
        assert profile.harness == harness
        assert profile.driver["kind"] == "openai_compatible"
        assert profile.driver["base_url"] == "{site:llm_gateway}"
        assert profile.driver["api_key_env"] == "RSI_DRIVER_KEY"
        assert profile.driver["api_protocol"] == protocol
        assert profile.driver["output_limit_parameter"] == output_param
        assert profile.worker["image"] == "{site:agent_runner_image}"
        assert profile.needs_pty is needs_pty
        text = json.dumps(raw)
        for forbidden in ("http://", "https://", "sk-", "rjob", "rlaunch"):
            assert forbidden not in text, (filename, forbidden)

    claude = load_agent_profile("examples/agent_profiles/claude_code.json")
    assert claude.env.get("RSI_ACCEPTED_PROPRIETARY_HARNESSES") == "claude-code"


def test_entry_point_discovery_is_dynamic_and_fail_closed(monkeypatch):
    from multivac_rsi.agent_profiles import (
        AgentProfile,
        ENTRY_POINT_GROUP,
        known_agent_profiles,
        load_agent_profile,
    )

    assert ENTRY_POINT_GROUP == "multivac_rsi.agent_profiles"

    class FakeEP:
        def __init__(self, name: str, target):
            self.name = name
            self.value = f"fake:{name}"
            self.group = ENTRY_POINT_GROUP
            self._target = target

        def load(self):
            return self._target

    entries: list[FakeEP] = []
    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {ENTRY_POINT_GROUP: list(entries)},
    )

    assert "custom-prof" not in known_agent_profiles()

    custom = AgentProfile(
        name="custom-prof",
        harness="codex",
        driver={"api_protocol": "responses", "output_limit_parameter": "max_output_tokens"},
        env={"RSI_CODEX_RESUME": "1"},
        evidence={"native_checkpoint": "disabled"},
        worker={"image": "{site:agent_runner_image}"},
    )
    entries.append(FakeEP("custom-prof", lambda: custom))
    # No stale cache: newly installed EP is immediately visible.
    assert load_agent_profile("custom-prof") == custom
    assert "custom-prof" in known_agent_profiles()

    # Removed EP disappears immediately.
    entries.clear()
    assert "custom-prof" not in known_agent_profiles()
    with pytest.raises(ValueError, match="unknown agent profile"):
        load_agent_profile("custom-prof")

    # Fail closed on empty name, built-in shadow, duplicate EP, and bad return type.
    entries[:] = [FakeEP("  ", custom)]
    with pytest.raises(ValueError):
        known_agent_profiles()

    entries[:] = [FakeEP("codex", custom)]
    with pytest.raises(ValueError, match="built-in"):
        load_agent_profile("codex")

    entries[:] = [FakeEP("dup", custom), FakeEP("dup", custom)]
    with pytest.raises(ValueError, match="twice|duplicate"):
        load_agent_profile("dup")

    entries[:] = [FakeEP("bad-type", lambda: {"harness": "codex"})]
    with pytest.raises(TypeError):
        load_agent_profile("bad-type")

    entries[:] = [FakeEP("wrong-name", custom)]
    with pytest.raises(ValueError, match="mismatched name"):
        load_agent_profile("wrong-name")


def test_load_agent_profile_refuses_traversal_and_unknown_refs(tmp_path):
    from multivac_rsi.agent_profiles import load_agent_profile

    target = tmp_path / "good.json"
    target.write_text(json.dumps({"extends": "codex", "driver": {"model": "m"}}), encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()

    for bad_ref in (
        "",
        "   ",
        None,
        123,
        "unknown-profile",
        "../good.json",
        "/a/../b.json",
        "sub/../good.json",
        "a\\..\\b.json",
        "..",
        "bad\x00name",
        "missing.json",
        "not_a_json.txt",
    ):
        with pytest.raises(ValueError):
            load_agent_profile(bad_ref, config_dir=sub)  # type: ignore[arg-type]

    # Symlink escaping config_dir refused fail-closed.
    escape = sub / "escape.json"
    escape.symlink_to(target)
    with pytest.raises(ValueError, match="outside"):
        load_agent_profile("escape.json", config_dir=sub)

    # Invalid extends (unknown, file path, multi-hop/cycle) refused fail-closed.
    bad_ext = tmp_path / "bad_ext.json"
    bad_ext.write_text(json.dumps({"extends": "good.json"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_agent_profile(str(bad_ext))

    unknown_ext = tmp_path / "unknown_ext.json"
    unknown_ext.write_text(json.dumps({"extends": "no-such-profile"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown profile"):
        load_agent_profile(str(unknown_ext))

    bad_key = tmp_path / "bad_key.json"
    bad_key.write_text(json.dumps({"extends": "codex", "compute": {"backend": "rjob"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_agent_profile(str(bad_key))


def test_expand_agent_profile_and_run_config_single_swap(tmp_path):
    from multivac_rsi.agent_profiles import expand_agent_profile
    from multivac_rsi.run_config import RunConfig

    # Unchanged when "profile" is absent.
    plain = {"harness": "dsh", "env": {"A": "1"}}
    out = expand_agent_profile(plain)
    assert out == plain and out is not plain

    # Explicit overrides win and null deletes env keys.
    expanded = expand_agent_profile({
        "profile": "codex",
        "driver": {"model": "gpt-custom", "kind": "openai_compatible", "base_url": "http://localhost:8000/v1"},
        "env": {"RSI_CODEX_RESUME": None, "CUSTOM": "yes"},
    })
    assert "profile" not in expanded
    assert expanded["harness"] == "codex"
    assert expanded["driver"]["api_protocol"] == "responses"
    assert expanded["driver"]["output_limit_parameter"] == "max_output_tokens"
    assert expanded["driver"]["model"] == "gpt-custom"
    assert "RSI_CODEX_RESUME" not in expanded["env"]
    assert expanded["env"]["RSI_CODEX_SANDBOX"] == "danger-full-access"
    assert expanded["env"]["CUSTOM"] == "yes"
    assert expanded["evidence"]["native_checkpoint"] == "disabled"
    assert expanded["worker"]["image"] == "{site:agent_runner_image}"

    # Full RunConfig.load + check() with agent.profile and bound worker.image.
    path, raw = _compute_worker_base(tmp_path, harness="dsh")
    raw["agent"] = {
        "transport": "compute_worker",
        "profile": "codex",
        "timeout_s": 7200,
        "driver": {
            "kind": "openai_compatible",
            "base_url": "http://localhost:8000/v1",
            "model": "gpt-6.2-sol",
            "api_key_env": "RSI_DRIVER_KEY",
            "timeout_s": 7200,
        },
        "worker": {
            "image": "registry.example.test/agent@sha256:" + "b" * 64,
            "resources": {"cpu": 2, "mem_gb": 8, "disk_gb": 20},
            "workdir": "/workspace",
            "tool_gate_transport": "unix_relay",
            "gate": {"listen": "tcp://0.0.0.0:0", "advertise_host": "control.example.test"},
        },
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    cfg = RunConfig.load(path)
    cfg.check()
    assert cfg.agent["harness"] == "codex"
    assert "profile" not in cfg.agent
    assert cfg.agent["driver"]["api_protocol"] == "responses"
    assert cfg.agent["driver"]["output_limit_parameter"] == "max_output_tokens"
    assert cfg.agent["env"]["RSI_CODEX_SANDBOX"] == "danger-full-access"
    assert cfg.ignored_agent_env() == {}
    assert "profile" not in cfg.to_dict()["agent"]

    # local_process with profile works without injecting worker settings.
    (tmp_path / "lp").mkdir()
    lp_path, lp_raw = setup_config(tmp_path / "lp")
    lp_raw["agent"] = {
        "transport": "local_process",
        "profile": "codex",
        "timeout_s": 7200,
        "driver": {
            "kind": "local_serve",
            "base_url": "http://localhost:8000/v1",
            "model": "gpt-local",
            "timeout_s": 7200,
        },
    }
    lp_path.write_text(json.dumps(lp_raw), encoding="utf-8")
    lp_cfg = RunConfig.load(lp_path)
    assert lp_cfg.agent["harness"] == "codex"
    assert "worker" not in lp_cfg.to_dict()["agent"]


def test_layer_base_patch_harness_swap_auto_scrubs_dsh_env_vars(tmp_path):
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.task_evaluations.layer import LayerEvaluation, lower_run_preview

    (tmp_path / "base").mkdir(parents=True, exist_ok=True)
    base_path, base_raw = _compute_worker_base(tmp_path / "base", harness="dsh")

    patch = {"agent": {"profile": "codex", "driver": {"model": "gpt-6.2-sol"}}}
    lower = lower_run_preview(str(base_path), patch)
    lower_agent = lower["agent"]
    assert lower_agent["harness"] == "codex"
    assert "profile" not in lower_agent
    assert lower_agent["driver"]["api_protocol"] == "responses"
    assert lower_agent["driver"]["output_limit_parameter"] == "max_output_tokens"
    assert lower_agent["driver"]["model"] == "gpt-6.2-sol"
    assert lower_agent["evidence"]["native_checkpoint"] == "disabled"
    assert lower_agent["worker"]["image"] == "{site:agent_runner_image}"
    # Shared env kept, Codex env added, all 4 DSH env vars auto-scrubbed without null boilerplate.
    assert lower_agent["env"]["NO_PROXY"] == "localhost,127.0.0.1"
    assert lower_agent["env"]["RSI_MAX_TOKENS"] == "65536"
    assert lower_agent["env"]["RSI_CODEX_SANDBOX"] == "danger-full-access"
    for dsh_key in ("DSH_PERMISSION_MODE", "RSI_DSH_FILE_TOOLS",
                    "RSI_DSH_ESCALATION_FIELDS", "RSI_DSH_CONTEXT_WINDOW"):
        assert dsh_key not in lower_agent["env"]

    # Explicit key in overlay own env is preserved even if foreign.
    patch_keep = {"agent": {"profile": "codex", "env": {"DSH_PERMISSION_MODE": "custom"}}}
    lower_keep = lower_run_preview(str(base_path), patch_keep)
    assert lower_keep["agent"]["env"]["DSH_PERMISSION_MODE"] == "custom"
    assert "RSI_DSH_FILE_TOOLS" not in lower_keep["agent"]["env"]

    # RunConfig.load(base, overlay=patch) scrubs too (zero ignored_agent_env).
    loaded = RunConfig.load(base_path, overlay={
        "agent": {
            "profile": "codex",
            "driver": {"model": "gpt-6.2-sol"},
            "worker": {"image": "registry.example.test/agent@sha256:" + "c" * 64},
        },
    })
    assert loaded.agent["harness"] == "codex"
    assert loaded.ignored_agent_env() == {}

    # LayerEvaluation._lower works on inline base_config dict with profile in base_patch.
    inline_base = json.loads(json.dumps(base_raw))
    harness_dir = tmp_path / "base" / "harness"
    harness_dir.mkdir(parents=True, exist_ok=True)
    inline_base["package"] = str((tmp_path / "base" / "package").resolve())
    inline_base["run_dir"] = str((tmp_path / "base" / "run").resolve())
    inline_base["agent"]["harness_profile"] = str(harness_dir.resolve())
    ev = LayerEvaluation(
        base_config=inline_base,
        layers=[{}],
        base_patch={
            "agent": {
                "profile": "codex",
                "driver": {"model": "gpt-6.2-sol"},
                "worker": {"image": "registry.example.test/agent@sha256:" + "d" * 64},
            },
        },
    )
    host = SimpleNamespace(run_config=None)
    _source, _patches, lower_harness, is_layer = ev._lower(host)
    assert is_layer is False
    assert lower_harness == harness_dir.resolve()
    # Also verify LayerEvaluation._lower preserves scrubbed agent when load_resolved_lower runs.
    from multivac_rsi.agent_profiles import apply_agent_profile_overlays
    merged_inline = apply_agent_profile_overlays(inline_base, ev.base_patch or ())
    assert merged_inline["agent"]["harness"] == "codex"
    assert "DSH_PERMISSION_MODE" not in merged_inline["agent"]["env"]


def test_no_non_dsh_run_config_contains_active_dsh_env_vars():
    offenders: list[tuple[str, str, list[str]]] = []

    def walk(node, filename: str, trail: str = "") -> None:
        if isinstance(node, dict):
            harness = node.get("harness")
            env = node.get("env")
            if isinstance(harness, str) and harness != "dsh" and isinstance(env, dict):
                active = sorted(
                    key for key, value in env.items()
                    if (key.startswith("DSH_") or key.startswith("RSI_DSH_")) and value is not None
                )
                if active:
                    offenders.append((filename, f"{trail}({harness})", active))
            for key, value in node.items():
                walk(value, filename, f"{trail}.{key}" if trail else key)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                walk(item, filename, f"{trail}[{idx}]")

    for path in sorted(RUN_CONFIGS_DIR.glob("*.json")):
        walk(json.loads(path.read_text(encoding="utf-8")), path.name)

    assert offenders == [], offenders


def test_agent_profiles_module_has_zero_scheduler_or_site_tokens():
    source = (ROOT / "src" / "multivac_rsi" / "agent_profiles.py").read_text(encoding="utf-8").lower()
    for token in ("rjob", "pjlab", "brainpp", "rlaunch", "slurm", "k8s"):
        assert token not in source, token


def test_apply_agent_profile_overlays_expands_base_profile_and_config_dir(tmp_path):
    from multivac_rsi.agent_profiles import apply_agent_profile_overlays

    prof = tmp_path / "custom.json"
    prof.write_text(json.dumps({
        "extends": "codex",
        "driver": {"model": "gpt-custom"},
    }), encoding="utf-8")

    merged = apply_agent_profile_overlays(
        {"agent": {"profile": "dsh", "driver": {"model": "deepseek"}}},
        [{"agent": {"profile": "{config_dir}/custom.json"}}],
        config_dir=tmp_path,
    )
    assert merged["agent"]["harness"] == "codex"
    assert merged["agent"]["driver"]["model"] == "gpt-custom"
    assert "DSH_PERMISSION_MODE" not in merged["agent"]["env"]

    with pytest.raises(ValueError, match=r"\.\."):
        apply_agent_profile_overlays(
            {"agent": {"harness": "dsh"}},
            [{"agent": {"profile": "{config_dir}/../custom.json"}}],
            config_dir=tmp_path,
        )
