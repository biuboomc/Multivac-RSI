"""Declarative Agent profile presets and foreign-engine environment scrubbing.

An ``agent.profile`` names an engine preset (built-in, an installed
``multivac_rsi.agent_profiles`` entry point, or an explicit ``.json`` file)
carrying the protocol, environment, evidence, and worker-image defaults for a
harness engine without embedding site URLs, model names, credentials, or
deployment or scheduler knobs in code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping

from multivac_rsi.child_runs import merge_overlay, overlay_list
from multivac_rsi.config_snapshot import freeze_json, thaw_json

#: Pure extension entry-point group read dynamically on every lookup.
ENTRY_POINT_GROUP = "multivac_rsi.agent_profiles"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SITE_IMAGE_RE = re.compile(r"\{site:[A-Za-z0-9_]+\}")
_DIGEST_IMAGE_RE = re.compile(r"(?:@sha256:[0-9a-f]{64}|^sha256:[0-9a-f]{64})\Z")
_ALLOWED_PROFILE_FIELDS = frozenset({
    "name",
    "extends",
    "description",
    "harness",
    "driver",
    "env",
    "evidence",
    "worker",
    "needs_pty",
})
_FORBIDDEN_DEPLOYMENT_KEYS = frozenset({
    "compute",
    "placement",
    "backend",
    "runtime",
    "charged_group",
    "namespace",
    "ssh_namespace",
    "scheduler",
})


def _reject_deployment_knobs(node: Any, where: str) -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            lowered = str(key).strip().lower()
            if lowered in _FORBIDDEN_DEPLOYMENT_KEYS:
                raise ValueError(f"{where}.{key} is a deployment knob and is not allowed in an AgentProfile")
            _reject_deployment_knobs(value, f"{where}.{key}")
    elif isinstance(node, (list, tuple)):
        for index, item in enumerate(node):
            _reject_deployment_knobs(item, f"{where}[{index}]")


def _validate_ref_text(ref: Any, label: str = "agent.profile") -> str:
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in ref):
        raise ValueError(f"{label} must not contain control characters")
    if ".." in ref:
        raise ValueError(f"{label} must not contain '..' path traversal segments: {ref!r}")
    return ref.strip()


@dataclass(frozen=True)
class AgentProfile:
    """Validated, immutable Agent profile preset."""

    name: str
    harness: str
    driver: Mapping[str, Any] = field(default_factory=dict)
    env: Mapping[str, str] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)
    worker: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    needs_pty: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or self.name != self.name.strip():
            raise ValueError("AgentProfile.name must be a non-empty string")
        if not isinstance(self.harness, str) or not self.harness.strip() or self.harness != self.harness.strip():
            raise ValueError("AgentProfile.harness must be a non-empty string")
        if not isinstance(self.description, str):
            raise ValueError("AgentProfile.description must be a string")
        if type(self.needs_pty) is not bool:
            raise ValueError("AgentProfile.needs_pty must be a boolean")

        for field_name in ("driver", "env", "evidence", "worker"):
            value = getattr(self, field_name)
            if not isinstance(value, Mapping):
                raise ValueError(f"AgentProfile.{field_name} must be a mapping")
            _reject_deployment_knobs(value, f"AgentProfile.{field_name}")

        image = self.worker.get("image")
        if (
            not isinstance(image, str)
            or not image.strip()
            or any(ch.isspace() for ch in image)
            or (
                not _SITE_IMAGE_RE.fullmatch(image)
                and not (_DIGEST_IMAGE_RE.search(image) and not image.startswith("@sha256:"))
            )
        ):
            raise ValueError(
                "AgentProfile.worker.image must be pinned with @sha256:<digest> or {site:<name>}"
            )

        for key, value in self.env.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("AgentProfile.env keys must be non-empty strings")
            if not isinstance(value, str):
                raise ValueError(f"AgentProfile.env[{key!r}] must be a string")

        for field_name in ("driver", "env", "evidence", "worker"):
            object.__setattr__(self, field_name, freeze_json(dict(getattr(self, field_name))))


#: Engine-only built-in presets (zero site URLs, model names, scheduler knobs, or
#: implicit proprietary-harness opt-in).
BUILTIN_AGENT_PROFILES: Mapping[str, AgentProfile] = MappingProxyType({
    "dsh": AgentProfile(
        name="dsh",
        harness="dsh",
        driver={"api_protocol": "chat_completions", "output_limit_parameter": "max_tokens"},
        evidence={"native_checkpoint": "optional"},
        env={
            "DSH_PERMISSION_MODE": "danger-full-access",
            "RSI_DSH_FILE_TOOLS": "shell",
            "RSI_DSH_ESCALATION_FIELDS": "disabled",
            "RSI_DSH_CONTEXT_WINDOW": "262144",
        },
        worker={"image": "{site:agent_runner_image}"},
        description="Engine-only built-in profile for DSH.",
        needs_pty=False,
    ),
    "codex": AgentProfile(
        name="codex",
        harness="codex",
        driver={"api_protocol": "responses", "output_limit_parameter": "max_output_tokens"},
        evidence={"native_checkpoint": "disabled"},
        env={
            "RSI_CODEX_COMPUTE_HINT": "0",
            "RSI_CODEX_RESUME": "1",
            "RSI_CODEX_SANDBOX": "danger-full-access",
            "RSI_CODEX_AUTO_COMPACT_TOKEN_LIMIT": "200000",
            "RSI_CODEX_REQUEST_MAX_RETRIES": "12",
            "RSI_CODEX_STREAM_MAX_RETRIES": "12",
        },
        worker={"image": "{site:agent_runner_image}"},
        description="Engine-only built-in profile for Codex.",
        needs_pty=False,
    ),
    "claude-code": AgentProfile(
        name="claude-code",
        harness="claude-code",
        driver={"api_protocol": "messages", "output_limit_parameter": "max_tokens"},
        evidence={"native_checkpoint": "disabled"},
        env={},
        worker={"image": "{site:agent_runner_image}"},
        description="Engine-only built-in profile for Claude Code (proprietary opt-in stays explicit).",
        needs_pty=False,
    ),
    "opencode": AgentProfile(
        name="opencode",
        harness="opencode",
        driver={"api_protocol": "chat_completions", "output_limit_parameter": "max_tokens"},
        evidence={"native_checkpoint": "disabled"},
        env={},
        worker={"image": "{site:agent_runner_image}"},
        description="Engine-only built-in profile for OpenCode.",
        needs_pty=True,
    ),
    "pi": AgentProfile(
        name="pi",
        harness="pi",
        driver={"api_protocol": "chat_completions", "output_limit_parameter": "max_tokens"},
        evidence={"native_checkpoint": "disabled"},
        env={},
        worker={"image": "{site:agent_runner_image}"},
        description="Engine-only built-in profile for Pi.",
        needs_pty=True,
    ),
})


def _discovered_profile_entry_points() -> dict[str, Any]:
    """Read and validate ``multivac_rsi.agent_profiles`` entry points dynamically."""
    from multivac_rsi.plugin_reference import installed

    discovered: dict[str, Any] = {}
    for entry in sorted(installed(ENTRY_POINT_GROUP), key=lambda item: str(getattr(item, "name", ""))):
        raw_name = getattr(entry, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{ENTRY_POINT_GROUP} registers an agent profile with no name")
        name = raw_name.strip()
        if name in BUILTIN_AGENT_PROFILES:
            raise ValueError(f"{ENTRY_POINT_GROUP} registers {name!r}, which shadows a built-in agent profile")
        if name in discovered:
            raise ValueError(f"{ENTRY_POINT_GROUP} registers agent profile {name!r} twice")
        discovered[name] = entry
    return discovered


def _load_profile_entry(name: str, entry: Any) -> AgentProfile:
    loaded = entry.load()
    if isinstance(loaded, AgentProfile):
        profile = loaded
    elif callable(loaded):
        profile = loaded()
        if not isinstance(profile, AgentProfile):
            raise TypeError(
                f"{ENTRY_POINT_GROUP}:{name} factory must return an AgentProfile, got {type(profile).__name__}"
            )
    else:
        raise TypeError(
            f"{ENTRY_POINT_GROUP}:{name} must load an AgentProfile or zero-arg factory, got {type(loaded).__name__}"
        )
    if profile.name != name:
        raise ValueError(f"{ENTRY_POINT_GROUP}:{name} loaded AgentProfile with mismatched name {profile.name!r}")
    return profile


def known_agent_profiles() -> MappingProxyType[str, AgentProfile]:
    """Return a live read-only mapping of all built-in and installed entry-point profiles."""
    merged: dict[str, AgentProfile] = dict(BUILTIN_AGENT_PROFILES)
    for name, entry in _discovered_profile_entry_points().items():
        merged[name] = _load_profile_entry(name, entry)
    return MappingProxyType(merged)


def _checked_relative_path(path: Path, root: Path, ref: str) -> Path:
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"agent.profile {ref!r} resolves outside allowed directory {root}")
    return path


def _resolve_profile_file_path(ref: str, config_dir: Path | str | None) -> Path:
    candidate = Path(ref)
    if candidate.is_absolute():
        return candidate
    if config_dir is not None:
        config_root = Path(config_dir)
        in_config_dir = config_root / candidate
        if in_config_dir.is_file() or in_config_dir.is_symlink():
            return _checked_relative_path(in_config_dir, config_root, ref)
        if ref.startswith("examples/agent_profiles/"):
            in_repo = _REPO_ROOT / candidate
            if in_repo.is_file() or in_repo.is_symlink():
                return _checked_relative_path(in_repo, _REPO_ROOT, ref)
        return _checked_relative_path(in_config_dir, config_root, ref)
    if candidate.is_file() or candidate.is_symlink():
        return _checked_relative_path(candidate, Path.cwd(), ref)
    in_repo = _REPO_ROOT / candidate
    if in_repo.is_file() or in_repo.is_symlink():
        return _checked_relative_path(in_repo, _REPO_ROOT, ref)
    return _checked_relative_path(candidate, Path.cwd(), ref)


def _load_profile_file(path: Path) -> AgentProfile:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read agent profile file {path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"agent profile file {path} must contain a JSON object")
    unknown = set(raw) - _ALLOWED_PROFILE_FIELDS
    if unknown:
        raise ValueError(f"unknown field(s) in agent profile {path}: {', '.join(sorted(unknown))}")

    base: AgentProfile | None = None
    if "extends" in raw:
        extends_ref = _validate_ref_text(raw["extends"], "agent_profile.extends")
        if extends_ref.endswith(".json") or "/" in extends_ref or "\\" in extends_ref:
            raise ValueError(
                f"agent profile {path} extends={extends_ref!r} must name a built-in or entry-point profile"
            )
        entries = _discovered_profile_entry_points()
        if extends_ref in BUILTIN_AGENT_PROFILES:
            base = BUILTIN_AGENT_PROFILES[extends_ref]
        elif extends_ref in entries:
            base = _load_profile_entry(extends_ref, entries[extends_ref])
        else:
            known = sorted(set(BUILTIN_AGENT_PROFILES) | set(entries))
            raise ValueError(
                f"agent profile {path} extends unknown profile {extends_ref!r}; known: {', '.join(known)}"
            )

    merged_sections: dict[str, dict[str, Any]] = {}
    for section in ("driver", "env", "evidence", "worker"):
        override = raw.get(section, {})
        if not isinstance(override, Mapping):
            raise ValueError(f"agent profile {path} {section} must be an object")
        base_section = thaw_json(getattr(base, section)) if base is not None else {}
        merged_sections[section] = merge_overlay(base_section, override)

    name = raw.get("name", path.stem)
    harness = raw.get("harness") if "harness" in raw else (base.harness if base is not None else "")
    description = raw.get("description") if "description" in raw else (base.description if base is not None else "")
    needs_pty = raw.get("needs_pty") if "needs_pty" in raw else (base.needs_pty if base is not None else False)
    return AgentProfile(
        name=name,
        harness=harness,
        driver=merged_sections["driver"],
        env=merged_sections["env"],
        evidence=merged_sections["evidence"],
        worker=merged_sections["worker"],
        description=description,
        needs_pty=needs_pty,
    )


def load_agent_profile(ref: str, *, config_dir: Path | str | None = None) -> AgentProfile:
    """Resolve ``ref`` to an :class:`AgentProfile` fail-closed.

    Accepts a built-in preset name, an installed ``multivac_rsi.agent_profiles``
    entry-point name, or an explicit ``.json`` file path (without ``..``).
    """
    text = _validate_ref_text(ref, "agent.profile")
    entries = _discovered_profile_entry_points()
    if text in BUILTIN_AGENT_PROFILES:
        return BUILTIN_AGENT_PROFILES[text]
    if text in entries:
        return _load_profile_entry(text, entries[text])
    if text.endswith(".json"):
        resolved = _resolve_profile_file_path(text, config_dir)
        if not resolved.is_file():
            raise ValueError(f"agent profile file not found: {text!r}")
        return _load_profile_file(resolved)
    known = sorted(set(BUILTIN_AGENT_PROFILES) | set(entries))
    raise ValueError(f"unknown agent profile {text!r}; known: {', '.join(known)}")


def expand_agent_profile(
    agent: Mapping[str, Any],
    *,
    base_agent: Mapping[str, Any] | None = None,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Expand ``agent["profile"]`` underneath explicit overrides and scrub foreign env.

    When ``"profile"`` is absent from ``agent``, returns a deep copy of ``agent``
    unchanged. When ``base_agent`` (or merged ``agent.env``) contains environment
    keys belonging to another engine's ``option_prefixes``, those foreign keys are
    automatically removed unless explicitly set in ``agent``'s own ``env``.
    """
    if not isinstance(agent, Mapping):
        raise ValueError("agent must be an object")
    if base_agent is not None and not isinstance(base_agent, Mapping):
        raise ValueError("base_agent must be an object")
    if "profile" not in agent:
        return json.loads(json.dumps(dict(agent)))

    overlay_agent = json.loads(json.dumps(dict(agent)))
    profile_ref = overlay_agent.pop("profile")
    profile = load_agent_profile(profile_ref, config_dir=config_dir)

    if "env" in overlay_agent and overlay_agent["env"] is not None and not isinstance(overlay_agent["env"], Mapping):
        raise ValueError("agent.env must be an object")
    explicit_env_keys = set(overlay_agent.get("env") or {}) if isinstance(overlay_agent.get("env"), Mapping) else set()

    effective_transport = (
        overlay_agent.get("transport")
        if "transport" in overlay_agent
        else (base_agent.get("transport") if base_agent is not None else None)
    )
    profile_defaults: dict[str, Any] = {
        "harness": profile.harness,
        "driver": thaw_json(profile.driver),
        "env": thaw_json(profile.env),
        "evidence": thaw_json(profile.evidence),
    }
    if effective_transport != "local_process" or "worker" in overlay_agent:
        profile_defaults["worker"] = thaw_json(profile.worker)

    explicit_harness = overlay_agent.get("harness")
    target_harness = (
        explicit_harness.strip()
        if isinstance(explicit_harness, str) and explicit_harness.strip()
        else profile.harness
    )

    from multivac_rsi.harness_engine import foreign_engine_settings

    base_copy: dict[str, Any] = {}
    if base_agent is not None:
        base_copy = json.loads(json.dumps(dict(base_agent)))
        if isinstance(base_copy.get("env"), Mapping):
            foreign = set(foreign_engine_settings(target_harness, base_copy["env"]))
            base_copy["env"] = {
                key: value
                for key, value in base_copy["env"].items()
                if key not in foreign or key in explicit_env_keys
            }

    if profile_defaults["env"]:
        foreign_profile = set(foreign_engine_settings(target_harness, profile_defaults["env"]))
        profile_defaults["env"] = {
            key: value
            for key, value in profile_defaults["env"].items()
            if key not in foreign_profile or key in explicit_env_keys
        }

    combined = merge_overlay(base_copy, profile_defaults) if base_agent is not None else profile_defaults
    return merge_overlay(combined, overlay_agent)


def apply_agent_profile_overlays(
    raw: Mapping[str, Any],
    overlays: Any,
    *,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Apply ``overlays`` to ``raw``, expanding any ``agent.profile`` against its base."""
    current: dict[str, Any] = json.loads(json.dumps(dict(raw)))

    def _resolve_ref(agent_obj: dict[str, Any]) -> dict[str, Any]:
        ref = agent_obj.get("profile")
        if isinstance(ref, str) and ".." in ref:
            raise ValueError(f"agent.profile must not contain '..' path traversal segments: {ref!r}")
        if config_dir is not None and isinstance(ref, str):
            agent_obj = {**agent_obj, "profile": ref.replace("{config_dir}", str(config_dir))}
        return agent_obj

    if isinstance(current.get("agent"), Mapping) and "profile" in current["agent"]:
        current["agent"] = expand_agent_profile(_resolve_ref(dict(current["agent"])), config_dir=config_dir)

    for item in overlay_list(overlays):
        overlay_agent = item.get("agent") if isinstance(item, Mapping) else None
        if isinstance(overlay_agent, Mapping) and "profile" in overlay_agent:
            base_agent = current.get("agent") if isinstance(current.get("agent"), Mapping) else None
            expanded_agent = expand_agent_profile(
                _resolve_ref(dict(overlay_agent)),
                base_agent=base_agent,
                config_dir=config_dir,
            )
            rest = {key: value for key, value in item.items() if key != "agent"}
            current = merge_overlay(current, rest)
            current["agent"] = expanded_agent
        else:
            current = merge_overlay(current, item)
    return current


__all__ = [
    "AgentProfile",
    "BUILTIN_AGENT_PROFILES",
    "ENTRY_POINT_GROUP",
    "apply_agent_profile_overlays",
    "expand_agent_profile",
    "known_agent_profiles",
    "load_agent_profile",
]
