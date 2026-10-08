"""User-facing configuration entry for configured autonomous Agent runs.

The first transport uses the existing local process runner. Container transports
remain explicit launchers until their environment preparation contract is shared.
This module never supplies follow-up research instructions or scores a baseline.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib import metadata
import json
from pathlib import Path
from typing import Mapping

from rsiplat.agent_process import AgentProcessSpec, run_agent_process
from rsiplat.config_snapshot import freeze_json, thaw_json


SCHEMA = "rsiplat.run_config.v1"


def _object(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(label + " must be an object")
    return dict(value)


def _fields(value, allowed, label):
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(label + " has unknown fields: " + ", ".join(sorted(unknown)))


def _names(value, label):
    if not isinstance(value, (list, tuple)) or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError(label + " must be a list of names")
    if len(set(value)) != len(value):
        raise ValueError(label + " contains duplicate names")
    return tuple(value)


def _selected_entries(group, names):
    """Missing/ambiguous selections fail before any installed plugin is loaded."""
    if not names:
        return ()
    discovered = metadata.entry_points()
    entries = list(discovered.select(group=group)) if hasattr(discovered, "select") else list(discovered.get(group, ()))
    selected = []
    for name in names:
        matches = [entry for entry in entries if entry.name == name]
        if len(matches) != 1:
            raise ValueError(f"plugin selection requires exactly one {group}:{name}; found {len(matches)}")
        selected.append(matches[0])
    return tuple(selected)


@dataclass(frozen=True)
class RunConfig:
    package: Path
    run_dir: Path
    backend: str
    backend_options: Mapping
    agent: Mapping
    compute_plugins: tuple[str, ...] = ()
    adapter_plugins: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "backend_options", freeze_json(self.backend_options))
        object.__setattr__(self, "agent", freeze_json(self.agent))

    @classmethod
    def load(cls, path: str | Path):
        source = Path(path).resolve()
        raw = _object(json.loads(source.read_text(encoding="utf-8")), "run config")
        _fields(raw, ("schema_version", "package", "run_dir", "compute", "agent", "plugins"), "run config")
        if raw.get("schema_version") != SCHEMA:
            raise ValueError("unsupported run configuration schema")
        def resolve(value, label):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(label + " is required")
            return (source.parent / value).resolve()
        package, run_dir = resolve(raw.get("package"), "package"), resolve(raw.get("run_dir"), "run_dir")
        compute = _object(raw.get("compute"), "compute")
        _fields(compute, ("backend", "options"), "compute")
        backend = compute.get("backend")
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError("compute.backend is required")
        options = _object(compute.get("options", {}), "compute.options")
        def expand(value):
            if isinstance(value, str):
                return value.replace("{run_dir}", str(run_dir)).replace("{config_dir}", str(source.parent))
            if isinstance(value, dict): return {key: expand(item) for key, item in value.items()}
            if isinstance(value, list): return [expand(item) for item in value]
            return value
        agent = _object(raw.get("agent"), "agent")
        _fields(agent, ("transport", "harness", "driver", "python", "timeout_s", "session_id", "env"), "agent")
        if agent.pop("transport", None) != "local_process":
            raise ValueError("this entry currently supports only explicit local_process transport")
        agent_env = _object(agent.get("env", {}), "agent.env")
        if any(not isinstance(v, str) for v in agent_env.values()):
            raise ValueError("agent.env values must be strings")
        spec = AgentProcessSpec.from_mapping(agent)
        secret_names = {"OPENAI_API_KEY", "DSH_API_KEY", "DEEPSEEK_API_KEY", "RSI_LLM_API_KEY", "RSI_AGENT_API_KEY", spec.driver.api_key_env}
        if secret_names & set(agent_env):
            raise ValueError("driver credentials must use driver.api_key_env, not literal agent.env values")
        plugins = _object(raw.get("plugins", {}), "plugins")
        _fields(plugins, ("compute", "adapters"), "plugins")
        return cls(package, run_dir, backend, expand(options), agent,
                   _names(plugins.get("compute", []), "plugins.compute"),
                   _names(plugins.get("adapters", []), "plugins.adapters"))

    def to_dict(self):
        return {"schema_version": SCHEMA, "package": str(self.package), "run_dir": str(self.run_dir),
                "compute": {"backend": self.backend, "options": thaw_json(self.backend_options)},
                "agent": {"transport": "local_process", **thaw_json(self.agent)},
                "plugins": {"compute": list(self.compute_plugins), "adapters": list(self.adapter_plugins)}}

    def check(self):
        from rsiplat.compute.backends import available
        from rsiplat.task_package import load_task_package
        package = load_task_package(self.package)
        if package.task_spec.isolation_label != "dev-open":
            raise ValueError("local_process transport requires a dev-open task")
        if package.host.run_intent.ownership != "agent_owned":
            raise ValueError("configured runs require agent_owned task ownership")
        _selected_entries("rsiplat.backends", self.compute_plugins)
        _selected_entries("rsiplat.adapters", self.adapter_plugins)
        if set(self.compute_plugins) & set(available()):
            raise ValueError("compute plugins cannot shadow built-in backend names")
        if self.backend not in set(available()) | set(self.compute_plugins):
            raise ValueError("compute.backend is neither built-in nor explicitly selected")
        return package


def run_from_config(config: RunConfig, *, adapter_registry=None):
    """Initialize once and delegate the entire research session to the Agent."""
    from rsiplat.compute.backends import get_backend
    from rsiplat.evaluation_runtime import default_evaluation_registry
    from rsiplat.host import Host
    package = config.check()
    if config.run_dir.exists() and any(config.run_dir.iterdir()):
        raise ValueError("run_dir is not empty; do not reset an existing run or its budget")
    registry = adapter_registry if adapter_registry is not None else default_evaluation_registry()
    registry.load_entry_points(entries=_selected_entries("rsiplat.adapters", config.adapter_plugins))
    factories = {}
    for entry in _selected_entries("rsiplat.backends", config.compute_plugins):
        factory = entry.load()
        if not callable(factory):
            raise TypeError("compute plugin must provide a backend factory")
        factories[entry.name] = factory
    options = thaw_json(config.backend_options)
    backend = factories[config.backend](**options) if config.backend in factories else get_backend(config.backend, **options)
    host = Host.from_task_package(package, backend, config.run_dir, adapter_registry=registry)
    try:
        path = config.run_dir / "control" / "run_config.json"
        # Creation is exclusive. RunIntent remains the task authority; this
        # captures startup choices and is not represented as a hard ACL.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(config.to_dict(), stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return run_agent_process(host, AgentProcessSpec.from_mapping(thaw_json(config.agent)))
    finally:
        host.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run an autonomous Agent from a platform configuration")
    parser.add_argument("config", type=Path)
    parser.add_argument("--check", action="store_true", help="validate config and package without importing plugins or launching resources")
    args = parser.parse_args(argv)
    try:
        config = RunConfig.load(args.config)
        if args.check:
            package = config.check()
            report = {"ok": True, "mode": "configuration_check", "task_id": package.task_spec.task_id,
                      "transport": "local_process", "backend": config.backend,
                      "driver": AgentProcessSpec.from_mapping(thaw_json(config.agent)).driver.to_dict()}
        else:
            report = run_from_config(config)
        print(json.dumps(report, ensure_ascii=False))
        return 0 if report.get("ok") is True else 1
    except (ValueError, KeyError, TypeError, OSError) as error:
        # Avoid reproducing user-supplied provider credentials or config values.
        print(json.dumps({"ok": False, "error_type": type(error).__name__, "message": "configuration or run startup failed; inspect the selected configuration and retained run evidence"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
