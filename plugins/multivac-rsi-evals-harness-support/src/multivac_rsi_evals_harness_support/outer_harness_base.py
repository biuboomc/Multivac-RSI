"""Shared DSH outer-harness builder worker contracts and runner."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from typing import Callable, Mapping, Sequence

_RESERVED_WORKER_ENV = frozenset({"PYTHONPATH", "RSI_TURN_TIMEOUT_S"})


class BuilderFailure(RuntimeError):
    """Non-diagnostic outer builder failure (no provider text or secrets leak)."""


@dataclass(frozen=True)
class OuterWorkerSettings:
    """Fixed resource and runtime contract for a downstream DSH outer builder."""

    image: str
    runtime_source_root: Path
    python: str = "python3"
    session_timeout_s: int = 7200
    execution_timeout_s: int = 9000
    queue_timeout_s: int = 7200
    cpu: float = 2.0
    mem_gb: int = 8
    environment: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image:
            raise ValueError("outer harness worker image is required")
        if not isinstance(self.python, str) or not self.python:
            raise ValueError("outer harness worker python is required")
        for name in ("session_timeout_s", "execution_timeout_s", "queue_timeout_s", "mem_gb"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"outer harness worker {name} must be a positive integer")
        if isinstance(self.cpu, bool) or not isinstance(self.cpu, (int, float)) or self.cpu <= 0:
            raise ValueError("outer harness worker cpu must be positive")
        environment = dict(self.environment or {})
        if (
            any(not isinstance(k, str) or not k or not isinstance(v, str) for k, v in environment.items())
            or _RESERVED_WORKER_ENV & set(environment)
        ):
            raise ValueError("outer harness worker environment overrides a reserved driver setting")
        object.__setattr__(self, "environment", environment)

    def protocol(self) -> dict[str, object]:
        return {
            "image": self.image,
            "python": self.python,
            "session_timeout_s": self.session_timeout_s,
            "execution_timeout_s": self.execution_timeout_s,
            "queue_timeout_s": self.queue_timeout_s,
            "cpu": self.cpu,
            "mem_gb": self.mem_gb,
            "environment": dict(self.environment or {}),
            "runtime": "staged-multivac-rsi-source",
        }


@dataclass(frozen=True)
class OuterHarnessScore:
    """Outcome of one outer-harness round (inner task results plus builder manifest)."""

    results: tuple[object, ...]
    builder_manifest: Mapping[str, object]
    builder_deadline: bool = False


def mapping_value(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise BuilderFailure(f"{label} must be an object")
    return dict(value)


def absolute_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise BuilderFailure(f"{label} must be an absolute path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise BuilderFailure(f"{label} must be an absolute path")
    return path


def copy_files(source: Path, destination: Path, files: Sequence[str]) -> None:
    """Copy a validator-approved list of relative paths into a fresh destination."""
    if destination.exists():
        raise BuilderFailure("worker destination already exists")
    destination.mkdir(parents=True)
    for relative in files:
        safe = PurePosixPath(relative)
        if safe.is_absolute() or ".." in safe.parts:
            raise BuilderFailure("validator returned an unsafe path")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)


def copy_outer_profile(source: Path, destination: Path) -> list[str]:
    from multivac_rsi.self_iteration import validate_harness

    files = list(validate_harness(source, runtime="dsh", scope="outer_rsi_agent"))
    copy_files(source, destination, files)
    return files


def validate_dsh_target(path: Path, *, subject: str = "target") -> list[str]:
    """Validate a standard ``AGENTS.md`` + ``skills/*.md`` DSH target harness."""
    if path.is_symlink() or not path.is_dir():
        raise BuilderFailure(f"{subject} harness must be a directory")
    files: list[str] = []
    total = 0
    for item in sorted(path.rglob("*")):
        relative = item.relative_to(path).as_posix()
        if item.is_symlink():
            raise BuilderFailure(f"{subject} harness may not contain links")
        if item.is_dir():
            if relative != "skills":
                raise BuilderFailure(f"{subject} harness layout differs")
            continue
        parts = PurePosixPath(relative).parts
        if relative != "AGENTS.md" and not (
            len(parts) == 2 and parts[0] == "skills" and parts[1].endswith(".md")
        ):
            raise BuilderFailure(f"{subject} harness layout differs")
        text = item.read_text(encoding="utf-8")
        total += len(text.encode("utf-8"))
        if parts[0] == "skills":
            header = text.split("\n---\n", 1)[0] if text.startswith("---\n") else ""
            keys = {line.split(":", 1)[0].strip() for line in header.splitlines()[1:] if ":" in line}
            if not {"name", "description"} <= keys:
                raise BuilderFailure(f"{subject} harness skill frontmatter differs")
        files.append(relative)
    if "AGENTS.md" not in files or total > 1 << 20:
        raise BuilderFailure(f"{subject} harness differs")
    return files


def target_manifest(root: Path, files: Sequence[str]) -> dict[str, object]:
    digest = hashlib.sha256()
    total = 0
    for relative in files:
        data = (root / relative).read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(data)
        total += len(data)
    return {"files": list(files), "size_bytes": total, "sha256": digest.hexdigest()}


def write_manifest(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@dataclass(frozen=True)
class OuterHarnessWorkerConfig:
    """Package-specific hooks for running an outer DSH builder worker."""

    schema_version: str
    subject: str = "target"
    validate_target: Callable[[Path], list[str]] | None = None
    manifest_builder: Callable[[Path, list[str]], dict[str, object]] | None = None


def run_outer_worker(config_path: Path, *, worker_config: OuterHarnessWorkerConfig) -> int:
    """Validate inputs, run one DSH turn, validate and manifest the generated target harness."""
    from multivac_rsi import legacy_identifiers
    from multivac_rsi.runner.engines import DshHarness
    config = mapping_value(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
    if legacy_identifiers.current(config.get("schema_version")) != worker_config.schema_version:
        raise BuilderFailure("worker config schema differs")
    outer_harness = absolute_path(config.get("outer_harness"), "outer_harness")
    inner_seed = absolute_path(config.get("inner_seed"), "inner_seed")
    workdir = absolute_path(config.get("workdir"), "workdir")
    output = absolute_path(config.get("output"), "output")
    prompt_path = absolute_path(config.get("prompt"), "prompt")
    credential_path = absolute_path(config.get("credential_file"), "credential_file")
    session_id = config.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise BuilderFailure("session_id is required")
    driver = mapping_value(config.get("driver"), "driver")
    key_name = driver.get("api_key_env")
    if not isinstance(key_name, str) or not key_name.isidentifier():
        raise BuilderFailure("driver credential environment variable is invalid")
    credential = credential_path.read_text(encoding="utf-8").strip()
    if not credential:
        raise BuilderFailure("scoped driver credential is empty")
    os.environ[key_name] = credential

    validate_fn = worker_config.validate_target or (
        lambda p: validate_dsh_target(p, subject=worker_config.subject)
    )
    manifest_fn = worker_config.manifest_builder or (
        lambda root, files: target_manifest(root, files)
    )

    profile = workdir / "harness" / "dsh" / "profile"
    target = workdir / "self" / "harness"
    outer_files = copy_outer_profile(outer_harness, profile)
    copy_files(inner_seed, target, validate_fn(inner_seed))
    prompt = prompt_path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise BuilderFailure("outer builder prompt is empty")

    harness = DshHarness()
    harness.start(workdir=workdir, config={"agent_driver": driver})
    try:
        result = harness.run_turn(prompt, session_id=session_id)
    finally:
        harness.stop()
    if getattr(result, "status", None) != "ok":
        raise BuilderFailure("outer DSH turn did not complete")

    generated = output / "generated_harness"
    files = validate_fn(target)
    copy_files(target, generated, files)
    write_manifest(
        output / "manifest.json",
        {
            "schema_version": worker_config.schema_version,
            "status": "ok",
            "turn_status": "ok",
            "outer_profile_files": outer_files,
            "generated_harness": manifest_fn(generated, files),
        },
    )
    return 0


def failure_manifest(config_path: Path, *, schema_version: str) -> None:
    """Best-effort fixed failure receipt; never include exception text."""
    try:
        config = mapping_value(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
        output = absolute_path(config.get("output"), "output")
        write_manifest(
            output / "manifest.json",
            {"schema_version": schema_version, "status": "error", "error_kind": "builder_failed"},
        )
    except Exception:  # noqa: BLE001 - no diagnostic material crosses the boundary.
        pass


def worker_main(
    argv: Sequence[str] | None = None,
    *,
    worker_config: OuterHarnessWorkerConfig,
) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: outer_harness_worker.py CONFIG.json")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    config_path = Path(args[0])
    try:
        return run_outer_worker(config_path, worker_config=worker_config)
    except Exception:  # noqa: BLE001 - see BuilderFailure contract.
        failure_manifest(config_path, schema_version=worker_config.schema_version)
        print(json.dumps({"status": "error", "error_kind": "outer_harness_builder_failed"}))
        return 2


__all__ = [
    "BuilderFailure",
    "OuterHarnessScore",
    "OuterHarnessWorkerConfig",
    "OuterWorkerSettings",
    "absolute_path",
    "copy_files",
    "copy_outer_profile",
    "failure_manifest",
    "mapping_value",
    "run_outer_worker",
    "target_manifest",
    "validate_dsh_target",
    "worker_main",
    "write_manifest",
]
