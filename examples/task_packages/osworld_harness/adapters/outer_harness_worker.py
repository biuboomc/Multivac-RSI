"""Build one OSWorld target harness under an evaluated outer DSH profile.

This worker returns a validated harness plus a structural manifest only.  It
never serializes a model completion, task instruction, screenshot or scoped
credential into worker output.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from typing import Mapping


SCHEMA_VERSION = "multivac_rsi.osworld.outer-builder.v1"


class BuilderFailure(RuntimeError):
    pass


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise BuilderFailure(label + " must be an object")
    return dict(value)


def _absolute_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise BuilderFailure(label + " must be an absolute path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise BuilderFailure(label + " must be an absolute path")
    return path


def _copy_files(source: Path, destination: Path, files: list[str]) -> None:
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


def _validate_target(path: Path) -> list[str]:
    if path.is_symlink() or not path.is_dir():
        raise BuilderFailure("OSWorld target harness must be a directory")
    files: list[str] = []
    total = 0
    for item in sorted(path.rglob("*")):
        relative = item.relative_to(path).as_posix()
        if item.is_symlink():
            raise BuilderFailure("OSWorld target harness may not contain links")
        if item.is_dir():
            if relative != "skills":
                raise BuilderFailure("OSWorld target harness layout differs")
            continue
        parts = PurePosixPath(relative).parts
        if relative != "AGENTS.md" and not (len(parts) == 2 and parts[0] == "skills" and parts[1].endswith(".md")):
            raise BuilderFailure("OSWorld target harness layout differs")
        text = item.read_text(encoding="utf-8")
        total += len(text.encode("utf-8"))
        if parts[0] == "skills":
            header = text.split("\n---\n", 1)[0] if text.startswith("---\n") else ""
            keys = {line.split(":", 1)[0].strip() for line in header.splitlines()[1:] if ":" in line}
            if not {"name", "description"} <= keys:
                raise BuilderFailure("OSWorld target harness skill frontmatter differs")
        files.append(relative)
    if "AGENTS.md" not in files or total > 1 << 20:
        raise BuilderFailure("OSWorld target harness differs")
    return files


def _copy_outer_profile(source: Path, destination: Path) -> list[str]:
    from multivac_rsi.self_iteration import validate_harness

    files = validate_harness(source, runtime="dsh", scope="outer_rsi_agent")
    _copy_files(source, destination, files)
    return files


def _target_manifest(root: Path, files: list[str]) -> dict[str, object]:
    digest = hashlib.sha256()
    total = 0
    for relative in files:
        data = (root / relative).read_bytes()
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(data)
        total += len(data)
    return {"files": files, "size_bytes": total, "sha256": digest.hexdigest()}


def _write_manifest(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _run(config_path: Path) -> int:
    from multivac_rsi.runner.engines import DshHarness

    config = _mapping(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise BuilderFailure("worker config schema differs")
    outer_harness = _absolute_path(config.get("outer_harness"), "outer_harness")
    inner_seed = _absolute_path(config.get("inner_seed"), "inner_seed")
    workdir = _absolute_path(config.get("workdir"), "workdir")
    output = _absolute_path(config.get("output"), "output")
    prompt_path = _absolute_path(config.get("prompt"), "prompt")
    credential_path = _absolute_path(config.get("credential_file"), "credential_file")
    session_id = config.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise BuilderFailure("session_id is required")
    driver = _mapping(config.get("driver"), "driver")
    key_name = driver.get("api_key_env")
    if not isinstance(key_name, str) or not key_name.isidentifier():
        raise BuilderFailure("driver credential environment variable is invalid")
    credential = credential_path.read_text(encoding="utf-8").strip()
    if not credential:
        raise BuilderFailure("scoped driver credential is empty")
    os.environ[key_name] = credential

    profile = workdir / "harness" / "dsh" / "profile"
    target = workdir / "self" / "harness"
    outer_files = _copy_outer_profile(outer_harness, profile)
    _copy_files(inner_seed, target, _validate_target(inner_seed))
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
    files = _validate_target(target)
    _copy_files(target, generated, files)
    _write_manifest(output / "manifest.json", {
        "schema_version": SCHEMA_VERSION, "status": "ok", "turn_status": "ok",
        "outer_profile_files": outer_files, "generated_harness": _target_manifest(generated, files),
    })
    return 0


def _failure_manifest(config_path: Path) -> None:
    try:
        config = _mapping(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
        output = _absolute_path(config.get("output"), "output")
        _write_manifest(output / "manifest.json", {"schema_version": SCHEMA_VERSION, "status": "error", "error_kind": "builder_failed"})
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: outer_harness_worker.py CONFIG.json")
    path = Path(args[0])
    try:
        return _run(path)
    except Exception:
        _failure_manifest(path)
        print(json.dumps({"status": "error", "error_kind": "outer_harness_builder_failed"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
