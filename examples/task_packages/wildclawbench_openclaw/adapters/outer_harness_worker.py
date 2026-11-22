"""Build one OpenClaw target harness under an outer DSH profile.

This program runs only in a Host-owned ``worker`` lease.  It deliberately has
one job: install the evaluated outer profile, copy a fixed OpenClaw seed into
``self/harness``, and execute exactly one DSH turn.  The only material it
returns is the validated generated target harness and a value-free manifest.

The Host supplies a short-lived scoped model credential in a mode-0600 file.
It is read into the process environment for DSH and never appears in argv,
the configuration JSON, the manifest, or this program's stdout.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
from typing import Mapping


SCHEMA_VERSION = "multivac_rsi.wildclawbench.outer-builder.v1"


class BuilderFailure(RuntimeError):
    """A deliberately non-diagnostic worker failure.

    Model output and provider error text are not safe worker outputs.  The
    Host observes only this fixed category and keeps normal evaluator evidence
    private.
    """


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
    """Copy only a validator-approved flat list, never a whole mutable tree."""
    if destination.exists():
        raise BuilderFailure("worker destination already exists")
    destination.mkdir(parents=True)
    for relative in files:
        safe = PurePosixPath(relative)
        if safe.is_absolute() or ".." in safe.parts:
            raise BuilderFailure("validator returned an unsafe path")
        origin, target = source / relative, destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)


def _copy_outer_profile(source: Path, destination: Path) -> list[str]:
    from multivac_rsi.self_iteration import validate_harness

    files = validate_harness(source, runtime="dsh", scope="outer_rsi_agent")
    _copy_files(source, destination, files)
    return files


def _harness():
    """The package's harness layout: a sibling module here, or shipped beside this file on the worker."""
    try:
        from . import openclaw_harness
    except ImportError:
        import openclaw_harness
    return openclaw_harness


def _copy_openclaw_harness(source: Path, destination: Path) -> list[str]:
    validate_openclaw_harness = _harness().validate_openclaw_harness

    files = validate_openclaw_harness(source)
    _copy_files(source, destination, files)
    return files


def _write_manifest(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _run(config_path: Path) -> int:
    openclaw_harness_manifest = _harness().openclaw_harness_manifest
    from multivac_rsi.runner.engines import DshHarness

    config = _mapping(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise BuilderFailure("worker config schema differs")
    outer_harness = _absolute_path(config.get("outer_harness"), "outer_harness")
    inner_seed = _absolute_path(config.get("inner_seed"), "inner_seed")
    workdir = _absolute_path(config.get("workdir"), "workdir")
    output = _absolute_path(config.get("output"), "output")
    prompt_path = _absolute_path(config.get("prompt"), "prompt")
    session_id = config.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise BuilderFailure("session_id is required")
    driver = _mapping(config.get("driver"), "driver")
    key_name = driver.get("api_key_env")
    if not isinstance(key_name, str) or not key_name or not key_name.isidentifier():
        raise BuilderFailure("driver credential environment variable is invalid")
    credential_path = _absolute_path(config.get("credential_file"), "credential_file")
    credential = credential_path.read_text(encoding="utf-8").strip()
    if not credential:
        raise BuilderFailure("scoped driver credential is empty")
    # The credential is scoped to the builder's one Host proxy and is never
    # forwarded to the generated target harness.
    os.environ[key_name] = credential

    profile = workdir / "harness" / "dsh" / "profile"
    target = workdir / "self" / "harness"
    outer_files = _copy_outer_profile(outer_harness, profile)
    _copy_openclaw_harness(inner_seed, target)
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
        # Never serialize result.error or the final model response: either can
        # contain provider text and neither is part of the evaluation artifact.
        raise BuilderFailure("outer DSH turn did not complete")

    generated = output / "generated_harness"
    _copy_openclaw_harness(target, generated)
    target_manifest = openclaw_harness_manifest(generated)
    _write_manifest(
        output / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "ok",
            "turn_status": "ok",
            "outer_profile_files": outer_files,
            "generated_harness": target_manifest,
        },
    )
    return 0


def _failure_manifest(config_path: Path) -> None:
    """Best-effort fixed failure receipt; never include exception text."""
    try:
        config = _mapping(json.loads(config_path.read_text(encoding="utf-8")), "worker config")
        output = _absolute_path(config.get("output"), "output")
        _write_manifest(
            output / "manifest.json",
            {"schema_version": SCHEMA_VERSION, "status": "error", "error_kind": "builder_failed"},
        )
    except Exception:  # noqa: BLE001 - no diagnostic material crosses the boundary.
        pass


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: outer_harness_worker.py CONFIG.json")
    config_path = Path(args[0])
    try:
        return _run(config_path)
    except Exception:  # noqa: BLE001 - see BuilderFailure's confidentiality contract.
        _failure_manifest(config_path)
        print(json.dumps({"status": "error", "error_kind": "outer_harness_builder_failed"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
