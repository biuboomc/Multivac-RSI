"""Build one OSWorld target harness under an evaluated outer DSH profile.

This worker returns a validated harness plus a structural manifest only. It
never serializes a model completion, task instruction, screenshot or scoped
credential into worker output.
"""
from __future__ import annotations

import multivac_rsi  # noqa: F401  -- activates plugins/*/src on sys.path

from multivac_rsi_evals_harness_support.outer_harness_base import (
    BuilderFailure,
    OuterHarnessWorkerConfig,
    copy_files as _copy_files,
    copy_outer_profile as _copy_outer_profile,
    target_manifest as _target_manifest,
    validate_dsh_target,
    run_outer_worker,
    worker_main,
    write_manifest as _write_manifest,
)

SCHEMA_VERSION = "multivac_rsi.osworld.outer-builder.v1"


def _validate_target(path):
    return validate_dsh_target(path, subject="OSWorld target")


_WORKER_CONFIG = OuterHarnessWorkerConfig(
    schema_version=SCHEMA_VERSION,
    subject="OSWorld target",
    validate_target=_validate_target,
    manifest_builder=_target_manifest,
)


def _run(config_path):
    from pathlib import Path
    return run_outer_worker(Path(config_path), worker_config=_WORKER_CONFIG)


def main(argv: list[str] | None = None) -> int:
    return worker_main(argv, worker_config=_WORKER_CONFIG)


if __name__ == "__main__":
    raise SystemExit(main())
