"""Build one OpenClaw target harness under an outer DSH profile.

This program runs only in a Host-owned ``worker`` lease. It installs the
evaluated outer profile, copies a fixed OpenClaw seed into ``self/harness``,
and executes one DSH turn, returning only the validated generated target
harness and a value-free manifest.
"""
from __future__ import annotations

import multivac_rsi  # noqa: F401  -- activates plugins/*/src on sys.path

from multivac_rsi_evals_harness_support.outer_harness_base import (
    BuilderFailure,
    OuterHarnessWorkerConfig,
    copy_files as _copy_files,
    copy_outer_profile as _copy_outer_profile,
    run_outer_worker,
    worker_main,
    write_manifest as _write_manifest,
)

SCHEMA_VERSION = "multivac_rsi.wildclawbench.outer-builder.v1"


def _harness():
    """The package's harness layout: a sibling module here, or shipped beside this file on the worker."""
    try:
        from . import openclaw_harness
    except ImportError:
        import openclaw_harness
    return openclaw_harness


def _validate_openclaw(path):
    return _harness().validate_openclaw_harness(path)


def _openclaw_manifest(root, _files):
    return _harness().openclaw_harness_manifest(root)


_WORKER_CONFIG = OuterHarnessWorkerConfig(
    schema_version=SCHEMA_VERSION,
    subject="OpenClaw target",
    validate_target=_validate_openclaw,
    manifest_builder=_openclaw_manifest,
)


def _run(config_path):
    from pathlib import Path
    return run_outer_worker(Path(config_path), worker_config=_WORKER_CONFIG)


def main(argv: list[str] | None = None) -> int:
    return worker_main(argv, worker_config=_WORKER_CONFIG)


if __name__ == "__main__":
    raise SystemExit(main())
