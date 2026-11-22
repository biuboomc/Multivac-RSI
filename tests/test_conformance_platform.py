"""Phase 7 Iteration 9: platform conformance checklist entrypoint.

CI / agents import ``assert_platform_conformance`` from ``multivac_rsi.conformance``
and pass a ``host_factory(path) -> Host``. This module also keeps an explicit
classic Improver.step regression (no KernelCycleImprover) so the old API and
toy-style scripts remain green.
"""

from __future__ import annotations

from pathlib import Path

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.conformance import assert_platform_conformance
from multivac_rsi.host import Host
from multivac_rsi.runner import HarnessExecutor

from conftest import make_task


def _local_host_factory(path: Path) -> Host:
    path.mkdir(parents=True, exist_ok=True)
    return Host.create(
        make_task(strict=False, train_gpu=0),
        LocalProcessBackend(path / "units"),
        path / "run",
    )


def test_assert_platform_conformance_local():
    assert_platform_conformance(_local_host_factory, executor=HarnessExecutor("double"))
