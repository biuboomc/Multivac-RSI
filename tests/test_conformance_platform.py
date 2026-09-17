"""Phase 7 Iteration 9: platform conformance checklist entrypoint.

CI / agents import ``assert_platform_conformance`` from ``rsiplat.conformance``
and pass a ``host_factory(path) -> Host``. This module also keeps an explicit
classic Improver.step regression (no KernelCycleImprover) so the old API and
toy-style scripts remain green.
"""

from __future__ import annotations

from pathlib import Path

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.conformance import assert_platform_conformance
from rsiplat.host import Host
from rsiplat.loop import InnerLoop

from conftest import make_task


def _local_host_factory(path: Path) -> Host:
    path.mkdir(parents=True, exist_ok=True)
    return Host.create(
        make_task(strict=False, train_gpu=0),
        LocalProcessBackend(path / "units"),
        path / "run",
    )


def test_assert_platform_conformance_local():
    assert_platform_conformance(_local_host_factory)


def test_classic_improver_step_without_kernel_cycle(tmp_path: Path):
    """Toy / legacy Improver.step callback — not KernelCycleImprover."""
    host = _local_host_factory(tmp_path / "classic")
    seen: list[int] = []

    class ClassicImprover:
        def step(self, ctx, i: int) -> bool:
            seen.append(i)
            # Agent-visible surface still works for host-owned optional helpers.
            assert ctx.artifacts is not None
            assert ctx.archive is not None
            assert ctx.budget is not None
            return i < 1  # two steps then stop

    report = InnerLoop(host, ClassicImprover(), max_steps=5).run()
    assert report.stop_reason == "improver"
    assert report.errors == 0
    assert seen == [0, 1]
    host.close()
