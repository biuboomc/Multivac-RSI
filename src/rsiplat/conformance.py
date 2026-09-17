"""Platform conformance checklist (Phase 7).

Agents and CI can call ``assert_platform_conformance(host_factory)`` to verify
that a Host wiring supports:

* ``WorkContainer`` lifecycle (start / exec / close)
* ``WorkplaceInitializer`` bootstrap layout
* ``TargetCatalog`` / ``TargetDescriptor`` capability filtering
* ``ThreeBlockKernel`` / ``KernelCycleImprover`` one-cycle path
* classic ``Improver.step`` without ``KernelCycleImprover`` (toy / legacy API)

Backend-level adapter checks remain in ``tests/conformance/test_backend_conformance.py``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable

from rsiplat.host import Host
from rsiplat.initialization import CHECKS_REL, INVENTORY_REL
from rsiplat.kernel import ThreeBlockKernel
from rsiplat.loop import InnerLoop
from rsiplat.runner import (
    HarnessExecutor,
    ImprovementPlan,
    KernelCycleImprover,
    Observation,
)
from rsiplat.runner.loop_exec import NextPlanImprover, PassThroughObserver
from rsiplat.targets import (
    TargetCatalog,
    TargetDescriptor,
    TargetMode,
    TargetScope,
    select_viable_targets,
)
from rsiplat.workcontainer import WorkContainer, WorkContainerSpec

HostFactory = Callable[[Path], Host]


def assert_work_container(host: Host) -> None:
    """WorkContainer starts, execs, and closes without exposing backend handles."""
    work = WorkContainer(host.agent_context().compute, WorkContainerSpec(timeout_s=120, label="conformance"))
    work.start()
    assert work.ready, "work container must become ready"
    assert work.lease_id is not None
    result = work.exec(["python", "-c", "print('wc-ok')"], timeout_s=30)
    assert result.ok and "wc-ok" in result.stdout
    receipt = work.close()
    assert receipt is not None
    assert not work.ready


def assert_workplace_initializer(host: Host) -> None:
    """WorkplaceInitializer seeds inventory/checks without HEVAL or secret leak."""
    result = host.bootstrap_workplace(
        targets=(TargetDescriptor("code", kind="algorithm"),),
        features=("image.build",),
        resources={"dataset": "toy"},
    )
    assert result.ready is True
    assert result.state.get("heval_requested") is False
    ws = host.agent_context().workspace
    inv_path = ws / INVENTORY_REL
    assert inv_path.is_file()
    assert (ws / CHECKS_REL).is_file()
    inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    assert inventory.get("heval_requested") is False
    blob = inv_path.read_text(encoding="utf-8")
    assert "sk-" not in blob


def assert_target_capabilities() -> None:
    """TargetCatalog OPEN/FIXED + capability/resource filtering."""
    catalog = TargetCatalog(
        (
            TargetDescriptor("code", kind="algorithm", operations=("read", "write")),
            TargetDescriptor("weights", kind="model", requires=("gpu",), operations=("train",)),
            TargetDescriptor("offline", available=False),
        )
    )
    open_ids = [t.id for t in catalog.describe(TargetScope(TargetMode.OPEN))]
    assert open_ids == ["code", "weights"]
    fixed_ids = [t.id for t in catalog.describe(TargetScope(TargetMode.FIXED, ("code", "offline")))]
    assert fixed_ids == ["code"]
    viable = select_viable_targets(catalog.describe(TargetScope(TargetMode.OPEN)), available_resources={})
    assert [t.id for t in viable] == ["code"]
    viable_gpu = select_viable_targets(
        catalog.describe(TargetScope(TargetMode.OPEN)), available_resources={"gpu": True}
    )
    assert {t.id for t in viable_gpu} == {"code", "weights"}


def assert_three_block_kernel_cycle(host: Host) -> None:
    """ThreeBlockKernel + KernelCycleImprover complete one typed cycle."""
    ctx = host.agent_context()
    kernel = ThreeBlockKernel(HarnessExecutor("stub"), PassThroughObserver(), NextPlanImprover())
    cycle = kernel.run_once(ctx, "conformance-ping")
    assert cycle.execution.status == "ok"

    improver = KernelCycleImprover(executor=HarnessExecutor("stub"))
    try:
        cont = improver.step(ctx, 0)
        assert cont is True or cont is False
        assert improver.last is not None
        assert improver.last.execution.status == "ok"
        assert isinstance(improver.last.observation, Observation)
        assert isinstance(improver.last.improvement, ImprovementPlan)
    finally:
        improver.stop()


def assert_classic_improver_api(host: Host) -> None:
    """Legacy Improver.step callback still drives InnerLoop (no KernelCycleImprover)."""
    events: list[str] = []

    class ClassicImprover:
        def step(self, ctx, i: int) -> bool:
            events.append(f"step-{i}")
            _ = ctx.workspace  # agent context remains usable
            return False  # stop after one step

    report = InnerLoop(host, ClassicImprover(), max_steps=3).run()
    assert report.stop_reason == "improver"
    assert report.steps == 1 and report.errors == 0
    assert events == ["step-0"]


def assert_platform_conformance(host_factory: HostFactory) -> None:
    """Run the Phase 7 platform checklist against ``host_factory(path) -> Host``.

    The factory must return a fresh ``Host`` rooted under ``path`` (run dir /
    units). Callers close the host; this function closes hosts it creates.
    """
    assert_target_capabilities()

    # Fresh hosts per section so workplace bootstrap and work-container leases
    # do not interfere with each other.
    with tempfile.TemporaryDirectory(prefix="rsiplat-conform-") as td:
        root = Path(td)

        host_wc = host_factory(root / "wc")
        try:
            assert_work_container(host_wc)
        finally:
            host_wc.close()

        host_init = host_factory(root / "init")
        try:
            assert_workplace_initializer(host_init)
        finally:
            host_init.close()

        host_k = host_factory(root / "kernel")
        try:
            assert_three_block_kernel_cycle(host_k)
        finally:
            host_k.close()

        host_classic = host_factory(root / "classic")
        try:
            assert_classic_improver_api(host_classic)
        finally:
            host_classic.close()
