"""Platform conformance checklist (Phase 7).

Agents and CI can call ``assert_platform_conformance(host_factory, executor=...)`` to verify
that a Host wiring supports:

* ``WorkContainer`` lifecycle (start / exec / close)
* ``WorkplaceInitializer`` bootstrap layout
* ``TargetCatalog`` / ``TargetDescriptor`` capability filtering
* a supplied Execute block driving ThreeBlockKernel (no default research
  planner or built-in harness)

Backend-level adapter checks remain in ``tests/conformance/test_backend_conformance.py``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable

from multivac_rsi.host import Host
from multivac_rsi.initialization import CHECKS_REL, INVENTORY_REL
from multivac_rsi.kernel import ThreeBlockKernel
from multivac_rsi.runner import (
    ImprovementPlan,
    Observation,
)
from multivac_rsi.runner.loop_exec import PassThroughObserver
from multivac_rsi.targets import (
    TargetCatalog,
    TargetDescriptor,
    TargetMode,
    TargetScope,
    select_viable_targets,
)
from multivac_rsi.workcontainer import WorkContainer, WorkContainerSpec

HostFactory = Callable[[Path], Host]


class Reflector:
    def reflect_improve(self, ctx, observation):
        return observation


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


def assert_three_block_kernel_cycle(host: Host, executor) -> None:
    """The supplied Execute block completes one typed kernel cycle."""
    ctx = host.agent_context()
    kernel = ThreeBlockKernel(executor, PassThroughObserver(), Reflector())
    cycle = kernel.run_once(ctx, "conformance-ping")
    assert cycle.execution.status == "ok"





def assert_platform_conformance(host_factory: HostFactory, *, executor) -> None:
    """Run the Phase 7 platform checklist against ``host_factory(path) -> Host``.

    The factory must return a fresh ``Host`` rooted under ``path`` (run dir /
    units). Callers close the host; this function closes hosts it creates.
    """
    assert_target_capabilities()

    # Fresh hosts per section so workplace bootstrap and work-container leases
    # do not interfere with each other.
    with tempfile.TemporaryDirectory(prefix="multivac-rsi-conform-") as td:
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
            assert_three_block_kernel_cycle(host_k, executor)
        finally:
            host_k.close()
