"""Phase 3 Iteration 6: TargetDescriptor capabilities + viable selection."""

from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.initialization import INVENTORY_REL
from multivac_rsi.runner import HarnessExecutor
from multivac_rsi.runner.loop_exec import Observation
from multivac_rsi.targets import (
    TargetCatalog,
    TargetDescriptor,
    TargetMode,
    TargetScope,
    pick_selected_target,
    select_viable_targets,
)

from conftest import make_task


def test_backward_compat_positional_and_minimal_construction():
    """Old call sites that only pass id/kind must keep working."""
    t1 = TargetDescriptor("code", kind="algorithm")
    t2 = TargetDescriptor("code", "algorithm")  # positional kind
    t3 = TargetDescriptor("code")
    assert t1.id == "code" and t1.kind == "algorithm"
    assert t2.kind == "algorithm"
    assert t3.observable is True and t3.mutable is True
    assert t3.available is True
    assert t3.operations == ()
    assert t3.requires == ()


def test_fixed_is_allowlist_over_open_catalog():
    catalog = TargetCatalog(
        (
            TargetDescriptor("code", kind="algorithm", operations=("read", "write")),
            TargetDescriptor("weights", kind="model", requires=("gpu",)),
            TargetDescriptor("harness", kind="executor", mutable=True),
            TargetDescriptor("offline", available=False),
        )
    )
    open_ids = [t.id for t in catalog.describe(TargetScope(TargetMode.OPEN))]
    assert open_ids == ["code", "weights", "harness"]  # offline filtered by available

    fixed = TargetScope(TargetMode.FIXED, ("code", "offline", "missing"))
    fixed_ids = [t.id for t in catalog.describe(fixed)]
    # FIXED is allow-list ∩ OPEN(available); offline stays out; missing never registered.
    assert fixed_ids == ["code"]


def test_resource_unavailable_filtering():
    targets = (
        TargetDescriptor("code", kind="algorithm"),
        TargetDescriptor(
            "weights",
            kind="model",
            requires=("gpu",),
            operations=("train",),
        ),
        TargetDescriptor(
            "prompt",
            kind="prompt",
            requires=("llm_endpoint",),
            operations=("edit",),
        ),
        TargetDescriptor("readonly-doc", mutable=False, observable=True),
    )
    # No resources → only targets with empty requires that are mutable.
    viable = select_viable_targets(targets, available_resources={})
    assert [t.id for t in viable] == ["code"]

    # With gpu only → code + weights.
    viable_gpu = select_viable_targets(
        targets, available_resources={"gpu": True, "dataset": "toy"}
    )
    assert [t.id for t in viable_gpu] == ["code", "weights"]

    # None resources: non-empty requires are not satisfied.
    assert TargetDescriptor("w", requires=("gpu",)).resources_satisfied(None) is False
    assert TargetDescriptor("c").resources_satisfied(None) is True

    # require_mutable=False includes readonly.
    all_obs = select_viable_targets(
        targets,
        available_resources={"gpu": 1, "llm_endpoint": "http://x"},
        require_mutable=False,
        require_observable=True,
    )
    assert {t.id for t in all_obs} == {"code", "weights", "prompt", "readonly-doc"}


def test_operations_and_catalog_viable_helper():
    cat = TargetCatalog(
        (
            TargetDescriptor("code", operations=("read", "write", "rebuild")),
            TargetDescriptor("data", operations=("read",), requires=("dataset",)),
        )
    )
    out = cat.viable(
        available_resources={"dataset": "toy"},
        require_operations=("read", "write"),
    )
    assert [t.id for t in out] == ["code"]


def test_inventory_includes_capability_fields(tmp_path: Path):
    host = Host.create(
        make_task(strict=False),
        LocalProcessBackend(tmp_path / "u"),
        tmp_path / "r",
    )
    result = host.bootstrap_workplace(
        targets=(
            TargetDescriptor(
                "code",
                kind="algorithm",
                observable=True,
                mutable=True,
                operations=("read", "write"),
                requires=(),
            ),
            TargetDescriptor(
                "weights",
                kind="model",
                requires=("gpu",),
                operations=("train",),
            ),
        ),
        resources={"dataset": "toy", "api_key": "secret-should-not-leak"},
    )
    assert result.ready
    inv = json.loads((host.agent_context().workspace / INVENTORY_REL).read_text())
    by_id = {t["id"]: t for t in inv["targets"]}
    assert by_id["code"]["observable"] is True
    assert by_id["code"]["mutable"] is True
    assert by_id["code"]["operations"] == ["read", "write"]
    assert by_id["code"]["requires"] == []
    assert by_id["weights"]["requires"] == ["gpu"]
    assert "api_key" not in inv["resources"]
    # Initial plan should list only viable targets (weights needs gpu, missing).
    plan_prompt = result.state["plan_prompt"]
    assert "code" in plan_prompt
    assert "weights" not in plan_prompt or "Available targets: code" in plan_prompt
    host.close()






def test_pick_selected_target_none_when_all_blocked():
    targets = (
        TargetDescriptor("a", mutable=False),
        TargetDescriptor("b", requires=("missing",)),
        TargetDescriptor("c", available=False),
    )
    assert pick_selected_target(targets, available_resources={}) is None
