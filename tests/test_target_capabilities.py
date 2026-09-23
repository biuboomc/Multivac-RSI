"""Phase 3 Iteration 6: TargetDescriptor capabilities + viable selection."""

from __future__ import annotations

import json
from pathlib import Path

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host
from rsiplat.initialization import INVENTORY_REL
from rsiplat.loop import InnerLoop
from rsiplat.runner import HarnessExecutor, KernelCycleImprover
from rsiplat.runner.legacy_improve import TemplatePlanImprover
from rsiplat.runner.loop_exec import Observation
from rsiplat.targets import (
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


def test_template_plan_mentions_selected_target(tmp_path: Path):
    host = Host.create(
        make_task(strict=False),
        LocalProcessBackend(tmp_path / "u"),
        tmp_path / "r",
    )
    host.bootstrap_workplace(
        targets=(
            TargetDescriptor("code", kind="algorithm", operations=("write",)),
            TargetDescriptor("rsi-process", kind="rsi", mutable=True),
        ),
    )
    ctx = host.agent_context()
    improver = TemplatePlanImprover(use_history=False)
    obs = Observation(execution={"ok": True}, summary="smoke", ok=True)
    plan = improver.reflect_improve(ctx, obs)
    assert plan.meta.get("selected_target") == "code"  # first viable, deterministic
    assert "Selected improvement target: code" in plan.prompt
    assert plan.meta.get("heval_requested") is False
    host.close()


def test_kernel_cycle_improve_meta_selected_target(tmp_path: Path):
    from rsiplat.initialization import WorkplaceInitializer

    host = Host.create(
        make_task(strict=False),
        LocalProcessBackend(tmp_path / "u"),
        tmp_path / "r",
    )
    improver = KernelCycleImprover(executor=HarnessExecutor("stub"))
    report = InnerLoop(
        host,
        improver,
        max_steps=1,
        initializer=WorkplaceInitializer(),
        targets=(TargetDescriptor("harness", kind="executor"),),
    ).run()
    assert report.steps == 1
    assert improver.last is not None
    # After one cycle, TemplatePlanImprover stamps selected_target.
    assert improver.last.improvement.meta.get("selected_target") == "harness"
    improver.stop()
    host.close()


def test_pick_selected_target_none_when_all_blocked():
    targets = (
        TargetDescriptor("a", mutable=False),
        TargetDescriptor("b", requires=("missing",)),
        TargetDescriptor("c", available=False),
    )
    assert pick_selected_target(targets, available_resources={}) is None
