"""Phase 2 Iteration 4: WorkplaceInitializer + InnerLoop wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Role
from rsiplat.host import Host
from rsiplat.initialization import (
    CHECKS_REL,
    CYCLES_REL,
    INITIAL_PLAN_REL,
    INVENTORY_REL,
    WorkplaceInitializer,
    default_workplace_initializer,
)
from rsiplat.loop import InnerLoop
from rsiplat.runner import HarnessExecutor, KernelCycleImprover
from rsiplat.targets import TargetDescriptor

from conftest import make_task


def _host(tmp_path: Path, *, secrets: dict | None = None) -> Host:
    return Host.create(
        make_task(strict=False),
        LocalProcessBackend(tmp_path / "u"),
        tmp_path / "r",
        secrets=secrets,
    )


def test_init_creates_checks_and_inventory(tmp_path: Path):
    host = _host(tmp_path)
    result = host.bootstrap_workplace(
        targets=(TargetDescriptor("code", kind="algorithm"),),
        features=("image.build",),
        resources={"dataset": "toy", "api_key": "should-not-appear"},
    )
    assert result.ready is True
    assert result.state.get("heval_requested") is False
    assert "plan_prompt" in result.state
    assert isinstance(result.state["plan_prompt"], str)
    assert result.state["plan_prompt"]

    ws = host.agent_context().workspace
    inv_path = ws / INVENTORY_REL
    checks_path = ws / CHECKS_REL
    plan_path = ws / INITIAL_PLAN_REL
    assert inv_path.is_file()
    assert checks_path.is_file()
    assert plan_path.is_file()
    assert (ws / CYCLES_REL).is_file()

    inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    assert inventory["heval_requested"] is False
    assert any(t["id"] == "code" for t in inventory["targets"])
    assert "image.build" in inventory["features"]
    assert "api_key" not in inventory.get("resources", {})
    # No secret-looking values leaked into inventory JSON.
    blob = inv_path.read_text(encoding="utf-8")
    assert "should-not-appear" not in blob
    assert "sk-" not in blob

    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    assert isinstance(checks, list) and checks
    assert checks[0]["name"] == "python-compile"
    assert "compileall" in checks[0]["argv"]

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert "prompt" in plan and (".rsi/inventory.json" in plan["prompt"] or "free exploration" in plan["prompt"].lower() or "Workplace initialized" in plan["prompt"] or "Workplace initialized" in plan["prompt"])
    assert host.last_init_result is result
    host.close()


def test_inner_loop_with_initializer_runs_at_least_one_step(tmp_path: Path):
    host = _host(tmp_path)
    improver = KernelCycleImprover(executor=HarnessExecutor("stub"))
    rep = InnerLoop(
        host,
        improver,
        max_steps=2,
        initializer=default_workplace_initializer(),
        targets=(TargetDescriptor("code", kind="algorithm"),),
    ).run()
    assert rep.steps >= 1
    assert rep.errors == 0
    assert improver.last is not None
    ws = host.agent_context().workspace
    assert (ws / INVENTORY_REL).is_file()
    assert (ws / CHECKS_REL).is_file()
    assert (ws / INITIAL_PLAN_REL).is_file()
    records_path = ws / CYCLES_REL
    assert records_path.is_file()
    # At least one cycle line after steps (not just the empty seed).
    lines = [ln for ln in records_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1
    improver.stop()
    host.close()

    # Dedicated 1-step run to assert seed lands in execute echo.
    host2 = _host(tmp_path / "run2")
    improver2 = KernelCycleImprover(executor=HarnessExecutor("stub"))
    rep2 = InnerLoop(
        host2,
        improver2,
        max_steps=1,
        initializer=WorkplaceInitializer(),
    ).run()
    assert rep2.steps == 1
    assert improver2.last is not None
    # First execute user message must carry opening brief (hard step) naming inventory.
    msgs = improver2.last.execution.messages
    user = next(m.content for m in msgs if m.role == "user")
    assert ".rsi/inventory.json" in user
    assert "opening brief" in user.lower() or "free exploration" in user.lower()
    improver2.stop()
    host2.close()


def test_workplace_init_does_not_request_heval(tmp_path: Path):
    host = _host(tmp_path, secrets={"AGENT_LLM_KEY": "sk-secret-value"})
    result = host.bootstrap_workplace()
    assert result.ready
    assert result.state.get("heval_requested") is False
    ctx = host.agent_context()
    with pytest.raises(LeaseRejected):
        ctx.compute.request(LeaseSpec(role=Role.HEVAL, image="x", timeout_s=10))
    # Secrets must not appear in workplace files.
    ws = ctx.workspace
    for rel in (INVENTORY_REL, CHECKS_REL, INITIAL_PLAN_REL, CYCLES_REL):
        text = (ws / rel).read_text(encoding="utf-8")
        assert "sk-secret-value" not in text
        assert "AGENT_LLM_KEY" not in text
    # Work-container lease may still be active; HEVAL must never have been requested.
    improver = KernelCycleImprover(executor=HarnessExecutor("stub"))
    assert improver.step(ctx, 0) is True
    assert improver.last.observation.meta.get("heval_requested") is False
    improver.stop()
    host.close()


def test_idempotent_reinit_does_not_clobber_cycles(tmp_path: Path):
    host = _host(tmp_path)
    init = WorkplaceInitializer()
    # First bootstrap via Host (opens work container once).
    result1 = host.initialize_agent(init, targets=(TargetDescriptor("code", "algorithm"),))
    assert result1.ready
    ws = host.agent_context().workspace
    cycles = ws / CYCLES_REL
    # Pretend a prior cycle was recorded.
    sentinel = json.dumps({"cycle": 0, "ok": True, "summary": "sentinel-keep-me"}, separators=(",", ":"))
    cycles.write_text(sentinel + "\n", encoding="utf-8")
    prior = cycles.read_text(encoding="utf-8")

    # Custom checks must not be overwritten on re-init of the *initializer*.
    custom = [{"name": "custom-alive", "argv": ["python", "-c", "print('custom')"], "timeout_s": 10}]
    (ws / CHECKS_REL).write_text(json.dumps(custom), encoding="utf-8")

    # Re-run initializer directly (Host refuses a second initialize_agent).
    work = host.agent_context().work
    assert work is not None
    result2 = init.initialize(host.agent_context(), work)
    assert result2.ready
    assert result2.state.get("checks_written") is False

    assert cycles.read_text(encoding="utf-8") == prior
    assert "sentinel-keep-me" in cycles.read_text(encoding="utf-8")

    checks = json.loads((ws / CHECKS_REL).read_text(encoding="utf-8"))
    assert checks[0]["name"] == "custom-alive"

    # Inventory may refresh; cycles must stay.
    assert (ws / INVENTORY_REL).is_file()
    host.close()


def test_noop_initializer_still_works(tmp_path: Path):
    from rsiplat.initialization import NoopInitializer

    host = _host(tmp_path)
    result = host.initialize_agent(NoopInitializer())
    assert result.ready
    assert result.note == "no-op bootstrap"
    # No workplace files required from noop.
    host.close()


def test_default_workplace_initializer_factory():
    a = default_workplace_initializer()
    b = default_workplace_initializer()
    assert isinstance(a, WorkplaceInitializer)
    assert a is not b
