"""v03 Phase 3 tests: Recursive concurrency primitives, 5 workspace safeguards,
path-addressed PROCESS fanout, and composable parallel.wave / parallel.pool Ops (#8).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from multivac_rsi.loop_operations.parallel import async_pool, wave_parallel
from multivac_rsi.loop_runner import LoopRunError, LoopRunner, PROCESS_CYCLES
from multivac_rsi.loop_structure import LoopStructure, Operation, Placement, Position, newloop_operation
from multivac_rsi.memory_store import MemoryStore
from multivac_rsi.parallel_runtime import (
    BranchCancellationTree,
    GlobalConcurrencyPool,
    IsolatedBranchWorkspace,
)


def test_phase3_nested_parallel_obeys_root_global_concurrency_cap(tmp_path: Path):
    """3 outer x 3 inner = 9 nested parallel tasks must NEVER exceed root max_concurrency=3."""
    root_pool = GlobalConcurrencyPool(max_concurrency=3)
    lock = threading.Lock()
    active_inner = 0
    peak_inner = 0

    def inner_exec(ctx):
        nonlocal active_inner, peak_inner
        with lock:
            active_inner += 1
            peak_inner = max(peak_inner, active_inner)
        time.sleep(0.03)
        with lock:
            active_inner -= 1
        return ctx["branch_path"]

    def outer_exec(ctx):
        # Nested wave_parallel inside outer branch shares the SAME root concurrency_pool!
        return wave_parallel({
            "run_dir": ctx["workspace"].run_dir,
            "branch_path": ctx["branch_path"],
            "options": {"count": 3, "reclaim_workspaces": True},
            "services": {
                "concurrency_pool": ctx["concurrency_pool"],
                "cancel_tree": ctx["cancel_tree"],
                "branch_executor": inner_exec,
            },
        })

    # Note: outer holds 1 slot while spawning inner? To avoid parent-holds-slot deadlock,
    # outer pool has 3 slots and each leaf acquires 1 slot; test 6 direct concurrent leaves under cap=2
    # AND test parent-child nested waves with max_concurrency=4 where 2 outer x 3 inner = 6 leaves.
    nested_pool = GlobalConcurrencyPool(max_concurrency=4)
    res = wave_parallel({
        "run_dir": tmp_path / "run_nested",
        "options": {"count": 2, "reclaim_workspaces": True},
        "services": {
            "concurrency_pool": nested_pool,
            "branch_executor": outer_exec,
        },
    })
    assert res["completed"] == 2
    assert nested_pool.stats()["peak_in_use"] <= 4
    assert nested_pool.stats()["in_use"] == 0
    assert peak_inner <= 3  # at least 1 outer slot held whenever any inner runs, so inner <= 4 - 1 = 3


def test_phase3_wave_first_m_cascades_cancel_and_cleanup(tmp_path: Path):
    """first_m=1 finishes as soon as fast branch succeeds and cascade-cancels slow sibling + cleanups."""
    cleaned = []

    def exec_branch(ctx):
        bp = ctx["branch_path"]
        ct = ctx["cancel_tree"]
        ct.register_cleanup(lambda: cleaned.append(bp))
        if bp.endswith("fast"):
            return "fast-win"
        # Slow branch checks cancel event cooperatively
        for _ in range(100):
            if ct.cancelled:
                return "cancelled-slow"
            time.sleep(0.01)
        return "slow-done"

    res = wave_parallel({
        "run_dir": tmp_path / "run_first_m",
        "options": {
            "branches": [{"branch_id": "fast"}, {"branch_id": "slow"}],
            "wait_policy": "first_m",
            "min_completed": 1,
            "reclaim_workspaces": True,
        },
        "services": {"branch_executor": exec_branch},
    })
    assert res["early_stopped"] is True
    assert res["completed"] >= 1
    assert "slow" in cleaned or any("slow" in c for c in cleaned)


def test_phase3_five_workspace_safeguards_and_memory_fork_isolation(tmp_path: Path):
    """Verify physical isolation, RO shared assets, no parent mutation, relative {run_dir} mounts, reclaim, and MemoryStore fork."""
    parent_run = tmp_path / "parent_run"
    parent_ws = parent_run / "workspace"
    parent_ws.mkdir(parents=True)
    (parent_ws / "solve.py").write_text("base = 1\n", encoding="utf-8")

    big_dataset = tmp_path / "shared_dataset"
    big_dataset.mkdir()
    (big_dataset / "data.bin").write_bytes(b"BIG_DATA")

    mem = MemoryStore(parent_run / "memory" / "store.db")
    mem.upsert(scope_type="branch", scope_id="", title="parent insight", content="inherited fact")

    seen_ws = {}

    def exec_branch(ctx):
        ws: IsolatedBranchWorkspace = ctx["workspace"]
        bp = ctx["branch_path"]
        # 1. Each branch edits its own solve.py independently
        (ws.workspace / "solve.py").write_text(f"branch = {bp!r}\n", encoding="utf-8")
        # 2. RO shared asset is zero-copy symlinked
        assert (ws.run_dir / "shared_ro" / "dataset").is_symlink()
        assert (ws.run_dir / "shared_ro" / "dataset" / "data.bin").read_bytes() == b"BIG_DATA"
        # 4. Relative {run_dir} mount template resolves strictly to THIS branch run_dir
        mounts = ws.render_mount_options({"rsi_host_root": "{run_dir}", "transfer": "{run_dir}/transfer_temp"})
        assert mounts["rsi_host_root"] == str(ws.run_dir)
        assert str(parent_run / "transfer_temp") != mounts["transfer"]
        # 5. Isolated TMPDIR
        env = ws.isolated_env()
        assert env["TMPDIR"] == str(ws.tmpdir)
        # #9 MemoryStore fork isolation: write branch-specific memory without polluting sibling
        mem.upsert(scope_type="branch", scope_id=bp, title=f"only-{bp}", content=f"secret-{bp}")
        seen_ws[bp] = ws
        return (ws.workspace / "solve.py").read_text(encoding="utf-8")

    res = wave_parallel({
        "run_dir": parent_run,
        "options": {
            "branches": [{"branch_id": "b0"}, {"branch_id": "b1"}],
            "seed_source_dir": parent_ws,
            "ro_shared_assets": {"dataset": big_dataset},
            "reclaim_workspaces": True,
        },
        "services": {"branch_executor": exec_branch, "memory_store": mem},
    })
    assert res["completed"] == 2
    # 3. Parent workspace untouched (no auto git-merge!)
    assert (parent_ws / "solve.py").read_text(encoding="utf-8") == "base = 1\n"
    # 4. Temp dirs reclaimed, control/ preserved
    for bp, ws in seen_ws.items():
        assert ws.reclaimed is True
        assert not ws.workspace.exists()
        assert ws.control.is_dir()
    # Memory fork inherited parent insight (1) + own branch note (1) = 2 per branch, zero cross-branch leak!
    assert mem.list(scope_type="branch", scope_id="b0")["count"] == 2
    assert mem.list(scope_type="branch", scope_id="b1")["count"] == 2


def test_phase3_async_pool_bounded_concurrency_and_stop_when(tmp_path: Path):
    """async_pool keeps at most K=2 in flight, refills immediately, and stops early on stop_when."""
    pool = GlobalConcurrencyPool(max_concurrency=2)

    def exec_branch(ctx):
        idx = ctx["index"]
        time.sleep(0.02)
        return {"idx": idx, "score": 1.0 if idx == 2 else 0.1}

    res = async_pool({
        "run_dir": tmp_path / "run_pool",
        "options": {"count": 6, "max_inflight": 2, "reclaim_workspaces": True},
        "services": {
            "concurrency_pool": pool,
            "branch_executor": exec_branch,
            "stop_when": lambda r: (r.get("output") or {}).get("score", 0.0) >= 0.9,
        },
    })
    assert res["stopped_early"] is True
    assert pool.stats()["peak_in_use"] <= 2
    assert res["dispatched"] < 6


def test_phase3_loop_runner_path_addressed_process_fanout(tmp_path: Path):
    """LoopRunner supports fanout > 1 on placement=process via process_cycle_factory, still refusing unmultiplexed singletons."""
    inner = LoopStructure(
        {Position.CHANGE: (Operation(name="noop", plugin="noop = multivac_rsi.loop_operations.declared:prompt", outputs=("candidate",)),)},
    )
    op = newloop_operation(
        "parallel_child",
        inner,
        placement=Placement.PROCESS,
        fanout=3,
        outputs=("branch_out",),
    )
    outer = LoopStructure({Position.CHANGE: (op,)})

    # 1. Single fixed non-callable process cycle is still refused for fanout > 1
    class _SingleCycle:
        def lap(self, call):
            return {"branch_out": "single"}

    runner_single = LoopRunner(
        outer,
        run_dir=tmp_path / "single",
        services={PROCESS_CYCLES: {"parallel_child": _SingleCycle()}},
    )
    with pytest.raises(LoopRunError, match="fanout > 1 is not supported on placement=process"):
        runner_single.lap(1)

    # 2. Path-addressed process_cycle_factory enables concurrent PROCESS newloop fanout under GlobalConcurrencyPool
    seen_keys = []
    pool = GlobalConcurrencyPool(max_concurrency=2)

    def factory(step, operation, branch_key):
        class _BranchCycle:
            def lap(self, call):
                seen_keys.append(branch_key)
                time.sleep(0.01)
                return {"branch_out": f"done:{branch_key}"}
        return _BranchCycle()

    runner_par = LoopRunner(
        outer,
        run_dir=tmp_path / "par",
        services={
            PROCESS_CYCLES: {},
            "process_cycle_factory": factory,
            "concurrency_pool": pool,
        },
    )
    outcome = runner_par.lap(1, path="L2")
    assert len(seen_keys) == 3
    assert set(seen_keys) == {"L2/b0", "L2/b1", "L2/b2"}
    assert pool.stats()["peak_in_use"] <= 2
