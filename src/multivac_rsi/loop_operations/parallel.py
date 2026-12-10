"""Standard composable parallel Ops for the 6-position LoopStructure (#8).

Both Ops compose freely with ``newloop`` and ``panel.deliberate`` and share:
- Root ``GlobalConcurrencyPool`` (prevents nested multiplicative blowup)
- ``BranchCancellationTree`` (orphan-free cascade cancel on early-stop/timeout)
- ``IsolatedBranchWorkspace`` (5 workspace safeguards; no auto git-merge)
- Optional ``MemoryStore.fork_branch`` Copy-on-Write inheritance
"""
from __future__ import annotations

import queue
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any, Callable, Mapping, Sequence

from multivac_rsi.parallel_runtime import (
    BranchCancellationTree,
    BranchCancelledError,
    GlobalConcurrencyPool,
    IsolatedBranchWorkspace,
    partition_branch_budgets,
)


def _branch_specs(call: Mapping[str, Any]) -> list[dict[str, Any]]:
    options = call.get("options") or {}
    inputs = call.get("inputs") or {}
    raw = inputs.get("branches") or options.get("branches")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [dict(item) if isinstance(item, Mapping) else {"brief": str(item)} for item in raw]
    count = int(options.get("count") or options.get("fanout") or 1)
    if count < 1:
        raise ValueError("parallel op requires count >= 1 or non-empty branches")
    return [{"branch_id": f"b{i}"} for i in range(count)]


def _parent_branch_path(call: Mapping[str, Any]) -> str:
    step = call.get("step")
    path = str(getattr(step, "path", "") or call.get("branch_path") or "").strip()
    return path


def _child_branch_path(parent: str, idx: int, spec: Mapping[str, Any]) -> str:
    tag = str(spec.get("branch_id") or f"b{idx}").strip()
    return f"{parent}/{tag}" if parent else tag


def _run_one_branch(
    *,
    idx: int,
    spec: Mapping[str, Any],
    parent_branch: str,
    run_dir,
    services: Mapping[str, Any],
    executor_fn: Callable[[dict[str, Any]], Any],
    pool: GlobalConcurrencyPool,
    cancel_tree: BranchCancellationTree,
    budget_slice,
    reclaim_workspaces: bool,
    seed_source_dir,
    ro_shared_assets,
) -> dict[str, Any]:
    bp = _child_branch_path(parent_branch, idx, spec)
    child_cancel = cancel_tree.spawn_child(bp)
    ws = None
    if run_dir is not None:
        ws = IsolatedBranchWorkspace.create(
            run_dir,
            bp,
            seed_source_dir=seed_source_dir,
            seed_attempt_id=spec.get("seed_attempt_id"),
            eval_broker=services.get("eval_broker"),
            ro_shared_assets=ro_shared_assets,
            unique_suffix=uuid.uuid4().hex[:6],
        )
        if reclaim_workspaces:
            child_cancel.register_cleanup(ws.reclaim)
    mem_store = services.get("memory_store")
    if mem_store is not None and callable(getattr(mem_store, "fork_branch", None)):
        try:
            mem_store.fork_branch(parent_branch, bp)
        except Exception:
            pass
    started = time.monotonic()
    try:
        with pool.slot(cancel_event=child_cancel.event):
            if child_cancel.cancelled:
                raise BranchCancelledError("cancelled before branch execution")
            ctx = {
                "index": idx,
                "branch_path": bp,
                "spec": dict(spec),
                "workspace": ws,
                "budget": budget_slice.to_dict(),
                "cancel_tree": child_cancel,
                "concurrency_pool": pool,
                "services": services,
            }
            output = executor_fn(ctx)
        return {
            "index": idx,
            "branch_path": bp,
            "ok": True,
            "cancelled": False,
            "output": output,
            "budget": budget_slice.to_dict(),
            "seeded_from": None if ws is None else ws.seeded_from,
            "elapsed_s": round(time.monotonic() - started, 4),
        }
    except BranchCancelledError as exc:
        return {
            "index": idx,
            "branch_path": bp,
            "ok": False,
            "cancelled": True,
            "error": str(exc),
            "budget": budget_slice.to_dict(),
            "elapsed_s": round(time.monotonic() - started, 4),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "index": idx,
            "branch_path": bp,
            "ok": False,
            "cancelled": child_cancel.cancelled,
            "error": f"{type(exc).__name__}: {exc}",
            "budget": budget_slice.to_dict(),
            "elapsed_s": round(time.monotonic() - started, 4),
        }
    finally:
        if ws is not None and reclaim_workspaces:
            ws.reclaim()


def wave_parallel(call: Mapping[str, Any]) -> dict[str, Any]:
    """Wave/barrier parallel Op: dispatch K isolated branches with optional early-stop (all / first_m / timeout)."""
    options = call.get("options") or {}
    services = call.get("services") or {}
    specs = _branch_specs(call)
    executor_fn = services.get("branch_executor") or options.get("branch_executor")
    if not callable(executor_fn):
        raise ValueError("parallel.wave requires a callable 'branch_executor' in services or options")

    wait_policy = str(options.get("wait_policy") or "all").strip().lower()
    if wait_policy not in {"all", "first_m", "timeout"}:
        raise ValueError("wait_policy must be 'all', 'first_m', or 'timeout'")
    min_completed = int(options.get("min_completed") or len(specs))
    batch_timeout_s = options.get("batch_timeout_s")
    if batch_timeout_s is not None:
        batch_timeout_s = float(batch_timeout_s)
    max_local = max(1, int(options.get("max_concurrency") or len(specs)))
    pool = services.get("concurrency_pool")
    if not isinstance(pool, GlobalConcurrencyPool):
        pool = GlobalConcurrencyPool(max_concurrency=max_local)
    parent_cancel = services.get("cancel_tree")
    wave_cancel = (
        parent_cancel.spawn_child("wave")
        if isinstance(parent_cancel, BranchCancellationTree)
        else BranchCancellationTree(label="wave")
    )
    parent_bp = _parent_branch_path(call)
    branch_paths = [_child_branch_path(parent_bp, i, s) for i, s in enumerate(specs)]
    budgets = partition_branch_budgets(
        branch_paths,
        mode=str(options.get("budget_mode") or "shared"),
        parent_max_tokens=options.get("max_tokens"),
        parent_max_wall_s=options.get("max_wall_s"),
    )
    run_dir = call.get("run_dir")
    reclaim = bool(options.get("reclaim_workspaces", True))
    seed_src = options.get("seed_source_dir")
    ro_assets = options.get("ro_shared_assets")

    results: list[dict[str, Any]] = []
    deadline = None if batch_timeout_s is None else (time.monotonic() + batch_timeout_s)
    with ThreadPoolExecutor(max_workers=min(max_local, len(specs))) as ex:
        pending: set[Future] = {
            ex.submit(
                _run_one_branch,
                idx=i,
                spec=spec,
                parent_branch=parent_bp,
                run_dir=run_dir,
                services=services,
                executor_fn=executor_fn,
                pool=pool,
                cancel_tree=wave_cancel,
                budget_slice=budgets[branch_paths[i]],
                reclaim_workspaces=reclaim,
                seed_source_dir=seed_src,
                ro_shared_assets=ro_assets,
            )
            for i, spec in enumerate(specs)
        }
        succeeded = 0
        early_stopped = False
        while pending:
            timeout = None
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    early_stopped = True
                    wave_cancel.cancel("batch_timeout_s reached")
                    break
                timeout = rem
            done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            if not done:
                early_stopped = True
                wave_cancel.cancel("batch_timeout_s reached")
                break
            for fut in done:
                res = fut.result()
                results.append(res)
                if res.get("ok"):
                    succeeded += 1
            if wait_policy == "first_m" and succeeded >= min_completed and pending:
                early_stopped = True
                wave_cancel.cancel(f"first_m threshold ({min_completed}) satisfied")
                break
        # Drain cancelled stragglers so no background threads leak
        for fut in pending:
            try:
                results.append(fut.result(timeout=5.0))
            except Exception:
                pass
    results.sort(key=lambda r: r["index"])
    return {
        "mode": "wave",
        "wait_policy": wait_policy,
        "early_stopped": early_stopped,
        "completed": sum(1 for r in results if r.get("ok")),
        "cancelled": sum(1 for r in results if r.get("cancelled")),
        "total": len(specs),
        "branches": results,
        "pool_stats": pool.stats(),
    }


def async_pool(call: Mapping[str, Any]) -> dict[str, Any]:
    """Bounded continuous async pool Op: keep up to K branches in flight, refill immediately as each completes."""
    options = call.get("options") or {}
    services = call.get("services") or {}
    specs = _branch_specs(call)
    executor_fn = services.get("branch_executor") or options.get("branch_executor")
    if not callable(executor_fn):
        raise ValueError("parallel.pool requires a callable 'branch_executor' in services or options")

    max_inflight = max(1, int(options.get("max_inflight") or options.get("max_concurrency") or 2))
    stop_when = services.get("stop_when") or options.get("stop_when")
    pool = services.get("concurrency_pool")
    if not isinstance(pool, GlobalConcurrencyPool):
        pool = GlobalConcurrencyPool(max_concurrency=max_inflight)
    parent_cancel = services.get("cancel_tree")
    pool_cancel = (
        parent_cancel.spawn_child("pool")
        if isinstance(parent_cancel, BranchCancellationTree)
        else BranchCancellationTree(label="pool")
    )
    parent_bp = _parent_branch_path(call)
    branch_paths = [_child_branch_path(parent_bp, i, s) for i, s in enumerate(specs)]
    budgets = partition_branch_budgets(
        branch_paths,
        mode=str(options.get("budget_mode") or "shared"),
        parent_max_tokens=options.get("max_tokens"),
        parent_max_wall_s=options.get("max_wall_s"),
    )
    run_dir = call.get("run_dir")
    reclaim = bool(options.get("reclaim_workspaces", True))
    seed_src = options.get("seed_source_dir")
    ro_assets = options.get("ro_shared_assets")

    results: list[dict[str, Any]] = []
    next_idx = 0
    stopped_early = False
    with ThreadPoolExecutor(max_workers=max_inflight) as ex:
        inflight: set[Future] = set()

        def _submit_next() -> None:
            nonlocal next_idx
            while next_idx < len(specs) and len(inflight) < max_inflight and not pool_cancel.cancelled:
                i = next_idx
                next_idx += 1
                inflight.add(
                    ex.submit(
                        _run_one_branch,
                        idx=i,
                        spec=specs[i],
                        parent_branch=parent_bp,
                        run_dir=run_dir,
                        services=services,
                        executor_fn=executor_fn,
                        pool=pool,
                        cancel_tree=pool_cancel,
                        budget_slice=budgets[branch_paths[i]],
                        reclaim_workspaces=reclaim,
                        seed_source_dir=seed_src,
                        ro_shared_assets=ro_assets,
                    )
                )

        _submit_next()
        while inflight:
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                results.append(res)
                if callable(stop_when) and res.get("ok") and stop_when(res):
                    stopped_early = True
                    pool_cancel.cancel("stop_when satisfied")
            if not pool_cancel.cancelled:
                _submit_next()
    results.sort(key=lambda r: r["index"])
    return {
        "mode": "pool",
        "max_inflight": max_inflight,
        "stopped_early": stopped_early,
        "dispatched": next_idx,
        "completed": sum(1 for r in results if r.get("ok")),
        "cancelled": sum(1 for r in results if r.get("cancelled")),
        "total": len(specs),
        "branches": results,
        "pool_stats": pool.stats(),
    }


__all__ = ["async_pool", "wave_parallel"]
