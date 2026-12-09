"""Batch 100: EvalBroker._pool_designation bounded cache + singleflight coalescing."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from multivac_rsi.eval_broker import EvalBroker


def _make_broker(tmp_path: Path, pool_ranker) -> EvalBroker:
    return EvalBroker(
        profile=None,
        workroot=tmp_path,
        evaluation_adapter=object(),
        pool_ranker=pool_ranker,
    )


def test_pool_designation_caches_per_pool_snapshot_and_isolates_copies(tmp_path: Path):
    calls: list[tuple[int, bool]] = []

    def ranker(pool, *, baseline_contends=False):
        calls.append((len(pool), baseline_contends))
        best = max(pool, key=lambda item: float(item["score"]))
        return {
            "attempt_id": best["attempt_id"],
            "pool_at_final": len(pool) + 1,
            "pool_share_by_attempt": {item["attempt_id"]: float(item["score"]) for item in pool},
        }

    broker = _make_broker(tmp_path, ranker)
    pool_65 = tuple(
        {"attempt_id": f"att-{i:03d}", "score": float(i) / 10.0, "evaluation_run_dir": f"/eval/att-{i:03d}"}
        for i in range(65)
    )

    r1 = broker._pool_designation(pool_65)
    r2 = broker._pool_designation(pool_65)
    assert len(calls) == 1
    assert r1 == r2
    assert r1 is not r2
    # Mutating returned nested dict must not corrupt cache
    r1["pool_share_by_attempt"]["att-000"] = -999.0
    r3 = broker._pool_designation(pool_65)
    assert len(calls) == 1
    assert r3["pool_share_by_attempt"]["att-000"] == 0.0

    # Different baseline_contends flag uses a distinct cache entry
    rb = broker._pool_designation(pool_65, baseline_contends=True)
    assert len(calls) == 2
    assert rb["attempt_id"] == "att-064"

    # Adding attempt #66 invalidates and recomputes once
    pool_66 = (*pool_65, {"attempt_id": "att-065", "score": 9.9, "evaluation_run_dir": "/eval/att-065"})
    r4 = broker._pool_designation(pool_66)
    r5 = broker._pool_designation(pool_66)
    assert len(calls) == 3
    assert r4["attempt_id"] == "att-065"
    assert r4 == r5


def test_pool_designation_does_not_cache_errors_and_respects_lru_limit(tmp_path: Path):
    attempts = {"n": 0}

    def flaky_ranker(pool, *, baseline_contends=False):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient gpfs hiccup")
        return {"attempt_id": pool[-1]["attempt_id"], "pool_at_final": len(pool)}

    broker = _make_broker(tmp_path, flaky_ranker)
    pool = ({"attempt_id": "att-1", "score": 1.0, "evaluation_run_dir": "/eval/att-1"},)
    err = broker._pool_designation(pool)
    assert err is not None and "error" in err
    # Next call retries and succeeds (error was NOT cached)
    ok = broker._pool_designation(pool)
    assert ok == {"attempt_id": "att-1", "pool_at_final": 1}
    assert attempts["n"] == 2
    # Subsequent call hits cache
    assert broker._pool_designation(pool) == ok
    assert attempts["n"] == 2

    # Bound check: filling more than _POOL_DESIGNATION_CACHE_LIMIT evicts LRU entries
    for idx in range(broker._POOL_DESIGNATION_CACHE_LIMIT + 5):
        p = ({"attempt_id": f"a-{idx}", "score": float(idx), "evaluation_run_dir": f"/eval/a-{idx}"},)
        broker._pool_designation(p)
    assert len(broker._pool_designation_cache) <= broker._POOL_DESIGNATION_CACHE_LIMIT


def test_pool_designation_singleflight_coalesces_concurrent_status_polls(tmp_path: Path):
    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def slow_ranker(pool, *, baseline_contends=False):
        calls["n"] += 1
        entered.set()
        release.wait(timeout=5.0)
        return {"attempt_id": pool[-1]["attempt_id"], "pool_at_final": len(pool)}

    broker = _make_broker(tmp_path, slow_ranker)
    pool = ({"attempt_id": "att-1", "score": 2.0, "evaluation_run_dir": "/eval/att-1"},)
    results: list[dict | None] = [None, None, None]

    def worker(i: int) -> None:
        results[i] = broker._pool_designation(pool)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    threads[0].start()
    assert entered.wait(timeout=5.0)
    threads[1].start()
    threads[2].start()
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=5.0)

    assert calls["n"] == 1
    assert all(r == {"attempt_id": "att-1", "pool_at_final": 1} for r in results)
    assert results[0] is not results[1]
    assert len(broker._pool_designation_inflight) == 0
