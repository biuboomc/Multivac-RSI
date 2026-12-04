"""Batch 71: Runs UI P0 performance tests (incremental JSONL fold, lock release, single-flight)."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest

from multivac_rsi import run_facts, runs_web
from multivac_rsi.runs_web import Catalog, overview, storage_report


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setattr(run_facts, "_cache", OrderedDict())


class _OpenSpy:
    """Counts Path.open calls and bytes read for a target path."""

    def __init__(self, target: Path, monkeypatch) -> None:
        self.target = Path(target)
        self.opens = 0
        self.bytes_read = 0
        spy = self
        real_open = Path.open

        class _CountingStream:
            def __init__(self, inner) -> None:
                self._inner = inner

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *args):
                return self._inner.__exit__(*args)

            def __iter__(self):
                for chunk in self._inner:
                    spy.bytes_read += len(chunk) if isinstance(chunk, (bytes, bytearray)) else len(chunk.encode("utf-8"))
                    yield chunk

            def read(self, *args, **kwargs):
                data = self._inner.read(*args, **kwargs)
                spy.bytes_read += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
                return data

            def readline(self, *args, **kwargs):
                data = self._inner.readline(*args, **kwargs)
                spy.bytes_read += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
                return data

            def __getattr__(self, name):
                return getattr(self._inner, name)

        def wrapped_open(path_self, *args, **kwargs):
            if path_self == spy.target:
                spy.opens += 1
                return _CountingStream(real_open(path_self, *args, **kwargs))
            return real_open(path_self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", wrapped_open)

    def reset(self) -> None:
        self.opens = 0
        self.bytes_read = 0


def _full_scan_placement(run: Path, now: float) -> dict | None:
    latest: dict = {}
    for row in run_facts.stream_lines(Path(run) / "compute_device.jsonl"):
        if row.get("type") == "resource" and isinstance(row.get("data"), dict):
            latest[str(row.get("handle"))] = row["data"]
    waiting = [
        data for data in latest.values()
        if not data.get("released") and data.get("state") in run_facts.PLACEMENT_WAITING
    ]
    since = [(run_facts._iso_seconds(data.get("created_at")), data) for data in waiting]
    since = [(at, data) for at, data in since if at is not None]
    if not since:
        return None
    at, data = min(since, key=lambda item: item[0])
    return {
        "lease_id": data.get("lease_id"),
        "role": data.get("role"),
        "state": data.get("state") or "requested",
        "since": at,
        "waiting_s": max(0.0, now - at),
    }


def _full_scan_span(run: Path) -> tuple:
    first = last = None
    for row in run_facts.stream_lines(Path(run) / "ledger.jsonl"):
        ts = run_facts._number(row.get("ts"))
        if ts is not None:
            first = first if first is not None else ts
            last = ts
    return first, last


def _full_scan_budget(run: Path) -> dict:
    wall = gpu = tokens = 0.0
    for row in run_facts.stream_lines(Path(run) / "ledger.jsonl"):
        wall = max(wall, run_facts._number(row.get("wall_s")) or 0.0)
        gpu += run_facts._number(row.get("gpu_s")) or 0.0
        tokens += run_facts._number(row.get("tokens")) or 0.0
    return {"wall_s": wall, "gpu_s": gpu, "tokens": tokens}


def _full_scan_plain_scores(run: Path) -> tuple:
    by_attempt: dict = {}
    for row in run_facts.stream_lines(Path(run) / "monitor_trajectory.jsonl"):
        if row.get("event") not in run_facts.RESULT_EVENTS:
            continue
        metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
        value = run_facts._number(row.get("aggregate"))
        for key in run_facts.SCORE_KEYS:
            if value is None:
                value = run_facts._number(metrics.get(key))
        if value is not None:
            by_attempt[str(row.get("attempt_id"))] = value
    return tuple(by_attempt.values())


def _full_scan_counts(run: Path) -> dict:
    tally = {k: 0 for k in run_facts._COUNT_KEYS}
    for row in run_facts.stream_lines(Path(run) / "ledger.jsonl"):
        kind = str(row.get("kind") or "")
        if kind in tally:
            tally[kind] += 1
    for row in run_facts.stream_lines(Path(run) / "monitor_trajectory.jsonl"):
        event = str(row.get("event") or "")
        if event in tally:
            tally[event] += 1
        elif "refus" in event:
            tally["refusal"] += 1
    return tally


def _make_run(root: Path, name: str = "run-a") -> Path:
    run = root / name
    (run / "control").mkdir(parents=True, exist_ok=True)
    (run / "control" / "run_config.json").write_text(
        json.dumps({"package": "tasks/demo", "agent": {"harness": "codex", "driver": {"model": "m"}}}),
        encoding="utf-8",
    )
    return run


def test_placement_incremental_parity_zero_read_delta_partial_truncate_replace_and_unicode(tmp_path, monkeypatch):
    run = _make_run(tmp_path / "runs")
    dev = run / "compute_device.jsonl"
    now = 1_800_000_000.0
    spy = _OpenSpy(dev, monkeypatch)

    # 1. Missing file: first call probes once, second call hits absent cache (0 opens, 0 bytes).
    assert run_facts.placement(run, now=now) is None
    spy.reset()
    assert run_facts.placement(run, now=now) is None
    assert spy.opens == 0 and spy.bytes_read == 0

    # 2. Empty file: reads 0 bytes, unchanged hit reads 0 opens / 0 bytes.
    dev.write_bytes(b"")
    assert run_facts.placement(run, now=now) is None
    spy.reset()
    assert run_facts.placement(run, now=now) is None
    assert spy.opens == 0 and spy.bytes_read == 0

    # 3. Initial rows + heartbeat noise + unicode-escaped "r\u0065source"
    line1 = json.dumps({
        "type": "resource",
        "handle": "h1",
        "data": {"lease_id": "L1", "role": "eval", "state": "pending", "created_at": "2026-12-01T00:00:00Z"},
    }) + "\n"
    noise = json.dumps({"type": "heartbeat", "seq": 1, "pad": "x" * 200}) + "\n"
    unicode_line = '{"type": "r\\u0065source", "handle": "h2", "data": {"lease_id": "L2", "role": "train", "state": "starting", "created_at": "2026-12-01T00:01:00Z"}}\n'
    dev.write_text(line1 + noise + unicode_line, encoding="utf-8")

    got = run_facts.placement(run, now=now)
    assert got == _full_scan_placement(run, now)
    assert got["lease_id"] == "L1"

    # 4. Unchanged hit: 0 opens, 0 bytes read, AND live waiting_s updates with now!
    spy.reset()
    got2 = run_facts.placement(run, now=now + 42.5)
    assert spy.opens == 0 and spy.bytes_read == 0
    assert got2 == _full_scan_placement(run, now + 42.5)
    assert got2["waiting_s"] == pytest.approx(got["waiting_s"] + 42.5)

    # 5. Append fast path: release L1, so L2 (from unicode line) becomes active waiting lease.
    delta = (json.dumps({
        "type": "resource",
        "handle": "h1",
        "data": {"lease_id": "L1", "role": "eval", "state": "running", "released": True, "created_at": "2026-12-01T00:00:00Z"},
    }) + "\n").encode("utf-8")
    with dev.open("ab") as fh:
        fh.write(delta)
    spy.reset()
    got3 = run_facts.placement(run, now=now)
    assert spy.opens == 1
    assert spy.bytes_read == len(delta)
    assert got3 == _full_scan_placement(run, now)
    assert got3["lease_id"] == "L2"

    # 6. Partial trailing line (truncated JSON) completed on next append
    part_a = b'{"type": "resource", "handle": "h2", "data": {"lease_id": "L2", '
    part_b = b'"role": "train", "state": "running", "released": false, "created_at": "2026-12-01T00:01:00Z"}}\n'
    with dev.open("ab") as fh:
        fh.write(part_a)
    assert run_facts.placement(run, now=now) == _full_scan_placement(run, now)
    with dev.open("ab") as fh:
        fh.write(part_b)
    spy.reset()
    got4 = run_facts.placement(run, now=now)
    assert spy.opens == 1
    assert spy.bytes_read == len(part_a) + len(part_b)
    assert got4 is None  # L2 transitioned to running

    # 7. Partial trailing line (valid JSON WITHOUT trailing \n) completed on next append
    valid_no_nl = (
        '{"type": "resource", "handle": "h3", "data": {"lease_id": "L3", '
        '"role": "eval", "state": "pending", "created_at": "2026-12-01T00:02:00Z"}}'
    ).encode("utf-8")
    with dev.open("ab") as fh:
        fh.write(valid_no_nl)
    got5 = run_facts.placement(run, now=now)
    assert got5 == _full_scan_placement(run, now)
    assert got5["lease_id"] == "L3"
    with dev.open("ab") as fh:
        fh.write(b"\n")
    assert run_facts.placement(run, now=now) == _full_scan_placement(run, now)

    # 8. Truncation (size < offset)
    smaller = (json.dumps({
        "type": "resource",
        "handle": "h4",
        "data": {"lease_id": "L4", "role": "eval", "state": "pending", "created_at": "2026-12-01T00:03:00Z"},
    }) + "\n").encode("utf-8")
    dev.write_bytes(smaller)
    assert run_facts.placement(run, now=now) == _full_scan_placement(run, now)
    spy.reset()
    assert run_facts.placement(run, now=now)["lease_id"] == "L4"
    assert spy.opens == 0 and spy.bytes_read == 0

    # 9. Same-size in-place overwrite with distinct mtime_ns
    st_before = dev.stat()
    same_size_payload = (json.dumps({
        "type": "resource",
        "handle": "h4",
        "data": {"lease_id": "L5", "role": "eval", "state": "pending", "created_at": "2026-12-01T00:03:00Z"},
    }) + "\n").encode("utf-8")
    assert len(same_size_payload) == len(smaller)
    dev.write_bytes(same_size_payload)
    os.utime(dev, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 5_000_000))
    assert run_facts.placement(run, now=now) == _full_scan_placement(run, now)
    assert run_facts.placement(run, now=now)["lease_id"] == "L5"

    # 10. Inode replacement via os.replace
    tmp_file = run / "compute_device.jsonl.tmp"
    tmp_file.write_text(
        json.dumps({
            "type": "resource",
            "handle": "h6",
            "data": {"lease_id": "L6", "role": "eval", "state": "starting", "created_at": "2026-12-01T00:04:00Z"},
        }) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_file, dev)
    assert run_facts.placement(run, now=now) == _full_scan_placement(run, now)
    assert run_facts.placement(run, now=now)["lease_id"] == "L6"


def test_placement_lru_eviction_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(run_facts, "CACHE_LIMIT", 3)
    runs = []
    for i in range(5):
        run = _make_run(tmp_path / "runs", f"r-{i}")
        (run / "compute_device.jsonl").write_text(
            json.dumps({
                "type": "resource",
                "handle": f"h-{i}",
                "data": {"lease_id": f"L{i}", "role": "eval", "state": "pending", "created_at": "2026-12-01T00:00:00Z"},
            }) + "\n",
            encoding="utf-8",
        )
        runs.append(run)
        run_facts.placement(run, now=1_800_000_000.0)

    assert len(run_facts._cache) == 3
    # Last 3 runs (r-2, r-3, r-4) are cached; r-0 was evicted.
    spy_mru = _OpenSpy(runs[4] / "compute_device.jsonl", monkeypatch)
    assert run_facts.placement(runs[4], now=1_800_000_000.0)["lease_id"] == "L4"
    assert spy_mru.opens == 0

    spy_evicted = _OpenSpy(runs[0] / "compute_device.jsonl", monkeypatch)
    assert run_facts.placement(runs[0], now=1_800_000_000.0)["lease_id"] == "L0"
    assert spy_evicted.opens == 1
    assert len(run_facts._cache) == 3


def test_span_budget_scores_counts_and_cycle_incremental_parity(tmp_path):
    run = _make_run(tmp_path / "runs", "parity")
    ledger = run / "ledger.jsonl"
    traj = run / "monitor_trajectory.jsonl"

    # Initial ledger (including valid trailing line without \n)
    ledger_line1 = json.dumps({"ts": 100.0, "kind": "llm_request", "wall_s": 10.0, "gpu_s": 1.5, "tokens": 50}) + "\n"
    ledger_line2_no_nl = json.dumps({"ts": 200.0, "kind": "llm", "wall_s": 25.0, "gpu_s": 2.5, "tokens": 150})
    ledger.write_text(ledger_line1 + ledger_line2_no_nl, encoding="utf-8")

    # Initial trajectory (including unicode-escaped score event & loop events)
    traj_rows = [
        {"ts": "2026-12-01T00:00:00Z", "event": "loop_started", "operations": ["propose", "eval"], "depth": 1, "rounds": 2},
        {"ts": "2026-12-01T00:00:10Z", "event": "loop_step_started", "step": "round/1/change/0",
         "operation": "propose", "performer": "agent"},
        {"ts": "2026-12-01T00:00:20Z", "event": "eval.last_result", "attempt_id": "a1", "aggregate": 0.4},
        {"ts": "2026-12-01T00:00:30Z", "event": "turn_error"},
    ]
    traj.write_text(
        "".join(json.dumps(r) + "\n" for r in traj_rows)
        + '{"ts": "2026-12-01T00:00:40Z", "event": "eval.last_r\\u0065sult", "attempt_id": "a1", "aggregate": 0.55}',
        encoding="utf-8",
    )

    assert run_facts._span(run) == _full_scan_span(run) == (100.0, 200.0)
    b1 = run_facts.budget(run)
    assert b1 == _full_scan_budget(run) == {"wall_s": 25.0, "gpu_s": 4.0, "tokens": 200.0}
    b1["tokens"] = -999  # Caller mutation must not poison cache.
    assert run_facts.budget(run)["tokens"] == 200.0

    assert run_facts._plain_scores(run) == _full_scan_plain_scores(run) == (0.55,)
    c1 = run_facts.counts(run)
    assert c1 == _full_scan_counts(run)
    assert c1["llm_request"] == 1 and c1["llm"] == 1 and c1["turn_error"] == 1
    c1["llm"] = -1  # Caller mutation must not poison cache.
    assert run_facts.counts(run)["llm"] == 1

    cyc1 = run_facts.cycle(run)
    assert cyc1["configured"] is True
    assert len(cyc1["steps"]) == 1
    cyc1["steps"].append({"fake": True})
    cyc1["patches"].append({"fake": True})
    cyc1["replacements"].append({"fake": True})
    assert len(run_facts.cycle(run)["steps"]) == 1
    assert run_facts.cycle(run)["patches"] == []
    assert run_facts.cycle(run)["replacements"] == []

    # Complete trailing lines with \n and append ledger-only + trajectory updates (no double-count!).
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write("\n" + json.dumps({"ts": 350.0, "kind": "lease", "wall_s": 40.0, "gpu_s": 3.0, "tokens": 300}) + "\n")

    assert run_facts._span(run) == _full_scan_span(run) == (100.0, 350.0)
    assert run_facts.budget(run) == _full_scan_budget(run) == {"wall_s": 40.0, "gpu_s": 7.0, "tokens": 500.0}
    # Ledger-only append must update counts(run) even while monitor_trajectory.jsonl is unchanged!
    assert run_facts.counts(run) == _full_scan_counts(run)
    assert run_facts.counts(run)["lease"] == 1

    with traj.open("a", encoding="utf-8") as fh:
        fh.write("\n" + "".join(json.dumps(r) + "\n" for r in [
            {"ts": "2026-12-01T00:01:00Z", "event": "eval.attempt_completed", "attempt_id": "a2", "metrics": {"accuracy": 0.72}},
            {"ts": "2026-12-01T00:01:10Z", "event": "loop_framework_evaluation", "step": "round/1/experiment/0", "attempt_id": "a2"},
            {"ts": "2026-12-01T00:01:20Z", "event": "loop_structure_patched", "round": 1, "version": "v2", "ops": ["eval"]},
            {"ts": "2026-12-01T00:01:30Z", "event": "loop_structure_replaced", "round": 2, "version": "v3", "depth": 1, "operations": ["propose"]},
            {"ts": "2026-12-01T00:01:40Z", "event": "model_refusal"},
            {"ts": "2026-12-01T00:01:50Z", "event": "loop_finished", "rounds_run": 2, "stopped": "done"},
        ]))

    assert run_facts._plain_scores(run) == _full_scan_plain_scores(run) == (0.55, 0.72)
    assert run_facts.counts(run) == _full_scan_counts(run)
    assert run_facts.counts(run)["refusal"] == 1

    # Compare incremental cycle() vs cold cycle() after clearing cache.
    inc_cycle = run_facts.cycle(run)
    run_facts._cache.clear()
    cold_cycle = run_facts.cycle(run)
    assert inc_cycle == cold_cycle
    assert inc_cycle["finished"] is True
    assert len(inc_cycle["steps"]) == 2
    assert len(inc_cycle["patches"]) == 1
    assert len(inc_cycle["replacements"]) == 1


def test_catalog_listing_releases_lock_before_describe(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    store = tmp_path / "store"
    store.mkdir()
    _make_run(runs_root, "r1")
    catalog = Catalog(runs_root, store)

    entered = threading.Event()
    release = threading.Event()
    real_describe = runs_web.describe

    def blocking_describe(facts, live, *, running=None):
        entered.set()
        assert release.wait(timeout=5.0)
        return real_describe(facts, live, running=running)

    monkeypatch.setattr(runs_web, "describe", blocking_describe)

    result_box = {}
    worker = threading.Thread(target=lambda: result_box.setdefault("res", catalog.listing()))
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        acquired = catalog.lock.acquire(blocking=False)
        try:
            assert acquired, "catalog.lock must NOT be held during describe()"
        finally:
            if acquired:
                catalog.lock.release()
    finally:
        release.set()
        worker.join(timeout=5.0)

    assert len(result_box["res"]["runs"]) == 1


def test_single_flight_coalescing_for_listing_and_overview(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    store = tmp_path / "store"
    store.mkdir()
    _make_run(runs_root, "r1")
    catalog = Catalog(runs_root, store)

    # --- Catalog.listing() coalescing + zero TTL ---
    describe_calls = 0
    leader_entered = threading.Event()
    release_leader = threading.Event()
    real_describe = runs_web.describe

    def gated_describe(facts, live, *, running=None):
        nonlocal describe_calls
        describe_calls += 1
        if describe_calls == 1:
            leader_entered.set()
            assert release_leader.wait(timeout=5.0)
        return real_describe(facts, live, running=running)

    monkeypatch.setattr(runs_web, "describe", gated_describe)

    results: list = [None] * 8
    errors: list = []

    def call_listing(idx: int) -> None:
        try:
            results[idx] = catalog.listing()
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=call_listing, args=(0,))
    t0.start()
    assert leader_entered.wait(timeout=5.0)

    others = [threading.Thread(target=call_listing, args=(i,)) for i in range(1, 8)]
    for t in others:
        t.start()
    time.sleep(0.05)
    release_leader.set()
    t0.join(timeout=5.0)
    for t in others:
        t.join(timeout=5.0)

    assert not errors
    assert describe_calls == 1
    assert all(len(r["runs"]) == 1 and r["runs"][0]["name"] == "r1" for r in results)
    # Leader and coalesced waiters must hold independent dicts (mutating one does not affect others).
    results[0]["runs"].append({"name": "mutated"})
    assert all(len(r["runs"]) == 1 for r in results[1:])

    # Mutate disk and force refresh: immediate sequential listing must NOT return stale data.
    _make_run(runs_root, "r2")
    catalog.refresh(force=True)
    seq_res = catalog.listing()
    assert {r["name"] for r in seq_res["runs"]} == {"r1", "r2"}
    assert describe_calls == 3

    # --- overview(catalog) coalescing + zero TTL + no storage_report iterdir ---
    monkeypatch.setattr(runs_web, "describe", real_describe)
    monkeypatch.setattr(
        runs_web,
        "storage_report",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("overview must use _volume_report")),
    )

    desk_calls = 0
    ov_entered = threading.Event()
    ov_release = threading.Event()
    real_desk = runs_web._desk_rows

    def gated_desk(found):
        nonlocal desk_calls
        desk_calls += 1
        if desk_calls == 1:
            ov_entered.set()
            assert ov_release.wait(timeout=5.0)
        return real_desk(found)

    monkeypatch.setattr(runs_web, "_desk_rows", gated_desk)

    ov_results: list = [None] * 8
    ov_errors: list = []

    def call_overview(idx: int) -> None:
        try:
            ov_results[idx] = overview(catalog)
        except BaseException as exc:
            ov_errors.append(exc)

    ot0 = threading.Thread(target=call_overview, args=(0,))
    ot0.start()
    assert ov_entered.wait(timeout=5.0)

    ov_others = [threading.Thread(target=call_overview, args=(i,)) for i in range(1, 8)]
    for t in ov_others:
        t.start()
    time.sleep(0.05)
    ov_release.set()
    ot0.join(timeout=5.0)
    for t in ov_others:
        t.join(timeout=5.0)

    assert not ov_errors
    assert desk_calls == 1
    assert all(r["counts"]["runs"] == 2 for r in ov_results)
    assert "free_bytes" in ov_results[0]["volume"] or ov_results[0]["volume"]["unreadable"]

    # Immediate sequential call sees newly added run (no stale TTL).
    _make_run(runs_root, "r3")
    catalog.refresh(force=True)
    ov_seq = overview(catalog)
    assert ov_seq["counts"]["runs"] == 3
    assert desk_calls == 2

    # Verify storage_report still calls _volume_report and keeps exact keys.
    monkeypatch.undo()
    sr = storage_report(runs_root, store)
    assert set(sr) == {"volume", "store", "defaults", "defaults_human", "levels"}


def test_benchmark_warm_placement_and_listing_subsecond(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    store = tmp_path / "store"
    store.mkdir()

    # Build 20 runs, 2 running with a 20 MB compute_device.jsonl each.
    big_runs = []
    heartbeat = (json.dumps({"type": "heartbeat", "seq": 1, "msg": "x" * 160}) + "\n").encode("utf-8")
    repeats = (20 * 1024 * 1024) // len(heartbeat)
    waiting_line = (json.dumps({
        "type": "resource",
        "handle": "h1",
        "data": {"lease_id": "L-bench", "role": "eval", "state": "pending", "created_at": "2026-12-01T00:00:00Z"},
    }) + "\n").encode("utf-8")

    for i in range(20):
        run = _make_run(runs_root, f"bench-{i:03d}")
        if i < 2:
            with (run / "compute_device.jsonl").open("wb") as fh:
                fh.write(waiting_line)
                fh.write(heartbeat * repeats)
            big_runs.append(run)

    monkeypatch.setattr(runs_web, "live_runs", lambda: {r.resolve() for r in big_runs})
    catalog = Catalog(runs_root, store)

    # Cold placement & listing warm the cache.
    assert run_facts.placement(big_runs[0])["lease_id"] == "L-bench"
    cold_list = catalog.listing()
    assert len(cold_list["runs"]) == 20

    # Warm placement & listing must be well under 1.0s.
    t0 = time.perf_counter()
    p_warm = run_facts.placement(big_runs[0])
    placement_warm_s = time.perf_counter() - t0
    assert p_warm["lease_id"] == "L-bench"
    assert placement_warm_s < 1.0

    t1 = time.perf_counter()
    warm_list = catalog.listing()
    listing_warm_s = time.perf_counter() - t1
    assert len(warm_list["runs"]) == 20
    assert listing_warm_s < 1.0
