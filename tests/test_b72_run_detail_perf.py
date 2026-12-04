"""Batch 72: Runs UI P0 /api/run/<name> subpage performance tests."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path

import pytest

from multivac_rsi import run_facts, runs_web
from multivac_rsi.monitoring import curves
from multivac_rsi.runs_web import Catalog, serve


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setattr(run_facts, "_cache", OrderedDict())


def _write_jsonl(path: Path, rows: list[dict | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def _make_scored_run(root: Path, name: str = "demo-run", *, direction: str = "maximize") -> Path:
    run = root / name
    (run / "control").mkdir(parents=True, exist_ok=True)
    (run / "control" / "run_config.json").write_text(
        json.dumps({
            "package": "/somewhere/examples/task_packages/rsibench_gpqa",
            "agent": {"harness": "codex", "driver": {"model": "gpt-6.1"}},
        }),
        encoding="utf-8",
    )
    (run / "task_spec.json").write_text(
        json.dumps({
            "task_id": "rsibench-gpqa",
            "extra": {
                "evaluation_goals": {
                    "baseline": {"metric": "accuracy"},
                    "targets": [{"metrics": [{"id": "accuracy", "direction": direction}]}],
                }
            },
        }),
        encoding="utf-8",
    )
    _write_jsonl(run / "ledger.jsonl", [
        {"ts": 1000.0, "kind": "note", "wall_s": 0.0, "gpu_s": 0.0, "tokens": 0, "charged": True},
        {"ts": 1500.0, "kind": "llm", "wall_s": 500.0, "gpu_s": 10.0, "tokens": 200, "charged": False},
        {"ts": 2000.0, "kind": "llm", "wall_s": 1000.0, "gpu_s": 25.0, "tokens": 1024, "charged": True},
    ])
    _write_jsonl(run / "monitor_trajectory.jsonl", [
        {"ts": "2026-10-29T00:00:00Z", "event": "reference_completed", "ok": True,
         "attempt_id": "att-0000", "metrics": {"accuracy": 0.31}},
        {"ts": "2026-10-29T00:30:00Z", "event": "eval.last_result", "ok": True,
         "attempt_id": "att-0001", "aggregate": 0.31},
        {"ts": "2026-10-29T01:00:00Z", "event": "submit", "ok": True,
         "attempt_id": "att-0002", "aggregate": 0.42},
        {"ts": "2026-10-29T01:00:00Z", "event": "eval.last_result", "ok": True,
         "attempt_id": "att-0002", "aggregate": 0.42},
    ])
    _write_jsonl(run / "gate_audit.jsonl", [
        {"ts": "2026-10-29T00:50:00Z", "op": "eval.submit_attempt", "ok": True, "attempt_id": "att-0002"},
    ])
    return run


def _fetch(url: str) -> tuple[int, dict]:
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_runs_under_prunes_skip_dirs_rsi_dirs_and_run_siblings_while_preserving_stacks(tmp_path):
    top = tmp_path / "stack"
    mid = top / "children" / "l001-a" / "run"
    base = mid / "children" / "l001-b" / "run"
    for run in (top, mid, base):
        _write_jsonl(run / "ledger.jsonl", [{"ts": 100.0, "charged": True, "tokens": 10}])

    # 2,000 scratch subdirs + decoy ledger inside scratch/tmp-0
    for i in range(2000):
        (top / "scratch" / f"tmp-{i}").mkdir(parents=True, exist_ok=True)
    _write_jsonl(top / "scratch" / "tmp-0" / "ledger.jsonl", [{"ts": 1.0, "charged": True, "tokens": 999}])

    # All newly skipped / existing skipped / rsi-* / arbitrary sibling dirs inside a run with ledger.jsonl
    decoy_dirs = [
        "agent_process", "evaluator_host", "loop", "final_evaluation", "probe_evaluation",
        "snapshots", ".rsi", ".git", "__pycache__", "rsi-stage-abc", "arbitrary_sibling",
        "workspace", "agent_stage", "heval", "harness", "transfer_temp", "artifacts", "control",
    ]
    for d in decoy_dirs:
        _write_jsonl(top / d / "sub" / "ledger.jsonl", [{"ts": 2.0, "charged": True, "tokens": 888}])
        _write_jsonl(base / d / "ledger.jsonl", [{"ts": 3.0, "charged": True, "tokens": 777}])

    found = set(curves.runs_under(top))
    assert found == {top, mid, base}

    # Parent container without ledger.jsonl yet still discovers children/*/run while skipping SKIP & rsi-*
    no_ledger = tmp_path / "no-ledger-parent"
    c1 = no_ledger / "children" / "l001-x" / "run"
    c2 = no_ledger / "children" / "l001-y" / "run"
    _write_jsonl(c1 / "ledger.jsonl", [])
    _write_jsonl(c2 / "ledger.jsonl", [])
    for d in decoy_dirs:
        if d == "arbitrary_sibling":
            continue
        _write_jsonl(no_ledger / d / "nested" / "ledger.jsonl", [{"ts": 4.0, "charged": True, "tokens": 666}])

    assert set(curves.runs_under(no_ledger)) == {c1, c2}


def test_curves_byte_filters_handle_unicode_escapes_and_charged_variants(tmp_path):
    run = tmp_path / "unicode-run"
    run.mkdir(parents=True, exist_ok=True)
    (run / "task_spec.json").write_text(
        json.dumps({
            "task_id": "t",
            "extra": {"run_intent": {"evaluation": {
                "baseline": {"metric": "acc"},
                "metrics": [{"id": "acc", "direction": "maximize"}],
            }}},
        }),
        encoding="utf-8",
    )
    _write_jsonl(run / "ledger.jsonl", [
        {"ts": 10.0, "charged": False, "tokens": 500},
        '{"ts": 20.0, "ch\\u0061rged": true, "tokens": 100, "gpu_s": 1.0}',
        {"ts": 30.0, "charged": 1, "ok": False, "tokens": 50, "gpu_s": 2.0},
    ])
    _write_jsonl(run / "gate_audit.jsonl", [
        '{"ts": "1970-01-01T00:00:40Z", "op": "eval.\\u0073ubmit", "ok": true, "attempt_id": "a1"}',
    ])
    _write_jsonl(run / "monitor_trajectory.jsonl", [
        {"ts": 15.0, "event": "heartbeat", "ok": True},
        '{"ts": 50.0, "event": "\\u0073ubmit", "ok": true, "attempt_id": "a1", "aggregate": 0.8}',
    ])

    sc = curves.step_chart(run)
    assert sc["status"] == "ok"
    assert len(sc["points"]) == 1
    assert sc["points"][0]["stack_tokens"] == 150
    assert sc["points"][0]["stack_gpu_s"] == 3.0
    assert sc["points"][0]["score"] == 0.8


def test_attempt_summary_from_curve_exact_parity(tmp_path):
    run_max = _make_scored_run(tmp_path / "runs", "max-run", direction="maximize")
    run_min = _make_scored_run(tmp_path / "runs", "min-run", direction="minimize")
    run_empty = tmp_path / "runs" / "empty-run"
    run_empty.mkdir(parents=True)

    for run in (run_max, run_min, run_empty):
        curve = run_facts.chart(run)
        assert run_facts.attempt_summary_from_curve(curve) == run_facts.attempt_summary(run)


def test_api_run_detail_calls_chart_once_and_preserves_schema(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    store = tmp_path / "store"
    store.mkdir()
    _make_scored_run(runs_root, "detail-once")

    chart_calls = 0
    real_chart = runs_web.chart

    def counting_chart(path):
        nonlocal chart_calls
        chart_calls += 1
        return real_chart(path)

    monkeypatch.setattr(runs_web, "chart", counting_chart)
    running = serve(runs_root, store, cache=tmp_path / "sizes.json")
    try:
        running.catalog.summaries.wait()
        chart_calls = 0
        status, payload = _fetch(running.url + "api/run/detail-once")
        assert status == 200
        assert chart_calls == 1
        assert payload["facts"]["attempts"] == 1
        assert payload["facts"]["best"] == 0.42
        assert payload["chart"]["status"] == "ok"
        assert {
            "zone", "facts", "children", "counts", "budget", "token_limit", "chart",
            "controller", "launch_inputs", "can_launch", "nodes", "rounds", "activations",
            "trajectory", "cycle", "structure", "receipts", "split_reuse", "spend",
            "leases", "can_release",
        }.issubset(payload.keys())
    finally:
        running.stop()


def test_api_run_detail_coalesces_concurrent_requests_isolates_and_stays_fresh(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    store = tmp_path / "store"
    store.mkdir()
    run = _make_scored_run(runs_root, "coalesce-run")

    running = serve(runs_root, store, cache=tmp_path / "sizes.json")
    try:
        running.catalog.summaries.wait()

        chart_calls = 0
        leader_entered = threading.Event()
        release_leader = threading.Event()
        real_chart = runs_web.chart

        def gated_chart(path):
            nonlocal chart_calls
            chart_calls += 1
            if chart_calls == 1:
                leader_entered.set()
                assert release_leader.wait(timeout=5.0)
            return real_chart(path)

        monkeypatch.setattr(runs_web, "chart", gated_chart)

        # 404 returns immediately without hitting chart()
        status_404, body_404 = _fetch(running.url + "api/run/does-not-exist")
        assert status_404 == 404
        assert body_404 == {"error": "no such run"}
        assert chart_calls == 0

        # N=8 concurrent HTTP GETs coalesce into 1 underlying computation
        results: list = [None] * 8
        errors: list = []

        def worker(idx: int) -> None:
            try:
                results[idx] = _fetch(running.url + "api/run/coalesce-run")
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t0 = threading.Thread(target=worker, args=(0,))
        t0.start()
        assert leader_entered.wait(timeout=5.0)

        others = [threading.Thread(target=worker, args=(i,)) for i in range(1, 8)]
        for t in others:
            t.start()
        time.sleep(0.05)
        release_leader.set()
        t0.join(timeout=5.0)
        for t in others:
            t.join(timeout=5.0)

        assert not errors
        assert chart_calls == 1
        assert all(st == 200 and body["facts"]["best"] == 0.42 for st, body in results)

        # Zero-TTL freshness: mutate disk and request again sequentially -> sees new score immediately
        with (run / "gate_audit.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "ts": "2026-10-29T01:20:00Z", "op": "eval.submit_attempt",
                "ok": True, "attempt_id": "att-0003",
            }) + "\n")
        with (run / "monitor_trajectory.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "ts": "2026-10-29T01:30:00Z", "event": "submit",
                "ok": True, "attempt_id": "att-0003", "aggregate": 0.77,
            }) + "\n")

        st_seq, body_seq = _fetch(running.url + "api/run/coalesce-run")
        assert st_seq == 200
        assert chart_calls == 2
        assert body_seq["facts"]["attempts"] == 2
        assert body_seq["facts"]["best"] == 0.77

        # Verify _SingleFlight leader/waiter dict isolation on ("run_detail", name)
        flight_entered = threading.Event()
        flight_release = threading.Event()
        flight_results: list = [None] * 4

        def flight_compute():
            flight_entered.set()
            assert flight_release.wait(timeout=5.0)
            return {"facts": {"name": "coalesce-run"}, "chart": {"points": [{"a": 1}]}}

        def call_flight(idx: int) -> None:
            flight_results[idx] = running.catalog._flight.run(("run_detail", "coalesce-run"), flight_compute)

        ft0 = threading.Thread(target=call_flight, args=(0,))
        ft0.start()
        assert flight_entered.wait(timeout=5.0)
        f_others = [threading.Thread(target=call_flight, args=(i,)) for i in range(1, 4)]
        for t in f_others:
            t.start()
        time.sleep(0.05)
        flight_release.set()
        ft0.join(timeout=5.0)
        for t in f_others:
            t.join(timeout=5.0)

        flight_results[0]["chart"]["points"].append({"mutated": True})
        assert all(len(r["chart"]["points"]) == 1 for r in flight_results[1:])
    finally:
        running.stop()


def test_benchmark_runs_under_and_step_chart_with_3000_scratch_subdirs(tmp_path):
    run = _make_scored_run(tmp_path / "runs", "bench-scratch")
    for i in range(3000):
        (run / "scratch" / f"tmp-{i}").mkdir(parents=True, exist_ok=True)
    _write_jsonl(run / "scratch" / "tmp-0" / "ledger.jsonl", [{"ts": 1.0, "charged": True, "tokens": 999}])

    t0 = time.perf_counter()
    found = curves.runs_under(run)
    t1 = time.perf_counter()
    sc = curves.step_chart(run)
    t2 = time.perf_counter()

    assert found == [run]
    assert sc["status"] == "ok"
    assert (t1 - t0) < 0.5
    assert (t2 - t1) < 0.5


def test_curves_has_charged_byte_filter_is_lossless(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    # Non-canonical spacing + nested "charged": false + unicode escape must all be counted.
    (run / "ledger.jsonl").write_text(
        '{"ts": 10.0, "tokens": 50, "gpu_s": 1.0, "charged" : true, "nested": {"charged": false}}\n'
        '{"ts": 20.0, "tokens": 999, "gpu_s": 9.0, "charged": false}\n'
        '{"ts": 30.0, "tokens": 70, "gpu_s": 2.0, "charg\u0065d": true}\n',
        encoding="utf-8",
    )
    times, tokens, gpu = curves._usage(run)
    assert times == [10.0, 30.0]
    assert tokens == [50, 120]
    assert gpu == [1.0, 3.0]
