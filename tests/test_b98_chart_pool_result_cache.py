"""Batch 98: Bounded scalar result cache + singleflight on chart_pool_scores and per-call ref dedup."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from multivac_rsi_evals_solvers import solver_checker as sc
from multivac_rsi_evals_solvers import solver_checker_backend as scb
from multivac_rsi_evals_solvers.solver_checker import (
    SolverCheckerEvaluation,
    _CHART_POOL_RESULT_CACHE_LIMIT,
    _clear_chart_pool_result_cache,
)
from multivac_rsi_evals_solvers.solver_checker_backend import (
    LEXICOGRAPHIC_POOL,
    SolverCheckerError,
    rescore_pool_fast,
)

def _clear_pool_caches():
    scb._POOL_ATTEMPT_CACHE.clear()
    scb._REF_RLE_INTERN.clear()


POOL_METRIC = {
    "score": LEXICOGRAPHIC_POOL,
    "points_cap": 10,
    "decimal_places": 6,
    "infeasible_score": 0.0,
    "aggregate": "mean",
}


def _make_entry(rle, *, reference):
    return {
        "feasible": True,
        "objective": float(rle[0][0]),
        "saturations_rle": [[float(v), int(c)] for v, c in rle],
        "saturations_decimal_places": 6,
        "reference": reference,
    }


def _write_attempt(run_dir: Path, payload: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "private_instance_results.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


def test_chart_pool_scores_caches_scalar_result_and_invalidates_on_change(tmp_path: Path, monkeypatch):
    _clear_pool_caches()
    _clear_chart_pool_result_cache()

    base = tmp_path / "run"
    eval_root = base / "heval/evaluation_runs"
    ref_i1 = {"objective": 0.9, "saturations_rle": [[0.9, 5], [0.5, 200]], "saturations_decimal_places": 6}
    _write_attempt(eval_root / "att-1", {"i1": _make_entry([(0.85, 5), (0.4, 200)], reference=ref_i1)})
    _write_attempt(eval_root / "att-2", {"i1": _make_entry([(0.75, 5), (0.3, 200)], reference=ref_i1)})

    calls = {"n": 0}
    real_rescore = scb.rescore_pool_fast

    def counted_rescore(*args, **kwargs):
        calls["n"] += 1
        return real_rescore(*args, **kwargs)

    monkeypatch.setattr(scb, "rescore_pool_fast", counted_rescore)

    r1 = SolverCheckerEvaluation.chart_pool_scores(base, ["att-1", "att-2"], evaluation_options={"metric": POOL_METRIC})
    r2 = SolverCheckerEvaluation.chart_pool_scores(base, ["att-1", "att-2"], evaluation_options={"metric": POOL_METRIC})
    assert calls["n"] == 1
    assert r1 == r2
    assert r1 is not r2
    # Mutating returned dict must never corrupt cached copy
    r1["points"]["att-1"] = -999.0
    r3 = SolverCheckerEvaluation.chart_pool_scores(base, ["att-1", "att-2"], evaluation_options={"metric": POOL_METRIC})
    assert calls["n"] == 1
    assert r3["points"]["att-1"] == r2["points"]["att-1"]
    # Zero RLE vector retention preserved (Batch 88 invariant)
    assert len(scb._POOL_ATTEMPT_CACHE) == 0
    assert len(scb._REF_RLE_INTERN) == 0

    # Adding a new attempt invalidates cache and recomputes
    _write_attempt(eval_root / "att-3", {"i1": _make_entry([(0.65, 5), (0.2, 200)], reference=ref_i1)})
    r4 = SolverCheckerEvaluation.chart_pool_scores(base, ["att-1", "att-2", "att-3"], evaluation_options={"metric": POOL_METRIC})
    assert calls["n"] == 2
    assert r4["pool_size"] == 3
    assert r4["designated_attempt"] == "att-3"

    # Modifying an attempt file in place invalidates cache (size/mtime changes)
    _write_attempt(eval_root / "att-1", {"i1": _make_entry([(0.50, 5), (0.1, 200)], reference=ref_i1)})
    r5 = SolverCheckerEvaluation.chart_pool_scores(base, ["att-1", "att-2", "att-3"], evaluation_options={"metric": POOL_METRIC})
    assert calls["n"] == 3
    assert r5["designated_attempt"] == "att-1"

    # Changing metric parameter invalidates cache
    other_metric = {**POOL_METRIC, "points_cap": 20}
    r6 = SolverCheckerEvaluation.chart_pool_scores(base, ["att-1", "att-2", "att-3"], evaluation_options={"metric": other_metric})
    assert calls["n"] == 4
    assert r6["pool_size"] == 3


def test_chart_pool_scores_singleflight_coalesces_concurrent_misses(tmp_path: Path, monkeypatch):
    _clear_pool_caches()
    _clear_chart_pool_result_cache()

    base = tmp_path / "run"
    eval_root = base / "heval/evaluation_runs"
    ref_i1 = {"objective": 0.9, "saturations_rle": [[0.9, 5], [0.5, 50]], "saturations_decimal_places": 6}
    _write_attempt(eval_root / "att-1", {"i1": _make_entry([(0.8, 5), (0.4, 50)], reference=ref_i1)})

    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    real_rescore = scb.rescore_pool_fast

    def slow_rescore(*args, **kwargs):
        calls["n"] += 1
        entered.set()
        release.wait(timeout=5.0)
        return real_rescore(*args, **kwargs)

    monkeypatch.setattr(scb, "rescore_pool_fast", slow_rescore)

    out: list[dict | None] = [None, None]

    def worker(idx: int) -> None:
        out[idx] = SolverCheckerEvaluation.chart_pool_scores(
            base, ["att-1"], evaluation_options={"metric": POOL_METRIC},
        )

    t1 = threading.Thread(target=worker, args=(0,))
    t2 = threading.Thread(target=worker, args=(1,))
    t1.start()
    assert entered.wait(timeout=5.0)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert calls["n"] == 1
    assert out[0] is not None and out[0] == out[1]
    assert out[0] is not out[1]


def test_per_call_local_raw_ref_dedup_preserves_reference_mismatch_detection(tmp_path: Path):
    _clear_pool_caches()
    ref_a = {"objective": 0.9, "saturations_rle": [[0.9, 5], [0.5, 50]], "saturations_decimal_places": 6}
    ref_b = {"objective": 0.9, "saturations_rle": [[0.9, 5], [0.49, 50]], "saturations_decimal_places": 6}
    d1 = _write_attempt(tmp_path / "att-1", {"i1": _make_entry([(0.8, 5), (0.4, 50)], reference=ref_a)})
    d2 = _write_attempt(tmp_path / "att-2", {"i1": _make_entry([(0.7, 5), (0.3, 50)], reference=ref_b)})

    pool = [
        {"attempt_id": "att-1", "evaluation_run_dir": str(d1)},
        {"attempt_id": "att-2", "evaluation_run_dir": str(d2)},
    ]
    with pytest.raises(SolverCheckerError, match="different references"):
        rescore_pool_fast(pool, POOL_METRIC, baseline_contends=True, include_head_to_head=False, use_cache=False)
    assert len(scb._POOL_ATTEMPT_CACHE) == 0
    assert len(scb._REF_RLE_INTERN) == 0
    assert not hasattr(scb, "_LAST_RAW_REF_BY_INST")
    assert _CHART_POOL_RESULT_CACHE_LIMIT <= 256
