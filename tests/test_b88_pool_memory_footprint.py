"""Batch 88: Compact packed-array _RleVector, bounded/zero-retention pool caches, and L0 hot-path parity."""
from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import sys
import tracemalloc
from types import SimpleNamespace

import pytest

import multivac_rsi  # noqa: F401 - activates plugins/*/src
from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
import multivac_rsi_evals_solvers.solver_checker_backend as scb
from multivac_rsi_evals_solvers.solver_checker_backend import (
    _POOL_ATTEMPT_CACHE_LIMIT,
    _REF_RLE_INTERN_LIMIT,
    _RleVector,
    _canonical_rle,
    _canonical_rle_arrays,
    _compare_rle,
    _compare_vectors_bucket,
    _extract_pool_attempt,
    _pool_points,
    _pool_rle_vectors,
    _reclaim_memory,
    _vector_quantiles,
    designate_by_pool_rank,
    expand_rle,
    instance_rows,
    pool_feedback_context,
    pool_vectors,
    rescore_arms_symmetrically,
    rescore_pool_fast,
)

POOL_METRIC = {
    "id": "official_points",
    "objective": "maximize",
    "score": "lexicographic_pool",
    "infeasible_score": 0.0,
    "aggregate": "sum",
    "decimal_places": 6,
    "points_cap": 12,
}


def _make_entry(rle, *, objective=None, feasible=True, decimal_places=6, length=None, reference=None):
    obj = float(rle[0][0]) if (objective is None and rle) else float(objective or 0.0)
    entry = {
        "feasible": feasible,
        "objective": obj,
        "saturations_rle": [list(pair) for pair in rle],
        "saturations_decimal_places": decimal_places,
    }
    if length is not None:
        entry["saturations_length"] = length
    if reference is not None:
        entry["reference"] = reference
    return entry


def _write_attempt(eval_dir: Path, detail: dict) -> str:
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "private_instance_results.json").write_text(json.dumps(detail), encoding="utf-8")
    return str(eval_dir)


def _clear_pool_caches() -> None:
    with scb._POOL_ATTEMPT_CACHE_LOCK:
        scb._POOL_ATTEMPT_CACHE.clear()
        scb._REF_RLE_INTERN.clear()


def test_packed_rle_signed_zero_normalization_and_digest_parity():
    v_neg = _RleVector([(-0.0, 2), (0.0, 3)])
    v_pos = _RleVector([(0.0, 5)])
    v_int = _RleVector([(0, 2), (-0.0, 3)])

    assert v_neg.vals.typecode == "d"
    assert v_neg.counts.typecode == "I"
    assert v_neg.total_len == 5
    assert len(v_neg) == 5
    assert len(v_neg.vals) == 1
    assert math.copysign(1.0, v_neg.vals[0]) == 1.0
    assert v_neg.vals.tobytes() == v_pos.vals.tobytes() == v_int.vals.tobytes()
    assert v_neg.counts.tobytes() == v_pos.counts.tobytes() == v_int.counts.tobytes()
    assert v_neg.digest_key() == v_pos.digest_key() == v_int.digest_key()
    assert hash(v_neg) == hash(v_pos) == hash(v_int)
    assert v_neg == v_pos == v_int
    assert _compare_rle(v_neg, v_pos) == 0
    assert _compare_rle([(-0.0, 2), (0.0, 3)], [(0.0, 5)]) == 0
    assert math.copysign(1.0, _canonical_rle([(-0.0, 2), (0.0, 3)])[0][0]) == 1.0


def test_packed_rle_uint32_to_uint64_count_upgrade_and_comparison():
    big_count = (1 << 32) + 7
    small_vec = _RleVector([(0.9, 100), (0.5, 50)])
    big_vec = _RleVector([(0.9, 100), (0.5, big_count)])
    big_merged = _RleVector([(0.9, 50), (0.9, 50), (0.5, 1 << 32), (0.5, 7)])
    smaller_first = _RleVector([(0.9, 99), (0.5, big_count)])

    assert small_vec.counts.typecode == "I"
    assert big_vec.counts.typecode == "Q"
    assert big_merged.counts.typecode == "Q"
    assert big_vec == big_merged
    assert big_vec.digest_key() == big_merged.digest_key()
    assert hash(big_vec) == hash(big_merged)
    assert big_vec.total_len == 100 + big_count
    assert len(big_vec) == 100 + big_count
    assert small_vec < big_vec
    assert big_vec > small_vec
    assert smaller_first < big_vec
    assert _compare_rle(small_vec, big_vec) == -1
    assert _compare_rle(big_vec, small_vec) == 1
    assert _compare_rle(big_vec, big_merged) == 0

    # Deterministic typecode: identical canonical counts <= 2^32-1 always use 'I'
    edge_u32 = _RleVector([(0.4, 0xFFFFFFFF)])
    assert edge_u32.counts.typecode == "I"
    vals_u32, counts_u32, tlen_u32 = _canonical_rle_arrays([(0.4, 0xFFFFFFFF)])
    assert counts_u32.typecode == "I" and tlen_u32 == 0xFFFFFFFF and len(vals_u32) == 1


def test_packed_rle_value_at_top_mean_and_bucket_quantiles_parity():
    # Include 0.1 repeated runs to exercise exact IEEE-754 left-to-right summation
    pairs = [(0.9, 3), (0.7, 7), (0.1, 45), (0.1, 45), (0.05, 120), (0.0, 30)]
    rle_vec = _RleVector(pairs)
    dense = expand_rle(pairs)

    assert len(rle_vec) == len(dense)
    assert rle_vec.to_tuple() == dense
    for idx in (0, 2, 3, 9, 10, 99, 100, len(dense) - 1, -1, -5):
        assert rle_vec.value_at(idx) == dense[idx]
    with pytest.raises(IndexError):
        rle_vec.value_at(len(dense))
    with pytest.raises(IndexError):
        rle_vec.value_at(-len(dense) - 1)

    assert rle_vec.top_mean(10) == float(sum(dense[:10]) / 10)
    assert rle_vec.top_mean(100) == float(sum(dense[:100]) / 100)
    assert _vector_quantiles(rle_vec) == _vector_quantiles(dense)

    # Compare _compare_vectors_bucket across all 4 combinations (rle/dense x rle/dense)
    others = [
        pairs,
        [(0.91, 3), (0.7, 7), (0.1, 90), (0.05, 120), (0.0, 30)],  # head diff (idx 0)
        [(0.9, 3), (0.7, 7), (0.12, 1), (0.1, 89), (0.05, 120), (0.0, 30)],  # mid diff (idx 10)
        [(0.9, 3), (0.7, 7), (0.1, 90), (0.06, 1), (0.05, 119), (0.0, 30)],  # tail diff (idx 100)
        [(0.9, 3), (0.7, 7), (0.1, 90), (0.05, 120), (0.0, 29)],  # shorter tail diff (idx 249)
        [(0.9, 3), (0.7, 7), (0.1, 90), (0.05, 120), (0.0, 31)],  # longer tail diff (idx 250)
    ]
    for other_pairs in others:
        o_rle = _RleVector(other_pairs)
        o_dense = expand_rle(other_pairs)
        expected = _compare_vectors_bucket(dense, o_dense)
        assert _compare_vectors_bucket(rle_vec, o_rle) == expected
        assert _compare_vectors_bucket(rle_vec, o_dense) == expected
        assert _compare_vectors_bucket(dense, o_rle) == expected

    assert _compare_vectors_bucket(None, rle_vec) == ("worse", "head")
    assert _compare_vectors_bucket(rle_vec, None) == ("better", "head")
    assert _compare_vectors_bucket(None, None) == ("tied", "equal")


def test_packed_rle_pool_points_instance_rows_feedback_and_arms_parity(tmp_path):
    _clear_pool_caches()
    ref_i1 = {"objective": 0.9, "saturations_rle": [[0.9, 5], [0.5, 100]], "saturations_decimal_places": 6}
    ref_i2 = {"objective": 0.9, "saturations_rle": [[0.9, 5], [0.4, 100]], "saturations_decimal_places": 6}
    references = {"i1": ref_i1, "i2": ref_i2}

    eval_root = tmp_path / "heval/evaluation_runs"
    a1_dir = Path(_write_attempt(eval_root / "att-1", {
        "i1": _make_entry([(0.85, 5), (0.4, 100)], reference=ref_i1),
        "i2": _make_entry([(0.80, 5), (0.3, 100)], reference=ref_i2),
    }))
    a2_dir = Path(_write_attempt(eval_root / "att-2", {
        "i1": _make_entry([(0.80, 5), (0.3, 100)], reference=ref_i1),
        "i2": _make_entry([(0.95, 5), (0.5, 100)], reference=ref_i2),
    }))
    a3_dir = eval_root / "att-3"
    a3_dir.mkdir(parents=True)

    results = {
        "i1": _make_entry([(0.82, 5), (0.35, 100)], reference=ref_i1) | {"reason": "ok"},
        "i2": _make_entry([(0.75, 5), (0.25, 100)], reference=ref_i2) | {"reason": "ok"},
    }
    runs = {"i1": {"duration_s": 1.2}, "i2": {"duration_s": 0.8}}
    ids = ["i1", "i2"]
    protocol = {"metric": POOL_METRIC, "references": references}

    # Public pool_vectors preserves dense tuples; _pool_rle_vectors uses packed _RleVector
    dense_pool = pool_vectors(a3_dir, ids, baseline=references, metric=POOL_METRIC)
    rle_pool = _pool_rle_vectors(a3_dir, ids, baseline=references, metric=POOL_METRIC)
    for name in ids:
        assert all(isinstance(v, tuple) for v in dense_pool[name])
        assert all(isinstance(v, _RleVector) for v in rle_pool[name])
        assert tuple(v.to_tuple() for v in rle_pool[name]) == dense_pool[name]
        assert _pool_points(results[name], rle_pool[name], POOL_METRIC) == _pool_points(
            results[name], dense_pool[name], POOL_METRIC
        )
        # Mixed pool also matches
        mixed = (rle_pool[name][0], dense_pool[name][1], rle_pool[name][2])
        assert _pool_points(results[name], mixed, POOL_METRIC) == _pool_points(
            results[name], dense_pool[name], POOL_METRIC
        )

    # pool_feedback_context (_compact=False vs _compact=True) + instance_rows parity
    ctx_dense = pool_feedback_context(a3_dir, ids, results, references, POOL_METRIC, protocol=protocol)
    ctx_compact = pool_feedback_context(
        a3_dir, ids, results, references, POOL_METRIC, protocol=protocol, _compact=True
    )
    assert all(isinstance(v, tuple) for v in ctx_dense["comparison_vectors"].values())
    assert all(isinstance(v, _RleVector) for v in ctx_compact["comparison_vectors"].values())
    assert ctx_dense["best_seen_by_instance"] == ctx_compact["best_seen_by_instance"]
    assert instance_rows(protocol, results, runs, ids, pool_context=ctx_dense) == instance_rows(
        protocol, results, runs, ids, pool_context=ctx_compact
    )
    rows_ref = instance_rows(protocol, results, runs, ids)
    for name in ids:
        assert rows_ref[name]["vs_designated"] == "better"
        assert rows_ref[name]["first_diff_bucket"] == "head"
        assert rows_ref[name]["top10_mean"] == pytest.approx(_vector_quantiles(expand_rle(results[name]["saturations_rle"]))["top10_mean"])
        assert rows_ref[name]["p95"] == pytest.approx(_vector_quantiles(expand_rle(results[name]["saturations_rle"]))["p95"])

    pool_list = [
        {"attempt_id": "att-1", "evaluation_run_dir": str(a1_dir)},
        {"attempt_id": "att-2", "evaluation_run_dir": str(a2_dir)},
    ]
    des = designate_by_pool_rank(pool_list, POOL_METRIC, baseline_contends=True)
    assert des["attempt_id"] == "att-1"
    assert des["rank_by_attempt"]["att-1"] == 1

    # rescore_arms_symmetrically uses compact _RleVector cleanly
    arms = {"arm_a": str(a1_dir), "arm_b": str(a2_dir)}
    arm_scores = rescore_arms_symmetrically(arms, POOL_METRIC)
    assert arm_scores == {"arm_a": 1.0, "arm_b": 1.0}


def test_chart_pool_scores_zero_retention_and_no_last_raw_ref(tmp_path):
    _clear_pool_caches()
    assert not hasattr(scb, "_LAST_RAW_REF_BY_INST")

    base = tmp_path / "run"
    eval_root = base / "heval/evaluation_runs"
    ref_i1 = {"objective": 0.9, "saturations_rle": [[0.9, 5], [0.5, 200]], "saturations_decimal_places": 6}
    a1_dir = _write_attempt(eval_root / "att-1", {"i1": _make_entry([(0.85, 5), (0.4, 200)], reference=ref_i1)})
    a2_dir = _write_attempt(eval_root / "att-2", {"i1": _make_entry([(0.75, 5), (0.3, 200)], reference=ref_i1)})

    res = SolverCheckerEvaluation.chart_pool_scores(
        base,
        ["att-1", "att-2"],
        evaluation_options={"metric": POOL_METRIC},
    )
    assert res is not None
    assert res["designated_attempt"] == "att-2"
    assert res["pool_size"] == 2
    assert len(scb._POOL_ATTEMPT_CACHE) == 0
    assert len(scb._REF_RLE_INTERN) == 0

    # Direct rescore_pool_fast(use_cache=False) leaves caches untouched as well
    pool = [{"attempt_id": "att-1", "evaluation_run_dir": a1_dir},
            {"attempt_id": "att-2", "evaluation_run_dir": a2_dir}]
    out = rescore_pool_fast(pool, POOL_METRIC, baseline_contends=True, include_head_to_head=False, use_cache=False)
    assert out["attempt_id"] == "att-2"
    assert len(scb._POOL_ATTEMPT_CACHE) == 0
    assert len(scb._REF_RLE_INTERN) == 0


def test_cache_limits_lru_eviction_and_no_raw_ref_in_cache(tmp_path):
    _clear_pool_caches()
    assert _POOL_ATTEMPT_CACHE_LIMIT <= 64
    assert _REF_RLE_INTERN_LIMIT <= 64

    total = _POOL_ATTEMPT_CACHE_LIMIT + 6
    for idx in range(total):
        ref = {
            "objective": 0.9,
            "saturations_rle": [[0.9, 1], [round(0.1 + idx * 0.001, 6), 10]],
            "saturations_decimal_places": 6,
        }
        p = Path(_write_attempt(
            tmp_path / f"eval/att-{idx:03d}",
            {"i1": _make_entry([(0.5, 1), (0.2, 10)], reference=ref)},
        )) / "private_instance_results.json"
        extracted = _extract_pool_attempt(f"att-{idx:03d}", p, POOL_METRIC, use_cache=True)
        vec, obj, ref_vec, ref_obj = extracted["i1"]
        assert isinstance(vec, _RleVector)
        assert isinstance(obj, float)
        assert isinstance(ref_vec, _RleVector)
        assert isinstance(ref_obj, float) and not isinstance(ref_obj, dict)

    assert len(scb._POOL_ATTEMPT_CACHE) == _POOL_ATTEMPT_CACHE_LIMIT
    assert len(scb._REF_RLE_INTERN) == _REF_RLE_INTERN_LIMIT
    assert all(isinstance(k, bytes) and len(k) == 32 for k in scb._REF_RLE_INTERN.keys())
    # Verify LRU evicted the earliest entries and kept the latest
    kept_paths = {k[0] for k in scb._POOL_ATTEMPT_CACHE.keys()}
    assert str((tmp_path / "eval/att-000/private_instance_results.json").resolve()) not in kept_paths
    assert str((tmp_path / f"eval/att-{total - 1:03d}/private_instance_results.json").resolve()) in kept_paths
    _clear_pool_caches()


def test_reclaim_memory_platform_and_cdll_safety(monkeypatch):
    # Non-linux never calls ctypes.CDLL
    called = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda name: called.append(name))
    _reclaim_memory()
    assert called == []

    # Linux with failing CDLL(OSError) never raises
    monkeypatch.setattr(sys, "platform", "linux")
    def _boom(name):
        raise OSError("no libc")
    monkeypatch.setattr(ctypes, "CDLL", _boom)
    _reclaim_memory()

    # Linux with working CDLL invokes malloc_trim(0)
    trim_args = []
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name: SimpleNamespace(malloc_trim=lambda arg: trim_args.append((name, arg)) or 1),
    )
    _reclaim_memory()
    assert trim_args == [("libc.so.6", 0)]


def test_packed_rle_vector_memory_footprint_under_1_mib_for_50k_runs():
    pairs = [(round(1.0 - (i % 1000) * 0.001, 6), 2) for i in range(50_000)]
    tracemalloc.start()
    vec = _RleVector(pairs)
    cur, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(vec) == 100_000
    assert len(vec.vals) == 50_000
    # 50k runs * (8 + 4) bytes ~= 600 KiB << 1 MiB (old tuple[tuple] was ~6+ MiB)
    assert cur < 1_048_576
