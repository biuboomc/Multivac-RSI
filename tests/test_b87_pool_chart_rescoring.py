"""Batch 87: Fast RLE lexicographic comparison and same-pool chart rescoring for lexicographic_pool runs."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import multivac_rsi  # noqa: F401 - activates plugins/*/src
from multivac_rsi.monitoring.curves import step_chart
from multivac_rsi.run_facts import attempt_summary_from_curve, chart, read_facts
from multivac_rsi.runs_web import card, describe, shown_chart
from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
from multivac_rsi_evals_solvers.solver_checker_backend import (
    SolverCheckerError,
    _canonical_rle,
    _compare_rle,
    _rle_at,
    _RleVector,
    designate_by_pool_rank,
    expand_rle,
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


def _write_attempt_results(eval_dir: Path, per_instance: dict) -> str:
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "private_instance_results.json").write_text(json.dumps(per_instance), encoding="utf-8")
    return str(eval_dir)


def _dense_reference_designate(pool, metric, *, baseline_contends=False):
    from multivac_rsi_evals_solvers.solver_checker_backend import (
        BASELINE,
        _POOL_MODE,
        _attempt_details,
        _is_measured,
        _points_cap,
        _reference_vector,
        _vector_at,
        reference_objective,
    )

    cap = _points_cap(metric)
    details = _attempt_details(pool)
    order = {str(item["attempt_id"]): idx for idx, item in enumerate(pool)}
    instances = sorted({name for detail in details.values() for name in detail})
    vectors = {name: {} for name in instances}
    baseline = {}
    ref_objs = {}
    objectives = {aid: [] for aid in details}
    for aid, detail in details.items():
        for name in instances:
            entry = detail.get(name)
            if not isinstance(entry, dict):
                vectors[name][aid] = None
                continue
            ref = _reference_vector(entry.get("reference"), metric) if name not in baseline else None
            if ref is not None:
                baseline[name] = ref
                ref_objs[name] = reference_objective(entry.get("reference"))
            if _is_measured(entry, _POOL_MODE):
                vectors[name][aid] = _vector_at(entry, metric)
                objectives[aid].append(float(entry["objective"]))
            else:
                vectors[name][aid] = None
    contenders = ([BASELINE] if (baseline_contends and baseline) else []) + list(details)
    if baseline:
        for name in instances:
            vectors[name][BASELINE] = baseline.get(name)
        objectives[BASELINE] = list(ref_objs.values())
        order[BASELINE] = -1
    points, best_known = {}, {}
    for aid in contenders:
        total, unbeaten = 0.0, 0
        for name in instances:
            mine = vectors[name][aid]
            others = [vectors[name][other] for other in contenders if other != aid]
            if name in baseline and aid != BASELINE and not baseline_contends:
                others.append(baseline[name])
            if mine is None:
                continue
            nb = sum(1 for other in others if other is not None and other < mine)
            total += max(0, cap - nb)
            unbeaten += nb == 0
        points[aid] = total
        best_known[aid] = unbeaten
    ranked = sorted(
        contenders,
        key=lambda a: (-points[a], -best_known[a], max(objectives[a]) if objectives[a] else float("inf"), order[a]),
    )
    winner = ranked[0]
    used = "none"
    if len(ranked) > 1:
        def key(a):
            return (-points[a], -best_known[a], max(objectives[a]) if objectives[a] else float("inf"), order[a])
        first, second = key(winner), key(ranked[1])
        for label, a, b in zip(("points", "best_known_instances", "worst_instance_mlu", "earlier_attempt"), first, second):
            if a != b:
                used = "none" if label == "points" else label
                break
    return {
        "attempt_id": None if winner == BASELINE else winner,
        **({"baseline_leads": winner == BASELINE} if baseline_contends else {}),
        "points_final_by_attempt": points,
        "rank_by_attempt": {aid: i + 1 for i, aid in enumerate(ranked)},
        "tie_break_used": used,
    }


def test_rle_canonicalization_comparison_and_validation():
    assert _canonical_rle([(1.0, 2), (1.0, 3)]) == ((1.0, 5),)
    assert _canonical_rle([(-0.0, 2), (0.0, 3)]) == ((-0.0, 5),)
    assert _compare_rle([(1.0, 2), (1.0, 3)], [(1.0, 5)]) == 0
    assert _RleVector([(1.0, 2), (1.0, 3)]) == _RleVector([(1.0, 5)])

    samples = [
        [(-0.5, 3), (-0.5, 2)],
        [(-0.0, 4)],
        [(0.0, 4)],
        [(0.0, 5)],
        [(0.5, 2), (0.2, 3)],
        [(0.5, 3), (0.1, 2)],
        [(0.5, 3), (0.1, 3)],
        [(1, 1000), (0.25, 2000)],
        [(1.0, 1001), (0.25, 1999)],
    ]
    for a in samples:
        for b in samples:
            da, db = expand_rle(a), expand_rle(b)
            expected = -1 if da < db else (1 if da > db else 0)
            assert _compare_rle(a, b) == expected
            va, vb = _RleVector(a), _RleVector(b)
            assert (va < vb) is (da < db)
            assert (va <= vb) is (da <= db)
            assert (va > vb) is (da > db)
            assert (va >= vb) is (da >= db)
            assert (va == vb) is (da == db)
            assert (va != vb) is (da != db)

    # Validation parity
    assert _rle_at(_make_entry([(0.5, 2), (0.5, 3)], length=5), POOL_METRIC) == ((0.5, 5),)
    with pytest.raises(SolverCheckerError):
        _rle_at(_make_entry([(0.5, 2)], decimal_places=4), POOL_METRIC)
    with pytest.raises(SolverCheckerError):
        _rle_at(_make_entry([(0.5, 2)], decimal_places=True), POOL_METRIC)
    with pytest.raises(SolverCheckerError):
        _rle_at(_make_entry([(float("nan"), 1)]), POOL_METRIC)
    with pytest.raises(SolverCheckerError):
        _rle_at(_make_entry([(0.5, 0)]), POOL_METRIC)
    with pytest.raises(SolverCheckerError):
        _rle_at(_make_entry([(0.5, True)]), POOL_METRIC)
    with pytest.raises(SolverCheckerError):
        _rle_at(_make_entry([]), POOL_METRIC)
    with pytest.raises(SolverCheckerError):
        _rle_at(_make_entry([(0.5, 2)], length=3), POOL_METRIC)


def test_fast_rle_designate_parity_ties_infeasible_and_baseline(tmp_path):
    ref_i1 = {"objective": 0.9, "saturations_rle": [[0.9, 1], [0.5, 2]], "saturations_decimal_places": 6}
    ref_i2 = {"objective": 0.9, "saturations_rle": [[0.9, 1], [0.4, 2]], "saturations_decimal_places": 6}

    # Unmerged RLEs on a2 match merged RLE on a1 (tie!), a3 is infeasible on i2, a4 beats all on i1
    pool = [
        {
            "attempt_id": "a1",
            "evaluation_run_dir": _write_attempt_results(
                tmp_path / "eval/a1",
                {
                    "i1": _make_entry([(0.6, 5), (0.3, 2)], reference=ref_i1),
                    "i2": _make_entry([(0.6, 5), (0.2, 2)], reference=ref_i2),
                },
            ),
        },
        {
            "attempt_id": "a2",
            "evaluation_run_dir": _write_attempt_results(
                tmp_path / "eval/a2",
                {
                    "i1": _make_entry([(0.6, 2), (0.6, 3), (0.3, 2)], reference=ref_i1),
                    "i2": _make_entry([(0.6, 1), (0.6, 4), (0.2, 2)], reference=ref_i2),
                },
            ),
        },
        {
            "attempt_id": "a3",
            "evaluation_run_dir": _write_attempt_results(
                tmp_path / "eval/a3",
                {
                    "i1": _make_entry([(0.4, 5), (0.2, 2)], reference=ref_i1),
                    "i2": _make_entry([(0.1, 1)], feasible=False, reference=ref_i2),
                },
            ),
        },
        {
            "attempt_id": "a4",
            "evaluation_run_dir": _write_attempt_results(
                tmp_path / "eval/a4",
                {
                    "i1": _make_entry([(0.4, 5), (0.1, 2)], reference=ref_i1),
                    "i2": _make_entry([(0.7, 5), (0.2, 2)], reference=ref_i2),
                },
            ),
        },
    ]

    for bc in (False, True):
        fast = designate_by_pool_rank(pool, POOL_METRIC, baseline_contends=bc)
        ref = _dense_reference_designate(pool, POOL_METRIC, baseline_contends=bc)
        for key in ("attempt_id", "points_final_by_attempt", "rank_by_attempt", "tie_break_used"):
            assert fast[key] == ref[key]
        if bc:
            assert fast["baseline_leads"] == ref["baseline_leads"]
        fast_noh2h = rescore_pool_fast(pool, POOL_METRIC, baseline_contends=bc, include_head_to_head=False)
        assert fast_noh2h["points_final_by_attempt"] == ref["points_final_by_attempt"]
        assert fast_noh2h["rank_by_attempt"] == ref["rank_by_attempt"]

    # Baseline-leads case
    losing_pool = [
        {
            "attempt_id": "weak-1",
            "evaluation_run_dir": _write_attempt_results(
                tmp_path / "eval/weak-1",
                {"i1": _make_entry([(0.95, 1), (0.5, 2)], reference=ref_i1)},
            ),
        }
    ]
    res_bl = designate_by_pool_rank(losing_pool, POOL_METRIC, baseline_contends=True)
    assert res_bl["baseline_leads"] is True
    assert res_bl["attempt_id"] is None


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _build_synthetic_pool_run(run: Path) -> None:
    instances = [f"inst-{i:02d}" for i in range(12)]
    ref_map = {
        name: {"objective": 0.9, "saturations_rle": [[0.9, 1], [0.5, 4]], "saturations_decimal_places": 6}
        for name in instances
    }
    # v1 beats baseline on all 12; v2 beats v1 on 10 and ties on 2; v3 beats v2 on 9 and ties on 3.
    # Thus true strength is ref < v1 < v2 < v3, while at-submit scores drop (12.0 -> 12.0 -> 10.5).
    v1_detail = {name: _make_entry([(0.7, 1), (0.5, 4)], reference=ref_map[name]) for name in instances}
    v2_detail = {
        name: _make_entry([(0.5 if idx < 10 else 0.7, 1), (0.5, 4)], reference=ref_map[name])
        for idx, name in enumerate(instances)
    }
    v3_detail = {
        name: _make_entry([(0.3 if idx < 9 else (0.5 if idx < 10 else 0.7), 1), (0.5, 4)], reference=ref_map[name])
        for idx, name in enumerate(instances)
    }
    _write_attempt_results(run / "heval/evaluation_runs/v1", v1_detail)
    _write_attempt_results(run / "heval/evaluation_runs/v2", v2_detail)
    _write_attempt_results(run / "heval/evaluation_runs/v3", v3_detail)

    (run / "control").mkdir(parents=True, exist_ok=True)
    (run / "control/run_config.json").write_text(
        json.dumps(
            {
                "schema_version": "multivac_rsi.run_config.v1",
                "agent": {"harness": "codex", "driver": {"model": "test-model"}},
                "task_setup": {
                    "plugin": "configured",
                    "options": {
                        "evaluation": {
                            "plugin": "solver-checker",
                            "options": {"metric": POOL_METRIC},
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (run / "task_spec.json").write_text(
        json.dumps(
            {
                "task_id": "synthetic-pool-task",
                "extra": {
                    "run_intent": {
                        "evaluation": {
                            "baseline": {"metric": "official_points"},
                            "metrics": [{"id": "official_points", "direction": "maximize"}],
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (run / "heval/broker_state.json").write_text(
        json.dumps(
            {
                "last_result": {"primary_metric": "official_points"},
                "selected_attempt_id": None,
                "history": [
                    {"attempt_id": "v1", "rationale": "First baseline improvement"},
                    {"attempt_id": "v2", "rationale": "Second improvement"},
                    {"attempt_id": "v3", "rationale": "Third best improvement"},
                ],
            }
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        run / "ledger.jsonl",
        [
            {"ts": 100.0, "kind": "llm", "charged": True, "tokens": 100, "gpu_s": 0},
            {"ts": 200.0, "kind": "llm", "charged": True, "tokens": 200, "gpu_s": 0},
            {"ts": 300.0, "kind": "llm", "charged": True, "tokens": 300, "gpu_s": 0},
            {"ts": 400.0, "kind": "llm", "charged": True, "tokens": 400, "gpu_s": 0},
        ],
    )
    _write_jsonl(
        run / "gate_audit.jsonl",
        [
            {"ts": 190.0, "op": "eval.submit_attempt", "ok": True, "attempt_id": "v1"},
            {"ts": 290.0, "op": "eval.submit_attempt", "ok": True, "attempt_id": "v2"},
            {"ts": 390.0, "op": "eval.submit_attempt", "ok": True, "attempt_id": "v3"},
        ],
    )
    _write_jsonl(
        run / "monitor_trajectory.jsonl",
        [
            {"ts": 120.0, "event": "reference_completed", "ok": True, "attempt_id": "ref-0",
             "metrics": {"official_points": 0.0}},
            {"ts": 195.0, "event": "submit", "ok": True, "attempt_id": "v1", "aggregate": 12.0},
            {"ts": 295.0, "event": "submit", "ok": True, "attempt_id": "v2", "aggregate": 12.0},
            {"ts": 395.0, "event": "submit", "ok": True, "attempt_id": "v3", "aggregate": 10.5},
        ],
    )


def test_step_chart_rescores_pool_and_climbs_genuinely(tmp_path):
    run = tmp_path / "pool-run"
    _build_synthetic_pool_run(run)

    curve = step_chart(run)
    assert curve["status"] == "ok"
    assert curve["pool_rescored"] is True
    assert curve["pool_size"] == 3
    assert curve["designated_attempt"] == "v3"

    pts = {p["attempt_id"]: p for p in curve["points"]}
    assert pts["ref-0"]["score"] == pytest.approx(0.0)
    assert pts["ref-0"]["score_at_submit"] == pytest.approx(0.0)
    assert pts["v1"]["score_at_submit"] == pytest.approx(12.0)
    assert pts["v2"]["score_at_submit"] == pytest.approx(12.0)
    assert pts["v3"]["score_at_submit"] == pytest.approx(10.5)

    # Strictly climbing same-pool scores: v1 < v2 < v3
    assert pts["v1"]["score"] < pts["v2"]["score"] < pts["v3"]["score"]
    assert pts["v1"]["improved"] is True
    assert pts["v2"]["improved"] is True
    assert pts["v3"]["improved"] is True
    assert pts["v3"]["pool_rank"] == 1
    assert pts["v3"]["pool_size"] == 3
    assert pts["v3"]["best"] == pytest.approx(pts["v3"]["score"])

    # Runs UI / facts surface
    summary = attempt_summary_from_curve(curve)
    assert summary["pool_rescored"] is True
    assert summary["pool_size"] == 3
    assert summary["best"] == pytest.approx(pts["v3"]["score"])
    assert summary["gain"] == pytest.approx(pts["v3"]["score"] - pts["v1"]["score"])

    facts = read_facts(run)
    facts.attempts = summary
    described = describe(facts, set())
    assert described["pool_rescored"] is True
    assert described["pool_size"] == 3
    assert described["best"] == pytest.approx(pts["v3"]["score"])

    card_data = card(facts, SimpleNamespace(feed=lambda _p: SimpleNamespace(last_place=lambda: None, last=lambda: None)))
    assert card_data["pool_rescored"] is True
    assert card_data["pool_size"] == 3

    redacted = shown_chart(curve, secrets=(), site=())
    assert redacted["pool_rescored"] is True
    assert redacted["designated_attempt"] == "v3"
    assert redacted["points"][-1]["score_at_submit"] == pytest.approx(10.5)
    assert redacted["points"][-1]["pool_rank"] == 1


def test_non_pool_runs_remain_unchanged_and_broker_state_invalidates_cache(tmp_path):
    # 1. Non-pool run (e.g. relative_gap metric on solver-checker, or no evaluation plugin)
    non_pool = tmp_path / "non-pool"
    (non_pool / "control").mkdir(parents=True, exist_ok=True)
    (non_pool / "control/run_config.json").write_text(
        json.dumps(
            {
                "task_setup": {
                    "plugin": "configured",
                    "options": {
                        "evaluation": {
                            "plugin": "solver-checker",
                            "options": {"metric": {"id": "gap", "score": "relative_gap", "objective": "minimize"}},
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    (non_pool / "task_spec.json").write_text(
        json.dumps(
            {
                "task_id": "non-pool",
                "extra": {
                    "run_intent": {
                        "evaluation": {
                            "baseline": {"metric": "gap"},
                            "metrics": [{"id": "gap", "direction": "minimize"}],
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (non_pool / "heval").mkdir(parents=True, exist_ok=True)
    (non_pool / "heval/broker_state.json").write_text(json.dumps({"last_result": {"primary_metric": "gap"}}))
    _write_jsonl(non_pool / "ledger.jsonl", [{"ts": 100.0, "charged": True, "tokens": 10, "gpu_s": 0}])
    _write_jsonl(non_pool / "gate_audit.jsonl", [{"ts": 150.0, "op": "eval.submit_attempt", "ok": True, "attempt_id": "a1"}])
    _write_jsonl(
        non_pool / "monitor_trajectory.jsonl",
        [
            {"ts": 110.0, "event": "reference_completed", "ok": True, "attempt_id": "ref", "metrics": {"gap": 0.5}},
            {"ts": 160.0, "event": "submit", "ok": True, "attempt_id": "a1", "aggregate": 0.25},
        ],
    )

    assert SolverCheckerEvaluation.chart_pool_scores(
        non_pool, ["a1"], evaluation_options={"metric": {"id": "gap", "score": "relative_gap"}}
    ) is None
    np_curve = step_chart(non_pool)
    assert "pool_rescored" not in np_curve
    assert "pool_size" not in np_curve
    assert np_curve["points"][1]["score"] == pytest.approx(0.25)
    assert np_curve["points"][1]["best"] == pytest.approx(0.25)
    assert np_curve["points"][1]["improved"] is True
    assert "score_at_submit" not in np_curve["points"][1]
    assert "pool_rescored" not in attempt_summary_from_curve(np_curve)

    # 2. run_facts.chart() cache invalidation when heval/broker_state.json changes
    pool_run = tmp_path / "cached-pool"
    _build_synthetic_pool_run(pool_run)
    first_curve = chart(pool_run)
    assert first_curve["points"][-1]["label"] == "Third best improvement"

    bs_path = pool_run / "heval/broker_state.json"
    bs = json.loads(bs_path.read_text(encoding="utf-8"))
    bs["history"][-1]["rationale"] = "Updated rationale after round completion."
    bs_path.write_text(json.dumps(bs), encoding="utf-8")

    refreshed_curve = chart(pool_run)
    assert refreshed_curve["points"][-1]["label"] == "Updated rationale after round completion"


def test_chart_pool_scores_rejects_out_of_tree_and_symlink_handle_run_dir(tmp_path):
    base = tmp_path / "run"
    (base / "heval/evaluation_runs").mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside_eval"
    _write_attempt_results(outside, {"i1": _make_entry([(0.1, 2)])})

    sym_outside = base / "heval/sym_outside"
    sym_outside.symlink_to(outside, target_is_directory=True)

    real_inside = base / "heval/alt_evals/v_real"
    _write_attempt_results(real_inside, {"i1": _make_entry([(0.4, 2)])})

    sym_inside = base / "heval/sym_inside"
    sym_inside.symlink_to(real_inside, target_is_directory=True)

    sym_file_dir = base / "heval/alt_evals/v_sym_file"
    sym_file_dir.mkdir(parents=True, exist_ok=True)
    (sym_file_dir / "private_instance_results.json").symlink_to(outside / "private_instance_results.json")

    state = {
        "candidate_evaluations": {
            "v_outside": {"handle": {"run_dir": str(outside)}},
            "v_sym_out": {"handle": {"run_dir": str(sym_outside)}},
            "v_sym_in": {"handle": {"run_dir": str(sym_inside)}},
            "v_sym_file": {"handle": {"run_dir": str(sym_file_dir)}},
            "v_ok": {"handle": {"run_dir": str(real_inside)}},
        }
    }
    opts = {"metric": POOL_METRIC}

    # All-unsafe entries are ignored -> returns None
    assert SolverCheckerEvaluation.chart_pool_scores(
        base, ["v_outside", "v_sym_out", "v_sym_in", "v_sym_file"],
        evaluation_options=opts, state=state,
    ) is None

    # Only the strictly contained non-symlink entry is accepted
    res = SolverCheckerEvaluation.chart_pool_scores(
        base, ["v_outside", "v_sym_out", "v_sym_in", "v_sym_file", "v_ok"],
        evaluation_options=opts, state=state,
    )
    assert res is not None
    assert list(res["points"]) == ["v_ok"]
    assert res["pool_size"] == 1


def test_non_dict_instance_entry_handled_cleanly_without_unpack_error(tmp_path):
    ref_i1 = {"objective": 0.9, "saturations_rle": [[0.9, 1], [0.5, 2]], "saturations_decimal_places": 6}
    pool = [
        {
            "attempt_id": "a1",
            "evaluation_run_dir": _write_attempt_results(
                tmp_path / "eval/a1",
                {
                    "i1": _make_entry([(0.6, 1), (0.4, 2)], reference=ref_i1),
                    "inst_bad": "not-a-dict",
                },
            ),
        },
        {
            "attempt_id": "a2",
            "evaluation_run_dir": _write_attempt_results(
                tmp_path / "eval/a2",
                {
                    "i1": _make_entry([(0.4, 1), (0.4, 2)], reference=ref_i1),
                    "inst_bad": _make_entry([(0.3, 1), (0.3, 2)]),
                },
            ),
        },
    ]
    for bc in (False, True):
        fast = designate_by_pool_rank(pool, POOL_METRIC, baseline_contends=bc)
        ref = _dense_reference_designate(pool, POOL_METRIC, baseline_contends=bc)
        assert fast["attempt_id"] == ref["attempt_id"] == "a2"
        assert fast["points_final_by_attempt"] == ref["points_final_by_attempt"]
        assert fast["rank_by_attempt"] == ref["rank_by_attempt"]
    noh2h = rescore_pool_fast(pool, POOL_METRIC, baseline_contends=True, include_head_to_head=False)
    assert noh2h["attempt_id"] == "a2"


def test_chart_pool_scores_ranks_candidates_1_to_n_when_baseline_outranks_candidate(tmp_path, monkeypatch):
    base = tmp_path / "run"
    ref_i1 = {"objective": 0.5, "saturations_rle": [[0.5, 1], [0.5, 2]], "saturations_decimal_places": 6}
    # v2 beats baseline, v1 loses to baseline -> v2 > baseline > v1
    _write_attempt_results(
        base / "heval/evaluation_runs/v1",
        {"i1": _make_entry([(0.8, 1), (0.5, 2)], reference=ref_i1)},
    )
    _write_attempt_results(
        base / "heval/evaluation_runs/v2",
        {"i1": _make_entry([(0.2, 1), (0.5, 2)], reference=ref_i1)},
    )
    res = SolverCheckerEvaluation.chart_pool_scores(
        base, ["v1", "v2"], evaluation_options={"metric": POOL_METRIC}
    )
    assert res is not None
    assert res["pool_size"] == 2
    assert res["designated_attempt"] == "v2"
    assert res["ranks"] == {"v2": 1, "v1": 2}
    assert all(1 <= r <= res["pool_size"] for r in res["ranks"].values())

    # Also verify tied raw ranks map cleanly (1, 1, 3) when rescore_pool_fast emits tied ranks
    from multivac_rsi_evals_solvers import solver_checker_backend as scb
    monkeypatch.setattr(
        scb,
        "rescore_pool_fast",
        lambda *a, **kw: {
            "attempt_id": None,
            "pool_share_by_attempt": {"v1": 1.0, "v2": 1.0, "<baseline>": 2.0},
            "rank_by_attempt": {"<baseline>": 1, "v1": 2, "v2": 2},
        },
    )
    tied = SolverCheckerEvaluation.chart_pool_scores(
        base, ["v1", "v2"], evaluation_options={"metric": POOL_METRIC}
    )
    assert tied["pool_size"] == 2
    assert tied["designated_attempt"] is None
    assert tied["ranks"] == {"v1": 1, "v2": 1}


def test_step_chart_clears_unrescored_candidate_score_so_at_submit_never_hijacks_best(tmp_path):
    run = tmp_path / "partial-pool"
    _build_synthetic_pool_run(run)
    # Remove v1's private_instance_results.json; v1 had at-submit aggregate=12.0
    # while v2 and v3 rescore to ~0.5..1.5 on the 2-attempt pool.
    (run / "heval/evaluation_runs/v1/private_instance_results.json").unlink()

    curve = step_chart(run)
    assert curve["pool_rescored"] is True
    assert curve["pool_size"] == 2
    pts = {p["attempt_id"]: p for p in curve["points"]}
    assert pts["v1"]["score"] is None
    assert pts["v1"]["score_at_submit"] == pytest.approx(12.0)
    assert pts["v1"]["pool_rank"] is None
    assert pts["v1"]["improved"] is None
    assert pts["v3"]["best"] == pytest.approx(pts["v3"]["score"])
    assert pts["v3"]["best"] < 12.0
    summary = attempt_summary_from_curve(curve)
    assert summary["best"] == pytest.approx(pts["v3"]["score"])
    assert summary["best"] < 12.0
