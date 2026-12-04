"""Batch 68: pool denominator dilution fix, sanitized per_item enrichment, and _solve retry."""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError, PER_TASK_ROW_FIELDS, per_task_rows
from multivac_rsi.heval import AGENT_VISIBLE_RESULT_FIELDS
from multivac_rsi_evals_solvers import solver_checker_backend as scb
from multivac_rsi_evals_solvers.solver_checker_backend import (
    BASELINE,
    SolverCheckerRunner,
    _head_to_head,
    designate_by_pool_rank,
    expand_rle,
    instance_rows,
)

POOL_METRIC = {
    "id": "official_points",
    "score": "lexicographic_pool",
    "objective": "maximize",
    "infeasible_score": 0.0,
    "aggregate": "sum",
    "decimal_places": 6,
    "points_cap": 200,
}

BASE = [[0.95, 4]]
MID = [[0.85, 4]]
GOOD = [[0.75, 4]]
GREAT = [[0.65, 4]]
WORSE = [[1.05, 4]]


def _vec_entry(rle, places=6):
    if rle is None:
        return {"feasible": False, "objective": None, "reason": "infeasible"}
    return {
        "feasible": True,
        "objective": float(rle[0][0]),
        "saturations_rle": rle,
        "saturations_decimal_places": places,
    }


def _write_attempt(root: Path, attempt_id: str, per_instance: dict, *, ref_map=None, score=0.0):
    run_dir = root / attempt_id
    run_dir.mkdir(parents=True, exist_ok=True)
    refs = ref_map or {name: BASE for name in per_instance}
    detail = {}
    for name, rle in per_instance.items():
        ref_rle = refs[name]
        detail[name] = {
            **_vec_entry(rle),
            "reference": {
                "objective": float(ref_rle[0][0]),
                "saturations_rle": ref_rle,
                "saturations_decimal_places": 6,
            },
        }
    (run_dir / "private_instance_results.json").write_text(json.dumps(detail), encoding="utf-8")
    return {"attempt_id": attempt_id, "score": score, "evaluation_run_dir": str(run_dir)}


def _broker_ns(root: Path, scored):
    ranker = lambda pool, baseline_contends=False: designate_by_pool_rank(  # noqa: E731
        pool, POOL_METRIC, baseline_contends=baseline_contends
    )
    ns = SimpleNamespace(pool_ranker=ranker)
    ns.scored_attempts = lambda: tuple(
        {"attempt_id": aid, "score": score, "evaluation_run_dir": str(root / aid)}
        for aid, score in scored
    )
    ns._evaluation_run_dir = lambda aid: root / aid
    ns._pool_designation = functools.partial(EvalBroker._pool_designation, ns)
    ns._public_goals = lambda: [{"id": POOL_METRIC["id"], "direction": "maximize"}]
    ns._history = [object() for _ in scored]
    ns.evaluation_target = {"split": "setB"}
    ns.final_protocol = False
    return ns


# ---------------------------------------------------------------------------
# 1. Pool denominator dilution & same-pool recomputation
# ---------------------------------------------------------------------------

def test_head_to_head_contract():
    instances = ["i1", "i2", "i3", "i4", "i5"]
    vec_a = {"i1": (0.7, 0.5), "i2": (0.8, 0.5), "i3": (0.9, 0.5), "i4": None, "i5": (0.6, 0.5)}
    vec_b = {"i1": (0.8, 0.5), "i2": (0.8, 0.5), "i3": (0.7, 0.5), "i4": None, "i5": None}
    h2h = _head_to_head(vec_a, vec_b, instances)
    assert h2h == {"wins": 2, "ties": 2, "losses": 1}
    assert h2h["wins"] + h2h["ties"] + h2h["losses"] == len(instances)


def test_same_pool_recomputation_eliminates_dilution_and_updates_best_scored(tmp_path):
    """R07 submitted early (stale at-submit 12.0) vs R18 submitted later (stale 8.68)
    must be compared on the exact same pool in pool_share_by_attempt and best_scored_attempt()."""
    instances = [f"inst-{i:02d}" for i in range(12)]
    r07 = {name: GOOD for name in instances}  # beats BASE on 12/12
    # R18 beats R07 on 8 instances, loses on 4, still beats BASE on all 12
    r18 = {
        name: (GREAT if idx < 8 else MID)
        for idx, name in enumerate(instances)
    }
    entries = [_write_attempt(tmp_path, "R07", r07, score=12.0)]
    for k in range(8, 18):
        entries.append(_write_attempt(tmp_path, f"R{k:02d}", {name: [[0.90, 4]] for name in instances}, score=1.0))
    entries.append(_write_attempt(tmp_path, "R18", r18, score=8.68))

    ranked = designate_by_pool_rank(entries, POOL_METRIC, baseline_contends=True)
    assert ranked["attempt_id"] == "R18"
    assert ranked["rank_by_attempt"]["R18"] == 1
    assert ranked["rank_by_attempt"]["R07"] == 2
    r18_share = ranked["pool_share_by_attempt"]["R18"]
    r07_share = ranked["pool_share_by_attempt"]["R07"]
    assert r18_share > r07_share
    assert ranked["vs_designated_by_attempt"]["R18"] == {"wins": 8, "ties": 0, "losses": 4}
    assert ranked["vs_reference_win_rate_by_attempt"]["R18"] == pytest.approx(1.0)
    assert ranked["vs_reference_win_rate_by_attempt"]["R07"] == pytest.approx(1.0)

    prior = [(e["attempt_id"], e["score"]) for e in entries[:-1]]
    ns = _broker_ns(tmp_path, prior)
    improved, told = EvalBroker._pool_improved(ns, "R18", 8.68)
    assert improved is True
    assert told["designated_attempt_id"] == "R18"
    assert told["designated_current_score"] == pytest.approx(r18_share)
    assert told["candidate_current_score"] == pytest.approx(r18_share)
    assert told["score_gap_to_designated"] == pytest.approx(0.0)
    assert told["candidate_rank"] == 1
    assert (told["vs_designated_wins"], told["vs_designated_ties"], told["vs_designated_losses"]) == (8, 0, 4)
    assert told["vs_reference_win_rate"] == pytest.approx(1.0)

    ns_all = _broker_ns(tmp_path, [(e["attempt_id"], e["score"]) for e in entries])
    best = EvalBroker.best_scored_attempt(ns_all)
    assert best["attempt_id"] == "R18"
    assert best["score"] == pytest.approx(ranked["pool_share_by_attempt"]["R18"])
    assert best["score_at_submit"] == pytest.approx(8.68)


def test_vs_designated_across_round1_non_improving_improving_and_rerank(tmp_path):
    instances = ["i1", "i2", "i3", "i4"]
    r01 = {"i1": GOOD, "i2": GOOD, "i3": GOOD, "i4": BASE}
    e1 = _write_attempt(tmp_path, "R01", r01, score=3.0)
    res1 = designate_by_pool_rank([e1], POOL_METRIC, baseline_contends=True)
    assert res1["vs_designated_by_attempt"]["R01"] == {"wins": 3, "ties": 1, "losses": 0}
    assert res1["vs_reference_win_rate_by_attempt"]["R01"] == pytest.approx(0.75)

    e0 = _write_attempt(tmp_path / "tie", "R00", {k: BASE for k in instances}, score=0.0)
    res0 = designate_by_pool_rank([e0], POOL_METRIC, baseline_contends=True)
    assert res0["baseline_leads"] is True
    assert res0["rank_by_attempt"][BASELINE] == 1
    assert res0["rank_by_attempt"]["R00"] == 2
    assert res0["vs_designated_by_attempt"]["R00"] == {"wins": 0, "ties": 4, "losses": 0}

    r02 = {"i1": GOOD, "i2": MID, "i3": BASE, "i4": BASE}
    e2 = _write_attempt(tmp_path, "R02", r02, score=1.5)
    res2 = designate_by_pool_rank([e1, e2], POOL_METRIC, baseline_contends=True)
    assert res2["attempt_id"] == "R01"
    assert res2["vs_designated_by_attempt"]["R02"] == {"wins": 0, "ties": 2, "losses": 2}
    assert res2["vs_reference_win_rate_by_attempt"]["R01"] == pytest.approx(0.75)

    r03 = {"i1": GREAT, "i2": GREAT, "i3": GOOD, "i4": BASE}
    e3 = _write_attempt(tmp_path, "R03", r03, score=3.0)
    res3 = designate_by_pool_rank([e1, e2, e3], POOL_METRIC, baseline_contends=True)
    assert res3["attempt_id"] == "R03"
    assert res3["vs_designated_by_attempt"]["R03"] == {"wins": 2, "ties": 2, "losses": 0}
    assert res3["vs_designated_by_attempt"]["R02"] == {"wins": 0, "ties": 1, "losses": 3}

    res3_final = designate_by_pool_rank([e1, e2, e3], POOL_METRIC, baseline_contends=False)
    assert res3_final["attempt_id"] == "R03"
    assert res3_final["vs_designated_by_attempt"]["R03"] == {"wins": 2, "ties": 2, "losses": 0}
    assert res3_final["vs_reference_win_rate_by_attempt"]["R01"] == pytest.approx(0.75)


def test_heval_exposes_all_eight_new_pool_fields():
    expected = {
        "designated_current_score",
        "candidate_current_score",
        "score_gap_to_designated",
        "candidate_rank",
        "vs_designated_wins",
        "vs_designated_ties",
        "vs_designated_losses",
        "vs_reference_win_rate",
    }
    assert expected <= AGENT_VISIBLE_RESULT_FIELDS


# ---------------------------------------------------------------------------
# 2. per_item enrichment for lexicographic_pool & schema validation
# ---------------------------------------------------------------------------

def test_instance_rows_lexicographic_pool_quantiles_buckets_and_ref_dir_isolation(tmp_path):
    mine_rle = [[0.90, 10], [0.70, 90], [0.50, 100]]
    mine_vec = expand_rle(mine_rle)
    asc = list(reversed(mine_vec))
    pos = 0.95 * (len(asc) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    expected_p95 = asc[lo] + (pos - lo) * (asc[hi] - asc[lo])

    ref_head = [[0.91, 10], [0.70, 90], [0.50, 100]]
    ref_mid = [[0.90, 10], [0.69, 1], [0.70, 89], [0.50, 100]]
    ref_tail = [[0.90, 10], [0.70, 90], [0.51, 1], [0.50, 99]]
    ref_eq = [[0.90, 10], [0.70, 90], [0.50, 100]]

    protocol = {
        "metric": POOL_METRIC,
        "references": {
            "i_head": {"objective": 0.91, "saturations_rle": ref_head, "saturations_decimal_places": 6},
            "i_mid": {"objective": 0.90, "saturations_rle": ref_mid, "saturations_decimal_places": 6},
            "i_tail": {"objective": 0.90, "saturations_rle": ref_tail, "saturations_decimal_places": 6},
            "i_eq": {"objective": 0.90, "saturations_rle": ref_eq, "saturations_decimal_places": 6},
            "i_inf": {"objective": 0.91, "saturations_rle": ref_head, "saturations_decimal_places": 6},
        },
    }
    results = {
        "i_head": _vec_entry(mine_rle) | {"reason": "checked"},
        "i_mid": _vec_entry(mine_rle) | {"reason": "checked"},
        "i_tail": _vec_entry(mine_rle) | {"reason": "checked"},
        "i_eq": _vec_entry(mine_rle) | {"reason": "checked"},
        "i_inf": {"feasible": False, "objective": None, "reason": "infeasible"},
    }
    runs = {k: {"duration_s": 1.0} for k in results}

    rows = instance_rows(protocol, results, runs, list(results))
    assert rows["i_head"]["top10_mean"] == pytest.approx(0.90)
    assert rows["i_head"]["top100_mean"] == pytest.approx(0.72)
    assert rows["i_head"]["p95"] == pytest.approx(expected_p95)
    assert rows["i_head"]["reference_value"] == pytest.approx(0.91)
    assert rows["i_head"]["record_value"] == pytest.approx(0.91)
    assert rows["i_head"]["best_seen_value"] == pytest.approx(0.90)
    assert rows["i_head"]["vs_designated"] == "better"
    assert rows["i_head"]["first_diff_bucket"] == "head"

    assert rows["i_mid"]["vs_designated"] == "worse"
    assert rows["i_mid"]["first_diff_bucket"] == "mid"

    assert rows["i_tail"]["vs_designated"] == "better"
    assert rows["i_tail"]["first_diff_bucket"] == "tail"

    assert rows["i_eq"]["vs_designated"] == "tied"
    assert rows["i_eq"]["first_diff_bucket"] == "equal"

    assert rows["i_inf"]["feasible"] is False
    assert rows["i_inf"]["vs_designated"] == "worse"
    assert rows["i_inf"]["first_diff_bucket"] == "head"
    assert "top10_mean" not in rows["i_inf"]
    assert "p95" not in rows["i_inf"]

    vrows = instance_rows({**protocol, "feedback_detail": "validity"}, results, runs, list(results))
    for r in vrows.values():
        assert set(r) <= {"feasible", "seconds", "note"}

    non_pool = {"metric": {"score": "relative_gap", "objective": "minimize"}, "references": {"i_head": 0.91}}
    prows = instance_rows(non_pool, {"i_head": {"feasible": True, "objective": 0.90, "reason": "checked"}},
                          {"i_head": {"duration_s": 1.0}}, ["i_head"])
    assert set(prows["i_head"]) == {"feasible", "measured_value", "record_value", "seconds", "note"}


def test_per_item_vs_designated_matches_pool_counts_and_ignores_ref_sibling_dirs(tmp_path):
    """Runner-built pool_context ignores ref-* sibling dirs and per_item vs_designated
    counts match designate_by_pool_rank's vs_designated_wins/ties/losses."""
    runs_dir = tmp_path / "evaluation_runs"
    _write_attempt(runs_dir, "ref-0123456789abcdef0123456789abcdef", {"i1": [[0.10, 4]], "i2": [[0.10, 4]]})
    e1 = _write_attempt(runs_dir, "att-1", {"i1": GOOD, "i2": BASE})
    e2_dir = runs_dir / "att-2"
    e2_dir.mkdir(parents=True)

    protocol = {
        "metric": POOL_METRIC,
        "references": {
            "i1": {"objective": 0.95, "saturations_rle": BASE, "saturations_decimal_places": 6},
            "i2": {"objective": 0.95, "saturations_rle": BASE, "saturations_decimal_places": 6},
        },
    }
    results = {
        "i1": _vec_entry(GREAT) | {"reason": "checked"},
        "i2": _vec_entry(BASE) | {"reason": "checked"},
    }
    ctx = scb.pool_feedback_context(e2_dir, ["i1", "i2"], results, protocol["references"], POOL_METRIC)
    rows = instance_rows(protocol, results, {"i1": {"duration_s": 1.0}, "i2": {"duration_s": 1.0}},
                         ["i1", "i2"], pool_context=ctx)
    assert rows["i1"]["best_seen_value"] == pytest.approx(0.65)
    assert rows["i2"]["best_seen_value"] == pytest.approx(0.95)
    e2 = _write_attempt(runs_dir, "att-2", {"i1": GREAT, "i2": BASE})
    ranked = designate_by_pool_rank([e1, e2], POOL_METRIC, baseline_contends=True)
    h2h = ranked["vs_designated_by_attempt"]["att-2"]
    counts = {
        "wins": sum(1 for r in rows.values() if r["vs_designated"] == "better"),
        "ties": sum(1 for r in rows.values() if r["vs_designated"] == "tied"),
        "losses": sum(1 for r in rows.values() if r["vs_designated"] == "worse"),
    }
    assert counts == h2h


def test_eval_broker_per_task_rows_schema_and_disclosure_gates():
    valid = {
        "inst-01": {
            "feasible": True,
            "measured_value": 0.75,
            "record_value": 0.95,
            "reference_value": 0.95,
            "best_seen_value": 0.70,
            "top10_mean": 0.72,
            "top100_mean": 0.61,
            "p95": 0.71,
            "vs_designated": "better",
            "first_diff_bucket": "head",
            "seconds": 2.5,
            "note": "checked",
        }
    }
    assert {"reference_value", "best_seen_value", "top10_mean", "top100_mean", "p95",
            "vs_designated", "first_diff_bucket"} <= PER_TASK_ROW_FIELDS
    parsed = per_task_rows(valid, measured_values_disclosed=True)
    assert parsed["inst-01"]["first_diff_bucket"] == "head"
    assert parsed["inst-01"]["p95"] == pytest.approx(0.71)

    with pytest.raises(EvalBrokerError):
        per_task_rows({"inst-01": {"feasible": True, "measured_value": 0.7, "vs_designated": "win"}})
    with pytest.raises(EvalBrokerError):
        per_task_rows({"inst-01": {"feasible": True, "measured_value": 0.7, "first_diff_bucket": "top"}})
    with pytest.raises(EvalBrokerError):
        per_task_rows({"inst-01": {"feasible": True, "measured_value": 0.7, "vs_designated": 1}})

    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(EvalBrokerError):
            per_task_rows({"inst-01": {"feasible": True, "measured_value": 0.7, "p95": bad}})

    for secret_field in ("measured_value", "reference_value", "best_seen_value",
                         "top10_mean", "top100_mean", "p95"):
        with pytest.raises(EvalBrokerError):
            per_task_rows(
                {"inst-01": {"feasible": True, secret_field: 0.7}},
                measured_values_disclosed=False,
            )


# ---------------------------------------------------------------------------
# 3. _solve mkdir -p / rm -rf retry & diagnostics
# ---------------------------------------------------------------------------

def _dummy_runner(tmp_path):
    notes = []
    journal = SimpleNamespace(append=lambda event, **kw: notes.append((event, kw)))
    host = SimpleNamespace(trajectory_journal=lambda: journal, host_compute=lambda: None)
    protocol = {
        "image": "img@sha256:" + "0" * 64,
        "ready_timeout_s": 60,
        "solver": {
            "argv": ["sh", "{solver}/run.sh", "{instance}", "{output}"],
            "time_limit_s": 10,
            "grace_s": 5,
            "overrun_s": 1,
            "setup_s": 5,
            "threads": 1,
            "cpu": 1,
            "mem_gb": 1,
            "disk_gb": 1,
            "output": "out.json",
        },
        "checker": {"argv": ["true"], "timeout_s": 10, "setup_s": 5, "threads": 1, "cpu": 1, "mem_gb": 1, "disk_gb": 1},
        "checker_only": [],
        "max_output_bytes": 1 << 20,
    }
    runner = SolverCheckerRunner(host, protocol, splits_root=tmp_path / "splits", checker_root=tmp_path / "checker")
    return runner, notes


def test_solve_mkdir_retry_succeeds_and_exhausted_reports_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(scb, "_EXEC_RETRY_DELAYS_S", (0.0, 0.0))
    runner, notes = _dummy_runner(tmp_path)
    split_root = tmp_path / "splits" / "dev"
    (split_root / "inst-a").mkdir(parents=True)
    (split_root / "inst-a" / "data.txt").write_text("x", encoding="utf-8")
    candidate = tmp_path / "cand"
    candidate.mkdir()
    (candidate / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    mkdir_calls = []
    rm_calls = []

    class FakeCompute:
        def __init__(self, fail_mkdir=0, fail_rm=0):
            self.fail_mkdir = fail_mkdir
            self.fail_rm = fail_rm

        def put(self, lease, src, dst):
            pass

        def get(self, lease, src):
            return SimpleNamespace(size_bytes=10)

        def release(self, lease):
            pass

        def exec(self, lease, argv, timeout_s=120, env=None):
            if argv[0] == "mkdir":
                mkdir_calls.append(list(argv))
                if self.fail_mkdir > 0:
                    self.fail_mkdir -= 1
                    return ExecResult(exit_code=1, stdout="out-info", stderr="mkdir: File exists", duration_s=0.1)
                return ExecResult(exit_code=0, stdout="", stderr="", duration_s=0.1)
            if argv[0] == "rm":
                rm_calls.append(list(argv))
                if self.fail_rm > 0:
                    self.fail_rm -= 1
                    return ExecResult(exit_code=2, stdout="", stderr="rm: device busy", duration_s=0.1)
                return ExecResult(exit_code=0, stdout="", stderr="", duration_s=0.1)
            raise AssertionError(f"unexpected exec: {argv}")

    monkeypatch.setattr(runner, "_lease", lambda *a, **kw: "lease-1")
    monkeypatch.setattr(runner, "_launch", lambda *a, **kw: ({"stdout": "", "stderr": ""}, {"exit_code": 0, "timed_out": False, "duration_s": 0.1}))

    runs, _ = runner._solve(FakeCompute(fail_mkdir=1), candidate, split_root, ["inst-a"], "dev", tmp_path / "run1")
    assert runs["inst-a"]["exit_code"] == 0
    assert len(mkdir_calls) == 2
    assert rm_calls[0] == ["rm", "-rf", "/job/out/inst-a"]
    assert any(ev == "solver_checker_exec_retry" and kw["instance"] == "inst-a" for ev, kw in notes)

    mkdir_calls.clear(); rm_calls.clear(); notes.clear()
    with pytest.raises(BackendError) as ei:
        runner._solve(FakeCompute(fail_mkdir=10), candidate, split_root, ["inst-a"], "dev", tmp_path / "run2")
    msg = str(ei.value)
    assert "solver lease could not create an output directory" in msg
    assert "inst-a" in msg and "attempts=3" in msg and "exit_code=1" in msg
    assert "mkdir: File exists" in msg

    notes.clear()
    with pytest.raises(BackendError) as ei2:
        runner._solve(FakeCompute(fail_rm=10), candidate, split_root, ["inst-a"], "dev", tmp_path / "run3")
    msg2 = str(ei2.value)
    assert "solver lease could not clear an instance" in msg2
    assert "inst-a" in msg2 and "attempts=3" in msg2 and "exit_code=2" in msg2
    assert "rm: device busy" in msg2
    assert any(ev == "solver_checker_exec_retry" and kw["operation"] == "clear_instance" for ev, kw in notes)


def test_pool_feedback_context_ignores_finalization_error_siblings(tmp_path):
    runs_dir = tmp_path / "evaluation_runs"
    _write_attempt(runs_dir, "att-valid", {"i1": GOOD})
    failed = _write_attempt(runs_dir, "att-failed", {"i1": [[0.10, 4]]})
    (Path(failed["evaluation_run_dir"]) / "finalization_error.json").write_text(
        json.dumps({"error": "refused"}), encoding="utf-8"
    )
    e2_dir = runs_dir / "att-2"
    e2_dir.mkdir(parents=True)
    references = {"i1": {"objective": 0.95, "saturations_rle": BASE, "saturations_decimal_places": 6}}
    results = {"i1": _vec_entry(MID) | {"reason": "checked"}}

    ctx = scb.pool_feedback_context(e2_dir, ["i1"], results, references, POOL_METRIC)
    # Must ignore att-failed (0.10); best seen across BASE (0.95), att-valid (0.75), att-2 (0.85) is 0.75
    assert ctx["best_seen_by_instance"]["i1"] == pytest.approx(0.75)
    # Comparison champion must be att-valid (GOOD), not att-failed (0.10)
    assert ctx["comparison_vectors"]["i1"] == expand_rle(GOOD)


def test_pool_feedback_context_ignores_symlinked_siblings_and_result_files(tmp_path):
    runs_dir = tmp_path / "evaluation_runs"
    _write_attempt(runs_dir, "att-valid", {"i1": GOOD})

    outside_dir = tmp_path / "outside_dir"
    _write_attempt(outside_dir, "secret", {"i1": [[0.05, 4]]})
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "att-symdir").symlink_to(outside_dir / "secret", target_is_directory=True)

    sym_file_dir = runs_dir / "att-symfile"
    sym_file_dir.mkdir(parents=True)
    (sym_file_dir / "private_instance_results.json").symlink_to(
        outside_dir / "secret" / "private_instance_results.json"
    )

    e2_dir = runs_dir / "att-2"
    e2_dir.mkdir(parents=True)
    references = {"i1": {"objective": 0.95, "saturations_rle": BASE, "saturations_decimal_places": 6}}
    results = {"i1": _vec_entry(MID) | {"reason": "checked"}}

    ctx = scb.pool_feedback_context(e2_dir, ["i1"], results, references, POOL_METRIC)
    assert ctx["best_seen_by_instance"]["i1"] == pytest.approx(0.75)
    assert ctx["comparison_vectors"]["i1"] == expand_rle(GOOD)
