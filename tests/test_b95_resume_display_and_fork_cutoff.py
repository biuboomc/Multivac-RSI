from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from multivac_rsi.budget import BudgetSpec
from multivac_rsi.child_runs import fork_layer_chain
from multivac_rsi.monitoring.curves import curves, step_chart
from multivac_rsi.run_fork import _attempt_cutoff_ts, _copy_ledger_prefix, _copy_trajectory_prefix


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_step_chart_excludes_covered_child_run_rollups_from_stack_tokens(tmp_path: Path) -> None:
    root = tmp_path / "stack3"
    mid = root / "children" / "l001-mid" / "run"
    leaf = mid / "children" / "l001-leaf" / "run"

    _write_jsonl(root / "ledger.jsonl", [
        {"ts": 100.0, "kind": "llm", "charged": True, "tokens": 5_000, "gpu_s": 0.0},
        # Covered child rollup (must NOT be double-counted):
        {"ts": 500.0, "kind": "child_run", "ref": "child:l001-mid", "charged": True, "tokens": 170_000, "gpu_s": 10.0},
        # Uncovered child rollup (no directory in runs_under -> still counted):
        {"ts": 510.0, "kind": "child_run", "ref": "child:l999-missing", "charged": True, "tokens": 500, "gpu_s": 0.0},
    ])
    _write_jsonl(mid / "ledger.jsonl", [
        {"ts": 150.0, "kind": "llm", "charged": True, "tokens": 20_000, "gpu_s": 0.0},
        # Covered child rollups including resumed-episode :ep:<ms> delta (must NOT be double-counted):
        {"ts": 490.0, "kind": "child_run", "ref": "child:l001-leaf", "charged": True, "tokens": 140_000, "gpu_s": 9.0},
        {"ts": 495.0, "kind": "child_run", "ref": "child:l001-leaf:ep:495000", "charged": True, "tokens": 10_000, "gpu_s": 1.0},
    ])
    _write_jsonl(leaf / "ledger.jsonl", [
        {"ts": 200.0, "kind": "llm", "charged": True, "tokens": 150_000, "gpu_s": 10.0},
    ])
    (leaf / "heval").mkdir(parents=True, exist_ok=True)
    (leaf / "heval" / "broker_state.json").write_text(json.dumps({
        "history": [{"attempt_id": "att-1", "score": 9.5, "rationale": "r1"}],
        "last_result": {"primary_metric": "score"},
        "scores": {"att-1": 9.5},
        "selected_attempt_id": "att-1",
    }), encoding="utf-8")
    _write_jsonl(leaf / "gate_audit.jsonl", [
        {"ts": 210.0, "op": "eval.submit_attempt", "ok": True, "attempt_id": "att-1"},
    ])
    _write_jsonl(leaf / "monitor_trajectory.jsonl", [
        {"ts": 210.0, "event": "submit", "attempt_id": "att-1", "ok": True, "aggregate": 9.5},
    ])

    chart = step_chart(root)
    assert chart["status"] == "ok"
    # 5_000 (L3) + 20_000 (L2) + 150_000 (L1) + 500 (uncovered L999) = 175_500 (NOT 495_500!)
    assert chart["total_tokens"] == 175_500
    assert chart["points"][0]["stack_tokens"] == 175_000
    rows = curves(root)
    assert len(rows) == 1
    assert rows[0]["stack_tokens"] == 175_000
    assert rows[0]["stack_gpu_s"] == 10.0


def test_fork_cutoff_parses_iso_ts_and_truncates_leaf_and_upper_layers(tmp_path: Path) -> None:
    src = tmp_path / "src_stack"
    child_wrapper = src / "children" / "l001-leaf"
    leaf = child_wrapper / "run"
    for d in (src, leaf):
        (d / "control").mkdir(parents=True, exist_ok=True)

    # att-2 completes at 2026-12-08T12:11:34Z (1796731894.0)
    t_start = 1796700000.0
    t_before = 1796731000.0
    t_exhaust = 1796730761.0
    t_submit = 1796731894.0
    t_after = 1796732100.0
    t_exit = 1796734500.0

    # Upper layer (L2) has pre-cutoff LLM, bogus exhaustion, post-cutoff LLM, child_run rollup, and stale agent_process
    _write_jsonl(src / "ledger.jsonl", [
        {"ts": t_start, "kind": "note", "ref": "budget.start", "charged": False, "tokens": 0, "gpu_s": 0.0, "wall_s": 0.0, "data": {"started_at_wall": t_start}},
        {"ts": t_before - 500, "kind": "child_run", "ref": "child:l000-earlier-sibling", "charged": True, "tokens": 4200, "gpu_s": 0.0, "wall_s": 20.0},
        {"ts": t_before, "kind": "llm", "ref": "u1", "charged": True, "tokens": 1000, "gpu_s": 0.0, "wall_s": 0.0},
        {"ts": t_before + 10, "kind": "child_run", "ref": "child:l001-leaf:ep:1796731010000", "charged": True, "tokens": 1234, "gpu_s": 0.0, "wall_s": 5.0},
        {"ts": t_after, "kind": "llm", "ref": "u2-post", "charged": True, "tokens": 9999, "gpu_s": 0.0, "wall_s": 0.0},
        {"ts": t_exit, "kind": "child_run", "ref": "child:l001-leaf", "charged": True, "tokens": 50000, "gpu_s": 0.0, "wall_s": 100.0},
    ])
    _write_jsonl(src / "monitor_trajectory.jsonl", [
        {"ts": "2026-12-08T11:30:00Z", "event": "layer_started", "index": 1},
        {"ts": "2026-12-08T11:52:41Z", "event": "layer_upper_exhausted", "reason": "non_recoverable"},
        {"ts": "2026-12-08T11:35:00Z", "event": "child_run_finished", "child_id": "l000-earlier-sibling", "state": "completed"},
        {"ts": "2026-12-08T12:52:26Z", "event": "child_run_finished", "child_id": "l001-leaf", "state": "failed"},
        {"ts": "2026-12-08T12:56:02Z", "event": "agent_session_end", "stop_reason": "upper_graceful_finish"},
    ])
    (src / "agent_process" / "native_trace").mkdir(parents=True, exist_ok=True)
    (src / "agent_process" / "report.json").write_text('{"ok": false}\n', encoding="utf-8")
    (src / "agent_process" / "native_trace" / "session_evidence.tar.gz").write_bytes(b"stale")
    (child_wrapper / "child.json").write_text(json.dumps({"child_id": "l001-leaf", "state": "failed", "run_dir": str(leaf)}), encoding="utf-8")

    # Leaf layer (L1) has ISO-8601 submit timestamp for att-2 + post-att-2 LLM + research_closed
    (leaf / "heval").mkdir(parents=True, exist_ok=True)
    (leaf / "heval" / "broker_state.json").write_text(json.dumps({
        "history": [{"attempt_id": "att-1"}, {"attempt_id": "att-2"}],
        "scores": {"att-1": 1.0, "att-2": 2.0},
    }), encoding="utf-8")
    _write_jsonl(leaf / "ledger.jsonl", [
        {"ts": t_start, "kind": "note", "ref": "budget.start", "charged": False, "tokens": 0, "gpu_s": 0.0, "wall_s": 0.0, "data": {"started_at_wall": t_start}},
        {"ts": t_before, "kind": "llm", "ref": "l1-before", "charged": True, "tokens": 2000, "gpu_s": 0.0, "wall_s": 0.0},
        {"ts": t_after, "kind": "llm", "ref": "l1-post", "charged": True, "tokens": 7777, "gpu_s": 0.0, "wall_s": 0.0},
    ])
    _write_jsonl(leaf / "monitor_trajectory.jsonl", [
        {"ts": "2026-12-08T11:52:43Z", "event": "research_closed", "via": "upper_layer_exhausted"},
        {"ts": "2026-12-08T12:11:34Z", "event": "submit", "attempt_id": "att-2", "ok": True},
        {"ts": "2026-12-08T12:20:00Z", "event": "agent_session_end", "stop_reason": "upper_graceful_finish"},
    ])

    from multivac_rsi.run_fork import _parse_event_ts
    assert _parse_event_ts("2026-12-08T12:11:34") == t_submit
    assert _attempt_cutoff_ts(leaf, "att-2") == t_submit

    dst = tmp_path / "dst_stack"

    def fake_leaf(leaf_source: Path, *, after_attempt: str, target_run_dir: Path, now_wall: float) -> dict:
        _copy_ledger_prefix(leaf_source, target_run_dir, after_attempt=after_attempt, is_latest=True)
        _copy_trajectory_prefix(leaf_source, target_run_dir, after_attempt=after_attempt, dropped_attempts=[])
        return {"ok": True}

    fork_layer_chain(src, after_attempt="att-2", target_root=dst, fork_leaf_fn=fake_leaf, now_wall=t_exit + 600.0)

    # Verify L2 ledger: active child rollups & post-cutoff LLM dropped, earlier sibling rollup preserved
    l2_rows = [json.loads(line) for line in (dst / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r.get("kind") for r in l2_rows] == ["note", "child_run", "llm", "note"]
    assert [r.get("ref") for r in l2_rows] == ["budget.start", "child:l000-earlier-sibling", "u1", "budget.resume"]

    # Verify L2 trajectory: earlier sibling preserved, active child_run_finished & shutdown events dropped
    l2_traj = [json.loads(line) for line in (dst / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(r.get("event"), r.get("child_id")) for r in l2_traj] == [
        ("layer_started", None),
        ("child_run_finished", "l000-earlier-sibling"),
    ]

    # Verify L2 agent_process is clean (no stale report.json or session_evidence)
    assert (dst / "agent_process").is_dir()
    assert list((dst / "agent_process").rglob("*")) == []

    # Verify L1 ledger cut at att-2 even with is_latest=True, and L1 trajectory stripped research_closed
    dst_leaf = dst / "children" / "l001-leaf" / "run"
    l1_rows = [json.loads(line) for line in (dst_leaf / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r.get("ref") for r in l1_rows] == ["budget.start", "l1-before"]
    l1_traj = [json.loads(line) for line in (dst_leaf / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r.get("event") for r in l1_traj] == ["submit"]


def test_solver_checker_bind_resumes_existing_evaluator_host_on_resumed_parent(tmp_path: Path, monkeypatch) -> None:
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
    import multivac_rsi.host as host_mod
    import multivac_rsi.execution_accounting as acct_mod
    import multivac_rsi_evals_solvers.solver_checker_backend as sc_backend

    calls: list[tuple[Path, bool]] = []

    def fake_create(task, backend, run_dir, **kwargs):
        calls.append((Path(run_dir), bool(kwargs.get("resume", False))))
        return SimpleNamespace(run_dir=Path(run_dir))

    monkeypatch.setattr(host_mod.Host, "create", staticmethod(fake_create))
    monkeypatch.setattr(acct_mod, "record_private_scope", lambda *a, **k: None)
    monkeypatch.setattr(sc_backend, "SolverCheckerRunner", lambda *a, **k: object())
    monkeypatch.setattr(sc_backend, "register_solver_checker_evaluation", lambda *a, **k: None)

    plugin = SolverCheckerEvaluation.__new__(SolverCheckerEvaluation)
    plugin.limits = {"max_evaluator_leases": 10}
    plugin.shards = 1
    plugin.backend = object()
    plugin.protocol = {}
    plugin.private = tmp_path / "private"

    from dataclasses import dataclass

    @dataclass
    class _DummyTask:
        budget: BudgetSpec

    task_spec = _DummyTask(budget=BudgetSpec(wall_s=3600.0, lease_count=5, max_concurrent_leases=1))

    # Case 1: parent resumed=True & evaluator_host/control/authority.json exists -> resume=True
    run_dir = tmp_path / "resumed_run"
    (run_dir / "evaluator_host" / "control").mkdir(parents=True)
    (run_dir / "evaluator_host" / "control" / "authority.json").write_text("{}\n", encoding="utf-8")
    ctx = SimpleNamespace(
        package=SimpleNamespace(task_spec=task_spec),
        host=SimpleNamespace(run_dir=run_dir, resumed=True),
    )
    plugin.bind(ctx, registry=object(), workspace=tmp_path)
    assert calls[-1] == (run_dir / "evaluator_host", True)

    # Case 2: parent resumed=False -> resume=False even if file exists
    ctx2 = SimpleNamespace(
        package=SimpleNamespace(task_spec=task_spec),
        host=SimpleNamespace(run_dir=run_dir, resumed=False),
    )
    plugin.bind(ctx2, registry=object(), workspace=tmp_path)
    assert calls[-1] == (run_dir / "evaluator_host", False)

    # Case 3: parent resumed=True but no existing evaluator_host authority -> resume=False
    fresh_dir = tmp_path / "fresh_resumed_run"
    fresh_dir.mkdir()
    ctx3 = SimpleNamespace(
        package=SimpleNamespace(task_spec=task_spec),
        host=SimpleNamespace(run_dir=fresh_dir, resumed=True),
    )
    plugin.bind(ctx3, registry=object(), workspace=tmp_path)
    assert calls[-1] == (fresh_dir / "evaluator_host", False)
