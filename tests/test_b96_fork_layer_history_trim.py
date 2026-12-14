from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.child_runs import fork_layer_chain


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_fork_layer_chain_trims_control_layer_history_and_drops_fin_rounds(tmp_path: Path) -> None:
    src = tmp_path / "src_stack"
    child_wrapper = src / "children" / "l001-leaf"
    leaf = child_wrapper / "run"
    (src / "control" / "layer").mkdir(parents=True, exist_ok=True)
    (leaf / "heval").mkdir(parents=True, exist_ok=True)
    (leaf / "control").mkdir(parents=True, exist_ok=True)

    t_submit = 1796731894.0  # 2026-12-08T12:11:34Z
    (src / "control" / "layer" / "history.json").write_text(json.dumps({
        "schema_version": "multivac_rsi.layer.v1",
        "index": 1,
        "level": 1,
        "origin": 0,
        "rounds": [
            {"round": 1, "attempt_id": "att-1", "at": "2026-12-08T11:00:00Z", "score": 5.0},
            {"round": 2, "attempt_id": "att-2", "at": "2026-12-08T12:11:34Z", "score": 5.8},
            {"round": 3, "attempt_id": "fin-111", "at": "2026-12-08T12:28:45Z", "score": None},
            {"round": 4, "attempt_id": "fin-222", "at": "2026-12-08T12:52:20Z", "score": None},
        ],
        "activations": [
            {"id": "a001", "round": 1, "closed_at": t_submit - 3000.0},
            {"id": "a002", "round": 2, "closed_at": t_submit - 10.0},
            {"id": "a003", "round": 3, "closed_at": t_submit + 1000.0},
        ],
        "open_activation": {"id": "a004", "round": 4},
        "handled_round": 4,
        "finished": True,
        "lower": {"state": "failed", "ok": False},
    }, indent=2), encoding="utf-8")

    _write_jsonl(src / "control" / "layer" / "activations.jsonl", [
        {"id": "a001", "round": 1, "closed_at": t_submit - 3000.0},
        {"id": "a002", "round": 2, "closed_at": t_submit - 10.0},
        {"id": "a003", "round": 3, "closed_at": t_submit + 1000.0},
    ])
    _write_jsonl(src / "control" / "layer" / "laps.jsonl", [
        {"round": 1, "steps": []},
        {"round": 2, "steps": []},
        {"round": 3, "steps": []},
    ])
    (child_wrapper / "child.json").write_text(
        json.dumps({"child_id": "l001-leaf", "state": "completed", "run_dir": str(leaf)}),
        encoding="utf-8",
    )
    (leaf / "heval" / "broker_state.json").write_text(json.dumps({
        "history": [{"attempt_id": "att-1"}, {"attempt_id": "att-2"}],
        "scores": {"att-1": 5.0, "att-2": 5.8},
    }), encoding="utf-8")
    _write_jsonl(leaf / "monitor_trajectory.jsonl", [
        {"ts": "2026-12-08T12:11:34Z", "event": "submit", "attempt_id": "att-2", "ok": True},
    ])

    dst = tmp_path / "dst_stack"
    fork_layer_chain(
        src,
        after_attempt="att-2",
        target_root=dst,
        fork_leaf_fn=lambda *a, **k: {"ok": True},
        now_wall=t_submit + 3600.0,
    )

    hist = json.loads((dst / "control" / "layer" / "history.json").read_text(encoding="utf-8"))
    assert [r["attempt_id"] for r in hist["rounds"]] == ["att-1", "att-2"]
    assert [a["id"] for a in hist["activations"]] == ["a001", "a002"]
    assert hist["handled_round"] == 2
    assert hist["finished"] is False
    assert hist["lower"] is None
    assert hist["open_activation"] is None

    acts = [json.loads(l) for l in (dst / "control" / "layer" / "activations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [a["id"] for a in acts] == ["a001", "a002"]
    laps = [json.loads(l) for l in (dst / "control" / "layer" / "laps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["round"] for r in laps] == [1, 2]


def test_resume_child_watchdog_excludes_paused_time_and_honors_extend_wall_hours(tmp_path, monkeypatch):
    """Resuming a child whose original started_at is older than limits.timeout_s must not be killed immediately."""
    import time
    from types import SimpleNamespace
    from multivac_rsi.child_runs import ChildLimits, ChildRunService

    run_dir = tmp_path / "top"
    child_root = run_dir / "children" / "l001-deadbe"
    child_run = child_root / "run"
    (child_run / "control").mkdir(parents=True)
    # Original run started 60 hours ago, ran for 10 seconds, then ended.
    old_start = time.time() - 60 * 3600
    (child_root / "child.json").write_text(json.dumps({
        "child_id": "l001-deadbe",
        "purpose": "layer",
        "state": "interrupted",
        "started_at": old_start,
        "prior_elapsed_s": 10.0,
        "harness_sha256": "a" * 64,
    }), encoding="utf-8")
    (child_run / "control" / "run_config.json").write_text(json.dumps({
        "run_dir": str(child_run),
        "child_control": {"child_id": "l001-deadbe", "purpose": "layer"},
    }), encoding="utf-8")

    events = []
    ledger_rows = []
    host = SimpleNamespace(
        run_dir=run_dir,
        trajectory_journal=lambda: SimpleNamespace(append=lambda ev, **kw: events.append((ev, kw))),
        ledger=SimpleNamespace(record=lambda kind, **kw: ledger_rows.append((kind, kw))),
    )

    class _FakeProc:
        pid = 999999
        def poll(self):
            return None

    monkeypatch.setattr("multivac_rsi.child_runs.subprocess.Popen", lambda *a, **kw: _FakeProc())
    svc = ChildRunService(host, source={}, limits=ChildLimits(timeout_s=30, stop_grace_s=1), poll_s=0.05)
    stopped = []
    monkeypatch.setattr(svc, "stop", lambda cid, reason="parent": stopped.append((cid, reason)))
    try:
        svc.resume_child("l001-deadbe", extend_wall_hours=2.0)
        child = svc.get("l001-deadbe")
        assert child.deadline_at is not None
        # Remaining base (30 - 10 = 20s) + extend (7200s) ~= 7220s from now
        assert child.deadline_at > time.time() + 7000
        # Wait several poll ticks; watchdog must NOT fire timeout
        time.sleep(0.25)
        assert stopped == []
    finally:
        with svc._lock:
            if "l001-deadbe" in svc._children: svc._children["l001-deadbe"].state = "stopped"
            svc._closed = True
