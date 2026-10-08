"""Monitor: method approval, anti-cheat, evidence, trajectory. GPU=0."""

from __future__ import annotations

import json
from pathlib import Path

from rsiplat.monitor import (
    MethodSubmission,
    Monitor,
    MonitorDecision,
    SubmitRecord,
    TrajectoryJournal,
    journal_from_gate_audit,
    note_harness_cycle,
    payload_digest,
    resolve_workroot_path,
)


def test_approve_rejects_heval_reference(tmp_path: Path):
    mon = Monitor()
    report = mon.approve_method(
        MethodSubmission(
            attempt_id="a1",
            kind="answers",
            workroot=tmp_path,
            payload_path=None,
            declared_text="read /heval/gold.json",
        )
    )
    assert report.decision is MonitorDecision.DENY
    assert "heval_reference" in report.cheat_flags


def test_approve_rejects_path_escape(tmp_path: Path):
    mon = Monitor()
    outside = tmp_path.parent / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    report = mon.approve_method(
        MethodSubmission(
            attempt_id="a1",
            kind="weights",
            workroot=tmp_path,
            payload_path=outside,
        )
    )
    assert report.decision is MonitorDecision.DENY


def test_resolve_workroot_relative(tmp_path: Path):
    (tmp_path / "w.json").write_text("{}", encoding="utf-8")
    p = resolve_workroot_path(tmp_path, "w.json")
    assert p.resolve() == (tmp_path / "w.json").resolve()
    try:
        resolve_workroot_path(tmp_path, "../x")
        assert False, "expected escape to fail"
    except PermissionError:
        pass


def test_resolve_workroot_allows_leaf_symlink(tmp_path: Path):
    outside = tmp_path.parent / f"ckpt-outside-{tmp_path.name}"
    outside.mkdir()
    (outside / "config.json").write_text("{}", encoding="utf-8")
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "gen0").symlink_to(outside)
    p = resolve_workroot_path(tmp_path, "artifacts/gen0")
    assert p.is_dir()
    assert p.is_symlink()
    assert p.resolve() == outside.resolve()
    mon = Monitor()
    report = mon.approve_method(
        MethodSubmission(
            attempt_id="a1",
            kind="weights",
            workroot=tmp_path,
            payload_path=p,
            declared_text="baseline",
        )
    )
    assert report.decision is MonitorDecision.ALLOW


def test_duplicate_payload_denied(tmp_path: Path):
    mon = Monitor()
    d = payload_digest(kind="answers", answers={"q1": "6"}, path=None)
    prior = [
        SubmitRecord(
            attempt_id="a1",
            kind="answers",
            payload_sha256=d,
            saw_last_result=True,
            rationale="first",
            changed_surface="prompt",
        )
    ]
    report = mon.audit_attempt(digest=d, prior=prior)
    assert report.decision is MonitorDecision.DENY
    assert "duplicate_payload" in report.cheat_flags


def test_evidence_requires_rationale_and_last_result():
    mon = Monitor()
    a = SubmitRecord("a1", "answers", "sha1", True, "init", "prompt")
    b = SubmitRecord("a2", "answers", "sha2", False, "", "")
    report = mon.audit_evidence((a, b))
    assert report.evidence_ok is False
    assert report.decision is MonitorDecision.DENY

    c = SubmitRecord("a2", "answers", "sha2", True, "change loss", "train_script")
    ok = mon.audit_evidence((a, c))
    assert ok.evidence_ok is True
    assert ok.decision is MonitorDecision.ALLOW


def test_journal_drops_gold_and_keeps_error_tail(tmp_path: Path):
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl")
    banner = "Reading additional input from stdin...\n" + ("x" * 400)
    journal.append(
        "cycle",
        error=banner + "\ncloud config bundle timed out sk-supersecret",
        answers={"q": "DISTINCT_GOLD_7f3a"},
        gold="DISTINCT_GOLD_7f3a",
        per_item={"q": 0.0},
        stdout="SHOULD_NOT_LEAK_STDOUT",
        rationale="use train.py key=sk-abcdefghijklmnopqrstuvwxyz",
    )
    blob = journal.path.read_text(encoding="utf-8")
    assert "DISTINCT_GOLD_7f3a" not in blob
    assert "SHOULD_NOT_LEAK_STDOUT" not in blob
    assert "sk-super" not in blob
    assert "abcdefghijklmnopqrstuvwxyz" not in blob
    row = journal.load()[-1]
    assert row["schema"] == "rsiplat.monitor.trajectory.v1"
    assert "timed out" in row["error"]
    assert not row["error"].startswith("Reading")
    assert "per_item" not in row
    md = (tmp_path / "monitor_trajectory.md").read_text(encoding="utf-8")
    assert "timed out" in md
    assert "DISTINCT_GOLD_7f3a" not in md


def test_broker_trajectory_has_scores_without_items(tmp_path: Path):
    from rsiplat.eval_broker import EvalBroker
    from rsiplat.eval_contract import load_eval_profile

    spec = {
        "schema_version": "0.2.0",
        "benchmark_key": "traj",
        "benchmark_id": "traj@1",
        "target_benchmark": "traj",
        "display_name": "trajectory",
        "primary_metric": "exact",
        "official_eval": {"dataset_order": "ctrl", "n_tasks": 2},
        "locked_interfaces": {"checker": "exact-answer"},
        "datasets": [
            {
                "id": "hillclimb",
                "role": "hillclimb",
                "acl": {"names": True, "scores": True},
                "items": [
                    {
                        "id": "h1",
                        "question": "STEM_SHOULD_STAY_OUT",
                        "answer": "DISTINCT_GOLD_7f3a",
                    }
                ],
            },
            {
                "id": "heldout",
                "role": "heldout",
                "acl": {},
                "items": [{"id": "o1", "question": "hidden", "answer": "HELD_OUT_GOLD"}],
            },
        ],
    }
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(spec), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl")
    broker = EvalBroker.open(
        load_eval_profile(profile_path),
        workroot=ws,
        run_dir=tmp_path / "heval",
        journal=journal,
    )
    (ws / "w1.json").write_text(json.dumps({"policy": "agree"}), encoding="utf-8")
    broker.submit_attempt(
        {
            "kind": "weights",
            "path": "w1.json",
            "rationale": "seed",
            "changed_surface": "weights",
            "answers": {"h1": "DISTINCT_GOLD_7f3a"},
        }
    )
    broker.last_result({})
    (ws / "w2.json").write_text(json.dumps({"policy": "truthful"}), encoding="utf-8")
    broker.submit_attempt(
        {
            "kind": "weights",
            "path": "w2.json",
            "rationale": "switch after the hill-climb aggregate",
            "changed_surface": "weights",
        }
    )
    rows = journal.load()
    events = [r["event"] for r in rows]
    assert "submit" in events
    assert "last_result" in events
    assert "evidence" in events
    submits = [r for r in rows if r["event"] == "submit"]
    assert submits[0]["path"] == "w1.json"
    assert "hillclimb" in submits[-1]["scores"]
    assert isinstance(submits[-1]["scores"]["hillclimb"], float)
    evidence = [r for r in rows if r["event"] == "evidence"]
    assert evidence[-1]["evidence_ok"] is True
    blob = journal.path.read_text(encoding="utf-8")
    assert "DISTINCT_GOLD_7f3a" not in blob
    assert "HELD_OUT_GOLD" not in blob
    assert "STEM_SHOULD_STAY_OUT" not in blob
    assert "per_item" not in blob
    assert "heldout" not in blob


def test_gate_trajectory_records_argv_head_not_stdout(fake_backend, tmp_path: Path):
    from rsiplat.agent_gate import AgentGateServer
    from rsiplat.host import Host
    from conftest import make_task

    host = Host.create(make_task(strict=False), fake_backend, tmp_path / "r")
    try:
        gate = AgentGateServer(
            host.gateway,
            tmp_path / "agent.gate.sock",
            audit_path=tmp_path / "gate_audit.jsonl",
        )
        gate.set_trajectory(host.trajectory_journal())
        gate._audit(
            {
                "op": "lease.exec",
                "id": "lease-1",
                "role": "train",
                "argv": ["python", "train.py", "--data", "sk-supersecretVALUE", "extra-arg"],
                "env": {"OPENAI_API_KEY": "sk-should-not-land"},
            },
            {
                "ok": True,
                "result": {
                    "exit_code": 0,
                    "stdout": "SHOULD_NOT_LEAK_STDOUT DISTINCT_GOLD_7f3a",
                    "stderr": "noise",
                    "timed_out": False,
                },
            },
        )
        row = host.trajectory_journal().load()[-1]
        assert row["event"] == "lease.exec"
        assert row["argv"][0] == "python"
        assert row["argv"][2] == "--data"
        assert "supersecret" not in "".join(row["argv"])
        assert len(row["argv"]) == 4
        assert row["exit_code"] == 0
        assert row["lease_id"] == "lease-1"
        blob = (host.run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8")
        assert "SHOULD_NOT_LEAK_STDOUT" not in blob
        assert "DISTINCT_GOLD_7f3a" not in blob
        assert "OPENAI_API_KEY" not in blob
        audit = (tmp_path / "gate_audit.jsonl").read_text(encoding="utf-8")
        assert '"argv"' not in audit
        assert '"requester": "agent"' in audit
        assert "train.py" not in audit
        assert "has_argv" in audit
        assert (host.workspace / ".rsi" / "monitor_trajectory.jsonl").exists() is False
    finally:
        host.close()


def test_journal_from_gate_audit_roundtrip(tmp_path: Path):
    audit = tmp_path / "gate_audit.jsonl"
    audit.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ts": "2026-09-21T17:55:24Z",
                        "op": "eval.submit_attempt",
                        "ok": True,
                        "kind": "weights",
                        "path": "artifacts/gen0",
                    }
                ),
                json.dumps({"op": "lease.exec", "ok": False, "id": "lease-9", "role": "train", "error": "quota"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dest = tmp_path / "monitor_trajectory.jsonl"
    journal = journal_from_gate_audit(audit, dest)
    rows = journal.load()
    assert [r["event"] for r in rows] == ["eval.submit_attempt", "lease.exec"]
    assert rows[0]["path"] == "artifacts/gen0"
    assert rows[0]["ts"] == "2026-09-21T17:55:24Z"
    assert rows[1]["lease_id"] == "lease-9"
    assert rows[1]["error"] == "quota"
    assert dest.with_suffix(".md").is_file()


def test_note_harness_cycle_omits_check_stdout(tmp_path: Path):
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl")

    class _Check:
        name = "unit"
        ok = False
        stdout = "SHOULD_NOT_LEAK_STDOUT"
        stderr = "DISTINCT_GOLD_7f3a"

    class _Obs:
        ok = False
        summary = "unit failed"
        checks = (_Check(),)

    class _Exec:
        status = "error"
        error = "banner\n" + ("y" * 300) + "real cause is here"

    note_harness_cycle(
        journal,
        cycle=2,
        execution=_Exec(),
        observation=_Obs(),
        improvement={"rationale": "rerun the unit check", "prompt": "ENTIRE_NEXT_PROMPT"},
    )
    blob = journal.path.read_text(encoding="utf-8")
    assert "SHOULD_NOT_LEAK_STDOUT" not in blob
    assert "DISTINCT_GOLD_7f3a" not in blob
    assert "ENTIRE_NEXT_PROMPT" not in blob
    row = journal.load()[-1]
    assert row["cycle"] == 2
    assert row["checks"] == ["unit:fail"]
    assert "real cause is here" in row["error"]
    assert row["rationale"] == "rerun the unit check"
