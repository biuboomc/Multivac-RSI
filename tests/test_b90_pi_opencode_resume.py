"""Batch 90 Phase 2 tests: Native Checkpoint, Attempt-Boundary Truncation, &
Resume/Fork Support for Pi and OpenCode (using Phase 1 engine protocol with zero
engine-specific branches in run_fork.py).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

_SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from multivac_rsi.attempt_checkpoint import (
    _META_EXTRACTORS,
    _PACK_HANDLERS,
    _TRUNCATE_HANDLERS,
    load_attempt_checkpoint,
    pack_synthesized_session_archive,
    record_attempt_checkpoint,
    synthesize_attempt_checkpoint_from_legacy,
    truncate_session_after_attempt,
)
import socket
from multivac_rsi.budget import Ledger, LedgerEntry, LedgerKind
from multivac_rsi.config_snapshot import freeze_json
from multivac_rsi.evaluation_backend import STATE_VERSION, evaluation_state_digest
from multivac_rsi.monitor import payload_digest
from multivac_rsi.run_authority import RunAuthority
from multivac_rsi.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)
from multivac_rsi.harness_engine import exports_native_checkpoint
from multivac_rsi.run_fork import (
    FORK_LINEAGE_REL,
    create_forked_run,
    prepare_in_place_resume,
)
from multivac_rsi.run_takeover import (
    OWNER_FILE,
    SCHEMA as OWNER_SCHEMA,
    machine_id,
    pid_namespace,
)
from multivac_rsi.runner.engines import OpenCodeHarness, PiHarness
from multivac_rsi.runner.native_checkpoint import (
    DEFAULT_MAX_BYTES,
    SCHEMA_V2,
    NativeCheckpointCredentialError,
    canonical_engine_name,
    export_native_checkpoint,
    pack_native_checkpoint_v2,
    restore_native_checkpoint,
    validate_native_checkpoint,
)
from multivac_rsi.runner.trace_evidence import (
    SCHEMA as TRACE_SCHEMA,
    AgentEvidenceSpec,
    TraceEvidenceError,
)


def _jsonl_bytes(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")


def _snapshot_tree(root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        rel_dir = Path(dirpath).relative_to(root)
        if str(rel_dir) != ".":
            snap[str(rel_dir)] = "DIR"
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.is_file() and not fpath.is_symlink():
                snap[str(fpath.relative_to(root))] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return snap


def _pi_rows(
    session_uuid: str = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
    *,
    dangling: bool = False,
    include_att2: bool = True,
) -> list[dict]:
    rows: list[dict] = [
        {"type": "session", "version": 3, "id": session_uuid, "timestamp": "2026-12-07T00:00:00Z", "cwd": "/workspace"},
        {"type": "model_change", "id": "mc-1", "parentId": None, "timestamp": "2026-12-07T00:00:01Z", "provider": "openai", "modelId": "gpt-5"},
        {
            "type": "message",
            "id": "u-1",
            "parentId": "mc-1",
            "timestamp": "2026-12-07T00:00:02Z",
            "message": {"role": "user", "content": [{"type": "text", "text": "Solve the research task"}]},
        },
        {
            "type": "message",
            "id": "a-1",
            "parentId": "u-1",
            "timestamp": "2026-12-07T00:00:03Z",
            "message": {
                "role": "assistant",
                "model": "gpt-5",
                "content": [
                    {"type": "text", "text": "Submitting attempt 1"},
                    {"type": "toolCall", "id": "call_1", "name": "bash", "arguments": {"command": "multivac-rsi eval submit"}},
                ],
            },
        },
    ]
    parent = "a-1"
    if dangling:
        rows.append(
            {
                "type": "message",
                "id": "a-dangling",
                "parentId": parent,
                "timestamp": "2026-12-07T00:00:04Z",
                "message": {
                    "role": "assistant",
                    "model": "gpt-5",
                    "content": [
                        {"type": "toolCall", "id": "call_dangling", "name": "bash", "arguments": {"command": "never ran"}}
                    ],
                },
            }
        )
        parent = "a-dangling"
    rows.append(
        {
            "type": "message",
            "id": "r-1",
            "parentId": parent,
            "timestamp": "2026-12-07T00:00:05Z",
            "message": {
                "role": "toolResult",
                "toolCallId": "call_1",
                "toolName": "bash",
                "isError": False,
                "content": [{"type": "text", "text": json.dumps({"attempt_id": "att-001", "state": "completed", "score": 0.74})}],
            },
        }
    )
    if include_att2:
        rows.extend(
            [
                {
                    "type": "message",
                    "id": "a-2",
                    "parentId": "r-1",
                    "timestamp": "2026-12-07T00:00:06Z",
                    "message": {
                        "role": "assistant",
                        "model": "gpt-5",
                        "content": [
                            {"type": "text", "text": "Now starting attempt 2 based on att-001"},
                            {"type": "toolCall", "id": "call_2", "name": "bash", "arguments": {"command": "multivac-rsi eval submit"}},
                        ],
                    },
                },
                {
                    "type": "message",
                    "id": "r-2",
                    "parentId": "a-2",
                    "timestamp": "2026-12-07T00:00:07Z",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": "call_2",
                        "toolName": "bash",
                        "isError": False,
                        "content": [{"type": "text", "text": json.dumps({"attempt_id": "att-002", "state": "completed", "score": 0.91})}],
                    },
                },
            ]
        )
    return rows


def _opencode_rows(
    opencode_sid: str = "ses_01b90testsession",
    *,
    dangling: bool = False,
    include_att2: bool = True,
) -> list[dict]:
    att1_parts: list[dict] = [
        {"type": "text", "text": "Submitting attempt 1"},
        {
            "type": "tool",
            "tool": "bash",
            "callID": "oc_call_1",
            "id": "prt_1",
            "state": {
                "status": "completed",
                "input": {"command": "multivac-rsi eval submit"},
                "output": json.dumps({"attempt_id": "att-001", "state": "completed", "score": 0.78}),
                "metadata": {"exit": 0},
            },
        },
    ]
    if dangling:
        att1_parts.append(
            {
                "type": "tool",
                "tool": "bash",
                "callID": "oc_call_dangling",
                "id": "prt_dangling",
                "state": {
                    "status": "running",
                    "input": {"command": "long_running_cmd"},
                },
            }
        )
    rows: list[dict] = [
        {"type": "session", "info": {"id": opencode_sid, "directory": "/workspace"}},
        {
            "type": "message",
            "info": {"role": "user", "id": "msg_u1", "sessionID": opencode_sid},
            "parts": [{"type": "text", "text": "Solve the research task"}],
        },
        {
            "type": "message",
            "info": {"role": "assistant", "id": "msg_a1", "sessionID": opencode_sid, "modelID": "gpt-5"},
            "parts": att1_parts,
        },
    ]
    if include_att2:
        rows.append(
            {
                "type": "message",
                "info": {"role": "assistant", "id": "msg_a2", "sessionID": opencode_sid, "modelID": "gpt-5"},
                "parts": [
                    {"type": "text", "text": "Starting attempt 2 after att-001"},
                    {
                        "type": "tool",
                        "tool": "bash",
                        "callID": "oc_call_2",
                        "id": "prt_2",
                        "state": {
                            "status": "completed",
                            "input": {"command": "multivac-rsi eval submit"},
                            "output": json.dumps({"attempt_id": "att-002", "state": "completed", "score": 0.93}),
                            "metadata": {"exit": 0},
                        },
                    },
                ],
            }
        )
    return rows


def _create_opencode_sqlite_db(
    db_path: Path,
    *,
    opencode_sid: str = "ses_01b90sqlite",
    directory: str = "/workspace",
    messages: list[tuple[str, str, str]] | None = None,
    wal_mode: bool = False,
) -> sqlite3.Connection | None:
    """Create a realistic OpenCode SQLite DB; when ``wal_mode=True``, returns an open writer connection
    with uncheckpointed WAL frames so tests prove sqlite3.Connection.backup() captures live WAL data."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    if wal_mode:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS session (id TEXT PRIMARY KEY, directory TEXT, title TEXT, created INTEGER)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS message (id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT)"
    )
    conn.execute(
        "INSERT OR REPLACE INTO session (id, directory, title, created) VALUES (?, ?, ?, ?)",
        (opencode_sid, directory, "B90 Test Session", 1700000000),
    )
    for mid, role, content in (messages or [("m1", "user", "Solve task"), ("m2", "assistant", "att-001 score=0.81")]):
        conn.execute(
            "INSERT OR REPLACE INTO message (id, session_id, role, content) VALUES (?, ?, ?, ?)",
            (mid, opencode_sid, role, content),
        )
    conn.commit()
    if wal_mode:
        # Leave conn open (plus an active reader prevents auto-checkpoint) so -wal stays populated!
        return conn
    conn.close()
    return None


def _make_legacy_trace_archive(dest: Path, *, engine: str, session_id: str, rel_path: str, payload: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in payload.split(b"\n") if line.strip()]
    manifest = {
        "schema_version": TRACE_SCHEMA,
        "engine": engine,
        "session_id": session_id,
        "sanitized": False,
        "files": [
            {
                "path": rel_path,
                "label": rel_path,
                "kind": "native_jsonl",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "rows": len(rows),
                "native_records": len(rows),
            }
        ],
    }
    with tarfile.open(dest, "w:gz") as tar:
        mbytes = (json.dumps(manifest, sort_keys=True) + "\n").encode("utf-8")
        for name, blob in [("manifest.json", mbytes), (rel_path, payload)]:
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(blob))


def _write_backend_state(eval_dir: Path, *, attempt_id: str, candidate_sha256: str, score: float, ended_at: float) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    target = {
        "candidate_kind": "answers",
        "metrics": [{"id": "score", "direction": "maximize"}],
        "execution_context": {"attempt_id": attempt_id, "candidate_sha256": candidate_sha256},
    }
    doc = {
        "state_schema_version": STATE_VERSION,
        "handle": {"id": f"handle-{attempt_id}", "backend": "stub-backend", "run_dir": str(eval_dir)},
        "state": "completed",
        "created_at": 1000.0,
        "started_at": 1001.0,
        "ended_at": ended_at,
        "target": target,
        "target_sha256": evaluation_state_digest(freeze_json(target)),
        "receipt": {
            "attempt_id": attempt_id,
            "candidate_sha256": candidate_sha256,
            "metrics": {"score": score},
            "metadata": {},
        },
        "failure": None,
    }
    doc["sha256"] = evaluation_state_digest({k: v for k, v in doc.items() if k != "sha256"})
    (eval_dir / "backend_state.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _build_run_dir(
    run_dir: Path,
    *,
    run_id: str,
    harness: str,
    session_id: str,
    attempts: list[tuple[str, float]],
    record_attempt_checkpoints: bool = False,
    legacy_trace_payload: tuple[str, bytes] | None = None,
    checkpoint_archives: dict[str, Path] | None = None,
) -> None:
    started_at = 1700000000.0
    run_dir.mkdir(parents=True, exist_ok=True)
    task = TaskSpec(
        task_id="b90-task",
        run_id=run_id,
        goal="b90 integration test",
        domain="demo",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.FIXED_RECIPE,
        budget=BudgetSpec(wall_s=3600.0, gpu_s=100.0, llm_tokens=100000, lease_count=20),
        roles=dev_open_role_table(),
        extra={"iteration_stop": {"mode": "attempts", "max_attempts": 10}},
    )
    task.save(run_dir / "task_spec.json")
    (run_dir / "control").mkdir(parents=True, exist_ok=True)
    (run_dir / "control" / "authority.json").write_text(
        json.dumps(RunAuthority.from_configuration(task).document(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    cfg = {
        "schema_version": "multivac_rsi.run_config.v1",
        "package": str(run_dir / "pkg"),
        "run_dir": str(run_dir),
        "compute": {"backend": "local", "options": {}},
        "agent": {
            "transport": "local_process",
            "harness": harness,
            "session_id": session_id,
            "evidence": {"native_checkpoint": "optional", "native_trace": "optional"},
        },
        "plugins": {"compute": [], "adapters": []},
        "task_setup": {
            "plugin": "configured",
            "options": {"overrides": {"budget": {"wall_s": 3600.0}, "iteration_stop": {"mode": "attempts", "max_attempts": 10}}},
        },
    }
    (run_dir / "control" / "run_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    last_ts = started_at + max(1, len(attempts)) * 10.0
    (run_dir / OWNER_FILE).write_text(
        json.dumps({
            "schema_version": OWNER_SCHEMA,
            "pid": 999999999,
            "host": socket.gethostname(),
            "boot_id": "expired-boot-id",
            "pid_namespace": pid_namespace(),
            "machine_id": machine_id(),
            "started_at_wall": started_at,
            "heartbeat_at_wall": last_ts,
            "heartbeat_interval_s": 30.0,
            "heartbeat_expiry_intervals": 3,
        }) + "\n",
        encoding="utf-8",
    )

    for rel in (Path("workspace") / ".rsi", Path("agent_stage") / ".rsi"):
        d = run_dir / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "run_intent.json").write_text('{"intent": "optimize"}\n', encoding="utf-8")
        (d / "inventory.json").write_text('{"files": []}\n', encoding="utf-8")
        (d / "opening_brief.md").write_text("# Opening Brief\n", encoding="utf-8")
    (run_dir / "workspace" / "solution.py").write_text("VALUE = 0\n", encoding="utf-8")

    ledger_path = run_dir / "ledger.jsonl"
    ledger = Ledger(ledger_path)
    ledger.append(
        LedgerEntry(
            ts=started_at,
            kind=LedgerKind.NOTE,
            ref="budget.start",
            charged=False,
            data={"started_at_wall": started_at},
        )
    )

    heval = run_dir / "heval"
    frozen_root = heval / "frozen_candidates"
    eval_runs = heval / "evaluation_runs"
    claims = heval / "attempt_claims"
    frozen_root.mkdir(parents=True, exist_ok=True)
    eval_runs.mkdir(parents=True, exist_ok=True)
    claims.mkdir(parents=True, exist_ok=True)

    history = []
    scores: dict[str, float] = {}
    traj_rows = []
    for idx, (aid, score) in enumerate(attempts, start=1):
        ts = started_at + idx * 10.0
        ledger.append(
            LedgerEntry(
                ts=ts,
                kind=LedgerKind.LLM,
                ref=f"turn-{aid}",
                tokens=50,
                charged=True,
                data={"charge_id": f"chg-{aid}"},
            )
        )
        ans = {"q1": f"ans-{aid}"}
        cand_dir = frozen_root / aid
        cand_dir.mkdir(parents=True, exist_ok=True)
        (cand_dir / "solution.py").write_text(f"VALUE = {idx}\nSCORE = {score}\n", encoding="utf-8")
        digest = payload_digest(kind="answers", answers=ans, path=cand_dir)
        history.append(
            {
                "attempt_id": aid,
                "kind": "answers",
                "payload_sha256": digest,
                "saw_last_result": True,
                "rationale": f"try {aid}",
                "changed_surface": "solution.py",
                "answers": ans,
                "candidate_ref": {"frozen_path": str(cand_dir)},
                "payload_path": "solution.py",
            }
        )
        scores[aid] = score
        _write_backend_state(eval_runs / aid, attempt_id=aid, candidate_sha256=digest, score=score, ended_at=ts)
        (claims / aid).mkdir(parents=True, exist_ok=True)
        traj_rows.append({"ts": ts, "event": "submit", "ok": True, "attempt_id": aid, "aggregate": score, "scores": {"score": score}})

        if record_attempt_checkpoints:
            ws_dir = run_dir / "workspace"
            (ws_dir / "solution.py").write_text(f"VALUE = {idx}\n", encoding="utf-8")
            broker_state_tmp = {
                "schema": "multivac_rsi.eval_broker_state.v2",
                "started_at_wall": started_at,
                "saw_last_result": True,
                "history": list(history),
                "last_result": {"attempt_id": aid, "aggregate": score},
                "scores": dict(scores),
                "selected_attempt_id": None,
                "target_attempt_id": None,
                "references": {},
                "reference_evaluations": {},
                "candidate_evaluations": {},
                "submission_outcomes": {},
                "reference_failures": {},
                "research_stopped": None,
                "retired_reference_attempts": [],
            }
            broker_path = heval / "broker_state.json"
            broker_path.write_text(json.dumps(broker_state_tmp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            sess_arch = (checkpoint_archives or {}).get(aid)
            record_attempt_checkpoint(
                run_dir,
                aid,
                harness=harness,
                session_id=session_id,
                workspace_source=ws_dir,
                session_archive=sess_arch,
                broker_state_path=broker_path,
                ledger_path=ledger_path,
            )

    (run_dir / "monitor_trajectory.jsonl").write_text(
        "\n".join(json.dumps(r) for r in traj_rows) + "\n", encoding="utf-8"
    )

    final_broker = {
        "schema": "multivac_rsi.eval_broker_state.v2",
        "started_at_wall": started_at,
        "saw_last_result": bool(history),
        "history": history,
        "last_result": ({"attempt_id": attempts[-1][0], "aggregate": attempts[-1][1]} if attempts else None),
        "scores": scores,
        "selected_attempt_id": None,
        "target_attempt_id": None,
        "references": {},
        "reference_evaluations": {},
        "candidate_evaluations": {},
        "submission_outcomes": {},
        "reference_failures": {},
        "research_stopped": None,
        "retired_reference_attempts": [],
    }
    (heval / "broker_state.json").write_text(json.dumps(final_broker, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if legacy_trace_payload is not None:
        rel_path, payload = legacy_trace_payload
        _make_legacy_trace_archive(
            run_dir / "agent_process" / "native_trace" / "session_evidence_snapshot.tar.gz",
            engine=harness,
            session_id=session_id,
            rel_path=rel_path,
            payload=payload,
        )


class TestB90PiAndOpenCodeResume(unittest.TestCase):
    # ------------------------------------------------------------------
    # Capabilities & Registry Registration
    # ------------------------------------------------------------------
    def test_capabilities_and_fail_closed_registries_include_all_five_engines(self):
        expected = {"dsh", "codex", "claude-code", "pi", "opencode"}
        for name in expected:
            self.assertTrue(exports_native_checkpoint(name), name)
        self.assertFalse(exports_native_checkpoint("unknown-engine"))
        self.assertTrue(PiHarness().capabilities().native_checkpoint_export)
        self.assertTrue(OpenCodeHarness().capabilities().native_checkpoint_export)
        self.assertEqual(canonical_engine_name("pi"), "pi")
        self.assertEqual(canonical_engine_name("opencode"), "opencode")
        self.assertEqual(canonical_engine_name("opencode-ai"), "opencode")
        self.assertTrue(expected.issubset(_TRUNCATE_HANDLERS.keys()))
        self.assertTrue(expected.issubset(_META_EXTRACTORS.keys()))
        self.assertTrue(expected.issubset(_PACK_HANDLERS.keys()))

    # ------------------------------------------------------------------
    # Pi: v2 pack / validate / restore / epoch+UUID pinning / security
    # ------------------------------------------------------------------
    def test_pi_v2_pack_validate_restore_epoch_pinning_and_cli_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws1 = root / "ws1"
            ws1.mkdir()

            h1 = PiHarness()
            h1.start(workdir=ws1, config={"harness": "pi"})
            # Advance to epoch 1 to verify epoch persistence & pinning across restore
            h1.prepare_fresh_session("pi-run-1")
            epoch0_uuid = h1._session_uuid_for_epoch("pi-run-1", 0)
            epoch1_uuid = h1._session_uuid("pi-run-1")
            self.assertNotEqual(epoch0_uuid, epoch1_uuid)

            pi_dir = ws1 / ".rsi" / "pi-sessions"
            pi_dir.mkdir(parents=True, exist_ok=True)
            old_file = pi_dir / f"2026-12-07_old_{epoch0_uuid}.jsonl"
            old_file.write_bytes(_jsonl_bytes(_pi_rows(epoch0_uuid, include_att2=False)))
            active_file = pi_dir / f"2026-12-07_active_{epoch1_uuid}.jsonl"
            active_bytes = _jsonl_bytes(_pi_rows(epoch1_uuid, include_att2=True))
            active_file.write_bytes(active_bytes)

            sources = h1.checkpoint_sources("pi-run-1")
            self.assertGreaterEqual(len(sources), 3)
            # Active epoch JSONL must be primary (index 0), plus old JSONL and epochs JSON
            self.assertEqual(sources[0].relative_path, active_file.name)
            rel_names = {s.relative_path for s in sources}
            self.assertIn(old_file.name, rel_names)
            self.assertIn("multivac_session_epochs.json", rel_names)

            archive = root / "pi_v2.tar.gz"
            receipt = export_native_checkpoint(h1, session_id="pi-run-1", destination=archive, max_bytes=1024 * 1024)
            self.assertEqual(receipt["schema_version"], SCHEMA_V2)
            self.assertEqual(receipt["engine"], "pi")
            self.assertEqual(receipt["native_session_id"], epoch1_uuid)
            self.assertEqual(receipt["metadata"]["session_uuid"], epoch1_uuid)
            self.assertEqual(receipt["metadata"]["epoch"], 1)

            verified = validate_native_checkpoint(archive, session_id="pi-run-1", max_bytes=1024 * 1024, engine="pi")
            self.assertEqual(receipt, verified)

            # Restore into a fresh workdir via restore_native_checkpoint
            ws2 = root / "ws2"
            ws2.mkdir()
            h2 = PiHarness()
            restored = restore_native_checkpoint(archive, harness=h2, workdir=ws2, session_id="pi-run-1")
            self.assertTrue(restored["ok"])
            self.assertEqual(restored["engine"], "pi")
            self.assertEqual(restored["session_uuid"], epoch1_uuid)
            self.assertEqual((ws2 / ".rsi" / "pi-sessions" / active_file.name).read_bytes(), active_bytes)
            self.assertTrue((ws2 / ".rsi" / "pi-sessions" / "multivac_session_epochs.json").is_file())

            # Simulate worker restart: a brand-new PiHarness started in ws2 picks up the pinned UUID
            h3 = PiHarness()
            h3.start(workdir=ws2, config={"harness": "pi"})
            captured_argv: list[list[str]] = []

            def fake_invoke(argv, prompt, **kwargs):
                captured_argv.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, "ok", "")

            with mock.patch.object(h3, "invoke_with_prompt", side_effect=fake_invoke):
                h3._run_engine("/bin/pi", "continue research", session_id="pi-run-1", surface_files=())
            self.assertEqual(len(captured_argv), 1)
            argv = captured_argv[0]
            self.assertIn("--session-dir", argv)
            self.assertEqual(argv[argv.index("--session-dir") + 1], str(ws2 / ".rsi" / "pi-sessions"))
            self.assertIn("--session-id", argv)
            self.assertEqual(argv[argv.index("--session-id") + 1], epoch1_uuid)

    def test_pi_credential_refusal_opt_in_redaction_cycle_and_symlink_safety(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = _pi_rows()
            rows[2]["message"]["content"][0]["text"] = "leaked key sk-secretpi1234567890abcdef"
            dirty = _jsonl_bytes(rows)

            # Strict default refuses credentials
            with self.assertRaises(NativeCheckpointCredentialError) as ctx:
                pack_native_checkpoint_v2(
                    engine="pi",
                    session_id="pi-sec",
                    files=[{"path": "sess.jsonl", "data": dirty, "format": "jsonl", "role": "primary"}],
                    destination=root / "dirty.tar.gz",
                    secrets=("my-custom-secret-xyz",),
                )
            self.assertIn("sk_token", ctx.exception.pattern_families)

            # Opt-in redact_credentials succeeds and removes secret
            redacted_arch = root / "redacted.tar.gz"
            receipt = pack_native_checkpoint_v2(
                engine="pi",
                session_id="pi-sec",
                files=[{"path": "sess.jsonl", "data": dirty, "format": "jsonl", "role": "primary"}],
                destination=redacted_arch,
                redact_credentials=True,
            )
            self.assertTrue(receipt["metadata"].get("redacted"))
            validate_native_checkpoint(redacted_arch, session_id="pi-sec", max_bytes=1024 * 1024, engine="pi")

            # Reject cyclic parentId chain
            cyclic_rows = [
                {"type": "session", "version": 3, "id": "11111111-2222-4333-8444-555555555555", "cwd": "/workspace"},
                {"type": "message", "id": "n1", "parentId": "n2", "message": {"role": "user", "content": []}},
                {"type": "message", "id": "n2", "parentId": "n1", "message": {"role": "assistant", "content": []}},
            ]
            with self.assertRaises(TraceEvidenceError):
                pack_native_checkpoint_v2(
                    engine="pi",
                    session_id="pi-cyc",
                    files=[{"path": "cyc.jsonl", "data": _jsonl_bytes(cyclic_rows), "format": "jsonl", "role": "primary"}],
                    destination=root / "cyc.tar.gz",
                )

            # Reject symlinked pi-sessions directory on restore
            ws_sym = root / "ws_sym"
            (ws_sym / ".rsi").mkdir(parents=True)
            outside = root / "outside"
            outside.mkdir()
            (ws_sym / ".rsi" / "pi-sessions").symlink_to(outside)
            with self.assertRaises(TraceEvidenceError):
                restore_native_checkpoint(redacted_arch, harness="pi", workdir=ws_sym, session_id="pi-sec")

            # Decompression-bomb / max_bytes cap enforced during validate/restore
            with self.assertRaises(TraceEvidenceError):
                validate_native_checkpoint(redacted_arch, session_id="pi-sec", max_bytes=64, engine="pi")

    def test_pi_attempt_boundary_truncation_repairs_parent_chain_and_drops_dangling(self):
        raw = _jsonl_bytes(_pi_rows(dangling=True, include_att2=True))
        truncated, meta = truncate_session_after_attempt("pi", raw, after_attempt="att-001", encoding="jsonl")
        rows = [json.loads(line) for line in truncated.decode("utf-8").splitlines() if line.strip()]

        self.assertEqual(rows[0]["type"], "session")
        self.assertEqual(meta["dropped_dangling_calls"], ["call_dangling"])
        full_text = truncated.decode("utf-8")
        self.assertIn("att-001", full_text)
        self.assertNotIn("att-002", full_text)
        self.assertNotIn("call_dangling", full_text)

        # Verify repaired parentId chain: every non-None parentId references an earlier surviving entry
        seen_ids: set[str] = set()
        for row in rows[1:]:
            pid = row.get("parentId")
            if pid is not None:
                self.assertIn(pid, seen_ids, f"broken parentId={pid} on row {row.get('id')}")
            if row.get("id"):
                seen_ids.add(row["id"])

        # Packed synthesized archive validates cleanly under strict v2 validator
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pi_synth.tar.gz"
            packed = pack_synthesized_session_archive(
                engine="pi",
                session_id="pi-trunc-1",
                raw_session=truncated,
                destination=out,
                session_meta=meta,
            )
            self.assertTrue(packed["verified"]["ok"])
            self.assertEqual(packed["engine"], "pi")

    # ------------------------------------------------------------------
    # OpenCode: WAL-safe SQLite backup/pack/validate/restore + DB credential scan + pin
    # ------------------------------------------------------------------
    def test_opencode_v2_wal_safe_sqlite_backup_pack_validate_restore_and_session_pin(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws1 = root / "ws1"
            ws1.mkdir()
            oc_sid = "ses_01waltest99"

            h1 = OpenCodeHarness()
            h1.start(workdir=ws1, config={"harness": "opencode"})
            h1._opencode_session = oc_sid

            db_path = ws1 / ".xdg" / "data" / "opencode" / "opencode.db"
            # Open DB in WAL mode with wal_autocheckpoint=0 so committed writes live in -wal!
            wal_conn = _create_opencode_sqlite_db(
                db_path,
                opencode_sid=oc_sid,
                directory=str(ws1),
                messages=[
                    ("m1", "user", "Run baseline"),
                    ("m2", "assistant", json.dumps({"attempt_id": "att-001", "score": 0.82})),
                ],
                wal_mode=True,
            )
            # Hold a read transaction open so SQLite cannot checkpoint WAL into the main DB file
            reader_conn = sqlite3.connect(str(db_path))
            reader_conn.execute("BEGIN")
            reader_conn.execute("SELECT COUNT(*) FROM session").fetchall()
            try:
                wal_conn.execute(
                    "INSERT INTO message (id, session_id, role, content) VALUES (?, ?, ?, ?)",
                    ("m3", oc_sid, "assistant", "wal_only_uncheckpointed_payload_b90"),
                )
                wal_conn.commit()
                wal_sidecar = db_path.with_name(db_path.name + "-wal")
                self.assertTrue(wal_sidecar.is_file() and wal_sidecar.stat().st_size > 0)

                # Also add an auxiliary storage JSON and trace JSONL
                aux_json = ws1 / ".xdg" / "data" / "opencode" / "storage" / "meta.json"
                aux_json.parent.mkdir(parents=True, exist_ok=True)
                aux_json.write_text(json.dumps({"version": 1, "active": oc_sid}), encoding="utf-8")

                trace_file = ws1 / ".rsi" / "opencode-trace" / f"{oc_sid}.jsonl"
                trace_file.parent.mkdir(parents=True, exist_ok=True)
                trace_file.write_bytes(_jsonl_bytes(_opencode_rows(oc_sid, include_att2=False)))

                archive = root / "oc_v2.tar.gz"
                receipt = export_native_checkpoint(h1, session_id="oc-run-1", destination=archive, max_bytes=4 * 1024 * 1024)
            finally:
                reader_conn.close()
                wal_conn.close()

            self.assertEqual(receipt["schema_version"], SCHEMA_V2)
            self.assertEqual(receipt["engine"], "opencode")
            self.assertEqual(receipt["native_session_id"], oc_sid)
            self.assertEqual(receipt["format"], "opencode_session_store")
            archived_paths = {f["path"] for f in receipt["files"]}
            self.assertIn("xdg_data/opencode/opencode.db", archived_paths)
            self.assertIn("xdg_data/opencode/storage/meta.json", archived_paths)
            self.assertIn("meta/opencode_session.json", archived_paths)
            self.assertIn(f"opencode_trace/{oc_sid}.jsonl", archived_paths)
            # WAL/SHM sidecars must NEVER be packed into the archive
            self.assertFalse(any(p.endswith(("-wal", "-shm", "-journal")) for p in archived_paths))

            verified = validate_native_checkpoint(archive, session_id="oc-run-1", max_bytes=4 * 1024 * 1024, engine="opencode")
            self.assertEqual(receipt, verified)

            # Restore into ws2 (also pre-plant a stale -wal file to confirm overwrite cleans stale sidecars!)
            ws2 = root / "ws2"
            ws2.mkdir()
            stale_db = ws2 / ".xdg" / "data" / "opencode" / "opencode.db"
            stale_db.parent.mkdir(parents=True, exist_ok=True)
            stale_db.write_bytes(b"old")
            stale_wal = stale_db.with_name("opencode.db-wal")
            stale_wal.write_bytes(b"corrupt_stale_wal")

            h2 = OpenCodeHarness()
            restored = restore_native_checkpoint(
                archive, harness=h2, workdir=ws2, session_id="oc-run-1", overwrite=True
            )
            self.assertTrue(restored["ok"])
            self.assertEqual(restored["engine"], "opencode")
            self.assertEqual(restored["opencode_session_id"], oc_sid)
            self.assertEqual(restored["restore_mode"], "sqlite_store")
            self.assertFalse(stale_wal.exists())
            self.assertEqual(h2._opencode_session, oc_sid)
            self.assertTrue((ws2 / ".rsi" / "opencode_session_pin.json").is_file())

            # Verify restored SQLite DB passes integrity_check AND contains the WAL-only row!
            conn_check = sqlite3.connect(str(ws2 / ".xdg" / "data" / "opencode" / "opencode.db"))
            try:
                self.assertEqual(conn_check.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
                msgs = dict(conn_check.execute("SELECT id, content FROM message").fetchall())
                self.assertEqual(msgs.get("m3"), "wal_only_uncheckpointed_payload_b90")
            finally:
                conn_check.close()

            # Simulate worker restart: fresh OpenCodeHarness picks up pinned ses_... and passes --session <ses_id>
            h3 = OpenCodeHarness()
            h3.start(workdir=ws2, config={"harness": "opencode"})
            self.assertEqual(h3._opencode_session, oc_sid)
            captured_argv: list[list[str]] = []

            def fake_invoke(argv, prompt, **kwargs):
                captured_argv.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, "ok", "")

            with (
                mock.patch.object(h3, "write_gateway_config", return_value=None),
                mock.patch.object(h3, "invoke_with_prompt", side_effect=fake_invoke),
                mock.patch.object(h3, "driver_setting", return_value=""),
            ):
                h3._run_engine("/bin/opencode", "continue task", session_id="oc-run-1", surface_files=())
            self.assertEqual(len(captured_argv), 1)
            argv = captured_argv[0]
            self.assertIn("--session", argv)
            self.assertEqual(argv[argv.index("--session") + 1], oc_sid)

    def test_opencode_sqlite_credential_scan_refuses_secrets_inside_db(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for label, secret_payload, secrets_arg in (
                ("sk_token", "output leaked sk-opencodedbsecret1234567890", ()),
                ("bearer", "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", ()),
                ("known_secret", "env dump: CUSTOM_RUNTIME_KEY_VALUE_999", ("CUSTOM_RUNTIME_KEY_VALUE_999",)),
            ):
                ws = root / f"ws_{label}"
                ws.mkdir()
                db_path = ws / ".xdg" / "data" / "opencode" / "opencode.db"
                _create_opencode_sqlite_db(
                    db_path,
                    opencode_sid="ses_01dirty",
                    messages=[("m1", "assistant", secret_payload)],
                )
                harness = OpenCodeHarness()
                harness.start(workdir=ws, config={"harness": "opencode"})
                with self.assertRaises(NativeCheckpointCredentialError, msg=label):
                    export_native_checkpoint(
                        harness,
                        session_id=f"oc-{label}",
                        destination=root / f"{label}.tar.gz",
                        max_bytes=2 * 1024 * 1024,
                        secrets=secrets_arg,
                    )

            # Corrupt/non-SQLite database file is refused
            with self.assertRaises(TraceEvidenceError):
                pack_native_checkpoint_v2(
                    engine="opencode",
                    session_id="oc-corrupt",
                    files=[{"path": "xdg_data/opencode/opencode.db", "data": b"NOT_A_SQLITE_FILE", "format": "sqlite", "role": "primary"}],
                    destination=root / "corrupt.tar.gz",
                )

    def test_opencode_legacy_jsonl_truncation_and_restore_without_and_with_cli(self):
        oc_sid = "ses_01legacytrunc"
        raw = _jsonl_bytes(_opencode_rows(oc_sid, dangling=True, include_att2=True))
        truncated, meta = truncate_session_after_attempt("opencode", raw, after_attempt="att-001", encoding="jsonl")
        rows = [json.loads(line) for line in truncated.decode("utf-8").splitlines() if line.strip()]

        self.assertEqual(rows[0]["type"], "session")
        self.assertEqual(meta["opencode_session_id"], oc_sid)
        self.assertEqual(meta["dropped_dangling_calls"], ["oc_call_dangling"])
        full_text = truncated.decode("utf-8")
        self.assertIn("att-001", full_text)
        self.assertNotIn("att-002", full_text)
        self.assertNotIn("oc_call_dangling", full_text)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arch = root / "oc_legacy_v2.tar.gz"
            packed = pack_synthesized_session_archive(
                engine="opencode",
                session_id="oc-legacy-1",
                raw_session=truncated,
                destination=arch,
                session_meta=meta,
            )
            self.assertEqual(packed["verified"]["format"], "opencode_export_jsonl")
            self.assertEqual(packed["verified"]["native_session_id"], oc_sid)

            # Restore when opencode binary is NOT available: writes clean metadata & export JSON without crashing,
            # and MUST NOT pin a phantom ses_... ID (and removes any stale pin file).
            ws_no_cli = root / "ws_no_cli"
            (ws_no_cli / ".rsi").mkdir(parents=True)
            stale_pin = ws_no_cli / ".rsi" / "opencode_session_pin.json"
            stale_pin.write_text(json.dumps({"opencode_session_id": "ses_stale"}) + "\n", encoding="utf-8")
            h_no_cli = OpenCodeHarness()
            with mock.patch("shutil.which", return_value=None):
                res1 = restore_native_checkpoint(arch, harness=h_no_cli, workdir=ws_no_cli, session_id="oc-legacy-1")
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["restore_mode"], "exported_jsonl")
            self.assertFalse(res1["imported_via_cli"])
            self.assertFalse(res1["pinned"])
            self.assertEqual(res1["opencode_session_id"], oc_sid)
            self.assertIsNone(h_no_cli._opencode_session)
            self.assertFalse(stale_pin.exists())
            self.assertFalse(res1["binding"]["pinned"])
            self.assertIsNone(res1["binding"]["opencode_session_id"])
            rmeta = json.loads((ws_no_cli / ".rsi" / "opencode_restore_meta.json").read_text(encoding="utf-8"))
            self.assertFalse(rmeta["pinned"])
            self.assertTrue((ws_no_cli / ".rsi" / "opencode-trace" / f"{oc_sid}.export.json").is_file())
            export_doc = json.loads((ws_no_cli / ".rsi" / "opencode-trace" / f"{oc_sid}.export.json").read_text(encoding="utf-8"))
            self.assertEqual(export_doc["info"]["id"], oc_sid)
            self.assertGreaterEqual(len(export_doc["messages"]), 2)

            # Restore when opencode binary IS available: invokes ``opencode import <export.json>``
            # with isolated XDG_DATA_HOME / XDG_CONFIG_HOME / XDG_STATE_HOME and pins ses_... on success.
            ws_cli = root / "ws_cli"
            ws_cli.mkdir()
            h_cli = OpenCodeHarness()
            import_calls: list[tuple[list[str], dict]] = []

            def fake_run(cmd, **kwargs):
                import_calls.append((list(cmd), dict(kwargs.get("env") or {})))
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch("shutil.which", return_value="/fake/bin/opencode"),
                mock.patch("subprocess.run", side_effect=fake_run),
            ):
                res2 = restore_native_checkpoint(arch, harness=h_cli, workdir=ws_cli, session_id="oc-legacy-1")
            self.assertTrue(res2["ok"])
            self.assertTrue(res2["imported_via_cli"])
            self.assertTrue(res2["pinned"])
            self.assertEqual(h_cli._opencode_session, oc_sid)
            self.assertTrue((ws_cli / ".rsi" / "opencode_session_pin.json").is_file())
            self.assertEqual(len(import_calls), 1)
            self.assertEqual(import_calls[0][0][:2], ["/fake/bin/opencode", "import"])
            imp_env = import_calls[0][1]
            self.assertEqual(imp_env["XDG_DATA_HOME"], str(ws_cli / ".xdg" / "data"))
            self.assertEqual(imp_env["XDG_CONFIG_HOME"], str(ws_cli / ".xdg" / "config"))
            self.assertEqual(imp_env["XDG_STATE_HOME"], str(ws_cli / ".xdg" / "state"))

    # ------------------------------------------------------------------
    # End-to-End create_forked_run + prepare_in_place_resume (ZERO engine branches in run_fork.py!)
    # ------------------------------------------------------------------
    def test_e2e_forward_attempt_checkpoint_fork_and_in_place_resume_for_pi_and_opencode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # --- 1. Pi forward-looking Attempt Checkpoints -> Fork & In-Place Resume ---
            pi_src = root / "pi_src"
            pi_sid = "pi-e2e-session"
            pi_ws_att1 = root / "pi_ws_att1"
            pi_ws_att2 = root / "pi_ws_att2"
            pi_ws_att1.mkdir()
            pi_ws_att2.mkdir()
            pi_h1 = PiHarness()
            pi_h1.start(workdir=pi_ws_att1, config={"harness": "pi"})
            pi_uuid = pi_h1._session_uuid(pi_sid)
            (pi_ws_att1 / ".rsi" / "pi-sessions").mkdir(parents=True, exist_ok=True)
            (pi_ws_att1 / ".rsi" / "pi-sessions" / f"{pi_uuid}.jsonl").write_bytes(
                _jsonl_bytes(_pi_rows(pi_uuid, include_att2=False))
            )
            pi_ckpt_1 = root / "pi_ckpt_att1.tar.gz"
            export_native_checkpoint(pi_h1, session_id=pi_sid, destination=pi_ckpt_1, max_bytes=1024 * 1024)

            pi_h2 = PiHarness()
            pi_h2.start(workdir=pi_ws_att2, config={"harness": "pi"})
            (pi_ws_att2 / ".rsi" / "pi-sessions").mkdir(parents=True, exist_ok=True)
            (pi_ws_att2 / ".rsi" / "pi-sessions" / f"{pi_uuid}.jsonl").write_bytes(
                _jsonl_bytes(_pi_rows(pi_uuid, include_att2=True))
            )
            pi_ckpt_2 = root / "pi_ckpt_att2.tar.gz"
            export_native_checkpoint(pi_h2, session_id=pi_sid, destination=pi_ckpt_2, max_bytes=1024 * 1024)

            _build_run_dir(
                pi_src,
                run_id="run-pi-orig",
                harness="pi",
                session_id=pi_sid,
                attempts=[("att-001", 0.74), ("att-002", 0.91)],
                record_attempt_checkpoints=True,
                checkpoint_archives={"att-001": pi_ckpt_1, "att-002": pi_ckpt_2},
            )
            pi_snap_before = _snapshot_tree(pi_src)

            pi_fork = root / "pi_fork"
            fork_res = create_forked_run(pi_src, after_attempt="att-001", target_run_dir=pi_fork)
            self.assertEqual(pi_snap_before, _snapshot_tree(pi_src))
            self.assertTrue((pi_fork / FORK_LINEAGE_REL).is_file())
            staged_pi = pi_fork / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
            self.assertTrue(staged_pi.is_file())
            v_pi = validate_native_checkpoint(staged_pi, session_id=pi_sid, max_bytes=DEFAULT_MAX_BYTES, engine="pi")
            self.assertEqual(v_pi["engine"], "pi")

            # Restore staged fork checkpoint into a new worker workdir
            pi_fork_ws = root / "pi_fork_ws"
            pi_fork_ws.mkdir()
            pi_restore = restore_native_checkpoint(staged_pi, harness="pi", workdir=pi_fork_ws, session_id=pi_sid)
            self.assertTrue(pi_restore["ok"])
            self.assertEqual(pi_restore["session_uuid"], pi_uuid)
            restored_pi_text = Path(pi_restore["restored_paths"][0]).read_text(encoding="utf-8")
            self.assertIn("att-001", restored_pi_text)
            self.assertNotIn("att-002", restored_pi_text)

            # In-place resume on pi_src
            res_pi_ip = prepare_in_place_resume(pi_src, extend_wall_hours=0.25)
            self.assertEqual(res_pi_ip["mode"], "in_place_resume")
            self.assertEqual(res_pi_ip["latest_completed_attempt"], "att-002")
            self.assertIsNotNone(res_pi_ip["staged_checkpoint"]["staged_resume_checkpoint"])
            self.assertTrue((pi_src / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz").is_file())

            # --- 2. OpenCode forward-looking Attempt Checkpoints (lossless SQLite!) -> Fork & In-Place Resume ---
            oc_src = root / "oc_src"
            oc_sid_run = "oc-e2e-session"
            oc_native_sid = "ses_01e2efork"
            oc_ws_1 = root / "oc_ws_1"
            oc_ws_2 = root / "oc_ws_2"
            oc_ws_1.mkdir()
            oc_ws_2.mkdir()

            _create_opencode_sqlite_db(
                oc_ws_1 / ".xdg" / "data" / "opencode" / "opencode.db",
                opencode_sid=oc_native_sid,
                directory=str(oc_ws_1),
                messages=[("m1", "assistant", "exact_att1_sqlite_state")],
            )
            oc_h1 = OpenCodeHarness()
            oc_h1.start(workdir=oc_ws_1, config={"harness": "opencode"})
            oc_h1._opencode_session = oc_native_sid
            oc_ckpt_1 = root / "oc_ckpt_att1.tar.gz"
            export_native_checkpoint(oc_h1, session_id=oc_sid_run, destination=oc_ckpt_1, max_bytes=2 * 1024 * 1024)

            _create_opencode_sqlite_db(
                oc_ws_2 / ".xdg" / "data" / "opencode" / "opencode.db",
                opencode_sid=oc_native_sid,
                directory=str(oc_ws_2),
                messages=[("m1", "assistant", "exact_att1_sqlite_state"), ("m2", "assistant", "att2_state")],
            )
            oc_h2 = OpenCodeHarness()
            oc_h2.start(workdir=oc_ws_2, config={"harness": "opencode"})
            oc_h2._opencode_session = oc_native_sid
            oc_ckpt_2 = root / "oc_ckpt_att2.tar.gz"
            export_native_checkpoint(oc_h2, session_id=oc_sid_run, destination=oc_ckpt_2, max_bytes=2 * 1024 * 1024)

            _build_run_dir(
                oc_src,
                run_id="run-oc-orig",
                harness="opencode",
                session_id=oc_sid_run,
                attempts=[("att-001", 0.78), ("att-002", 0.93)],
                record_attempt_checkpoints=True,
                checkpoint_archives={"att-001": oc_ckpt_1, "att-002": oc_ckpt_2},
            )
            oc_snap_before = _snapshot_tree(oc_src)

            oc_fork = root / "oc_fork"
            create_forked_run(oc_src, after_attempt="att-001", target_run_dir=oc_fork)
            self.assertEqual(oc_snap_before, _snapshot_tree(oc_src))
            staged_oc = oc_fork / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
            self.assertTrue(staged_oc.is_file())
            v_oc = validate_native_checkpoint(staged_oc, session_id=oc_sid_run, max_bytes=DEFAULT_MAX_BYTES, engine="opencode")
            self.assertEqual(v_oc["format"], "opencode_session_store")

            oc_fork_ws = root / "oc_fork_ws"
            oc_fork_ws.mkdir()
            oc_restore = restore_native_checkpoint(staged_oc, harness="opencode", workdir=oc_fork_ws, session_id=oc_sid_run)
            self.assertTrue(oc_restore["ok"])
            self.assertEqual(oc_restore["opencode_session_id"], oc_native_sid)
            self.assertEqual(oc_restore["restore_mode"], "sqlite_store")
            conn = sqlite3.connect(str(oc_fork_ws / ".xdg" / "data" / "opencode" / "opencode.db"))
            try:
                rows = dict(conn.execute("SELECT id, content FROM message").fetchall())
                self.assertEqual(rows, {"m1": "exact_att1_sqlite_state"})
            finally:
                conn.close()

            res_oc_ip = prepare_in_place_resume(oc_src, extend_wall_hours=0.25)
            self.assertEqual(res_oc_ip["mode"], "in_place_resume")
            self.assertEqual(res_oc_ip["latest_completed_attempt"], "att-002")
            self.assertIsNotNone(res_oc_ip["staged_checkpoint"]["staged_resume_checkpoint"])
            self.assertTrue((oc_src / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz").is_file())

    def test_e2e_legacy_session_evidence_fork_for_pi_and_opencode_is_readonly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Legacy Pi run (only session_evidence_snapshot.tar.gz)
            pi_uuid = "99999999-aaaa-4bbb-8ccc-dddddddddddd"
            pi_legacy = root / "pi_legacy"
            _build_run_dir(
                pi_legacy,
                run_id="run-pi-legacy",
                harness="pi",
                session_id="pi-leg-sid",
                attempts=[("att-001", 0.74), ("att-002", 0.91)],
                record_attempt_checkpoints=False,
                legacy_trace_payload=(f"native/pi-{pi_uuid}.jsonl", _jsonl_bytes(_pi_rows(pi_uuid, dangling=True))),
            )
            pi_before = _snapshot_tree(pi_legacy)
            pi_fork = root / "pi_legacy_fork"
            create_forked_run(pi_legacy, after_attempt="att-001", target_run_dir=pi_fork)
            self.assertEqual(pi_before, _snapshot_tree(pi_legacy))
            staged_pi = pi_fork / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
            self.assertTrue(staged_pi.is_file())
            ws_pi = root / "ws_pi_leg"
            ws_pi.mkdir()
            res_pi = restore_native_checkpoint(staged_pi, harness="pi", workdir=ws_pi, session_id="pi-leg-sid")
            self.assertTrue(res_pi["ok"])
            self.assertEqual(res_pi["session_uuid"], pi_uuid)
            restored_jsonl = Path(res_pi["restored_paths"][0]).read_text(encoding="utf-8")
            self.assertIn("att-001", restored_jsonl)
            self.assertNotIn("att-002", restored_jsonl)
            self.assertNotIn("call_dangling", restored_jsonl)

            # Legacy OpenCode run (only session_evidence_snapshot.tar.gz)
            oc_sid = "ses_01legacyfork"
            oc_legacy = root / "oc_legacy"
            _build_run_dir(
                oc_legacy,
                run_id="run-oc-legacy",
                harness="opencode",
                session_id="oc-leg-sid",
                attempts=[("att-001", 0.78), ("att-002", 0.93)],
                record_attempt_checkpoints=False,
                legacy_trace_payload=(f"native/opencode-{oc_sid}.jsonl", _jsonl_bytes(_opencode_rows(oc_sid, dangling=True))),
            )
            oc_before = _snapshot_tree(oc_legacy)
            oc_fork = root / "oc_legacy_fork"
            create_forked_run(oc_legacy, after_attempt="att-001", target_run_dir=oc_fork)
            self.assertEqual(oc_before, _snapshot_tree(oc_legacy))
            staged_oc = oc_fork / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
            self.assertTrue(staged_oc.is_file())
            ws_oc = root / "ws_oc_leg"
            ws_oc.mkdir()
            with mock.patch("shutil.which", return_value=None):
                res_oc = restore_native_checkpoint(staged_oc, harness="opencode", workdir=ws_oc, session_id="oc-leg-sid")
            self.assertTrue(res_oc["ok"])
            self.assertEqual(res_oc["opencode_session_id"], oc_sid)
            self.assertEqual(res_oc["restore_mode"], "exported_jsonl")

    def test_runner_bootstrap_resume_checkpoint_for_pi_and_opencode(self):
        from multivac_rsi.runner.main import _run_harness

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Prepare Pi checkpoint
            pi_uuid = "12345678-1234-4123-8123-123456789abc"
            pi_arch = root / "boot_pi.tar.gz"
            pack_native_checkpoint_v2(
                engine="pi",
                session_id="boot-pi-sid",
                files=[{"path": f"{pi_uuid}.jsonl", "data": _jsonl_bytes(_pi_rows(pi_uuid, include_att2=False)), "format": "jsonl", "role": "primary"}],
                destination=pi_arch,
            )

            ws_pi = root / "ws_boot_pi"
            ws_pi.mkdir()
            seen_pi: dict[str, object] = {}
            real_pi = PiHarness()

            def fake_pi_turn(prompt, session_id=None):
                seen_pi["prompt"] = prompt
                seen_pi["uuid"] = real_pi._session_uuid(session_id)
                return SimpleNamespace(status="ok", error=None, error_kind=None, messages=[])

            with (
                mock.patch("multivac_rsi.runner.main.load_harness", return_value=real_pi),
                mock.patch.object(real_pi, "run_turn", side_effect=fake_pi_turn),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("RSI_AGENT_RUNTIME_CONFIG", None)
                os.environ.pop("RSI_AGENT_BASE_URL", None)
                args = SimpleNamespace(
                    harness="pi",
                    session_id="boot-pi-sid",
                    prompt="",
                    resume_checkpoint=str(pi_arch),
                )
                rc = _run_harness(args, ws_pi, evidence=AgentEvidenceSpec(native_checkpoint="optional", native_trace="disabled"))
            self.assertEqual(rc, 0)
            self.assertEqual(seen_pi["uuid"], pi_uuid)
            self.assertIn("Session restored from attempt checkpoint", str(seen_pi["prompt"]))

            # Prepare OpenCode SQLite checkpoint
            oc_sid = "ses_01bootoc"
            oc_src_ws = root / "oc_src_boot"
            oc_src_ws.mkdir()
            _create_opencode_sqlite_db(
                oc_src_ws / ".xdg" / "data" / "opencode" / "opencode.db",
                opencode_sid=oc_sid,
                directory=str(oc_src_ws),
            )
            oc_exp = OpenCodeHarness()
            oc_exp.start(workdir=oc_src_ws, config={"harness": "opencode"})
            oc_exp._opencode_session = oc_sid
            oc_arch = root / "boot_oc.tar.gz"
            export_native_checkpoint(oc_exp, session_id="boot-oc-sid", destination=oc_arch, max_bytes=2 * 1024 * 1024)

            ws_oc = root / "ws_boot_oc"
            ws_oc.mkdir()
            seen_oc: dict[str, object] = {}
            real_oc = OpenCodeHarness()

            def fake_oc_turn(prompt, session_id=None):
                seen_oc["prompt"] = prompt
                seen_oc["opencode_sid"] = real_oc._opencode_session
                return SimpleNamespace(status="ok", error=None, error_kind=None, messages=[])

            with (
                mock.patch("multivac_rsi.runner.main.load_harness", return_value=real_oc),
                mock.patch.object(real_oc, "run_turn", side_effect=fake_oc_turn),
            ):
                args_oc = SimpleNamespace(
                    harness="opencode",
                    session_id="boot-oc-sid",
                    prompt="",
                    resume_checkpoint=str(oc_arch),
                )
                rc_oc = _run_harness(args_oc, ws_oc, evidence=AgentEvidenceSpec(native_checkpoint="optional", native_trace="disabled"))
            self.assertEqual(rc_oc, 0)
            self.assertEqual(seen_oc["opencode_sid"], oc_sid)
            self.assertTrue((ws_oc / ".xdg" / "data" / "opencode" / "opencode.db").is_file())

    # ------------------------------------------------------------------
    # Dual Pre-Review Hardening Regression Tests
    # ------------------------------------------------------------------
    def test_security_rejects_traversal_absolute_and_flag_session_ids(self):
        from multivac_rsi.runner.native_checkpoint import _write_restored_file

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. _write_restored_file itself refuses traversal & absolute paths
            dst_root = root / "safe_root"
            dst_root.mkdir()
            for bad_rel in ("../escape.jsonl", "../../etc/passwd", "/tmp/pwned.jsonl", "sub/../../escape"):
                with self.assertRaises(TraceEvidenceError, msg=bad_rel):
                    _write_restored_file(dst_root, bad_rel, b"nope")
            self.assertFalse((root / "escape.jsonl").exists())

            # 2. Pi session_uuid traversal, absolute path, and CLI flag injection refused at pack & validate/restore
            for bad_id in ("../../../escape", "/tmp/pwned", "--flag", "bad/slash", "a..b"):
                bad_rows = _pi_rows(session_uuid=bad_id, include_att2=False)
                raw = _jsonl_bytes(bad_rows)
                with self.assertRaises(TraceEvidenceError, msg=f"pack pi {bad_id}"):
                    pack_native_checkpoint_v2(
                        engine="pi",
                        session_id="pi-bad",
                        files=[{"path": "sess.jsonl", "data": raw, "format": "jsonl", "role": "primary"}],
                        destination=root / "bad_pi.tar.gz",
                    )
                with self.assertRaises(ValueError, msg=f"synth pi {bad_id}"):
                    pack_synthesized_session_archive(
                        engine="pi",
                        session_id="pi-bad",
                        raw_session=raw,
                        destination=root / "bad_pi_synth.tar.gz",
                        session_meta={"session_uuid": bad_id, "native_session_id": bad_id},
                    )

            # Crafted archive bypassing pack_native_checkpoint_v2 with tampered manifest metadata
            clean_raw = _jsonl_bytes(_pi_rows(include_att2=False))
            crafted_tar = root / "crafted_pi.tar.gz"
            crafted_mf = {
                "schema_version": SCHEMA_V2,
                "engine": "pi",
                "session_id": "pi-bad",
                "native_session_id": "../../../escape",
                "format": "pi_session_jsonl",
                "files": [
                    {
                        "path": "sess.jsonl",
                        "bytes": len(clean_raw),
                        "sha256": hashlib.sha256(clean_raw).hexdigest(),
                        "format": "jsonl",
                        "role": "primary",
                    }
                ],
                "session_relative_path": "sess.jsonl",
                "session_sha256": hashlib.sha256(clean_raw).hexdigest(),
                "bytes": len(clean_raw),
                "total_bytes": len(clean_raw),
                "metadata": {"records_count": 5, "session_uuid": "../../../escape", "cwd": "/workspace"},
            }
            with tarfile.open(crafted_tar, "w:gz") as tf:
                for n, b in (("manifest.json", json.dumps(crafted_mf).encode()), ("sess.jsonl", clean_raw)):
                    ti = tarfile.TarInfo(n)
                    ti.size = len(b)
                    tf.addfile(ti, io.BytesIO(b))
            ws_target = root / "ws_pi_target"
            ws_target.mkdir()
            with self.assertRaises(TraceEvidenceError):
                restore_native_checkpoint(crafted_tar, harness="pi", workdir=ws_target, session_id="pi-bad")
            self.assertFalse((root / "escape.jsonl").exists())

            # Poisoned Pi pin file is ignored (never injected as CLI flag)
            pin_ws = root / "ws_pin_poison"
            pi_sess_dir = pin_ws / ".rsi" / "pi-sessions"
            pi_sess_dir.mkdir(parents=True)
            (pi_sess_dir / "multivac_session_pin.json").write_text(
                json.dumps({"session_id": "pi-s", "session_uuid": "--evil-flag"}), encoding="utf-8"
            )
            h_pi = PiHarness()
            h_pi.start(workdir=pin_ws, config={"harness": "pi"})
            self.assertIsNone(h_pi._read_session_pin("pi-s"))
            self.assertNotEqual(h_pi._session_uuid("pi-s"), "--evil-flag")

            # 3. OpenCode invalid ses_... IDs refused in JSONL, meta JSON, and SQLite DB
            for bad_oc in ("ses_../../evil", "ses_/tmp/pwn", "ses_bad space", "--flag"):
                bad_oc_rows = _opencode_rows(opencode_sid=bad_oc, include_att2=False)
                with self.assertRaises(TraceEvidenceError, msg=f"oc jsonl {bad_oc}"):
                    pack_native_checkpoint_v2(
                        engine="opencode",
                        session_id="oc-bad",
                        files=[{"path": "opencode_trace/s.jsonl", "data": _jsonl_bytes(bad_oc_rows), "format": "jsonl", "role": "primary"}],
                        destination=root / "bad_oc.tar.gz",
                    )

    def test_sqlite_hardening_freelist_deleted_secret_ddl_virtual_table_delete_mode_and_uri_chars(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Secret deleted before backup() (remains in unvacuumed freelist page!) -> caught
            ws_del = root / "ws_deleted_secret"
            ws_del.mkdir()
            db_del = ws_del / ".xdg" / "data" / "opencode" / "opencode.db"
            db_del.parent.mkdir(parents=True)
            conn = sqlite3.connect(str(db_del))
            conn.execute("PRAGMA secure_delete = OFF")
            conn.execute("CREATE TABLE session (id TEXT PRIMARY KEY, directory TEXT)")
            conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
            conn.execute("INSERT INTO session VALUES ('ses_01freelist', '/workspace')")
            conn.execute(
                "INSERT INTO notes VALUES (1, ?)",
                ("padding " * 20 + "sk-freelistdeletedsecret1234567890",),
            )
            conn.commit()
            conn.execute("DELETE FROM notes WHERE id = 1")
            conn.commit()
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0], 0)
            conn.close()
            self.assertIn(b"sk-freelistdeletedsecret1234567890", db_del.read_bytes())
            h_del = OpenCodeHarness()
            h_del.start(workdir=ws_del, config={"harness": "opencode"})
            with self.assertRaises(NativeCheckpointCredentialError):
                export_native_checkpoint(h_del, session_id="oc-del", destination=root / "del.tar.gz", max_bytes=2 * 1024 * 1024)
            # Also confirm staging dir cleaned up even when export raises!
            self.assertFalse((ws_del / ".rsi" / "opencode-checkpoint-staging").exists())

            # 2. Secret inside sqlite_master DDL (e.g. VIEW / DEFAULT) -> caught
            ws_ddl = root / "ws_ddl_secret"
            ws_ddl.mkdir()
            db_ddl = ws_ddl / ".xdg" / "data" / "opencode" / "opencode.db"
            db_ddl.parent.mkdir(parents=True)
            conn = sqlite3.connect(str(db_ddl))
            conn.execute("CREATE TABLE session (id TEXT PRIMARY KEY, token TEXT DEFAULT 'Bearer secretDDLtoken1234567890')")
            conn.commit()
            conn.close()
            h_ddl = OpenCodeHarness()
            h_ddl.start(workdir=ws_ddl, config={"harness": "opencode"})
            with self.assertRaises(NativeCheckpointCredentialError):
                export_native_checkpoint(h_ddl, session_id="oc-ddl", destination=root / "ddl.tar.gz", max_bytes=2 * 1024 * 1024)

            # 3. CREATE VIRTUAL TABLE rejected in untrusted checkpoint DBs
            ws_vt = root / "ws_vtable"
            ws_vt.mkdir()
            db_vt = ws_vt / ".xdg" / "data" / "opencode" / "opencode.db"
            db_vt.parent.mkdir(parents=True)
            conn = sqlite3.connect(str(db_vt))
            conn.execute("CREATE VIRTUAL TABLE vt USING fts5(content)")
            conn.commit()
            conn.close()
            h_vt = OpenCodeHarness()
            h_vt.start(workdir=ws_vt, config={"harness": "opencode"})
            with self.assertRaises(TraceEvidenceError):
                export_native_checkpoint(h_vt, session_id="oc-vt", destination=root / "vt.tar.gz", max_bytes=2 * 1024 * 1024)

            # 4. WAL-mode source backs up to self-contained DELETE-mode DB, cleans staging, and handles URI chars (?, #, %)
            ws_uri = root / "ws with #hash ?q %20"
            ws_uri.mkdir()
            db_uri = ws_uri / ".xdg" / "data" / "opencode" / "opencode.db"
            wal_conn = _create_opencode_sqlite_db(db_uri, opencode_sid="ses_01urimode", directory=str(ws_uri), wal_mode=True)
            try:
                h_uri = OpenCodeHarness()
                h_uri.start(workdir=ws_uri, config={"harness": "opencode"})
                h_uri._opencode_session = "ses_01urimode"
                arch_uri = root / "uri.tar.gz"
                receipt = export_native_checkpoint(h_uri, session_id="oc-uri", destination=arch_uri, max_bytes=2 * 1024 * 1024)
            finally:
                wal_conn.close()
            self.assertTrue(receipt["ok"])
            self.assertFalse((ws_uri / ".rsi" / "opencode-checkpoint-staging").exists())

            ws_out = root / "ws_uri_out"
            ws_out.mkdir()
            restore_native_checkpoint(arch_uri, harness="opencode", workdir=ws_out, session_id="oc-uri")
            restored_db = ws_out / ".xdg" / "data" / "opencode" / "opencode.db"
            conn_chk = sqlite3.connect(str(restored_db))
            try:
                jmode = conn_chk.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(jmode).lower(), "delete")
            finally:
                conn_chk.close()

    def test_opencode_multi_session_preserves_active_session_id_and_active_trace(self):
        from multivac_rsi.attempt_checkpoint import _extract_primary_session_from_archive

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws1 = root / "ws_multi"
            ws1.mkdir()
            db_path = ws1 / ".xdg" / "data" / "opencode" / "opencode.db"
            _create_opencode_sqlite_db(
                db_path,
                opencode_sid="ses_01aaa_old",
                directory=str(ws1),
                messages=[("m_old", "assistant", "old session msg")],
            )
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "INSERT INTO session (id, directory, title, created) VALUES (?, ?, ?, ?)",
                ("ses_01zzz_new", str(ws1), "Fresh Epoch Session", 1700000100),
            )
            conn.execute(
                "INSERT INTO message (id, session_id, role, content) VALUES (?, ?, ?, ?)",
                ("m_new", "ses_01zzz_new", "assistant", "new session msg"),
            )
            conn.commit()
            conn.close()

            tdir = ws1 / ".rsi" / "opencode-trace"
            tdir.mkdir(parents=True)
            (tdir / "ses_01aaa_old.jsonl").write_bytes(_jsonl_bytes(_opencode_rows("ses_01aaa_old", include_att2=False)))
            (tdir / "ses_01zzz_new.jsonl").write_bytes(_jsonl_bytes(_opencode_rows("ses_01zzz_new", include_att2=True)))

            h1 = OpenCodeHarness()
            h1.start(workdir=ws1, config={"harness": "opencode"})
            h1._opencode_session = "ses_01zzz_new"

            arch = root / "multi_oc.tar.gz"
            receipt = export_native_checkpoint(h1, session_id="oc-multi", destination=arch, max_bytes=4 * 1024 * 1024)
            # Active ses_01zzz_new MUST win over oldest SQLite row ses_01aaa_old!
            self.assertEqual(receipt["native_session_id"], "ses_01zzz_new")
            self.assertEqual(receipt["metadata"]["opencode_session_id"], "ses_01zzz_new")
            trace_paths = [f["path"] for f in receipt["files"] if f["path"].startswith("opencode_trace/")]
            self.assertEqual(trace_paths[0], "opencode_trace/ses_01zzz_new.jsonl")

            # _extract_primary_session_from_archive picks active trace, not alphabetically first!
            raw_extracted, rel_extracted, enc_extracted, _mf = _extract_primary_session_from_archive(arch, "native_checkpoint")
            self.assertEqual(rel_extracted, "opencode_trace/ses_01zzz_new.jsonl")
            self.assertEqual(enc_extracted, "jsonl")
            self.assertIn("ses_01zzz_new", raw_extracted.decode("utf-8"))

            # Restore pins active ses_01zzz_new!
            ws2 = root / "ws_multi_restored"
            ws2.mkdir()
            h2 = OpenCodeHarness()
            res = restore_native_checkpoint(arch, harness=h2, workdir=ws2, session_id="oc-multi")
            self.assertTrue(res["ok"])
            self.assertTrue(res["pinned"])
            self.assertEqual(res["opencode_session_id"], "ses_01zzz_new")
            self.assertEqual(h2._opencode_session, "ses_01zzz_new")


if __name__ == "__main__":
    unittest.main()
