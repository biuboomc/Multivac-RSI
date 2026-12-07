"""Batch 89 WS1 tests: unified attempt checkpoints, multi-engine native checkpoints,
attempt-boundary JSONL truncation, legacy synthesis, and worker bootstrap restore.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from multivac_rsi.attempt_checkpoint import (
    ATTEMPT_CHECKPOINT_SCHEMA,
    CHECKPOINTS_REL,
    DEFAULT_LARGE_FILE_BYTES,
    list_attempt_checkpoints,
    load_attempt_checkpoint,
    record_attempt_checkpoint,
    restore_workspace_archive,
    synthesize_attempt_checkpoint_from_legacy,
    truncate_session_after_attempt,
)
from multivac_rsi.harness_engine import exports_native_checkpoint
from multivac_rsi.runner.engines import ClaudeCodeHarness, CodexHarness, DshHarness
from multivac_rsi.runner.native_checkpoint import (
    ARCHIVE_REL,
    RECEIPT_REL,
    SCHEMA,
    SCHEMA_V2,
    NativeCheckpointCredentialError,
    export_native_checkpoint,
    export_native_checkpoint_snapshot,
    install_native_checkpoint,
    pack_native_checkpoint_v2,
    restore_native_checkpoint,
    validate_native_checkpoint,
    zstd_compress,
)
from multivac_rsi.runner.trace_evidence import (
    SCHEMA as TRACE_SCHEMA,
    AgentEvidenceSpec,
    TraceEvidenceError,
    _decode,
)
from multivac_rsi.trace_retention import (
    accept_native_checkpoint_snapshot,
    pull_native_checkpoint_snapshot,
    retain_worker_native_checkpoint,
)


def _jsonl_bytes(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")


def _dsh_rows(session_id: str = "sess-dsh", *, include_att2: bool = True, dangling_after_att1: bool = False) -> list[dict]:
    rows: list[dict] = [
        {"type": "session", "version": 3, "id": session_id, "cwd": "/workspace", "delegationDepth": 0},
        {"type": "turn/start", "seq": 0},
        {"type": "tool/call", "seq": 1, "data": {"callId": "c1", "name": "submit_attempt", "arguments": "{}"}},
        {
            "type": "tool/result",
            "seq": 2,
            "data": {
                "message": {
                    "source": {"callId": "c1"},
                    "content": [{"type": "text", "text": json.dumps({"attempt_id": "att-001", "state": "completed", "score": 0.72})}],
                }
            },
        },
        {"type": "step/end", "seq": 3},
    ]
    if dangling_after_att1:
        rows.append({"type": "tool/call", "seq": 4, "data": {"callId": "c-dangling", "name": "bash", "arguments": "{}"}})
    if include_att2:
        rows.extend([
            {"type": "tool/call", "seq": 5, "data": {"callId": "c2", "name": "submit_attempt", "arguments": json.dumps({"note": "based on att-001"})}},
            {
                "type": "tool/result",
                "seq": 6,
                "data": {
                    "message": {
                        "source": {"callId": "c2"},
                        "content": [{"type": "text", "text": json.dumps({"attempt_id": "att-002", "prev": "att-001", "state": "completed", "score": 0.85})}],
                    }
                },
            },
            {"type": "turn/end", "seq": 7},
        ])
    else:
        rows.append({"type": "turn/end", "seq": len(rows) - 1})
    for idx, row in enumerate(rows[1:]):
        row["seq"] = idx
    return rows


def _codex_rows(thread_id: str = "11111111-2222-3333-4444-555555555555", *, dangling: bool = False) -> list[dict]:
    rows: list[dict] = [
        {"type": "session_meta", "timestamp": "2026-12-07T00:00:00Z", "payload": {"id": thread_id, "cwd": "/workspace"}},
        {"type": "turn_context", "timestamp": "2026-12-07T00:00:01Z", "payload": {"cwd": "/workspace", "model": "gpt-5"}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "fc-1", "name": "shell", "arguments": '{"cmd":"submit"}'}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "fc-1", "output": '{"attempt_id": "att-001", "state": "submitted"}'}},
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "fc-1b", "name": "shell", "arguments": '{"cmd":"status"}'}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "fc-1b", "output": '{"attempt_id": "att-001", "state": "completed", "score": 0.65}'}},
        {"type": "token_usage_record", "payload": {"response_id": "r1", "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}},
    ]
    if dangling:
        rows.insert(
            4,
            {"type": "response_item", "payload": {"type": "function_call", "call_id": "fc-orphan", "name": "shell", "arguments": '{"cmd":"unfinished"}'}},
        )
    rows.extend([
        {"type": "response_item", "payload": {"type": "function_call", "call_id": "fc-2", "name": "shell", "arguments": '{"cmd":"submit 2"}'}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "fc-2", "output": '{"attempt_id": "att-002", "prev": "att-001", "state": "completed", "score": 0.91}'}},
    ])
    return rows


def _claude_rows(session_uuid: str = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", *, dangling: bool = False) -> list[dict]:
    rows: list[dict] = [
        {
            "type": "user",
            "uuid": "u-1",
            "parentUuid": None,
            "sessionId": session_uuid,
            "cwd": "/workspace",
            "message": {"role": "user", "content": "Start task"},
        },
        {
            "type": "assistant",
            "uuid": "a-1",
            "parentUuid": "u-1",
            "sessionId": session_uuid,
            "cwd": "/workspace",
            "message": {
                "id": "msg-1",
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Submitting attempt 1"},
                    {"type": "tool_use", "id": "tu-1", "name": "Bash", "input": {"command": "multivac-rsi eval submit"}},
                ],
            },
        },
    ]
    parent = "a-1"
    if dangling:
        rows.append(
            {
                "type": "assistant",
                "uuid": "a-dangling",
                "parentUuid": parent,
                "sessionId": session_uuid,
                "cwd": "/workspace",
                "message": {
                    "id": "msg-1d",
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu-dangling", "name": "Bash", "input": {"command": "never ran"}}],
                },
            }
        )
        parent = "a-dangling"
    rows.extend([
        {
            "type": "user",
            "uuid": "u-2",
            "parentUuid": parent,
            "sessionId": session_uuid,
            "cwd": "/workspace",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu-1", "content": '{"attempt_id": "att-001", "state": "completed", "score": 0.77}'}
                ],
            },
        },
        {
            "type": "assistant",
            "uuid": "a-2",
            "parentUuid": "u-2",
            "sessionId": session_uuid,
            "cwd": "/workspace",
            "message": {
                "id": "msg-2",
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Now starting attempt 2 based on att-001"},
                    {"type": "tool_use", "id": "tu-2", "name": "Bash", "input": {"command": "multivac-rsi eval submit"}},
                ],
            },
        },
        {
            "type": "user",
            "uuid": "u-3",
            "parentUuid": "a-2",
            "sessionId": session_uuid,
            "cwd": "/workspace",
            "message": {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu-2", "content": '{"attempt_id": "att-002", "state": "completed", "score": 0.90}'}
                ],
            },
        },
    ])
    return rows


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


def _dir_snapshot(root: Path) -> dict[str, tuple[int, str]]:
    snap: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            snap[rel] = (len(data), hashlib.sha256(data).hexdigest())
    return snap


class TestB89EngineCheckpointRestore(unittest.TestCase):
    def test_engine_capabilities_declare_native_checkpoint_export(self):
        from multivac_rsi.runner.engines import OpenCodeHarness, PiHarness
        self.assertTrue(exports_native_checkpoint("dsh"))
        self.assertTrue(exports_native_checkpoint("codex"))
        self.assertTrue(exports_native_checkpoint("claude-code"))
        self.assertTrue(exports_native_checkpoint("pi"))
        self.assertTrue(exports_native_checkpoint("opencode"))
        self.assertFalse(exports_native_checkpoint("no-such-engine"))
        self.assertTrue(DshHarness().capabilities().native_checkpoint_export)
        self.assertTrue(CodexHarness().capabilities().native_checkpoint_export)
        self.assertTrue(ClaudeCodeHarness().capabilities().native_checkpoint_export)
        self.assertTrue(PiHarness().capabilities().native_checkpoint_export)
        self.assertTrue(OpenCodeHarness().capabilities().native_checkpoint_export)

    def test_dsh_v1_backward_compat_and_v2_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "ws"
            ws.mkdir()
            harness = DshHarness()
            harness.start(workdir=ws, config={"harness": "dsh"})
            profile = harness._surface.paths.profile
            raw_zstd = zstd_compress(_jsonl_bytes(_dsh_rows("run-1", include_att2=False)))
            sess_path = profile / "sessions" / "2026-12-07" / "run-1" / "session.v3.jsonl.zstd"
            sess_path.parent.mkdir(parents=True)
            sess_path.write_bytes(raw_zstd)

            v1_archive = root / "dsh_v1.tar.gz"
            receipt_v1 = export_native_checkpoint(harness, session_id="run-1", destination=v1_archive, max_bytes=1024 * 1024)
            self.assertEqual(receipt_v1["schema_version"], SCHEMA)
            verified_v1 = validate_native_checkpoint(v1_archive, session_id="run-1", max_bytes=1024 * 1024)
            self.assertEqual(receipt_v1, verified_v1)

            restored_prof = root / "restored_prof"
            spec = install_native_checkpoint(v1_archive, profile=restored_prof, session_id="run-1", max_bytes=1024 * 1024)
            self.assertEqual((restored_prof / spec["session_relative_path"]).read_bytes(), raw_zstd)

            v2_archive = root / "dsh_v2.tar.gz"
            receipt_v2 = export_native_checkpoint(
                harness, session_id="run-1", destination=v2_archive, max_bytes=1024 * 1024, schema_version=SCHEMA_V2
            )
            self.assertEqual(receipt_v2["schema_version"], SCHEMA_V2)
            verified_v2 = validate_native_checkpoint(v2_archive, session_id="run-1", max_bytes=1024 * 1024, engine="dsh")
            self.assertEqual(receipt_v2, verified_v2)

            ws2 = root / "ws2"
            ws2.mkdir()
            restored = restore_native_checkpoint(v2_archive, harness="dsh", workdir=ws2, session_id="run-1")
            self.assertTrue(restored["ok"])
            self.assertEqual(restored["engine"], "dsh")
            self.assertEqual(Path(restored["restored_paths"][0]).read_bytes(), raw_zstd)

    def test_codex_v2_pack_validate_restore_and_resume_thread_pinning(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws1 = root / "ws1"
            ws1.mkdir()
            thread_id = "11111111-2222-3333-4444-555555555555"
            rollout_rel = f"sessions/2026/12/07/rollout-20261207-{thread_id}.jsonl"
            rollout_path = ws1 / ".codex" / rollout_rel
            rollout_path.parent.mkdir(parents=True)
            rollout_bytes = _jsonl_bytes(_codex_rows(thread_id))
            rollout_path.write_bytes(rollout_bytes)

            h1 = CodexHarness()
            h1.start(workdir=ws1, config={"harness": "codex"})
            sources = h1.checkpoint_sources("codex-sess")
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0].relative_path, rollout_rel)

            archive = root / "codex_v2.tar.gz"
            receipt = export_native_checkpoint(h1, session_id="codex-sess", destination=archive, max_bytes=1024 * 1024)
            self.assertEqual(receipt["schema_version"], SCHEMA_V2)
            self.assertEqual(receipt["engine"], "codex")
            self.assertEqual(receipt["native_session_id"], thread_id)
            verified = validate_native_checkpoint(archive, session_id="codex-sess", max_bytes=1024 * 1024, engine="codex")
            self.assertEqual(receipt, verified)

            ws2 = root / "ws2"
            ws2.mkdir()
            restored = restore_native_checkpoint(archive, harness="codex", workdir=ws2, session_id="codex-sess")
            self.assertTrue(restored["ok"])
            self.assertEqual(restored["thread_id"], thread_id)
            self.assertEqual((ws2 / ".codex" / rollout_rel).read_bytes(), rollout_bytes)

            with self.assertRaises(TraceEvidenceError):
                restore_native_checkpoint(archive, harness="codex", workdir=ws2, session_id="codex-sess")

            h2 = CodexHarness()
            h2.start(workdir=ws2, config={"harness": "codex", "native_session_restore": restored["binding"]})
            captured_argv: list[list[str]] = []

            def fake_invoke(argv, prompt, **kwargs):
                captured_argv.append(list(argv))
                return SimpleNamespace(returncode=0, stdout="resumed ok", stderr="")

            with mock.patch.object(h2, "invoke_with_prompt", side_effect=fake_invoke):
                turn = h2._run_engine("codex", "Continue from att-001", session_id="codex-sess", surface_files=())
            self.assertEqual(turn.status, "ok")
            self.assertEqual(len(captured_argv), 1)
            self.assertIn("resume", captured_argv[0])
            self.assertIn(thread_id, captured_argv[0])
            self.assertNotIn("--last", captured_argv[0])

    def test_claude_v2_pack_validate_restore_and_resume_session_pinning(self):
        with mock.patch.dict(os.environ, {"RSI_ACCEPTED_PROPRIETARY_HARNESSES": "claude-code"}), tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws1 = root / "ws1"
            ws1.mkdir()
            h1 = ClaudeCodeHarness()
            h1.start(workdir=ws1, config={"harness": "claude-code"})
            sess_uuid = h1._session_uuid("claude-sess")
            orig_proj = h1._encode_project_dir(ws1)
            transcript_path = ws1 / ".home" / ".claude" / "projects" / orig_proj / f"{sess_uuid}.jsonl"
            transcript_path.parent.mkdir(parents=True)
            transcript_bytes = _jsonl_bytes(_claude_rows(sess_uuid))
            transcript_path.write_bytes(transcript_bytes)

            archive = root / "claude_v2.tar.gz"
            receipt = export_native_checkpoint(h1, session_id="claude-sess", destination=archive, max_bytes=1024 * 1024)
            self.assertEqual(receipt["schema_version"], SCHEMA_V2)
            self.assertEqual(receipt["engine"], "claude-code")
            self.assertEqual(receipt["native_session_id"], sess_uuid)
            verified = validate_native_checkpoint(archive, session_id="claude-sess", max_bytes=1024 * 1024, engine="claude")
            self.assertEqual(receipt, verified)

            ws2 = root / "ws2_forked"
            ws2.mkdir()
            restored = restore_native_checkpoint(archive, harness="claude", workdir=ws2, session_id="claude-sess")
            self.assertTrue(restored["ok"])
            self.assertEqual(restored["session_uuid"], sess_uuid)
            expected_slug = ClaudeCodeHarness._encode_project_dir(ws2)
            expected_path = ws2 / ".home" / ".claude" / "projects" / expected_slug / f"{sess_uuid}.jsonl"
            self.assertTrue(expected_path.is_file())
            self.assertEqual(expected_path.read_bytes(), transcript_bytes)

            h2 = ClaudeCodeHarness()
            h2.start(workdir=ws2, config={"harness": "claude-code", "native_session_restore": restored["binding"]})
            captured_argv: list[list[str]] = []

            def fake_invoke(argv, prompt, **kwargs):
                captured_argv.append(list(argv))
                return SimpleNamespace(returncode=0, stdout=json.dumps({"result": "ok"}), stderr="")

            with mock.patch.object(h2, "invoke_with_prompt", side_effect=fake_invoke):
                turn = h2._run_engine("claude", "Continue from att-001", session_id="claude-sess", surface_files=())
            self.assertEqual(turn.status, "ok")
            self.assertIn("--resume", captured_argv[0])
            self.assertIn(sess_uuid, captured_argv[0])

    def test_v2_credential_scanning_default_strict_and_optional_redaction(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            secret_rows = _codex_rows()
            secret_rows.append(
                {
                    "type": "response_item",
                    "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "leaked sk-secret1234567890"}]},
                }
            )
            payload = _jsonl_bytes(secret_rows)
            with self.assertRaises(NativeCheckpointCredentialError) as ctx:
                pack_native_checkpoint_v2(
                    engine="codex",
                    session_id="s1",
                    files=[{"path": "sessions/rollout-1.jsonl", "data": payload, "format": "jsonl"}],
                    destination=root / "fail.tar.gz",
                    secrets=("my-known-secret",),
                )
            self.assertIn("sk_token", ctx.exception.pattern_families)
            self.assertNotIn("sk-secret1234567890", str(ctx.exception))
            self.assertFalse((root / "fail.tar.gz").exists())

            ok_archive = root / "redacted.tar.gz"
            receipt = pack_native_checkpoint_v2(
                engine="codex",
                session_id="s1",
                files=[{"path": "sessions/rollout-1.jsonl", "data": payload, "format": "jsonl"}],
                destination=ok_archive,
                redact_credentials=True,
            )
            self.assertTrue(receipt["metadata"]["redacted"])
            verified = validate_native_checkpoint(ok_archive, session_id="s1", max_bytes=1024 * 1024, engine="codex")
            self.assertTrue(verified["ok"])

    def test_truncate_dsh_at_attempt_k_dangling_calls_and_seq_integrity(self):
        rows = _dsh_rows("sess-dsh", include_att2=True, dangling_after_att1=True)
        raw_zstd = zstd_compress(_jsonl_bytes(rows))
        trunc_zstd, meta = truncate_session_after_attempt("dsh", raw_zstd, after_attempt="att-001", encoding="zstd_jsonl")
        self.assertEqual(meta["harness"], "dsh")
        self.assertEqual(meta["after_attempt"], "att-001")
        self.assertTrue(meta["synthesized_turn_end"])
        decoded = _decode(trunc_zstd, "zstd_jsonl", 1024 * 1024)
        out_rows = [json.loads(line) for line in decoded.split(b"\n") if line.strip()]
        self.assertEqual(out_rows[0]["type"], "session")
        self.assertEqual(out_rows[0]["version"], 3)
        self.assertEqual([r["seq"] for r in out_rows[1:]], list(range(len(out_rows) - 1)))
        self.assertEqual(out_rows[-1]["type"], "turn/end")
        serialized = decoded.decode("utf-8")
        self.assertIn("att-001", serialized)
        self.assertNotIn("att-002", serialized)
        self.assertNotIn("c-dangling", serialized)

    def test_truncate_codex_at_attempt_k_drops_dangling_and_post_k_attempts(self):
        rows = _codex_rows(dangling=True)
        trunc_bytes, meta = truncate_session_after_attempt("codex", _jsonl_bytes(rows), after_attempt="att-001")
        out_rows = [json.loads(line) for line in trunc_bytes.split(b"\n") if line.strip()]
        self.assertEqual(meta["dropped_dangling_calls"], ["fc-orphan"])
        serialized = trunc_bytes.decode("utf-8")
        self.assertIn("att-001", serialized)
        self.assertIn("fc-1b", serialized)
        self.assertNotIn("fc-orphan", serialized)
        self.assertNotIn("att-002", serialized)
        self.assertEqual(out_rows[0]["type"], "session_meta")

    def test_truncate_claude_at_attempt_k_repairs_uuid_parent_chain_and_drops_dangling(self):
        rows = _claude_rows(dangling=True)
        trunc_bytes, meta = truncate_session_after_attempt("claude", _jsonl_bytes(rows), after_attempt="att-001")
        out_rows = [json.loads(line) for line in trunc_bytes.split(b"\n") if line.strip()]
        self.assertEqual(meta["dropped_dangling_calls"], ["tu-dangling"])
        serialized = trunc_bytes.decode("utf-8")
        self.assertIn("att-001", serialized)
        self.assertNotIn("att-002", serialized)
        self.assertNotIn("tu-dangling", serialized)
        seen: set[str] = set()
        for row in out_rows:
            parent = row.get("parentUuid")
            if parent is not None:
                self.assertIn(parent, seen, f"broken parentUuid {parent} on {row.get('uuid')}")
            if row.get("uuid"):
                seen.add(row["uuid"])
        u2 = next(r for r in out_rows if r.get("uuid") == "u-2")
        self.assertEqual(u2["parentUuid"], "a-1")

        with self.assertRaises(ValueError):
            truncate_session_after_attempt("claude-code", _jsonl_bytes(rows), after_attempt="att-999")

    def test_record_load_list_attempt_checkpoint_symlink_containment_and_large_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "run"
            run_dir.mkdir()
            ws = root / "workspace"
            ws.mkdir()
            (ws / "src").mkdir()
            (ws / "src" / "solution.py").write_text("print('v1')\n", encoding="utf-8")
            (ws / "big_weights.bin").write_bytes(b"W" * 4096)

            outside_secret = root / "outside_secret.txt"
            outside_secret.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
            os.symlink(outside_secret, ws / "escape_link.txt")
            outside_dir = root / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "nested.txt").write_text("NESTED_SECRET", encoding="utf-8")
            os.symlink(outside_dir, ws / "escape_dir")

            broker_state = run_dir / "heval" / "broker_state.json"
            broker_state.parent.mkdir(parents=True)
            broker_state.write_text(json.dumps({"schema": "multivac_rsi.eval_broker_state.v2", "history": [{"attempt_id": "att-001"}]}), encoding="utf-8")
            ledger = run_dir / "ledger.jsonl"
            ledger.write_text('{"kind":"note","ref":"start"}\n{"kind":"eval","ref":"att-001"}\n', encoding="utf-8")

            sess_archive = root / "codex.tar.gz"
            pack_native_checkpoint_v2(
                engine="codex",
                session_id="s-1",
                files=[{"path": "sessions/rollout-1.jsonl", "data": _jsonl_bytes(_codex_rows()), "format": "jsonl"}],
                destination=sess_archive,
            )

            self.assertEqual(DEFAULT_LARGE_FILE_BYTES, 50 * 1024 * 1024)
            manifest_path = record_attempt_checkpoint(
                run_dir,
                "att-001",
                workspace_source=ws,
                session_archive=sess_archive,
                harness="codex",
                session_id="s-1",
                broker_state_path=broker_state,
                ledger_path=ledger,
                large_file_bytes=1024,
            )
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(manifest_path, run_dir / CHECKPOINTS_REL / "att-001" / "checkpoint.json")

            loaded = load_attempt_checkpoint(run_dir, "att-001")
            self.assertEqual(loaded["schema_version"], ATTEMPT_CHECKPOINT_SCHEMA)
            self.assertEqual(loaded["attempt_id"], "att-001")
            self.assertEqual(loaded["ledger_offset"]["line_count"], 2)
            self.assertEqual(loaded["workspace"]["file_count"], 1)
            self.assertEqual(len(loaded["workspace"]["large_file_references"]), 1)
            self.assertEqual(loaded["workspace"]["large_file_references"][0]["path"], "big_weights.bin")
            skipped_reasons = {item["path"]: item["reason"] for item in loaded["workspace"]["skipped_files"]}
            self.assertEqual(skipped_reasons["escape_link.txt"], "symlink_outside_workdir")
            self.assertEqual(skipped_reasons["escape_dir"], "symlink_outside_workdir")

            restored_ws = root / "restored_ws"
            res = restore_workspace_archive(Path(loaded["workspace_archive_path"]), restored_ws)
            self.assertEqual(res["restored_files"], 1)
            self.assertEqual((restored_ws / "src" / "solution.py").read_text(encoding="utf-8"), "print('v1')\n")
            self.assertFalse((restored_ws / "escape_link.txt").exists())
            self.assertFalse((restored_ws / "escape_dir").exists())
            self.assertFalse((restored_ws / "big_weights.bin").exists())

            listed = list_attempt_checkpoints(run_dir)
            self.assertEqual([item["attempt_id"] for item in listed], ["att-001"])

    def test_synthesize_legacy_from_session_evidence_snapshot_for_dsh_codex_claude_is_readonly(self):
        for engine, rows, rel_path in [
            ("dsh", _dsh_rows("legacy-dsh", include_att2=True, dangling_after_att1=True), "native/session.jsonl"),
            ("codex", _codex_rows(dangling=True), "native/rollout-1.jsonl"),
            ("claude-code", _claude_rows(dangling=True), "native/session.jsonl"),
        ]:
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                run_dir = root / "legacy_run"
                (run_dir / "heval" / "frozen_candidates" / "att-001").mkdir(parents=True)
                (run_dir / "heval" / "frozen_candidates" / "att-001" / "cand.py").write_text("x = 1\n", encoding="utf-8")
                (run_dir / "heval" / "frozen_candidates" / "att-002").mkdir(parents=True)
                (run_dir / "heval" / "frozen_candidates" / "att-002" / "cand.py").write_text("x = 2\n", encoding="utf-8")
                (run_dir / "heval" / "broker_state.json").write_text(
                    json.dumps(
                        {
                            "schema": "multivac_rsi.eval_broker_state.v2",
                            "history": [{"attempt_id": "att-001"}, {"attempt_id": "att-002"}],
                        }
                    ),
                    encoding="utf-8",
                )
                sid = "legacy-dsh" if engine == "dsh" else f"legacy-{engine}"
                _make_legacy_trace_archive(
                    run_dir / "agent_process" / "native_trace" / "session_evidence_snapshot.tar.gz",
                    engine=engine,
                    session_id=sid,
                    rel_path=rel_path,
                    payload=_jsonl_bytes(rows),
                )

                before = _dir_snapshot(run_dir)
                out_dir = root / "synth_out"
                bundle = synthesize_attempt_checkpoint_from_legacy(run_dir, after_attempt="att-001", output_dir=out_dir)
                after = _dir_snapshot(run_dir)
                self.assertEqual(before, after, "legacy synthesis must be strictly read-only on run_dir")

                self.assertTrue(bundle["synthesized"])
                self.assertEqual(bundle["after_attempt"], "att-001")
                self.assertEqual(bundle["harness"], engine)
                self.assertTrue(Path(bundle["frozen_candidate_path"]).is_dir())
                self.assertTrue(Path(bundle["archive_path"]).is_file())
                self.assertTrue(bundle["checkpoint_manifest"]["ok"])

                ws_restore = root / "ws_restore"
                ws_restore.mkdir()
                restored = restore_native_checkpoint(
                    Path(bundle["archive_path"]),
                    harness=engine,
                    workdir=ws_restore,
                    session_id=bundle["session_id"],
                )
                self.assertTrue(restored["ok"])
                self.assertEqual(restored["engine"], engine)

                latest = synthesize_attempt_checkpoint_from_legacy(run_dir)
                self.assertEqual(latest["after_attempt"], "att-002")

    def test_runner_bootstrap_resume_checkpoint_and_trace_retention_for_codex_and_claude(self):
        from multivac_rsi.agent_cpu import agent_cpu_argv
        from multivac_rsi.runner.main import _run_harness

        self.assertIn("--resume-checkpoint", agent_cpu_argv(prompt="p", harness="codex", resume_checkpoint="/w/.rsi/resume_checkpoint.tar.gz"))

        for engine, harness_cls, rows_fn in [
            ("codex", CodexHarness, _codex_rows),
            ("claude-code", ClaudeCodeHarness, _claude_rows),
        ]:
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                seed_archive = root / f"{engine}_seed.tar.gz"
                sid = f"sess-{engine}"
                rel = "sessions/2026/12/07/rollout-11111111-2222-3333-4444-555555555555.jsonl" if engine == "codex" else "projects/orig/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.jsonl"
                pack_native_checkpoint_v2(
                    engine=engine,
                    session_id=sid,
                    files=[{"path": rel, "data": _jsonl_bytes(rows_fn()), "format": "jsonl"}],
                    destination=seed_archive,
                )

                workdir = root / "worker"
                workdir.mkdir()
                seen_prompts: list[str] = []
                real_harness = harness_cls()

                def fake_run_turn(prompt, session_id=None):
                    seen_prompts.append(prompt)
                    return SimpleNamespace(status="ok", error=None, error_kind=None, messages=[])

                with mock.patch("multivac_rsi.runner.main.load_harness", return_value=real_harness), \
                     mock.patch.object(real_harness, "run_turn", side_effect=fake_run_turn), \
                     mock.patch.dict(os.environ, {"RSI_ACCEPTED_PROPRIETARY_HARNESSES": "claude-code"}, clear=False):
                    os.environ.pop("RSI_AGENT_RUNTIME_CONFIG", None)
                    os.environ.pop("RSI_AGENT_BASE_URL", None)
                    os.environ.pop("RSI_RESUME_CHECKPOINT", None)
                    args = SimpleNamespace(
                        harness=engine,
                        session_id=sid,
                        prompt=None,
                        resume_checkpoint=str(seed_archive),
                    )
                    rc = _run_harness(
                        args,
                        workdir,
                        evidence=AgentEvidenceSpec(native_trace="disabled", native_checkpoint="required", max_bytes=1024 * 1024),
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(len(seen_prompts), 1)
                self.assertIn("Session restored from attempt checkpoint", seen_prompts[0])
                self.assertTrue((workdir / ARCHIVE_REL).is_file())
                self.assertTrue((workdir / RECEIPT_REL).is_file())

                class LocalCompute:
                    def get(self, lease, path):
                        return Path(path)

                spec = AgentEvidenceSpec(native_trace="disabled", native_checkpoint="required", max_bytes=1024 * 1024, stream_interval_s=1)
                retained = retain_worker_native_checkpoint(
                    LocalCompute(),
                    "lease-1",
                    workdir=str(workdir),
                    destination=root / "host_ckpt",
                    engine=engine,
                    session_id=sid,
                    spec=spec,
                    resolver=lambda p: p,
                )
                self.assertTrue(retained["retained"])
                self.assertEqual(retained["schema_version"], SCHEMA_V2)

                export_native_checkpoint_snapshot(real_harness, session_id=sid, workdir=workdir, max_bytes=1024 * 1024)
                snap_dir = root / "host_snap"
                pulled = pull_native_checkpoint_snapshot(
                    LocalCompute(),
                    "lease-1",
                    workdir=str(workdir),
                    destination=snap_dir,
                    engine=engine,
                    session_id=sid,
                    spec=spec,
                    resolver=lambda p: p,
                )
                self.assertIsNotNone(pulled)
                accepted = accept_native_checkpoint_snapshot(snap_dir, session_id=sid, spec=spec, engine=engine)
                self.assertIsNotNone(accepted)
                self.assertTrue(accepted["retained"])


    def test_synthesize_legacy_from_native_checkpoint_snapshot_dsh_zstd(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "legacy_dsh"
            (run_dir / "heval" / "frozen_candidates" / "att-001").mkdir(parents=True)
            (run_dir / "heval" / "broker_state.json").write_text(
                json.dumps({"schema": "multivac_rsi.eval_broker_state.v2", "history": [{"attempt_id": "att-001"}, {"attempt_id": "att-002"}]}),
                encoding="utf-8",
            )
            ws_src = root / "src_ws"
            ws_src.mkdir()
            h = DshHarness()
            h.start(workdir=ws_src, config={"harness": "dsh"})
            prof = h._surface.paths.profile
            sess_file = prof / "sessions" / "2026-12-07" / "dsh-snap" / "session.v3.jsonl.zstd"
            sess_file.parent.mkdir(parents=True)
            sess_file.write_bytes(zstd_compress(_jsonl_bytes(_dsh_rows("dsh-snap", include_att2=True))))
            snap_archive = run_dir / "agent_process" / "native_checkpoint" / "native_checkpoint_snapshot.tar.gz"
            export_native_checkpoint(h, session_id="dsh-snap", destination=snap_archive, max_bytes=1024 * 1024)

            before = _dir_snapshot(run_dir)
            bundle = synthesize_attempt_checkpoint_from_legacy(run_dir, after_attempt="att-001", output_dir=root / "out")
            self.assertEqual(before, _dir_snapshot(run_dir))
            self.assertEqual(bundle["source_kind"], "native_checkpoint_snapshot")
            self.assertEqual(bundle["harness"], "dsh")
            self.assertTrue(bundle["checkpoint_manifest"]["ok"])
            self.assertGreaterEqual(bundle["checkpoint_manifest"]["minimum_seq"], 1)

    def test_claude_v2_rejects_cyclic_parent_uuid_and_restore_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cyclic = [
                {"type": "user", "uuid": "u1", "parentUuid": "u2", "sessionId": "s-cyc", "message": {"role": "user", "content": "a"}},
                {"type": "assistant", "uuid": "u2", "parentUuid": "u1", "sessionId": "s-cyc", "message": {"role": "assistant", "content": [{"type": "text", "text": "b"}]}},
            ]
            with self.assertRaises(TraceEvidenceError):
                pack_native_checkpoint_v2(
                    engine="claude-code",
                    session_id="s-cyc",
                    files=[{"path": "projects/p/s-cyc.jsonl", "data": _jsonl_bytes(cyclic), "format": "jsonl"}],
                    destination=root / "cyc.tar.gz",
                )

            good = root / "good_codex.tar.gz"
            pack_native_checkpoint_v2(
                engine="codex",
                session_id="s-ok",
                files=[{"path": "sessions/2026/rollout-1.jsonl", "data": _jsonl_bytes(_codex_rows()), "format": "jsonl"}],
                destination=good,
            )
            ws = root / "ws"
            ws.mkdir()
            outside = root / "outside"
            outside.mkdir()
            os.symlink(outside, ws / ".codex")
            with self.assertRaises(TraceEvidenceError):
                restore_native_checkpoint(good, harness="codex", workdir=ws, session_id="s-ok")

    def test_agent_cpu_session_replacement_patch_carries_resume_checkpoint(self):
        from multivac_rsi.agent_cpu import _apply_session_replacement_patch

        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage"
            (stage / ".rsi").mkdir(parents=True)
            opts = {"timeout_s": 600, "env": {"RSI_AGENT_RUNTIME_CONFIG": "{}"}, "stage_dir": stage}
            _apply_session_replacement_patch(
                opts,
                {"resume_checkpoint": "/workspace/.rsi/resume_checkpoint.tar.gz", "opening_sent": True},
            )
            runtime = json.loads(opts["env"]["RSI_AGENT_RUNTIME_CONFIG"])
            self.assertEqual(runtime["resume_checkpoint"], "/workspace/.rsi/resume_checkpoint.tar.gz")
            start_doc = json.loads((stage / ".rsi" / "start.json").read_text(encoding="utf-8"))
            self.assertEqual(start_doc["resume_checkpoint"], "/workspace/.rsi/resume_checkpoint.tar.gz")

if __name__ == "__main__":
    unittest.main()
