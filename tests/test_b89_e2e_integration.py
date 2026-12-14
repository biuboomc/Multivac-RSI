"""Batch 89 Phase 1 cross-stream E2E integration tests.

Verifies WS1 (attempt_checkpoint + multi-engine native_checkpoint v1/v2),
WS2 (budget + eval_broker + run_fork + run_config CLI), and
WS3 (child_runs + loop_operations/layer + run_facts + runs_web) working together.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from multivac_rsi import attempt_checkpoint, run_config, run_facts, runs_web
from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.budget import Ledger, LedgerEntry, LedgerKind
from multivac_rsi.child_runs import (
    ChildRunService,
    find_unfinished_child,
    fork_layer_chain,
    locate_attempt_in_tree,
)
from multivac_rsi.compute.lease import Requester
from multivac_rsi.config_snapshot import freeze_json
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.evaluation_backend import STATE_VERSION, evaluation_state_digest
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import payload_digest
from multivac_rsi.run_authority import RunAuthority
from multivac_rsi.run_fork import (
    FORK_LINEAGE_REL,
    create_forked_run,
    prepare_in_place_resume,
    stage_upper_layer_resume_checkpoint,
)
from multivac_rsi.run_takeover import (
    OWNER_FILE,
    SCHEMA as OWNER_SCHEMA,
    machine_id,
    pid_namespace,
)
from multivac_rsi.runner.native_checkpoint import (
    DEFAULT_MAX_BYTES,
    canonical_engine_name,
    restore_native_checkpoint,
    validate_native_checkpoint,
)
from multivac_rsi.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)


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
            snap[str(fpath.relative_to(root))] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return snap


def _manifest_session_id(tar_path: Path) -> str:
    with tarfile.open(tar_path, "r:gz") as tf:
        mf = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
    return str(mf["session_id"])


def _write_session_evidence_snapshot(
    run_dir: Path,
    *,
    harness: str,
    session_id: str,
    attempts: list[tuple[str, float]] | None = None,
) -> Path:
    trace_dir = run_dir / "agent_process" / "native_trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    snap_path = trace_dir / "session_evidence_snapshot.tar.gz"
    attempts = attempts or []
    eng = canonical_engine_name(harness)

    if eng == "dsh":
        rows = [
            {"type": "session", "version": 3, "id": session_id, "cwd": "/workspace"},
            {"seq": 0, "type": "user/message", "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "Begin session"}]}},
        ]
        seq = 1
        if not attempts:
            rows.append({"seq": seq, "type": "turn/end", "data": {}})
        for aid, score in attempts:
            rows.append({"seq": seq, "type": "tool/call", "data": {"id": f"call-{aid}", "name": "submit_attempt", "arguments": {"attempt_id": aid}}})
            seq += 1
            rows.append({"seq": seq, "type": "tool/result", "data": {"call_id": f"call-{aid}", "output": json.dumps({"attempt_id": aid, "status": "completed", "score": score})}})
            seq += 1
            rows.append({"seq": seq, "type": "turn/end", "data": {}})
            seq += 1
        rel_sess = f"sessions/{session_id}/session.v3.jsonl"
    elif eng == "claude-code":
        rows = []
        prev_uuid = None
        if not attempts:
            rows.append({
                "type": "assistant",
                "uuid": "u-layer-0",
                "parentUuid": None,
                "sessionId": session_id,
                "cwd": "/workspace",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Supervising lower layer."}]},
            })
        for idx, (aid, score) in enumerate(attempts):
            u1, u2 = f"u-{idx}-a", f"u-{idx}-r"
            rows.append({
                "type": "assistant",
                "uuid": u1,
                "parentUuid": prev_uuid,
                "sessionId": session_id,
                "cwd": "/workspace",
                "message": {"role": "assistant", "content": [{"type": "tool_use", "id": f"tu-{aid}", "name": "submit_attempt", "input": {"attempt_id": aid}}]},
            })
            rows.append({
                "type": "user",
                "uuid": u2,
                "parentUuid": u1,
                "sessionId": session_id,
                "cwd": "/workspace",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"tu-{aid}", "content": json.dumps({"attempt_id": aid, "status": "completed", "score": score})}]},
            })
            prev_uuid = u2
        rel_sess = f"projects/-workspace/{session_id}.jsonl"
    else:  # codex
        rows = [
            {"type": "session_meta", "payload": {"id": session_id, "cwd": "/workspace"}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "Begin session"}},
        ]
        if not attempts:
            rows.append({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Supervising lower layer."}]}})
        for aid, score in attempts:
            rows.append({"type": "response_item", "payload": {"type": "function_call", "call_id": f"fc-{aid}", "name": "submit_attempt", "arguments": json.dumps({"attempt_id": aid})}})
            rows.append({"type": "response_item", "payload": {"type": "function_call_output", "call_id": f"fc-{aid}", "output": json.dumps({"attempt_id": aid, "status": "completed", "score": score})}})
        rel_sess = f"sessions/2026/12/07/rollout-2026-12-07-{session_id}.jsonl"

    manifest = {
        "schema_version": "multivac_rsi.native_trace_evidence.v1",
        "engine": eng,
        "session_id": session_id,
        "files": [{"path": rel_sess, "encoding": "jsonl"}],
    }
    sess_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    mf_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    with tarfile.open(snap_path, "w:gz") as tf:
        for arcname, payload in (("manifest.json", mf_bytes), (rel_sess, sess_bytes)):
            ti = tarfile.TarInfo(arcname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    return snap_path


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


def _build_layer_run(
    run_dir: Path,
    *,
    run_id: str,
    harness: str,
    session_id: str,
    attempts: list[tuple[str, float, float]] | None = None,
    started_at: float = 1000.0,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    attempts = attempts or []
    task = TaskSpec(
        task_id="e2e-task",
        run_id=run_id,
        goal="e2e integration test",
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
        "agent": {"transport": "local_process", "harness": harness, "session_id": session_id},
        "plugins": {"compute": [], "adapters": []},
        "task_setup": {
            "plugin": "configured",
            "options": {"overrides": {"budget": {"wall_s": 3600.0}, "iteration_stop": {"mode": "attempts", "max_attempts": 10}}},
        },
    }
    (run_dir / "control" / "run_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Dead owner record
    last_ts = attempts[-1][2] if attempts else started_at + 10.0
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

    # .rsi context
    for rel in (Path("workspace") / ".rsi", Path("agent_stage") / ".rsi"):
        d = run_dir / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "run_intent.json").write_text('{"intent": "optimize"}\n', encoding="utf-8")
        (d / "inventory.json").write_text('{"files": []}\n', encoding="utf-8")
        (d / "opening_brief.md").write_text("# Opening Brief\n", encoding="utf-8")

    # Ledger
    ledger = Ledger(run_dir / "ledger.jsonl")
    ledger.append(LedgerEntry(ts=started_at, kind=LedgerKind.NOTE, ref="budget.start", charged=False, data={"started_at_wall": started_at}))
    for aid, _score, ts in attempts:
        ledger.append(LedgerEntry(ts=ts, kind=LedgerKind.LLM, ref=f"turn-{aid}", tokens=50, charged=True, data={"charge_id": f"chg-{aid}"}))

    # Trajectory journal
    traj_rows = []
    if attempts:
        ref_aid = "ref-00000000000000000000000000000001"
        traj_rows.append({"ts": started_at + 5.0, "event": "reference_completed", "ok": True, "reference_id": "baseline", "attempt_id": ref_aid, "metrics": {"score": 0.40}})
        for aid, score, ts in attempts:
            traj_rows.append({"ts": ts, "event": "submit", "ok": True, "attempt_id": aid, "aggregate": score, "scores": {"score": score}})
    else:
        traj_rows.append({"ts": started_at + 1.0, "event": "layer_started", "ok": True})
    (run_dir / "monitor_trajectory.jsonl").write_text(
        "\n".join(json.dumps(r) for r in traj_rows) + "\n", encoding="utf-8"
    )

    # Broker state (only populated with attempts on leaf layer)
    heval = run_dir / "heval"
    frozen_root = heval / "frozen_candidates"
    eval_runs = heval / "evaluation_runs"
    claims = heval / "attempt_claims"
    frozen_root.mkdir(parents=True, exist_ok=True)
    eval_runs.mkdir(parents=True, exist_ok=True)
    claims.mkdir(parents=True, exist_ok=True)

    history = []
    scores = {}
    references = {}
    ref_evals = {}
    if attempts:
        ref_file = frozen_root / "ref-baseline.txt"
        ref_file.write_text("baseline-v0\n", encoding="utf-8")
        ref_digest = payload_digest(kind="answers", answers={}, path=ref_file)
        ref_aid = "ref-00000000000000000000000000000001"
        _write_backend_state(eval_runs / ref_aid, attempt_id=ref_aid, candidate_sha256=ref_digest, score=0.40, ended_at=started_at + 5.0)
        references["baseline"] = {"path": str(ref_file), "candidate_sha256": ref_digest, "attempt_id": ref_aid}
        ref_evals[ref_aid] = {
            "reference_id": "baseline",
            "candidate_sha256": ref_digest,
            "handle": {"id": f"handle-{ref_aid}", "backend": "stub-backend", "run_dir": str(eval_runs / ref_aid)},
        }
        (heval / "baseline_receipt.json").write_text(json.dumps({"metrics": {"score": 0.40}}) + "\n", encoding="utf-8")
        for aid, score, ts in attempts:
            ans = {"q1": f"ans-{aid}"}
            fdir = frozen_root / aid
            fdir.mkdir(parents=True, exist_ok=True)
            (fdir / "solution.py").write_text(f"# attempt {aid}\nSCORE = {score}\n", encoding="utf-8")
            digest = payload_digest(kind="answers", answers=ans, path=fdir)
            history.append({
                "attempt_id": aid,
                "kind": "answers",
                "payload_sha256": digest,
                "saw_last_result": True,
                "rationale": f"try {aid}",
                "changed_surface": "solution.py",
                "answers": ans,
                "candidate_ref": {"frozen_path": str(fdir)},
                "payload_path": "solution.py",
            })
            scores[aid] = score
            _write_backend_state(eval_runs / aid, attempt_id=aid, candidate_sha256=digest, score=score, ended_at=ts)
            (claims / aid).mkdir(parents=True, exist_ok=True)

    broker_state = {
        "schema": "multivac_rsi.eval_broker_state.v2",
        "started_at_wall": started_at,
        "saw_last_result": bool(history),
        "history": history,
        "last_result": ({"attempt_id": attempts[-1][0], "aggregate": attempts[-1][1]} if attempts else None),
        "scores": scores,
        "selected_attempt_id": None,
        "target_attempt_id": None,
        "references": references,
        "reference_evaluations": ref_evals,
        "candidate_evaluations": {},
        "submission_outcomes": {},
        "reference_failures": {},
        "research_stopped": None,
        "retired_reference_attempts": [],
    }
    (heval / "broker_state.json").write_text(json.dumps(broker_state, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    _write_session_evidence_snapshot(
        run_dir,
        harness=harness,
        session_id=session_id,
        attempts=[(aid, sc) for aid, sc, _ts in attempts],
    )


class _FakeFeeds:
    def feed(self, _run):
        return SimpleNamespace(last_place=lambda: None, last=lambda: None, tail=lambda n=1: [])


class _LiveHookAdapter:
    name = "live-hook-adapter"

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)

    def score(self, candidate, target, *, run_dir):
        digest = payload_digest(kind="answers", answers={}, path=Path(candidate))
        return EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint="live-hook@v1",
            model_fingerprint=digest,
            metrics={"score": 0.88},
            metadata={},
        )

    def project_feedback(self, receipt, *, policy):
        return {"metrics": dict(receipt.metrics)}


class TestB89EndToEndIntegration(unittest.TestCase):
    def test_1layer_fork_validates_restores_and_renders_ui_badge_for_all_3_engines(self):
        for harness, session_id in (
            ("dsh", "dsh-e2e-1"),
            ("codex", "01a24839-6058-7e53-ab8a-9a716bbce406"),
            ("claude-code", "e95b321b-37ac-584c-bbe3-2ec189b64119"),
        ):
            with self.subTest(harness=harness), tempfile.TemporaryDirectory() as td:
                src = Path(td) / f"src_{harness}"
                dst = Path(td) / f"dst_{harness}"
                _build_layer_run(
                    src,
                    run_id=f"parent-{harness}",
                    harness=harness,
                    session_id=session_id,
                    attempts=[("att-1", 0.55, 1100.0), ("att-2", 0.72, 1200.0), ("att-3", 0.90, 1300.0)],
                )
                src_snap = _snapshot_tree(src)

                res = create_forked_run(src, after_attempt="att-2", target_run_dir=dst, now_wall=5000.0)
                self.assertEqual(_snapshot_tree(src), src_snap)
                self.assertEqual(res["kept_attempts"], ["att-1", "att-2"])
                self.assertEqual(res["dropped_attempts"], ["att-3"])

                # Validated checkpoint materialized into agent_stage/.rsi/resume_checkpoint.tar.gz (0o600)
                rc = dst / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
                self.assertTrue(rc.is_file() and not rc.is_symlink())
                self.assertEqual(rc.stat().st_mode & 0o777, 0o600)

                eng = canonical_engine_name(harness)
                sid = _manifest_session_id(rc)
                verified = validate_native_checkpoint(rc, session_id=sid, max_bytes=DEFAULT_MAX_BYTES, engine=eng)
                self.assertEqual(verified["engine"], eng)

                # Restore checkpoint into fresh workdir & verify att-2 present, att-3 truncated away!
                restore_home = Path(td) / f"restore_{harness}"
                restore_work = restore_home / "workspace"
                restore_work.mkdir(parents=True, exist_ok=True)
                env = {
                    "HOME": str(restore_home),
                    "CODEX_HOME": str(restore_home / ".codex"),
                    "CLAUDE_CONFIG_DIR": str(restore_home / ".claude"),
                    "DSH_HOME": str(restore_home / ".dsh"),
                }
                restored = restore_native_checkpoint(
                    rc, harness=eng, workdir=restore_work, session_id=sid, env=env
                )
                self.assertTrue(restored.get("restored", True))

                # Workspace staged att-2 solution.py without clobbering .rsi/
                self.assertIn("attempt att-2", (dst / "workspace" / "solution.py").read_text(encoding="utf-8"))
                self.assertTrue((dst / "workspace" / ".rsi" / "opening_brief.md").is_file())

                # Runs UI lineage badge & chart points (1 ref + 2 cands, att-3 absent)
                ch = run_facts.chart(dst)
                self.assertEqual(ch["fork_lineage"]["forked_after_attempt"], "att-2")
                cand_pts = [p for p in ch["points"] if p.get("kind") != "reference"]
                self.assertEqual([p["attempt_id"] for p in cand_pts], ["att-1", "att-2"])
                card_doc = runs_web.card(run_facts.read_facts(dst), _FakeFeeds())
                self.assertEqual(card_doc["fork_lineage"]["parent_run_id"], f"parent-{harness}")
                self.assertEqual(card_doc["fork_lineage"]["forked_after_attempt"], "att-2")
                self.assertNotIn("parent_run_dir", card_doc["fork_lineage"])

    def test_3layer_fork_check_only_and_live_stages_all_3_layers_and_ui_badge(self):
        with tempfile.TemporaryDirectory() as td:
            src_l2 = Path(td) / "stack_src"
            src_l1 = src_l2 / "children" / "l001-mid" / "run"
            src_l0 = src_l1 / "children" / "l001-leaf" / "run"
            dst_l2 = Path(td) / "stack_fork"

            _build_layer_run(src_l2, run_id="stack-l2", harness="codex", session_id="01a24852-186b-7232-adb9-e09e289cb63e")
            _build_layer_run(src_l1, run_id="stack-l1", harness="codex", session_id="01a24847-63c6-7201-a497-6947c8b54d35")
            _build_layer_run(
                src_l0,
                run_id="stack-l0",
                harness="codex",
                session_id="01a24839-6058-7e53-ab8a-9a716bbce406",
                attempts=[("att-1", 0.50, 1100.0), ("att-2", 0.78, 1200.0), ("att-3", 0.92, 1300.0)],
            )
            src_snap = _snapshot_tree(src_l2)

            # 1. CLI --fork-from --check-only detects 3-layer chain without creating dst or touching src
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = run_config.main([
                    "--fork-from", str(src_l2),
                    "--after-attempt", "att-2",
                    "--into", str(dst_l2),
                    "--check-only",
                ])
            self.assertEqual(code, 0)
            dry_report = json.loads(buf.getvalue())
            self.assertTrue(dry_report["ok"])
            self.assertTrue(dry_report["multi_layer"])
            self.assertEqual(dry_report["depth"], 3)
            self.assertFalse(dst_l2.exists())
            self.assertEqual(_snapshot_tree(src_l2), src_snap)

            # 2. Live 3-layer fork_layer_chain + stage_upper_layer_resume_checkpoint
            chain = locate_attempt_in_tree(src_l2, "att-2")
            self.assertEqual(len(chain), 3)
            res = fork_layer_chain(
                src_l2,
                after_attempt="att-2",
                target_root=dst_l2,
                fork_leaf_fn=lambda s, *, after_attempt, target_run_dir, now_wall=None: create_forked_run(
                    s, after_attempt=after_attempt, target_run_dir=target_run_dir, now_wall=now_wall
                ),
            )
            for s_layer, d_layer in zip(res["source_chain"][:-1], res["target_chain"][:-1]):
                up = stage_upper_layer_resume_checkpoint(s_layer, d_layer)
                self.assertTrue(up["staged"])

            # Source byte-for-byte untouched
            self.assertEqual(_snapshot_tree(src_l2), src_snap)

            # Every layer (L2, L1, L0) has a valid & restorable .rsi/resume_checkpoint.tar.gz
            for idx, d_layer_str in enumerate(res["target_chain"]):
                d_layer = Path(d_layer_str)
                rc = d_layer / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
                self.assertTrue(rc.is_file() and (rc.stat().st_mode & 0o777) == 0o600)
                sid = _manifest_session_id(rc)
                v = validate_native_checkpoint(rc, session_id=sid, max_bytes=DEFAULT_MAX_BYTES, engine="codex")
                self.assertEqual(v["engine"], "codex")
                rhome = Path(td) / f"restore_l{idx}"
                rwork = rhome / "workspace"
                rwork.mkdir(parents=True, exist_ok=True)
                restore_native_checkpoint(
                    rc, harness="codex", workdir=rwork, session_id=sid,
                    env={"HOME": str(rhome), "CODEX_HOME": str(rhome / ".codex")},
                )

            # Runs UI lineage badge + chart series on forked root
            ch = run_facts.chart(dst_l2)
            self.assertEqual(ch["fork_lineage"]["forked_after_attempt"], "att-2")
            cand_pts = [p for p in ch["points"] if p.get("kind") != "reference"]
            self.assertEqual([p["attempt_id"] for p in cand_pts], ["att-1", "att-2"])
            card_doc = runs_web.card(run_facts.read_facts(dst_l2), _FakeFeeds())
            self.assertEqual(card_doc["fork_lineage"]["forked_after_attempt"], "att-2")
            self.assertNotIn("parent_run_dir", card_doc["fork_lineage"])

    def test_eval_broker_live_attempt_checkpoint_hook_roundtrips_into_fork(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "live_broker_run"
            dst = Path(td) / "forked_from_ckpt"
            (src / "control").mkdir(parents=True, exist_ok=True)
            (src / "control" / "run_config.json").write_text(
                json.dumps({
                    "schema_version": "multivac_rsi.run_config.v1",
                    "package": str(src / "pkg"),
                    "run_dir": str(src),
                    "compute": {"backend": "local", "options": {}},
                    "agent": {"transport": "local_process", "harness": "codex", "session_id": "sess-live-1"},
                    "plugins": {"compute": [], "adapters": []},
                }) + "\n",
                encoding="utf-8",
            )
            ws = src / "workspace"
            (ws / ".rsi").mkdir(parents=True, exist_ok=True)
            (ws / ".rsi" / "opening_brief.md").write_text("# Brief\n", encoding="utf-8")
            (src / "ledger.jsonl").write_text(
                LedgerEntry(ts=1000.0, kind=LedgerKind.NOTE, ref="budget.start", charged=False, data={"started_at_wall": 1000.0}).to_json() + "\n",
                encoding="utf-8",
            )

            broker = EvalBroker.open(
                None,
                workroot=ws,
                run_dir=src / "heval",
                requester=Requester.HOST,
                evaluation_adapter=_LiveHookAdapter(),
                evaluation_target={"candidate_kind": "answers", "metrics": [{"id": "score", "direction": "maximize"}]},
                iteration_stop=IterationStop(mode="attempts", max_attempts=5),
            )

            # Submit att-1 with version 1 of solution.py
            (ws / "solution.py").write_text("VERSION = 1\n", encoding="utf-8")
            broker.submit_attempt({"attempt_id": "att-1", "kind": "answers", "path": "solution.py"})

            # Submit att-2 with version 2 of solution.py
            (ws / "solution.py").write_text("VERSION = 2\n", encoding="utf-8")
            broker.submit_attempt({"attempt_id": "att-2", "kind": "answers", "path": "solution.py"})

            # Real attempt_checkpoint.record_attempt_checkpoint persisted both checkpoints!
            ckpt1 = attempt_checkpoint.load_attempt_checkpoint(src, "att-1")
            ckpt2 = attempt_checkpoint.load_attempt_checkpoint(src, "att-2")
            self.assertEqual(ckpt1["attempt_id"], "att-1")
            self.assertEqual(ckpt2["attempt_id"], "att-2")
            self.assertTrue(Path(ckpt1["workspace_archive_path"]).is_file())

            # Fork after att-1 restores VERSION = 1 from recorded workspace.tar.gz without clobbering .rsi/
            res = create_forked_run(src, after_attempt="att-1", target_run_dir=dst, now_wall=2000.0)
            self.assertEqual(res["kept_attempts"], ["att-1"])
            self.assertEqual(res["dropped_attempts"], ["att-2"])
            self.assertEqual((dst / "workspace" / "solution.py").read_text(encoding="utf-8"), "VERSION = 1\n")
            self.assertTrue((dst / "workspace" / ".rsi" / "opening_brief.md").is_file())

    def test_multilayer_in_place_resume_stages_checkpoint_and_propagates_options(self):
        with tempfile.TemporaryDirectory() as td:
            l1 = Path(td) / "stack_l1"
            l0 = l1 / "children" / "l001-base" / "run"
            _build_layer_run(l1, run_id="resume-l1", harness="codex", session_id="01a24847-63c6-7201-a497-6947c8b54d35")
            _build_layer_run(
                l0,
                run_id="resume-l0",
                harness="codex",
                session_id="01a24839-6058-7e53-ab8a-9a716bbce406",
                attempts=[("att-1", 0.65, 1100.0)],
            )

            # 1. prepare_in_place_resume on L1 stages L1's native checkpoint and records resume_history
            plan = prepare_in_place_resume(
                l1,
                extend_wall_hours=4.0,
                extend_attempts=6,
                now_wall=5000.0,
                resume_episode_id="ep-l1-1",
            )
            rc_l1 = l1 / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz"
            self.assertTrue(rc_l1.is_file() and (rc_l1.stat().st_mode & 0o777) == 0o600)
            v = validate_native_checkpoint(
                rc_l1, session_id=_manifest_session_id(rc_l1), max_bytes=DEFAULT_MAX_BYTES, engine="codex"
            )
            self.assertEqual(v["engine"], "codex")
            self.assertEqual(plan["staged_checkpoint"]["staged_resume_checkpoint"], str(rc_l1))

            # Runs UI card shows resumed count
            card_doc = runs_web.card(run_facts.read_facts(l1), _FakeFeeds())
            self.assertEqual(card_doc["resume_count"], 1)

            # 2. find_unfinished_child locates l001-base and LayerCoordinator propagates host.resume_options
            found = find_unfinished_child(l1)
            self.assertIsNotNone(found)
            self.assertEqual(found["child_id"], "l001-base")

            from multivac_rsi.loop_operations.layer import LayerCoordinator

            calls = []
            fake_service = SimpleNamespace(
                resume_child=lambda cid, *, force_takeover=False, extend_wall_hours=None, extend_attempts=None: (
                    calls.append((cid, force_takeover, extend_wall_hours, extend_attempts))
                    or {"child_id": cid, "resumed": True}
                )
            )
            fake_journal = SimpleNamespace(append=lambda *a, **kw: None)
            fake_host = SimpleNamespace(
                run_dir=l1,
                trajectory_journal=lambda: fake_journal,
                resume_options={"force_takeover": True, "extend_wall_hours": 4.0, "extend_attempts": 6},
            )
            coord = object.__new__(LayerCoordinator)
            coord.host = fake_host
            coord.service = fake_service
            coord.link = None
            coord.index = 1
            coord.level = 1
            coord.lower_id = None
            coord.lower_resumed = False
            coord._claimed = False
            coord.resume_force_takeover = fake_host.resume_options["force_takeover"]
            coord.resume_extend_wall_hours = fake_host.resume_options["extend_wall_hours"]
            coord.resume_extend_attempts = fake_host.resume_options["extend_attempts"]

            cid = coord.spawn_lower()
            self.assertEqual(cid, "l001-base")
            self.assertTrue(coord.lower_resumed)
            self.assertEqual(calls, [("l001-base", True, 4.0, 6)])



    def test_force_takeover_in_run_from_config_and_run_owned_chain_no_nameerror(self):
        import errno as _errno
        from multivac_rsi.run_takeover import OwnershipRefused, boot_id, process_start_ticks

        # 1. Verify _run_owned_chain does not hit NameError on undefined force_takeover
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "chain_run"
            rdir.mkdir()
            fake_cfg = SimpleNamespace(run_dir=rdir, ownership={})
            with (
                mock.patch("multivac_rsi.run_config._initial_run_dir_available", return_value=True),
                mock.patch("multivac_rsi.run_config._ownership_limits", return_value=None),
                mock.patch("multivac_rsi.run_takeover.claim_ownership") as m_claim,
                mock.patch("multivac_rsi.run_takeover.start_heartbeat", return_value=SimpleNamespace(stop=lambda: None)),
                mock.patch("multivac_rsi.run_takeover.release_ownership"),
                mock.patch("multivac_rsi.run_config._run_generations", return_value={"ok": True}),
            ):
                out = run_config._run_owned_chain(fake_cfg)
                self.assertEqual(out, {"ok": True})
                m_claim.assert_called_once_with(rdir, limits=None)

        # 2. Verify _run_from_config_in_scope(..., force_takeover=True) passes force=True to claim_ownership
        #    against a stale-heartbeat live-PID ownership record (process_alive_but_unbeaten).
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "stale_live_pid"
            (rdir / "control").mkdir(parents=True, exist_ok=True)
            stale_owner = {
                "schema_version": OWNER_SCHEMA,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "boot_id": boot_id(),
                "pid_namespace": pid_namespace(),
                "machine_id": machine_id(),
                "pid_start_ticks": process_start_ticks(),
                "started_at_wall": 1000.0,
                "heartbeat_at_wall": 1000.0,
                "heartbeat_interval_s": 30.0,
                "heartbeat_expiry_intervals": 3,
            }
            (rdir / OWNER_FILE).write_text(json.dumps(stale_owner) + "\n", encoding="utf-8")

            fake_cfg = mock.MagicMock()
            fake_cfg.run_dir = rdir
            fake_cfg.driver_service = None
            fake_cfg.ownership = {}
            fake_cfg.check.return_value = SimpleNamespace(task_spec=SimpleNamespace(task_id="t"))
            fake_cfg.loop_structure.return_value = SimpleNamespace(is_agent_driven=True)
            fake_cfg.loop_hosts_agent_positions.return_value = False
            fake_cfg._launch_factories.return_value = {}
            fake_cfg.adapter_plugins = ()
            fake_cfg.compute_plugins = ()
            fake_cfg.task_setup = None
            fake_cfg.nodes = {}
            fake_cfg.fork = None
            fake_cfg.invocation_levels = ()
            fake_cfg.observation_preflight.return_value = (SimpleNamespace(declared=False), {})
            fake_cfg.backend = "local"
            fake_cfg.backend_options = {}

            class _StopAfterClaim(Exception):
                pass

            with (
                mock.patch("multivac_rsi.run_config._declare_run_secrets"),
                mock.patch("multivac_rsi.run_config._selected_entries", return_value=()),
                mock.patch("multivac_rsi.run_config._resolve_runtime_entries", return_value=()),
                mock.patch("multivac_rsi.task_setup.validate_research_bindings"),
                mock.patch("multivac_rsi.run_takeover.now_wall", return_value=5000.0),
            ):
                # Without force_takeover -> OwnershipRefused (process_alive_but_unbeaten)
                with self.assertRaises(OwnershipRefused):
                    run_config._run_from_config_in_scope(
                        fake_cfg, force_takeover=False, resume_plan={"mode": "in_place_resume"}
                    )
                # With force_takeover=True -> claim_ownership succeeds and reaches start_heartbeat!
                with mock.patch("multivac_rsi.run_takeover.start_heartbeat", side_effect=_StopAfterClaim):
                    with self.assertRaises(_StopAfterClaim):
                        run_config._run_from_config_in_scope(
                            fake_cfg, force_takeover=True, resume_plan={"mode": "in_place_resume"}
                        )

    def test_compute_worker_configured_task_setup_resume_and_fork_with_control_task(self):
        from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_cfg_run"
            dst = Path(td) / "dst_cfg_fork"
            _build_layer_run(
                src,
                run_id="cfg-parent",
                harness="codex",
                session_id="01a24839-6058-7e53-ab8a-9a716bbce406",
                attempts=[("att-1", 0.50, 1100.0), ("att-2", 0.80, 1200.0)],
            )
            # Populate retained control/task, control/objects, and agent_stage/.rsi/submission_workspace.json
            (src / "control" / "task").mkdir(parents=True, exist_ok=True)
            (src / "control" / "task" / "protocol.json").write_text('{"secret_eval": true}\n', encoding="utf-8")
            (src / "control" / "objects").mkdir(parents=True, exist_ok=True)
            (src / "control" / "objects" / "ledger.json").write_text('{"objects": []}\n', encoding="utf-8")
            (src / "agent_stage" / ".rsi" / "submission_workspace.json").write_text(
                json.dumps({"workspace": "/workspace", "path_mode": "workspace_relative"}) + "\n",
                encoding="utf-8",
            )

            create_forked_run(src, after_attempt="att-1", target_run_dir=dst, now_wall=5000.0)
            self.assertTrue((dst / "control" / "task" / "protocol.json").is_file())
            self.assertTrue((dst / "control" / "objects" / "ledger.json").is_file())
            self.assertTrue((dst / "agent_stage" / ".rsi" / "submission_workspace.json").is_file())

            # Verify ConfiguredTaskSetup.restore_agent & bind_worker_for_resume on forked run
            seed_src = Path(td) / "seed_src"
            seed_src.mkdir()
            (seed_src / "solution.py").write_text("# pristine seed\n", encoding="utf-8")
            (seed_src / "README.md").write_text("# seed readme\n", encoding="utf-8")

            setup = object.__new__(ConfiguredTaskSetup)
            setup.plugin = SimpleNamespace(supports_resume=True, restore=None)
            setup.context = SimpleNamespace()
            setup.actions_config = None
            setup.staging_prefix = ""
            setup.workspace = None
            setup.workspace_config = {"seed": [{"from": str(seed_src / "solution.py"), "to": "solution.py"}, {"from": str(seed_src / "README.md"), "to": "README.md"}]}
            setup.writable = []
            setup.training = {}
            setup._resolve = lambda p: Path(p)

            bound_calls = []
            setup._bind_evaluation = lambda host, pkg, mount, *, resume: bound_calls.append((mount, resume))

            fake_host = SimpleNamespace(run_dir=dst, resumed=True)
            stage = setup.restore_agent(fake_host, SimpleNamespace())
            self.assertEqual(stage, dst / "agent_stage")

            mount_dir = dst / "lease_mount"
            mount_dir.mkdir()
            fake_compute = SimpleNamespace(
                host_mount_path=lambda _lease: mount_dir,
                agent_mount_path=lambda _lease: "/workspace",
            )
            with mock.patch(
                "multivac_rsi.task_setups.submission_workspace.resolve_submission_workspace",
                return_value=(mount_dir, "/workspace"),
            ):
                setup.bind_worker_for_resume(fake_host, SimpleNamespace(), fake_compute, "lease-1")

            # Seed README.md is present, staged att-1 solution.py overwrote pristine seed,
            # and _bind_evaluation was invoked with resume=True!
            self.assertEqual((mount_dir / "README.md").read_text(encoding="utf-8"), "# seed readme\n")
            self.assertIn("attempt att-1", (mount_dir / "solution.py").read_text(encoding="utf-8"))
            self.assertEqual(bound_calls, [(mount_dir, True)])

            # Regression: read-only seeded files (0444) and read-only dirs (0555)
            # must be cleanly overlaid during resume without PermissionError.
            ro_src = Path(td) / "ro_seed"
            ro_sub = ro_src / "sdk"
            ro_sub.mkdir(parents=True)
            ro_file = ro_sub / "lib.py"
            ro_file.write_text("# ro seed\n", encoding="utf-8")
            ro_file.chmod(0o444)
            (dst / "workspace" / "sdk").mkdir(parents=True, exist_ok=True)
            (dst / "workspace" / "sdk" / "lib.py").write_text("# ro overlay\n", encoding="utf-8")
            (dst / "workspace" / "sdk" / "lib.py").chmod(0o444)
            mount_dir2 = dst / "lease_mount_ro"
            mount_dir2.mkdir()
            setup.workspace_config = {"seed": [{"from": str(ro_sub), "to": "sdk"}]}
            try:
                with mock.patch(
                    "multivac_rsi.task_setups.submission_workspace.resolve_submission_workspace",
                    return_value=(mount_dir2, "/workspace"),
                ):
                    setup.bind_worker_for_resume(fake_host, SimpleNamespace(), fake_compute, "lease-2")
                self.assertEqual((mount_dir2 / "sdk" / "lib.py").read_text(encoding="utf-8"), "# ro overlay\n")
            finally:
                if (mount_dir2 / "sdk").exists():
                    (mount_dir2 / "sdk").chmod(0o755)
                if (mount_dir2 / "sdk" / "lib.py").exists():
                    (mount_dir2 / "sdk" / "lib.py").chmod(0o644)
                ro_file.chmod(0o644)
                (dst / "workspace" / "sdk" / "lib.py").chmod(0o644)

    def test_stage_resume_checkpoint_fail_closed_on_secret_and_corrupt_archives(self):
        from multivac_rsi.run_fork import _stage_resume_checkpoint_into_agent_stage
        from multivac_rsi.runner.native_checkpoint import NativeCheckpointCredentialError

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "sec_run"
            run_dir.mkdir()
            secret_tar = run_dir / "secret_ckpt.tar.gz"
            secret_sess = (
                json.dumps({"type": "session_meta", "payload": {"id": "t-sec", "cwd": "/workspace"}}) + "\n"
                + json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "Authorization: Bearer sk-live-secret1234567890abcdef"}}) + "\n"
            ).encode("utf-8")
            mf = {
                "schema_version": "multivac_rsi.native_trace_evidence.v1",
                "engine": "codex",
                "session_id": "t-sec",
                "files": [{"path": "sessions/2026/rollout-t-sec.jsonl", "encoding": "jsonl"}],
            }
            with tarfile.open(secret_tar, "w:gz") as tf:
                for name, data in (("manifest.json", json.dumps(mf).encode()), ("sessions/2026/rollout-t-sec.jsonl", secret_sess)):
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))

            # Secret-bearing archive MUST raise NativeCheckpointCredentialError and NEVER stage!
            with self.assertRaises(NativeCheckpointCredentialError):
                _stage_resume_checkpoint_into_agent_stage(
                    run_dir,
                    {"session_archive": str(secret_tar)},
                    harness="codex",
                    session_id="t-sec",
                    source_root=run_dir,
                )
            self.assertFalse((run_dir / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz").exists())

            # Corrupt/non-tar archive MUST fail closed and NEVER stage!
            corrupt_tar = run_dir / "corrupt.tar.gz"
            corrupt_tar.write_bytes(b"not-a-valid-tar-archive")
            with self.assertRaises((tarfile.TarError, ValueError)):
                _stage_resume_checkpoint_into_agent_stage(
                    run_dir,
                    {"session_archive": str(corrupt_tar)},
                    harness="codex",
                    session_id="t-sec",
                    source_root=run_dir,
                )
            self.assertFalse((run_dir / "agent_stage" / ".rsi" / "resume_checkpoint.tar.gz").exists())

    def test_large_file_cross_fs_fallback_is_regular_file_mutable_workspace_isolated_and_depth2_fork(self):
        import errno as _errno
        from multivac_rsi import run_fork

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_big"
            fork1 = Path(td) / "fork1"
            fork2 = Path(td) / "fork2"
            _build_layer_run(
                src,
                run_id="big-run",
                harness="codex",
                session_id="01a24839-6058-7e53-ab8a-9a716bbce406",
                attempts=[("att-1", 0.5, 1100.0), ("att-2", 0.8, 1200.0)],
            )
            # Add a >threshold file into reference frozen_candidates & att-2 frozen_candidates
            big_payload = "X" * 256
            (src / "heval" / "frozen_candidates" / "att-2" / "weights.bin").write_text(big_payload, encoding="utf-8")

            # Simulate cross-FS EXDEV on os.link with threshold=64 bytes
            def _fail_exdev(_src, _dst):
                raise OSError(_errno.EXDEV, "Invalid cross-device link")

            with (
                mock.patch.object(run_fork, "LARGE_FILE_LINK_THRESHOLD_BYTES", 64),
                mock.patch("multivac_rsi.run_fork.os.link", side_effect=_fail_exdev),
            ):
                create_forked_run(src, after_attempt="att-2", target_run_dir=fork1, now_wall=4000.0)

            # Cross-FS fallback MUST yield a regular file, NEVER a symlink!
            copied_weights = fork1 / "heval" / "frozen_candidates" / "att-2" / "weights.bin"
            self.assertTrue(copied_weights.is_file())
            self.assertFalse(copied_weights.is_symlink())

            # Mutable workspace file MUST NOT share inode with source frozen_candidates (same-FS or cross-FS)
            ws_weights = fork1 / "workspace" / "weights.bin"
            self.assertTrue(ws_weights.is_file() and not ws_weights.is_symlink())
            self.assertNotEqual(
                ws_weights.stat().st_ino,
                (src / "heval" / "frozen_candidates" / "att-2" / "weights.bin").stat().st_ino,
            )
            ws_weights.write_text("MUTATED_BY_FORK1", encoding="utf-8")
            self.assertEqual(
                (src / "heval" / "frozen_candidates" / "att-2" / "weights.bin").read_text(encoding="utf-8"),
                big_payload,
            )

            # Depth-2 fork (fork1 -> fork2) MUST succeed cleanly with depth=2!
            create_forked_run(fork1, after_attempt="att-1", target_run_dir=fork2, now_wall=5000.0)
            lin2 = json.loads((fork2 / FORK_LINEAGE_REL).read_text(encoding="utf-8"))
            self.assertEqual(lin2["depth"], 2)
            self.assertEqual(lin2["forked_after_attempt"], "att-1")

    def test_attempt_checkpoint_fail_closed_engine_registry_and_restore_bomb_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Unknown engine raises ValueError (NEVER silently falls back to dsh!)
            with self.assertRaises(ValueError) as ctx:
                attempt_checkpoint.pack_synthesized_session_archive(
                    engine="unknown-engine",
                    session_id="unknown-sess-1",
                    raw_session=b"{}\n",
                    destination=root / "unknown.tar.gz",
                )
            self.assertIn("unsupported checkpoint engine", str(ctx.exception))

            # 2. restore_workspace_archive enforces max_bytes decompression-bomb cap
            bomb_tar = root / "bomb.tar.gz"
            with tarfile.open(bomb_tar, "w:gz") as tf:
                data = b"A" * 1024
                ti = tarfile.TarInfo("big.txt")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            dest = root / "out_bomb"
            with self.assertRaises(ValueError) as ctx_b:
                attempt_checkpoint.restore_workspace_archive(bomb_tar, dest, max_bytes=128)
            self.assertIn("max_bytes", str(ctx_b.exception))
            self.assertFalse((dest / "big.txt").exists())

            # 3. restore_workspace_archive enforces max_files cap
            many_tar = root / "many.tar.gz"
            with tarfile.open(many_tar, "w:gz") as tf:
                for i in range(3):
                    ti = tarfile.TarInfo(f"f{i}.txt")
                    ti.size = 1
                    tf.addfile(ti, io.BytesIO(b"x"))
            with self.assertRaises(ValueError) as ctx_f:
                attempt_checkpoint.restore_workspace_archive(many_tar, root / "out_many", max_files=2)
            self.assertIn("max_files", str(ctx_f.exception))

            # 4. restore_workspace_archive defensively rejects .rsi paths
            rsi_tar = root / "rsi.tar.gz"
            with tarfile.open(rsi_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(".rsi/injected.txt")
                ti.size = 4
                tf.addfile(ti, io.BytesIO(b"evil"))
            with self.assertRaises(ValueError) as ctx_r:
                attempt_checkpoint.restore_workspace_archive(rsi_tar, root / "out_rsi")
            self.assertIn(".rsi", str(ctx_r.exception))

            # 5. Upper-layer auto-redaction surfaces redacted=True cleanly
            src_up = root / "upper_src"
            dst_up = root / "upper_dst"
            _build_layer_run(src_up, run_id="up-red", harness="codex", session_id="up-sid-1")
            dst_up.mkdir()
            # Overwrite snapshot with a trace containing a Bearer token
            sec_snap = src_up / "agent_process" / "native_trace" / "session_evidence_snapshot.tar.gz"
            raw_sec = (
                json.dumps({"type": "session_meta", "payload": {"id": "up-sid-1", "cwd": "/workspace"}}) + "\n"
                + json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "Bearer sk-legacytoken1234567890abcdef"}}) + "\n"
            ).encode("utf-8")
            mf_up = {
                "schema_version": "multivac_rsi.native_trace_evidence.v1",
                "engine": "codex",
                "session_id": "up-sid-1",
                "files": [{"path": "sessions/2026/rollout-up-sid-1.jsonl", "encoding": "jsonl"}],
            }
            with tarfile.open(sec_snap, "w:gz") as tf:
                for n, b in (("manifest.json", json.dumps(mf_up).encode()), ("sessions/2026/rollout-up-sid-1.jsonl", raw_sec)):
                    ti = tarfile.TarInfo(n)
                    ti.size = len(b)
                    tf.addfile(ti, io.BytesIO(b))
            up_res = stage_upper_layer_resume_checkpoint(src_up, dst_up)
            self.assertTrue(up_res["staged"])
            self.assertTrue(up_res["redacted"])

    def test_pin_pre_activation_checkpoint_accepts_v2_codex_metadata_cwd(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "v2_codex.tar.gz"
            raw = (
                json.dumps({"type": "session_meta", "payload": {"id": "t-pin-1", "cwd": "/workspace"}}) + "\n"
                + json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "hi"}}) + "\n"
            ).encode("utf-8")
            attempt_checkpoint.pack_synthesized_session_archive(
                engine="codex",
                session_id="pin-sess-1",
                raw_session=raw,
                destination=out_path,
            )
            accepted = validate_native_checkpoint(
                out_path, session_id="pin-sess-1", max_bytes=DEFAULT_MAX_BYTES, engine="codex"
            )
            accepted_cwd = accepted.get("cwd") or (accepted.get("metadata") or {}).get("cwd")
            self.assertEqual(accepted_cwd, "/workspace")


if __name__ == "__main__":
    unittest.main()
