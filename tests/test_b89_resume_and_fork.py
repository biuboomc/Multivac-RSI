"""Batch 89 Workstream 2 tests: active wall-time accounting, quota preservation,
broker state trimming, in-place resume, read-only fork creation, and CLI flags.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

_SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from multivac_rsi import attempt_disposition, run_config
from multivac_rsi.budget import (
    Budget,
    Ledger,
    LedgerEntry,
    LedgerIntegrityError,
    LedgerKind,
    TokenBudgetRejected,
    resume_adjustments_from_ledger,
)
from multivac_rsi.compute.lease import Requester
from multivac_rsi.eval_broker import (
    EvalBroker,
    EvalBrokerError,
    trim_broker_state_after_attempt,
)
from multivac_rsi.eval_contract import EvalDataset, EvalProfile
from multivac_rsi.evaluation_backend import (
    EvaluationCapabilities,
    EvaluationHandle,
    EvaluationReceipt,
    EvaluationStatus,
    STATE_VERSION,
    evaluation_state_digest,
)
from multivac_rsi.config_snapshot import freeze_json
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import payload_digest
from multivac_rsi.run_authority import RunAuthority
from multivac_rsi.run_fork import (
    FORK_CHECKPOINT_REL,
    FORK_LINEAGE_REL,
    FORK_LINEAGE_SCHEMA,
    RESUME_HISTORY_REL,
    create_forked_run,
    prepare_in_place_resume,
    validate_resume_vs_fork_mode,
)
from multivac_rsi.run_takeover import (
    OWNER_FILE,
    SCHEMA as OWNER_SCHEMA,
    OwnershipRefused,
    boot_id,
    machine_id,
    pid_namespace,
    process_start_ticks,
)
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table


class _Clocks:
    def __init__(self, wall: float = 1000.0, mono: float = 0.0):
        self.wall = wall
        self.mono = mono

    def time(self) -> float:
        return self.wall

    def monotonic(self) -> float:
        return self.mono


class _StubAdapter:
    name = "stub-adapter"

    def __init__(self, score_fn=None):
        self._score_fn = score_fn or (lambda aid, answers: {"score": 0.5})

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)

    def project_feedback(self, receipt, *, policy):
        return {"metrics": dict(receipt.metrics)}

    def score(self, candidate, target, *, run_dir):
        ctx = target.get("execution_context") or {}
        aid = str(ctx.get("attempt_id") or "att")
        digest = str(ctx.get("candidate_sha256") or "")
        if not digest and isinstance(candidate, (str, Path)):
            digest = payload_digest(kind="answers", answers={}, path=Path(candidate))
        metrics = self._score_fn(aid, candidate)
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        return EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint="stub-eval@v1",
            model_fingerprint=digest or None,
            metrics=metrics,
            metadata={"attempt_id": aid, **({"candidate_sha256": digest} if digest else {})},
        )


class _StubBackend:
    """Minimal synchronous/async EvaluationBackend for unit tests."""

    def __init__(self, *, score_map=None, resume_running=False):
        self._score_map = dict(score_map or {})
        self._resume_running = resume_running
        self._handles: dict[str, dict] = {}
        self._counter = 0

    def capabilities(self):
        return EvaluationCapabilities(name="stub-backend", candidate_kinds=("answers",), asynchronous=True, resume_running=self._resume_running)

    def evaluate(self, candidate, target, *, run_dir):
        self._counter += 1
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        ctx = target.get("execution_context") or {}
        aid = str(ctx.get("attempt_id") or f"att-{self._counter}")
        digest = str(ctx.get("candidate_sha256") or "")
        hid = f"handle-{aid}"
        handle = EvaluationHandle(hid, "stub-backend", run_dir)
        score = self._score_map.get(aid, 0.5 + 0.05 * self._counter)
        receipt = EvaluationReceipt(
            adapter="stub-backend",
            evaluator_fingerprint="stub-eval@v1",
            model_fingerprint=digest or None,
            metrics={"score": float(score)},
            metadata={"attempt_id": aid, **({"candidate_sha256": digest} if digest else {})},
        )
        self._handles[hid] = {"state": "completed", "receipt": receipt, "handle": handle}
        return handle

    def resume(self, handle: EvaluationHandle):
        if handle.id not in self._handles:
            # Synthesize completed state from backend_state.json if present
            bstate = handle.run_dir / "backend_state.json"
            if bstate.is_file():
                doc = json.loads(bstate.read_text(encoding="utf-8"))
                if doc.get("state") == "completed" and doc.get("receipt"):
                    rc = doc["receipt"]
                    receipt = EvaluationReceipt(
                        adapter="stub-backend",
                        evaluator_fingerprint="stub-eval@v1",
                        model_fingerprint=rc.get("candidate_sha256") or None,
                        metrics=rc["metrics"],
                        metadata={"attempt_id": rc["attempt_id"], "candidate_sha256": rc["candidate_sha256"]},
                    )
                    self._handles[handle.id] = {"state": "completed", "receipt": receipt, "handle": handle}
                    return handle
            raise RuntimeError(f"cannot resume handle {handle.id}")
        return handle

    def status(self, handle: EvaluationHandle):
        entry = self._handles[handle.id]
        return EvaluationStatus(handle=handle, state=entry["state"], created_at=1000.0, started_at=1000.0, ended_at=1001.0)

    def wait(self, handle: EvaluationHandle):
        return self.status(handle)

    def receipt(self, handle: EvaluationHandle):
        return self._handles[handle.id]["receipt"]

    def cancel(self, handle: EvaluationHandle):
        self._handles[handle.id]["state"] = "cancelled"

    def usage(self, handle: EvaluationHandle):
        return {"wall_s": 1.0, "gpu_s": 0.0}


def _write_backend_state(
    eval_dir: Path,
    *,
    attempt_id: str,
    candidate_sha256: str,
    state: str = "completed",
    score: float = 0.8,
    ended_at: float | None = 1100.0,
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    target = {
        "candidate_kind": "answers",
        "metrics": [{"id": "score", "direction": "maximize"}],
        "execution_context": {"attempt_id": attempt_id, "candidate_sha256": candidate_sha256},
    }
    doc = {
        "state_schema_version": STATE_VERSION,
        "handle": {"id": f"handle-{attempt_id}", "backend": "stub-backend", "run_dir": str(eval_dir)},
        "state": state,
        "created_at": 1000.0,
        "started_at": 1001.0,
        "ended_at": ended_at if state == "completed" else None,
        "target": target,
        "target_sha256": evaluation_state_digest(freeze_json(target)),
        "receipt": (
            {
                "attempt_id": attempt_id,
                "candidate_sha256": candidate_sha256,
                "metrics": {"score": score},
                "metadata": {},
            }
            if state == "completed"
            else None
        ),
        "failure": None,
    }
    doc["sha256"] = evaluation_state_digest({k: v for k, v in doc.items() if k != "sha256"})
    (eval_dir / "backend_state.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Return deterministic map of relative paths -> sha256 (or 'DIR') for immutability checks."""
    snap: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        rel_dir = Path(dirpath).relative_to(root)
        if str(rel_dir) != ".":
            snap[str(rel_dir)] = "DIR"
        for fname in filenames:
            fpath = Path(dirpath) / fname
            rel = str(fpath.relative_to(root))
            snap[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return snap


def _build_synthetic_run(
    run_dir: Path,
    *,
    attempts: list[tuple[str, float, float]] | None = None,
    pending_attempt: str | None = None,
    orphaned_dir_attempt: str | None = None,
    started_at: float = 1000.0,
    wall_s: float = 3600.0,
    max_attempts: int = 10,
    harness: str = "codex",
    session_id: str = "sess-abc-123",
    selected_attempt: str | None = None,
) -> dict:
    """Create a realistic, self-consistent run directory for resume/fork tests."""
    run_dir.mkdir(parents=True, exist_ok=True)
    attempts = attempts or [
        ("att-001", 0.60, 1100.0),
        ("att-002", 0.75, 1200.0),
        ("att-003", 0.85, 1300.0),
    ]
    task = TaskSpec(
        task_id="demo-task",
        run_id=run_dir.name,
        goal="optimize demo task",
        domain="demo",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.FIXED_RECIPE,
        budget=BudgetSpec(wall_s=wall_s, gpu_s=100.0, llm_tokens=10000, lease_count=20),
        roles=dev_open_role_table(),
        extra={"iteration_stop": {"mode": "attempts", "max_attempts": max_attempts}},
    )
    task.save(run_dir / "task_spec.json")
    authority = RunAuthority.from_configuration(task)
    (run_dir / "control").mkdir(parents=True, exist_ok=True)
    (run_dir / "control" / "authority.json").write_text(
        json.dumps(authority.document(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
            "options": {
                "overrides": {
                    "budget": {"wall_s": wall_s},
                    "iteration_stop": {"mode": "attempts", "max_attempts": max_attempts},
                }
            },
        },
    }
    (run_dir / "control" / "run_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Agent context (.rsi/)
    rsi_dir = run_dir / "workspace" / ".rsi"
    rsi_dir.mkdir(parents=True, exist_ok=True)
    (rsi_dir / "run_intent.json").write_text('{"intent": "optimize"}\n', encoding="utf-8")
    (rsi_dir / "inventory.json").write_text('{"files": []}\n', encoding="utf-8")
    (rsi_dir / "opening_brief.md").write_text("# Brief\n", encoding="utf-8")

    # Ledger
    ledger = Ledger(run_dir / "ledger.jsonl")
    ledger.append(
        LedgerEntry(
            ts=started_at,
            kind=LedgerKind.NOTE,
            ref="budget.start",
            charged=False,
            data={"started_at_wall": started_at},
        )
    )
    for aid, _score, ts in attempts:
        ledger.append(
            LedgerEntry(
                ts=ts,
                kind=LedgerKind.LLM,
                ref=f"turn-{aid}",
                tokens=100,
                charged=True,
                data={"charge_id": f"chg-{aid}"},
            )
        )

    # Reference + frozen candidates + evaluation runs
    heval = run_dir / "heval"
    frozen_root = heval / "frozen_candidates"
    eval_runs = heval / "evaluation_runs"
    claims = heval / "attempt_claims"
    frozen_root.mkdir(parents=True, exist_ok=True)
    eval_runs.mkdir(parents=True, exist_ok=True)
    claims.mkdir(parents=True, exist_ok=True)

    ref_file = frozen_root / "ref-baseline.txt"
    ref_file.write_text("baseline-v0\n", encoding="utf-8")
    ref_digest = payload_digest(kind="answers", answers={}, path=ref_file)
    ref_aid = "ref-00000000000000000000000000000001"
    _write_backend_state(eval_runs / ref_aid, attempt_id=ref_aid, candidate_sha256=ref_digest, score=0.50, ended_at=started_at + 10.0)
    (heval / "baseline_receipt.json").write_text(json.dumps({"reference_id": "baseline", "score": 0.50}) + "\n", encoding="utf-8")

    carryover = heval / "practice_carryover"
    carryover.mkdir(parents=True, exist_ok=True)
    (carryover / "summary.json").write_text('{"status": "clean"}\n', encoding="utf-8")

    history = []
    scores = {}
    for aid, score, ts in attempts:
        ans = {"q1": f"ans-{aid}"}
        fdir = frozen_root / aid
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "solution.py").write_text(f"# solution for {aid}\nVALUE = {score}\n", encoding="utf-8")
        digest = payload_digest(kind="answers", answers=ans, path=fdir)
        history.append(
            {
                "attempt_id": aid,
                "kind": "answers",
                "payload_sha256": digest,
                "saw_last_result": True,
                "rationale": f"try {aid}",
                "changed_surface": "solution.py",
                "answers": ans,
                "candidate_ref": {"frozen_path": str(fdir)},
                "payload_path": "solution.py",
            }
        )
        scores[aid] = score
        _write_backend_state(eval_runs / aid, attempt_id=aid, candidate_sha256=digest, score=score, ended_at=ts)
        (claims / aid).mkdir(parents=True, exist_ok=True)
        (carryover / f"{aid}.json").write_text(json.dumps({"attempt_id": aid}) + "\n", encoding="utf-8")

    candidate_evals = {}
    if pending_attempt:
        p_ans = {"q1": f"ans-{pending_attempt}"}
        p_fdir = frozen_root / pending_attempt
        p_fdir.mkdir(parents=True, exist_ok=True)
        (p_fdir / "solution.py").write_text(f"# pending {pending_attempt}\n", encoding="utf-8")
        p_digest = payload_digest(kind="answers", answers=p_ans, path=p_fdir)
        _write_backend_state(
            eval_runs / pending_attempt,
            attempt_id=pending_attempt,
            candidate_sha256=p_digest,
            state="running",
            ended_at=None,
        )
        (claims / pending_attempt).mkdir(parents=True, exist_ok=True)
        candidate_evals[pending_attempt] = {
            "record": {
                "attempt_id": pending_attempt,
                "kind": "answers",
                "payload_sha256": p_digest,
                "saw_last_result": False,
                "rationale": "in flight",
                "changed_surface": "solution.py",
                "answers": p_ans,
                "candidate_ref": {"frozen_path": str(p_fdir)},
                "payload_path": "solution.py",
            },
            "handle": {
                "id": f"handle-{pending_attempt}",
                "backend": "stub-backend",
                "run_dir": str(eval_runs / pending_attempt),
            },
        }

    if orphaned_dir_attempt:
        (eval_runs / orphaned_dir_attempt).mkdir(parents=True, exist_ok=True)
        (claims / orphaned_dir_attempt).mkdir(parents=True, exist_ok=True)

    last_aid, last_score, _ = attempts[-1]
    broker_state = {
        "schema": "multivac_rsi.eval_broker_state.v2",
        "started_at_wall": started_at,
        "saw_last_result": True,
        "history": history,
        "last_result": {"attempt_id": last_aid, "aggregate": last_score},
        "scores": scores,
        "selected_attempt_id": selected_attempt,
        "target_attempt_id": None,
        "references": {
            "baseline": {
                "path": str(ref_file),
                "candidate_sha256": ref_digest,
                "attempt_id": ref_aid,
            }
        },
        "reference_evaluations": {
            ref_aid: {
                "reference_id": "baseline",
                "candidate_sha256": ref_digest,
                "handle": {
                    "id": f"handle-{ref_aid}",
                    "backend": "stub-backend",
                    "run_dir": str(eval_runs / ref_aid),
                },
            }
        },
        "candidate_evaluations": candidate_evals,
        "submission_outcomes": {},
        "reference_failures": {},
        "research_stopped": None,
        "retired_reference_attempts": [],
    }
    (heval / "broker_state.json").write_text(
        json.dumps(broker_state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Dead controller ownership record (same host, heartbeat expired)
    last_ts = attempts[-1][2]
    owner_doc = {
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
    }
    (run_dir / OWNER_FILE).write_text(json.dumps(owner_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Valid gzipped session_evidence_snapshot.tar.gz matching the run's harness & attempts
    import tarfile as _tarfile
    trace_dir = run_dir / "agent_process" / "native_trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    snap_path = trace_dir / "session_evidence_snapshot.tar.gz"
    if harness == "dsh":
        rows = [
            {"type": "session", "version": 3, "id": session_id, "cwd": "/workspace"},
            {"seq": 0, "type": "user/message", "data": {"source": {"kind": "user"}, "content": [{"type": "text", "text": "Start optimizing"}]}},
        ]
        seq = 1
        for aid, score, _ts in attempts:
            rows.append({"seq": seq, "type": "tool/call", "data": {"id": f"call-{aid}", "name": "submit_attempt", "arguments": {"attempt_id": aid}}})
            seq += 1
            rows.append({"seq": seq, "type": "tool/result", "data": {"call_id": f"call-{aid}", "output": json.dumps({"attempt_id": aid, "status": "completed", "score": score})}})
            seq += 1
            rows.append({"seq": seq, "type": "turn/end", "data": {}})
            seq += 1
        rel_sess = f"sessions/{session_id}/session.v3.jsonl"
        manifest = {"schema_version": "multivac_rsi.native_trace_evidence.v1", "engine": "dsh", "session_id": session_id, "files": [{"path": rel_sess, "encoding": "jsonl"}]}
    elif harness in ("claude", "claude-code"):
        rows = []
        prev_uuid = None
        for idx, (aid, score, _ts) in enumerate(attempts):
            u1 = f"u-{idx}-a"
            u2 = f"u-{idx}-r"
            rows.append({"type": "assistant", "uuid": u1, "parentUuid": prev_uuid, "sessionId": session_id, "cwd": "/workspace", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": f"tu-{aid}", "name": "submit_attempt", "input": {"attempt_id": aid}}]}})
            rows.append({"type": "user", "uuid": u2, "parentUuid": u1, "sessionId": session_id, "cwd": "/workspace", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"tu-{aid}", "content": json.dumps({"attempt_id": aid, "status": "completed", "score": score})}]}})
            prev_uuid = u2
        rel_sess = f"projects/-workspace/{session_id}.jsonl"
        manifest = {"schema_version": "multivac_rsi.native_trace_evidence.v1", "engine": "claude-code", "session_id": session_id, "files": [{"path": rel_sess, "encoding": "jsonl"}]}
    else:
        rows = [
            {"type": "session_meta", "payload": {"id": session_id, "cwd": "/workspace"}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "Start optimizing"}},
        ]
        for aid, score, _ts in attempts:
            rows.append({"type": "response_item", "payload": {"type": "function_call", "call_id": f"fc-{aid}", "name": "submit_attempt", "arguments": json.dumps({"attempt_id": aid})}})
            rows.append({"type": "response_item", "payload": {"type": "function_call_output", "call_id": f"fc-{aid}", "output": json.dumps({"attempt_id": aid, "status": "completed", "score": score})}})
        rel_sess = f"sessions/2026/12/07/rollout-2026-12-07-{session_id}.jsonl"
        manifest = {"schema_version": "multivac_rsi.native_trace_evidence.v1", "engine": "codex", "session_id": session_id, "files": [{"path": rel_sess, "encoding": "jsonl"}]}
    sess_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    mf_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    with _tarfile.open(snap_path, "w:gz") as tf:
        for arcname, payload in (("manifest.json", mf_bytes), (rel_sess, sess_bytes)):
            ti = _tarfile.TarInfo(arcname)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    return broker_state


# ==============================================================================
# 1. Budget active wall-time & extensions tests
# ==============================================================================
class TestBudgetActiveWallTime(unittest.TestCase):
    def test_backward_compatibility_without_resume_notes(self):
        with tempfile.TemporaryDirectory() as td:
            clocks = _Clocks(wall=1000.0, mono=0.0)
            spec = BudgetSpec(wall_s=100.0, gpu_s=50.0, llm_tokens=1000, lease_count=5)
            path = Path(td) / "ledger.jsonl"
            ledger = Ledger(path)
            Budget(spec, ledger, clocks.monotonic, wall_clock=clocks.time)
            clocks.wall = 1025.0
            resumed = Budget.resume(spec, Ledger(path, load_existing=True), clocks.monotonic, wall_clock=clocks.time)
            self.assertEqual(resumed.paused_wall_s, 0.0)
            self.assertEqual(resumed.extended_wall_s, 0.0)
            self.assertEqual(resumed.extended_attempts, 0)
            self.assertAlmostEqual(resumed.elapsed_wall_s(), 25.0)
            self.assertAlmostEqual(resumed.elapsed_s(), 25.0)
            self.assertAlmostEqual(resumed.remaining().wall_s, 75.0)
            self.assertAlmostEqual(resumed.deadline_at_wall, 1100.0)

    def test_downtime_excluded_across_multiple_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            clocks = _Clocks(wall=1000.0, mono=0.0)
            spec = BudgetSpec(wall_s=200.0, gpu_s=50.0, llm_tokens=1000, lease_count=5)
            path = Path(td) / "ledger.jsonl"
            ledger = Ledger(path)
            b = Budget(spec, ledger, clocks.monotonic, wall_clock=clocks.time)
            # Active for 50s (1000 -> 1050), then 500s outage (1050 -> 1550)
            b.record_resume(paused_wall_s=500.0, resumed_at_wall=1550.0, resume_episode_id="ep-1")
            # Active for another 30s (1550 -> 1580), then 420s outage (1580 -> 2000)
            b.record_resume(paused_wall_s=420.0, resumed_at_wall=2000.0, resume_episode_id="ep-2")
            # Now at wall=2020 -> total wall since start = 1020s, total paused = 920s, active = 100s
            clocks.wall = 2020.0
            resumed = Budget.resume(spec, Ledger(path, load_existing=True), clocks.monotonic, wall_clock=clocks.time)
            self.assertAlmostEqual(resumed.paused_wall_s, 920.0)
            self.assertAlmostEqual(resumed.elapsed_wall_s(), 100.0)
            self.assertAlmostEqual(resumed.remaining().wall_s, 100.0)
            self.assertAlmostEqual(resumed.deadline_at_wall, 1000.0 + 200.0 + 920.0)

    def test_elapsed_wall_clamped_nonnegative(self):
        with tempfile.TemporaryDirectory() as td:
            clocks = _Clocks(wall=1000.0)
            spec = BudgetSpec(wall_s=100.0)
            path = Path(td) / "ledger.jsonl"
            ledger = Ledger(path)
            b = Budget(spec, ledger, clocks.monotonic, wall_clock=clocks.time)
            b.record_resume(paused_wall_s=500.0, resumed_at_wall=1050.0)
            clocks.wall = 1060.0
            resumed = Budget.resume(spec, Ledger(path, load_existing=True), clocks.monotonic, wall_clock=clocks.time)
            self.assertEqual(resumed.elapsed_wall_s(), 0.0)
            self.assertAlmostEqual(resumed.remaining().wall_s, 100.0)

    def test_extend_wall_s_and_extend_attempts_applied_and_token_admitted(self):
        with tempfile.TemporaryDirectory() as td:
            clocks = _Clocks(wall=1000.0)
            spec = BudgetSpec(wall_s=100.0, llm_tokens=500)
            path = Path(td) / "ledger.jsonl"
            ledger = Ledger(path)
            Budget(spec, ledger, clocks.monotonic, wall_clock=clocks.time)
            # Wall advances past original 100s budget (to 1120s), no pause yet -> expired
            clocks.wall = 1120.0
            expired = Budget.resume(spec, Ledger(path, load_existing=True), clocks.monotonic, wall_clock=clocks.time)
            self.assertLess(expired.remaining().wall_s, 0)
            with self.assertRaises(TokenBudgetRejected):
                expired.reserve_tokens("req-1", 50)

            # Now record audited extension (+60s wall, +5 attempts) + 10s pause
            expired.record_resume(
                paused_wall_s=10.0,
                resumed_at_wall=1120.0,
                extend_wall_s=60.0,
                extend_attempts=5,
                resume_episode_id="ext-1",
            )
            reloaded = Budget.resume(spec, Ledger(path, load_existing=True), clocks.monotonic, wall_clock=clocks.time)
            self.assertAlmostEqual(reloaded.effective_wall_s, 160.0)
            self.assertAlmostEqual(reloaded.elapsed_wall_s(), 110.0)
            self.assertAlmostEqual(reloaded.remaining().wall_s, 50.0)
            self.assertEqual(reloaded.extended_attempts, 5)
            # Token reservation now succeeds because active elapsed (110) < effective_wall_s (160)
            req = reloaded.reserve_tokens("req-2", 50)
            self.assertEqual(req.state, "reserved")

    def test_resume_episode_id_idempotency_and_conflict_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            clocks = _Clocks(wall=1000.0)
            spec = BudgetSpec(wall_s=100.0)
            path = Path(td) / "ledger.jsonl"
            ledger = Ledger(path)
            b = Budget(spec, ledger, clocks.monotonic, wall_clock=clocks.time)
            b.record_resume(paused_wall_s=30.0, resumed_at_wall=1050.0, extend_wall_s=10.0, resume_episode_id="ep-dup")
            # Exact replay is a no-op
            b.record_resume(paused_wall_s=30.0, resumed_at_wall=1050.0, extend_wall_s=10.0, resume_episode_id="ep-dup")
            self.assertEqual(b.paused_wall_s, 30.0)
            self.assertEqual(b.extended_wall_s, 10.0)
            # Conflicting values for same episode raise LedgerIntegrityError
            with self.assertRaises(LedgerIntegrityError):
                b.record_resume(paused_wall_s=99.0, resumed_at_wall=1050.0, resume_episode_id="ep-dup")

    def test_invalid_budget_resume_values_rejected(self):
        with self.assertRaises(ValueError):
            LedgerEntry(
                ts=1000.0,
                kind=LedgerKind.NOTE,
                ref="budget.resume",
                charged=False,
                data={"resumed_at_wall": 1000.0, "paused_wall_s": -5.0},
            )
        with self.assertRaises(ValueError):
            LedgerEntry(
                ts=1000.0,
                kind=LedgerKind.NOTE,
                ref="budget.resume",
                charged=False,
                data={"resumed_at_wall": 1000.0, "paused_wall_s": True},
            )
        with self.assertRaises(ValueError):
            LedgerEntry(
                ts=1000.0,
                kind=LedgerKind.NOTE,
                ref="budget.resume",
                charged=False,
                data={"resumed_at_wall": 1000.0, "paused_wall_s": 0.0, "extend_attempts": -1},
            )


# ==============================================================================
# 2. EvalBroker quota preservation, extensions, checkpoint hook & trimming
# ==============================================================================
class TestEvalBrokerQuotaAndTrim(unittest.TestCase):
    def _make_profile(self):
        return None

    def test_abandoned_attempt_burns_id_only_and_preserves_max_attempts_quota(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            heval = run_dir / "heval"
            workroot = run_dir / "workspace"
            workroot.mkdir(parents=True, exist_ok=True)
            heval.mkdir(parents=True, exist_ok=True)

            # Build broker state with 1 completed attempt (att-1) and 1 in-flight candidate (att-2)
            _build_synthetic_run(
                run_dir,
                attempts=[("att-1", 0.6, 1100.0)],
                pending_attempt="att-2",
                max_attempts=3,
            )
            # Write off att-2 as abandoned_on_resume
            attempt_disposition.record(
                heval,
                [
                    {
                        "attempt_id": "att-2",
                        "disposition": attempt_disposition.ORPHANED,
                        "reason": "abandoned_on_resume",
                        "evaluation_dir": str(heval / "evaluation_runs" / "att-2"),
                    }
                ],
                resume_seq=1,
            )
            # Even if the abandoned candidate's frozen file was damaged, restore still succeeds
            (heval / "frozen_candidates" / "att-2" / "solution.py").write_text("corrupted", encoding="utf-8")

            backend = _StubBackend()
            target = {
                "candidate_kind": "answers",
                "metrics": [{"id": "score", "direction": "maximize"}],
            }
            broker = EvalBroker.open(
                self._make_profile(),
                workroot=workroot,
                run_dir=heval,
                requester=Requester.HOST,
                evaluation_backend=backend,
                evaluation_target=target,
                iteration_stop=IterationStop(mode="attempts", max_attempts=3),
                resume=True,
            )
            # att-2 must be burned in _claimed_attempt_ids, NOT in _history, NOT in _pending_evaluations
            self.assertIn("att-2", broker._claimed_attempt_ids)
            self.assertEqual(broker.completed_attempt_count(), 1)
            self.assertEqual(broker.active_evaluations(), 0)

            for idx in range(2, 7):
                (workroot / f"c{idx}.txt").write_text(f"cand-{idx}\n", encoding="utf-8")

            # Reusing burned attempt_id att-2 must be refused
            with self.assertRaises(EvalBrokerError):
                broker.submit_attempt({"attempt_id": "att-2", "kind": "answers", "path": "c2.txt", "async": False})

            # Full remaining quota (2 more attempts -> total 3) must still be available!
            r2 = broker.submit_attempt({"attempt_id": "att-3", "kind": "answers", "path": "c3.txt", "async": False})
            self.assertEqual(r2["status"], "completed")
            r3 = broker.submit_attempt({"attempt_id": "att-4", "kind": "answers", "path": "c4.txt", "async": False})
            self.assertEqual(r3["status"], "completed")
            self.assertEqual(broker.completed_attempt_count(), 3)

            # 4th attempt is now refused by max_attempts=3
            with self.assertRaises(EvalBrokerError):
                broker.submit_attempt({"attempt_id": "att-5", "kind": "answers", "path": "c5.txt", "async": False})

            # Applying extend_attempts=2 unlocks 2 more slots cleanly!
            broker.apply_resume_adjustments(extend_attempts=2)
            self.assertEqual(broker.effective_max_attempts(), 5)
            r4 = broker.submit_attempt({"attempt_id": "att-6", "kind": "answers", "path": "c6.txt", "async": False})
            self.assertEqual(r4["status"], "completed")
            self.assertEqual(broker.completed_attempt_count(), 4)

    def test_broker_restores_extend_attempts_and_paused_wall_from_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            _build_synthetic_run(
                run_dir,
                attempts=[("att-1", 0.6, 1100.0), ("att-2", 0.7, 1200.0)],
                started_at=1000.0,
                max_attempts=2,
            )
            # Record audited +2 attempts and 5000s pause in ledger.jsonl
            ledger = Ledger(run_dir / "ledger.jsonl", load_existing=True)
            ledger.append(
                LedgerEntry(
                    ts=6200.0,
                    kind=LedgerKind.NOTE,
                    ref="budget.resume",
                    charged=False,
                    data={
                        "resumed_at_wall": 6200.0,
                        "paused_wall_s": 5000.0,
                        "extend_wall_s": 600.0,
                        "extend_attempts": 2,
                        "resume_episode_id": "ep-ledger-ext",
                    },
                )
            )
            backend = _StubBackend()
            target = {"candidate_kind": "answers", "metrics": [{"id": "score", "direction": "maximize"}]}
            broker = EvalBroker.open(
                self._make_profile(),
                workroot=run_dir / "workspace",
                run_dir=run_dir / "heval",
                requester=Requester.HOST,
                evaluation_backend=backend,
                evaluation_target=target,
                iteration_stop=IterationStop(mode="score", threshold=0.99, max_attempts=2, wall_s=1000.0),
                resume=True,
            )
            broker._clock = lambda: 6300.0  # 5300s raw - 5000s paused = 300s active (< 1600s)
            self.assertEqual(broker.effective_max_attempts(), 4)
            self.assertAlmostEqual(broker._elapsed_wall_s(), 300.0)
            (run_dir / "workspace" / "c_new.txt").write_text("new cand\n", encoding="utf-8")
            res = broker.submit_attempt({"attempt_id": "att-3", "kind": "answers", "path": "c_new.txt", "async": False})
            self.assertEqual(res["status"], "completed")
            self.assertEqual(broker.completed_attempt_count(), 3)

    def test_trim_broker_state_standard_and_lexicographic_pool(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            state = _build_synthetic_run(
                run_dir,
                attempts=[
                    ("att-1", 0.50, 1100.0),
                    ("att-2", 0.80, 1200.0),
                    ("att-3", 0.70, 1300.0),
                    ("att-4", 0.95, 1400.0),
                ],
                pending_attempt="att-5",
                selected_attempt="att-4",
            )
            state["target_attempt_id"] = "att-4"
            state["submission_outcomes"] = {"att-0-bad": "refused", "att-5": "failed"}
            snapshot_before = json.dumps(state, sort_keys=True)

            trimmed, dropped = trim_broker_state_after_attempt(state, "att-2")
            # Pure helper must not mutate input
            self.assertEqual(json.dumps(state, sort_keys=True), snapshot_before)
            self.assertEqual([r["attempt_id"] for r in trimmed["history"]], ["att-1", "att-2"])
            self.assertEqual(dropped, ["att-3", "att-4", "att-5"])
            self.assertEqual(set(trimmed["scores"].keys()), {"att-1", "att-2"})
            self.assertEqual(trimmed["candidate_evaluations"], {})
            self.assertIsNone(trimmed["selected_attempt_id"])
            self.assertIsNone(trimmed["target_attempt_id"])
            self.assertIsNone(trimmed["last_result"])
            self.assertFalse(trimmed["saw_last_result"])
            self.assertEqual(trimmed["submission_outcomes"], {"att-0-bad": "refused"})
            self.assertIn("baseline", trimmed["references"])

            # Verify unknown attempt raises ValueError
            with self.assertRaises(ValueError):
                trim_broker_state_after_attempt(state, "att-nonexistent")

            # Verify lexicographic_pool consistency after trimming to attempt 2:
            # Write trimmed state into a fresh fork dir and open EvalBroker with pool_ranker!
            fork_dir = Path(td) / "fork_pool"
            create_forked_run(run_dir, after_attempt="att-2", target_run_dir=fork_dir, now_wall=2000.0)

            seen_pools = []

            def fake_lexicographic_pool_ranker(pool, *, baseline_contends=False):
                aids = [item["attempt_id"] for item in pool]
                seen_pools.append(aids)
                # Rank strictly over the pool passed in (att-2 wins over att-1)
                best = max(pool, key=lambda x: x["score"])
                total = sum(x["score"] for x in pool) or 1.0
                return {
                    "attempt_id": best["attempt_id"],
                    "pool_at_final": len(pool),
                    "pool_share_by_attempt": {x["attempt_id"]: x["score"] / total for x in pool},
                }

            broker = EvalBroker.open(
                self._make_profile(),
                workroot=fork_dir / "workspace",
                run_dir=fork_dir / "heval",
                requester=Requester.HOST,
                evaluation_backend=_StubBackend(),
                evaluation_target={"candidate_kind": "answers", "metrics": [{"id": "score", "direction": "maximize"}]},
                iteration_stop=IterationStop(mode="attempts", max_attempts=10),
                resume=True,
            )
            broker.pool_ranker = fake_lexicographic_pool_ranker
            best = broker.best_scored_attempt()
            self.assertIsNotNone(best)
            self.assertEqual(best["attempt_id"], "att-2")
            self.assertEqual(best["rule"], "pool_rank")
            self.assertEqual(best["pool_size"], 2)
            # Pool MUST contain ONLY att-1 and att-2 (never att-3, att-4, att-5)
            self.assertEqual(seen_pools[-1], ["att-1", "att-2"])

    def test_attempt_checkpoint_hook_called_and_never_fails_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            (run_dir / "control").mkdir(parents=True, exist_ok=True)
            (run_dir / "control" / "run_config.json").write_text(
                json.dumps({"agent": {"harness": "claude", "session_id": "s-99"}}), encoding="utf-8"
            )
            callback_calls = []
            ckpt_calls = []

            def on_done(rec, proj):
                callback_calls.append(rec.attempt_id)
                raise RuntimeError("callback explosion must be swallowed")

            fake_mod = types.ModuleType("multivac_rsi.attempt_checkpoint")

            def fake_record(rdir, aid, **kwargs):
                ckpt_calls.append((Path(rdir), aid, kwargs))
                raise OSError("disk hiccup must be swallowed")

            fake_mod.record_attempt_checkpoint = fake_record

            with mock.patch.dict(sys.modules, {"multivac_rsi.attempt_checkpoint": fake_mod}):
                broker = EvalBroker.open(
                    self._make_profile(),
                    workroot=run_dir / "workspace",
                    run_dir=run_dir / "heval",
                    requester=Requester.HOST,
                    evaluation_adapter=_StubAdapter(),
                    evaluation_target={"candidate_kind": "answers", "metrics": [{"id": "score", "direction": "maximize"}]},
                    on_attempt_completed=on_done,
                )
                cand_file = run_dir / "workspace" / "cand.txt"
                cand_file.parent.mkdir(parents=True, exist_ok=True)
                cand_file.write_text("candidate v1\n", encoding="utf-8")
                out = broker.submit_attempt({"attempt_id": "att-hook-1", "kind": "answers", "path": "cand.txt"})
                self.assertTrue(out["accepted"])
                self.assertEqual(broker.completed_attempt_count(), 1)
                self.assertEqual(callback_calls, ["att-hook-1"])
                self.assertEqual(len(ckpt_calls), 1)
                self.assertEqual(ckpt_calls[0][1], "att-hook-1")
                self.assertEqual(ckpt_calls[0][2]["harness"], "claude")
                self.assertEqual(ckpt_calls[0][2]["session_id"], "s-99")


# ==============================================================================
# 3. prepare_in_place_resume tests
# ==============================================================================
class TestPrepareInPlaceResume(unittest.TestCase):
    def test_refuses_live_owner_even_with_force_takeover(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "live_run"
            _build_synthetic_run(run_dir)
            # Write fresh heartbeat owned by THIS live process
            now = 5000.0
            owner_doc = {
                "schema_version": OWNER_SCHEMA,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "boot_id": boot_id(),
                "pid_namespace": pid_namespace(),
                "machine_id": machine_id(),
                "pid_start_ticks": process_start_ticks(),
                "started_at_wall": now,
                "heartbeat_at_wall": now,
                "heartbeat_interval_s": 60.0,
                "heartbeat_expiry_intervals": 3,
            }
            (run_dir / OWNER_FILE).write_text(json.dumps(owner_doc) + "\n", encoding="utf-8")
            with mock.patch("multivac_rsi.run_takeover.now_wall", return_value=now + 5.0):
                with self.assertRaises(OwnershipRefused):
                    prepare_in_place_resume(run_dir, force_takeover=False, now_wall=now + 5.0)
                with self.assertRaises(OwnershipRefused):
                    prepare_in_place_resume(run_dir, force_takeover=True, now_wall=now + 5.0)

    def test_force_takeover_allowed_for_other_host_expired_heartbeat(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "remote_dead_run"
            _build_synthetic_run(run_dir)
            owner_doc = {
                "schema_version": OWNER_SCHEMA,
                "pid": 99999,
                "host": "some-other-host.invalid",
                "boot_id": "other-boot-id",
                "pid_namespace": "other-ns",
                "machine_id": "other-machine",
                "started_at_wall": 1000.0,
                "heartbeat_at_wall": 1400.0,
                "heartbeat_interval_s": 30.0,
                "heartbeat_expiry_intervals": 3,
            }
            (run_dir / OWNER_FILE).write_text(json.dumps(owner_doc) + "\n", encoding="utf-8")
            with mock.patch("multivac_rsi.run_takeover.now_wall", return_value=5000.0):
                # Without force -> refused (other_host_needs_force)
                with self.assertRaises(OwnershipRefused):
                    prepare_in_place_resume(run_dir, force_takeover=False, now_wall=5000.0)
                # With force -> succeeds!
                plan = prepare_in_place_resume(run_dir, force_takeover=True, now_wall=5000.0)
                self.assertEqual(plan["owner_verdict"]["reason"], "forced_takeover")
                self.assertAlmostEqual(plan["paused_wall_s"], 3600.0)

    def test_abandons_pending_writes_ledger_history_reclaims_leases_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "interrupted_run"
            _build_synthetic_run(
                run_dir,
                attempts=[("att-1", 0.6, 1100.0), ("att-2", 0.8, 1200.0)],
                pending_attempt="att-3",
                orphaned_dir_attempt="att-4",
                started_at=1000.0,
            )
            # Check-only must NOT mutate anything on disk
            snap_before = _snapshot_tree(run_dir)
            dry_plan = prepare_in_place_resume(
                run_dir,
                extend_wall_hours=2.0,
                extend_attempts=5,
                now_wall=4800.0,
                resume_episode_id="ep-001",
                check_only=True,
            )
            self.assertTrue(dry_plan["check_only"])
            self.assertEqual(sorted(dry_plan["abandoned_attempts"]), ["att-3", "att-4"])
            self.assertAlmostEqual(dry_plan["paused_wall_s"], 3600.0)
            self.assertEqual(_snapshot_tree(run_dir), snap_before)

            # Execute real prepare_in_place_resume
            plan = prepare_in_place_resume(
                run_dir,
                extend_wall_hours=2.0,
                extend_attempts=5,
                now_wall=4800.0,
                resume_episode_id="ep-001",
                check_only=False,
            )
            self.assertFalse(plan["already_recorded"])
            self.assertEqual(sorted(plan["abandoned_attempts"]), ["att-3", "att-4"])
            self.assertEqual(plan["latest_completed_attempt"], "att-2")
            self.assertAlmostEqual(plan["paused_wall_s"], 3600.0)
            self.assertAlmostEqual(plan["extend_wall_s"], 7200.0)
            self.assertEqual(plan["extend_attempts"], 5)

            # Verify attempt_disposition.jsonl entries have reason="abandoned_on_resume"
            disps = attempt_disposition.latest(run_dir / "heval")
            self.assertEqual(disps["att-3"]["reason"], "abandoned_on_resume")
            self.assertEqual(disps["att-4"]["reason"], "abandoned_on_resume")

            # Verify ledger.jsonl has budget.resume note and Budget.resume replays it cleanly
            adj = resume_adjustments_from_ledger(run_dir / "ledger.jsonl")
            self.assertAlmostEqual(adj["paused_wall_s"], 3600.0)
            self.assertAlmostEqual(adj["extend_wall_s"], 7200.0)
            self.assertEqual(adj["extend_attempts"], 5)

            # Verify control/resume_history.jsonl has run_resumed entry
            hist_lines = [
                json.loads(line)
                for line in (run_dir / RESUME_HISTORY_REL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(hist_lines), 1)
            self.assertEqual(hist_lines[0]["event"], "run_resumed")
            self.assertEqual(hist_lines[0]["resume_episode_id"], "ep-001")

            # Idempotent replay with same resume_episode_id does NOT duplicate ledger or history
            plan2 = prepare_in_place_resume(
                run_dir,
                extend_wall_hours=2.0,
                extend_attempts=5,
                now_wall=4800.0,
                resume_episode_id="ep-001",
                check_only=False,
            )
            self.assertTrue(plan2["already_recorded"])
            hist_lines_after = [
                json.loads(line)
                for line in (run_dir / RESUME_HISTORY_REL).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(hist_lines_after), 1)
            adj2 = resume_adjustments_from_ledger(run_dir / "ledger.jsonl")
            self.assertAlmostEqual(adj2["paused_wall_s"], 3600.0)

    def test_legacy_run_without_owner_requires_force_takeover_and_reclaims_leases(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "legacy_no_owner"
            _build_synthetic_run(run_dir)
            (run_dir / OWNER_FILE).unlink()
            # Without force_takeover -> blocked by no_ownership_record
            with self.assertRaises(ValueError) as ctx:
                prepare_in_place_resume(run_dir, force_takeover=False, now_wall=5000.0)
            self.assertIn("no_ownership_record", str(ctx.exception))

            # Record a held lease and pass a mock reclaim backend with force_takeover=True
            held_dir = run_dir / "control" / "compute_leases" / "open"
            held_dir.mkdir(parents=True, exist_ok=True)
            (held_dir / "lease-dead-1.json").write_text(
                json.dumps({
                    "lease_id": "lease-dead-1",
                    "backend": "fake",
                    "handle": "job-42",
                    "run_id": run_dir.name,
                    "recorded_at_wall": 1050.0,
                }) + "\n",
                encoding="utf-8",
            )

            class _ReclaimBackend:
                reclaim_handles = True
                def __init__(self):
                    self.reclaimed = []
                def reclaim(self, entry):
                    self.reclaimed.append(entry.get("handle"))
                    return True

            backend = _ReclaimBackend()
            plan = prepare_in_place_resume(
                run_dir, force_takeover=True, now_wall=5000.0, reclaim_backend=backend
            )
            self.assertIsNotNone(plan["lease_reclaim"])
            self.assertEqual(plan["lease_reclaim"]["run_id"], run_dir.name)



# ==============================================================================
# 4. create_forked_run & rollback guardrail tests
# ==============================================================================
class TestCreateForkedRunAndGuardrails(unittest.TestCase):
    def test_validate_resume_vs_fork_mode_refuses_in_place_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "source_run"
            _build_synthetic_run(
                run_dir,
                attempts=[("att-1", 0.5, 1100.0), ("att-2", 0.7, 1200.0), ("att-3", 0.9, 1300.0)],
            )
            # In-place resume without after_attempt -> allowed
            info = validate_resume_vs_fork_mode(run_dir)
            self.assertEqual(info["mode"], "in_place_resume")
            self.assertEqual(info["latest_attempt"], "att-3")

            # In-place resume at latest attempt -> allowed
            info_latest = validate_resume_vs_fork_mode(run_dir, after_attempt="att-3")
            self.assertEqual(info_latest["mode"], "in_place_resume")

            # In-place rollback to earlier attempt -> REFUSED with --fork-from / --into instructions!
            with self.assertRaises(ValueError) as ctx:
                validate_resume_vs_fork_mode(run_dir, after_attempt="att-2", target_run_dir=None)
            msg = str(ctx.exception)
            self.assertIn("--fork-from", msg)
            self.assertIn("--into", msg)

            # Fork into same directory -> refused
            with self.assertRaises(ValueError):
                validate_resume_vs_fork_mode(run_dir, after_attempt="att-2", target_run_dir=run_dir)

            # Fork into distinct target -> allowed
            fork_info = validate_resume_vs_fork_mode(
                run_dir, after_attempt="att-2", target_run_dir=Path(td) / "forked_run"
            )
            self.assertEqual(fork_info["mode"], "fork")
            self.assertEqual(fork_info["after_attempt"], "att-2")

    def test_create_forked_run_leaves_source_byte_for_byte_untouched_and_stages_all_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            source_dir = Path(td) / "source_run"
            target_dir = Path(td) / "forked_run"
            _build_synthetic_run(
                source_dir,
                attempts=[
                    ("att-1", 0.50, 1100.0),
                    ("att-2", 0.75, 1200.0),
                    ("att-3", 0.85, 1300.0),
                ],
                pending_attempt="att-4",
                started_at=1000.0,
                wall_s=3600.0,
                max_attempts=10,
                harness="dsh",
                session_id="dsh-sess-7",
                selected_attempt="att-3",
            )
            source_before = _snapshot_tree(source_dir)

            result = create_forked_run(
                source_dir,
                after_attempt="att-2",
                target_run_dir=target_dir,
                config_patch={"agent": {"timeout_s": 999}},
                extend_wall_hours=1.5,
                extend_attempts=4,
                now_wall=5200.0,
            )

            # 1. Source directory MUST be byte-for-byte untouched!
            self.assertEqual(_snapshot_tree(source_dir), source_before)

            # 2. Check return summary & fork_lineage.json
            self.assertEqual(result["kept_attempts"], ["att-1", "att-2"])
            self.assertEqual(result["dropped_attempts"], ["att-3", "att-4"])
            lineage = json.loads((target_dir / FORK_LINEAGE_REL).read_text(encoding="utf-8"))
            self.assertEqual(lineage["schema_version"], FORK_LINEAGE_SCHEMA)
            self.assertEqual(lineage["parent_run_id"], "source_run")
            self.assertEqual(lineage["parent_run_dir"], str(source_dir.resolve()))
            self.assertEqual(lineage["forked_after_attempt"], "att-2")
            self.assertEqual(lineage["forked_at_wall"], 5200.0)
            self.assertEqual(lineage["harness"], "dsh")
            self.assertEqual(lineage["depth"], 1)

            # 3. Check control/run_config.json updated run_dir, config_patch, and extensions
            fork_cfg = json.loads((target_dir / "control" / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(fork_cfg["run_dir"], str(target_dir.resolve()))
            self.assertEqual(fork_cfg["agent"]["timeout_s"], 999)
            self.assertAlmostEqual(fork_cfg["task_setup"]["options"]["overrides"]["budget"]["wall_s"], 3600.0 + 5400.0)
            self.assertEqual(fork_cfg["task_setup"]["options"]["overrides"]["iteration_stop"]["max_attempts"], 14)

            # 4. Check trimmed broker_state.json and copied frozen_candidates & evaluation_runs
            trimmed = json.loads((target_dir / "heval" / "broker_state.json").read_text(encoding="utf-8"))
            self.assertEqual([r["attempt_id"] for r in trimmed["history"]], ["att-1", "att-2"])
            self.assertEqual(trimmed["candidate_evaluations"], {})
            self.assertIsNone(trimmed["selected_attempt_id"])
            # Paths inside broker_state rewritten to target_dir
            self.assertTrue(trimmed["references"]["baseline"]["path"].startswith(str(target_dir.resolve())))
            self.assertTrue((target_dir / "heval" / "frozen_candidates" / "att-1").is_dir())
            self.assertTrue((target_dir / "heval" / "frozen_candidates" / "att-2").is_dir())
            self.assertFalse((target_dir / "heval" / "frozen_candidates" / "att-3").exists())
            self.assertFalse((target_dir / "heval" / "frozen_candidates" / "att-4").exists())
            self.assertTrue((target_dir / "heval" / "evaluation_runs" / "att-1").is_dir())
            self.assertTrue((target_dir / "heval" / "evaluation_runs" / "att-2").is_dir())
            self.assertFalse((target_dir / "heval" / "evaluation_runs" / "att-3").exists())
            self.assertTrue((target_dir / "heval" / "baseline_receipt.json").is_file())
            self.assertTrue((target_dir / "heval" / "practice_carryover" / "att-2.json").is_file())
            self.assertFalse((target_dir / "heval" / "practice_carryover" / "att-3.json").exists())

            # 5. Check ledger prefix cut at att-2 (att-3 LLM charge excluded!) + fresh budget.resume note
            fork_ledger = Ledger(target_dir / "ledger.jsonl", load_existing=True)
            llm_refs = [e.ref for e in fork_ledger.of_kind(LedgerKind.LLM)]
            self.assertEqual(llm_refs, ["turn-att-1", "turn-att-2"])
            # Active wall elapsed at t=5200: 5200 - 1000 - 4000 (paused since att-2@1200) = 200s!
            clocks = _Clocks(wall=5200.0)
            fork_spec = BudgetSpec(wall_s=3600.0 + 5400.0, llm_tokens=10000)
            fork_budget = Budget.resume(fork_spec, fork_ledger, clocks.monotonic, wall_clock=clocks.time)
            self.assertAlmostEqual(fork_budget.paused_wall_s, 4000.0)
            # Zero double-counting of extend_wall_s (already applied in config!)
            self.assertEqual(fork_budget.extended_wall_s, 0.0)
            self.assertAlmostEqual(fork_budget.elapsed_wall_s(), 200.0)
            self.assertAlmostEqual(fork_budget.remaining().wall_s, 9000.0 - 200.0)

            # 6. Check .rsi/ context and fork_checkpoint.json + staged archive
            self.assertTrue((target_dir / "workspace" / ".rsi" / "opening_brief.md").is_file())
            fckpt = json.loads((target_dir / FORK_CHECKPOINT_REL).read_text(encoding="utf-8"))
            self.assertEqual(fckpt["attempt_id"], "att-2")
            self.assertTrue(Path(fckpt["staged_session_archive"]).is_file())

            # 7. Refuses non-empty target directory
            with self.assertRaises(ValueError):
                create_forked_run(source_dir, after_attempt="att-2", target_run_dir=target_dir)

            # 8. Nested fork increments depth to 2!
            target_dir_2 = Path(td) / "forked_run_gen2"
            create_forked_run(target_dir, after_attempt="att-1", target_run_dir=target_dir_2, now_wall=6000.0)
            lineage2 = json.loads((target_dir_2 / FORK_LINEAGE_REL).read_text(encoding="utf-8"))
            self.assertEqual(lineage2["depth"], 2)
            self.assertEqual(lineage2["forked_after_attempt"], "att-1")


# ==============================================================================
# 5. CLI --check-only & flag parsing tests in run_config.main
# ==============================================================================
class TestRunConfigCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = run_config.main(argv)
        out = buf.getvalue().strip()
        return code, json.loads(out) if out else {}

    def test_cli_resume_run_check_only_does_not_mutate(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_cli_resume"
            _build_synthetic_run(run_dir, pending_attempt="att-pending")
            snap_before = _snapshot_tree(run_dir)

            code, report = self._run_cli([
                "--resume-run", str(run_dir),
                "--extend-wall-hours", "3.0",
                "--extend-attempts", "5",
                "--check-only",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(report["ok"])
            self.assertEqual(report["mode"], "resume_check")
            self.assertEqual(report["resume_plan"]["abandoned_attempts"], ["att-pending"])
            self.assertEqual(report["resume_plan"]["extend_attempts"], 5)
            self.assertAlmostEqual(report["resume_plan"]["extend_wall_s"], 10800.0)
            # Disk completely untouched
            self.assertEqual(_snapshot_tree(run_dir), snap_before)

    def test_cli_resume_run_refuses_in_place_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_cli_rollback"
            _build_synthetic_run(
                run_dir,
                attempts=[("att-1", 0.5, 1100.0), ("att-2", 0.8, 1200.0)],
            )
            code, report = self._run_cli([
                "--resume-run", str(run_dir),
                "--after-attempt", "att-1",
                "--check-only",
            ])
            self.assertEqual(code, 2)
            self.assertFalse(report["ok"])
            self.assertIn("--fork-from", report.get("error", ""))

    def test_cli_fork_from_check_only_does_not_create_target_or_touch_source(self):
        with tempfile.TemporaryDirectory() as td:
            source_dir = Path(td) / "src_cli"
            target_dir = Path(td) / "dst_cli"
            _build_synthetic_run(
                source_dir,
                attempts=[("att-1", 0.5, 1100.0), ("att-2", 0.7, 1200.0), ("att-3", 0.9, 1300.0)],
            )
            snap_before = _snapshot_tree(source_dir)

            code, report = self._run_cli([
                "--fork-from", str(source_dir),
                "--after-attempt", "att-2",
                "--into", str(target_dir),
                "--extend-wall-hours", "2",
                "--extend-attempts", "4",
                "--check-only",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(report["ok"])
            self.assertEqual(report["mode"], "fork_check")
            self.assertEqual(report["fork_plan"]["kept_attempts"], ["att-1", "att-2"])
            self.assertEqual(report["fork_plan"]["dropped_attempts"], ["att-3"])
            self.assertFalse(target_dir.exists())
            self.assertEqual(_snapshot_tree(source_dir), snap_before)

    def test_cli_invalid_flag_combinations_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "r"
            _build_synthetic_run(run_dir)
            # Both --resume-run and --fork-from
            code, _ = self._run_cli(["--resume-run", str(run_dir), "--fork-from", str(run_dir), "--check-only"])
            self.assertEqual(code, 2)
            # --fork-from without --into
            code, _ = self._run_cli(["--fork-from", str(run_dir), "--after-attempt", "att-001", "--check-only"])
            self.assertEqual(code, 2)
            # --fork-from without --after-attempt
            code, _ = self._run_cli(["--fork-from", str(run_dir), "--into", str(Path(td) / "x"), "--check-only"])
            self.assertEqual(code, 2)
            # --force-takeover without --resume-run
            code, _ = self._run_cli(["--force-takeover", "--check-only"])
            self.assertEqual(code, 2)

    def test_cli_resume_run_refuses_live_owner_with_exit_1(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "live_cli"
            _build_synthetic_run(run_dir)
            import time as _time
            now = _time.time()
            owner_doc = {
                "schema_version": OWNER_SCHEMA,
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "boot_id": boot_id(),
                "pid_namespace": pid_namespace(),
                "machine_id": machine_id(),
                "pid_start_ticks": process_start_ticks(),
                "started_at_wall": now,
                "heartbeat_at_wall": now,
                "heartbeat_interval_s": 60.0,
                "heartbeat_expiry_intervals": 3,
            }
            (run_dir / OWNER_FILE).write_text(json.dumps(owner_doc) + "\n", encoding="utf-8")
            code, report = self._run_cli(["--resume-run", str(run_dir), "--check-only"])
            self.assertEqual(code, 1)
            self.assertFalse(report["ok"])
            self.assertEqual(report["stop"], "ownership_refused")





class TestBatch90cForkAuthorityRefresh(unittest.TestCase):
    def test_refresh_forked_authority_updates_only_evaluator_fingerprint(self) -> None:
        from unittest.mock import patch
        from types import SimpleNamespace
        from multivac_rsi.run_authority import RunAuthority, bind_run_authority
        from multivac_rsi.run_fork import refresh_forked_authority

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)
            (run_dir / "control" / "run_config.json").write_text("{}", encoding="utf-8")

            old_cfg = {
                "task_spec": {"run_id": "run-1", "task_id": "task-1", "budget": {"wall_s": 100}},
                "run_intent": {
                    "run_id": "run-1",
                    "task_id": "task-1",
                    "evaluation": {
                        "evaluator_runtime": {"fingerprint": "layer@sha256:old", "timeout_s": 60}
                    },
                },
            }
            old_auth = RunAuthority(old_cfg).document()

            fake_prepared = SimpleNamespace(
                host=SimpleNamespace(
                    run_intent=SimpleNamespace(
                        to_dict=lambda: {
                            "evaluation": {
                                "evaluator_runtime": {"fingerprint": "layer@sha256:new", "timeout_s": 60}
                            }
                        }
                    )
                )
            )
            fake_cfg = SimpleNamespace(
                check=lambda: SimpleNamespace(),
                task_setup=None,
                task_setup_options={},
                child_control=None,
                package=None,
                observation_preflight=lambda _pkg: (None, None),
            )
            with patch("multivac_rsi.run_config.RunConfig.load", return_value=fake_cfg), \
                 patch("multivac_rsi.task_setup.DefaultTaskSetup.prepare_package", return_value=fake_prepared):
                refreshed = refresh_forked_authority(run_dir, old_auth)

            self.assertEqual(
                refreshed["configuration"]["run_intent"]["evaluation"]["evaluator_runtime"]["fingerprint"],
                "layer@sha256:new",
            )
            self.assertEqual(refreshed["configuration"]["task_spec"], old_cfg["task_spec"])
            self.assertNotEqual(refreshed["sha256"], old_auth["sha256"])

            (run_dir / "control" / "authority.json").write_text(
                json.dumps(refreshed, indent=2) + "\n", encoding="utf-8"
            )
            expected = RunAuthority(refreshed["configuration"])
            bind_run_authority(run_dir, expected, resume=True)

    def test_fork_layer_chain_rebinds_wrapper_source_and_overlay_control_host(self) -> None:
        from unittest.mock import patch
        from multivac_rsi.child_runs import fork_layer_chain

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src-run"
            dst = root / "dst-run"
            child_wrapper = src / "children" / "l001-abc123"
            child_run = child_wrapper / "run"
            for d in (src, child_run):
                (d / "control").mkdir(parents=True)
                (d / "workspace" / ".rsi").mkdir(parents=True)
                (d / "control" / "run_config.json").write_text(
                    json.dumps({"run_dir": str(d), "agent": {"worker": {"gate": {"advertise_host": "10.0.0.1"}}}}),
                    encoding="utf-8",
                )
            (child_run / "heval").mkdir(parents=True, exist_ok=True)
            (child_run / "heval" / "broker_state.json").write_text(
                json.dumps({"attempts": {"att-1": {"attempt_id": "att-1", "status": "completed"}}}),
                encoding="utf-8",
            )
            (child_wrapper / "child.json").write_text(
                json.dumps({"child_id": "l001-abc123", "state": "running", "run_dir": str(child_run)}),
                encoding="utf-8",
            )
            (child_wrapper / "source.json").write_text(
                json.dumps({"agent": {"worker": {"gate": {"advertise_host": "10.0.0.1"}}}}),
                encoding="utf-8",
            )
            (child_wrapper / "overlay.json").write_text(
                json.dumps({"agent": {"driver_transport": {"advertise_host": "10.0.0.1"}}}),
                encoding="utf-8",
            )

            def fake_leaf(leaf_src, *, after_attempt, target_run_dir, now_wall):
                (Path(target_run_dir) / "control").mkdir(parents=True, exist_ok=True)
                return {"ok": True}

            with patch("multivac_rsi.run_fork._local_site_control_host", return_value="192.0.2.77"):
                fork_layer_chain(src, target_root=dst, after_attempt="att-1", fork_leaf_fn=fake_leaf)

            dst_wrapper = dst / "children" / "l001-abc123"
            src_rebound = json.loads((dst_wrapper / "source.json").read_text(encoding="utf-8"))
            ov_rebound = json.loads((dst_wrapper / "overlay.json").read_text(encoding="utf-8"))
            self.assertEqual(src_rebound["agent"]["worker"]["gate"]["advertise_host"], "192.0.2.77")
            self.assertEqual(ov_rebound["agent"]["driver_transport"]["advertise_host"], "192.0.2.77")



    def test_restore_agent_allows_run_fork_resume_without_plugin_supports_resume(self) -> None:
        from types import SimpleNamespace
        from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            stage_rsi = run_dir / "agent_stage" / ".rsi"
            stage_rsi.mkdir(parents=True)
            for name in ("opening_brief.md", "run_intent.json", "inventory.json", "submission_workspace.json"):
                (stage_rsi / name).write_text("{}", encoding="utf-8")
            (run_dir / "control" / "task").mkdir(parents=True)

            setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
            setup.plugin = SimpleNamespace(supports_resume=False)
            setup.context = SimpleNamespace()
            setup.actions_config = None

            host = SimpleNamespace(resumed=True, run_dir=run_dir)
            pkg = SimpleNamespace()

            # Legacy weights-resume default remains strict.
            with self.assertRaises(ValueError):
                setup.restore_agent(host, pkg)

            # Explicit --resume-run / --fork-from path succeeds and returns retained stage.
            stage = setup.restore_agent(host, pkg, require_plugin_resume=False)
            self.assertEqual(stage, run_dir / "agent_stage")
            self.assertTrue(setup.context.resume)



    def test_rebind_runtime_source_root_updates_nested_worker_roots(self) -> None:
        from multivac_rsi.run_fork import rebind_runtime_source_root

        cfg = {
            "agent": {"worker": {"runtime_source_root": "/old/platform-snapshot-1111111"}},
            "task_setup": {
                "options": {
                    "evaluation": {
                        "options": {
                            "base_patch": [
                                {"agent": {"worker": {"runtime_source_root": "/old/platform-snapshot-1111111"}}}
                            ]
                        }
                    }
                }
            },
        }
        rebound = rebind_runtime_source_root(cfg, target_source_root="/new/wt-integ")
        self.assertEqual(rebound["agent"]["worker"]["runtime_source_root"], "/new/wt-integ")
        self.assertEqual(
            rebound["task_setup"]["options"]["evaluation"]["options"]["base_patch"][0]["agent"]["worker"]["runtime_source_root"],
            "/new/wt-integ",
        )
        self.assertEqual(cfg["agent"]["worker"]["runtime_source_root"], "/old/platform-snapshot-1111111")



    def test_stage_workspace_overwrites_readonly_frozen_candidate_twice(self) -> None:
        from multivac_rsi.run_fork import _stage_workspace_without_rsi

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            snap = root / "snap"
            (snap / "solver").mkdir(parents=True)
            f = snap / "solver" / "main.py"
            f.write_text("print(1)\n", encoding="utf-8")
            f.chmod(0o444)
            (snap / "solver").chmod(0o555)
            ws = root / "ws"
            ws.mkdir()
            try:
                r1 = _stage_workspace_without_rsi(ws, frozen_candidate=snap, source_root=root)
                self.assertEqual(r1["source"], "frozen_candidate")
                # Second staging (e.g. L0 in-place resume after fork) must not raise PermissionError
                # and staged workspace files must remain user-writable.
                r2 = _stage_workspace_without_rsi(ws, frozen_candidate=snap, source_root=root)
                self.assertEqual(r2["source"], "frozen_candidate")
                staged_f = ws / "workspace" / "solver" / "main.py"
                self.assertTrue(bool(staged_f.stat().st_mode & 0o200))
                staged_f.write_text("print(2)\n", encoding="utf-8")
            finally:
                (snap / "solver").chmod(0o755)
                f.chmod(0o644)



    def test_restore_agent_binds_retained_solver_checker_private_dir_for_legacy_plugin(self) -> None:
        from types import SimpleNamespace
        from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            stage_rsi = run_dir / "agent_stage" / ".rsi"
            stage_rsi.mkdir(parents=True)
            for name in ("opening_brief.md", "run_intent.json", "inventory.json", "submission_workspace.json"):
                (stage_rsi / name).write_text("{}", encoding="utf-8")
            sc_dir = run_dir / "control" / "task" / "solver_checker"
            sc_dir.mkdir(parents=True)

            setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
            setup.plugin = SimpleNamespace(supports_resume=False)
            setup.context = SimpleNamespace()
            setup.actions_config = None
            host = SimpleNamespace(resumed=True, run_dir=run_dir)

            setup.restore_agent(host, SimpleNamespace(), require_plugin_resume=False)
            self.assertEqual(setup.plugin.private, sc_dir)

    def test_child_finish_reaps_resumed_child_without_ledger_integrity_conflict(self) -> None:
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        from multivac_rsi.budget import Budget, BudgetSpec, Ledger, LedgerKind
        from multivac_rsi.child_runs import ChildRunService

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            ledger = Ledger(run_dir / "ledger.jsonl")
            budget = Budget(BudgetSpec(wall_s=3600.0, gpu_s=100.0), ledger)
            # Episode 1 already charged cumulative 1.5 gpu_s and 100 tokens
            budget.charge_child("child:l001-abc123", gpu_s=1.5, tokens=100, wall_s=5.0,
                                data={"purpose": "layer", "returncode": 1, "state": "failed"})

            child_root = run_dir / "children" / "l001-abc123"
            child_run_dir = child_root / "run"
            sock_dir = run_dir / "sock_tmp"
            child_run_dir.mkdir(parents=True)
            sock_dir.mkdir(parents=True)

            events = []
            host = SimpleNamespace(
                budget=budget,
                ledger=ledger,
                trajectory_journal=lambda: SimpleNamespace(append=lambda *a, **kw: events.append((a, kw))),
            )
            svc = ChildRunService.__new__(ChildRunService)
            svc.host = host
            svc._lock = threading.Lock()
            svc._write = lambda *a, **kw: None

            child = SimpleNamespace(
                id="l001-abc123",
                purpose="layer",
                root=child_root,
                run_dir=child_run_dir,
                socket=str(sock_dir / "control.sock"),
                started_at=1000.0,
                ended_at=None,
                returncode=None,
                state="running",
                result={},
                result_file_missing=False, stop_requested=False,
                usage={"gpu_s": 0.0, "tokens": 0},
                done=threading.Event(),
                record=lambda: {},
            )
            # Episode 2 cumulative child usage is 4.0 gpu_s and 350 tokens (+2.5 gpu_s, +250 tokens delta)
            with patch("multivac_rsi.child_runs._child_usage", return_value={"gpu_s": 4.0, "tokens": 350}):
                svc._finish(child, 0)

            child_entries = list(ledger.of_kind(LedgerKind.CHILD_RUN))
            self.assertEqual(len(child_entries), 2)
            self.assertAlmostEqual(sum(float(e.gpu_s or 0.0) for e in child_entries), 4.0)
            self.assertEqual(sum(int(e.tokens or 0) for e in child_entries), 350)
            self.assertTrue(child.done.is_set())



    def test_rebind_forked_evaluation_backend_states_rewrites_and_resigns_valid_state(self) -> None:
        from multivac_rsi.evaluation_backend import (
            evaluation_state_digest,
            evaluation_state_matches_digest,
        )
        from multivac_rsi.run_fork import _rebind_forked_evaluation_backend_states

        with tempfile.TemporaryDirectory() as td:
            heval = Path(td) / "new_run" / "heval"
            ev_dir = heval / "evaluation_runs" / "ref-001"
            ev_dir.mkdir(parents=True)
            old_prefix = str(Path(td) / "old_run")
            new_prefix = str(Path(td) / "new_run")
            body = {
                "id": "eval-1",
                "backend": "stub",
                "run_dir": f"{old_prefix}/heval/evaluation_runs/ref-001",
                "receipt": {"artifact": f"{old_prefix}/heval/evaluation_runs/ref-001/receipt.json"},
                "state": "completed",
            }
            body["sha256"] = evaluation_state_digest(body)
            (ev_dir / "backend_state.json").write_text(json.dumps(body), encoding="utf-8")
            (ev_dir / "receipt.json").write_text(
                json.dumps({"artifact": f"{old_prefix}/heval/evaluation_runs/ref-001/receipt.json"}),
                encoding="utf-8",
            )

            count = _rebind_forked_evaluation_backend_states(heval, (old_prefix,), new_prefix)
            self.assertEqual(count, 1)
            rebound = json.loads((ev_dir / "backend_state.json").read_text(encoding="utf-8"))
            self.assertTrue(evaluation_state_matches_digest(rebound))
            self.assertEqual(rebound["run_dir"], f"{new_prefix}/heval/evaluation_runs/ref-001")
            self.assertEqual(
                rebound["receipt"]["artifact"],
                f"{new_prefix}/heval/evaluation_runs/ref-001/receipt.json",
            )
            rebound_r = json.loads((ev_dir / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(
                rebound_r["artifact"],
                f"{new_prefix}/heval/evaluation_runs/ref-001/receipt.json",
            )

            # Tampered state must fail closed (never re-sign corrupted state).
            rebound["state"] = "tampered"
            (ev_dir / "backend_state.json").write_text(json.dumps(rebound), encoding="utf-8")
            with self.assertRaises(ValueError):
                _rebind_forked_evaluation_backend_states(heval, (new_prefix,), old_prefix)



    def test_has_retained_startup_distinguishes_fresh_fork_from_in_place_resume(self) -> None:
        from multivac_rsi.operation_startup import has_retained_startup

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "control").mkdir(parents=True)
            # Without fork_lineage.json, missing training_startup stays strict (returns True -> fails closed).
            self.assertTrue(has_retained_startup(run_dir, "training"))
            # On a fresh fork (fork_lineage.json present, training_startup not yet created), returns False.
            (run_dir / "control" / "fork_lineage.json").write_text("{}", encoding="utf-8")
            self.assertFalse(has_retained_startup(run_dir, "training"))
            self.assertFalse(has_retained_startup(run_dir, "inference"))
            # Once bound on the forked run, subsequent resumes return True (strict restore).
            (run_dir / "control" / "training_startup").mkdir()
            self.assertTrue(has_retained_startup(run_dir, "training"))



    def test_extract_cli_run_dirs_handles_fork_into_and_resume_run(self):
        from multivac_rsi.storage import _extract_cli_run_dirs

        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            a = cwd / "forked_a"
            b = cwd / "forked_b"
            c = cwd / "resumed_c"
            d = cwd / "resumed_d"
            argv = [
                b"python",
                b"-m",
                b"multivac_rsi.run_config",
                b"--fork-from",
                b"parent_run",
                b"--into",
                b"forked_a",
                f"--into={b}".encode(),
                b"--resume-run",
                b"resumed_c",
                f"--resume-run={d}".encode(),
            ]
            got = _extract_cli_run_dirs(argv, cwd)
            self.assertEqual(got, {a.resolve(), b.resolve(), c.resolve(), d.resolve()})

    def test_owner_live_runs_and_catalog_include_cross_host_fresh_heartbeat(self):
        import time
        from multivac_rsi.run_facts import list_facts, owner_live_runs
        from multivac_rsi.run_takeover import SCHEMA as OWNER_SCHEMA
        from multivac_rsi.runs_web import Catalog, overview

        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            store = Path(tmp) / "store"
            runs_root.mkdir()
            store.mkdir()

            def _make_run(name: str, owner_payload: dict | None, *, finished: bool = False) -> Path:
                r = runs_root / name
                (r / "control").mkdir(parents=True)
                (r / "monitor_trajectory.jsonl").write_text(
                    json.dumps({"ts": "2026-12-07T10:00:00Z", "event": "agent_session_start",
                                "harness": "codex", "driver_model": "gpt-6.2"}) + "\n",
                    encoding="utf-8",
                )
                if finished:
                    (r / "control" / "monitor_result.json").write_text(
                        json.dumps({"ok": True, "stop": "completed"}), encoding="utf-8"
                    )
                if owner_payload is not None:
                    (r / "control" / "owner.json").write_text(
                        json.dumps(owner_payload), encoding="utf-8"
                    )
                return r

            now = time.time()
            remote_live = _make_run(
                "remote-live",
                {
                    "schema_version": OWNER_SCHEMA,
                    "host": "other-host-peer",
                    "machine_id": "other-machine-id",
                    "boot_id": "other-boot-id",
                    "pid_namespace": "pid:[999999]",
                    "pid": 12345,
                    "started_at_wall": now - 60.0,
                    "heartbeat_at_wall": now - 5.0,
                    "heartbeat_interval_s": 30.0,
                    "heartbeat_expiry_intervals": 3,
                },
            )
            _make_run(
                "remote-released",
                {
                    "schema_version": OWNER_SCHEMA,
                    "host": "other-host-peer",
                    "machine_id": "other-machine-id",
                    "boot_id": "other-boot-id",
                    "pid_namespace": "pid:[999999]",
                    "pid": 12346,
                    "started_at_wall": now - 60.0,
                    "heartbeat_at_wall": now - 5.0,
                    "released_at_wall": now - 1.0,
                    "heartbeat_interval_s": 30.0,
                    "heartbeat_expiry_intervals": 3,
                },
            )
            _make_run(
                "remote-expired",
                {
                    "schema_version": OWNER_SCHEMA,
                    "host": "other-host-peer",
                    "machine_id": "other-machine-id",
                    "boot_id": "other-boot-id",
                    "pid_namespace": "pid:[999999]",
                    "pid": 12347,
                    "started_at_wall": now - 600.0,
                    "heartbeat_at_wall": now - 300.0,
                    "heartbeat_interval_s": 30.0,
                    "heartbeat_expiry_intervals": 3,
                },
            )
            _make_run(
                "remote-finished",
                {
                    "schema_version": OWNER_SCHEMA,
                    "host": "other-host-peer",
                    "machine_id": "other-machine-id",
                    "boot_id": "other-boot-id",
                    "pid_namespace": "pid:[999999]",
                    "pid": 12348,
                    "started_at_wall": now - 60.0,
                    "heartbeat_at_wall": now - 5.0,
                    "heartbeat_interval_s": 30.0,
                    "heartbeat_expiry_intervals": 3,
                },
                finished=True,
            )

            facts = list_facts(runs_root)
            owned = owner_live_runs(facts)
            self.assertEqual(owned, {remote_live.resolve()})

            cat = Catalog(runs_root, store)
            ov = overview(cat)
            self.assertEqual(ov["counts"]["running"], 1)
            self.assertEqual([c.get("run") or c.get("name") for c in ov["running"]], ["remote-live"])


    def test_zstd_compress_dsh_session_puts_single_header_line_in_first_frame(self):
        import ctypes
        from multivac_rsi.runner.native_checkpoint import zstd_compress_dsh_session
        from multivac_rsi.runner.trace_evidence import _decode, _zstd_library

        header = '{"type":"session","version":3,"id":"s1","createdAt":1,"cwd":"/workspace"}\n'
        body = '{"type":"user","seq":1,"text":"hi"}\n{"type":"assistant","seq":2,"text":"ok"}\n'
        raw = (header + body).encode("utf-8")
        compressed = zstd_compress_dsh_session(raw)
        lib = _zstd_library()
        lib.ZSTD_findFrameCompressedSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_findFrameCompressedSize.restype = ctypes.c_size_t
        f0 = int(lib.ZSTD_findFrameCompressedSize(compressed, len(compressed)))
        self.assertGreater(f0, 0)
        self.assertLess(f0, len(compressed))
        self.assertEqual(_decode(compressed[:f0], "zstd_jsonl", 4096), header.encode("utf-8"))
        self.assertEqual(_decode(compressed, "zstd_jsonl", 4096), raw)

    def test_canonical_codex_rollout_rel_path_preserves_or_derives_canonical_name(self):
        from multivac_rsi.attempt_checkpoint import _canonical_codex_rollout_rel_path

        tid = "01a247be-2cbe-7f52-b2f8-f02c5034fe22"
        self.assertEqual(
            _canonical_codex_rollout_rel_path(
                f"native/rollout-2026-12-05T19-46-15-{tid}.jsonl", tid, b""
            ),
            f"sessions/2026/12/05/rollout-2026-12-05T19-46-15-{tid}.jsonl",
        )
        raw = json.dumps({"timestamp": "2026-12-06T08:15:30.123Z", "type": "session_meta"}).encode() + b"\n"
        self.assertEqual(
            _canonical_codex_rollout_rel_path("native/custom.jsonl", tid, raw),
            f"sessions/2026/12/06/rollout-2026-12-06T08-15-30-{tid}.jsonl",
        )


    def test_truncate_dsh_synthesizes_canonical_turn_end_with_time_and_reason(self):
        from multivac_rsi.attempt_checkpoint import _truncate_dsh

        rows = [
            {"type": "session", "version": 3, "id": "s1", "createdAt": 1796519600000, "cwd": "/workspace"},
            {"type": "turn/start", "seq": 0, "time": 1796519600100, "data": {"turn": 2}},
            {"type": "tool/call", "seq": 1, "time": 1796519600200, "data": {"turn": 2, "step": 1, "callId": "c1", "name": "bash", "arguments": "{}"}},
            {"type": "tool/result", "seq": 2, "time": 1796519600500, "data": {"turn": 2, "step": 1, "message": {"source": {"kind": "tool", "callId": "c1"}, "content": [{"type": "tool-result", "toolCallId": "c1", "content": [{"type": "text", "text": "{\"attempt_id\": \"eval-3\"}"}]}]}}},
            {"type": "step/end", "seq": 3, "time": 1796519600600, "data": {"turn": 2, "step": 1}},
            {"type": "tool/call", "seq": 4, "time": 1796519600900, "data": {"turn": 2, "step": 2, "callId": "c2", "name": "bash", "arguments": "{}"}},
        ]
        kept, meta = _truncate_dsh(rows, "eval-3")
        self.assertTrue(meta["synthesized_turn_end"])
        end_row = kept[-1]
        self.assertEqual(end_row["type"], "turn/end")
        self.assertEqual(end_row["time"], 1796519600601)
        self.assertEqual(end_row["data"], {"turn": 2, "reason": {"kind": "completed"}})


    def test_layer_link_reattach_sync_rounds_prevents_stale_round_rehold_on_resume(self):
        from multivac_rsi.layer_link import AgentProfile, LayerLink

        class _Journal:
            def append(self, *args, **kwargs):
                pass

        class _Host:
            def __init__(self, run_dir):
                self.run_dir = run_dir
                self._j = _Journal()

            def trajectory_journal(self):
                return self._j

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "l0"
            run_dir.mkdir()
            host = _Host(run_dir)
            link = LayerLink(host, AgentProfile(host, "codex", None), index=0)
            link.rounds_source = lambda: [{"round": 1}, {"round": 2}, {"round": 3}]
            self.assertEqual(link.released_round, 0)
            link.reattach(reset_driver=True, sync_rounds=True)
            self.assertEqual(link.released_round, 3)
            self.assertIsNone(link.boundary)


    def test_retire_stale_reference_evaluations_on_fingerprint_change(self):
        from multivac_rsi.run_fork import _retire_stale_reference_evaluations

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "forked"
            heval = run_dir / "heval"
            old_dir = heval / "evaluation_runs" / "ref-old"
            cur_dir = heval / "evaluation_runs" / "ref-cur"
            old_dir.mkdir(parents=True)
            cur_dir.mkdir(parents=True)
            (old_dir / "receipt.json").write_text(
                json.dumps({"evaluator_fingerprint": "solver-checker@sha256:oldfp"}), encoding="utf-8"
            )
            (cur_dir / "receipt.json").write_text(
                json.dumps({"evaluator_fingerprint": "solver-checker@sha256:newfp"}), encoding="utf-8"
            )
            broker_state = {
                "schema": "multivac_rsi.eval_broker_state.v2", "schema_version": "multivac_rsi.eval_broker_state.v2",
                "references": {
                    "baseline-solver": {"path": "x", "candidate_sha256": "a" * 64, "attempt_id": "ref-old"},
                    "other-ref": {"path": "y", "candidate_sha256": "b" * 64, "attempt_id": "ref-cur"},
                },
                "reference_evaluations": {
                    "ref-old": {
                        "reference_id": "baseline-solver",
                        "candidate_sha256": "a" * 64,
                        "handle": {"id": "e1", "backend": "solver_checker", "run_dir": str(old_dir)},
                    },
                    "ref-cur": {
                        "reference_id": "other-ref",
                        "candidate_sha256": "b" * 64,
                        "handle": {"id": "e2", "backend": "solver_checker", "run_dir": str(cur_dir)},
                    },
                },
                "reference_failures": {"baseline-solver": {"count": 1}},
                "retired_reference_attempts": [],
            }
            (heval / "broker_state.json").write_text(json.dumps(broker_state), encoding="utf-8")

            retired = _retire_stale_reference_evaluations(run_dir, "solver-checker@sha256:newfp")
            self.assertEqual(retired, ["ref-old"])
            updated = json.loads((heval / "broker_state.json").read_text(encoding="utf-8"))
            self.assertIsNone(updated["references"]["baseline-solver"]["attempt_id"])
            self.assertEqual(updated["references"]["other-ref"]["attempt_id"], "ref-cur")
            self.assertNotIn("ref-old", updated["reference_evaluations"])
            self.assertIn("ref-cur", updated["reference_evaluations"])
            self.assertIn("ref-old", updated["retired_reference_attempts"])
            self.assertNotIn("baseline-solver", updated["reference_failures"])


    def test_fork_run_preserves_full_agent_stage_public_assets_like_dev(self):
        from multivac_rsi.run_fork import create_forked_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src_run"
            dst = root / "dst_run"
            (src / "control").mkdir(parents=True)
            (src / "heval" / "frozen_candidates" / "att-1").mkdir(parents=True)
            (src / "agent_stage" / ".rsi").mkdir(parents=True)
            (src / "agent_stage" / "dev" / "checker").mkdir(parents=True)
            (src / "workspace" / ".rsi").mkdir(parents=True)
            (src / "agent_stage" / ".rsi" / "opening_brief.md").write_text("brief\n", encoding="utf-8")
            (src / "agent_stage" / "dev" / "checker" / "verify.py").write_text("print('ok')\n", encoding="utf-8")
            (src / "control" / "run_config.json").write_text(
                json.dumps({"run_dir": str(src), "agent": {"harness": "codex", "session_id": "s1"}}),
                encoding="utf-8",
            )
            (src / "heval" / "broker_state.json").write_text(
                json.dumps({
                    "schema": "multivac_rsi.eval_broker_state.v2", "schema_version": "multivac_rsi.eval_broker_state.v2",
                    "started_at_wall": 1.0,
                    "saw_last_result": True,
                    "history": [{
                        "attempt_id": "att-1", "kind": "solver_program",
                        "payload_sha256": "a" * 64, "saw_last_result": True,
                        "rationale": "r1", "changed_surface": "solver",
                        "answers": {}, "candidate_ref": None, "payload_path": None,
                    }],
                    "last_result": {"attempt_id": "att-1", "aggregate": 1.0},
                    "scores": {"att-1": 1.0},
                    "selected_attempt_id": None,
                    "target_attempt_id": None,
                    "references": {},
                    "reference_evaluations": {},
                    "candidate_evaluations": {},
                    "submission_outcomes": {"att-1": "completed"},
                    "reference_failures": {},
                    "research_stopped": None,
                    "retired_reference_attempts": [],
                }),
                encoding="utf-8",
            )
            (src / "monitor_trajectory.jsonl").write_text(
                json.dumps({"ts": "2026-12-05T00:00:00Z", "event": "agent_session_start", "harness": "codex", "session_id": "s1"}) + "\n",
                encoding="utf-8",
            )

            create_forked_run(src, after_attempt="att-1", target_run_dir=dst)
            self.assertTrue((dst / "agent_stage" / "dev" / "checker" / "verify.py").is_file())
            self.assertEqual(
                (dst / "agent_stage" / "dev" / "checker" / "verify.py").read_text(encoding="utf-8"),
                "print('ok')\n",
            )

    def test_resumed_parent_auto_resumes_retained_accounting_subhost(self):
        import sys
        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from conftest import make_task
        from fakes import FakeGpuBackend
        from multivac_rsi.host import Host
        from multivac_rsi.run_authority import RunAuthorityError

        with tempfile.TemporaryDirectory() as td:
            root_dir = Path(td) / "root"
            sub_dir = root_dir / "container_host"
            task = make_task(strict=False, train_gpu=1)
            root = Host.create(task, FakeGpuBackend(), root_dir)
            child = Host.create(task, FakeGpuBackend(), sub_dir, accounting_host=root)
            child.budget.charge_tokens(11, charge_id="sub-call")
            child.close()
            root.close()

            # A resumed parent seamlessly resumes its retained accounting sub-host
            # even when evaluator plugins call Host.create(..., accounting_host=parent)
            # without explicitly forwarding resume=True.
            resumed_root = Host.create(task, FakeGpuBackend(), root_dir, resume=True)
            resumed_child = Host.create(task, FakeGpuBackend(), sub_dir, accounting_host=resumed_root)
            try:
                self.assertTrue(resumed_child.resumed)
                self.assertIs(resumed_child.budget, resumed_root.budget)
                # Fresh (non-resumed) sibling directory still refused if pre-populated without matching binding.
                bad_dir = root_dir / "tampered_host"
                (bad_dir / "control").mkdir(parents=True)
                (bad_dir / "control" / "execution_accounting.json").write_text(
                    json.dumps({"root_authority_sha256": "wrong"}) + "\n", encoding="utf-8"
                )
                (bad_dir / "control" / "authority.json").write_text("{}", encoding="utf-8")
                with self.assertRaises(RunAuthorityError):
                    Host.create(task, FakeGpuBackend(), bad_dir, accounting_host=resumed_root)
            finally:
                resumed_child.close()
                resumed_root.close()

    def test_fresh_parent_still_refuses_existing_accounting_subhost_without_resume(self):
        import sys
        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from conftest import make_task
        from fakes import FakeGpuBackend
        from multivac_rsi.host import Host
        from multivac_rsi.run_authority import RunAuthorityError

        with tempfile.TemporaryDirectory() as td:
            root_dir = Path(td) / "root"
            sub_dir = root_dir / "container_host"
            task = make_task(strict=False, train_gpu=1)
            root = Host.create(task, FakeGpuBackend(), root_dir)
            child = Host.create(task, FakeGpuBackend(), sub_dir, accounting_host=root)
            child.close()
            try:
                with self.assertRaises(RunAuthorityError):
                    Host.create(task, FakeGpuBackend(), sub_dir, accounting_host=root)
            finally:
                root.close()

    def test_owner_live_runs_includes_resumed_run_with_stale_monitor_result(self):
        import time
        from multivac_rsi.run_facts import list_facts, owner_live_runs

        with tempfile.TemporaryDirectory() as td:
            runs_root = Path(td)
            run_dir = runs_root / 'resumed-wcw'
            ctrl = run_dir / 'control'
            ctrl.mkdir(parents=True)
            (ctrl / 'monitor_result.json').write_text(
                json.dumps({'ok': False, 'stop': 'task_finalization_failed'}),
                encoding='utf-8',
            )
            (ctrl / 'resume_history.jsonl').write_text(
                json.dumps({'event': 'run_resumed', 'resumed_at_wall': time.time() + 10.0}) + '\n',
                encoding='utf-8',
            )
            (ctrl / 'owner.json').write_text(
                json.dumps({
                    'schema_version': 'multivac_rsi.run_owner.v1',
                    'host': 'remote-other-host',
                    'machine_id': 'other-machine',
                    'boot_id': 'other-boot',
                    'pid': 424242,
                    'started_at_wall': time.time() + 10.0, 'heartbeat_at_wall': time.time() + 10.0,
                    'heartbeat_interval_s': 30.0,
                    'heartbeat_expiry_intervals': 3,
                }),
                encoding='utf-8',
            )
            facts = list_facts(runs_root)
            live = owner_live_runs(facts)
            self.assertIn(run_dir.resolve(), live)

if __name__ == "__main__":
    unittest.main()
