"""Full-stack live E2E regression test over real Host, AgentGate Unix socket, and agent_cli subprocesses."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import Requester
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.host import Host
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.loop_operations.parallel import wave_parallel
from multivac_rsi.loop_structure import Position
from multivac_rsi.memory_store import MemoryAction, MemoryStore
from multivac_rsi.monitor import Monitor, TrajectoryJournal
from multivac_rsi.outcome_classes import summarize as build_outcome_record
from multivac_rsi.parallel_runtime import GlobalConcurrencyPool
from multivac_rsi.runner.driver_errors import is_session_latch_refusal_text
from multivac_rsi.spec import (
    BudgetSpec,
    ComputeMode,
    FeedbackGranularity,
    TaskSpec,
    dev_open_role_table,
)
from multivac_rsi.verify import VerifyAction, VerifyService

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(sock_path: Path, *args: str) -> dict[str, Any]:
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "RSI_AGENT_GATE": str(sock_path),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "multivac_rsi.agent_cli", "--raw", *args],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CLI {args} rc={proc.returncode}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    raw = json.loads(proc.stdout)
    if isinstance(raw, dict) and raw.get("ok") is False:
        raise RuntimeError(f"CLI {args} error: {raw}")
    return raw.get("result", raw) if isinstance(raw, dict) and "result" in raw else raw


class _DiskArtifactAdapter:
    def __init__(self, run_dir: Path) -> None:
        self.root = run_dir / "heval" / "frozen_candidates"
        self.root.mkdir(parents=True, exist_ok=True)
        self._n = 0

    def freeze(self, path: Path, metadata: Any = None) -> dict[str, Any]:
        self._n += 1
        src = Path(path)
        dst = self.root / f"snap_{self._n}" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        return {"frozen_path": str(dst), "artifact": {"sha256": sha, "path": str(dst)}, "metadata": dict(metadata or {})}

    def restore(self, descriptor: str, destination: Any = None) -> str:
        src = Path(json.loads(descriptor)["path"])
        if destination is None:
            return str(src)
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)


class _E2EAdapter:
    name = "e2e_single_lease_adapter"
    supports_internal_repeats = True

    def __init__(self) -> None:
        self.calls: list[int] = []

    def prepare(self, target: dict[str, Any], *, run_dir: Any = None) -> None:
        return None

    def score(self, candidate: Any, target: dict[str, Any], *, run_dir: Path) -> EvaluationReceipt:
        ctx = target.get("execution_context") or {}
        repeats = int(ctx.get("repeats_per_task") or 1)
        self.calls.append(repeats)
        raw_path = json.loads(str(candidate)).get("path") if str(candidate).startswith("{") else str(candidate)
        code = Path(raw_path).read_text(encoding="utf-8")
        base = 0.92 if "92" in code else (0.80 if "80" in code else 0.60)
        offsets = [-0.02, 0.0, 0.02]
        reps = [round(base + offsets[i % len(offsets)], 4) for i in range(max(1, repeats))]
        mean_score = sum(reps) / len(reps)
        rpath = Path(run_dir) / f"receipt-{len(self.calls)}.json"
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps({"score": mean_score}), encoding="utf-8")
        outcomes = build_outcome_record(
            {"t1": "scored", "t2": "scored", "t3": "rejected", "t4": "timeout", "t5": "error"},
            {"t1": base, "t2": base},
        )
        return EvaluationReceipt(
            self.name,
            "fp-e2e",
            str(ctx.get("candidate_sha256") or ""),
            {"score": mean_score},
            str(rpath),
            {
                "replicate_scores": reps,
                "outcomes": outcomes,
                "scored_mean": mean_score,
                "diagnostics": {
                    "failure_buckets": {"timeout_large": 1},
                    "proof_certificate_status": "not_attempted",
                    "secret_internal_leak": "MUST_NOT_LEAK",
                },
            },
        )

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: dict[str, Any]) -> dict[str, Any]:
        names = set(policy.get("metrics") or ())
        out: dict[str, Any] = {"metrics": {k: v for k, v in receipt.metrics.items() if k in names}}
        if isinstance(receipt.metadata, dict):
            out["diagnostics"] = receipt.metadata.get("diagnostics")
            out["scored_mean"] = receipt.metadata.get("scored_mean")
            out["replicates"] = receipt.metadata.get("replicate_scores")
        return out


def test_v03_fullstack_real_socket_cli_and_parallel_wave(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    spec = TaskSpec(
        task_id="v03-e2e",
        run_id="v03-e2e-run",
        goal="E2E verify v03",
        domain="verification",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=3600, gpu_s=1000, llm_tokens=1_000_000, lease_count=50, max_concurrent_leases=4),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )
    backend = LocalProcessBackend(root=tmp_path / "local_backend", python=sys.executable)
    host = Host.create(spec, backend, run_dir)
    ws_dir = host.workspace
    ws_dir.mkdir(parents=True, exist_ok=True)

    adapter = _E2EAdapter()
    broker = EvalBroker(
        profile=None,
        requester=Requester.HOST,
        workroot=ws_dir,
        monitor=Monitor(journal=TrajectoryJournal(run_dir / "traj.jsonl")),
        evaluation_adapter=adapter,
        artifact_adapter=_DiskArtifactAdapter(run_dir),
        evaluation_target={
            "adapter": adapter.name,
            "candidate_kind": "code",
            "metrics": [{"id": "score", "direction": "maximize", "public": True}],
            "feedback": "aggregate",
            "config_id": "v03-cfg",
            "evaluator_runtime": {"fingerprint": "fp-e2e", "timeout_s": 60},
            "repeats_per_task": 3,
            "public_diagnostics": ["failure_buckets", "proof_certificate_status"],
        },
        iteration_stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 10}),
        ranking_metric="lcb",
    )
    broker._state_path = run_dir / "heval" / "broker_state.json"
    host.bind_eval_session(broker=broker)
    host._max_inflight_jobs = 2

    vsvc = VerifyService(ComputeClient(host.gateway), host.artifacts, spec, host.ledger)
    host.bind_verify_action(VerifyAction(vsvc, ws_dir, host.artifacts))
    mem_db = run_dir / "memory" / "store.db"
    mstore = MemoryStore(
        mem_db,
        evidence_checker=lambda ref: any(c["attempt_id"] == ref for c in broker.list_candidates()),
    )
    host.bind_memory_action(MemoryAction(mstore, run_id=spec.run_id, default_branch="merge-ab"))

    sock_path = host.start_agent_gate()
    try:
        # 1. Submit baseline & branch DAG via real CLI --parent & --branch-path
        (ws_dir / "solver.py").write_text("VALUE = 60\n", encoding="utf-8")
        _run_cli(sock_path, "eval", "submit-attempt", "--kind", "code", "--path", "solver.py", "--attempt-id", "a001")
        lr1 = _run_cli(sock_path, "eval", "last-result")
        assert adapter.calls == [3]
        assert lr1["score_stats"]["n_replicates"] == 3
        assert lr1["diagnostics"] == {"failure_buckets": {"timeout_large": 1}, "proof_certificate_status": "not_attempted"}
        assert lr1["outcome_classes"]["timeout"] == 1

        (ws_dir / "solver.py").write_text("VALUE = 80\n", encoding="utf-8")
        _run_cli(sock_path, "eval", "submit-attempt", "--kind", "code", "--path", "solver.py", "--attempt-id", "a002", "--parent", "a001", "--branch-path", "branch-a")

        (ws_dir / "solver.py").write_text("VALUE = 92\n", encoding="utf-8")
        _run_cli(sock_path, "eval", "submit-attempt", "--kind", "code", "--path", "solver.py", "--attempt-id", "a003", "--parent", "a001", "--parent", "a002", "--branch-path", "merge-ab")

        cands = {c["attempt_id"]: c for c in _run_cli(sock_path, "eval", "candidates")["candidates"]}
        assert cands["a003"]["parent_attempt_ids"] == ["a001", "a002"]
        assert cands["a003"]["branch_path"] == "merge-ab"

        # 2. Safe checkout + path-jail refusal + on-demand replicate
        _run_cli(sock_path, "eval", "checkout", "--attempt", "a002", "--dest", "branches/from_a002")
        assert "VALUE = 80" in (ws_dir / "branches/from_a002").read_text(encoding="utf-8")
        with pytest.raises(RuntimeError):
            _run_cli(sock_path, "eval", "checkout", "--attempt", "a002", "--dest", "../../escape")

        rep = _run_cli(sock_path, "eval", "replicate", "--attempt", "a002")
        assert rep["score_stats"]["n_replicates"] == 4
        assert len(broker._history) == 3

        # 3. Host proxy verify over real LocalProcessBackend
        (ws_dir / "proxy_v.py").write_text(
            "import argparse, json, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--candidate', required=True)\n"
            "ap.add_argument('--out', required=True)\n"
            "a = ap.parse_args()\n"
            "txt = pathlib.Path(a.candidate).read_text(encoding='utf-8')\n"
            "pathlib.Path(a.out).write_text(json.dumps({'items': {'has_92': 1.0 if '92' in txt else 0.0}}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        vid = _run_cli(sock_path, "verify", "register", "--code", "proxy_v.py")["verifier_id"]
        vrun = _run_cli(sock_path, "verify", "run", "--verifier-id", vid, "--candidate", "solver.py")
        assert vrun["per_item"]["has_92"] == 1.0

        # 4. SQLite MemoryStore CRUD + optimistic lock + evidence-checked promote + branch CoW fork
        _run_cli(sock_path, "mem", "upsert", "--id", "m1", "--scope", "branch", "--scope-id", "merge-ab", "--title", "Key finding", "--content", "92 achieved", "--evidence-ref", "a003", "--pinned")
        _run_cli(sock_path, "mem", "upsert", "--id", "m2", "--scope", "branch", "--scope-id", "merge-ab", "--content", "Branch local hypothesis")
        with pytest.raises(RuntimeError):
            _run_cli(sock_path, "mem", "upsert", "--id", "m1", "--scope", "branch", "--scope-id", "merge-ab", "--content", "stale", "--expected-version", "99")
        prom = _run_cli(sock_path, "mem", "promote", "m1", "--to-scope", "run", "--evidence-ref", "a003")
        assert prom["scope_type"] == "run"
        with pytest.raises(RuntimeError):
            _run_cli(sock_path, "mem", "promote", "m1", "--to-scope", "run", "--evidence-ref", "a999-missing")

        # 5. Parallel wave with RO shared asset + memory fork + concurrency cap
        asset = tmp_path / "ro_asset.txt"
        asset.write_text("SHARED_DATA\n", encoding="utf-8")
        pool = GlobalConcurrencyPool(max_concurrency=2)

        def worker(ctx: dict[str, Any]) -> dict[str, Any]:
            ws = ctx["workspace"]
            assert "SHARED_DATA" in (ws.run_dir / "shared_ro" / "ro").read_text(encoding="utf-8")
            items = mstore.list(scope_type="branch", scope_id=ctx["branch_path"]).get("entries", [])
            time.sleep(0.01)
            return {"n_mem": len(items)}

        wres = wave_parallel({
            "run_dir": run_dir,
            "branch_path": "merge-ab",
            "options": {"count": 3, "join": "all", "reclaim_workspaces": True, "seed_source_dir": ws_dir, "ro_shared_assets": {"ro": asset}},
            "services": {"concurrency_pool": pool, "memory_store": mstore, "branch_executor": worker},
        })
        assert wres["completed"] == 3
        assert pool.stats()["peak_in_use"] <= 2
        assert all((b.get("output") or {}).get("n_mem", 0) >= 1 for b in wres["branches"])
        assert is_session_latch_refusal_text("Provider refusal: please start a new session to continue")
        assert not is_session_latch_refusal_text("HTTP 502 Bad Gateway")
    finally:
        host.close()
