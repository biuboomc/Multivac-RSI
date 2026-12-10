"""v03 Phase 1 tests: Candidate Archive DAG/checkout (#1), repeats/replicate (#2),
outcome_classes 5-way feedback (#6a), diagnostics allowlist / granularity preflight / cross-mode guard (#7b/c/d).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.candidate_archive import compute_score_stats
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.eval_levels import (
    GATE_LEVEL,
    Openness,
    ProfilePurpose,
    ScoreGranularity,
    check_algorithm_granularity,
    load_invocation_level,
)
from multivac_rsi.evaluation_preflight import check_algorithm_granularity_compatibility
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import Monitor, TrajectoryJournal
from multivac_rsi.outcome_classes import summarize as build_outcome_record
from multivac_rsi.compute.lease import Requester


class _FakeArtifactAdapter:
    """Minimal Host-side freeze/restore adapter writing snapshots under root/frozen."""

    def __init__(self, root: Path):
        self.root = root / "frozen_store"
        self.root.mkdir(parents=True, exist_ok=True)
        self._n = 0

    def freeze(self, path: Path, metadata=None):
        import hashlib, shutil
        self._n += 1
        src = Path(path)
        dst = self.root / f"snap_{self._n}" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
            h = hashlib.sha256()
            for f in sorted(dst.rglob("*")):
                if f.is_file():
                    h.update(f.relative_to(dst).as_posix().encode())
                    h.update(f.read_bytes())
            sha = h.hexdigest()
        else:
            shutil.copy2(src, dst)
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        return {"frozen_path": str(dst), "artifact": {"sha256": sha, "path": str(dst)}, "metadata": dict(metadata or {})}

    def restore(self, descriptor: str, destination=None):
        import shutil
        data = json.loads(descriptor)
        src = Path(data["path"])
        if destination is None:
            return str(src)
        dst = Path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        return str(dst)


class _ScriptedEvalAdapter:
    name = "scripted_phase1"

    def __init__(self, scores, *, diagnostics=None, outcomes=None, native_replicates=None):
        self.scores = list(scores)
        self.calls = 0
        self.seen_repeats = []
        self.diagnostics = diagnostics
        self.outcomes = outcomes
        self.native_replicates = native_replicates

    def prepare(self, target, *, run_dir):
        return None

    def score(self, candidate, target, *, run_dir):
        ctx = target.get("execution_context") or {}
        self.seen_repeats.append(ctx.get("repeats_per_task"))
        val = self.scores[min(self.calls, len(self.scores) - 1)]
        self.calls += 1
        meta = {}
        if self.diagnostics is not None:
            meta["diagnostics"] = dict(self.diagnostics)
        if self.outcomes is not None:
            meta["outcomes"] = dict(self.outcomes)
            meta["scored_mean"] = 0.85
        if self.native_replicates is not None:
            meta["replicate_scores"] = list(self.native_replicates)
        return EvaluationReceipt(
            self.name,
            "fp-phase1",
            str(ctx.get("candidate_sha256") or ""),
            {"score": float(val)},
            str(Path(run_dir) / "receipt.json"),
            meta,
        )

    def project_feedback(self, receipt, *, policy):
        names = set(policy.get("metrics") or ())
        out = {"metrics": {k: v for k, v in receipt.metrics.items() if k in names}}
        if isinstance(receipt.metadata, dict):
            if "diagnostics" in receipt.metadata:
                out["diagnostics"] = receipt.metadata["diagnostics"]
            if "scored_mean" in receipt.metadata:
                out["scored_mean"] = receipt.metadata["scored_mean"]
            if "replicate_scores" in receipt.metadata:
                out["replicates"] = receipt.metadata["replicate_scores"]
        return out


def _make_broker(tmp_path: Path, adapter, *, extra_target=None, ranking_metric="mean", levels=()):
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    heval = tmp_path / "heval"
    heval.mkdir(parents=True, exist_ok=True)
    target = {
        "adapter": adapter.name,
        "candidate_kind": "code",
        "metrics": [{"id": "score", "direction": "maximize", "public": True}],
        "feedback": "aggregate",
        "config_id": "cfg-1",
        "evaluator_runtime": {"fingerprint": "fp-phase1", "timeout_s": 60},
        **(extra_target or {}),
    }
    mon = Monitor(journal=TrajectoryJournal(tmp_path / "monitor.jsonl"))
    broker = EvalBroker(
        profile=None,
        requester=Requester.HOST,
        workroot=work,
        monitor=mon,
        evaluation_target=target,
        evaluation_adapter=adapter,
        artifact_adapter=_FakeArtifactAdapter(tmp_path),
        iteration_stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 10}),
        ranking_metric=ranking_metric,
        levels=levels,
    )
    broker._state_path = heval / "broker_state.json"
    return work, broker


def test_phase1_lineage_dag_checkout_and_candidates_listing(tmp_path: Path):
    adapter = _ScriptedEvalAdapter([0.5, 0.7, 0.9])
    work, broker = _make_broker(tmp_path, adapter)
    gate = AgentGateHandler(None, eval_broker=broker)

    (work / "solver").mkdir()
    (work / "solver" / "sol.py").write_text("v = 1\n", encoding="utf-8")
    r1 = gate.handle({
        "op": "eval.submit_attempt",
        "attempt_id": "a001",
        "kind": "code",
        "path": "solver",
        "rationale": "initial",
        "changed_surface": "solver/sol.py",
        "branch_path": "b0",
    })
    assert r1["ok"] is True
    lr1 = gate.handle({"op": "eval.last_result"})["result"]
    assert lr1["branch_path"] == "b0"

    (work / "solver" / "sol.py").write_text("v = 2\n", encoding="utf-8")
    r2 = gate.handle({
        "op": "eval.submit_attempt",
        "attempt_id": "a002",
        "kind": "code",
        "path": "solver",
        "rationale": "branch from a001",
        "changed_surface": "solver/sol.py",
        "parent_attempt_ids": ["a001"],
        "branch_path": "b1",
    })
    assert r2["ok"] is True
    lr2 = gate.handle({"op": "eval.last_result"})["result"]
    assert lr2["parent_attempt_ids"] == ["a001"]

    # Multi-parent merge submission
    (work / "solver" / "sol.py").write_text("v = 3\n", encoding="utf-8")
    r3 = gate.handle({
        "op": "eval.submit_attempt",
        "attempt_id": "a003",
        "kind": "code",
        "path": "solver",
        "rationale": "merge a001 + a002",
        "changed_surface": "solver/sol.py",
        "parent_attempt_ids": ["a001", "a002", "a001"],
    })
    assert r3["ok"] is True
    lr3 = gate.handle({"op": "eval.last_result"})["result"]
    assert lr3["parent_attempt_ids"] == ["a001", "a002"]

    # Objective eval.candidates listing (NO subjective frontier_ids!)
    listing = gate.handle({"op": "eval.candidates"})["result"]
    assert listing["total"] == 3
    assert "frontier_ids" not in listing
    by_id = {c["attempt_id"]: c for c in listing["candidates"]}
    assert by_id["a001"]["parent_attempt_ids"] == []
    assert by_id["a002"]["parent_attempt_ids"] == ["a001"]
    assert by_id["a003"]["parent_attempt_ids"] == ["a001", "a002"]
    assert by_id["a001"]["branch_path"] == "b0"

    # Safe checkout into workspace-relative subdir
    chk = gate.handle({"op": "eval.checkout", "attempt_id": "a001", "dest": "refs/from_a001"})
    assert chk["ok"] is True
    assert (work / "refs" / "from_a001" / "sol.py").read_text(encoding="utf-8") == "v = 1\n"

    # Reject path traversal and overwrite=False on existing dest
    bad_escape = gate.handle({"op": "eval.checkout", "attempt_id": "a001", "dest": "../outside"})
    assert bad_escape["ok"] is False
    bad_exists = gate.handle({"op": "eval.checkout", "attempt_id": "a002", "dest": "refs/from_a001"})
    assert bad_exists["ok"] is False
    ok_overwrite = gate.handle({"op": "eval.checkout", "attempt_id": "a002", "dest": "refs/from_a001", "overwrite": True})
    assert ok_overwrite["ok"] is True
    assert (work / "refs" / "from_a001" / "sol.py").read_text(encoding="utf-8") == "v = 2\n"


def test_phase1_repeats_per_task_and_on_demand_replicate_no_max(tmp_path: Path):
    # 1. Native single-lease K-repeat adapter (like WildClaw/OSWorld): adapter called ONCE, returns 3 scores
    native_adapter = _ScriptedEvalAdapter([0.60], native_replicates=[0.50, 0.70, 0.60])
    work1, broker1 = _make_broker(tmp_path / "native", native_adapter, extra_target={"repeats_per_task": 3})
    (work1 / "sol.py").write_text("x = 1\n", encoding="utf-8")
    broker1.submit_attempt(
        {"attempt_id": "n1", "kind": "code", "path": "sol.py", "rationale": "r", "changed_surface": "sol.py"},
        requester=Requester.AGENT,
    )
    assert native_adapter.calls == 1
    assert native_adapter.seen_repeats == [3]
    lr = broker1.last_result()
    assert lr["score_stats"]["n_replicates"] == 3
    assert math.isclose(lr["score_stats"]["mean"], 0.60, rel_tol=1e-6)
    assert lr["score_stats"]["lcb"] < lr["score_stats"]["mean"]

    # 2. Fallback outer loop for lightweight adapter + on-demand eval.replicate
    # Initial submit scores 0.80, replicate scores 0.40 -> mean = 0.60 (NEVER max 0.80!), completed_attempts stays 1!
    rep_adapter = _ScriptedEvalAdapter([0.80, 0.40])
    work2, broker2 = _make_broker(tmp_path / "rep", rep_adapter, ranking_metric="mean")
    gate2 = AgentGateHandler(None, eval_broker=broker2)
    (work2 / "sol.py").write_text("x = 2\n", encoding="utf-8")
    assert gate2.handle({
        "op": "eval.submit_attempt",
        "attempt_id": "a1",
        "kind": "code",
        "path": "sol.py",
        "rationale": "first",
        "changed_surface": "sol.py",
    })["ok"] is True
    assert broker2.completed_attempt_count() == 1
    gate2.handle({"op": "eval.last_result"})

    # Duplicate submit_attempt with unchanged payload is STILL refused by monitor anti-cheat!
    dup_sub = gate2.handle({
        "op": "eval.submit_attempt",
        "attempt_id": "a2",
        "kind": "code",
        "path": "sol.py",
        "rationale": "trying duplicate submit",
        "changed_surface": "sol.py",
    })
    assert dup_sub["ok"] is False

    # Explicit eval.replicate succeeds, bills compute, updates mean=0.60 (NOT max 0.80), does NOT bump completed_attempts!
    rep = gate2.handle({"op": "eval.replicate", "attempt_id": "a1"})
    assert rep["ok"] is True
    res = rep["result"]
    assert res["completed_attempts"] == 1
    assert broker2.completed_attempt_count() == 1
    assert res["score_stats"]["n_replicates"] == 2
    assert math.isclose(res["score"], 0.60, rel_tol=1e-6)
    assert math.isclose(broker2.best_scored_attempt()["score"], 0.60, rel_tol=1e-6)

    # Verify LCB ranking metric works too
    stats_lcb = compute_score_stats([{"score": 0.80}, {"score": 0.40}], ranking_metric="lcb")
    assert stats_lcb["effective_score"] == stats_lcb["lcb"] < 0.60


def test_phase1_outcome_classes_diagnostics_allowlist_and_cross_mode_refusal(tmp_path: Path):
    outcomes = build_outcome_record({"t1": "scored", "t2": "scored", "t3": "timeout", "t4": "error", "t5": "rejected"}, {"t1": 0.8, "t2": 0.9})
    adapter = _ScriptedEvalAdapter(
        [0.5, 0.8],
        outcomes=outcomes,
        diagnostics={"proof_status": "verified", "lower_bound": 578, "secret_internal": "MUST_NOT_LEAK"},
    )
    work, broker = _make_broker(
        tmp_path,
        adapter,
        extra_target={"public_diagnostics": ["proof_status", "lower_bound"]},
    )
    (work / "sol.py").write_text("a = 1\n", encoding="utf-8")
    broker.submit_attempt(
        {"attempt_id": "d1", "kind": "code", "path": "sol.py", "rationale": "r1", "changed_surface": "sol.py"},
        requester=Requester.AGENT,
    )
    lr1 = broker.last_result()
    # #6a: 5-way anonymous outcome counts + scored_mean
    assert lr1["outcome_classes"] == {
        "scored": 2,
        "rejected": 1,
        "no_submission": 0,
        "timeout": 1,
        "error": 1,
        "total": 5,
        "scored_mean": 0.85,
    }
    # #7b: diagnostics strictly allowlist-filtered
    assert lr1["diagnostics"] == {"proof_status": "verified", "lower_bound": 578}
    assert "secret_internal" not in lr1["diagnostics"]

    # #7d: cross_mode_refusal prevents comparing scores across differing isolation modes
    broker._last_result["isolation"] = "probe"
    (work / "sol.py").write_text("a = 2\n", encoding="utf-8")
    broker.submit_attempt(
        {"attempt_id": "d2", "kind": "code", "path": "sol.py", "rationale": "r2", "changed_surface": "sol.py"},
        requester=Requester.AGENT,
    )
    lr2 = broker.last_result()
    assert lr2["improved"] is None
    assert "isolation mode differs" in lr2["cross_mode_refusal"]


def test_phase1_granularity_preflight_and_level_public_diagnostics():
    # #7c: GEPA requiring per_task fails preflight against aggregate target
    err = check_algorithm_granularity("per_task", "aggregate", algorithm_name="gepa")
    assert err is not None and "per_task" in err and "aggregate" in err
    assert check_algorithm_granularity("per_task", "per_task", algorithm_name="gepa") is None
    assert check_algorithm_granularity("per_task", "per_task_traces", algorithm_name="gepa") is None
    assert check_algorithm_granularity_compatibility(
        algorithm_name="gepa",
        required_granularity="per_task",
        target={"feedback": "aggregate"},
    ) is not None

    # Openness.public_diagnostics round-trip
    lvl = load_invocation_level({
        "name": "dev_probe",
        "receipt_root": "probe",
        "openness": {
            "purpose": "train",
            "granularity": "per_task",
            "public_metrics": ["score"],
            "public_diagnostics": ["proof_status"],
        },
        "access": {"billed": False, "repeats_per_task": 3},
        "products": {"certify_threshold": False, "refuse_cross_mode": False},
    })
    assert lvl.openness.public_diagnostics == ("proof_status",)
    assert lvl.openness.visible_diagnostics({"proof_status": "ok", "private": 1}) == {"proof_status": "ok"}
    assert lvl.access.effective_repeats() == 3
