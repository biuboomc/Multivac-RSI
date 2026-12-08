"""Regression tests for Batch 90r live-run reliability fixes.

Covers:
1. Upstream eval_bridge handling of infeasible/non-scored per_task rows
   (both flashrsi-upstream and rsihub-upstream), including fail-closed
   rejection of feasible rows missing measured_value.
2. RjobRlaunchBackend release confirmation when ``rjob get`` emits the
   ``(showname=...)`` parenthetical, unblocking upper-worker replacement.
3. TrainingAction.authorize_artifact cryptographic verification of
   fork-inherited pre-fork training candidates (and rejection of dropped
   post-fork jobs, tampered digests, or missing GPU receipts).
4. runner.own_loop min_attempts early-stop continuation bounce so an Agent
   cannot prematurely terminate an attempts-mode run before min_attempts
   on the first stop request.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi.artifacts import ArtifactRef, path_identity
from multivac_rsi.compute import BackendState, LeaseSpec, Role
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.operation_evidence import _digest as ev_digest
from multivac_rsi.runner.own_loop import run_owned_session
from multivac_rsi.training_action import TaskActionError, TrainingAction, TrainingPlan, TrainingRecipePolicy
from multivac_rsi_algo_flashrsi.eval_bridge import (
    resolve_per_task_raw_value as flash_resolve_per_task,
)
from multivac_rsi_algo_rsihub.eval_bridge import (
    extract_per_task_scores as rsihub_extract_per_task_scores,
    resolve_per_task_raw_value as rsihub_resolve_per_task,
)
from multivac_rsi_runtime_rjob.rjob_rlaunch import _JOB_STATE_RE, RjobRlaunchBackend
from tests.rjob_site import RJOB_SITE


# ---------------------------------------------------------------------------
# 1. Upstream eval_bridge infeasible per_task resolution
# ---------------------------------------------------------------------------

def test_eval_bridge_solves_infeasible_per_task_penalty_from_aggregate():
    row = {
        "metrics": {"mean_best_safe_delta_e_2000": 35.59255, "feasible_rate": 0.75},
        "outcomes": {
            "classes": {
                "t1": "rejected",
                "t2": "scored",
                "t3": "scored",
                "t4": "scored",
            }
        },
        "per_task": {
            "t1": {"feasible": False, "note": "safety_violation", "seconds": 0.86},
            "t2": {"feasible": True, "measured_value": 13.6497, "note": "checked"},
            "t3": {"feasible": True, "measured_value": 8.7179, "note": "checked"},
            "t4": {"feasible": True, "measured_value": 0.0026, "note": "checked"},
        },
    }
    for resolver in (flash_resolve_per_task, rsihub_resolve_per_task):
        val = resolver(row, "t1", row["per_task"]["t1"], metric="mean_best_safe_delta_e_2000")
        assert math.isclose(val, 120.0, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(
            resolver(row, "t2", row["per_task"]["t2"], metric="mean_best_safe_delta_e_2000"),
            13.6497,
        )

    scores = rsihub_extract_per_task_scores(
        row,
        objective="minimize",
        metric="mean_best_safe_delta_e_2000",
    )
    assert math.isclose(scores["t1"], -120.0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(scores["t2"], -13.6497, rel_tol=1e-6, abs_tol=1e-6)


def test_eval_bridge_all_infeasible_uses_aggregate_metric():
    row = {
        "metrics": {"mean_best_safe_delta_e_2000": 120.0, "feasible_rate": 0.0},
        "per_task": {
            "t1": {"feasible": False, "note": "safety_violation"},
            "t2": {"feasible": False, "note": "timeout"},
        },
    }
    for resolver in (flash_resolve_per_task, rsihub_resolve_per_task):
        assert resolver(row, "t1", row["per_task"]["t1"], metric="mean_best_safe_delta_e_2000") == 120.0


def test_eval_bridge_still_rejects_feasible_row_missing_measured_value():
    row = {
        "metrics": {"mean_best_safe_delta_e_2000": 10.0},
        "per_task": {
            "t1": {"feasible": True, "note": "checked"},
            "t2": {"feasible": True, "measured_value": 10.0},
        },
    }
    for resolver in (flash_resolve_per_task, rsihub_resolve_per_task):
        with pytest.raises(AlgorithmLibraryError, match="missing measured_value"):
            resolver(row, "t1", row["per_task"]["t1"], metric="mean_best_safe_delta_e_2000")


# ---------------------------------------------------------------------------
# 2. rjob _JOB_STATE_RE & release confirmation with (showname=...)
# ---------------------------------------------------------------------------

def test_rjob_job_state_regex_matches_showname_and_plain():
    showname_line = (
        "12-08 14:32:13 [INFO] rjob job-abc-20261208-012120-d44e42-81707826 "
        "(showname=job-abc-20261208-012120-d44e42): Stopped"
    )
    m = _JOB_STATE_RE.search(showname_line)
    assert m is not None
    assert m.group("name") == "job-abc-20261208-012120-d44e42-81707826"
    assert m.group("state") == "Stopped"

    plain_line = "12-08 14:32:13 [INFO] rjob job-plain-1: Running"
    m2 = _JOB_STATE_RE.search(plain_line)
    assert m2 is not None
    assert m2.group("name") == "job-plain-1"
    assert m2.group("state") == "Running"


def test_rjob_released_observation_confirms_stopped_with_showname():
    job_name = "job-demo-20261208-012120-d44e42-81707826"
    get_out = (
        f"12-08 14:32:13 [INFO] rjob {job_name} (showname=job-demo-20261208-012120-d44e42): Stopped\n"
        "12-08 14:32:13 [INFO]   |- task t0: 1 replicas {'active': 0, 'stopped': 1}\n"
        f"12-08 14:32:13 [INFO]        |- replica {job_name}-5d862: STOPPED, node-1, 127.0.0.1\n"
    )

    class FakeTransport:
        def run(self, argv, *, timeout_s=60, env=None):
            return SimpleNamespace(exit_code=0, stdout=get_out, stderr="", timed_out=False)

    backend = RjobRlaunchBackend(transport=FakeTransport(), **RJOB_SITE)
    job = SimpleNamespace(job_name=job_name, namespace="test-ns")
    released, state, why = backend._released_observation(job)
    assert released is True
    assert state is BackendState.GONE
    assert "STOPPED" in why


# ---------------------------------------------------------------------------
# 3. TrainingAction.authorize_artifact across fork lineage
# ---------------------------------------------------------------------------

def _make_signed_envelope(kind: str, body: dict, sha_key: str, body_key: str) -> dict:
    return {body_key: body, sha_key: ev_digest(body)}


def _build_forked_training_fixture(tmp_path: Path, *, gpu_receipt: bool = True, include_in_prefix: bool = True):
    parent = tmp_path / "parent_run"
    child = tmp_path / "child_run"
    (parent / "control" / "training" / "job-1").mkdir(parents=True)
    (parent / "control" / "training_handoffs" / "eval-1").mkdir(parents=True)
    (parent / "heval").mkdir(parents=True)
    (child / "control" / "training").mkdir(parents=True)
    (child / "heval" / "frozen_candidates" / "eval-1" / "output").mkdir(parents=True)

    cand_dir = child / "heval" / "frozen_candidates" / "eval-1" / "output"
    (cand_dir / "weights.bin").write_bytes(b"trained-lora-weights-v1")
    cand_id_info = path_identity(cand_dir)
    cand_sha = cand_id_info["sha256"]
    cand_size = cand_id_info["size_bytes"]

    model_sha = "a" * 64
    policy = TrainingRecipePolicy(base_recipe={"lr": 1e-4}, mutable_fields=("/lr",))
    plan = TrainingPlan(
        adapter="trl",
        algorithm="sft",
        inputs={
            "model": ArtifactRef(id="art-model", name="base", sha256=model_sha, size_bytes=10, is_dir=True),
            "data": ArtifactRef(id="art-data", name="data", sha256="b" * 64, size_bytes=10, is_dir=True),
        },
        command=("python3", "-m", "train"),
        lease=LeaseSpec(image="img:test", cpu=1, mem_gb=4, disk_gb=10, gpu=1, timeout_s=600, role=Role.TRAIN),
        metadata={"recipe_policy_sha256": policy.sha256},
    )
    out_ref = {
        "id": "art-cand-out",
        "name": "output",
        "sha256": cand_sha,
        "size_bytes": cand_size,
        "is_dir": True,
    }
    manifest_body = {
        "schema_version": "multivac_rsi.operation_manifest.v1",
        "kind": "training",
        "request_id": "job-1",
        "binding_sha256": "c" * 64,
        "authority_sha256": "d" * 64,
        "payload": {"plan": plan.to_dict(), "parent": None, "request": {"data_path": "d"}},
        "inputs": {
            "plan.model": {"id": "art-model", "name": "base", "sha256": model_sha, "size_bytes": 10, "is_dir": True}
        },
    }
    mf_env = _make_signed_envelope("training", manifest_body, "manifest_sha256", "manifest")
    mf_sha = mf_env["manifest_sha256"]
    (parent / "control" / "training" / "job-1" / "manifest.json").write_text(json.dumps(mf_env), encoding="utf-8")

    receipts = (
        [{"role": "train", "gpu_count": 1, "final_state": "RELEASED"}]
        if gpu_receipt
        else [{"role": "train", "gpu_count": 0, "final_state": "RELEASED"}]
    )
    result = {
        "job_id": "job-1",
        "state": "completed",
        "plan_sha256": plan.sha256,
        "adapter": "trl",
        "manifest_sha256": mf_sha,
        "binding_sha256": "c" * 64,
        "candidate": {"id": "cand-1", "kind": "weights", "artifacts": [out_ref]},
        "usage": {},
        "resource_receipts": receipts,
        "compute_bindings": [],
    }
    tm_body = {
        "schema_version": "multivac_rsi.operation_terminal.v1",
        "kind": "training",
        "request_id": "job-1",
        "manifest_sha256": mf_sha,
        "result": result,
        "outputs": [out_ref],
    }
    tm_env = _make_signed_envelope("training", tm_body, "terminal_sha256", "terminal")
    tm_sha = tm_env["terminal_sha256"]
    (parent / "control" / "training" / "job-1" / "terminal.json").write_text(json.dumps(tm_env), encoding="utf-8")
    state = dict(result, terminal_sha256=tm_sha)
    (parent / "control" / "training" / "job-1" / "state.json").write_text(json.dumps(state), encoding="utf-8")

    handoff_body = {
        "schema_version": "multivac_rsi.operation_manifest.v1",
        "kind": "artifact_evaluation_handoff",
        "request_id": "eval-1",
        "binding_sha256": "e" * 64,
        "authority_sha256": "f" * 64,
        "payload": {
            "artifact_sha256": cand_sha,
            "provenance": {
                "source": "training",
                "job_id": "job-1",
                "candidate_id": "cand-1",
                "training_plan_sha256": plan.sha256,
            },
            "request": {"attempt_id": "eval-1"},
        },
        "inputs": {"candidate": out_ref},
    }
    hm_env = _make_signed_envelope("handoff", handoff_body, "manifest_sha256", "manifest")
    (parent / "control" / "training_handoffs" / "eval-1" / "manifest.json").write_text(
        json.dumps(hm_env), encoding="utf-8"
    )

    parent_history = (
        [{"attempt_id": "eval-1", "candidate_ref": {"artifact": out_ref}}, {"attempt_id": "eval-2"}]
        if include_in_prefix
        else [{"attempt_id": "eval-0"}, {"attempt_id": "eval-1", "candidate_ref": {"artifact": out_ref}}]
    )
    (parent / "heval" / "broker_state.json").write_text(
        json.dumps({"history": parent_history}), encoding="utf-8"
    )
    (child / "heval" / "broker_state.json").write_text(
        json.dumps({"history": [{"attempt_id": "eval-1", "candidate_ref": {"artifact": out_ref}}]}),
        encoding="utf-8",
    )
    (child / "control" / "fork_lineage.json").write_text(
        json.dumps(
            {
                "schema_version": "multivac_rsi.fork_lineage.v1",
                "parent_run_dir": str(parent),
                "forked_after_attempt": "eval-1" if include_in_prefix else "eval-0",
                "depth": 1,
            }
        ),
        encoding="utf-8",
    )

    # Construct lightweight TrainingAction shell pointing at child/control/training
    action = object.__new__(TrainingAction)
    import threading

    action._lock = threading.RLock()
    action._jobs = {}
    action.root = child / "control" / "training"
    action.model = ArtifactRef(id="art-model", name="base", sha256=model_sha, size_bytes=10, is_dir=True)
    action.policy = policy
    action.policies = {"trl": policy}
    fake_adapter = SimpleNamespace(capabilities=lambda: SimpleNamespace(name="trl"))
    action.adapter = fake_adapter
    action.adapters = {"trl": fake_adapter}

    provenance = {
        "source": "training",
        "job_id": "job-1",
        "candidate_id": "cand-1",
        "training_plan_sha256": plan.sha256,
    }
    return action, provenance, cand_dir, tm_sha, cand_sha


def test_authorize_artifact_accepts_cryptographically_verified_fork_ancestor(tmp_path):
    action, provenance, cand_dir, tm_sha, cand_sha = _build_forked_training_fixture(tmp_path)
    out = action.authorize_artifact(provenance, cand_dir, require_gpu=True)
    assert out["job_id"] == "job-1"
    assert out["candidate_id"] == "cand-1"
    assert out["artifact_sha256"] == cand_sha
    assert out["terminal_sha256"] == tm_sha


def test_authorize_artifact_rejects_post_fork_dropped_ancestor_job(tmp_path):
    action, provenance, cand_dir, _, _ = _build_forked_training_fixture(
        tmp_path, include_in_prefix=False
    )
    with pytest.raises(ValueError, match="retained handoff is not a completed owned training candidate"):
        action.authorize_artifact(provenance, cand_dir, require_gpu=True)


def test_authorize_artifact_rejects_fork_ancestor_without_gpu_receipt(tmp_path):
    action, provenance, cand_dir, _, _ = _build_forked_training_fixture(
        tmp_path, gpu_receipt=False
    )
    with pytest.raises(TaskActionError, match="no released GPU training receipt"):
        action.authorize_artifact(provenance, cand_dir, require_gpu=True)


def test_authorize_artifact_rejects_tampered_weights_on_fork(tmp_path):
    action, provenance, cand_dir, _, _ = _build_forked_training_fixture(tmp_path)
    (cand_dir / "weights.bin").write_bytes(b"tampered-weights")
    with pytest.raises(ValueError, match="retained handoff is not a completed owned training candidate"):
        action.authorize_artifact(provenance, cand_dir, require_gpu=True)


# ---------------------------------------------------------------------------
# 4. runner.own_loop min_attempts early-stop continuation bounce
# ---------------------------------------------------------------------------

def test_attempts_mode_min_attempts_bounces_early_stop_before_selection_missing(tmp_path):
    prompts = []
    state = {"completed_attempts": 6, "feedback_read": True, "selected_attempt_id": None}
    replies = iter([None, "run round 7", None, None])

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            reply = next(replies)
            meta = {"next_prompt": reply} if reply else {"stop": True}
            return SimpleNamespace(status="ok", messages=[SimpleNamespace(meta=meta)])

    stop = IterationStop.from_mapping({"mode": "attempts", "min_attempts": 30, "max_attempts": 30})
    report = run_owned_session(
        Harness(),
        prompt="goal",
        workdir=tmp_path,
        progress_reader=lambda: state,
        stop=stop,
        continuation_retries=1,
        score_stop_retries=1,
    )
    assert report == {"stop": "selection_missing", "turns": 4, "completed_attempts": 6}
    assert "requires at least 30 completed evaluations" in prompts[1]
    assert "(currently 6/30)" in prompts[1]
    assert prompts[2] == "run round 7"
    assert "requires at least 30 completed evaluations" in prompts[3]
