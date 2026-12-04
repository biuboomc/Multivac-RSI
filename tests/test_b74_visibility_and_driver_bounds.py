"""Batch 74 regression tests: score history visibility, infra error separation, final improvement_ok, and thinking bounds."""
from __future__ import annotations

import errno
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.lease import LeaseNotReady, PlacementTimeout, ReadyDeadlinePassed
from multivac_rsi.compute.readiness import ResourceReadinessError
from multivac_rsi.declared_driver_bounds import create as create_api_bound
from multivac_rsi.eval_broker import DesignatedCandidate, EvalBroker
from multivac_rsi.evaluation_backend import (
    FAILURE_STAGES,
    EvaluationCapabilities,
    EvaluationExecutionError,
    EvaluationFailure,
    ThreadedEvaluationBackend,
    classify_failure,
)
from multivac_rsi.heval import AGENT_VISIBLE_RESULT_FIELDS
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import Monitor, SubmitRecord, TrajectoryJournal, payload_digest
from fakes import IdleEvaluationBackend
from test_declared_driver_bounds import _judge, driver


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _scalar_broker(
    tmp_path: Path,
    *,
    direction: str = "maximize",
    public: bool = True,
    feedback: str = "aggregate",
    feedback_detail: str | None = None,
    pool_ranker=None,
    resume: bool = False,
) -> EvalBroker:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    run_dir = tmp_path / "heval"
    target: dict = {
        "adapter": "stub-eval",
        "modality": "program",
        "candidate_kind": "code",
        "feedback": feedback,
        "split": "validation",
        "metrics": [{"id": "score", "direction": direction, "public": public}],
        "evaluator_runtime": {"fingerprint": "eval@sha256:stub"},
    }
    if feedback_detail is not None:
        target["feedback_detail"] = feedback_detail

    def _adapter_factory(_target):
        class _Adapter:
            name = "stub-eval"

            def prepare(self, tgt, *, run_dir):
                return run_dir

            def score(self, candidate, tgt, *, run_dir):
                raw = Path(candidate).read_text(encoding="utf-8") if isinstance(candidate, Path) else ""
                data = json.loads(raw)
                return EvaluationReceipt(
                    adapter=self.name,
                    evaluator_fingerprint="eval@sha256:stub",
                    model_fingerprint=tgt["execution_context"]["candidate_sha256"],
                    metrics={"score": float(data["score"])},
                    metadata=dict(data.get("metadata") or {}),
                )

        return _Adapter()

    backend = ThreadedEvaluationBackend(
        _adapter_factory,
        EvaluationCapabilities(
            name="stub-eval",
            modalities=frozenset({"program"}),
            candidate_kinds=frozenset({"code"}),
            feedback_modes=frozenset({"aggregate", "per_task", "none"}),
        ),
    )
    return EvalBroker(
        profile=None,
        workroot=work,
        monitor=Monitor(journal=TrajectoryJournal(tmp_path / "trajectory.jsonl")),
        evaluation_backend=backend,
        evaluation_target=target,
        iteration_stop=IterationStop.from_mapping({"mode": "score", "threshold": "none"}),
        pool_ranker=pool_ranker,
        _state_path=run_dir / "broker_state.json",
        _resume=resume,
    )


def _submit_sync_candidate(broker: EvalBroker, work: Path, filename: str, payload: dict, *, aid: str | None = None) -> str:
    candidate = work / filename
    candidate.write_text(json.dumps(payload), encoding="utf-8")
    req: dict = {
        "kind": "code",
        "path": filename,
        "rationale": f"submit {filename}",
        "changed_surface": "solver",
        "async": True,
    }
    if aid is not None:
        req["attempt_id"] = aid
    ack = broker.submit_attempt(req)
    status = broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})
    assert status["status"] == "completed"
    broker.last_result()
    return ack["attempt_id"]


# ---------------------------------------------------------------------------
# 1. Score history visibility & strict non-disclosure
# ---------------------------------------------------------------------------

def test_score_history_visibility_scalar_maximize_and_minimize_and_pruned_restart(tmp_path):
    for direction, expected_best in (("maximize", 0.9), ("minimize", 0.2)):
        sub = tmp_path / direction
        broker = _scalar_broker(sub, direction=direction)
        try:
            a1 = _submit_sync_candidate(broker, sub / "work", "c1.json", {"score": 0.5})
            a2 = _submit_sync_candidate(broker, sub / "work", "c2.json", {"score": 0.9})
            a3 = _submit_sync_candidate(broker, sub / "work", "c3.json", {"score": 0.2})

            expected_best_id = a2 if direction == "maximize" else a3
            status = broker.iteration_status()
            assert status["primary_metric"] == "score"
            assert status["completed_scores"] == [
                {"attempt_id": a1, "score": 0.5},
                {"attempt_id": a2, "score": 0.9},
                {"attempt_id": a3, "score": 0.2},
            ]
            assert status["best_scored_attempt_id"] == expected_best_id
            assert status["best_score"] == expected_best
            assert status["designated_attempt_id"] == expected_best_id

            # Pending-completed attempt_status carries score & best/designated ids.
            st1 = broker.attempt_status({"attempt_id": a1})
            assert st1["score"] == 0.5
            assert st1["primary_metric"] == "score"
            assert st1["best_scored_attempt_id"] == expected_best_id
            assert st1["designated_attempt_id"] == expected_best_id

            # Pruned from _pending_evaluations -> entry is None, still returns score!
            broker._pending_evaluations.pop(a1, None)
            pruned = broker.attempt_status({"attempt_id": a1})
            assert pruned == {
                "attempt_id": a1,
                "status": "completed",
                "terminal": True,
                "score": 0.5,
                "primary_metric": "score",
                "best_scored_attempt_id": expected_best_id,
                "designated_attempt_id": expected_best_id,
            }
        finally:
            broker.close()

        # Post-restart recovery keeps full score history without _pending_evaluations.
        restarted = _scalar_broker(sub, direction=direction, resume=True)
        try:
            resumed_status = restarted.iteration_status()
            assert resumed_status["completed_scores"] == [
                {"attempt_id": a1, "score": 0.5},
                {"attempt_id": a2, "score": 0.9},
                {"attempt_id": a3, "score": 0.2},
            ]
            assert resumed_status["best_scored_attempt_id"] == expected_best_id
            assert resumed_status["best_score"] == expected_best
            assert resumed_status["designated_attempt_id"] == expected_best_id
            restarted._pending_evaluations.clear()
            assert restarted.attempt_status({"attempt_id": a2})["score"] == 0.9
        finally:
            restarted.close()


def test_score_history_visibility_with_pool_ranker_recomputes_same_pool_scores(tmp_path):
    ranker_calls = []

    def pool_ranker(pool, *, baseline_contends=False):
        ranker_calls.append((len(pool), baseline_contends))
        ids = [item["attempt_id"] for item in pool]
        # Simulate pool dilution: earlier attempts drop from at-submit score when pool grows.
        shares = {aid: 10.0 + idx for idx, aid in enumerate(ids)}
        best_id = ids[0] if ids else None
        return {
            "attempt_id": best_id,
            "pool_at_final": len(pool) + (1 if baseline_contends else 0),
            "pool_share_by_attempt": shares,
            "rank_by_attempt": {aid: idx + 1 for idx, aid in enumerate(ids)},
        }

    broker = _scalar_broker(tmp_path, direction="maximize", pool_ranker=pool_ranker)
    try:
        a1 = _submit_sync_candidate(broker, tmp_path / "work", "p1.json", {"score": 2.0})
        a2 = _submit_sync_candidate(broker, tmp_path / "work", "p2.json", {"score": 1.5})
        a3 = _submit_sync_candidate(broker, tmp_path / "work", "p3.json", {"score": 1.2})

        ranker_calls.clear()
        status = broker.iteration_status()
        assert len(ranker_calls) == 1, f"expected 1 pool_ranker call in iteration_status, got {ranker_calls}"
        assert status["completed_scores"] == [
            {"attempt_id": a1, "score": 10.0, "score_at_submit": 2.0},
            {"attempt_id": a2, "score": 11.0, "score_at_submit": 1.5},
            {"attempt_id": a3, "score": 12.0, "score_at_submit": 1.2},
        ]
        assert status["best_scored_attempt_id"] == a1
        assert status["designated_attempt_id"] == a1
        assert status["best_score"] == 10.0

        st2 = broker.attempt_status({"attempt_id": a2})
        assert st2["score"] == 11.0
        assert st2["score_at_submit"] == 1.5
        assert st2["best_scored_attempt_id"] == a1
        assert st2["designated_attempt_id"] == a1

        broker._pending_evaluations.pop(a2, None)
        pruned2 = broker.attempt_status({"attempt_id": a2})
        assert pruned2["score"] == 11.0
        assert pruned2["score_at_submit"] == 1.5
        assert pruned2["best_scored_attempt_id"] == a1
        assert pruned2["designated_attempt_id"] == a1
    finally:
        broker.close()


@pytest.mark.parametrize(
    "case",
    [
        {"public": False, "feedback": "aggregate", "feedback_detail": None},
        {"public": True, "feedback": "none", "feedback_detail": None},
        {"public": False, "feedback": "aggregate", "feedback_detail": "validity"},
        {"public": True, "feedback": "aggregate", "feedback_detail": "validity"},
    ],
)
def test_non_disclosed_targets_omit_all_score_history_fields(tmp_path, case):
    forbidden = {"score", "completed_scores", "best_scored_attempt_id", "best_score", "designated_attempt_id"}
    broker = _scalar_broker(tmp_path, **case)
    try:
        aid = _submit_sync_candidate(broker, tmp_path / "work", "secret.json", {"score": 0.88})
        # Even if _scores was populated externally, non-disclosure must strictly omit all 5 keys.
        broker._scores[aid] = 0.88

        status = broker.iteration_status()
        assert forbidden.isdisjoint(status)
        for ev in status["evaluations"]:
            assert forbidden.isdisjoint(ev)

        st = broker.attempt_status({"attempt_id": aid})
        assert forbidden.isdisjoint(st)

        broker._pending_evaluations.pop(aid, None)
        pruned = broker.attempt_status({"attempt_id": aid})
        assert pruned == {"attempt_id": aid, "status": "completed", "terminal": True}
        assert forbidden.isdisjoint(pruned)
    finally:
        broker.close()


def test_non_disclosed_guards_cover_all_non_public_and_non_external_none():
    b_none = EvalBroker(
        profile=None,
        workroot=Path("."),
        monitor=Monitor(),
        evaluation_backend=IdleEvaluationBackend(),
        evaluation_target={"feedback": "none", "metrics": [{"id": "score", "public": True}]},
        iteration_stop=IterationStop(),
    )
    b_none._history.append(SubmitRecord(attempt_id="att-1", kind="code", payload_sha256="0" * 64,
                                       saw_last_result=True, rationale="r", changed_surface="solver"))
    b_none._scores["att-1"] = 0.5
    assert b_none._scores_disclosed() is False
    assert "completed_scores" not in b_none.iteration_status()
    assert "score" not in b_none.attempt_status({"attempt_id": "att-1"})

    b_priv = EvalBroker(
        profile=None,
        workroot=Path("."),
        monitor=Monitor(),
        evaluation_backend=IdleEvaluationBackend(),
        evaluation_target={
            "feedback": "aggregate",
            "metrics": [{"id": "m1", "public": False}, {"id": "m2", "public": False}],
        },
        iteration_stop=IterationStop(),
    )
    b_priv._history.append(SubmitRecord(attempt_id="att-1", kind="code", payload_sha256="0" * 64,
                                       saw_last_result=True, rationale="r", changed_surface="solver"))
    b_priv._scores["att-1"] = 0.5
    assert b_priv._scores_disclosed() is False
    assert "completed_scores" not in b_priv.iteration_status()
    assert "score" not in b_priv.attempt_status({"attempt_id": "att-1"})


# ---------------------------------------------------------------------------
# 2. Infra error separation, failure_stage, held_s, & final improvement_ok
# ---------------------------------------------------------------------------

def test_failure_stage_and_held_s_classification_and_sanitization():
    assert FAILURE_STAGES == frozenset({
        "lease_placement_timeout",
        "lease_readiness_timeout",
        "lease_not_ready",
        "disk_full",
        "infra_failure",
    })

    placement = PlacementTimeout(
        "secret-cluster-queue-XYZ timed out on host-node-99",
        lease_id="lease-1",
        state="FAILED",
        reason="scheduler-internal-reason-SECRET",
        handle="raw-job-handle-SECRET",
        node="secret-gpu-node-42",
        detail={"role": "heval", "waited_s": 1800.0},
    )
    f_place = classify_failure(placement)
    assert f_place.kind == "infrastructure"
    assert f_place.retryable is False
    assert f_place.code is None
    assert f_place.agent_projection() == {"kind": "infrastructure", "retryable": False}
    assert f_place.sanitized_stage() == "lease_placement_timeout"
    assert f_place.sanitized_held_s() == 0.0

    readiness = ResourceReadinessError("configured resource readiness deadline exceeded")
    assert getattr(readiness, "infrastructure", False) is True
    f_ready_direct = classify_failure(readiness)
    assert f_ready_direct.kind == "infrastructure"
    assert f_ready_direct.code is None
    assert f_ready_direct.sanitized_stage() == "lease_readiness_timeout"

    try:
        raise readiness
    except ResourceReadinessError as inner:
        wrapped = EvaluationExecutionError("secret-host-text", kind="infrastructure")
        wrapped.__cause__ = inner
        f_ready_wrapped = classify_failure(wrapped)
    assert f_ready_wrapped.kind == "infrastructure"
    assert f_ready_wrapped.code is None
    assert f_ready_wrapped.sanitized_stage() == "lease_readiness_timeout"

    ready_deadline = ReadyDeadlinePassed(
        "lease not ready on secret-node",
        deadline_s=300.0,
        phase="PROVISIONING",
        placed=False,
        lease_id="lease-2",
        state="PROVISIONING",
    )
    f_deadline = classify_failure(ready_deadline)
    assert f_deadline.code is None
    assert f_deadline.sanitized_stage() == "lease_readiness_timeout"
    assert f_deadline.sanitized_held_s() == 0.0

    not_ready = LeaseNotReady("lease failed", lease_id="lease-3", state="FAILED", handle="h-secret", node="n-secret")
    f_not_ready = classify_failure(not_ready)
    assert f_not_ready.code is None
    assert f_not_ready.sanitized_stage() == "lease_not_ready"

    disk_err = OSError(errno.ENOSPC, "No space left on device: /secret/host/mount")
    f_disk = classify_failure(disk_err)
    assert f_disk.kind == "infrastructure"
    assert f_disk.code is None
    assert f_disk.sanitized_stage() == "disk_full"

    msg_disk = RuntimeError("worker failed: No space left on device")
    f_msg_disk = classify_failure(msg_disk)
    assert f_msg_disk.kind == "infrastructure"
    assert f_msg_disk.code is None
    assert f_msg_disk.sanitized_stage() == "disk_full"

    generic_infra = classify_failure(EvaluationExecutionError("raw-infra-secret", kind="infrastructure"))
    assert generic_infra.kind == "infrastructure"
    assert generic_infra.code is None
    assert generic_infra.sanitized_stage() == "infra_failure"

    coded_infra = classify_failure(
        EvaluationExecutionError("refused", kind="infrastructure", code="driver_admission_refused")
    )
    assert coded_infra.code == "driver_admission_refused"
    assert coded_infra.sanitized_stage() == "infra_failure"

    cand = classify_failure(EvaluationExecutionError("bad candidate", kind="candidate"))
    assert cand.sanitized_stage() is None
    assert cand.sanitized_held_s() is None


def test_attempt_status_surfaces_sanitized_infra_fields_without_leaks(tmp_path):
    secret_handle = "RAW_SCHEDULER_HANDLE_999"
    secret_node = "secret-cluster-node-77"

    def make_broker(sub: Path, error: BaseException) -> EvalBroker:
        class _FailingAdapter:
            def score(self, candidate, target, *, run_dir):
                raise error

        backend = ThreadedEvaluationBackend(
            lambda _t: _FailingAdapter(),
            EvaluationCapabilities(name="fail-eval", modalities=frozenset({"program"}), candidate_kinds=frozenset({"code"})),
        )
        work = sub / "work"
        work.mkdir(parents=True, exist_ok=True)
        (work / "solver.py").write_text("print(1)\n", encoding="utf-8")
        return EvalBroker(
            profile=None,
            workroot=work,
            monitor=Monitor(),
            evaluation_backend=backend,
            evaluation_target={
                "adapter": "fail-eval",
                "modality": "program",
                "candidate_kind": "code",
                "feedback": "aggregate",
                "metrics": [{"id": "score"}],
            },
            iteration_stop=IterationStop(),
        )

    b1 = make_broker(
        tmp_path / "placement",
        PlacementTimeout(
            "placement timeout",
            lease_id="lease-p",
            state="FAILED",
            handle=secret_handle,
            node=secret_node,
            detail={"role": "heval", "queue": "secret-queue"},
        ),
    )
    try:
        ack = b1.submit_attempt({"kind": "code", "path": "solver.py", "async": True})
        st = b1.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})
        assert st["status"] == "failed"
        assert st["failure"] == {"kind": "infrastructure", "retryable": False}
        assert st["failure_stage"] == "lease_placement_timeout"
        assert st["held_s"] == 0.0
        assert st["infra_error_rate"] == 1.0
        serialized = json.dumps(st)
        assert secret_handle not in serialized
        assert secret_node not in serialized
        assert "secret-queue" not in serialized
        # Backend state preserves exact failure projection without inventing failure_code.
        state_doc = json.loads((b1._pending_evaluations[ack["attempt_id"]]["handle"].run_dir / "backend_state.json").read_text())
        assert state_doc["failure"] == {"kind": "infrastructure", "retryable": False}
        assert "failure_code" not in state_doc
        assert "placement_timeout" in state_doc["infrastructure"]
    finally:
        b1.close()

    b2 = make_broker(tmp_path / "enospc", OSError(errno.ENOSPC, "No space left on device: /var/lib/secret"))
    try:
        ack2 = b2.submit_attempt({"kind": "code", "path": "solver.py", "async": True})
        st2 = b2.wait_attempt({"attempt_id": ack2["attempt_id"], "timeout_s": 5})
        assert st2["status"] == "failed"
        assert st2["failure_stage"] == "disk_full"
        assert st2["infra_error_rate"] == 1.0
        assert "/var/lib/secret" not in json.dumps(st2)
    finally:
        b2.close()


def test_last_result_attaches_infra_error_rate_from_outcomes_and_metadata(tmp_path):
    assert {"infra_error_rate", "failure_stage", "held_s"} <= AGENT_VISIBLE_RESULT_FIELDS

    broker = _scalar_broker(tmp_path)
    try:
        outcomes = outcome_classes.summarize(
            {"i1": "scored", "i2": "scored", "i3": "rejected", "i4": "error"},
            scores={"i1": 1.0, "i2": 0.5},
            metric="score",
        )
        _submit_sync_candidate(
            broker,
            tmp_path / "work",
            "o1.json",
            {"score": 0.75, "metadata": {"outcomes": outcomes}},
        )
        res = broker.last_result()
        assert res["infra_error_rate"] == pytest.approx(0.25)
        assert "infra_error_rate" not in res["metrics"]
        assert res["metrics"] == {"score": 0.75}

        _submit_sync_candidate(
            broker,
            tmp_path / "work",
            "o2.json",
            {"score": 0.80, "metadata": {"infra_error_rate": 0.5, "outcomes": outcomes}},
        )
        res2 = broker.last_result()
        assert res2["infra_error_rate"] == pytest.approx(0.5)
        assert "infra_error_rate" not in res2["metrics"]
    finally:
        broker.close()

    # feedback="none" strictly withholds receipt-level infra_error_rate as well.
    b_none = _scalar_broker(tmp_path / "none_mode", feedback="none")
    try:
        _submit_sync_candidate(
            b_none,
            tmp_path / "none_mode/work",
            "o_none.json",
            {"score": 0.5, "metadata": {"outcomes": outcomes, "infra_error_rate": 0.25}},
        )
        res_none = b_none.last_result()
        assert "infra_error_rate" not in res_none
        assert res_none["metrics"] == {}
    finally:
        b_none.close()


def test_final_protocol_does_not_emit_misleading_improvement_ok_false(tmp_path):
    cand_dir = tmp_path / "frozen/selected"
    cand_dir.mkdir(parents=True)
    (cand_dir / "run.sh").write_text("echo ok\n", encoding="utf-8")
    digest = payload_digest(kind="code", answers={}, path=cand_dir)

    class _FinalAdapter:
        name = "final-stub"

        def prepare(self, target, *, run_dir):
            return run_dir

        def score(self, candidate, target, *, run_dir):
            return EvaluationReceipt(
                adapter=self.name,
                evaluator_fingerprint="eval@sha256:final",
                model_fingerprint=target["execution_context"]["candidate_sha256"],
                metrics={"score": 0.9},
            )

    backend = ThreadedEvaluationBackend(
        lambda _t: _FinalAdapter(),
        EvaluationCapabilities(name="final-stub", modalities=frozenset({"program"}), candidate_kinds=frozenset({"code"})),
    )
    journal_path = tmp_path / "run/trajectory.jsonl"
    final = EvalBroker.open_final(
        {
            "adapter": "final-stub",
            "modality": "program",
            "candidate_kind": "code",
            "feedback": "aggregate",
            "split": "test",
            "metrics": [{"id": "score", "direction": "maximize", "public": True}],
            "evaluator_runtime": {"fingerprint": "eval@sha256:final"},
        },
        receipt_root=tmp_path / "run/final_evaluation",
        evaluation_backend=backend,
        monitor=Monitor(journal=TrajectoryJournal(journal_path)),
    )
    try:
        designated = DesignatedCandidate(
            label="selected",
            attempt_id="att-best",
            kind="code",
            source_path=cand_dir,
            recorded_sha256=digest,
            purpose="selected",
        )
        answer = final.submit_attempt({"kind": "code"}, designated=designated)
        assert answer["accepted"] is True
        assert answer["status"] == "completed"
        # Non-disclosed in final_protocol: score history keys are omitted!
        status = final.iteration_status()
        for key in ("completed_scores", "score", "best_scored_attempt_id", "best_score", "designated_attempt_id"):
            assert key not in status
        assert "score" not in final.attempt_status({"attempt_id": answer["attempt_id"]})
        # No misleading improvement_ok=False on submit or evidence rows.
        rows = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert not any(row.get("event") == "evidence" for row in rows)
        submit_rows = [row for row in rows if row.get("event") == "submit"]
        assert len(submit_rows) == 1
        assert "improvement_ok" not in submit_rows[0]
        assert final._last_result["improvement_ok"] is None
        assert final._last_result["evidence_ok"] is None
        assert final._last_result["monitor"] is None
    finally:
        final.close()


# ---------------------------------------------------------------------------
# 3. DeclaredApiBound: opt-in admit_thinking
# ---------------------------------------------------------------------------

def test_declared_api_bound_admit_thinking_opt_in_and_strict_bounds():
    plain = create_api_bound(driver=driver(), max_output_tokens=2048)
    assert "admit_thinking" not in plain.capabilities()
    with pytest.raises(ValueError, match="request feature is outside the declared API bound"):
        plain.bound_request("/chat/completions", _judge(max_tokens=256, thinking={"type": "disabled"}))

    admitting = create_api_bound(driver=driver(), max_output_tokens=2048, admit_thinking=True)
    assert admitting.capabilities()["admit_thinking"] is True

    for valid_thinking in (
        {"type": "disabled"},
        {"type": "disabled", "budget_tokens": None},
        {"type": "adaptive"},
        {"type": "adaptive", "budget_tokens": None},
        {"type": "enabled"},
        {"type": "enabled", "budget_tokens": 128},
        {"type": "enabled", "budget_tokens": 256},
    ):
        payload = _judge(max_tokens=256, thinking=valid_thinking)
        assert admitting.bound_request("/chat/completions", payload) == len(payload) + 1024 + 32 + 256

    # Invalid thinking shapes and out-of-bounds budgets are refused.
    for invalid_thinking in (
        "disabled",
        None,
        {},
        {"type": "auto"},
        {"type": "disabled", "budget_tokens": 64},
        {"type": "adaptive", "budget_tokens": 64},
        {"type": "enabled", "budget_tokens": 0},
        {"type": "enabled", "budget_tokens": -1},
        {"type": "enabled", "budget_tokens": True},
        {"type": "enabled", "budget_tokens": 257},  # exceeds request output allowance (256)
        {"type": "enabled", "budget_tokens": 4096},  # exceeds max_output_tokens (2048)
        {"type": "enabled", "budget_tokens": 64, "extra": 1},
    ):
        with pytest.raises(ValueError, match="unsupported thinking configuration"):
            admitting.bound_request("/chat/completions", _judge(max_tokens=256, thinking=invalid_thinking))

    # Option validation and chat-completions-only restriction.
    for bad_opt in ("yes", 1, None):
        with pytest.raises(ValueError):
            create_api_bound(driver=driver(), max_output_tokens=2048, admit_thinking=bad_opt)

    with pytest.raises(ValueError, match="chat completions only"):
        create_api_bound(
            driver=driver(api_protocol="responses", output_limit_parameter="max_output_tokens"),
            max_output_tokens=2048,
            admit_thinking=True,
        )

    # Admitting thinking widens nothing else.
    with pytest.raises(ValueError, match="request feature is outside the declared API bound"):
        admitting.bound_request("/chat/completions", _judge(max_tokens=256, thinking={"type": "disabled"}, logit_bias={}))
