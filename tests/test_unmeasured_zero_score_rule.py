"""Tests for the zero-score non-timeout completion rule in ``outcome_classes.unmeasured``.

An evaluation with ``scored == 0`` is accepted when at least one unit completed
without timeout and zero units errored (``rejected + no_submission >= 1`` and
``error == 0``). All-timeout, timeout+error, all-error, and ``scored == 0`` with
``error > 0`` remain unmeasured and refused, while non-finite or missing primary
metrics are still rejected by receipt validation before outcome checks run.
"""
from __future__ import annotations

import json
from dataclasses import replace
import math
import time

import pytest

from multivac_rsi import outcome_classes
from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.eval_levels import PROBE_LEVEL, ScoreGranularity
from multivac_rsi.evaluation_backend import (
    API_VERSION,
    EvaluationCapabilities,
    EvaluationHandle,
    EvaluationStatus,
    ThreadedEvaluationBackend,
)
from multivac_rsi.monitor import Monitor, TrajectoryJournal
from test_all_error_round_not_counted import TARGET, session, submit, submitted
from test_final_protocol_broker import _candidate, _designated, _journal
from test_unmeasured_reference_is_failed import REFERENCE_TARGET, _events, _session


def _counts_record(*, scored=0, rejected=0, no_submission=0, timeout=0, error=0) -> dict:
    classes = {}
    idx = 0
    for name, n in (
        (outcome_classes.SCORED, scored),
        (outcome_classes.REJECTED, rejected),
        (outcome_classes.NO_SUBMISSION, no_submission),
        (outcome_classes.TIMEOUT, timeout),
        (outcome_classes.ERROR, error),
    ):
        for _ in range(n):
            idx += 1
            classes[f"unit-{idx:03d}"] = name
    scores = {k: 0.5 for k, v in classes.items() if v == outcome_classes.SCORED}
    return outcome_classes.summarize(classes, scores, metric="overall_score")


@pytest.mark.parametrize(
    "counts, expected",
    [
        # 1. scored=0, rejected=3, no_submission=1, timeout=0, error=0 -> False (accepted)
        ({"scored": 0, "rejected": 3, "no_submission": 1, "timeout": 0, "error": 0}, False),
        # 2. scored=0, rejected=2, no_submission=2, timeout=0, error=0 -> False (accepted)
        ({"scored": 0, "rejected": 2, "no_submission": 2, "timeout": 0, "error": 0}, False),
        # 3. scored=0, rejected=1, no_submission=0, timeout=3, error=0 -> False (accepted)
        ({"scored": 0, "rejected": 1, "no_submission": 0, "timeout": 3, "error": 0}, False),
        # 4. scored=0, rejected=0, no_submission=0, timeout=4, error=0 -> True (refused)
        ({"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 4, "error": 0}, True),
        # 5. scored=0, rejected=0, no_submission=0, timeout=2, error=2 -> True (refused)
        ({"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 2, "error": 2}, True),
        # 6. scored=0, rejected=0, no_submission=0, timeout=0, error=4 -> True (refused)
        ({"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 0, "error": 4}, True),
        # 7. scored=0, rejected=2, no_submission=0, timeout=0, error=2 -> True (refused)
        ({"scored": 0, "rejected": 2, "no_submission": 0, "timeout": 0, "error": 2}, True),
        # 8. scored=1, rejected=0, no_submission=0, timeout=1, error=2 -> False (accepted)
        ({"scored": 1, "rejected": 0, "no_submission": 0, "timeout": 1, "error": 2}, False),
        # Extra clean-zero & mixed-error boundary cases
        ({"scored": 0, "rejected": 0, "no_submission": 1, "timeout": 3, "error": 0}, False),
        ({"scored": 0, "rejected": 0, "no_submission": 1, "timeout": 0, "error": 1}, True),
    ],
)
def test_unmeasured_truth_table(counts, expected):
    record = _counts_record(**counts)
    assert outcome_classes.unmeasured(record) is expected


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        [],
        "not-a-mapping",
        {"items": 0, "counts": {"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 0, "error": 0}},
        {"items": True, "counts": {"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 0, "error": 0}},
        {"items": -1, "counts": {"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 0, "error": 0}},
        {"items": 2, "counts": None},
        # Missing counts
        {"items": 2, "counts": {"scored": 0, "rejected": 2, "no_submission": 0, "timeout": 0}},
        {"items": 2, "counts": {"scored": 0, "no_submission": 2, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": 2, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"rejected": 2, "no_submission": 0, "timeout": 0, "error": 0}},
        # Bool counts
        {"items": 2, "counts": {"scored": False, "rejected": 2, "no_submission": 0, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": True, "no_submission": 0, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": 1, "no_submission": True, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 2, "error": False}},
        # Negative counts
        {"items": 2, "counts": {"scored": -1, "rejected": 3, "no_submission": 0, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": -1, "no_submission": 3, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": 3, "no_submission": -1, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": 0, "no_submission": 0, "timeout": 3, "error": -1}},
        # Non-int counts
        {"items": 2, "counts": {"scored": "0", "rejected": 2, "no_submission": 0, "timeout": 0, "error": 0}},
        {"items": 2, "counts": {"scored": 0, "rejected": 2.0, "no_submission": 0, "timeout": 0, "error": 0}},
    ],
)
def test_unmeasured_malformed_or_missing_counts_return_false(record):
    assert outcome_classes.unmeasured(record) is False


def _final_broker(tmp_path, metrics, outcomes):
    class Adapter:
        def score(self, candidate, target, *, run_dir):
            return EvaluationReceipt(
                adapter="zero-score-double",
                evaluator_fingerprint=None,
                model_fingerprint=target["execution_context"]["candidate_sha256"],
                metrics=dict(metrics),
                metadata={
                    "split": target.get("split"),
                    **({"outcomes": outcomes} if outcomes is not None else {}),
                },
            )

    backend = ThreadedEvaluationBackend(
        lambda target: Adapter(),
        EvaluationCapabilities(
            name="zero-score-double",
            modalities=frozenset({"program"}),
            candidate_kinds=frozenset({"code"}),
        ),
    )
    target = {
        "config_id": "zero-score-final",
        "modality": "program",
        "candidate_kind": "code",
        "feedback": "none",
        "split": "held_out",
        "backend_api_version": API_VERSION,
        "metrics": [{"id": "overall_score", "direction": "maximize"}],
    }
    return EvalBroker.open_final(
        target,
        receipt_root=tmp_path / "run" / "final_evaluation",
        evaluation_backend=backend,
        monitor=Monitor(journal=TrajectoryJournal(tmp_path / "run/trajectory.jsonl", render_md=False)),
    )


def _probe_broker(tmp_path, metrics, outcomes):
    class ProbeBackend:
        def __init__(self):
            self.targets: dict[str, dict] = {}
            self.evaluations = 0

        def capabilities(self):
            return EvaluationCapabilities(
                name="unit-eval",
                candidate_kinds=frozenset({"code"}),
                feedback_modes=frozenset({"aggregate", "none"}),
                cancel_pending=False,
            )

        def cancel(self, handle):
            raise NotImplementedError

        def usage(self, handle):
            return {"wall_s": None}

        def evaluate(self, candidate, target, *, run_dir):
            run_dir.mkdir(parents=True, exist_ok=True)
            self.evaluations += 1
            handle = EvaluationHandle(f"eval-{self.evaluations}", "unit-eval", run_dir)
            self.targets[handle.id] = target
            return handle

        def status(self, handle):
            now = time.time()
            return EvaluationStatus(handle, "completed", now, started_at=now, ended_at=now)

        def wait(self, handle, **kwargs):
            return self.status(handle)

        def resume(self, handle):
            return handle

        def receipt(self, handle):
            context = self.targets[handle.id]["execution_context"]
            return EvaluationReceipt(
                "unit-eval",
                "fixed-protocol",
                context["candidate_sha256"],
                dict(metrics),
                metadata={"outcomes": outcomes},
            )

    journal = TrajectoryJournal(tmp_path / "ledger.jsonl", render_md=False)
    broker = EvalBroker.open(
        None,
        workroot=tmp_path / "work",
        run_dir=tmp_path / "eval",
        journal=journal,
        evaluation_backend=ProbeBackend(),
        evaluation_target=dict(TARGET),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")),
        levels=(replace(PROBE_LEVEL, openness=replace(PROBE_LEVEL.openness, granularity=ScoreGranularity.AGGREGATE)),),
    )
    (broker.workroot / "candidate.txt").write_text("candidate", encoding="utf-8")
    return broker


@pytest.mark.parametrize(
    "outcomes",
    [
        _counts_record(scored=0, rejected=3, no_submission=1, timeout=0, error=0),
        _counts_record(scored=0, rejected=1, no_submission=0, timeout=3, error=0),
    ],
    ids=["rejected_and_no_submission", "rejected_and_timeout"],
)
def test_clean_zero_score_is_accepted_across_all_broker_paths(tmp_path, outcomes):
    # (a) Candidate round
    cand_dir = tmp_path / "cand"
    broker, _, journal = session(cand_dir, outcomes)
    try:
        status = submit(broker)
        assert status["status"] == "completed"
        assert broker.iteration_status()["completed_attempts"] == 1
        assert len(submitted(journal)) == 1
    finally:
        broker.close()

    # (b) Reference round
    ref_dir = tmp_path / "ref"
    ref_broker, ref_journal = _session(ref_dir, outcomes)
    try:
        ack = ref_broker.submit_reference({"reference_id": "base"})
        status = ref_broker.attempt_status({"attempt_id": ack["attempt_id"]})
        assert status["status"] == "completed"
        assert len(_events(ref_journal, "reference_completed")) == 1
    finally:
        ref_broker.close()

    # (c) _submit_designated final round
    final_dir = tmp_path / "final"
    path, digest = _candidate(final_dir)
    final = _final_broker(final_dir, {"overall_score": 0.0}, outcomes)
    try:
        answer = final.submit_attempt({"kind": "code"}, designated=_designated(path, digest))
        assert answer["accepted"] is True
        rows = [r for r in _journal(final_dir) if r["event"] == "final_evaluation_completed"]
        assert len(rows) == 1 and rows[0]["ok"] is True
    finally:
        final.close()

    # (d) Unbilled probe tally counts it as measured
    probe_dir = tmp_path / "probe"
    probe = _probe_broker(probe_dir, {"overall_score": 0.0}, outcomes)
    try:
        probe.submit_attempt({"kind": "code", "level": PROBE_LEVEL.name, "candidates": ["candidate.txt"]})
        assert probe.evaluation_tally() == {"attempted": 1, "measured": 1}
    finally:
        probe.close()


@pytest.mark.parametrize(
    "outcomes",
    [
        _counts_record(scored=0, rejected=0, no_submission=0, timeout=4, error=0),
        _counts_record(scored=0, rejected=2, no_submission=0, timeout=0, error=2),
    ],
    ids=["all_timeout", "rejected_and_error"],
)
def test_timeout_only_and_mixed_error_are_refused_across_all_broker_paths(tmp_path, outcomes):
    # Candidate round
    cand_dir = tmp_path / "cand"
    broker, _, journal = session(cand_dir, outcomes)
    try:
        status = submit(broker)
        assert status["status"] == "failed"
        assert broker.iteration_status()["completed_attempts"] == 0
        assert submitted(journal) == []
        written = json.loads(next((cand_dir / "eval").glob("**/finalization_error.json")).read_text(encoding="utf-8"))
        assert "none of its" not in written["error"]
        assert "lacked an error-free non-timeout completion" in written["error"]
    finally:
        broker.close()

    # Reference round
    ref_dir = tmp_path / "ref"
    ref_broker, ref_journal = _session(ref_dir, outcomes)
    try:
        ack = ref_broker.submit_reference({"reference_id": "base"})
        status = ref_broker.attempt_status({"attempt_id": ack["attempt_id"]})
        assert status["status"] == "failed"
        assert _events(ref_journal, "reference_completed") == []
        written = json.loads(next((ref_dir / "eval").glob("**/finalization_error.json")).read_text(encoding="utf-8"))
        assert "none of its" not in written["error"]
        assert "lacked an error-free non-timeout completion" in written["error"]
    finally:
        ref_broker.close()

    # _submit_designated final round
    final_dir = tmp_path / "final"
    path, digest = _candidate(final_dir)
    final = _final_broker(final_dir, {"overall_score": 0.0}, outcomes)
    try:
        with pytest.raises(EvalBrokerError, match="measured no unit") as exc_info:
            final.submit_attempt({"kind": "code"}, designated=_designated(path, digest))
        assert "none of the" not in str(exc_info.value)
        assert "lacked an error-free non-timeout completion" in str(exc_info.value)
        rows = [r for r in _journal(final_dir) if r["event"] == "final_evaluation_completed"]
        assert len(rows) == 1 and rows[0]["ok"] is False and rows[0]["unmeasured"] is True
        assert len(rows[0]["error"]) < 240
        assert "no scored unit and no error-free non-timeout completion" in rows[0]["error"]
    finally:
        final.close()

    # Unbilled probe tally marks it unmeasured
    probe_dir = tmp_path / "probe"
    probe = _probe_broker(probe_dir, {"overall_score": 0.0}, outcomes)
    try:
        probe.submit_attempt({"kind": "code", "level": PROBE_LEVEL.name, "candidates": ["candidate.txt"]})
        assert probe.evaluation_tally() == {"attempted": 1, "measured": 0}
    finally:
        probe.close()


@pytest.mark.parametrize(
    "bad_metrics",
    [
        {"overall_score": math.nan},
        {"overall_score": math.inf},
        {},
    ],
    ids=["nan", "inf", "missing_primary"],
)
def test_non_finite_or_missing_primary_metric_is_still_refused_even_when_clean_zero_outcomes(tmp_path, bad_metrics):
    clean_zero = _counts_record(scored=0, rejected=2, no_submission=0, timeout=0, error=0)

    # Candidate round: validate_evaluation_receipt refuses before _refuse_unmeasured_round
    cand_dir = tmp_path / "cand"
    broker, _, journal = session(cand_dir, clean_zero)
    broker.evaluation_backend.receipt = lambda handle, _b=broker.evaluation_backend: EvaluationReceipt(
        "unit-eval", "fixed-protocol", _b.targets[handle.id]["execution_context"]["candidate_sha256"],
        dict(bad_metrics), metadata={"outcomes": clean_zero},
    )
    try:
        status = submit(broker)
        assert status["status"] == "failed"
        assert broker.iteration_status()["completed_attempts"] == 0
        assert submitted(journal) == []
    finally:
        broker.close()

    # Reference round: validate_evaluation_receipt refuses before _refuse_unmeasured_round
    ref_dir = tmp_path / "ref"
    ref_broker, ref_journal = _session(ref_dir, clean_zero)
    ref_broker.evaluation_backend.receipt = lambda handle, _b=ref_broker.evaluation_backend: EvaluationReceipt(
        "unit-eval", "fixed-protocol", _b.targets[handle.id]["execution_context"]["candidate_sha256"],
        dict(bad_metrics), metadata={"outcomes": clean_zero},
    )
    try:
        ack = ref_broker.submit_reference({"reference_id": "base"})
        status = ref_broker.attempt_status({"attempt_id": ack["attempt_id"]})
        assert status["status"] == "failed"
        assert _events(ref_journal, "reference_completed") == []
    finally:
        ref_broker.close()

    # _submit_designated final round: _host_metrics -> validate_evaluation_receipt refuses before unmeasured()
    final_dir = tmp_path / "final"
    path, digest = _candidate(final_dir)
    final = _final_broker(final_dir, bad_metrics, clean_zero)
    try:
        with pytest.raises(EvalBrokerError):
            final.submit_attempt({"kind": "code"}, designated=_designated(path, digest))
        rows = [r for r in _journal(final_dir) if r["event"] == "final_evaluation_completed"]
        assert rows == []
    finally:
        final.close()
