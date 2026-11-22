"""Real evaluator execution through the versioned lifecycle boundary."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter


def _factory(script):
    return lambda target: CommandEvaluationAdapter(
        "command", (sys.executable, str(script), "{candidate}", "{receipt}"), "eval@sha256:test",
    )


def _target():
    return {"adapter": "command", "modality": "llm", "candidate_kind": "code", "feedback": "aggregate",
            "metrics": [{"id": "score"}], "evaluator_runtime": {"fingerprint": "eval@sha256:test"}}


def _wait_file(path):
    deadline = time.monotonic() + 5
    while not path.is_file():
        if time.monotonic() > deadline:
            pytest.fail(f"evaluator did not create {path.name}")
        time.sleep(0.01)


def test_evaluation_returns_handle_and_wait_timeout_keeps_live_run(tmp_path):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
    script = tmp_path / "evaluate.py"
    script.write_text(
        "import pathlib,time,json,sys\n"
        "run=pathlib.Path(sys.argv[2]).parent\n"
        "(run/'started').write_text('started')\n"
        "while not (run/'release').exists(): time.sleep(0.01)\n"
        "json.dump({'metrics': {'score': float(pathlib.Path(sys.argv[1]).read_text())}},open(sys.argv[2],'w'))\n",
        encoding="utf-8",
    )
    candidate = tmp_path / "candidate.txt"
    candidate.write_text("0.75", encoding="utf-8")
    backend = ThreadedEvaluationBackend(_factory(script), EvaluationCapabilities(name="command", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"})))
    run = tmp_path / "job"
    try:
        handle = backend.evaluate(candidate, _target(), run_dir=run)
        _wait_file(run / "started")
        assert backend.status(handle).state == "running"
        with pytest.raises(TimeoutError):
            backend.wait(handle, timeout_s=0.01)
        assert backend.status(handle).state == "running"
        assert backend.receipt(handle) is None
        (run / "release").write_text("go", encoding="utf-8")
        assert backend.wait(handle, timeout_s=5).state == "completed"
        assert backend.receipt(handle).metrics == {"score": 0.75}
        assert backend.usage(handle)["wall_s"] > 0
        assert backend.usage(handle)["gpu_s"] is None
    finally:
        run.mkdir(exist_ok=True)
        (run / "release").touch()
        backend.close()


def test_backend_capability_requirements_reject_before_evaluator_execution(tmp_path):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationCapabilityError, ThreadedEvaluationBackend
    script = tmp_path / "must-not-run.py"
    script.write_text("raise AssertionError('evaluator must not start')", encoding="utf-8")
    backend = ThreadedEvaluationBackend(_factory(script), EvaluationCapabilities(name="command", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"})))
    try:
        target = _target()
        target["modality"] = "vlm"
        with pytest.raises(EvaluationCapabilityError):
            backend.evaluate(tmp_path / "candidate", target, run_dir=tmp_path / "job")
        assert not (tmp_path / "job").exists()
        target = _target()
        target["required_capabilities"] = ["cancel_running"]
        with pytest.raises(EvaluationCapabilityError):
            backend.evaluate(tmp_path / "candidate", target, run_dir=tmp_path / "job")
    finally:
        backend.close()


def test_completed_receipt_resumes_without_new_evaluation_and_rejects_tampering(tmp_path):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationBackendError, ThreadedEvaluationBackend
    script = tmp_path / "evaluate.py"
    script.write_text("import json,sys; json.dump({'metrics': {'score': 0.8}},open(sys.argv[2],'w'))", encoding="utf-8")
    candidate = tmp_path / "candidate"
    candidate.write_text("model", encoding="utf-8")
    caps = EvaluationCapabilities(name="command", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"}))
    first = ThreadedEvaluationBackend(_factory(script), caps)
    try:
        handle = first.evaluate(candidate, _target(), run_dir=tmp_path / "job")
        first.wait(handle, timeout_s=5)
    finally:
        first.close()
    script.unlink()  # Resumption must not try to re-execute the command.
    resumed = ThreadedEvaluationBackend(_factory(script), caps)
    try:
        assert resumed.resume(handle) == handle
        assert resumed.receipt(handle).metrics == {"score": 0.8}
        assert resumed.status(handle).state == "completed"
        document = json.loads((tmp_path / "job" / "backend_state.json").read_text(encoding="utf-8"))
        document["receipt"]["metrics"]["score"] = 1.0
        (tmp_path / "job" / "backend_state.json").write_text(json.dumps(document), encoding="utf-8")
        third = ThreadedEvaluationBackend(_factory(script), caps)
        try:
            with pytest.raises(EvaluationBackendError):
                third.resume(handle)
        finally:
            third.close()
    finally:
        resumed.close()


def test_bridge_does_not_claim_running_cancel_or_live_resume(tmp_path):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationCapabilityError, ThreadedEvaluationBackend
    script = tmp_path / "evaluate.py"
    script.write_text(
        "import pathlib,time,json,sys\n"
        "run=pathlib.Path(sys.argv[2]).parent\n"
        "(run/'started').touch()\n"
        "while not (run/'release').exists(): time.sleep(0.01)\n"
        "json.dump({'metrics': {'score': 0.5}},open(sys.argv[2],'w'))\n",
        encoding="utf-8",
    )
    caps = EvaluationCapabilities(name="command", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"}))
    backend = ThreadedEvaluationBackend(_factory(script), caps)
    candidate = tmp_path / "candidate"
    candidate.write_text("model", encoding="utf-8")
    run = tmp_path / "job"
    try:
        handle = backend.evaluate(candidate, _target(), run_dir=run)
        _wait_file(run / "started")
        with pytest.raises(EvaluationCapabilityError):
            backend.cancel(handle)
        with pytest.raises(EvaluationCapabilityError):
            backend.resume(handle)
        assert backend.status(handle).state == "running"
    finally:
        run.mkdir(exist_ok=True)
        (run / "release").touch()
        backend.close()


def test_failed_evaluator_is_terminal_and_has_no_completed_receipt(tmp_path):
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
    script = tmp_path / "evaluate.py"
    script.write_text("import sys; sys.exit(7)", encoding="utf-8")
    candidate = tmp_path / "candidate"
    candidate.write_text("model", encoding="utf-8")
    backend = ThreadedEvaluationBackend(_factory(script), EvaluationCapabilities(name="command", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"})))
    try:
        handle = backend.evaluate(candidate, _target(), run_dir=tmp_path / "job")
        status = backend.wait(handle, timeout_s=5)
        assert status.state == "failed"
        assert "7" in status.error
        assert backend.receipt(handle) is None
    finally:
        backend.close()


def test_queued_cancellation_is_terminal_without_starting_second_evaluator(tmp_path):
    import threading
    from multivac_rsi.adapters import EvaluationReceipt
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
    started = threading.Event()
    release = threading.Event()
    class Adapter:
        def score(self, candidate, target, *, run_dir):
            if candidate == "first":
                started.set()
                assert release.wait(5)
            else:
                (tmp_path / "second-started").touch()
            return EvaluationReceipt("command", "eval@sha256:test", None, {"score": .5})
    backend = ThreadedEvaluationBackend(lambda target: Adapter(), EvaluationCapabilities(name="command", modalities=frozenset({"llm"}), candidate_kinds=frozenset({"code"})))
    try:
        first = backend.evaluate("first", _target(), run_dir=tmp_path / "first")
        assert started.wait(5)
        second = backend.evaluate("second", _target(), run_dir=tmp_path / "second")
        assert backend.cancel(second).state == "cancelled"
        assert backend.wait(second, timeout_s=.01).state == "cancelled"
        assert not (tmp_path / "second-started").exists()
    finally:
        release.set()
        backend.close()
