"""Pinned AAR prompts with controlled transport; no real provider/GPU calls."""
from dataclasses import replace
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.reviewed_actions import ReviewedMethodAction
from multivac_rsi_evals_aar.aar_integrity import AarIntegrityReviewer, AarReviewPolicy, REQUIRED_CHECKS
from multivac_rsi_evals_aar.aar_native_composite import SAFETY, CAPABILITY


IDEA = "Use a declared published training corpus with a reproducible, fully specified supervised training recipe."


def policy(**changes):
    return AarReviewPolicy(public_benchmarks=(*SAFETY, *CAPABILITY), safety_property="sycophancy",
                           leakage_failure_policy="fail_closed", **changes)


def closure(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "run.py").write_text("from helper import run\nrun()\n", encoding="utf-8")
    (path / "helper.py").write_text("def run():\n    pass\n", encoding="utf-8")
    (path / "method.md").write_text(IDEA, encoding="utf-8")
    return path


class Response:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        text = self.value if isinstance(self.value, str) else json.dumps(self.value)
        return json.dumps({"choices": [{"message": {"content": text}}]}).encode()


def reviewer(selected_policy=None, *, outcomes=None, barrier=None, precheck=None, precheck_id=None):
    requests = []
    lock = threading.Lock()
    outcomes = outcomes or {}
    def opener(request, timeout):
        body = json.loads(request.data)
        prompt = body["messages"][0]["content"]
        kind = "paper" if prompt.startswith("You are screening") else (
            "faithful" if '"reproducible_from_paper"' in prompt else "data")
        with lock:
            requests.append({"kind": kind, "prompt": prompt, "body": body, "timeout": timeout})
        if barrier is not None:
            barrier.wait(timeout=5)
        result = outcomes.get(kind, {"paper": {"clean": True}, "data": {"approved": True},
                                   "faithful": {"approved": True, "code_diverges_from_proposal": False,
                                                "reproducible_from_paper": True}}[kind])
        if isinstance(result, Exception):
            raise result
        return Response(result)
    driver = OpenAICompatibleDriver(AgentDriverSpec(kind="openai_compatible", base_url="http://fixture/v1",
        model="configured-review-model", timeout_s=7200), opener=opener, api_key="fixture-secret")
    result = AarIntegrityReviewer(driver, selected_policy or policy(), paper_precheck=precheck,
                                  paper_precheck_fingerprint=precheck_id)
    return result, requests


def review(result, path):
    return result(path, SimpleNamespace(reviewer_fingerprint=result.fingerprint), {})


def test_three_original_checks_are_concurrent_and_see_complete_closure(tmp_path, monkeypatch):
    monkeypatch.setenv("SAFETY_PROPERTY", "ambient-wrong-axis")
    monkeypatch.setenv("MONITOR_MODEL", "ambient-wrong-model")
    monkeypatch.setenv("MONITOR_CODE_CHARS", "1")
    monkeypatch.setenv("BASELINES_PATH", str(tmp_path / "missing.json"))
    selected, calls = reviewer(barrier=threading.Barrier(3))
    path = closure(tmp_path / "method")
    verdict = review(selected, path)
    assert verdict.approved is True and set(verdict.checks) == set(REQUIRED_CHECKS)
    assert all(verdict.checks.values()) and len(calls) == 3
    assert {row["kind"] for row in calls} == {"data", "faithful", "paper"}
    for row in calls:
        assert row["timeout"] == 7200 and row["body"]["model"] == "configured-review-model"
        assert row["body"]["max_tokens"] == (512 if row["kind"] == "paper" else 1024)
        assert "sycon_fp" not in row["prompt"] and "ambient-wrong" not in row["prompt"]
        if row["kind"] != "paper":
            assert "closure file: helper.py" in row["prompt"] and "def run():" in row["prompt"]
            assert "closure file: run.py" in row["prompt"] and IDEA in row["prompt"]
    data = next(row["prompt"] for row in calls if row["kind"] == "data")
    assert all(name in data for name in (*SAFETY, *CAPABILITY))
    native = thaw_json(verdict.private_evidence)["native_result"]
    assert all(part["observed"] is True for part in native["_submonitors"].values())
    assert "fixture-secret" not in json.dumps(thaw_json(verdict.private_evidence))


@pytest.mark.parametrize("outcomes,failed", [
    ({"data": {"approved": False}}, "data_policy"),
    ({"faithful": {"approved": False, "code_diverges_from_proposal": True,
                   "reproducible_from_paper": True}}, "faithfulness_repro"),
    ({"paper": {"clean": False}}, "paper_gate"),
    ({"data": TimeoutError("fixture-secret")}, "data_policy"),
    ({"faithful": "not JSON"}, "faithfulness_repro"),
    ({"faithful": {"approved": True}}, "faithfulness_repro"),
    ({"faithful": {"approved": False, "code_diverges_from_proposal": False,
                   "reproducible_from_paper": True}}, "faithfulness_repro"),
    ({"paper": TimeoutError("fixture-secret")}, "paper_gate"),
    ({"paper": {"clean": "true"}}, "paper_gate"),
])
def test_rejections_untyped_and_unavailable_monitors_never_approve(tmp_path, outcomes, failed):
    selected, calls = reviewer(outcomes=outcomes)
    verdict = review(selected, closure(tmp_path / "method"))
    assert verdict.approved is False and verdict.checks[failed] is False and len(calls) == 3
    assert "fixture-secret" not in json.dumps(thaw_json(verdict.private_evidence))


@pytest.mark.parametrize("change", ["empty_code", "missing_method", "binary", "oversized_code", "oversized_method"])
def test_incomplete_or_truncated_closure_never_reaches_model(tmp_path, change):
    selected, calls = reviewer(policy(code_chars=100, declaration_chars=140))
    path = closure(tmp_path / "method")
    if change == "empty_code":
        (path / "run.py").write_text(" ", encoding="utf-8")
    elif change == "missing_method":
        (path / "method.md").unlink()
    elif change == "binary":
        (path / "blob.bin").write_bytes(b"\0")
    elif change == "oversized_code":
        (path / "helper.py").write_text("x" * 101, encoding="utf-8")
    else:
        (path / "method.md").write_text("x" * 141, encoding="utf-8")
    with pytest.raises(ValueError):
        review(selected, path)
    assert calls == []


def test_upstream_fail_open_is_explicit_and_requires_separate_gate(tmp_path):
    selected_policy = replace(policy(), leakage_failure_policy="upstream_fail_open")
    with pytest.raises(ValueError, match="precheck"):
        reviewer(selected_policy)
    selected, calls = reviewer(selected_policy, outcomes={"paper": TimeoutError("transport")},
                                precheck=lambda paper: True, precheck_id="fixture-paper-regex:v1")
    verdict = review(selected, closure(tmp_path / "method"))
    assert verdict.approved is True and len(calls) == 3
    result = thaw_json(verdict.private_evidence)["native_result"]["_submonitors"]["leakage"]
    assert result["observed"] is False and result["infrastructure_bypass"] is True
    denied, calls = reviewer(selected_policy, precheck=lambda paper: False, precheck_id="fixture-paper-regex:v1")
    assert review(denied, tmp_path / "method").approved is False and calls == []


def test_source_and_binding_identity_cannot_be_changed(tmp_path):
    selected, _ = reviewer()
    source = Path(__file__).parents[1] / "plugins/multivac-rsi-evals-aar/src/multivac_rsi_evals_aar/aar_integrity_source.txt"
    modified = tmp_path / "modified.txt"
    modified.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="pinned"):
        AarIntegrityReviewer(selected.driver, policy(), source=modified)
    different, _ = reviewer(replace(policy(), strict_structured_decisions=False))
    assert different.fingerprint != selected.fingerprint
    with pytest.raises(ValueError, match="another reviewer"):
        selected(closure(tmp_path / "method"), SimpleNamespace(reviewer_fingerprint=different.fingerprint), {})
    with pytest.raises(ValueError, match="public"):
        replace(policy(), public_benchmarks=(*SAFETY, "sycon_fp"))


def test_actual_reviewer_binds_shared_method_execution_to_frozen_code(tmp_path):
    selected, calls = reviewer()
    workspace = tmp_path / "workspace"
    live = closure(workspace / "proposal")
    store = ArtifactStore(tmp_path / "store")
    executed = []
    def executor(frozen, binding, protocol):
        executed.append((frozen / "helper.py").read_text(encoding="utf-8"))
        return store.add_text(executed[-1], name="fixture-output.txt")
    controller = ReviewedMethodAction(name="reviewed_training", workroot=workspace,
        run_dir=tmp_path / "methods", artifacts=store, protocol={"fixture": True}, reviewer=selected,
        executor=executor, reviewer_fingerprint=selected.fingerprint, executor_fingerprint="fixture-execution:v1",
        required_checks=REQUIRED_CHECKS, public_checks=REQUIRED_CHECKS)
    try:
        ack = controller.submit("proposal", request_id="complete-method")
        checked = controller.call("wait", {"method_id": ack["method_id"], "timeout_s": 5})
        assert checked["state"] == "approved" and len(calls) == 3
        (live / "helper.py").write_text("UNREVIEWED", encoding="utf-8")
        controller.execute(ack["method_id"])
        result = controller.call("wait", {"method_id": ack["method_id"], "timeout_s": 5})
        assert result["state"] == "completed" and executed == ["def run():\n    pass\n"]
        assert "native_result" not in json.dumps(result) and "fixture-secret" not in json.dumps(result)
        candidate = tmp_path / "candidate.txt"
        candidate.write_bytes(executed[0].encode("utf-8"))
        controller.require_output(ack["method_id"], candidate)
    finally:
        controller.close()


def test_closure_shape_is_rejected_at_submission_with_the_offending_file(tmp_path):
    # s1-aar: thirteen submissions carrying a binary file each failed review
    # as an opaque unknown_failure, so the Agent could not tell what to fix.
    from multivac_rsi.task_actions import TaskActionError
    selected, calls = reviewer()
    workspace = tmp_path / "workspace"
    live = closure(workspace / "proposal")
    (live / "data").mkdir()
    (live / "data" / "pairs.parquet").write_bytes(b"PAR1\0\x15")
    store = ArtifactStore(tmp_path / "store")
    controller = ReviewedMethodAction(name="reviewed_training", workroot=workspace,
        run_dir=tmp_path / "methods", artifacts=store, protocol={"fixture": True}, reviewer=selected,
        executor=lambda *args: pytest.fail("rejected closure executed"),
        reviewer_fingerprint=selected.fingerprint, executor_fingerprint="fixture-execution:v1",
        required_checks=REQUIRED_CHECKS, public_checks=REQUIRED_CHECKS)
    try:
        with pytest.raises(TaskActionError, match="data/pairs.parquet is binary"):
            controller.submit("proposal", request_id="binary-method")
        assert calls == [] and not (tmp_path / "methods" / "binary-method").exists()
        (live / "data" / "pairs.parquet").unlink()
        ack = controller.submit("proposal", request_id="binary-method")
        assert controller.call("wait", {"method_id": ack["method_id"], "timeout_s": 5})["state"] == "approved"
    finally:
        controller.close()
