"""GPQA plugin contract checks; fake inference is not reproduction evidence."""
import json
import time
from pathlib import Path
from dataclasses import replace

import pytest

from multivac_rsi.eval_broker import REFERENCE_RETRY_SPACING_S, EvalBroker
from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi.run_intent import from_mapping
from multivac_rsi_evals_rsibench.rsibench_gpqa_evaluation import register_gpqa_evaluation
from multivac_rsi.task_package import load_task_package

PACKAGE = Path(__file__).parents[1] / "examples/task_packages/rsibench_gpqa_diamond"


def test_gpqa_plugin_uses_frozen_candidate_and_public_lifecycle_without_gold_projection(tmp_path):
    package = load_task_package(PACKAGE)
    registry = default_evaluation_registry()
    observed = []
    def scorer(path, profile,*,provenance=None):
        observed.append(path)
        assert path.is_relative_to(tmp_path / "heval/frozen_candidates")
        assert (path / "model.safetensors").read_bytes() == b"weights"
        return {item.id: item.answer for item in profile.items}
    fingerprint = register_gpqa_evaluation(registry, scorer=scorer, profile=package.primary_profile, image="gpu@sha256:test")
    raw = package.host.run_intent.to_dict()
    raw["evaluation"].pop("baseline", None)  # This contract fixture tests a candidate-only protocol.
    raw["evaluation"].update({"backend_api_version":"multivac_rsi.evaluation_backend.v1", "execution_mode":"async",
                             "evaluator_runtime":{"fingerprint":fingerprint}})
    package = replace(package, host=replace(package.host, run_intent=from_mapping(raw)))
    work = tmp_path / "work"
    candidate = work / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "model.safetensors").write_bytes(b"weights")
    broker = EvalBroker.open_from_package(package, workroot=work, run_dir=tmp_path / "heval", adapter_registry=registry)
    try:
        ack = broker.submit_attempt({"kind":"weights", "path":"candidate", "rationale":"Agent candidate", "changed_surface":"data"})
        status = broker.wait_attempt({"attempt_id":ack["attempt_id"], "timeout_s":5})
        assert status["status"] == "completed"
        assert broker.last_result()["metrics"] == {"accuracy":1.0}
        assert len(observed) == 1
        document = json.loads((tmp_path / "heval/evaluation_runs" / ack["attempt_id"] / "backend_state.json").read_text())
        assert document["receipt"]["metadata"]["samples"] == 100
        assert document["receipt"]["model_fingerprint"] == broker._history[0].payload_sha256
        assert package.primary_profile.items[0].question not in json.dumps(broker.task_view())
    finally:
        broker.close()


@pytest.mark.parametrize("field,value", [("split","wrong"),("metrics",[{"id":"unknown"}])])
def test_plugin_rejects_wrong_protocol_before_inference(tmp_path, field, value):
    package = load_task_package(PACKAGE)
    registry = default_evaluation_registry()
    calls = []
    fingerprint = register_gpqa_evaluation(registry, scorer=lambda *args: calls.append(args), profile=package.primary_profile, image="gpu@sha256:test")
    target = {**package.host.run_intent.to_dict()["evaluation"], "backend_api_version":"multivac_rsi.evaluation_backend.v1",
              "evaluator_runtime":{"fingerprint":fingerprint}, field:value}
    with pytest.raises(ValueError):
        evaluation_backend_from_config(target, registry=registry)
    assert calls == []


@pytest.mark.parametrize("fail_first_baseline", [False, True])
def test_agent_requests_frozen_reference_before_five_trained_attempts(tmp_path, fail_first_baseline):
    from multivac_rsi.agent_gate import AgentGateHandler
    from multivac_rsi.eval_broker import EvalBrokerError
    from multivac_rsi.iteration_stop import IterationStop
    package = load_task_package(PACKAGE)
    registry = default_evaluation_registry()
    work = tmp_path / "work"
    base = work / "base"
    candidate = work / "candidate"
    for path, content in ((base, b"pristine"), (candidate, b"trained")):
        path.mkdir(parents=True)
        (path / "model.safetensors").write_bytes(content)
    observed = []
    def scorer(path, profile, *, baseline=False,provenance=None):
        observed.append((path, baseline))
        if fail_first_baseline and len(observed) == 1:
            raise RuntimeError("private evaluator infrastructure error")
        assert path.is_relative_to(tmp_path / "heval/frozen_candidates")
        assert (path / "model.safetensors").read_bytes() == (b"pristine" if baseline else b"trained")
        return {item.id: item.answer if baseline or index < 50 else "" for index, item in enumerate(profile.items)}
    fingerprint = register_gpqa_evaluation(registry, scorer=scorer, profile=package.primary_profile,
        image="gpu@sha256:test", baseline_receipt_path=tmp_path / "heval/baseline_receipt.json")
    raw = package.host.run_intent.to_dict()["evaluation"]
    raw.update({"backend_api_version":"multivac_rsi.evaluation_backend.v1", "execution_mode":"async",
        "evaluator_runtime":{"fingerprint": fingerprint},
        "baseline":{"required":True, "reference_id":"pristine_model", "metric":"accuracy"},
        "metrics":[{"id":"accuracy","public":True}, {"id":"accuracy_gain","public":True}]})
    from multivac_rsi.adapters import ArtifactStoreAdapter
    from multivac_rsi.artifacts import ArtifactStore
    broker = EvalBroker.open(package.primary_profile, workroot=work, run_dir=tmp_path / "heval",
        evaluation_target=raw, evaluation_backend=evaluation_backend_from_config(raw, registry=registry),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "artifacts")),
        iteration_stop=IterationStop.from_mapping({"mode":"attempts", "max_attempts":5,"min_attempts":5}))
    gate = AgentGateHandler(None, eval_broker=broker)
    try:
        frozen = broker.bind_reference("pristine_model", base)
        assert observed == []  # Initialization is not an evaluation request.
        assert not (tmp_path / "heval/baseline_receipt.json").exists()
        (base / "model.safetensors").write_bytes(b"Agent changed shared base")
        assert (frozen / "model.safetensors").read_bytes() == b"pristine"
        assert "work" not in json.dumps(broker.task_view())
        assert broker.task_view()["baseline"]["reference_id"] == "pristine_model"
        with pytest.raises(EvalBrokerError, match="reference evaluation first"):
            broker.submit_attempt({"kind":"weights", "path":"candidate"})
        for bad in ({"reference_id":"unknown"}, {"reference_id":"pristine_model", "path":str(base)}):
            response = gate.handle({"op":"eval.submit_reference", **bad})
            assert response["ok"] is False
        ack = gate.handle({"op":"eval.submit_reference", "reference_id":"pristine_model"})["result"]
        status = gate.handle({"op":"eval.wait", "attempt_id":ack["attempt_id"], "timeout_s":5})["result"]
        if fail_first_baseline:
            assert status["status"] == "failed"
            assert "private evaluator" not in json.dumps(status)
            with pytest.raises(EvalBrokerError, match="--retry-failed"):
                broker.submit_attempt({"kind":"weights", "path":"candidate"})
            unchanged = broker.submit_reference({"reference_id":"pristine_model"})
            assert unchanged["attempt_id"] == ack["attempt_id"] and "--retry-failed" in unchanged["next_step"]
            previous = ack["attempt_id"]
            early = gate.handle({"op":"eval.submit_reference", "reference_id":"pristine_model", "retry_failed":True})
            assert early["ok"] is False and "wait until" in json.dumps(early)
            broker._clock = lambda: time.time() + REFERENCE_RETRY_SPACING_S[0]
            ack = gate.handle({"op":"eval.submit_reference", "reference_id":"pristine_model", "retry_failed":True})["result"]
            assert ack["attempt_id"] != previous
            status = broker.wait_attempt({"attempt_id":ack["attempt_id"], "timeout_s":5})
        assert status["status"] == "completed"
        assert status["metrics"] == {"accuracy":1.0, "accuracy_gain":0.0}
        assert broker.iteration_status()["completed_attempts"] == 0
        assert len(observed) == 1 + int(fail_first_baseline)
        again = broker.submit_reference({"reference_id":"pristine_model"})
        assert again["attempt_id"] == ack["attempt_id"]
        assert len(observed) == 1 + int(fail_first_baseline)
        baseline = json.loads((tmp_path / "heval/baseline_receipt.json").read_text())
        assert baseline["metadata"]["requester"] == "agent"
        assert baseline["model_fingerprint"]
        with pytest.raises(EvalBrokerError, match="no attempt"):
            broker.request_final({"attempt_id":ack["attempt_id"]})
        # Different trained artifacts are needed for the Monitor duplicate gate.
        for index in range(5):
            (candidate / "round.txt").write_text(str(index))
            trained = broker.submit_attempt({"kind":"weights", "path":"candidate", "changed_surface":"data", "rationale":"Agent research"})
            assert broker.wait_attempt({"attempt_id":trained["attempt_id"], "timeout_s":5})["status"] == "completed"
            assert broker.last_result()["metrics"] == {"accuracy":0.5, "accuracy_gain":-0.5}
        assert broker.iteration_status()["completed_attempts"] == 5
        with pytest.raises(EvalBrokerError, match="limit"):
            broker.submit_attempt({"kind":"weights", "path":"candidate"})
        assert broker.request_final({"attempt_id":trained["attempt_id"]})["selected"] is True
        # No candidate beat the base: keeping the measured reference is an explicit, legal selection.
        with pytest.raises(EvalBrokerError, match="exactly one"):
            broker.request_final({"attempt_id":trained["attempt_id"], "reference_id":"pristine_model"})
        with pytest.raises(EvalBrokerError, match="unknown reference_id"):
            broker.request_final({"reference_id":"other"})
        kept = gate.handle({"op":"eval.request_final", "reference_id":"pristine_model"})["result"]
        assert kept == {"attempt_id":ack["attempt_id"], "reference_id":"pristine_model", "selected":True}
        assert broker.selected_reference_id == "pristine_model" and broker.selected_payload_path() == frozen
        broker.close()
        restored = EvalBroker.open(package.primary_profile, workroot=work, run_dir=tmp_path / "heval",
            evaluation_target=raw, evaluation_backend=evaluation_backend_from_config(raw, registry=registry),
            artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "artifacts")),
            iteration_stop=broker.iteration_stop, resume=True)
        try:
            assert restored.bind_reference("pristine_model", base) == frozen
            recovered = restored.submit_reference({"reference_id":"pristine_model"})
            assert recovered["attempt_id"] == ack["attempt_id"]
            assert recovered["status"] == "completed"
            assert restored.iteration_status()["completed_attempts"] == 5
            assert restored.selected_reference_id == "pristine_model" and restored.selected_payload_path() == frozen
            assert len(observed) == 6 + int(fail_first_baseline)  # Completed reference reused after restart.
        finally:
            restored.close()
    finally:
        broker.close()


def test_reference_cli_sends_id_only(monkeypatch, capsys):
    from multivac_rsi import agent_cli
    calls = []
    monkeypatch.setattr(agent_cli, "_call", lambda op, payload, **kwargs: calls.append((op,payload)) or {"ok":True,"result":{"accepted":True}})
    assert agent_cli.main(["eval","submit-reference","public-base"]) == 0
    assert calls == [("eval.submit_reference", {"reference_id":"public-base"})]


def test_reference_observation_timeout_does_not_restart_and_live_resume_is_rejected(tmp_path):
    import threading
    from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
    from multivac_rsi.artifacts import ArtifactStore
    from multivac_rsi.evaluation_backend import ThreadedEvaluationBackend, EvaluationCapabilities, EvaluationCapabilityError
    entered, release = threading.Event(), threading.Event()
    calls = []
    class Adapter:
        def score(self, candidate, target, *, run_dir):
            calls.append(candidate)
            entered.set()
            assert release.wait(5)
            return EvaluationReceipt("fixture", "fixed", target["execution_context"]["candidate_sha256"], {"score":0.1})
    target = {"candidate_kind":"code", "modality":"llm", "execution_mode":"async",
        "metrics":[{"id":"score","public":True}], "baseline":{"required":True,"reference_id":"base"}}
    def backend():
        return ThreadedEvaluationBackend(lambda _:Adapter(), EvaluationCapabilities("fixture",modalities=frozenset({"llm"}),candidate_kinds=frozenset({"code"})))
    store = ArtifactStoreAdapter(ArtifactStore(tmp_path / "store"))
    source = tmp_path / "public.py"
    source.write_text("public reference")
    broker = EvalBroker.open(None, workroot=tmp_path / "work",run_dir=tmp_path / "heval",
        evaluation_backend=backend(), evaluation_target=target,artifact_adapter=store)
    try:
        broker.bind_reference("base", source)
        ack = broker.submit_reference({"reference_id":"base"})
        assert entered.wait(2)
        assert broker.wait_attempt({"attempt_id":ack["attempt_id"],"timeout_s":0.01})["observation_timed_out"]
        assert broker.submit_reference({"reference_id":"base", "retry_failed":True})["attempt_id"] == ack["attempt_id"]
        restored_backend = backend()
        try:
            with pytest.raises(EvaluationCapabilityError, match="completed"):
                EvalBroker.open(None,workroot=tmp_path / "work",run_dir=tmp_path / "heval",evaluation_target=target,
                    evaluation_backend=restored_backend,artifact_adapter=store,resume=True)
        finally:
            restored_backend.close()
        assert len(calls) == 1
        release.set()
        assert broker.wait_attempt({"attempt_id":ack["attempt_id"],"timeout_s":2})["status"] == "completed"
    finally:
        release.set()
        broker.close()


def test_configured_command_backend_can_measure_reference_without_benchmark_plugin(tmp_path):
    import sys
    from multivac_rsi.adapters import ArtifactStoreAdapter
    from multivac_rsi.artifacts import ArtifactStore
    script = tmp_path / "external_evaluator.py"
    script.write_text("import json,sys\njson.dump({'metrics': {'score': 0.7}}, open(sys.argv[1], 'w'))\n")
    target = {"adapter":"command", "candidate_kind":"code", "modality":"llm",
        "backend_api_version":"multivac_rsi.evaluation_backend.v1", "execution_mode":"async",
        "metrics":[{"id":"score","public":True}], "baseline":{"reference_id":"public-base", "required":True},
        "evaluator_runtime":{"fingerprint":"command-fixed-v1", "command":[sys.executable, str(script), "{receipt}"]}}
    source = tmp_path / "solver.py"
    source.write_text("public reference source")
    broker = EvalBroker.open(None, workroot=tmp_path / "work", run_dir=tmp_path / "heval",
        evaluation_backend=evaluation_backend_from_config(target), evaluation_target=target,
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")))
    try:
        broker.bind_reference("public-base",source)
        ack = broker.submit_reference({"reference_id":"public-base"})
        completed = broker.wait_attempt({"attempt_id":ack["attempt_id"], "timeout_s":5})
        assert completed["status"] == "completed" and completed["metrics"] == {"score":0.7}
        assert broker.iteration_status()["completed_attempts"] == 0
    finally:
        broker.close()
