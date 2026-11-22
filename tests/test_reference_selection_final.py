"""A run whose Agent kept its reference: the final protocol, result.json and promotion.

v02gpu-c2-aime26-20261117a: no trained checkpoint beat the pristine model, the
Agent kept ``pristine_model`` (a legitimate "no improvement"), and the final
protocol then failed in 0.02 s with ``training artifact provenance is
missing``: the selection was designated as a trained candidate with no
provenance, so the evaluator's ``authorize_artifact`` refused it. 9.6
card-hours ended ``task_finalization_failed`` with no held-out score, and
``result.json`` called the kept reference a ``harness``.

The gate session here is a real ``EvalBroker`` on the real Harbor weights
adapter and scorer screen; only the Harbor job itself (``_score``) and the
training service are doubles. The authorizer refuses a missing provenance with
the real ``TrainingAction.authorize_artifact``.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import DesignatedCandidate, EvalBroker, EvalBrokerError
from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.monitor import Monitor, TrajectoryJournal, payload_digest
from multivac_rsi.run_config import _finalized_report
from multivac_rsi.run_result import derive_result
from multivac_rsi.task_actions import TaskActionError
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from multivac_rsi.training_action import TrainingAction
from multivac_rsi_evals_harbor.harbor_evaluation import register_harbor_evaluation
from multivac_rsi_evals_harbor.harbor_weights import HarborWeightsScorer

SPLIT = "full_30_2026"
PROTOCOL = {"dataset": {"path": "/d", "sha256": "0" * 64}, "n_attempts": 4}
PRISTINE, TRAINED = 0.30, 0.25


def checkpoint(root, content):
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(content)
    return root


class Authorizer:
    """The Harbor plugin's authorizer over a training service.

    At the gate the checkpoints are the Agent's own (``candidate_source:
    agent``); once ``strict`` the evaluator is the AIME run's
    ``training_service`` one, where a missing provenance is refused by the
    real ``authorize_artifact``.
    """

    def __init__(self):
        self.strict, self.calls = False, []

    def __call__(self, provenance, path):
        self.calls.append(provenance)
        if provenance is None and not self.strict:
            return None
        return TrainingAction.authorize_artifact(SimpleNamespace(), provenance, path, require_gpu=True)


class Scorer(HarborWeightsScorer):
    """The real scorer screen (paths, checkpoint shape, reference, authorization); no Harbor job."""

    def __init__(self, run, work, authorizer):
        super().__init__(SimpleNamespace(run_dir=run), work, protocol=PROTOCOL, harbor_python="python3",
                         serve={"image": "registry.example/serve@sha256:" + "1" * 64}, credential_files={},
                         candidate_authorizer=authorizer)
        self.scored = []

    def _score(self, candidate, *, purpose, subject=None, split=None):
        content = (Path(candidate) / "model.safetensors").read_bytes()
        self.scored.append((content, purpose))
        return {"harbor_score": PRISTINE if content == b"pristine" else TRAINED,
                "n_total": 120, "n_errored_trials": 0}


@pytest.fixture
def gate(tmp_path):
    run, work = tmp_path / "run", tmp_path / "work"
    checkpoint(work / "base", b"pristine")
    checkpoint(work / "trained", b"trained")
    registry = default_evaluation_registry()
    authorizer = Authorizer()
    scorer = Scorer(run, work, authorizer)
    fingerprint = register_harbor_evaluation(registry, scorer=scorer, protocol=PROTOCOL, split=SPLIT,
                                             baseline_receipt_path=run / "heval/baseline_receipt.json")
    target = {"adapter": "harbor_weights", "config_id": "aime26", "modality": "llm", "candidate_kind": "weights",
              "feedback": "aggregate", "split": SPLIT, "backend_api_version": "multivac_rsi.evaluation_backend.v1",
              "execution_mode": "async",
              "metrics": [{"id": "accuracy", "direction": "maximize", "public": True},
                          {"id": "accuracy_gain", "direction": "maximize", "public": True}],
              "baseline": {"required": True, "reference_id": "pristine_model", "metric": "accuracy"},
              "evaluator_runtime": {"fingerprint": fingerprint}}
    journal = TrajectoryJournal(run / "monitor_trajectory.jsonl", render_md=False)
    broker = EvalBroker.open(None, workroot=work, run_dir=run / "heval", evaluation_target=target,
                             evaluation_backend=evaluation_backend_from_config(target, registry=registry),
                             artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "artifacts")),
                             iteration_stop=IterationStop.from_mapping(
                                 {"mode": "attempts", "max_attempts": 2, "min_attempts": 1}),
                             monitor=Monitor(journal=journal))
    try:
        scorer.bind_reference("pristine_model", broker.bind_reference("pristine_model", work / "base"))
        reference = broker.submit_reference({"reference_id": "pristine_model"})
        assert broker.wait_attempt({"attempt_id": reference["attempt_id"], "timeout_s": 10})["status"] == "completed"
        trained = broker.submit_attempt({"kind": "weights", "path": "trained", "changed_surface": "weights",
                                         "rationale": "a trained checkpoint"})
        assert broker.wait_attempt({"attempt_id": trained["attempt_id"], "timeout_s": 10})["status"] == "completed"
        setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
        setup.plugin = SimpleNamespace(selection_free=False, final=None,
                                       candidate_digest=lambda path: payload_digest(kind="weights", answers={},
                                                                                    path=Path(path)))
        setup.context, setup.registry, setup.overrides, setup.broker = None, registry, {}, broker
        setup.final_config = {"candidates": ["selected", "pristine_model"]}
        host = SimpleNamespace(run_dir=run, resumed=False, trajectory_journal=lambda: journal)
        package = SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=target)))
        yield SimpleNamespace(run=run, broker=broker, setup=setup, host=host, package=package, scorer=scorer,
                              authorizer=authorizer, target=target, reference=reference["attempt_id"],
                              trained=trained["attempt_id"])
    finally:
        broker.close()


def finalize(gate):
    gate.authorizer.strict = True
    gate.scorer.scored.clear()
    finalization = gate.setup.finalize(gate.host, gate.package, {"ok": True, "stop": "selected"})
    report = _finalized_report({"ok": True, "stop": "selected"}, finalization)
    control = gate.run / "control"
    control.mkdir(parents=True, exist_ok=True)
    (control / "monitor_result.json").write_text(json.dumps(
        {"ok": report["ok"], "stop": report["stop"], "task_finalization": report["task_finalization"]}),
        encoding="utf-8")
    return finalization, report


def frozen_trained(gate):
    record = next(item for item in gate.broker._history if item.attempt_id == gate.trained)
    return Path(record.candidate_ref["frozen_path"]), record.payload_sha256


# ---- the defect ---------------------------------------------------------------
def test_a_weights_run_that_kept_its_reference_measures_it_and_ends_ok(gate):
    kept = gate.broker.request_final({"reference_id": "pristine_model"})
    assert kept == {"attempt_id": gate.reference, "reference_id": "pristine_model", "selected": True}
    finalization, report = finalize(gate)
    assert finalization["ok"] is True, finalization
    assert report["ok"] is True and report["stop"] == "selected"
    assert finalization["selected_reference_id"] == "pristine_model"
    assert finalization["selected_kind"] == "reference" and finalization["improvement"] is False
    # Pristine against pristine, measured once on the final set, as the reference.
    assert gate.scorer.scored == [(b"pristine", "reference")]
    assert finalization["metrics"]["selected"] == finalization["metrics"]["pristine_model"] == {
        "accuracy": PRISTINE, "errored_trial_rate": 0.0, "accuracy_gain": 0.0}
    assert finalization["same_candidate_as"] == {"pristine_model": "selected"}
    # No provenance was asked of the reference: nothing was authorized as a training output.
    assert gate.authorizer.calls == [None]  # the gate's agent-sourced trained checkpoint only
    receipt = json.loads((gate.run / "final_evaluation/selected/receipt.json").read_text(encoding="utf-8"))
    assert receipt["metadata"]["purpose"] == "reference" and receipt["metadata"]["reference_id"] == "pristine_model"

    result = derive_result(gate.run)
    assert result["verdict"]["ok"] is True
    assert result["candidate_kind"] == "reference"
    candidate = result["candidate"]
    assert candidate["kind"] == candidate["selection_kind"] == "reference"
    assert candidate["reference_id"] == "pristine_model" and candidate["attempt_id"] == gate.reference
    assert candidate["path"].startswith("heval/frozen_candidates/reference-pristine_model")
    assert candidate["digest_verified"] is True
    assert result["reference_selected"] == {
        "reference_id": "pristine_model", "improvement_promoted": False,
        "gain": {"accuracy": 0.0, "errored_trial_rate": 0.0, "accuracy_gain": 0.0},
        "gain_basis": "same measurement"}
    assert result["held_out"]["selected"]["metrics"]["accuracy"] == PRISTINE


def test_a_trained_selection_is_still_reauthorized_by_its_provenance(gate):
    """The reference path is no way around ``authorize_artifact`` for a trained checkpoint."""
    gate.broker.request_final({"attempt_id": gate.trained})
    finalization, report = finalize(gate)
    assert finalization["ok"] is False and finalization["phase"] == "selected"
    assert report["stop"] == "task_finalization_failed"
    assert "selected_reference_id" not in finalization
    assert gate.authorizer.calls[-1] is None  # asked, with no provenance, and refused
    assert gate.scorer.scored == []
    result = derive_result(gate.run)
    assert result["candidate_kind"] == "weights" and result["reference_selected"] is None


# ---- forged references --------------------------------------------------------
def test_a_reference_id_the_host_did_not_bind_is_refused(gate):
    with pytest.raises(EvalBrokerError, match="unknown reference_id"):
        gate.broker.request_final({"reference_id": "forged"})
    assert gate.broker.selected_attempt_id is None


def test_a_kept_reference_whose_identity_is_not_the_bound_one_is_refused(gate, monkeypatch):
    gate.broker.request_final({"reference_id": "pristine_model"})
    path, digest = frozen_trained(gate)
    honest = gate.broker.selected_identity()
    monkeypatch.setattr(gate.broker, "selected_identity",
                        lambda: {**honest, "path": path, "recorded_sha256": digest})
    finalization, _ = finalize(gate)
    assert finalization["ok"] is False and "not the one the Host bound" in finalization["error"]
    assert gate.scorer.scored == []


def test_a_trained_checkpoint_designated_as_the_reference_is_not_scored(gate):
    path, digest = frozen_trained(gate)
    final = EvalBroker.open_final(
        {**gate.target, "feedback": "none"}, receipt_root=gate.run / "final_evaluation",
        evaluation_backend=evaluation_backend_from_config({**gate.target, "feedback": "none"},
                                                          registry=gate.setup.registry))
    gate.scorer.scored.clear()
    try:
        with pytest.raises(EvalBrokerError):
            final.submit_attempt({"kind": "weights"}, designated=DesignatedCandidate(
                label="selected", attempt_id=gate.trained, kind="weights", source_path=path,
                recorded_sha256=digest, purpose="reference", reference_id="pristine_model"))
    finally:
        final.close()
    assert gate.scorer.scored == []


def test_a_selection_record_that_only_names_a_reference_is_not_one(gate):
    gate.broker.request_final({"attempt_id": gate.trained})
    finalize(gate)
    (gate.run / "heval/candidate_selection.json").write_text(json.dumps(
        {"attempt_id": gate.trained, "kind": "reference", "reference_id": "pristine_model", "selected": True}))
    result = derive_result(gate.run)
    assert result["candidate_kind"] == "unknown" and result["reference_selected"] is None
    assert result["candidate"]["selection_kind"] is None and "reference_id" not in result["candidate"]


def test_the_authorizer_used_here_refuses_a_missing_provenance_like_the_real_one():
    with pytest.raises(TaskActionError, match="provenance is missing"):
        TrainingAction.authorize_artifact(SimpleNamespace(), None, Path("/x"), require_gpu=True)


# ---- every final path designates a kept reference the same way ----------------
class _Recorder:
    def __init__(self):
        self.designated = []

    def submit_attempt(self, request, designated=None):
        self.designated.append(designated)
        return {"metrics": {"accuracy": 0.5}, **({"same_candidate_as": "selected"}
                                                  if len(self.designated) > 1 else {})}

    def close(self):
        pass


class _KeptBroker:
    """A gate session whose Agent kept ``reference_id``, as its own record says."""
    monitor = SimpleNamespace(rules=None)

    def __init__(self, path, kind, reference_id):
        self.path, self.kind, self.selected_reference_id = path, kind, reference_id
        self.selected_attempt_id = "ref-1"

    def reference_identity(self, rid):
        if rid != self.selected_reference_id:
            raise EvalBrokerError(f"unknown reference_id: {rid!r}", "policy")
        return {"reference_id": rid, "attempt_id": "ref-1", "path": self.path, "recorded_sha256": "a" * 64,
                "kind": self.kind, "provenance": {}}

    def selected_identity(self):
        return {**self.reference_identity(self.selected_reference_id), "attempt_id": "ref-1"}

    def selected_payload_path(self):
        return self.path


@pytest.mark.parametrize("kind, reference_id", [
    ("agent_harness", "generation_harness"),  # harness runs (Harbor / GPQA / plan harness)
    ("weights", "pristine_model"),            # weights and LoRA adapter runs (Harbor, GPQA)
    ("solver_program", "baseline-solver"),    # CPU solver-checker runs
])
def test_every_final_path_measures_a_kept_reference_as_that_reference(tmp_path, monkeypatch, kind, reference_id):
    import multivac_rsi.eval_broker as broker_module
    import multivac_rsi.evaluation_runtime as runtime_module
    recorder = _Recorder()
    monkeypatch.setattr(broker_module.EvalBroker, "open_final", classmethod(lambda cls, *a, **k: recorder))
    monkeypatch.setattr(runtime_module, "evaluation_backend_from_config", lambda target, registry=None: None)
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None, candidate_digest=lambda path: "a" * 64)
    setup.context, setup.registry, setup.overrides = None, None, {}
    setup.final_config = {"candidates": ["selected", reference_id]}
    setup.broker = _KeptBroker(tmp_path, kind, reference_id)
    journal = SimpleNamespace(append=lambda event, **fields: None)
    host = SimpleNamespace(run_dir=tmp_path, resumed=False, trajectory_journal=lambda: journal)
    package = SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(
        evaluation={"candidate_kind": kind, "split": "test"})))
    result = setup.finalize(host, package, {"ok": True, "stop": "selected"})
    assert result["ok"] is True and result["selected_reference_id"] == reference_id
    assert result["selected_kind"] == "reference" and result["improvement"] is False
    selected, reference = recorder.designated
    for designated in (selected, reference):
        assert (designated.purpose, designated.reference_id) == ("reference", reference_id)
        assert designated.provenance == {} and designated.source_path == tmp_path.resolve()
        assert designated.kind == kind
    assert (selected.label, reference.label) == ("selected", reference_id)
