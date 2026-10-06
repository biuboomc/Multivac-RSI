from __future__ import annotations

from pathlib import Path

from rsiplat.adapters import EvaluationReceipt
from rsiplat.artifacts import ArtifactStore
from rsiplat.adapters import ArtifactStoreAdapter
from rsiplat.eval_broker import EvalBroker
from rsiplat.eval_contract import load_eval_profile


def test_eval_broker_can_score_through_generic_evaluation_adapter(tmp_path: Path):
    profile = load_eval_profile(Path(__file__).parents[1] / "src/rsiplat/eval_profiles/stub_multi_control.json")
    candidate = tmp_path / "candidate.bin"
    candidate.write_bytes(b"candidate")
    calls: list[tuple[str, object]] = []

    class Adapter:
        name = "external-evaluator"

        def prepare(self, target, *, run_dir):
            calls.append(("prepare", target["suite"]))
            return run_dir / "prepared.json"

        def score(self, value, target, *, run_dir):
            calls.append(("score", value))
            assert Path(value) == candidate
            return EvaluationReceipt(
                adapter=self.name,
                evaluator_fingerprint="eval@sha256:test",
                model_fingerprint="model@sha256:test",
                metrics={"score": 0.75},
            )

        def receipt(self):
            return None

        def project_feedback(self, receipt, *, policy):
            calls.append(("project_feedback", policy))
            return {"metrics": {"score": receipt.metrics["score"]}}

    broker = EvalBroker.open(
        profile,
        workroot=tmp_path,
        run_dir=tmp_path / "heval",
        evaluation_adapter=Adapter(),
        evaluation_target={"suite": "external-suite"},
    )
    ack = broker.submit_attempt({
        "kind": "custom_candidate",
        "path": "candidate.bin",
        "rationale": "external adapter candidate",
        "changed_surface": "weights",
    })
    result = broker.last_result()
    assert ack["accepted"] is True
    assert result["aggregate"] == 0.75
    assert [name for name, _ in calls] == ["prepare", "score", "project_feedback"]


def test_generic_adapter_freezes_directory_candidates_before_scoring(tmp_path: Path):
    profile = load_eval_profile(Path(__file__).parents[1] / "src/rsiplat/eval_profiles/stub_multi_control.json")
    candidate = tmp_path / "final_model"
    candidate.mkdir()
    (candidate / "config.json").write_text('{"architectures":["Demo"]}\n', encoding="utf-8")
    (candidate / "model.bin").write_bytes(b"before")
    seen: list[Path] = []

    class Adapter:
        name = "directory-evaluator"

        def prepare(self, target, *, run_dir):
            return run_dir / "target.json"

        def score(self, value, target, *, run_dir):
            seen.append(Path(value))
            assert Path(value).name == "final_model"
            assert (Path(value) / "model.bin").read_bytes() == b"before"
            return EvaluationReceipt("directory-evaluator", "eval@sha256:test", "model@sha256:test", {"accuracy": .8})

        def receipt(self):
            return None

        def project_feedback(self, receipt, *, policy):
            return {"metrics": dict(receipt.metrics)}

    broker = EvalBroker.open(
        profile,
        workroot=tmp_path,
        run_dir=tmp_path / "heval",
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")),
        evaluation_adapter=Adapter(),
        evaluation_target={"suite": "directory"},
    )
    broker.submit_attempt({"kind": "final_model", "path": "final_model", "rationale": "candidate", "changed_surface": "weights"})
    candidate.joinpath("model.bin").write_bytes(b"after")
    assert seen and seen[0].is_relative_to(tmp_path / "heval")
    assert (seen[0] / "model.bin").read_bytes() == b"before"
    assert broker.selected_payload_path() == seen[0]
