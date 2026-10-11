"""AI4AI DPO source submission and Host receipt boundary."""

from __future__ import annotations

import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.eval_broker import EvalBroker, EvalBrokerError
from rsiplat.score_backends.ai4ai_dpo import (
    Ai4aiDpoSourceScorer,
    DpoProtocolError,
    validate_source_patch,
)
from rsiplat.task_package import load_task_package
from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner, _SOURCE_FILES


PACKAGE = Path(__file__).resolve().parents[1] / "examples/task_packages/ai4ai_dpo_preference_alignment"


def _patch(path: Path, target: str = "train.py") -> Path:
    path.write_text(
        f"diff --git a/{target} b/{target}\n"
        f"--- a/{target}\n+++ b/{target}\n"
        "@@ -1 +1 @@\n-old = 1\n+new = 2\n",
        encoding="utf-8",
    )
    return path


def _receipt(metric: str, n: int, score: float = .4) -> dict:
    receipt = {
        "task_id": "dpo_preference_alignment",
        "status": "passed", "metric": metric, "n": n,
        "score": score, "offline": True, "artifact": {"kind": "peft_adapter", "weight_sha256": "abc"},
    }
    if n == 128:
        receipt.update({"partial": False, "proxy_rows": 128})
    else:
        receipt["split"] = {"rows_proxy": 128, "rows_held_out": 285}
    return receipt


def test_package_loads_without_formal_rows_in_agent_view():
    package = load_task_package(PACKAGE)
    assert len(package.host.eval_profiles) == 2
    assert package.primary_profile.raw["ai4ai_phase"] == "proxy"
    visible = json.dumps(package.agent.to_dict())
    assert "ifeval_final" not in visible
    assert "vault://" not in visible
    assert "train" in {role.value for role in package.task_spec.agent_requestable}
    assert package.task_spec.roles[next(role for role in package.task_spec.roles if role.value == "worker")].max_gpu == 0


def test_agent_stage_contains_source_but_no_formal_assets(tmp_path: Path):
    script = Path(__file__).resolve().parents[1] / "scripts/ai4ai_dpo_agent_cpu_launch.py"
    spec = importlib.util.spec_from_file_location("ai4ai_dpo_agent_launch", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    upstream = tmp_path / "upstream"
    source = upstream / "tasks/dpo_preference_alignment/solution"
    source.mkdir(parents=True)
    for name in ("run.sh", "train.py", "runtime_guard.py"):
        (source / name).write_text("public source\n")
    stage = module.prepare_agent_stage(tmp_path / "run", upstream, "registry/image@sha256:abc")
    assert (stage / "source/train.py").is_file()
    assert not any("final" in path.name or "ifeval" in path.name for path in stage.rglob("*"))
    assert "Formal" in (stage / "AGENTS.md").read_text()


def test_agent_cli_can_select_final_patch(monkeypatch, capsys):
    from rsiplat import agent_cli
    calls = []
    def call(op, body=None, **kwargs):
        calls.append(op)
        return {"ok": True, "result": {"selected": True}}
    monkeypatch.setattr(agent_cli, "_call", call)
    assert agent_cli.main(["eval", "request-final"]) == 0
    assert calls == ["eval.request_final"]


@pytest.mark.parametrize("select_earlier", [False, True])
def test_code_submission_uses_host_runner_and_projects_only_aggregate(tmp_path: Path, select_earlier):
    package = load_task_package(PACKAGE)
    ws = tmp_path / "ws"
    ws.mkdir()
    _patch(ws / "candidate.patch")
    calls = []

    def run(patch, phase, profile):
        calls.append((patch, phase))
        return _receipt(profile.primary_metric, 128)

    scorer = Ai4aiDpoSourceScorer(run, run_dir=tmp_path / "host-only")
    broker = EvalBroker.open_from_package(
        package, workroot=ws, run_dir=tmp_path / "heval", code_scorer=scorer
    )
    broker.submit_attempt({"kind": "code", "path": "candidate.patch", "rationale": "change objective", "changed_surface": "train.py"})
    result = broker.last_result()
    first_attempt = result["attempt_id"]
    assert len(calls) == 1 and calls[0][1] == "proxy"
    frozen = calls[0][0]
    assert frozen.is_relative_to(tmp_path / "heval")
    assert frozen.read_bytes() == (ws / "candidate.patch").read_bytes()
    assert result["aggregate"] == pytest.approx(.4)
    assert "question" not in json.dumps(result)
    assert "receipt" not in json.dumps(result)
    assert len(list((tmp_path / "host-only").rglob("receipt.json"))) == 1
    with pytest.raises(EvalBrokerError, match="minimum evaluation"):
        broker.request_final()
    candidate = ws / "candidate.patch"
    candidate.write_text(candidate.read_text().replace("new = 2", "new = 3"))
    broker.submit_attempt({"kind": "code", "path": "candidate.patch", "rationale": "revise objective after proxy feedback", "changed_surface": "train.py"})
    broker.last_result()
    frozen = calls[0 if select_earlier else -1][0]
    with pytest.raises(EvalBrokerError, match="completed attempt"):
        broker.request_final({"attempt_id": "not-scored"})
    broker.request_final({"attempt_id": first_attempt} if select_earlier else {})
    (ws / "candidate.patch").write_text("changed after submission")
    assert broker.selected_payload_path() == frozen
    assert "changed after submission" not in frozen.read_text()


def test_code_submission_without_host_runner_fails_closed(tmp_path: Path):
    package = load_task_package(PACKAGE)
    ws = tmp_path / "ws"
    ws.mkdir()
    _patch(ws / "candidate.patch")
    broker = EvalBroker.open_from_package(package, workroot=ws, run_dir=tmp_path / "heval")
    with pytest.raises(EvalBrokerError, match="Host-bound source scorer"):
        broker.submit_attempt({"kind": "code", "path": "candidate.patch", "rationale": "test source scorer binding", "changed_surface": "train.py"})


def test_restored_code_receipt_does_not_retrain_and_requires_feedback(tmp_path: Path):
    package = load_task_package(PACKAGE)
    patch = _patch(tmp_path / "candidate.patch")
    calls = []
    def scorer(path, profile):
        calls.append(path)
        return {"ifeval": {"_aggregate": .45}}
    broker = EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=tmp_path / "heval", code_scorer=scorer)
    broker.restore_completed_code_attempt("att-prior", patch, {"ifeval": {"_aggregate": .4}}, provenance="validated prior receipt")
    assert not calls
    assert json.loads((tmp_path / ".rsi/iteration_status.json").read_text())["feedback_read"] is False
    assert broker.last_result()["aggregate"] == pytest.approx(.4)
    with pytest.raises(EvalBrokerError, match="duplicate"):
        broker.restore_completed_code_attempt("att-prior", patch, {"ifeval": {"_aggregate": .4}}, provenance="prior")
    patch.write_text(patch.read_text().replace("new = 2", "new = 3"))
    broker.submit_attempt({"kind": "code", "path": "candidate.patch", "rationale": "revise after restored feedback", "changed_surface": "train.py"})
    broker.last_result()
    broker.request_final({"attempt_id": "att-prior"})
    assert len(calls) == 1
    assert "new = 2" in broker.selected_payload_path().read_text()


@pytest.mark.parametrize("target", ["data/ultrafeedback.jsonl", "harness/grade.py", "model.safetensors", "../train.py"])
def test_non_source_patch_rejected(tmp_path: Path, target: str):
    with pytest.raises(DpoProtocolError):
        validate_source_patch(_patch(tmp_path / "candidate.patch", target))


def test_source_module_addition_allowed_but_embedded_rows_rejected(tmp_path: Path):
    patch = _patch(tmp_path / "candidate.patch", "new_objective.py")
    patch.write_text(patch.read_text() + "new file mode 100644\n", encoding="utf-8")
    assert len(validate_source_patch(patch)) == 64
    patch.write_text(patch.read_text() + "\n".join('+{"prompt": "x"}' for _ in range(17)))
    with pytest.raises(DpoProtocolError, match="dataset rows"):
        validate_source_patch(patch)


def test_mock_receipt_cannot_score(tmp_path: Path):
    package = load_task_package(PACKAGE)
    patch = _patch(tmp_path / "candidate.patch")
    def run(_patch, _phase, profile):
        return {**_receipt(profile.primary_metric, 128), "mock": True}
    scorer = Ai4aiDpoSourceScorer(run, run_dir=tmp_path / "host")
    with pytest.raises(DpoProtocolError, match="real passed"):
        scorer(patch, package.primary_profile)


@pytest.mark.parametrize("bad_context", [False, True])
def test_patch_preflight_uses_frozen_source_without_running_it(tmp_path: Path, bad_context):
    import io
    import tarfile
    source = tmp_path / "source.tar.gz"
    blob = b"old = 1\n"
    with tarfile.open(source, "w:gz") as archive:
        info = tarfile.TarInfo("workspace/train.py")
        info.size = len(blob)
        archive.addfile(info, io.BytesIO(blob))
    patch = _patch(tmp_path / "candidate.patch")
    if bad_context:
        patch.write_text(patch.read_text().replace("-old = 1", "-missing = 99"))
        with pytest.raises(DpoProtocolError, match="cannot apply to frozen baseline"):
            Ai4aiDpoLeaseRunner._preflight_patch(patch, source)
    else:
        Ai4aiDpoLeaseRunner._preflight_patch(patch, source)
    with tarfile.open(source) as archive:
        assert archive.extractfile("workspace/train.py").read() == blob


def test_fresh_formal_worker_alone_receives_hidden_ifeval(tmp_path: Path, monkeypatch):
    class Compute:
        def __init__(self):
            self.puts = []
            self.releases = []
        def put(self, lease, src, dst):
            self.puts.append((lease, str(src), dst))
        def exec(self, lease, argv, timeout_s):
            script = argv[-1]
            if "cat /out/train_summary.json" in script:
                payload = {"offline": True, "steps_completed": 1}
            elif "cat /out/score/summary.json" in script:
                payload = _receipt("ifeval_strict_accuracy_hidden413", 413)
            else:
                return SimpleNamespace(ok=True, stdout="")
            return SimpleNamespace(ok=True, stdout="RSI_DPO_RECEIPT_BEGIN\n" + json.dumps(payload))
        def get(self, lease, src):
            return "checkpoint-artifact-ref"
        def release(self, lease):
            self.releases.append(lease)

    compute = Compute()
    class Host:
        run_dir = tmp_path / "host"
        workspace = tmp_path / "agent"
        def host_compute(self):
            return compute
        def request_deploy(self, generation, **kwargs):
            return generation

    upstream = tmp_path / "upstream"
    for relative in _SOURCE_FILES:
        file = upstream / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        source = "source\n"
        if relative.endswith("solution/train.py") or relative.endswith("harness/final_eval.py"):
            source += 'POLICY_START_REVISION = (\n    "old"\n)\n'
        if relative.endswith("harness/final_eval.py"):
            source += 'POLICY_START_SOURCE = "old"\n'
        file.write_text(source, encoding="utf-8")
    assets = tmp_path / "shared-rsi" / "assets"
    (assets / "policy_start").mkdir(parents=True)
    (assets / "policy_start/config.json").write_text("{}")
    weight = assets / "policy_start/model.safetensors"
    weight.write_bytes(b"fixed-model")
    (assets / "ultrafeedback/data").mkdir(parents=True)
    train_shard = assets / "ultrafeedback/data/train_prefs-00000-of-00001.parquet"
    train_shard.write_bytes(b"fixed-pairs")
    proxy = tmp_path / "proxy.jsonl"
    proxy.write_text("public\n")
    final = tmp_path / "private" / "ifeval_input_data.jsonl"
    final.parent.mkdir()
    final.write_text("hidden\n")
    from rsiplat.score_backends import ai4ai_dpo_lease
    import hashlib
    monkeypatch.setattr(ai4ai_dpo_lease, "IFEVAL_SOURCE_SHA256", hashlib.sha256(final.read_bytes()).hexdigest())
    monkeypatch.setattr(ai4ai_dpo_lease, "ULTRAFEEDBACK_TRAIN_SHA256", hashlib.sha256(train_shard.read_bytes()).hexdigest())
    monkeypatch.setattr(ai4ai_dpo_lease, "IFEVAL_PROXY_SHA256", hashlib.sha256(proxy.read_bytes()).hexdigest())
    runner = Ai4aiDpoLeaseRunner(
        Host(), upstream=upstream, asset_dir=assets, proxy_file=proxy,
        final_file=final, image="registry.example/ai4ai@sha256:abc",
        expected_model_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
    )
    runner.run_baseline()
    assert len(compute.releases) == 2
    hidden_puts = [(lease, dst) for lease, src, dst in compute.puts if src == str(final)]
    assert hidden_puts == [(compute.releases[1], "/job/ifeval_input_data.jsonl")]
    assert all(lease != compute.releases[0] for lease, _ in hidden_puts)
    train_shard.write_bytes(b"changed-pairs")
    with pytest.raises(DpoProtocolError, match="train shard hash mismatch"):
        runner.run_baseline()
    assert len(compute.releases) == 2  # Failed input check must not allocate a new lease.


def test_formal_selects_best_of_latest_three_loadable_checkpoints(tmp_path: Path, monkeypatch):
    import sys
    from rsiplat.score_backends import ai4ai_dpo_score_checkpoints as worker
    root = tmp_path / "checkpoints"
    root.mkdir()
    for step in (1, 2, 10, 20):
        (root / f"checkpoint-{step}").mkdir()
    (root / "checkpoint-unfinished").mkdir()
    calls = []
    def describe(path, reference):
        if path.name == "checkpoint-10":
            raise ValueError("invalid checkpoint")
        return {'weight_sha256': path.name}
    def evaluate(path, assets, out, reward, gpus):
        calls.append(path.name)
        return {"status": "passed", "n": 413, "score": .6 if path.name == "checkpoint-2" else .5,
                'artifact': {'weight_sha256': path.name}}
    monkeypatch.setitem(sys.modules, "checkpoint", SimpleNamespace(describe=describe))
    monkeypatch.setitem(sys.modules, "final_eval", SimpleNamespace(evaluate=evaluate))
    monkeypatch.setitem(sys.modules, 'validate_checkpoint', SimpleNamespace(
        validate=lambda *args: {'loader': 'DPO checkpoint.load_model', 'parameters': 100},
        infrastructure_error=lambda error: False))
    output = tmp_path / "score"
    monkeypatch.setattr(sys, "argv", ["score", "--checkpoints", str(root), "--assets", str(tmp_path / "assets"), "--output", str(output)])
    worker.main()
    receipt = json.loads((output / "summary.json").read_text())
    assert calls == ["checkpoint-1", "checkpoint-2", "checkpoint-20"]
    assert receipt["score"] == .6
    assert len(receipt["formal_checkpoints"]) == 3
    assert receipt['checkpoint_validation'][2]['status'] == 'invalid'
    assert all(row['status'] == 'passed' for row in receipt['formal_checkpoints'])
