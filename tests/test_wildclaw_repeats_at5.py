"""Verify true paired mean@5 aggregation in WildClawBenchWeightsScorer/Adapter inside one served lease."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from multivac_rsi_evals_wildclaw.runner import TaskResult
from multivac_rsi_evals_wildclaw.evaluation import TASK_RECORD_FILE
from multivac_rsi_evals_wildclaw.weights_evaluation import (
    PAIRED_BASE_DIR,
    PAIRED_GAIN,
    WildClawBenchWeightsAdapter,
    WildClawBenchWeightsScorer,
)


def _fake_result(task_id: str, score: float, ev_dir: Path) -> TaskResult:
    tdir = ev_dir / f"task-{task_id}"
    tdir.mkdir(parents=True, exist_ok=True)
    result = TaskResult(
        task_id=task_id,
        overall_score=score,
        scored=True,
        agent_exit_code=0,
        agent_timed_out=False,
        error=None,
        elapsed_s=1.0,
    )
    (tdir / TASK_RECORD_FILE).write_text(
        json.dumps({"task_id": task_id, "scored": True, "overall_score": score}),
        encoding="utf-8",
    )
    return result


def test_wildclaw_weights_paired_mean_at_5_and_reference_at_5(tmp_path):
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}", encoding="utf-8")
    (base_dir / "model.safetensors").write_bytes(b"fake")
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}), encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake")

    scorer = WildClawBenchWeightsScorer.__new__(WildClawBenchWeightsScorer)
    scorer.host = SimpleNamespace()
    scorer.source_root = tmp_path
    scorer.task_sets = SimpleNamespace(
        of=lambda split: [SimpleNamespace(task_id="t1"), SimpleNamespace(task_id="t2")],
        assert_unchanged=lambda root, split: None,
    )
    scorer.serve = SimpleNamespace()
    scorer.base_model = base_dir
    scorer.baseline_reference = base_dir
    scorer.forbidden_agent_root = None
    scorer.candidate_authorizer = lambda prov, path: None
    scorer.harness_sha256 = "h" * 64
    scorer.pair_base = True

    ref_seq = [0.1, 0.2, 0.3, 0.4, 0.5]   # mean = 0.30
    cand_seq = [0.2, 0.4, 0.6, 0.8, 1.0]  # mean = 0.60
    base_seq = [0.1, 0.2, 0.3, 0.4, 0.5]  # mean = 0.30 -> paired mean gain = +0.30
    calls = {"ref": 0, "cand": 0, "base": 0}
    mode = {"ref": True}

    def fake_pass(tasks, *, base_url, model, evidence_dir):
        if mode["ref"]:
            idx = calls["ref"]
            calls["ref"] += 1
            s = ref_seq[idx]
        elif model == "base":
            idx = calls["base"]
            calls["base"] += 1
            s = base_seq[idx]
        else:
            idx = calls["cand"]
            calls["cand"] += 1
            s = cand_seq[idx]
        return [_fake_result("t1", s, evidence_dir), _fake_result("t2", s, evidence_dir)]

    scorer._pass = fake_pass

    def fake_run_paired(host, serve, *, weights, adapter, pair_base, journal_fields, run_pass):
        c_res = run_pass("http://127.0.0.1:8001/v1", "cand", {}, False)
        b_res = run_pass("http://127.0.0.1:8001/v1", "base", {}, True) if pair_base else None
        return c_res, b_res, {"form": "adapter", "adapter_rank": 8, "served_model": "cand", "gpu": 1}

    baseline_receipt = tmp_path / "baseline_receipt.json"
    eval_adapter = WildClawBenchWeightsAdapter(
        scorer, fingerprint="fp", splits=("gate_n1_v1",), gate_split="gate_n1_v1",
        baseline_receipt_path=baseline_receipt,
    )

    # 1. Reference evaluation @5
    ref_dir = tmp_path / "ref_run"
    with patch("multivac_rsi_evals_wildclaw.weights_evaluation.run_paired_served_passes", side_effect=fake_run_paired):
        ref_receipt = eval_adapter.score(
            base_dir,
            {
                "split": "gate_n1_v1",
                "repeats_per_task": 5,
                "execution_context": {"purpose": "reference", "candidate_sha256": "b" * 64},
            },
            run_dir=ref_dir,
        )
    assert calls["ref"] == 5
    assert abs(ref_receipt.metrics["overall_score"] - 0.30) < 1e-9
    assert ref_receipt.metadata["repeats_per_task"] == 5
    assert ref_receipt.metadata["replicate_scores"] == ref_seq

    # 2. Candidate paired evaluation @5
    mode["ref"] = False
    cand_dir = tmp_path / "cand_run"
    with patch("multivac_rsi_evals_wildclaw.weights_evaluation.run_paired_served_passes", side_effect=fake_run_paired):
        receipt = eval_adapter.score(
            adapter_dir,
            {
                "split": "gate_n1_v1",
                "repeats_per_task": 5,
                "execution_context": {"purpose": "candidate", "candidate_sha256": "c" * 64, "artifact_source": {"job": 1}},
            },
            run_dir=cand_dir,
        )

    assert calls == {"ref": 5, "cand": 5, "base": 5}
    assert abs(receipt.metrics["overall_score"] - 0.60) < 1e-9
    assert abs(receipt.metrics[PAIRED_GAIN] - 0.30) < 1e-9
    assert abs(receipt.metrics["overall_score_gain"] - 0.30) < 1e-9
    assert receipt.metadata["repeats_per_task"] == 5
    assert receipt.metadata["replicate_scores"] == cand_seq
    assert receipt.metadata["base_replicate_scores"] == base_seq
    assert len(receipt.metadata["replicate_paired_gains"]) == 5
    assert abs(receipt.metadata["paired_base"]["overall_score"] - 0.30) < 1e-9
    assert (cand_dir / "rep_4").is_dir()
    assert (cand_dir / f"{PAIRED_BASE_DIR}_rep_4").is_dir()


def test_wildclaw_weights_repeats_flatten_across_one_reused_container_pool(tmp_path):
    from contextlib import contextmanager
    import threading
    import time

    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}", encoding="utf-8")
    (base_dir / "model.safetensors").write_bytes(b"fake")

    scorer = WildClawBenchWeightsScorer.__new__(WildClawBenchWeightsScorer)
    scorer.host = SimpleNamespace(staging_dir=None)
    scorer.source_root = tmp_path
    scorer.harness_path = tmp_path / "harness"
    scorer.harness_path.mkdir()
    scorer.settings = SimpleNamespace()
    scorer.container_host = object()
    scorer.container_unit = {"image": "unit@sha256:" + "a" * 64, "cpu": 8, "mem_gb": 16, "wall_s": 36000}
    scorer.concurrency = 6
    scorer.task_sets = SimpleNamespace(
        of=lambda split: [SimpleNamespace(id="t1"), SimpleNamespace(id="t2")],
        assert_unchanged=lambda root, split: None,
    )
    scorer.serve = SimpleNamespace()
    scorer.base_model = base_dir
    scorer.baseline_reference = base_dir
    scorer.forbidden_agent_root = None
    scorer.candidate_authorizer = lambda prov, path: None
    scorer.harness_sha256 = "h" * 64
    scorer.pair_base = False

    lease_acquires = []
    active_workers = {"cur": 0, "peak": 0}
    lock = threading.Lock()
    executed = []

    class FakeRunner:
        def __init__(self, idx):
            self.idx = idx

        def evaluate(self, harness_path, tasks, endpoint, *, evidence_dir, judge=None):
            assert len(tasks) == 1
            task = tasks[0]
            with lock:
                active_workers["cur"] += 1
                active_workers["peak"] = max(active_workers["peak"], active_workers["cur"])
            time.sleep(0.03)
            with lock:
                active_workers["cur"] -= 1
                executed.append((self.idx, task.id, evidence_dir.name))
            rep_num = 0 if evidence_dir.name == "ref_run" else int(evidence_dir.name.split("_")[-1])
            score = (rep_num + 1) * 0.1
            return [_fake_result(task.id, score, evidence_dir)]

    @contextmanager
    def fake_container_leases(container_host, unit, *, count, label="wildclaw"):
        lease_acquires.append(count)
        yield [(f"compute-{i}", f"lease-{i}", f"boxes-{i}") for i in range(count)]

    @contextmanager
    def fake_served_session_driver(compute, lease, *, base_url, model):
        yield f"endpoint-{lease}", f"judge-{lease}"

    scorer._served_session_driver = fake_served_session_driver
    runner_idx = {"n": 0}

    def fake_runner_factory(settings, *, source_root, containers, **extra):
        idx = runner_idx["n"]
        runner_idx["n"] += 1
        return FakeRunner(idx)

    scorer.runner_factory = fake_runner_factory

    def fake_run_paired(host, serve, *, weights, adapter, pair_base, journal_fields, run_pass):
        c_res = run_pass("http://127.0.0.1:8001/v1", "base", {}, False)
        return c_res, None, {"form": "base", "served_model": "base", "gpu": 1}

    eval_adapter = WildClawBenchWeightsAdapter(
        scorer, fingerprint="fp", splits=("gate_n1_v1",), gate_split="gate_n1_v1",
        baseline_receipt_path=tmp_path / "baseline_receipt.json",
    )
    ref_dir = tmp_path / "ref_run"
    with patch("multivac_rsi_evals_wildclaw.weights_evaluation.container_leases", side_effect=fake_container_leases), \
         patch("multivac_rsi_evals_wildclaw.weights_evaluation.run_paired_served_passes", side_effect=fake_run_paired):
        receipt = eval_adapter.score(
            base_dir,
            {
                "split": "gate_n1_v1",
                "repeats_per_task": 5,
                "execution_context": {"purpose": "reference", "candidate_sha256": "b" * 64},
            },
            run_dir=ref_dir,
        )

    # Container leases acquired ONCE for all 10 flattened (rep, task) items, NOT 5 times!
    assert lease_acquires == [6]
    assert len(executed) == 10
    assert active_workers["peak"] >= 2
    assert receipt.metadata["repeats_per_task"] == 5
    assert [round(x, 4) for x in receipt.metadata["replicate_scores"]] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert abs(receipt.metrics["overall_score"] - 0.30) < 1e-9
    assert (ref_dir / "rep_4").is_dir()
