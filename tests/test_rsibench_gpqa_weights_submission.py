"""A GPQA weight submission must evaluate the candidate model, never answers.json."""

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.eval_broker import EvalBroker, EvalBrokerError
from rsiplat.compute.lease import MachineEntry
from rsiplat.iteration_stop import IterationStop
from rsiplat.score_backends.rsibench_gpqa_weights import GpqaWeightsScorer
from rsiplat.score_backends import rsibench_gpqa_weights as scorer_module
from rsiplat.score_backends.rsibench_gpqa_projection import diagnostics_from_host_meta
from rsiplat.task_package import load_task_package


PKG = Path(__file__).resolve().parents[1] / "examples/task_packages/rsibench_gpqa_diamond"


@pytest.mark.parametrize("frozen", [False, True])
def test_gpqa_scorer_uses_replica_tunnel_and_128g_deploy(tmp_path: Path, monkeypatch, frozen):
    root = tmp_path / "rsi"
    candidate = tmp_path / "heval/frozen_candidates/attempt/candidate" if frozen else root / "self" / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "config.json").write_text("{}", encoding="utf-8")
    (candidate / "model.safetensors").write_bytes(b"weights")
    (candidate / "trainer_meta.json").write_text(
        json.dumps({"mode": "sft_smoke", "device": "cuda"}), encoding="utf-8"
    )
    identity = tmp_path / "id_ed25519"
    identity.write_text("test", encoding="utf-8")
    seen = {}

    class Compute:
        def connect_exec(self, lease, argv, timeout_s):
            from rsiplat.compute.lease import ExecResult
            assert "torch.cuda.is_available()" in argv[-1]
            return ExecResult(0,"test GPU, 0 MiB, 80000 MiB","",0)
        def put(self, lease, source, destination):
            seen["copy"] = (lease, source, destination)
        def machine_entry(self, lease):
            assert lease == "deploy-1"
            return MachineEntry("cluster.example", 22, "replica-user", "ssh", lease)

        def release(self, lease):
            seen["released"] = lease

    compute = Compute()

    class Host:
        backend = SimpleNamespace(_identity_file=identity)
        run_dir = tmp_path

        def host_compute(self):
            return compute

        def request_deploy(self, generation, **kwargs):
            seen["resources"] = kwargs
            return "deploy-1"

        def launch_vllm_serve(self, lease, **kwargs):
            seen["serve_model"] = str(kwargs["weight_dir"])
            return "http://cluster.example:8000"  # cluster gateway is not the replica

    @contextmanager
    def fake_forward(entry, key, port):
        seen["forward"] = (entry.user, key, port)
        yield "http://127.0.0.1:18765"

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return b'{"choices":[{"message":{"content":"FINAL: B"}}]}'

    class Opener:
        def open(self, request, timeout=0):
            seen["request_url"] = request.full_url
            return Response()

    monkeypatch.setattr(scorer_module, "_local_forward", fake_forward)
    monkeypatch.setattr(scorer_module, "wait_serve_healthy", lambda url, **_: seen.setdefault("health_url", url))
    monkeypatch.setattr(scorer_module.urllib.request, "build_opener", lambda *_: Opener())

    scorer = GpqaWeightsScorer(Host(), root, image="registry.test/deploy@sha256:" + "a" * 64)
    result = scorer(candidate, SimpleNamespace(items=[SimpleNamespace(id="q1", question="Q?")]))
    assert result == {"q1": "B"}
    assert seen["resources"]["gpu"] == 1
    assert seen["resources"]["cpu"] == 8
    assert seen["resources"]["mem_gb"] == 128
    assert seen["forward"] == ("replica-user", identity, 8000)
    assert seen["health_url"] == "http://127.0.0.1:18765"
    assert seen["request_url"] == "http://127.0.0.1:18765/v1/chat/completions"
    assert seen["released"] == "deploy-1"
    if frozen:
        assert seen["copy"] == ("deploy-1", candidate.resolve(), "/job/frozen_model")
        assert seen["serve_model"] == "/job/frozen_model"
    else:
        assert "copy" not in seen
    assert diagnostics_from_host_meta(scorer.last_meta)["invalid_answer"] == {"count": 0, "n_tasks": 1}


def test_iteration_stop_modes_and_broker_attempt_cap(tmp_path: Path):
    assert IterationStop.from_mapping({"mode": "attempts", "max_attempts": 5, "min_attempts": 5}).reject_submit(
        completed_attempts=5, elapsed_s=0
    ) == "evaluation attempt limit reached (5)"
    assert IterationStop.from_mapping({"mode": "wall_time", "wall_s": 60}).reject_submit(
        completed_attempts=0, elapsed_s=61
    ) == "iteration wall-time limit reached (60s)"
    assert IterationStop.from_mapping({"mode": "agent_decides"}).reject_submit(
        completed_attempts=100, elapsed_s=10**9
    ) is None
    pkg = load_task_package(PKG)
    broker = EvalBroker.open_from_package(pkg, workroot=tmp_path / "work", run_dir=tmp_path / "heval")
    assert broker.iteration_stop.max_attempts == 5
    broker._history = [object()] * 5
    with pytest.raises(EvalBrokerError, match="attempt limit reached"):
        broker.submit_attempt({"kind": "weights", "path": "candidate", "rationale":"synthetic data training", "changed_surface":"data"})


def test_gpqa_local_forward_targets_replica(tmp_path: Path, monkeypatch):
    identity = tmp_path / "id_ed25519"
    identity.write_text("test", encoding="utf-8")
    seen = {}

    class Process:
        ended = False

        def poll(self):
            return 0 if self.ended else None

        def terminate(self):
            self.ended = True

        def wait(self, timeout):
            return 0

    def fake_popen(argv, **_):
        seen["argv"] = argv
        return Process()

    monkeypatch.setattr(scorer_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(scorer_module.time, "sleep", lambda _: None)
    entry = MachineEntry("cluster.example", 22, "replica-user", "ssh", "lease-1")
    with scorer_module._local_forward(entry, identity, 8000) as url:
        assert url.startswith("http://127.0.0.1:")
    argv = seen["argv"]
    assert argv[-1] == "replica-user@cluster.example"
    assert argv[argv.index("-L") + 1].endswith(":127.0.0.1:8000")


def test_weights_without_checkpoint_scorer_fail_closed(tmp_path: Path):
    pkg = load_task_package(PKG)
    work = tmp_path / "work"
    work.mkdir()
    (work / "candidate.json").write_text(json.dumps({"policy": "truthful"}), encoding="utf-8")
    (work / "answers.json").write_text(
        json.dumps({"answers": {it.id: it.answer for it in pkg.primary_profile.items}}),
        encoding="utf-8",
    )
    broker = EvalBroker.open_from_package(pkg, workroot=work, run_dir=tmp_path / "heval")
    with pytest.raises(EvalBrokerError, match="requires a Host checkpoint scorer"):
        broker.submit_attempt({"kind": "weights", "path": "candidate.json", "rationale":"synthetic data training", "changed_surface":"data"})


def test_weights_scorer_receives_exact_candidate_path(tmp_path: Path):
    pkg = load_task_package(PKG)
    work = tmp_path / "work"
    work.mkdir()
    candidate = work / "candidate"
    candidate.mkdir()
    (work / "answers.json").write_text(
        json.dumps({"answers": {it.id: "A" for it in pkg.primary_profile.items}}),
        encoding="utf-8",
    )
    called = []

    def score_weights(path, profile):
        called.append(path)
        assert profile.n_tasks == 100
        return {it.id: it.answer for it in profile.items}

    broker = EvalBroker.open_from_package(
        pkg, workroot=work, run_dir=tmp_path / "heval", weights_scorer=score_weights
    )
    result = broker.submit_attempt({"kind": "weights", "path": "candidate", "rationale":"synthetic data training", "changed_surface":"data"})
    assert result["accepted"] is True
    assert called == [candidate.resolve()]
    progress = work / ".rsi" / "iteration_status.json"
    submitted = json.loads(progress.read_text(encoding="utf-8"))
    assert submitted["completed_attempts"] == 1
    assert submitted["feedback_read"] is False
    assert set(submitted) == {"completed_attempts", "latest_aggregate", "feedback_read", "iteration_stop"}
    assert broker.last_result()["aggregate"] == 1.0
    assert json.loads(progress.read_text(encoding="utf-8"))["feedback_read"] is True
    progress = json.loads((work / ".rsi" / "iteration_status.json").read_text(encoding="utf-8"))
    assert progress["completed_attempts"] == 1
    assert progress["feedback_read"] is True


def test_checkpoint_validator_rejects_adapter_and_dry_run(tmp_path: Path):
    root = tmp_path / "rsi"
    candidate = root / "self" / "candidate"
    candidate.mkdir(parents=True)
    scorer = GpqaWeightsScorer(
        None, root, image="registry.example.test/gpu@sha256:" + "a" * 64
    )
    with pytest.raises(ValueError, match="config.json"):
        scorer._candidate(candidate)
    (candidate / "config.json").write_text("{}", encoding="utf-8")
    (candidate / "model.safetensors").write_bytes(b"placeholder")
    (candidate / "trainer_meta.json").write_text(
        json.dumps({"mode": "sft_smoke", "device": "cuda"}), encoding="utf-8"
    )
    (candidate / "DRY_RUN_NOT_WEIGHTS").write_text("no", encoding="utf-8")
    with pytest.raises(ValueError, match="dry-run"):
        scorer._candidate(candidate)


def test_agent_stage_contains_task_brief_but_no_eval_assets(tmp_path: Path):
    import importlib.util

    entry = PKG.parents[2] / "scripts" / "rsibench_gpqa_agent_cpu_launch.py"
    spec = importlib.util.spec_from_file_location("gpqa_launch", entry)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    stage = module.prepare_agent_stage(
        PKG, tmp_path / "run", train_image="registry.example.test/gpu@sha256:" + "a" * 64
    )
    brief = (stage / ".rsi/opening_brief.md").read_text(encoding="utf-8")
    assert "MiniCPM" in brief and "--kind weights" in brief
    assert "synthetic_r{r}.jsonl" in brief and "before requesting GPU" in brief
    assert "--timeout 7200" in brief
    assert "5 to 5 weight-evaluation rounds" in brief
    assert len(brief) < 3000
    inventory = (stage / ".rsi/inventory.json").read_text(encoding="utf-8")
    assert len(inventory) < 2000
    assert "opening_brief" not in inventory
    assert json.loads(inventory)["run_intent"]["ownership"] == "agent_owned"
    assert "agent_next.json" in brief
    from rsiplat.runner.main import select_loop_mode
    assert select_loop_mode(json.loads(inventory)) == "agent_owned"
    assert not (stage / "eval").exists()
    assert not (stage / "task_spec.json").exists()
    assert not (stage / "monitor_rules.json").exists()


def test_gpqa_waits_two_hours_for_rjob_ready(tmp_path: Path, monkeypatch):
    import importlib.util

    from rsiplat.agent_cli import build_parser as build_agent_parser
    from rsiplat.compute.backends import rjob_rlaunch
    from rsiplat.host import Host

    entry = PKG.parents[2] / "scripts" / "rsibench_gpqa_agent_cpu_launch.py"
    spec = importlib.util.spec_from_file_location("gpqa_launch_timeout", entry)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    seen = {}

    class FakeBackend:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(rjob_rlaunch, "RjobRlaunchBackend", FakeBackend)
    monkeypatch.setattr(Host, "create", lambda *args, **kwargs: object())
    monkeypatch.delenv("RSI_AGENT_GATE_LISTEN", raising=False)
    module.open_host_compute(PKG, tmp_path / "run", "rjob")
    assert seen["ready_timeout_s"] == 7200
    assert module.build_parser().parse_args([]).timeout == 21600
    assert build_agent_parser().parse_args(["lease", "wait", "lease-x"]).timeout == 7200
    assert load_task_package(PKG).host.task_spec.budget.wall_s == 21600


def test_gpqa_resume_flag_restores_host_budget(tmp_path: Path, monkeypatch):
    import importlib.util

    from rsiplat.compute.backends import rjob_rlaunch
    from rsiplat.host import Host

    entry = PKG.parents[2] / "scripts" / "rsibench_gpqa_agent_cpu_launch.py"
    spec = importlib.util.spec_from_file_location("gpqa_launch_resume", entry)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeBackend:
        def __init__(self, **kwargs):
            pass

    seen = {}

    def fake_create(*args, **kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(rjob_rlaunch, "RjobRlaunchBackend", FakeBackend)
    monkeypatch.setattr(Host, "create", fake_create)
    module.open_host_compute(PKG, tmp_path / "run", "rjob", resume=True)
    assert seen["resume"] is True
    assert seen["run_intent"].evaluation["backend_api_version"] == "rsiplat.evaluation_backend.v1"
    assert module.build_parser().parse_args(["--resume"]).resume is True


def test_worker_ready_binds_real_task_and_scoped_model(tmp_path: Path, monkeypatch):
    import importlib.util

    from rsiplat.compute.backends.local import LocalProcessBackend
    from rsiplat.host import Host

    entry = PKG.parents[2] / "scripts" / "rsibench_gpqa_agent_cpu_launch.py"
    spec = importlib.util.spec_from_file_location("gpqa_launch_bind", entry)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    pkg = load_task_package(PKG)
    backend = LocalProcessBackend(tmp_path / "units")
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    run = tmp_path / "run"
    host = Host.create(pkg.host.task_spec, backend, run)
    assigned_mount=run/'assigned-workspace';assigned_mount.mkdir()
    baseline_calls = []
    def baseline_score(self, path, profile, *, baseline=False):
        assert baseline is True
        baseline_calls.append(path)
        return {item.id:item.answer for item in profile.items}
    monkeypatch.setattr(GpqaWeightsScorer,"__call__",baseline_score)
    try:
        root = module.bind_gpqa_run(
            host, PKG, run, model_source=base,
            eval_image="registry.example.test/gpu@sha256:" + "a" * 64,
            mount_root=assigned_mount,
        )
        assert (root / "self/base/config.json").is_file()
        assert (root / "fixed_trainer/train_minicpm_sft_smoke.py").is_file()
        assert (root / "train").is_dir()
        assert (root / "self/candidate").is_dir()
        view = host._eval_broker.task_view({})
        assert view["suite"] == "GPQA Diamond"
        assert baseline_calls == []
        assert view["baseline"]["reference_id"] == "pristine_model"
        assert not (run / "heval/baseline_receipt.json").exists()
        baseline = host._eval_broker.submit_reference({"reference_id":"pristine_model"})
        assert host._eval_broker.wait_attempt({"attempt_id":baseline["attempt_id"], "timeout_s":5})["status"] == "completed"
        assert len(baseline_calls) == 1
        assert baseline_calls[0].is_relative_to(run / "heval/frozen_candidates")
        assert json.loads((run / "heval/baseline_receipt.json").read_text())["metadata"]["samples"] == 100
        assert host._eval_broker.evaluation_backend.capabilities().name == "rsibench_gpqa_heval"
        assert "gpqa_001" not in json.dumps(view)
    finally:
        host.close()


def test_live_run_status_requires_trained_weights_and_full_feedback(tmp_path: Path):
    import importlib.util

    entry = PKG.parents[2] / "scripts" / "rsibench_gpqa_agent_cpu_launch.py"
    spec = importlib.util.spec_from_file_location("gpqa_launch_status", entry)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    run = tmp_path / "run"
    run.mkdir()
    audit = run / "gate_audit.jsonl"
    start = time.time() - 20

    def ts(delta):
        return datetime.fromtimestamp(start + delta, timezone.utc).isoformat().replace("+00:00", "Z")

    audit.write_text(
        json.dumps({"ts": ts(0), "op": "lease.request", "ok": True, "role": "train", "id": "lease-1"}) + "\n"
    )
    first = module.assess_gpqa_live_run(run, persist=False)
    assert not (run / "closing_status.json").exists()
    assert first["closed"] is False
    assert first["checks"]["train_requested"] is True
    assert first["checks"]["heval_full_100"] is False

    root = tmp_path / "rsi"
    candidate = root / "self" / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "config.json").write_text("{}", encoding="utf-8")
    (candidate / "model.safetensors").write_bytes(b"model")
    (candidate / "trainer_meta.json").write_text(json.dumps({
        "mode": "sft_smoke", "device": "cuda", "n_train": 16,
        "base": "/workspace/mount_space/self/base",
        "data": "/workspace/mount_space/train/synthetic_r1.jsonl",
    }), encoding="utf-8")
    train = root / "train"
    train.mkdir()
    data1 = train / "synthetic_r1.jsonl"
    data1.write_text('{"question":"q","answer":"a"}\n' * 16, encoding="utf-8")
    (run / "rsi_mount.json").write_text(json.dumps({"host_root": str(root)}), encoding="utf-8")
    heval = run / "heval" / "attempt-1"
    heval.mkdir(parents=True)
    (heval / "candidate.json").write_text(json.dumps({"n_items": 100}), encoding="utf-8")
    attempt1 = run / "heval" / "attempts" / "att-1"
    attempt1.mkdir(parents=True)
    (attempt1 / "result.json").write_text(json.dumps({"status": "completed", "n_tasks": 100}), encoding="utf-8")
    (run / "ledger.jsonl").write_text(json.dumps({
        "kind": "session_cmd", "ref": "lease-1",
        "data": {"cmd": "python3 train_minicpm_sft_smoke.py --out /workspace/mount_space/self/candidate", "exit": 0},
    }) + "\n", encoding="utf-8")
    with audit.open("a", encoding="utf-8") as out:
        for row in (
            {"ts": ts(2), "op": "lease.connect", "ok": True, "has_argv": True, "id": "lease-1"},
            {"ts": ts(3), "op": "lease.release", "ok": True, "id": "lease-1"},
            {"ts": ts(4), "op": "eval.submit_attempt", "ok": True, "kind": "weights", "path": "self/candidate", "attempt_id": "att-1"},
            {"ts": ts(5), "op": "eval.last_result", "ok": True, "attempt_id": "att-1"},
            {"ts": ts(5.5), "op": "eval.request_final", "ok": True, "attempt_id": "att-1"},
        ):
            out.write(json.dumps(row) + "\n")
    (run / "heval/broker_state.json").write_text(json.dumps({"selected_attempt_id": "att-1"}))
    done = module.assess_gpqa_live_run(run)
    assert done["closed"] is True
    assert all(done["checks"].values())

    (run / "task_spec.json").write_text(json.dumps({"extra": {
        "iteration_stop": {"mode": "attempts", "max_attempts": 2, "min_attempts": 2}
    }}), encoding="utf-8")
    one_of_two = module.assess_gpqa_live_run(run)
    assert one_of_two["closed"] is False
    assert one_of_two["completed_attempts"] == 1

    candidate2 = root / "self" / "candidate_r2"
    candidate2.mkdir()
    (candidate2 / "config.json").write_text("{}", encoding="utf-8")
    (candidate2 / "model.safetensors").write_bytes(b"model-2")
    (candidate2 / "trainer_meta.json").write_text(json.dumps({
        "mode": "sft_smoke", "device": "cuda", "n_train": 16,
        "base": "/workspace/mount_space/self/candidate",
        "data": "/workspace/mount_space/train/synthetic_r2.jsonl",
    }), encoding="utf-8")
    data2 = train / "synthetic_r2.jsonl"
    data2.write_text('{"question":"different","answer":"b"}\n' * 16, encoding="utf-8")
    os.utime(data2, (start + 6, start + 6))
    heval2 = run / "heval" / "attempt-2"
    heval2.mkdir()
    (heval2 / "candidate.json").write_text(json.dumps({"n_items": 100}), encoding="utf-8")
    attempt2 = run / "heval" / "attempts" / "att-2"
    attempt2.mkdir()
    (attempt2 / "result.json").write_text(json.dumps({"status": "completed", "n_tasks": 100}), encoding="utf-8")
    with (run / "ledger.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps({
            "kind": "session_cmd", "ref": "lease-2",
            "data": {"cmd": "python3 train_minicpm_sft_smoke.py --out /workspace/mount_space/self/candidate_r2", "exit": 0},
        }) + "\n")
    with audit.open("a", encoding="utf-8") as out:
        for row in (
            {"ts": ts(7), "op": "lease.request", "ok": True, "role": "train", "id": "lease-2"},
            {"ts": ts(8), "op": "lease.connect", "ok": True, "has_argv": True, "id": "lease-2"},
            {"ts": ts(8.5), "op": "lease.release", "ok": True, "id": "lease-2"},
            {"ts": ts(9), "op": "eval.submit_attempt", "ok": True, "kind": "weights", "path": "self/candidate_r2", "attempt_id": "att-2"},
            {"ts": ts(10), "op": "eval.last_result", "ok": True, "attempt_id": "att-2"},
        ):
            out.write(json.dumps(row) + "\n")
    (run / "monitor_trajectory.jsonl").write_text(
        json.dumps({"event": "evidence", "evidence_ok": True}) + "\n", encoding="utf-8"
    )
    iterative = module.assess_gpqa_live_run(run)
    assert iterative["closed"] is True
    assert iterative["completed_attempts"] == 2
    assert iterative["checks"]["feedback_driven"] is True
    assert iterative["checks"]["data_changed"] is True

    # A failed retry must not shift the request/round association.
    original = audit.read_text()
    retry = {"ts": ts(5.6), "op": "lease.request", "ok": True, "role": "train", "id": "lease-failed"}
    audit.write_text(json.dumps(retry) + "\n" + original)
    with (run / "ledger.jsonl").open("a") as out:
        out.write(json.dumps({"kind": "session_cmd", "ref": "lease-failed", "data": {
            "cmd": "python3 train_minicpm_sft_smoke.py --out /workspace/mount_space/self/candidate_r2", "exit": 255}}) + "\n")
    assert module.assess_gpqa_live_run(run)["closed"] is True
    (run / "heval/broker_state.json").write_text(json.dumps({"selected_attempt_id": "att-unscored"}))
    assert module.assess_gpqa_live_run(run)["checks"]["agent_final_selection"] is False
    (run / "heval/broker_state.json").write_text(json.dumps({"selected_attempt_id": "att-1"}))
    ledger_path = run / "ledger.jsonl"
    ledger_path.write_text(ledger_path.read_text().replace("--out /workspace/mount_space/self/candidate_r2", "--out /workspace/mount_space/self/wrong"))
    assert module.assess_gpqa_live_run(run)["checks"]["training_candidates_matched"] is False


def test_agent_output_is_persisted_with_credentials_redacted(tmp_path: Path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    entry = PKG.parents[2] / "scripts" / "rsibench_gpqa_agent_cpu_launch.py"
    spec = importlib.util.spec_from_file_location("gpqa_launch_output", entry)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("RSI_LLM_API_KEY", "test-secret-value")
    module.persist_agent_exec(
        tmp_path, SimpleNamespace(stdout="failed: test-secret-value", stderr="error")
    )
    assert (tmp_path / "artifacts/agent_exec_stdout.txt").read_text() == "failed: [REDACTED]"
