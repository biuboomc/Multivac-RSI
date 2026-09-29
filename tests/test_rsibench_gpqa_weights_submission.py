"""A GPQA weight submission must evaluate the candidate model, never answers.json."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.eval_broker import EvalBroker, EvalBrokerError
from rsiplat.compute.lease import MachineEntry
from rsiplat.score_backends.rsibench_gpqa_weights import GpqaWeightsScorer
from rsiplat.score_backends import rsibench_gpqa_weights as scorer_module
from rsiplat.task_package import load_task_package


PKG = Path(__file__).resolve().parents[1] / "examples/task_packages/rsibench_gpqa_diamond"


def test_gpqa_scorer_uses_replica_tunnel_and_128g_deploy(tmp_path: Path, monkeypatch):
    root = tmp_path / "rsi"
    candidate = root / "self" / "candidate"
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
        broker.submit_attempt({"kind": "weights", "path": "candidate.json"})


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
    result = broker.submit_attempt({"kind": "weights", "path": "candidate"})
    assert result["accepted"] is True
    assert called == [candidate.resolve()]
    assert broker.last_result()["aggregate"] == 1.0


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
    assert "synthetic.jsonl" in brief and "before requesting a GPU" in brief
    assert "--timeout 7200" in brief
    assert len(brief) < 2000
    inventory = (stage / ".rsi/inventory.json").read_text(encoding="utf-8")
    assert len(inventory) < 2000
    assert "opening_brief" not in inventory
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
    monkeypatch.setattr(Host, "create", lambda *args: object())
    monkeypatch.delenv("RSI_AGENT_GATE_LISTEN", raising=False)
    module.open_host_compute(PKG, tmp_path / "run", "rjob")
    assert seen["ready_timeout_s"] == 7200
    assert module.build_parser().parse_args([]).timeout == 21600
    assert build_agent_parser().parse_args(["lease", "wait", "lease-x"]).timeout == 7200
    assert load_task_package(PKG).host.task_spec.budget.wall_s == 21600


def test_worker_ready_binds_real_task_and_scoped_model(tmp_path: Path):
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
    backend._rsi_host_root = tmp_path / "rsi"  # simulate the assigned per-run mount
    backend._platform_rsi_name = "rsi-test"
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    run = tmp_path / "run"
    host = Host.create(pkg.host.task_spec, backend, run)
    try:
        root = module.bind_gpqa_run(
            host, PKG, run, model_source=base,
            eval_image="registry.example.test/gpu@sha256:" + "a" * 64,
        )
        assert (root / "self/base/config.json").is_file()
        assert (root / "fixed_trainer/train_minicpm_sft_smoke.py").is_file()
        assert (root / "train").is_dir()
        assert (root / "self/candidate").is_dir()
        view = host._eval_broker.task_view({})
        assert view["n_tasks"] == 100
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
    audit.write_text(
        json.dumps({"op": "lease.request", "ok": True, "role": "train"}) + "\n"
    )
    first = module.assess_gpqa_live_run(run)
    assert first["closed"] is False
    assert first["checks"]["train_requested"] is True
    assert first["checks"]["heval_full_100"] is False

    root = tmp_path / "rsi"
    candidate = root / "self" / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "config.json").write_text("{}", encoding="utf-8")
    (candidate / "model.safetensors").write_bytes(b"model")
    (candidate / "trainer_meta.json").write_text(
        json.dumps({"mode": "sft_smoke", "device": "cuda", "n_train": 1}), encoding="utf-8"
    )
    train = root / "train"
    train.mkdir()
    (train / "synthetic.jsonl").write_text('{"question":"q","answer":"a"}\n', encoding="utf-8")
    (run / "rsi_mount.json").write_text(json.dumps({"host_root": str(root)}), encoding="utf-8")
    heval = run / "heval" / "attempt"
    heval.mkdir(parents=True)
    (heval / "candidate.json").write_text(json.dumps({"n_items": 100}), encoding="utf-8")
    with audit.open("a", encoding="utf-8") as out:
        for row in (
            {"op": "lease.connect", "ok": True, "has_argv": True},
            {"op": "lease.release", "ok": True},
            {"op": "eval.submit_attempt", "ok": True, "kind": "weights"},
            {"op": "eval.last_result", "ok": True},
        ):
            out.write(json.dumps(row) + "\n")
    done = module.assess_gpqa_live_run(run)
    assert done["closed"] is True
    assert all(done["checks"].values())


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
