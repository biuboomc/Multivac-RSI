import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.lease import LeaseState, Role
from multivac_rsi.eval_contract import load_eval_profile
from multivac_rsi_evals_harness_support import dsh_harness_worker
from multivac_rsi_evals_rsibench import rsibench_gpqa_harness
from multivac_rsi_evals_rsibench.rsibench_gpqa_harness import GpqaHarnessScorer

SKILL = "---\nname: careful\ndescription: Careful answers.\n---\nCheck units.\n"
PROTOCOL = {"python": "python3", "concurrency": 2, "session_timeout_s": 60, "request_timeout_s": 60,
            "execution_timeout_s": 600, "queue_timeout_s": 60, "cpu": 2, "mem_gb": 4,
            "environment": {"DSH_PERMISSION_MODE": "danger-full-access"}, "service": "configured-driver"}


def _profile():
    package = Path(__file__).resolve().parents[1] / "examples/task_packages/rsibench_gpqa_diamond"
    return load_eval_profile(package / "eval/profile_smoke_n2.json")


def _harness(root):
    (root / "skills").mkdir(parents=True)
    (root / "AGENTS.md").write_text("End with FINAL: X.")
    (root / "skills/careful.md").write_text(SKILL)
    return root


class FakeCompute:
    def __init__(self, tmp_path, profile, replies):
        self.tmp, self.profile, self.replies = tmp_path, profile, replies
        self.puts, self.released, self.specs = {}, [], []

    def request(self, spec):
        self.specs.append(spec)
        return "L1"

    def put(self, lease, src, dst):
        source = Path(src)
        self.puts[dst] = source.read_text() if source.is_file() else sorted(p.name for p in source.rglob("*"))

    def connect_exec(self, lease, argv, timeout_s=60):
        self.argv = argv
        questions = json.loads(self.puts["/job/questions.json"])
        out = self.tmp / "answers.jsonl"
        out.write_text("".join(json.dumps({"id": q["id"], "status": "ok", "final": self.replies[i]}) + "\n"
                               for i, q in enumerate(questions)))
        return SimpleNamespace(exit_code=0, timed_out=False, stdout="", stderr="")

    def get(self, lease, src):
        assert src == "/job/out/answers.jsonl"
        return self.tmp / "answers.jsonl"

    def release(self, lease):
        self.released.append(lease)


MANAGED_TRANSPORT = {"kind": "budgeted_proxy", "bounds_plugin": "vllm-reviewed-context", "options": {},
                     "listen_host": "0.0.0.0", "advertise_host": "10.0.0.4", "port": 0,
                     "service_binding": "configured-driver", "service_identity": "process"}


def _host(tmp_path, compute, *, state=LeaseState.RUNNING, managed=True):
    from multivac_rsi.agent_driver import AgentDriverSpec
    binding = SimpleNamespace(lease_id="D1", base_url="http://10.0.0.2:8000/v1", model="minicpm-driver")
    host = SimpleNamespace(run_dir=tmp_path / "run", host_compute=lambda: compute,
                           _driver_service_bindings={"configured-driver": binding},
                           gateway=SimpleNamespace(_live={"D1": SimpleNamespace(rec=SimpleNamespace(state=state))}),
                           artifacts=SimpleNamespace(resolve=lambda ref: Path(ref)),
                           trajectory_journal=lambda: SimpleNamespace(append=lambda *a, **k: None))
    if managed:
        # What prepare_managed_driver records: the Agent's own bound spec and metered transport.
        host._managed_driver_spec = SimpleNamespace(
            driver=AgentDriverSpec(kind="local_serve", base_url="http://10.0.0.2:8000/v1", model="minicpm-driver",
                                   timeout_s=60, api_protocol="chat_completions",
                                   output_limit_parameter="max_tokens"),
            driver_transport=MANAGED_TRANSPORT)
    return host


@pytest.fixture
def metered(monkeypatch):
    """configured_model_client and DriverStreamProxy doubles; records what each was given."""
    import contextlib
    import multivac_rsi.driver_proxy as driver_proxy
    import multivac_rsi.driver_transport as driver_transport
    seen = {"clients": [], "proxies": []}

    @contextlib.contextmanager
    def client(host, spec, transport, *, purpose=None):
        assert purpose == "harness_evaluation"
        seen["clients"].append((spec.model, transport.get("bounds_plugin"), transport.get("service_binding")))
        yield SimpleNamespace(spec=spec)

    class Proxy:
        def __init__(self, driver, *, host, port, on_failure):
            self.listen, self.api_key, self.scope_id = host, "scoped-proxy-credential", "scope-1"
            self.server, self.closed = SimpleNamespace(server_port=4321), False
            seen["proxies"].append(self)

        def start(self):
            return self

        def close(self):
            self.closed = True

    monkeypatch.setattr(driver_transport, "configured_model_client", client)
    monkeypatch.setattr(driver_proxy, "DriverStreamProxy", Proxy)
    return seen


@pytest.fixture
def staged(monkeypatch):
    import multivac_rsi.agent_cpu as agent_cpu
    import multivac_rsi.compute.readiness as readiness
    monkeypatch.setattr(agent_cpu, "stage_platform_runtime", lambda compute, lease, root, packages=(): {"PYTHONPATH": "/opt/rt/src"})
    monkeypatch.setattr(readiness, "wait_compute_ready", lambda compute, lease, deadline: None)


def test_scorer_sends_questions_only_and_scores_on_host(tmp_path, staged, metered):
    profile = _profile()
    gold = [item.answer for item in profile.items]
    wrong = next(letter for letter in "ABCD" if letter != gold[1])
    compute = FakeCompute(tmp_path, profile, [f"reasoning\nFINAL: {gold[0]}", f"FINAL: {wrong}"])
    host = _host(tmp_path, compute)
    (host.run_dir / "heval").mkdir(parents=True)
    scorer = GpqaHarnessScorer(host, image="img@sha256:" + "0" * 64, runtime_source_root=tmp_path,
                               service="configured-driver", protocol=PROTOCOL, forbidden_agent_root=tmp_path / "live")
    answers = scorer(_harness(tmp_path / "frozen"), profile)
    assert answers == {profile.items[0].id: gold[0], profile.items[1].id: wrong}
    sent = json.loads(compute.puts["/job/questions.json"])
    assert [set(row) for row in sent] == [{"id", "prompt"}] * 2
    config = json.loads(compute.puts["/job/config.json"])
    # The managed service is reached through the run's metered transport, never directly.
    assert config["driver"] == {"kind": "openai_compatible", "base_url": "http://10.0.0.4:4321/v1",
                                "model": "minicpm-driver", "api_key_env": "RSI_AGENT_DRIVER_API_KEY", "timeout_s": 60,
                                "api_protocol": "chat_completions", "output_limit_parameter": "max_tokens"}
    assert metered["clients"] == [("minicpm-driver", "vllm-reviewed-context", "configured-driver")]
    assert metered["proxies"][0].closed and "RSI_DRIVER_PROXY_SCOPE_ID=scope-1" in compute.argv
    assert compute.specs[0].role is Role.ENV and compute.specs[0].gpu == 0
    assert "NO_PROXY=localhost,127.0.0.1,10.0.0.4" in compute.argv
    assert not any("10.0.0.2" in part for part in compute.argv)
    assert compute.argv[-2:] == ["multivac_rsi_evals_harness_support.dsh_harness_worker", "/job/config.json"]
    assert compute.released == ["L1"]
    evidence = next((host.run_dir / "heval").glob("gpqa-harness-*"))
    rows = [json.loads(line) for line in (evidence / "sessions.jsonl").read_text().splitlines()]
    assert [row["letter"] for row in rows] == [gold[0], wrong]


def test_scorer_fails_closed_when_no_session_reached_the_model(tmp_path, staged, metered):
    profile = _profile()
    compute = FakeCompute(tmp_path, profile, ["", ""])
    original = compute.connect_exec

    def all_errors(lease, argv, timeout_s=60):
        result = original(lease, argv, timeout_s)
        out = tmp_path / "answers.jsonl"
        rows = [dict(json.loads(line), status="error", error="session exited 1") for line in out.read_text().splitlines()]
        out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return result

    compute.connect_exec = all_errors
    host = _host(tmp_path, compute)
    (host.run_dir / "heval").mkdir(parents=True)
    scorer = GpqaHarnessScorer(host, image="i", runtime_source_root=tmp_path, service="configured-driver",
                               protocol=PROTOCOL)
    with pytest.raises(RuntimeError, match="no harness evaluation session completed"):
        scorer(_harness(tmp_path / "frozen"), profile)
    evidence = next((host.run_dir / "heval").glob("gpqa-harness-*"))
    assert json.loads((evidence / "candidate.json").read_text())["sessions_ok"] == 0
    assert compute.released == ["L1"]


def _concurrency_probe(tmp_path, monkeypatch, *, warm_rc):
    """Fake session children that record overlap; the warm-up returns ``warm_rc``."""
    import threading
    calls, active, peak, order = [], [0], [0], []
    lock = threading.Lock()

    def fake_run(argv, **kwargs):
        if "--warm" in argv:
            with lock:
                order.append("warm")
                assert active[0] == 0
            return SimpleNamespace(returncode=warm_rc, stdout="", stderr="")
        index = int(argv[-1])
        with lock:
            order.append(index)
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            calls.append((index, active[0]))
        import time
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "ok", "final": "FINAL: A"}) + "\n", stderr="")

    monkeypatch.setattr(dsh_harness_worker.subprocess, "run", fake_run)
    (tmp_path / "questions.json").write_text(json.dumps([{"id": f"q{i}", "prompt": "?"} for i in range(5)]))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"questions": str(tmp_path / "questions.json"), "workroot": str(tmp_path / "s"),
                                  "output": str(tmp_path / "out.jsonl"), "concurrency": 4, "session_timeout_s": 60}))
    assert dsh_harness_worker.main([str(config)]) == 0
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [row["id"] for row in rows] == [f"q{i}" for i in range(5)]
    return calls, peak[0], order


def test_worker_warms_the_cache_then_runs_every_session_concurrently(tmp_path, monkeypatch):
    """The warm-up completes before any session starts, and session 0 no longer runs alone."""
    calls, peak, order = _concurrency_probe(tmp_path, monkeypatch, warm_rc=0)
    assert order[0] == "warm" and order.count("warm") == 1
    assert peak == 4
    # Session 0 started alongside the others rather than alone.
    first_wave = {index for index, _active in calls[:4]}
    assert 0 in first_wave and len(first_wave) == 4


def test_worker_falls_back_to_one_session_alone_when_the_warm_up_fails(tmp_path, monkeypatch):
    calls, peak, order = _concurrency_probe(tmp_path, monkeypatch, warm_rc=1)
    assert order[:2] == ["warm", 0] and calls[0] == (0, 1) and peak > 1


def test_the_warm_up_initializes_the_runtime_without_a_session(tmp_path, monkeypatch, capsys):
    import sys
    import types
    seen = {}

    class FakeHarness:
        def __init__(self, **kwargs):
            seen["kwargs"] = kwargs

        def start(self):
            seen["started"] = True

        def start_session(self, *a, **k):  # pragma: no cover - must not be called
            raise AssertionError("the warm-up opens no session")

        def close(self):
            seen["closed"] = True

    monkeypatch.setitem(sys.modules, "deepseek_harness", types.SimpleNamespace(DeepSeekHarness=FakeHarness))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"workroot": str(tmp_path / "s")}))
    assert dsh_harness_worker.main(["--warm", str(config)]) == 0
    assert seen["started"] and seen["closed"]
    assert seen["kwargs"]["dsh_home"].startswith(str(tmp_path / "s"))
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == {"warm": True}


def test_scorer_never_scores_the_live_tree_or_a_stopped_driver(tmp_path, staged):
    profile = _profile()
    compute = FakeCompute(tmp_path, profile, ["", ""])
    live = _harness(tmp_path / "live/candidate")
    scorer = GpqaHarnessScorer(_host(tmp_path, compute), image="i", runtime_source_root=tmp_path,
                               service="configured-driver", protocol=PROTOCOL, forbidden_agent_root=tmp_path / "live")
    with pytest.raises(ValueError, match="live Agent tree"):
        scorer(live, profile)
    with pytest.raises(ValueError, match="reference harness"):
        scorer(_harness(tmp_path / "other"), profile, baseline=True)
    stopped = GpqaHarnessScorer(_host(tmp_path, compute, state=LeaseState.RELEASED), image="i",
                                runtime_source_root=tmp_path, service="configured-driver", protocol=PROTOCOL)
    with pytest.raises(RuntimeError, match="not running"):
        stopped(_harness(tmp_path / "frozen"), profile)
    assert compute.specs == []
    bare = GpqaHarnessScorer(_host(tmp_path, compute, managed=False), image="i", runtime_source_root=tmp_path,
                             service="configured-driver", protocol=PROTOCOL)
    with pytest.raises(ValueError, match="never sent to the service unmetered"):
        bare(_harness(tmp_path / "frozen-bare"), profile)
    assert compute.specs == []


EXTERNAL_DRIVER = {"kind": "openai_compatible", "base_url": "http://gateway.test:3888/v1", "model": "external-model",
                   "api_key_env": "RSI_TEST_UPSTREAM_KEY", "timeout_s": 900}
EXTERNAL_TRANSPORT = {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits",
                      "options": {"max_output_tokens": 32768}, "listen_host": "0.0.0.0", "advertise_host": "10.0.0.5"}


def test_external_driver_sessions_go_through_a_scoped_host_proxy(tmp_path, staged, monkeypatch):
    import contextlib
    import multivac_rsi.driver_proxy as driver_proxy
    import multivac_rsi.driver_transport as driver_transport
    proxies, clients = [], []

    @contextlib.contextmanager
    def client(host, spec, transport, *, purpose=None):
        assert purpose == "harness_evaluation"
        clients.append((spec.model, spec.api_key_env, transport["bounds_plugin"]))
        yield SimpleNamespace(spec=spec)

    class Proxy:
        def __init__(self, driver, *, host, port, on_failure):
            self.listen, self.api_key, self.scope_id = host, "scoped-proxy-credential", "scope-1"
            self.server, self.closed = SimpleNamespace(server_port=4321), False
            proxies.append(self)

        def start(self):
            return self

        def close(self):
            self.closed = True

    monkeypatch.setattr(driver_transport, "configured_model_client", client)
    monkeypatch.setattr(driver_proxy, "DriverStreamProxy", Proxy)
    profile = _profile()
    gold = [item.answer for item in profile.items]
    compute = FakeCompute(tmp_path, profile, [f"FINAL: {letter}" for letter in gold])
    host = _host(tmp_path, compute)
    host.trajectory_journal = lambda: SimpleNamespace(append=lambda *a, **k: None)
    (host.run_dir / "heval").mkdir(parents=True)
    protocol = {**PROTOCOL, "service": None, "driver": EXTERNAL_DRIVER, "driver_transport": EXTERNAL_TRANSPORT}
    scorer = GpqaHarnessScorer(host, image="i", runtime_source_root=tmp_path, service=None, protocol=protocol)
    assert scorer(_harness(tmp_path / "frozen"), profile) == dict(zip([item.id for item in profile.items], gold))
    assert clients == [("external-model", "RSI_TEST_UPSTREAM_KEY", "declared-api-limits")]
    assert proxies[0].listen == "0.0.0.0" and proxies[0].closed
    config = json.loads(compute.puts["/job/config.json"])
    assert config["driver"] == {"kind": "openai_compatible", "base_url": "http://10.0.0.5:4321/v1", "model": "external-model",
                                "api_key_env": "RSI_AGENT_DRIVER_API_KEY", "timeout_s": 900,
                                "api_protocol": "chat_completions", "output_limit_parameter": "max_tokens"}
    assert config["credential_file"] == "/job/driver_credential"
    assert compute.puts["/job/driver_credential"] == "scoped-proxy-credential"
    assert "RSI_DRIVER_PROXY_SCOPE_ID=scope-1" in compute.argv
    assert "NO_PROXY=localhost,127.0.0.1,10.0.0.5" in compute.argv
    assert not any("scoped-proxy-credential" in part for part in compute.argv)


def test_worker_exports_the_session_credential_from_its_file(tmp_path, monkeypatch):
    seen = []

    def fake_run(argv, **kwargs):
        import os
        seen.append(os.environ.get("RSI_AGENT_DRIVER_API_KEY"))
        return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "ok", "final": "FINAL: A"}) + "\n", stderr="")

    monkeypatch.setattr(dsh_harness_worker.subprocess, "run", fake_run)
    monkeypatch.delenv("RSI_AGENT_DRIVER_API_KEY", raising=False)
    (tmp_path / "credential").write_text("scoped\n")
    (tmp_path / "questions.json").write_text(json.dumps([{"id": "q0", "prompt": "?"}]))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"questions": str(tmp_path / "questions.json"), "workroot": str(tmp_path / "s"),
                                  "output": str(tmp_path / "out.jsonl"), "concurrency": 1, "session_timeout_s": 60,
                                  "credential_file": str(tmp_path / "credential"),
                                  "driver": {"api_key_env": "RSI_AGENT_DRIVER_API_KEY"}}))
    monkeypatch.setattr(dsh_harness_worker.os, "environ", dict(__import__("os").environ))
    assert dsh_harness_worker.main([str(config)]) == 0
    assert dsh_harness_worker.os.environ["RSI_AGENT_DRIVER_API_KEY"] == "scoped"


def test_session_runs_one_dsh_turn_with_the_candidate_profile(tmp_path, monkeypatch, capsys):
    import multivac_rsi.runner.engines as engines
    seen = {}

    class FakeDsh:
        def start(self, *, workdir, config):
            seen["profile"] = sorted(p.relative_to(workdir).as_posix() for p in (workdir / "harness/dsh/profile").rglob("*.md"))
            seen["config"] = config

        def run_turn(self, prompt, *, session_id=None):
            seen["prompt"], seen["session"] = prompt, session_id
            return SimpleNamespace(status="ok", error=None, messages=(
                SimpleNamespace(role="user", content=prompt, meta={}),
                SimpleNamespace(role="assistant", content="FINAL: B", meta={"finish_reason": "stop"})))

        def stop(self):
            seen["stopped"] = True

    monkeypatch.setattr(engines, "DshHarness", FakeDsh)
    _harness(tmp_path / "harness")
    (tmp_path / "questions.json").write_text(json.dumps([{"id": "q1", "prompt": "Pick one."}]))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"harness": str(tmp_path / "harness"), "questions": str(tmp_path / "questions.json"),
                                  "workroot": str(tmp_path / "sessions"), "driver": {"kind": "local_serve"}}))
    assert dsh_harness_worker.main(["--session", str(config), "0"]) == 0
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    # No native trace was written, so none is listed and no tokens are counted.
    assert row == {"status": "ok", "final": "FINAL: B", "error": None, "finish_reason": "stop", "trace_events": 0,
                   "trace_files": [], "tokens": None}
    assert seen["profile"] == ["harness/dsh/profile/AGENTS.md", "harness/dsh/profile/skills/careful.md"]
    assert seen["config"] == {"agent_driver": {"kind": "local_serve"}}
    assert seen["prompt"] == "Pick one." and seen["session"] == "harness-eval-0000" and seen["stopped"]


def test_plugin_declares_harness_candidates_and_generation_baseline(tmp_path):
    from multivac_rsi_evals_rsibench.gpqa_harness import GpqaHarnessEvaluation
    (tmp_path / "src/multivac_rsi").mkdir(parents=True)
    plugin = GpqaHarnessEvaluation(worker_image="img@sha256:" + "1" * 64, runtime_source_root=str(tmp_path),
                                   reference_id="generation_harness")
    fields = plugin.prepare(SimpleNamespace(package=SimpleNamespace(primary_profile=_profile())))
    assert fields["candidate_kind"] == "agent_harness" and fields["adapter"] == "rsibench_gpqa_harness"
    assert fields["baseline"]["reference_id"] == "generation_harness"
    assert fields["evaluator_runtime"]["fingerprint"].startswith("rsibench-gpqa-harness@sha256:")
    external = GpqaHarnessEvaluation(worker_image="img@sha256:" + "1" * 64, runtime_source_root=str(tmp_path),
                                     reference_id="generation_harness", driver=EXTERNAL_DRIVER,
                                     driver_transport=EXTERNAL_TRANSPORT)
    assert external.service is None and external.protocol["driver"]["model"] == "external-model"
    assert external.protocol["driver_transport"]["advertise_host"] == "10.0.0.5"
    with pytest.raises(ValueError, match="together"):
        GpqaHarnessEvaluation(worker_image="i", runtime_source_root=".", reference_id="r", driver=EXTERNAL_DRIVER)
    with pytest.raises(ValueError, match="advertise_host"):
        GpqaHarnessEvaluation(worker_image="i", runtime_source_root=".", reference_id="r", driver=EXTERNAL_DRIVER,
                              driver_transport={k: v for k, v in EXTERNAL_TRANSPORT.items() if k != "advertise_host"})
    with pytest.raises(ValueError, match="environment cannot replace"):
        GpqaHarnessEvaluation(worker_image="i", runtime_source_root=".", reference_id="r",
                              environment={"PYTHONPATH": "/x"})
