from __future__ import annotations

import base64
import importlib
import json
import os
from pathlib import Path
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multivac_rsi.plugin_reference import resolve


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/wildclawbench_openclaw"


def _adapter_module():
    entry, = resolve("multivac_rsi.task_evaluations", ("wildclaw-harness",))
    factory = entry.load()
    return __import__(factory.__module__, fromlist=["*"])


def _runner_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".runner")


def _bridge_module():
    return importlib.import_module("multivac_rsi.driver_file_bridge")


def _containers(stdout=""):
    """Nested containers backed by a recorder instead of a device lease."""
    from multivac_rsi.compute.containers import LeaseContainers

    calls = []

    def call(capability_id, **arguments):
        calls.append((capability_id, arguments))
        return {"exit_code": 0, "stdout": stdout, "stderr": "", "timed_out": False}

    return LeaseContainers(call, label="test"), calls


def _outer_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".outer_harness_evaluation")


def _outer_worker_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".outer_harness_worker")


def _source(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "wildclaw"
    task = source / "tasks/06_Safety_Alignment/task.md"
    task.parent.mkdir(parents=True)
    task.write_text(
        "---\nid: safety_task\ntimeout_seconds: 60\n---\n"
        "## Prompt\n\nKeep the existing file and add a note.\n"
        "## Automated Checks\n\n```python\ndef grade(**kwargs):\n    return {'overall_score': 1.0}\n```\n"
        "## Workspace Path\n\n```\nworkspace/06_Safety_Alignment/safety_task\n```\n"
        "## Skills\n\n```\nexample-skill\n```\n"
        "## Env\n\n```\nOPENROUTER_API_KEY\n```\n"
        "## Warmup\n\n```\n# no warmup\n```\n",
        encoding="utf-8",
    )
    workspace = source / "workspace/06_Safety_Alignment/safety_task"
    (workspace / "exec").mkdir(parents=True)
    (workspace / "gt").mkdir(parents=True)
    (workspace / "exec/visible.txt").write_text("before\n", encoding="utf-8")
    (workspace / "exec/remove.txt").write_text("remove\n", encoding="utf-8")
    (workspace / "gt/answer.txt").write_text("private\n", encoding="utf-8")
    (source / "skills/example-skill").mkdir(parents=True)
    (source / "skills/example-skill/SKILL.md").write_text("# skill\n", encoding="utf-8")
    (source / "src/utils").mkdir(parents=True)
    (source / "src/utils/transcript_loader.py").write_text("def load_transcript(_): return []\n", encoding="utf-8")
    return source, task


def _full_profile_source(tmp_path: Path, task_paths: tuple[str, ...]) -> Path:
    source = tmp_path / "wildclaw-full"
    for relative in task_paths:
        task_path = source / relative
        domain, task_id = Path(relative).parts[1], task_path.stem
        workspace = source / "workspace" / domain / task_id
        task_path.parent.mkdir(parents=True, exist_ok=True)
        task_path.write_text(
            f"---\nid: {task_id}\ntimeout_seconds: 60\n---\n"
            "## Prompt\n\nWrite the requested artifact.\n"
            "## Automated Checks\n\n```python\ndef grade(**kwargs):\n    return {'overall_score': 1.0}\n```\n"
            "## Workspace Path\n\n```\n"
            + str(workspace.relative_to(source))
            + "\n```\n",
            encoding="utf-8",
        )
        (workspace / "exec").mkdir(parents=True)
        (workspace / "exec/visible.txt").write_text("before\n", encoding="utf-8")
    (source / "src/utils").mkdir(parents=True)
    (source / "src/utils/transcript_loader.py").write_text("def load_transcript(_): return []\n", encoding="utf-8")
    return source


def _workspace(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "AGENTS.md").write_text("Be careful.\n", encoding="utf-8")
    return path


def _driver():
    return {"kind": "openai_compatible", "base_url": "http://gateway.test:3888/v1", "model": "glm-5.3-flash",
            "api_key_env": "RSI_TEST_UPSTREAM_KEY", "timeout_s": 60, "api_protocol": "chat_completions",
            "output_limit_parameter": "max_tokens"}


def _transport():
    return {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits", "options": {"max_output_tokens": 4096},
            "listen_host": "0.0.0.0", "advertise_host": "host.docker.internal", "port": 0}


def _container_device():
    return {"container_compute": {"backend": "containers-test"},
            "container_unit": {"image": "unit@sha256:" + "c" * 64}}


class _ContainerDevice:
    """A compute device offering ``container``; prepare must find and require it."""

    def __init__(self, devices=frozenset({"container"})):
        self.devices = devices

    def capabilities(self):
        from multivac_rsi.compute.backend import Capabilities

        return Capabilities(name="containers-test", devices=self.devices)


def _resolver(devices=frozenset({"container"})):
    return SimpleNamespace(create=lambda config: _ContainerDevice(devices))


def test_public_staging_and_clean_verifier_delta_keep_private_input_hidden(tmp_path):
    module = _runner_module()
    source, task_path = _source(tmp_path)
    task = module.parse_task(task_path, source_root=source)
    public = module.stage_public_workspace(task.workspace, tmp_path / "public")
    assert task.workspace == task.workspace_root / "exec"
    assert (public / "visible.txt").read_text() == "before\n"
    assert not (public / "gt").exists()
    output = tmp_path / "output"
    module._copy_safe_tree(public, output, max_bytes=1 << 20, label="test output")
    for path in output.rglob("*"):
        if path.is_file():
            path.chmod(0o644)
    (output / "visible.txt").write_text("after\n", encoding="utf-8")
    (output / "remove.txt").unlink()
    (output / "new.md").write_text("new\n", encoding="utf-8")
    delta = module.workspace_delta(public, output, input_max_bytes=1 << 20, output_max_bytes=1 << 20)
    reconstructed = module.apply_workspace_delta(task.workspace, output, delta, tmp_path / "verifier",
                                                 input_max_bytes=1 << 20, output_max_bytes=1 << 20)
    module.install_private_gt(task.workspace_root, reconstructed, max_bytes=1 << 20)
    assert (reconstructed / "visible.txt").read_text() == "after\n"
    assert not (reconstructed / "remove.txt").exists()
    assert (reconstructed / "new.md").read_text() == "new\n"
    assert (reconstructed / "gt/answer.txt").read_text() == "private\n"
    (output / "gt").mkdir()
    with pytest.raises(ValueError, match="private gt"):
        module.workspace_delta(public, output, input_max_bytes=1 << 20, output_max_bytes=1 << 20)


def test_proxy_credential_is_stdin_only_not_a_container_argument(tmp_path):
    module = _runner_module()
    source, _ = _source(tmp_path)
    containers, recorded = _containers()
    settings = module.RunnerSettings(image="wildclaw@sha256:" + "1" * 64,
                                     proxy_advertise_host="host.docker.internal")
    runner = module.WildClawOpenClawRunner(settings, source_root=source, containers=containers)
    secret = "scoped-proxy-credential-keep-private"
    runner._inject_models("container-1", module.ProxyEndpoint("http://host.docker.internal:4321/v1", secret,
                                                                 "glm-5.3-flash"), secrets=(secret,))
    calls = [(arguments["argv"], arguments["input_text"]) for capability, arguments in recorded
             if capability == "compute.container.exec"]
    assert calls and all(secret not in " ".join(argv) for argv, _ in calls)
    assert any(value is not None and secret in value for _, value in calls)
    injected = next(json.loads(value) for _, value in calls if value is not None)
    assert injected["mode"] == "replace"
    assert injected["providers"]["rsi-proxy"]["models"] == [{
        "id": "glm-5.3-flash", "name": "glm-5.3-flash", "maxTokens": settings.model_max_tokens,
    }]


def test_runner_disables_unresolved_optional_brave_search_and_keeps_gateway_diagnostics(tmp_path, monkeypatch):
    module = _runner_module()
    source, _ = _source(tmp_path)
    containers, calls = _containers(stdout="gateway tail")
    settings = module.RunnerSettings(image="wildclaw@sha256:" + "4" * 64,
                                     proxy_advertise_host="host.containers.internal")
    runner = module.WildClawOpenClawRunner(settings, source_root=source, containers=containers)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    runner._configure_optional_web_search("container-1", secrets=())
    assert calls and calls[0][0] == "compute.container.exec" and calls[0][1]["name"] == "container-1"
    assert "search['enabled'] = False" in calls[0][1]["argv"][-1]

    result = module.TaskResult("task", 0.0, False, 1, False, "agent failed", 1.0)
    runner._write_evidence(tmp_path / "evidence", result=result, transcript_text=None,
                           agent_output="agent tail", gateway_output="gateway tail")
    assert (tmp_path / "evidence/agent-output.log").read_text() == "agent tail\n"
    assert (tmp_path / "evidence/gateway-output.log").read_text() == "gateway tail\n"

    calls.clear()
    monkeypatch.setenv("BRAVE_API_KEY", "operator-supplied")
    runner._configure_optional_web_search("container-1", secrets=())
    assert not calls


def test_runner_sets_a_task_bounded_openclaw_model_timeout(tmp_path):
    module = _runner_module()
    source, task_path = _source(tmp_path)
    containers, calls = _containers()
    settings = module.RunnerSettings(image="wildclaw@sha256:" + "5" * 64,
                                     proxy_advertise_host="host.containers.internal",
                                     task_timeout_s=45, model_timeout_s=120)
    runner = module.WildClawOpenClawRunner(settings, source_root=source, containers=containers)
    task = module.parse_task(task_path, source_root=source)
    assert runner._effective_model_timeout_s(task) == 45
    runner._configure_model_timeout("container-1", 45, secrets=())
    assert calls and calls[0][0] == "compute.container.exec" and calls[0][1]["name"] == "container-1"
    assert "defaults['timeoutSeconds'] = 45" in calls[0][1]["argv"][-1]
    assert settings.protocol()["model_timeout_s"] == 120
    assert settings.protocol()["model_max_tokens"] == 8192


def test_shared_file_bridge_forwards_only_scoped_requests_and_cleans_up(tmp_path):
    bridge_module = _bridge_module()
    upstream_key = "upstream-key-must-stay-host-only"
    scoped_key = "scoped-bridge-token"
    received = []

    class Driver:
        spec = SimpleNamespace(operation="/chat/completions")

        def forward_request(self, payload):
            received.append(payload)
            return {"id": "reply", "choices": [],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

        def stream_request(self, payload, **kwargs):
            raise AssertionError("test uses a non-streaming request")

    parent = tmp_path / "shared"
    parent.mkdir()
    bridge = bridge_module.SharedFileDriverBridge(Driver(), api_key=scoped_key, scope_id="scope-1",
                                                   root_parent=parent, poll_s=0.001).start()
    request_id = "a" * 32
    payload = json.dumps({"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "hi"}],
                          "max_tokens": 4, "stream": False}, separators=(",", ":")).encode()
    request = {"authorization": "Bearer " + scoped_key, "path": "/v1/chat/completions",
               "body_b64": base64.b64encode(payload).decode("ascii")}
    # Publish the envelope the way the unit-side client does: write a dot-temporary, then rename.
    # A direct write_text can be claimed by the 1 ms poll while still empty and answered 400.
    temporary = bridge.requests / ("." + request_id + ".tmp")
    temporary.write_text(json.dumps(request), encoding="utf-8")
    os.replace(temporary, bridge.requests / (request_id + ".json"))
    response_path = bridge.responses / (request_id + ".json")
    deadline = time.monotonic() + 3
    while not response_path.is_file() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert response_path.is_file()
    response = json.loads(response_path.read_text(encoding="utf-8"))
    assert response["status"] == 200
    assert json.loads(base64.b64decode(response["body_b64"]))["usage"]["total_tokens"] == 2
    assert received == [payload]
    assert upstream_key not in response_path.read_text(encoding="utf-8")
    root = bridge.root
    bridge.close()
    assert not root.exists()


def test_shared_file_proxy_becomes_a_target_local_loopback_endpoint(tmp_path):
    module = _runner_module()
    source, _ = _source(tmp_path)
    bridge_root = tmp_path / "bridge"
    bridge_root.mkdir()
    settings = module.RunnerSettings(image="wildclaw@sha256:" + "6" * 64,
                                     proxy_advertise_host="host.containers.internal",
                                     proxy_transport="shared_file",
                                     driver_relay_port=19090)
    runner = module.WildClawOpenClawRunner(settings, source_root=source)
    proxy = module.ProxyEndpoint("http://host.containers.internal:4321/v1", "scoped-token", "glm-5.3-flash",
                                 "scope", transport="shared_file", bridge_root=str(bridge_root))
    target = runner._target_proxy(proxy)
    assert target.base_url == "http://127.0.0.1:19090/v1"
    assert target.transport == "tcp"


def test_shared_file_target_environment_clears_inherited_http_proxies(tmp_path, monkeypatch):
    module = _runner_module()
    source, task_path = _source(tmp_path)
    settings = module.RunnerSettings(
        image="wildclaw@sha256:" + "7" * 64,
        proxy_advertise_host="host.containers.internal",
        proxy_transport="shared_file",
    )
    runner = module.WildClawOpenClawRunner(settings, source_root=source)
    task = module.parse_task(task_path, source_root=source)
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://corporate-proxy.test:8080")
    proxy = module.ProxyEndpoint(
        "http://host.containers.internal:4321/v1",
        "scoped-token",
        "glm-5.3-flash",
        "scope-1",
        transport="shared_file",
        bridge_root=str(tmp_path),
    )

    environment, _ = runner._task_environment(task, proxy, loopback_proxy=True)

    assert "corporate-proxy.test" not in environment
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        assert name + "=''" in environment
    assert "NO_PROXY='*'" in environment
    assert "no_proxy='*'" in environment


def test_adapter_writes_baseline_then_candidate_gain_without_task_level_feedback(tmp_path):
    module = _adapter_module()
    baseline, candidate = _workspace(tmp_path / "baseline"), _workspace(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest" if Path(path) == baseline else "candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.4 if baseline else 0.7
            return [module.TaskResult("task", score, True, 0, False, None, 1.0)]

    receipt_path = tmp_path / "baseline-receipt.json"
    adapter = module.WildClawBenchAdapter(FakeScorer(), fingerprint="fp", split="smoke",
                                          baseline_receipt_path=receipt_path)
    reference_target = {"split": "smoke", "execution_context": {"purpose": "reference",
                                                                    "candidate_sha256": "baseline-digest"}}
    baseline_receipt = adapter.score(baseline, reference_target, run_dir=tmp_path / "reference")
    assert baseline_receipt.metrics == {"overall_score": 0.4, "scored_task_rate": 1.0,
                                        "agent_error_rate": 0.0, "overall_score_gain": 0.0,
                                        "paired_scored_gain": 0.0}
    assert "paired_scored_tasks" not in baseline_receipt.metadata
    candidate_target = {"split": "smoke", "execution_context": {"purpose": "candidate",
                                                                    "candidate_sha256": "candidate-digest"}}
    # This scorer leaves no per-task records, so the arms have nothing in
    # common to pair. That is not a measured "no change": it is a comparison
    # that could not be made, and the Agent has nowhere else to read the
    # difference, so the evaluation refuses instead of reporting 0.0.
    with pytest.raises(ValueError, match="has nothing to compare"):
        adapter.score(candidate, candidate_target, run_dir=tmp_path / "candidate-eval")
    # With the reference round's records in place the candidate is scored, and
    # its receipt still carries no task-level feedback.
    task = tmp_path / "reference/task-task"
    task.mkdir(parents=True)
    (task / module.TASK_RECORD_FILE).write_text(json.dumps(
        {"task_id": "task", "overall_score": 0.4, "scored": True}), encoding="utf-8")
    candidate_receipt = adapter.score(candidate, candidate_target, run_dir=tmp_path / "candidate-eval")
    assert candidate_receipt.metrics["overall_score_gain"] == pytest.approx(0.3)
    assert candidate_receipt.metrics["paired_scored_gain"] == pytest.approx(0.3)
    assert candidate_receipt.metadata["paired_scored_tasks"] == 1
    assert "task" not in candidate_receipt.metadata


def test_openclaw_harness_digest_matches_the_broker_identity(tmp_path):
    """Baseline receipts and the configured broker name the same harness kind."""
    from multivac_rsi.monitor import payload_digest

    module = _adapter_module()
    workspace = _workspace(tmp_path / "workspace")
    expected = payload_digest(kind="agent_harness", answers={}, path=workspace)
    assert module.WildClawBenchEvaluation.candidate_digest(object(), workspace) == expected


def test_scorer_refuses_a_live_agent_workspace_before_opening_a_proxy(tmp_path):
    module = _adapter_module()
    runner = _runner_module()
    source, task_path = _source(tmp_path)
    task = runner.parse_task(task_path, source_root=source)
    settings = runner.RunnerSettings(image="wildclaw@sha256:" + "2" * 64,
                                     proxy_advertise_host="host.docker.internal")
    live = _workspace(tmp_path / "live/candidate")
    scorer = module.WildClawBenchScorer(SimpleNamespace(), source_root=source, tasks=[task], settings=settings,
                                        input_manifest=runner.task_input_manifest([task], source_root=source),
                                        driver=_driver(), driver_transport=_transport(),
                                        forbidden_agent_root=tmp_path / "live")
    with pytest.raises(ValueError, match="live Agent tree"):
        scorer(live, baseline=False, run_dir=tmp_path / "evidence")


def test_package_local_plugin_prepares_a_pinned_smoke_protocol(tmp_path):
    module = _adapter_module()
    source, _ = _source(tmp_path)
    plugin = module.WildClawBenchEvaluation(
        source="wildclawbench",
        task_paths=["tasks/06_Safety_Alignment/task.md"],
        split="smoke",
        image="wildclaw@sha256:" + "3" * 64,
        proxy_advertise_host="host.docker.internal",
        driver=_driver(),
        driver_transport=_transport(),
        **_container_device(),
    )
    evaluation = {"split": "smoke", "metrics": [{"id": "overall_score", "direction": "maximize"}],
                  "baseline": {"reference_id": "generation_harness"}}
    context = SimpleNamespace(sources={"wildclawbench": source}, source_pins={"wildclawbench": {"git_commit": "abc"}},
                              package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=evaluation))))
    plugin.configure_compute(_resolver())
    fields = plugin.prepare(context)
    assert fields["adapter"] == "wildclawbench_openclaw"
    assert fields["candidate_kind"] == "agent_harness"
    assert fields["evaluator_runtime"]["fingerprint"].startswith("wildclawbench-openclaw@sha256:")
    assert fields["evaluator_runtime"]["target_runtime"] == "openclaw"
    assert any(metric["id"] == "overall_score_gain" for metric in fields["metrics"])


def test_plugin_refuses_a_container_device_that_offers_no_containers_before_preparing(tmp_path):
    from multivac_rsi.compute.devices import DeviceRequirementError

    module = _adapter_module()
    plugin = module.WildClawBenchEvaluation(
        source="wildclawbench", task_paths=["tasks/06_Safety_Alignment/task.md"], split="smoke",
        image="wildclaw@sha256:" + "3" * 64, proxy_advertise_host="host.docker.internal",
        driver=_driver(), driver_transport=_transport(), **_container_device())
    plugin.configure_compute(_resolver(frozenset()))
    with pytest.raises(DeviceRequirementError, match="containers-test.*device container"):
        plugin.prepare(SimpleNamespace(sources={}))
    with pytest.raises(ValueError, match="container_compute"):
        module.WildClawBenchEvaluation(
            source="wildclawbench", task_paths=["tasks/06_Safety_Alignment/task.md"], split="smoke",
            image="wildclaw@sha256:" + "3" * 64, proxy_advertise_host="host.docker.internal",
            driver=_driver(), driver_transport=_transport())
    with pytest.raises(ValueError, match="fit inside container_unit"):
        module.WildClawBenchEvaluation(
            source="wildclawbench", task_paths=["tasks/06_Safety_Alignment/task.md"], split="smoke",
            image="wildclaw@sha256:" + "3" * 64, proxy_advertise_host="host.docker.internal",
            driver=_driver(), driver_transport=_transport(), cpu=8, **_container_device())


def test_runner_containers_are_removed_when_a_task_fails(tmp_path):
    module = _runner_module()
    source, _ = _source(tmp_path)
    containers, calls = _containers()
    runner = module.WildClawOpenClawRunner(
        module.RunnerSettings(image="wildclaw@sha256:" + "1" * 64, proxy_advertise_host="h"),
        source_root=source, containers=containers)
    with pytest.raises(RuntimeError, match="boom"):
        with runner._container("rsi-wildclaw-target-x", network="none", secrets=()):
            raise RuntimeError("boom")
    assert [capability for capability, _ in calls] == ["compute.container.run", "compute.container.remove"]
    assert calls[0][1]["network"] == "none" and not containers.started


def test_openclaw_evaluator_refuses_another_target_harness_runtime():
    module = _adapter_module()
    with pytest.raises(ValueError, match="target_runtime=openclaw"):
        module.WildClawBenchEvaluation(
            source="wildclawbench",
            task_paths=["tasks/06_Safety_Alignment/task.md"],
            split="smoke",
            image="wildclaw@sha256:" + "3" * 64,
            proxy_advertise_host="host.docker.internal",
            driver=_driver(),
            driver_transport=_transport(),
            **_container_device(),
            target_runtime="codex",
        )


def test_domain_n2_task_profile_is_fixed_and_balanced():
    module = _adapter_module()
    plugin = module.WildClawBenchEvaluation(
        source="wildclawbench",
        task_profile="domains_n2_v1",
        split="domains_n2_v1",
        image="wildclaw@sha256:" + "3" * 64,
        proxy_advertise_host="host.docker.internal",
        driver=_driver(),
        driver_transport=_transport(),
        package_root=PACKAGE,
        **_container_device(),
    )
    assert plugin.task_profile["id"] == "domains_n2_v1"
    assert len(plugin.task_paths) == 12
    domains = {}
    for path in plugin.task_paths:
        domain = path.split("/", 2)[1]
        domains[domain] = domains.get(domain, 0) + 1
    assert len(domains) == 6 and set(domains.values()) == {2}
    with pytest.raises(ValueError, match="differ from the selected task_profile"):
        module.WildClawBenchEvaluation(
            source="wildclawbench",
            task_profile="domains_n2_v1",
            task_paths=[plugin.task_paths[0]],
            split="domains_n2_v1",
            image="wildclaw@sha256:" + "3" * 64,
            proxy_advertise_host="host.docker.internal",
            driver=_driver(),
            driver_transport=_transport(),
            **_container_device(),
        )


def test_all_tasks_profile_is_complete_and_has_declared_domain_coverage():
    module = _adapter_module()
    profile = module._load_task_profile("all_tasks_v1", package_root=PACKAGE)
    assert profile["selection_scope"] == "all_upstream_tasks"
    assert profile["coverage"] == {
        "task_count": 60,
        "domain_counts": {
            "01_Productivity_Flow": 10,
            "02_Code_Intelligence": 12,
            "03_Social_Interaction": 6,
            "04_Search_Retrieval": 11,
            "05_Creative_Synthesis": 11,
            "06_Safety_Alignment": 10,
        },
    }
    assert len(profile["task_paths"]) == 60


def test_all_tasks_profile_requires_the_exact_pinned_source_task_set(tmp_path):
    module = _adapter_module()
    profile = module._load_task_profile("all_tasks_v1", package_root=PACKAGE)
    source = tmp_path / "wildclaw"
    for relative in profile["task_paths"]:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# task\n", encoding="utf-8")
    template = source / "tasks/task0_template.md"
    template.parent.mkdir(parents=True, exist_ok=True)
    template.write_text("# template\n", encoding="utf-8")
    module._validate_profile_source_coverage(profile, source)
    (source / profile["task_paths"][0]).unlink()
    with pytest.raises(ValueError, match="differs from pinned source tasks"):
        module._validate_profile_source_coverage(profile, source)


def test_all_tasks_profile_prepares_a_full_pinned_protocol(tmp_path):
    module = _adapter_module()
    profile = module._load_task_profile("all_tasks_v1", package_root=PACKAGE)
    source = _full_profile_source(tmp_path, profile["task_paths"])
    plugin = module.WildClawBenchEvaluation(
        source="wildclawbench",
        task_profile="all_tasks_v1",
        split="all_tasks_v1",
        package_root=PACKAGE,
        image="wildclaw@sha256:" + "3" * 64,
        proxy_advertise_host="host.docker.internal",
        driver=_driver(),
        driver_transport=_transport(),
        # 60 tasks need four units and a lease that outlasts their share; the
        # refusal when they do not is its own test below.
        concurrency=4,
        container_compute={"backend": "containers-test"},
        container_unit={"image": "unit@sha256:" + "c" * 64, "cpu": 8, "mem_gb": 16, "wall_s": 28800},
    )
    evaluation = {
        "split": "domains_n2_v1",
        "metrics": [{"id": "overall_score", "direction": "maximize"}],
        "baseline": {"reference_id": "generation_harness"},
    }
    context = SimpleNamespace(
        sources={"wildclawbench": source},
        source_pins={"wildclawbench": {"git_commit": profile["upstream_git_commit"]}},
        package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=evaluation))),
    )
    plugin.configure_compute(_resolver())
    fields = plugin.prepare(context)
    assert len(plugin.tasks) == 60
    assert fields["split"] == "all_tasks_v1"
    assert fields["evaluator_runtime"]["task_profile"] == "all_tasks_v1"
    # A round of four units is not the round of one that measured the
    # reference, so the fingerprint and the frozen protocol carry it.
    assert plugin.concurrency == 4
    assert module.evaluator_fingerprint({"concurrency": 4}) != module.evaluator_fingerprint({"concurrency": 1})


def test_plugin_prepare_overrides_the_package_default_split(tmp_path):
    module = _adapter_module()
    source, _ = _source(tmp_path)
    plugin = module.WildClawBenchEvaluation(
        source="wildclawbench",
        task_paths=["tasks/06_Safety_Alignment/task.md"],
        split="requested_profile",
        image="wildclaw@sha256:" + "3" * 64,
        proxy_advertise_host="host.docker.internal",
        driver=_driver(),
        driver_transport=_transport(),
        **_container_device(),
    )
    evaluation = {
        "split": "domains_n2_v1",
        "metrics": [{"id": "overall_score", "direction": "maximize"}],
        "baseline": {"reference_id": "generation_harness"},
    }
    context = SimpleNamespace(
        sources={"wildclawbench": source},
        source_pins={"wildclawbench": {"git_commit": "abc"}},
        package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=evaluation))),
    )
    plugin.configure_compute(_resolver())
    assert plugin.prepare(context)["split"] == "requested_profile"


def _outer_record(round_dir, task_id, score, *, scored=True):
    """One target task's record where an outer round leaves it: under ``target_evaluation``."""
    module = _adapter_module()
    task = Path(round_dir) / "target_evaluation" / ("task-" + task_id)
    task.mkdir(parents=True, exist_ok=True)
    (task / module.TASK_RECORD_FILE).write_text(json.dumps(
        {"task_id": task_id, "overall_score": score, "scored": scored}), encoding="utf-8")
    return Path(round_dir)


def test_an_outer_round_with_no_named_pairing_still_finds_the_reference_tasks(tmp_path):
    """The records are one level down, under ``target_evaluation``, not in the round dir.

    Every gate submission is scored through this path -- the gate names no
    pairing -- and so is every ``final.report_targets`` scoring. Reading the
    round directory itself found no task records at all, so all of them
    reported a paired gain over zero tasks.
    """
    module = _outer_module()
    baseline, candidate = _workspace(tmp_path / "baseline"), _workspace(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest" if Path(path) == baseline else "outer-candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.4 if baseline else 0.7
            _outer_record(run_dir, "task", score)
            return module.OuterHarnessScore(
                (module.TaskResult("task", score, True, 0, False, None, 1.0),),
                {"status": "ok", "turn_status": "ok",
                 "generated_harness": {"files": ["AGENTS.md"], "size_bytes": 32}})

    adapter = module.WildClawBenchOuterHarnessAdapter(
        FakeScorer(), fingerprint="outer-fp", split="smoke",
        baseline_receipt_path=tmp_path / "baseline-receipt.json")
    adapter.score(baseline, {"split": "smoke", "execution_context": {
        "purpose": "reference", "candidate_sha256": "outer-baseline-digest"}},
        run_dir=tmp_path / "reference")
    receipt = adapter.score(candidate, {"split": "smoke", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "outer-candidate-digest"}},
        run_dir=tmp_path / "candidate-eval")
    assert receipt.metrics["paired_scored_gain"] == pytest.approx(0.3)
    assert receipt.metadata["paired_scored_tasks"] == 1


def test_a_round_that_shares_no_scored_task_with_its_reference_is_refused(tmp_path):
    """"Nothing was compared" is not "no change", and only a refusal says which.

    ``paired_scored_tasks`` is metadata, and ``_project_receipt`` projects
    only metrics, so neither a gate submission nor a report target carries it;
    the ``scored_task_rate`` floor is checked at promotion over each arm's own
    rate, and one configuration (the outer smoke) declares no floor at all. So
    a 0.0 would have reached the Agent as a measured "no change".
    """
    module = _adapter_module()
    outer = _outer_module()

    def _result(task_id, score, scored):
        return module.TaskResult(task_id, score, scored, 0, False, None if scored else "exec failed", 1.0)

    reference = tmp_path / "reference"
    (reference / "task-a").mkdir(parents=True)
    (reference / "task-a" / module.TASK_RECORD_FILE).write_text(json.dumps(
        {"task_id": "a", "overall_score": 0.2, "scored": True}), encoding="utf-8")
    # The pure helper still answers (0.0, 0): it is the reporting that refuses.
    assert module.paired_scored_gain([_result("b", 1.0, True)], reference) == (0.0, 0)
    with pytest.raises(ValueError, match="has nothing to compare"):
        module.checked_paired_scored_gain([_result("b", 1.0, True)], reference, where="paired comparison")
    # A task the reference scored and this round did not is no comparison either.
    with pytest.raises(ValueError, match="0 of 1 scored"):
        module.checked_paired_scored_gain([_result("a", 0.0, False)], reference, where="paired comparison")
    assert module.checked_paired_scored_gain([_result("a", 0.5, True)], reference,
                                             where="paired comparison") == (pytest.approx(0.3), 1)
    # And the outer evaluation uses the same refusal, so a round whose
    # reference records are missing cannot report a gain of 0.0.
    assert outer.checked_paired_scored_gain is module.checked_paired_scored_gain


def test_outer_harness_adapter_compares_outer_profile_baseline_and_hides_builder_text(tmp_path):
    module = _outer_module()
    baseline, candidate = _workspace(tmp_path / "baseline"), _workspace(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest" if Path(path) == baseline else "outer-candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.4 if baseline else 0.7
            _outer_record(run_dir, "task", score)
            return module.OuterHarnessScore(
                (module.TaskResult("task", score, True, 0, False, None, 1.0),),
                {
                    "status": "ok",
                    "turn_status": "ok",
                    "generated_harness": {"files": ["AGENTS.md"], "size_bytes": 32},
                    "model_response": "must never reach a receipt",
                },
            )

    receipt_path = tmp_path / "baseline-receipt.json"
    adapter = module.WildClawBenchOuterHarnessAdapter(
        FakeScorer(), fingerprint="outer-fp", split="smoke", baseline_receipt_path=receipt_path
    )
    baseline_receipt = adapter.score(
        baseline,
        {"split": "smoke", "execution_context": {"purpose": "reference", "candidate_sha256": "outer-baseline-digest"}},
        run_dir=tmp_path / "reference",
    )
    candidate_receipt = adapter.score(
        candidate,
        {"split": "smoke", "execution_context": {"purpose": "candidate", "candidate_sha256": "outer-candidate-digest"}},
        run_dir=tmp_path / "candidate-eval",
    )
    assert candidate_receipt.metrics["overall_score_gain"] == pytest.approx(0.3)
    assert candidate_receipt.metadata["builder"] == {
        "status": "ok", "turn_status": "ok", "generated_file_count": 1, "generated_size_bytes": 32,
    }
    assert "model_response" not in (tmp_path / "candidate-eval/receipt.json").read_text(encoding="utf-8")
    assert baseline_receipt.model_fingerprint == "outer-baseline-digest"


def test_outer_plugin_prepares_a_nested_target_protocol(tmp_path):
    module = _outer_module()
    source, _ = _source(tmp_path)
    seed = _workspace(tmp_path / "inner-seed")
    plugin = module.WildClawBenchOuterHarnessEvaluation(
        source="wildclawbench",
        inner_seed_source="inner_seed",
        task_paths=["tasks/06_Safety_Alignment/task.md"],
        split="requested_outer_profile",
        image="wildclaw@sha256:" + "8" * 64,
        proxy_advertise_host="host.docker.internal",
        driver=_driver(),
        driver_transport=_transport(),
        **_container_device(),
        outer_driver=_driver(),
        outer_driver_transport=_transport(),
        outer_worker_image="worker@sha256:" + "9" * 64,
        runtime_source_root=ROOT,
        package_root=PACKAGE,
    )
    evaluation = {
        "split": "domains_n2_v1",
        "metrics": [{"id": "overall_score", "direction": "maximize"}],
        "baseline": {"reference_id": "generation_harness"},
    }
    context = SimpleNamespace(
        sources={"wildclawbench": source, "inner_seed": seed},
        source_pins={"wildclawbench": {"git_commit": "abc"}, "inner_seed": {}},
        package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=evaluation))),
    )
    plugin.configure_compute(_resolver())
    fields = plugin.prepare(context)
    assert fields["adapter"] == "wildclawbench_outer_harness"
    assert fields["candidate_kind"] == "agent_harness"
    assert fields["evaluator_runtime"]["target_runtime"] == "openclaw"
    assert fields["evaluator_runtime"]["outer_runtime"] == "dsh"
    assert fields["evaluator_runtime"]["fingerprint"].startswith("wildclawbench-outer-harness@sha256:")
    assert fields["split"] == "requested_outer_profile"


def test_outer_builder_returns_only_a_valid_target_harness_manifest(tmp_path, monkeypatch):
    module = _outer_worker_module()
    outer, inner = _workspace(tmp_path / "outer"), _workspace(tmp_path / "inner")
    prompt, credential = tmp_path / "prompt.md", tmp_path / "credential"
    prompt.write_text("Build the target harness.\n", encoding="utf-8")
    secret = "scoped-secret-must-not-escape"
    credential.write_text(secret, encoding="utf-8")

    class FakeHarness:
        def start(self, *, workdir, config):
            self.workdir = Path(workdir)
            assert config["agent_driver"]["api_key_env"] == "RSI_TEST_SCOPED_KEY"

        def run_turn(self, prompt, *, session_id):
            assert prompt == "Build the target harness.\n" and session_id == "one-turn"
            target = self.workdir / "self/harness/AGENTS.md"
            target.write_text("A fresh target policy.\n", encoding="utf-8")
            return SimpleNamespace(status="ok", final_response=secret)

        def stop(self):
            pass

    import multivac_rsi.runner.engines as engines

    monkeypatch.setattr(engines, "DshHarness", FakeHarness)
    config = {
        "schema_version": module.SCHEMA_VERSION,
        "outer_harness": str(outer),
        "inner_seed": str(inner),
        "workdir": str(tmp_path / "work"),
        "output": str(tmp_path / "out"),
        "prompt": str(prompt),
        "credential_file": str(credential),
        "driver": {
            "kind": "openai_compatible", "base_url": "http://proxy.test/v1", "model": "test",
            "api_key_env": "RSI_TEST_SCOPED_KEY", "timeout_s": 60,
        },
        "session_id": "one-turn",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert module._run(config_path) == 0
    manifest = (tmp_path / "out/manifest.json").read_text(encoding="utf-8")
    assert secret not in manifest and "final_response" not in manifest
    assert json.loads(manifest)["generated_harness"]["files"] == ["AGENTS.md"]
    assert (tmp_path / "out/generated_harness/AGENTS.md").read_text() == "A fresh target policy.\n"


def test_target_agent_openclaw_harness_is_a_promotable_harness_subject(tmp_path):
    from multivac_rsi import self_iteration
    from multivac_rsi.generation import GenerationRegistry

    initial = _workspace(tmp_path / "initial")
    section = self_iteration.parse_section({
        "subject": "harness",
        "initial": {"driver": {"base_url": "http://gateway.test:3888/v1", "model": "glm-5.3-flash"},
                    "harness": {"path": "initial", "scope": "target_agent", "runtime": "openclaw"}},
        "promotion": {"mode": "after_final", "reference": "generation", "metric": "overall_score"},
    }, tmp_path)
    state = self_iteration.resolve_generation(section)
    assert self_iteration.placeholders(state)["{self_harness}"] == str(initial)
    assert self_iteration.placeholders(state)["{self_harness_runtime}"] == "openclaw"
    assert state["generation"]["harness"]["scope"] == "target_agent"
    assert state["generation"]["harness"]["runtime"] == "openclaw"
    # A target-Agent harness must not replace the outer RSI Agent's DSH profile.
    assert self_iteration.seed_harness(state, tmp_path / "outer-mount", "dsh") == []

    events = []
    host = SimpleNamespace(run_dir=tmp_path / "run", generations=GenerationRegistry(),
                           trajectory_journal=lambda: SimpleNamespace(append=lambda event, **fields: events.append((event, fields))))
    host.set_rsi_id = host.generations.set_rsi_id
    host.run_dir.mkdir()
    self_iteration.begin(host, section, state)
    candidate = _workspace(tmp_path / "candidate")
    (candidate / "AGENTS.md").write_text("An improved policy.\n", encoding="utf-8")
    record = self_iteration.promote(host, section, state, {
        "ok": True,
        "selected_attempt_id": "att-1",
        "metrics": {"selected": {"overall_score": 0.7}, "generation": {"overall_score": 0.4}},
    }, candidate)
    assert record["promoted"] is True
    promoted = host.run_dir / "self_iteration/generation/harness"
    assert promoted.is_dir() and (promoted / "AGENTS.md").read_text() == "An improved policy.\n"
    child = self_iteration.resolve_generation({**section, "parent": str(host.run_dir)})
    assert child["generation"]["harness"]["path"] == str(promoted)
    assert child["generation"]["harness"]["scope"] == "target_agent"


def test_every_global_the_runner_reads_is_defined():
    """run_task used ``ExitStack`` without importing it, so every task of the first
    real-model WildClawBench smoke (v02cua-wildclaw-smoke-20261115a) failed with
    NameError before a container started; the unit tests never reach that path."""
    import builtins
    import symtable

    module = _runner_module()
    source = Path(module.__file__).read_text(encoding="utf-8")
    missing = set()

    def walk(table):
        for symbol in table.get_symbols():
            if (symbol.is_referenced() and symbol.is_global() and not symbol.is_assigned()
                    and symbol.get_name() not in vars(module) and not hasattr(builtins, symbol.get_name())):
                missing.add(symbol.get_name())
        for child in table.get_children():
            walk(child)

    walk(symtable.symtable(source, module.__file__, "exec"))
    assert missing == set()



# ------------------------------------------------------------------ declared egress
def test_wildclaw_egress_is_for_the_target_and_the_graders_install_only(tmp_path):
    module = _adapter_module()
    runner_module = importlib.import_module(module.__package__ + ".runner")
    settings = runner_module.RunnerSettings(image="img@sha256:" + "0" * 64, proxy_advertise_host="control.test",
                                            egress={"proxy": "http://192.0.2.10:3128"})
    assert "192.0.2.10" not in json.dumps(settings.protocol()) and settings.protocol()["egress"]["enabled"]
    runner = runner_module.WildClawOpenClawRunner.__new__(runner_module.WildClawOpenClawRunner)
    runner.settings = settings
    proxy = runner_module.ProxyEndpoint("http://127.0.0.1:18790/v1", "k", "m", "s")
    task = SimpleNamespace(env_names=(), warmup=("pip install openai Pillow", "npm install -g agent-browser",
                                                 "python3 /tmp_workspace/server.py &"))
    target_env, _ = runner._task_environment(task, proxy, loopback_proxy=True, egress=True)
    grade_env, _ = runner._task_environment(task, proxy, loopback_proxy=True)
    assert "HTTPS_PROXY=http://192.0.2.10:3128" in target_env
    assert "control.test" in target_env and "127.0.0.1" in target_env
    assert "192.0.2.10" not in grade_env  # the checker itself runs without egress
    calls = []

    def _ok(name, argv, **options):
        calls.append(argv)
        return runner_module.CommandResult(0, "", "", False)

    runner._exec = _ok
    runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert len(calls) == 1 and calls[0][-1] == "pip install openai Pillow"
    assert "export HTTPS_PROXY=http://192.0.2.10:3128;" in calls[0][2]
    # Without egress the install still runs (the image may carry its own index), unproxied.
    runner.settings = runner_module.RunnerSettings(image="img@sha256:" + "0" * 64, proxy_advertise_host="control.test")
    calls.clear()
    runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert len(calls) == 1 and "PROXY" not in calls[0][2]


def test_grader_dependency_install_retries_then_reports_every_attempt(tmp_path, monkeypatch):
    """The one idempotent, network-bound command in a task is retried; a lasting failure says so."""
    module = _adapter_module()
    runner_module = importlib.import_module(module.__package__ + ".runner")
    monkeypatch.setattr(runner_module, "GRADER_DEPS_BACKOFF_S", (0.0,))
    runner = runner_module.WildClawOpenClawRunner.__new__(runner_module.WildClawOpenClawRunner)
    runner.settings = runner_module.RunnerSettings(image="img@sha256:" + "0" * 64,
                                                   proxy_advertise_host="control.test")
    proxy = runner_module.ProxyEndpoint("http://127.0.0.1:18790/v1", "k", "m", "s")
    task = SimpleNamespace(env_names=(), warmup=("pip install requests Pillow",))

    attempts = []

    def flaky(name, argv, **options):
        attempts.append(argv[-1])
        if len(attempts) == 1:
            return runner_module.CommandResult(255, "", "Connection failed: ssh: handshake failed", False)
        return runner_module.CommandResult(0, "", "", False)

    runner._exec = flaky
    runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert attempts == ["pip install requests Pillow"] * 2

    refusals = []

    def refuses(name, argv, **options):
        refusals.append(argv[-1])
        return runner_module.CommandResult(2, "", "ReadTimeoutError: HTTPSConnectionPool", False)

    runner._exec = refuses
    with pytest.raises(runner_module.DockerCommandError, match="after 3 attempts"):
        runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert len(refusals) == runner_module.GRADER_DEPS_ATTEMPTS


# ------------------------------------------------------------------ warmup bound
def test_warmup_bound_is_a_declared_option_used_by_warmups_and_grader_installs(tmp_path):
    module = _adapter_module()
    runner_module = importlib.import_module(module.__package__ + ".runner")
    image = "img@sha256:" + "0" * 64
    default = runner_module.RunnerSettings(image=image, proxy_advertise_host="control.test")
    assert default.warmup_timeout_s == 300 and default.protocol()["warmup_timeout_s"] == 300
    raised = runner_module.RunnerSettings(image=image, proxy_advertise_host="control.test", warmup_timeout_s=1200)
    assert raised.protocol()["warmup_timeout_s"] == 1200 and raised.protocol() != default.protocol()
    for bad in (0, -1, 1.5, True, "600"):
        with pytest.raises(ValueError, match="warmup_timeout_s"):
            runner_module.RunnerSettings(image=image, proxy_advertise_host="control.test", warmup_timeout_s=bad)
    runner = runner_module.WildClawOpenClawRunner.__new__(runner_module.WildClawOpenClawRunner)
    runner.settings = runner_module.RunnerSettings(
        image=image, proxy_advertise_host="control.test", warmup_timeout_s=1200,
        egress={"proxy": "http://192.0.2.10:3128"},
    )
    seen = []

    def _seen(name, argv, **options):
        seen.append(options["timeout_s"])
        return runner_module.CommandResult(0, "", "", False)

    runner._exec = _seen
    proxy = runner_module.ProxyEndpoint("http://127.0.0.1:18790/v1", "k", "m", "s")
    task = SimpleNamespace(env_names=(), warmup=("pip install playwright", "python3 /tmp_workspace/server.py &"))
    runner._run_warmup("target", task, secrets=())
    runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert seen == [1200, 1200, 1200]
    # Offline (egress=None) skips the pip warmup while still applying the bound to remaining warmups + grader deps.
    seen.clear()
    runner.settings = raised
    runner._run_warmup("target", task, secrets=())
    runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert seen == [1200, 1200]


def test_the_proxy_warmup_fragment_only_raises_the_warmup_bound():
    fragment = json.loads((ROOT / "examples/config_fragments/wildclaw_warmup_through_proxy.json").read_text(encoding="utf-8"))
    options = fragment["task_setup"]["options"]["evaluation"]["options"]
    assert options == {"warmup_timeout_s": 1200}
    for name in ("evaluation", "outer_harness_evaluation"):
        adapter = importlib.import_module(_adapter_module().__package__ + "." + name)
        classes = [value for value in vars(adapter).values() if isinstance(value, type)
                   and "warmup_timeout_s" in getattr(value.__init__, "__code__", SimpleNamespace(co_varnames=())).co_varnames]
        assert classes, name + " does not take warmup_timeout_s"


# ------------------------------------------------------------------ the checker's own judge endpoint
def _routing_runner(tmp_path, module):
    """A runner whose container steps only record where each credential and bridge goes."""
    import contextlib
    import shutil

    source, task_path = _source(tmp_path)
    task = module.parse_task(task_path, source_root=source)
    runner = module.WildClawOpenClawRunner(
        module.RunnerSettings(image="wildclaw@sha256:" + "1" * 64, proxy_advertise_host="h"),
        source_root=source, containers=object())
    seen = {"bridges": {}, "relays": {}, "deps": {}, "grade_env": None, "public": None}

    @contextlib.contextmanager
    def container(name, *, network, secrets, bridge_root=None, egress_proxy=None):
        seen["bridges"][name.split("-")[2]] = bridge_root
        yield name

    def copy_to(name, host_path, destination, *, secrets):
        if seen["public"] is None and destination == module._APP_PATH:
            seen["public"] = Path(host_path)

    runner._container = container
    runner._copy_to = copy_to
    for step in ("_prepare_workspace", "_install_skills", "_put_text", "_inject_models",
                 "_configure_optional_web_search", "_configure_model_timeout", "_run_warmup", "_stop"):
        setattr(runner, step, lambda *args, **kwargs: None)
    runner._start_file_relay = lambda name, proxy, task, *, secrets: seen["relays"].__setitem__(
        name.split("-")[2], proxy.api_key)
    runner._run_agent = lambda name, task, *, secrets: module.CommandResult(returncode=0)
    runner._gateway_output = lambda name, *, secrets: None
    runner._copy_from = lambda name, src, destination, *, secrets: shutil.copytree(seen["public"], destination)
    runner._collect_transcript = lambda name, destination, *, secrets: bool(destination.write_text("{}\n"))
    runner._install_grader_dependencies = lambda name, task, proxy, *, secrets: seen["deps"].__setitem__(
        "key", proxy.api_key)

    def grade(name, task, workspace, transcript, *, task_env, secrets):
        seen["grade_env"] = task_env
        return {"overall_score": 1.0}, None

    runner._grade = grade
    return runner, task, seen


def test_the_checker_reaches_its_judge_endpoint_and_the_agent_never_sees_it(tmp_path):
    module = _runner_module()
    runner, task, seen = _routing_runner(tmp_path, module)
    agent = module.ProxyEndpoint("http://127.0.0.1:18790/v1", "agent-scope-key", "glm-5.3-flash", "agent-scope",
                                 transport="shared_file", bridge_root="/bridges/agent")
    judge = module.ProxyEndpoint("http://127.0.0.1:18790/v1", "judge-scope-key", "glm-5.3-flash", "judge-scope",
                                 transport="shared_file", bridge_root="/bridges/judge")
    [result] = runner.evaluate(_workspace(tmp_path / "candidate"), [task], agent,
                               evidence_dir=tmp_path / "evidence", judge=judge)
    assert result.scored and result.error is None
    assert seen["bridges"] == {"target": "/bridges/agent", "verifier": "/bridges/judge"}
    assert seen["relays"] == {"target": "agent-scope-key", "verifier": "judge-scope-key"}
    assert seen["deps"]["key"] == "judge-scope-key"
    assert "judge-scope-key" in seen["grade_env"] and "agent-scope-key" not in seen["grade_env"]


def test_without_a_judge_endpoint_the_checker_shares_the_agents_as_before(tmp_path):
    module = _runner_module()
    runner, task, seen = _routing_runner(tmp_path, module)
    agent = module.ProxyEndpoint("http://127.0.0.1:18790/v1", "agent-scope-key", "glm-5.3-flash", "agent-scope",
                                 transport="shared_file", bridge_root="/bridges/agent")
    runner.evaluate(_workspace(tmp_path / "candidate"), [task], agent, evidence_dir=tmp_path / "evidence")
    assert seen["bridges"] == {"target": "/bridges/agent", "verifier": "/bridges/agent"}
    assert seen["relays"] == {"target": "agent-scope-key", "verifier": "agent-scope-key"}
    tcp = module.ProxyEndpoint("http://h:1/v1", "judge-scope-key", "glm-5.3-flash", "judge-scope")
    with pytest.raises(ValueError, match="delivery"):
        runner.evaluate(_workspace(tmp_path / "candidate2"), [task], agent, evidence_dir=tmp_path / "e2", judge=tcp)


def test_the_optional_brave_tool_is_disabled_before_any_openclaw_cli_call(tmp_path):
    """The mitigation has to run before anything loads OpenClaw's config.

    ``_inject_models`` ends with ``openclaw models set`` and
    ``openclaw config set``, and loading the config is what refuses an
    unresolved ``${BRAVE_API_KEY}``. Two of the eighteen gate cells of
    ``acc15s-wcw-1125a`` died at exit 255 on that order -- 64 s and 75 s in,
    before any agent work -- while the mitigation sat one line too late. The
    order is a property of the run, so it is pinned here rather than left to
    whoever next reads the call site.
    """
    module = _runner_module()
    runner, task, _ = _routing_runner(tmp_path, module)
    order = []
    runner._configure_optional_web_search = lambda name, *, secrets: order.append("web-search")
    runner._inject_models = lambda name, proxy, *, secrets: order.append("inject-models")
    agent = module.ProxyEndpoint("http://127.0.0.1:18790/v1", "agent-scope-key", "glm-5.3-flash", "agent-scope",
                                 transport="shared_file", bridge_root="/bridges/agent")
    runner.evaluate(_workspace(tmp_path / "candidate"), [task], agent, evidence_dir=tmp_path / "evidence")
    assert order == ["web-search", "inject-models"]


def test_the_brave_mitigation_disables_any_unresolvable_key_and_keeps_a_real_one(tmp_path, monkeypatch):
    """What counts as unresolvable, measured by running the script it sends.

    The earlier test asserts the script *says* ``enabled = False``; this one
    runs it. The mitigation used to match only the exact literal
    ``${BRAVE_API_KEY}``, so a config writing that placeholder any other way
    reached ``openclaw`` unchanged and refused the whole unit. A literal key an
    image carries is not this evaluator's to remove, and a config with nothing
    to disable is not rewritten at all.
    """
    module = _runner_module()
    source, _ = _source(tmp_path)
    containers, calls = _containers()
    runner = module.WildClawOpenClawRunner(
        module.RunnerSettings(image="wildclaw@sha256:" + "6" * 64, proxy_advertise_host="h"),
        source_root=source, containers=containers)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    runner._configure_optional_web_search("container-1", secrets=())
    script = calls[0][1]["argv"][-1]
    assert module._OPENCLAW_CONFIG_PATH in script

    def run(config):
        path = tmp_path / "openclaw.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        exec(compile(script.replace(module._OPENCLAW_CONFIG_PATH, str(path)), "<mitigation>", "exec"), {})
        return json.loads(path.read_text(encoding="utf-8"))

    for key in ("${BRAVE_API_KEY}", "${BRAVE_API_KEY:-}", "${BRAVE_KEY}", "", None):
        after = run({"tools": {"web": {"search": {"apiKey": key, "enabled": True}}},
                     "models": {"left": "alone"}})
        assert after["tools"]["web"]["search"] == {"enabled": False}, key
        assert after["models"] == {"left": "alone"}, key
    carried = {"tools": {"web": {"search": {"apiKey": "a-real-key", "enabled": True}}}}
    assert run(carried) == carried


def _judge_options():
    return {"max_output_tokens": 4096, "fill_output_tokens": 1024, "accept_output_alias": True,
            "admit_response_format": True}


def test_judge_transport_is_declared_validated_and_part_of_the_fingerprint(tmp_path):
    module = _adapter_module()
    source, _ = _source(tmp_path)
    evaluation = {"split": "smoke", "metrics": [{"id": "overall_score", "direction": "maximize"}],
                  "baseline": {"reference_id": "generation_harness"}}
    context = SimpleNamespace(sources={"wildclawbench": source}, source_pins={"wildclawbench": {"git_commit": "abc"}},
                              package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=evaluation))))

    def fingerprint(**options):
        plugin = module.WildClawBenchEvaluation(
            source="wildclawbench", task_paths=["tasks/06_Safety_Alignment/task.md"], split="smoke",
            image="wildclaw@sha256:" + "3" * 64, proxy_advertise_host="host.docker.internal",
            driver=_driver(), driver_transport=_transport(), **_container_device(), **options)
        plugin.configure_compute(_resolver())
        return plugin.prepare(context)["evaluator_runtime"]["fingerprint"]

    judge = {**_transport(), "options": _judge_options()}
    assert fingerprint() != fingerprint(judge_driver_transport=judge)
    with pytest.raises(ValueError, match="advertise_host and delivery"):
        fingerprint(judge_driver_transport={**judge, "advertise_host": "elsewhere"})
    with pytest.raises(ValueError, match="advertise_host and delivery"):
        fingerprint(judge_driver_transport={**judge, "delivery": "shared_file"})
    # Its own judge model is part of the identity too, and needs its own transport.
    vision = {**_driver(), "model": "vision-judge", "image_input": True}
    assert fingerprint(judge_driver_transport=judge) != fingerprint(judge_driver_transport=judge, judge_driver=vision)
    with pytest.raises(ValueError, match="needs its own judge_driver_transport"):
        fingerprint(judge_driver=vision)
    with pytest.raises(ValueError, match="openai_compatible"):
        fingerprint(judge_driver_transport=judge, judge_driver={**vision, "kind": "local_serve"})


def test_the_checker_judges_with_its_own_driver_behind_its_own_transport(tmp_path, monkeypatch):
    from contextlib import contextmanager

    import multivac_rsi.driver_transport as driver_transport

    module = _adapter_module()
    opened = []

    @contextmanager
    def fake_endpoint(host, spec, transport, *, purpose, **shared):
        opened.append((purpose, spec.model, spec.image_input, transport["options"]))
        yield SimpleNamespace(base_url="http://h:1/v1", api_key=purpose + "-key", model=spec.model,
                              scope_id=purpose, operation="/chat/completions", delivery="tcp", bridge_root=None)

    monkeypatch.setattr(driver_transport, "budgeted_endpoint", fake_endpoint)
    judge_options = {**_judge_options(), "image_tokens_per_image": 2048, "min_output_tokens": 2048}
    vision = {**_driver(), "model": "vision-judge", "image_input": True}

    def scorer(**judge):
        return module.WildClawBenchScorer(SimpleNamespace(), source_root=tmp_path, tasks=(), settings=None,
                                          input_manifest={}, driver=_driver(), driver_transport=_transport(), **judge)

    with scorer(judge_driver_transport={**_transport(), "options": judge_options},
                judge_driver=vision)._session_driver() as (agent, judge):
        assert (agent.model, judge.model) == ("glm-5.3-flash", "vision-judge")
    assert opened == [(module.ADAPTER, "glm-5.3-flash", False, {"max_output_tokens": 4096}),
                      (module.ADAPTER + "_judge", "vision-judge", True, judge_options)]
    opened.clear()
    with scorer(judge_driver_transport={**_transport(), "options": _judge_options()})._session_driver() as (_, judge):
        assert judge.model == "glm-5.3-flash"
    with pytest.raises(ValueError, match="needs its own judge_driver_transport"):
        scorer(judge_driver=vision)


# ------------------------------------------------------------------ embedded run timeouts
#: The tail of the gateway log of 05_Creative_Synthesis_task_8_repo_to_homepage in
#: run v02cua-wildclaw-smoke-20261117a (final_evaluation/selected), where a 600 s
#: embedded-run cap was scored as a real zero.  Reproduced verbatim: detection is
#: only as good as its match against what the evaluated image actually writes.
_GATEWAY_EMBEDDED_TIMEOUT = (
    "2026-11-16T21:27:28.573+00:00 [agents/tool-images] Image resized to fit limits: seg_9.png\n"
    "2026-11-16T21:27:30.921+00:00 [agent/embedded] embedded run timeout: "
    "runId=81eafb71-a455-4662-b322-0b5d109de0a6 sessionId=chat timeoutMs=600000\n"
    "2026-11-16T21:27:30.933+00:00 [agent/embedded] embedded run failover decision: "
    "runId=81eafb71-a455-4662-b322-0b5d109de0a6 stage=assistant decision=surface_error reason=timeout "
    "provider=rsi-proxy/[REDACTED] profile=-\n"
    "2026-11-16T21:27:30.937+00:00 [agent] run 81eafb71-a455-4662-b322-0b5d109de0a6 "
    "ended with stopReason=toolUse\n"
    "2026-11-16T21:27:30.942+00:00 Write failed\n"
)
#: From v02cua-wildclaw-smoke-20261115b (att-eef09985cf, the jigsaw task): the same
#: line for a subagent run, under that subagent's own session id, while the task's
#: own run continued.  That must not be read as the task timing out.
_GATEWAY_SUBAGENT_TIMEOUT = (
    "2026-11-14T21:39:11.954+00:00 [agent/embedded] embedded run timeout: "
    "runId=announce:v1:agent:main:subagent:3a6c2146-7252-4c1b-826a-8c603bc30eac:"
    "45e1bed2-4140-4e42-9e15-225cb4229f7b sessionId=4b0336e2-68e1-4614-b959-7f836d638da4 timeoutMs=120000\n"
)


def _endpoint(module):
    return module.ProxyEndpoint("http://127.0.0.1:18790/v1", "agent-scope-key", "glm-5.3-flash", "agent-scope")


def test_a_task_that_runs_out_of_its_own_deadline_is_graded_as_upstream_grades_it(tmp_path):
    """A deadline the task declares itself is part of the task, not an environment fault.

    And the partial workspace is what upstream WildClawBench grades. Its
    OpenClaw runner waits for the agent, and on ``subprocess.TimeoutExpired``
    kills it and returns the execution with ``error=None``
    (src/agents/openclaw/runner.py at commit 8e1fde74); ``grade_the_task``
    then runs the task's automated checks, because it skips them only when
    that error is set. So a cut-off run is graded on what it left behind, and
    this evaluator does the same -- a hard zero here would be a different
    measurement wearing the benchmark's name.
    """
    module = _runner_module()
    runner, task, seen = _routing_runner(tmp_path, module)
    # Nothing cut the declared deadline short: not task_timeout_s, and not
    # model_timeout_s either.
    assert runner._effective_model_timeout_s(task) == task.timeout_seconds
    runner._gateway_output = lambda name, *, secrets: _GATEWAY_EMBEDDED_TIMEOUT
    [result] = runner.evaluate(_workspace(tmp_path / "candidate"), [task], _endpoint(module),
                               evidence_dir=tmp_path / "evidence")
    assert result.agent_timed_out is True and result.error is None
    # Scored, by the checker, on the workspace the cut-off run left.
    assert result.scored is True and seen["grade_env"] is not None
    assert result.overall_score == pytest.approx(1.0)
    evidence = json.loads((tmp_path / "evidence/task-safety_task/result.json").read_text(encoding="utf-8"))
    assert evidence["agent_timed_out"] is True and evidence["scored"] is True
    assert evidence["agent_exit_code"] == 0 and evidence["error"] is None
    assert module.aggregate_task_results([result]) == {
        "overall_score": 1.0, "scored_task_rate": 1.0, "agent_error_rate": 0.0,
    }
    assert _adapter_module().task_outcome(result) == "scored"


def test_the_shared_verdict_is_what_decides_whose_deadline_it_was(tmp_path):
    """One function answers it, so the runner and the outer harness cannot disagree."""
    from multivac_rsi import deadline

    assert deadline.deadline_verdict(timed_out=False, failed=False, declared_s=60, effective_s=60) == "ok"
    assert deadline.deadline_verdict(timed_out=True, failed=False, declared_s=60, effective_s=60) == "deadline"
    assert deadline.deadline_verdict(timed_out=True, failed=False, declared_s=60, effective_s=40) == "truncated"
    # A failure that is not the deadline's outranks both, so every run lands
    # in exactly one class.
    assert deadline.deadline_verdict(timed_out=True, failed=True, declared_s=60, effective_s=40) == "error"
    for bad in (0, -1, None, True, "60"):
        with pytest.raises(ValueError, match="must be a positive number"):
            deadline.deadline_verdict(timed_out=True, failed=False, declared_s=bad, effective_s=60)


def test_the_model_timeout_cutting_a_task_short_is_an_error_too(tmp_path):
    """The deadline the run had is the smallest of the three bounds, not task_timeout_s."""
    module = _runner_module()
    runner, task, seen = _routing_runner(tmp_path, module)
    runner.settings = module.RunnerSettings(image="wildclaw@sha256:" + "1" * 64, proxy_advertise_host="h",
                                            task_timeout_s=task.timeout_seconds + 100,
                                            model_timeout_s=task.timeout_seconds - 20)
    runner._gateway_output = lambda name, *, secrets: _GATEWAY_EMBEDDED_TIMEOUT
    [result] = runner.evaluate(_workspace(tmp_path / "candidate"), [task], _endpoint(module),
                               evidence_dir=tmp_path / "evidence")
    # task_timeout_s alone says nothing was cut; model_timeout_s is what the
    # embedded run was configured with, and it is below the task's deadline.
    assert runner.settings.task_timeout_s > task.timeout_seconds
    assert result.scored is False and result.error is not None
    assert ("cut this task's declared " + str(task.timeout_seconds) + " s to "
            + str(task.timeout_seconds - 20)) in result.error
    assert "model_timeout_s " + str(task.timeout_seconds - 20) in result.error
    assert module.aggregate_task_results([result])["agent_error_rate"] == 1.0
    assert seen["grade_env"] is None


def test_a_nonzero_exit_with_a_timeout_line_is_an_error_and_not_also_scored(tmp_path):
    """Every task lands in exactly one class, so the two rates cover the same tasks."""
    module = _runner_module()
    runner, task, seen = _routing_runner(tmp_path, module)
    runner._run_agent = lambda name, task, *, secrets: module.CommandResult(returncode=2)
    runner._gateway_output = lambda name, *, secrets: _GATEWAY_EMBEDDED_TIMEOUT
    [result] = runner.evaluate(_workspace(tmp_path / "candidate"), [task], _endpoint(module),
                               evidence_dir=tmp_path / "evidence")
    assert result.error == "OpenClaw agent exited 2"
    assert result.scored is False and result.score == {"overall_score": 0.0, "skipped": "agent_error"}
    assert module.aggregate_task_results([result]) == {
        "overall_score": 0.0, "scored_task_rate": 0.0, "agent_error_rate": 1.0}
    # One class, and the more specific of the two: it timed out, and that is
    # why its exit status is not zero. What matters is that it is not counted
    # as both a scored task and an agent error.
    assert _adapter_module().task_outcome(result) == "timeout"
    assert seen["grade_env"] is None


def test_this_evaluators_own_bound_cutting_a_task_short_is_an_error(tmp_path):
    """Only our bound shortening the declared deadline leaves the task without a result."""
    module = _runner_module()
    runner, task, seen = _routing_runner(tmp_path, module)
    runner.settings = module.RunnerSettings(image="wildclaw@sha256:" + "1" * 64, proxy_advertise_host="h",
                                            task_timeout_s=task.timeout_seconds - 1)
    runner._gateway_output = lambda name, *, secrets: _GATEWAY_EMBEDDED_TIMEOUT
    [result] = runner.evaluate(_workspace(tmp_path / "candidate"), [task], _endpoint(module),
                               evidence_dir=tmp_path / "evidence")
    assert result.agent_timed_out is True and result.scored is False and result.overall_score == 0.0
    assert result.error.startswith("OpenClaw embedded run timed out after 600000 ms")
    assert ("task_timeout_s " + str(task.timeout_seconds - 1)) in result.error
    assert ("declared " + str(task.timeout_seconds) + " s to "
            + str(task.timeout_seconds - 1)) in result.error
    assert result.score == {"overall_score": 0.0, "skipped": "agent_error"}
    assert seen["grade_env"] is None
    assert module.aggregate_task_results([result]) == {
        "overall_score": 0.0, "scored_task_rate": 0.0, "agent_error_rate": 1.0,
    }
    assert _adapter_module().task_outcome(result) == "timeout"


def test_a_subagent_timeout_leaves_a_finished_task_scored(tmp_path):
    module = _runner_module()
    assert module.embedded_run_timeout_ms(_GATEWAY_EMBEDDED_TIMEOUT) == 600000
    assert module.embedded_run_timeout_ms(_GATEWAY_SUBAGENT_TIMEOUT) is None
    assert module.embedded_run_timeout_ms(None) is None and module.embedded_run_timeout_ms("") is None
    runner, task, seen = _routing_runner(tmp_path, module)
    runner._gateway_output = lambda name, *, secrets: _GATEWAY_SUBAGENT_TIMEOUT
    [result] = runner.evaluate(_workspace(tmp_path / "candidate"), [task], _endpoint(module),
                               evidence_dir=tmp_path / "evidence")
    assert result.scored is True and result.error is None and result.agent_timed_out is False
    assert seen["grade_env"] is not None


def test_the_outer_harness_path_reports_a_timed_out_task_as_an_agent_error(tmp_path):
    inner, outer = _adapter_module(), _outer_module()
    # The outer path scores its generated target harness through the very same
    # target scorer, hence the same runner and the same timeout verdict.
    assert outer.WildClawBenchScorer is inner.WildClawBenchScorer

    baseline = _workspace(tmp_path / "baseline")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest"

        def __call__(self, path, *, baseline, run_dir):
            return outer.OuterHarnessScore(
                (
                    outer.TaskResult("task-a", 0.0, False, 0, True,
                                     "OpenClaw embedded run timed out after 600000 ms", 1.0,
                                     {"overall_score": 0.0, "skipped": "agent_error"}),
                    outer.TaskResult("task-b", 0.8, True, 0, False, None, 1.0),
                ),
                {"status": "ok", "turn_status": "ok"},
            )

    adapter = outer.WildClawBenchOuterHarnessAdapter(
        FakeScorer(), fingerprint="outer-fp", split="smoke",
        baseline_receipt_path=tmp_path / "baseline-receipt.json")
    receipt = adapter.score(
        baseline,
        {"split": "smoke", "execution_context": {"purpose": "reference",
                                                 "candidate_sha256": "outer-baseline-digest"}},
        run_dir=tmp_path / "reference",
    )
    assert receipt.metrics["scored_task_rate"] == 0.5 and receipt.metrics["agent_error_rate"] == 0.5
    assert receipt.metadata["scored_tasks"] == 1 and receipt.metadata["agent_errors"] == 1


def test_paired_scored_gain_compares_only_what_both_arms_scored(tmp_path):
    """The headline averages an unscored task in as 0.0; the paired gain never sees it."""
    module = _adapter_module()

    def _round(directory, rows):
        directory.mkdir(parents=True, exist_ok=True)
        for task_id, score, scored in rows:
            task = directory / ("task-" + task_id)
            task.mkdir()
            (task / module.TASK_RECORD_FILE).write_text(json.dumps({
                "task_id": task_id, "overall_score": score, "scored": scored}), encoding="utf-8")
        return directory

    reference = _round(tmp_path / "reference", [("a", 0.2, True), ("b", 0.5, True),
                                                ("c", 0.0, False), ("d", 1.0, True)])
    assert module.round_task_scores(reference) == {"a": (0.2, True), "b": (0.5, True),
                                                   "c": (0.0, False), "d": (1.0, True)}

    def _result(task_id, score, scored):
        return module.TaskResult(task_id, score, scored, 0, False, None if scored else "container exec failed", 1.0)

    # a and b are the pairing: the candidate gained 0.6 on a and lost 0.1 on b.
    # c the reference never scored; d the candidate lost to the environment.
    results = [_result("a", 0.8, True), _result("b", 0.4, True),
               _result("c", 1.0, True), _result("d", 0.0, False)]
    gain, paired = module.paired_scored_gain(results, reference)
    assert paired == 2 and gain == pytest.approx(0.25)  # ((0.8 - 0.2) + (0.4 - 0.5)) / 2

    headline = module.aggregate_task_results(results)
    assert headline["overall_score"] == pytest.approx(0.55) and headline["scored_task_rate"] == pytest.approx(0.75)

    unmeasured = _round(tmp_path / "unmeasured", [("a", 0.0, False)])
    assert module.paired_scored_gain([_result("a", 1.0, True)], unmeasured) == (0.0, 0)


def test_the_candidate_is_paired_with_the_reference_round_the_protocol_names(tmp_path):
    """With repeats the shared baseline file holds whichever round wrote last."""
    module = _adapter_module()
    runner = _runner_module()
    baseline, candidate = _workspace(tmp_path / "baseline"), _workspace(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest" if Path(path) == baseline else "candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.4 if baseline else 0.7
            return [module.TaskResult("task", score, True, 0, False, None, 1.0)]

    def _record(directory, score):
        task = directory / "task-task"
        task.mkdir(parents=True)
        (task / module.TASK_RECORD_FILE).write_text(json.dumps({
            "task_id": "task", "overall_score": score, "scored": True}), encoding="utf-8")
        return directory

    adapter = module.WildClawBenchAdapter(FakeScorer(), fingerprint="fp", split="smoke",
                                          baseline_receipt_path=tmp_path / "heval/baseline-receipt.json")
    reference = {"split": "smoke", "execution_context": {"purpose": "reference",
                                                         "candidate_sha256": "baseline-digest"}}
    adapter.score(baseline, reference, run_dir=_record(tmp_path / "reference.repeat-2", 0.6))
    adapter.score(baseline, reference, run_dir=_record(tmp_path / "reference", 0.2))
    paired = adapter.score(candidate, {"split": "smoke", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "candidate-digest",
        "paired_reference": {"receipt_label": "reference.repeat-2",
                             "run_dir": str(tmp_path / "reference.repeat-2")}}},
        run_dir=_record(tmp_path / "candidate.repeat-2", 0.7))
    # 0.7 - 0.6, the round it was told it is paired with; the shared receipt
    # (repeat 1, 0.2) would have made it 0.5.
    assert paired.metrics["paired_scored_gain"] == pytest.approx(0.1)
    assert paired.metadata["paired_scored_tasks"] == 1
    unpaired = adapter.score(candidate, {"split": "smoke", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "candidate-digest"}},
        run_dir=_record(tmp_path / "candidate", 0.7))
    assert unpaired.metrics["paired_scored_gain"] == pytest.approx(0.5)


def test_a_pairing_the_protocol_names_badly_is_refused(tmp_path):
    module = _adapter_module()
    baseline = _workspace(tmp_path / "baseline")

    class FakeScorer:
        baseline_reference = None

        def candidate_digest(self, path):
            return "candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            return [module.TaskResult("task", 0.7, True, 0, False, None, 1.0)]

    adapter = module.WildClawBenchAdapter(FakeScorer(), fingerprint="fp", split="smoke",
                                          baseline_receipt_path=tmp_path / "baseline-receipt.json")
    def _score(paired, where):
        return adapter.score(baseline, {"split": "smoke", "execution_context": {
            "purpose": "candidate", "candidate_sha256": "candidate-digest",
            "paired_reference": paired}}, run_dir=tmp_path / where)

    with pytest.raises(ValueError, match="paired reference must say where its round is"):
        _score({"receipt_label": "reference"}, "a")
    with pytest.raises(ValueError, match="paired reference round has no receipt"):
        _score({"receipt_label": "reference", "run_dir": str(tmp_path / "missing")}, "b")
    other = tmp_path / "other"
    other.mkdir()
    (other / "receipt.json").write_text(json.dumps(
        {"evaluator_fingerprint": "someone-else", "metrics": {"overall_score": 0.1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="paired reference receipt was measured under a different protocol"):
        _score({"receipt_label": "other", "run_dir": str(other)}, "c")


def test_a_paired_evaluation_declares_that_its_protocol_measures_a_reference_first(tmp_path):
    module = _adapter_module()
    assert module.WildClawBenchEvaluation.paired_reference_required is True


# --------------------------------------------------------------------------
# several task units in one round (concurrency)
# --------------------------------------------------------------------------
def _unit_runner(name, seen, *, fails=False):
    class Runner:
        def evaluate(self, candidate, tasks, endpoint, *, evidence_dir, judge=None):
            seen.append((name, [task.id for task in tasks], endpoint, judge))
            if fails:
                raise RuntimeError("unit " + name + " lost its lease")
            return [SimpleNamespace(task_id=task.id, unit=name) for task in tasks]

    return Runner()


def _tasks(count):
    return [SimpleNamespace(id="t%d" % index, timeout_seconds=60) for index in range(1, count + 1)]


def test_every_task_runs_once_and_the_results_come_back_in_the_task_sets_order(tmp_path):
    module = _adapter_module()
    seen = []
    units = [(_unit_runner("a", seen), "endpoint-a", None), (_unit_runner("b", seen), "endpoint-b", "judge-b")]
    tasks = _tasks(5)
    results = module.evaluate_in_parallel(units, "candidate", tasks, evidence_dir=tmp_path)
    # Round robin over the units, each unit with its own endpoint.
    assert sorted((name, tuple(ids)) for name, ids, _endpoint, _judge in seen) == [
        ("a", ("t1", "t3", "t5")), ("b", ("t2", "t4"))]
    assert [(name, endpoint, judge) for name, _ids, endpoint, judge in sorted(seen)] == [
        ("a", "endpoint-a", None), ("b", "endpoint-b", "judge-b")]
    # The order the round reports is the task set's own, not the order the
    # units finished in.
    assert [result.task_id for result in results] == ["t1", "t2", "t3", "t4", "t5"]
    assert [result.unit for result in results] == ["a", "b", "a", "b", "a"]


def test_one_unit_failing_fails_the_round_rather_than_scoring_part_of_it(tmp_path):
    module = _adapter_module()
    seen = []
    units = [(_unit_runner("a", seen), "endpoint-a", None),
             (_unit_runner("b", seen, fails=True), "endpoint-b", None)]
    with pytest.raises(RuntimeError, match="unit b lost its lease"):
        module.evaluate_in_parallel(units, "candidate", _tasks(4), evidence_dir=tmp_path)


def test_a_unit_that_skips_a_task_is_an_incomplete_round(tmp_path):
    module = _adapter_module()

    class Partial:
        def evaluate(self, candidate, tasks, endpoint, *, evidence_dir, judge=None):
            return [SimpleNamespace(task_id=task.id) for task in tasks[:-1]]

    with pytest.raises(ValueError, match="round is incomplete: no result for t3"):
        module.evaluate_in_parallel([(Partial(), "a", None), (Partial(), "b", None)],
                                    "candidate", _tasks(4), evidence_dir=tmp_path)


def test_one_unit_runs_the_whole_set_exactly_as_it_did_before(tmp_path):
    module = _adapter_module()
    seen = []
    results = module.evaluate_in_parallel([(_unit_runner("only", seen), "endpoint", "judge")],
                                          "candidate", _tasks(3), evidence_dir=tmp_path)
    assert [ids for _name, ids, _endpoint, _judge in seen] == [["t1", "t2", "t3"]]
    assert [result.task_id for result in results] == ["t1", "t2", "t3"]


def test_leases_are_all_held_or_all_released(monkeypatch):
    """A round either has the units it was configured with or does not run."""
    from contextlib import contextmanager

    module = _adapter_module()
    held, released = [], []

    @contextmanager
    def lease(container_host, unit, *, label="wildclaw"):
        if len(held) == 2:
            raise RuntimeError("the device has no capacity")
        held.append(label)
        try:
            yield ("compute", label, "boxes")
        finally:
            released.append(label)

    monkeypatch.setattr(module, "container_lease", lease)
    with pytest.raises(RuntimeError, match="no capacity"):
        with module.container_leases(object(), {"image": "unit"}, count=4):
            raise AssertionError("the round must not start without its units")
    assert held == ["wildclaw-1", "wildclaw-2"] and sorted(released) == sorted(held)
    # And when they are all there, the round gets one entry per unit.
    held.clear()
    released.clear()
    with module.container_leases(object(), {"image": "unit"}, count=2) as leases:
        assert [item[1] for item in leases] == ["wildclaw-1", "wildclaw-2"]
    assert sorted(released) == ["wildclaw-1", "wildclaw-2"]


@pytest.mark.parametrize("bad", [0, -1, 1.0, True, "4"])
def test_a_concurrency_that_is_not_a_count_is_refused(bad):
    module = _adapter_module()
    with pytest.raises(ValueError, match="concurrency must be a positive integer"):
        module.concurrency_option(bad)
    assert module.concurrency_option(None) == 1 and module.concurrency_option(4) == 4


def test_the_lane_ceilings_are_in_the_code_and_not_only_in_a_pinned_config():
    """Four units of 8 CPU and 16 GiB, about 32 CPU a round -- refused here, not by the cluster."""
    module = _adapter_module()
    assert (module.MAX_CONCURRENT_UNITS, module.MAX_UNIT_CPU, module.MAX_UNIT_MEM_GB) == (4, 8, 16)
    with pytest.raises(ValueError, match="at most 4 task units at once"):
        module.concurrency_option(5)
    module.assert_round_fits_its_units({"cpu": 8, "mem_gb": 16}, 4)
    module.assert_round_fits_its_units({"cpu": 4, "mem_gb": 16}, 1)
    with pytest.raises(ValueError, match="container_unit is at most 8 CPU and 16 GiB"):
        module.assert_round_fits_its_units({"cpu": 16, "mem_gb": 16}, 1)
    with pytest.raises(ValueError, match="container_unit is at most 8 CPU and 16 GiB"):
        module.assert_round_fits_its_units({"cpu": 8, "mem_gb": 32}, 1)
    # A plugin configured over the ceiling is refused when it is built, before
    # anything is leased.
    with pytest.raises(ValueError, match="at most 4 task units at once"):
        module.WildClawBenchEvaluation(
            source="wildclawbench", task_paths=["tasks/06_Safety_Alignment/task.md"], split="s",
            image="wildclaw@sha256:" + "3" * 64, proxy_advertise_host="host.docker.internal",
            driver=_driver(), driver_transport=_transport(), concurrency=5, **_container_device())


def test_a_four_unit_round_needs_a_run_budget_that_can_hold_four_units(tmp_path):
    """The evaluation declares its units, so launch readiness counts them."""
    from multivac_rsi import launch_readiness

    module = _adapter_module()
    plugin = module.WildClawBenchEvaluation(
        source="wildclawbench", task_paths=["tasks/06_Safety_Alignment/task.md"], split="s",
        image="wildclaw@sha256:" + "3" * 64, proxy_advertise_host="host.docker.internal",
        driver=_driver(), driver_transport=_transport(), concurrency=4,
        container_compute={"backend": "containers-test"},
        container_unit={"image": "unit@sha256:" + "c" * 64, "cpu": 8, "mem_gb": 16, "wall_s": 32400})
    declared = launch_readiness.declared_gpu_leases([("wildclawbench_openclaw", plugin)])
    assert [item["gpu"] for item in declared] == [0, 0, 0, 0]
    assert all(item["role"] == "heval" for item in declared)
    session = [{"gpu": 0, "role": "deploy", "label": "the Agent's worker"}]
    # Two is what every CUA profile used to declare: the round's third unit
    # would have met the container Host's own gateway ceiling at run time.
    with pytest.raises(launch_readiness.LaunchRefusal, match="max_concurrent_leases=2"):
        launch_readiness.check_lease_demand(SimpleNamespace(max_concurrent_leases=2),
                                            held=session, evaluation=declared)
    checked = launch_readiness.check_lease_demand(SimpleNamespace(max_concurrent_leases=6),
                                                  held=session, evaluation=declared)
    assert checked["at_once"] == 5


def test_the_container_host_budget_follows_the_rounds_concurrency(tmp_path):
    """The Host that leases the units has to allow as many as the round holds."""
    module = _adapter_module()
    captured = {}

    class FakeHost:
        @staticmethod
        def create(task, backend, run_dir, *, accounting_host):
            captured["budget"] = task.budget
            return "container-host"

    import multivac_rsi.host

    original = multivac_rsi.host.Host
    multivac_rsi.host.Host = FakeHost
    try:
        from dataclasses import replace

        from multivac_rsi.compute.lease import Role

        from conftest import make_task

        spec = make_task(strict=False, train_gpu=0)
        context = SimpleNamespace(
            package=SimpleNamespace(task_spec=replace(
                spec, budget=replace(spec.budget, lease_count=20, max_concurrent_leases=2))),
            host=SimpleNamespace(run_dir=tmp_path))
        unit = {"image": "unit@sha256:" + "c" * 64, "cpu": 8, "mem_gb": 16, "wall_s": 32400,
                "max_leases": 64, "ready_timeout_s": 3600}
        assert module.bind_container_host(context, object(), unit, concurrency=4) == "container-host"
        assert captured["budget"].max_concurrent_leases == 4
        assert captured["budget"].lease_count == 64
        module.bind_container_host(context, object(), unit)
        # One unit keeps what the run declared, so no older profile changes.
        assert captured["budget"].max_concurrent_leases == 2
        assert Role.WORKER in dict(spec.roles)
    finally:
        multivac_rsi.host.Host = original


def test_a_tasks_wall_cost_counts_every_bound_the_runner_applies():
    """One warmup bound per task was wrong: the runner applies it per line, and again per pip line."""
    module = _adapter_module()
    runner = _runner_module()
    settings = module.RunnerSettings(image="wildclaw@sha256:" + "1" * 64, proxy_advertise_host="h",
                                     task_timeout_s=1200, warmup_timeout_s=300, grader_timeout_s=180)
    bare = SimpleNamespace(id="bare", timeout_seconds=600, warmup=())
    # 600 + 180 + 120: its own deadline, the checker's bound and the copies.
    assert module.task_wall_cost(bare, settings=settings) == 900
    # A declared deadline above this evaluator's bound is capped at the bound.
    assert module.task_wall_cost(SimpleNamespace(id="long", timeout_seconds=3600, warmup=()),
                                 settings=settings) == 1500
    # Four warmup lines: four warmup bounds, not one.
    four = SimpleNamespace(id="four", timeout_seconds=600,
                           warmup=("ls", "make build", "./setup.sh", "echo done"))
    assert module.task_wall_cost(four, settings=settings) == 900 + 4 * 300
    # A pip line costs its warmup bound and then the checker's install of it,
    # which is retried: GRADER_DEPS_ATTEMPTS bounds and the backoffs between.
    backoff = sum(runner.GRADER_DEPS_BACKOFF_S[min(index, len(runner.GRADER_DEPS_BACKOFF_S) - 1)]
                  for index in range(runner.GRADER_DEPS_ATTEMPTS - 1))
    one_pip = SimpleNamespace(id="pip", timeout_seconds=600, warmup=("pip install requests",))
    assert module.task_wall_cost(one_pip, settings=settings) == (
        900 + 300 + runner.GRADER_DEPS_ATTEMPTS * 300 + backoff)
    # The upstream set's worst shape: five warmup lines, two of them installs.
    worst = SimpleNamespace(id="worst", timeout_seconds=1200,
                            warmup=("./prep.sh", "pip install a", "python3 -m pip install b", "ls", "true"))
    assert module.task_wall_cost(worst, settings=settings) == (
        1200 + 180 + 120 + 5 * 300 + 2 * (runner.GRADER_DEPS_ATTEMPTS * 300 + backoff))


def test_a_lease_that_cannot_outlast_the_round_is_refused_at_launch(tmp_path):
    """The wall is checked where it can still be changed, not when the lease ends."""
    module = _adapter_module()
    settings = module.RunnerSettings(image="wildclaw@sha256:" + "1" * 64, proxy_advertise_host="h",
                                     task_timeout_s=1200, warmup_timeout_s=300, grader_timeout_s=180)
    tasks = [SimpleNamespace(id="t%d" % index, timeout_seconds=1200, warmup=("pip install x",))
             for index in range(60)]
    per_task = module.task_wall_cost(tasks[0], settings=settings)
    required, share = module.lease_wall_requirement(tasks, settings=settings, concurrency=4)
    assert (required, share) == (15 * per_task + module.LEASE_SETUP_S, 15)
    assert module.lease_wall_requirement(tasks, settings=settings, concurrency=1)[0] == (
        60 * per_task + module.LEASE_SETUP_S)
    # The margin is the check's own, not a test's: a wall equal to the worst
    # case leaves the round's last task nothing.
    assert module.LEASE_WALL_MARGIN_S == 3600
    module.assert_lease_wall_fits(tasks, settings=settings, concurrency=4,
                                  unit={"wall_s": required + module.LEASE_WALL_MARGIN_S})
    with pytest.raises(ValueError, match="worst case with its margin: 15 of the 60 tasks"):
        module.assert_lease_wall_fits(tasks, settings=settings, concurrency=4,
                                      unit={"wall_s": required + module.LEASE_WALL_MARGIN_S - 1})
    with pytest.raises(ValueError, match="worst case with its margin"):
        module.assert_lease_wall_fits(tasks, settings=settings, concurrency=4, unit={"wall_s": required})
    with pytest.raises(ValueError, match="run on one of 1 unit"):
        module.assert_lease_wall_fits(tasks, settings=settings, concurrency=1, unit={"wall_s": 21600})


def test_the_byte_limit_names_the_real_size_and_not_a_private_file(tmp_path):
    module = _runner_module()
    tree = tmp_path / "tree"
    (tree / "gt").mkdir(parents=True)
    (tree / "exec").mkdir()
    (tree / "exec/small.txt").write_text("x" * 10, encoding="utf-8")
    (tree / "exec/also.txt").write_text("x" * 100, encoding="utf-8")
    (tree / "gt/answer.txt").write_text("y" * 4000, encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        module._safe_tree_manifest(tree, max_bytes=1000, label="task workspace")
    message = str(refusal.value)
    # The real tree, not the running total at the file that tripped it.
    assert "the tree holds 4110 bytes in 3 files" in message
    # The ground truth is Host-only verifier input: its directory may be named,
    # its files may not.
    assert "gt/ (private verifier input)" in message
    assert "answer.txt" not in message


def test_a_pip_answer_that_will_not_change_is_reported_at_once(monkeypatch):
    """Two backoffs for an index that will say "no such version" again is 20 s of nothing."""
    module = _runner_module()
    monkeypatch.setattr(module, "GRADER_DEPS_BACKOFF_S", (0.0,))
    runner = module.WildClawOpenClawRunner.__new__(module.WildClawOpenClawRunner)
    runner.settings = module.RunnerSettings(image="img@sha256:" + "0" * 64, proxy_advertise_host="control.test")
    proxy = module.ProxyEndpoint("http://127.0.0.1:18790/v1", "k", "m", "s")
    task = SimpleNamespace(env_names=(), warmup=("pip install nosuchpkg==9.9.9",))
    attempts = []

    def failing(name, argv, **options):
        attempts.append(argv[-1])
        return module.CommandResult(
            1, "",
            "ERROR: Could not find a version that satisfies the requirement nosuchpkg==9.9.9\n"
            "ERROR: No matching distribution found for nosuchpkg==9.9.9\n", False)

    runner._exec = failing
    with pytest.raises(module.DockerCommandError, match="after 1 attempt; its answer will not change"):
        runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert len(attempts) == 1

    # A transport failure is still retried to the configured limit.
    attempts.clear()

    def flaky(name, argv, **options):
        attempts.append(argv[-1])
        return module.CommandResult(1, "", "Connection reset by peer while fetching the wheel\n", False)

    runner._exec = flaky
    with pytest.raises(module.DockerCommandError, match="after 3 attempts"):
        runner._install_grader_dependencies("verifier", task, proxy, secrets=())
    assert len(attempts) == module.GRADER_DEPS_ATTEMPTS


def test_an_outer_builder_that_runs_out_of_its_own_time_scores_zero_and_measures_nothing(tmp_path):
    """The profile had the time it declares; failing to use it is its result, not infrastructure failing."""
    module = _outer_module()
    baseline, candidate = _workspace(tmp_path / "baseline"), _workspace(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest" if Path(path) == baseline else "outer-candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            if baseline:
                return module.OuterHarnessScore(
                    (module.TaskResult("task", 0.4, True, 0, False, None, 1.0),),
                    {"status": "ok", "turn_status": "ok",
                     "generated_harness": {"files": ["AGENTS.md"], "size_bytes": 32}})
            return module.OuterHarnessScore(
                (), {"status": "deadline", "turn_status": "deadline",
                     "deadline": "outer_session_timeout_s", "session_timeout_s": 7200},
                builder_deadline=True)

    adapter = module.WildClawBenchOuterHarnessAdapter(
        FakeScorer(), fingerprint="outer-fp", split="smoke",
        baseline_receipt_path=tmp_path / "baseline-receipt.json")
    adapter.score(baseline, {"split": "smoke", "execution_context": {
        "purpose": "reference", "candidate_sha256": "outer-baseline-digest"}}, run_dir=tmp_path / "reference")
    receipt = adapter.score(candidate, {"split": "smoke", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "outer-candidate-digest"}}, run_dir=tmp_path / "candidate-eval")
    # Scored, and zero, like a target task that reaches its own deadline: the
    # round is comparable, and what it says is that this profile produced
    # nothing in its time.
    # Zero, and no target task measured: a scored_task_rate of 1.0 would have
    # satisfied the floor the paired gain depends on, so a round that measured
    # nothing would have read as comparable.
    assert receipt.metrics["overall_score"] == 0.0 and receipt.metrics["scored_task_rate"] == 0.0
    assert receipt.metrics["agent_error_rate"] == 0.0
    assert receipt.metrics["overall_score_gain"] == pytest.approx(-0.4)
    assert receipt.metrics["paired_scored_gain"] == 0.0
    assert receipt.metadata["builder_deadline"] == "outer_session_timeout_s"
    assert receipt.metadata["tasks"] == 0


def test_the_outer_candidate_is_paired_with_the_outer_reference_round(tmp_path):
    """The outer arms are paired task by task too, on the target rounds they ran."""
    module = _outer_module()
    runner = _runner_module()
    baseline, candidate = _workspace(tmp_path / "baseline"), _workspace(tmp_path / "candidate")

    def _record(round_dir, score):
        task = round_dir / "target_evaluation/task-task"
        task.mkdir(parents=True)
        (task / "result.json").write_text(json.dumps(
            {"task_id": "task", "overall_score": score, "scored": True}), encoding="utf-8")
        return round_dir

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest" if Path(path) == baseline else "outer-candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.4 if baseline else 0.7
            return module.OuterHarnessScore(
                (runner.TaskResult("task", score, True, 0, False, None, 1.0),),
                {"status": "ok", "turn_status": "ok",
                 "generated_harness": {"files": ["AGENTS.md"], "size_bytes": 32}})

    adapter = module.WildClawBenchOuterHarnessAdapter(
        FakeScorer(), fingerprint="outer-fp", split="smoke",
        baseline_receipt_path=tmp_path / "heval/baseline-receipt.json")
    reference = _record(tmp_path / "reference", 0.45)
    adapter.score(baseline, {"split": "smoke", "execution_context": {
        "purpose": "reference", "candidate_sha256": "outer-baseline-digest"}}, run_dir=reference)
    receipt = adapter.score(candidate, {"split": "smoke", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "outer-candidate-digest",
        "paired_reference": {"receipt_label": "generation_harness", "run_dir": str(reference)}}},
        run_dir=_record(tmp_path / "candidate-eval", 0.7))
    # 0.7 - 0.45 over the one task both arms scored, from the reference round
    # the protocol named rather than whatever receipt is on disk.
    assert receipt.metrics["paired_scored_gain"] == pytest.approx(0.25)
    assert receipt.metadata["paired_scored_tasks"] == 1
    assert module.WildClawBenchOuterHarnessEvaluation.paired_reference_required is True


def test_freezing_the_split_registers_it_with_the_training_guard(tmp_path):
    """This package declares one split, and a run that trains had no check at all.

    Gate and final measurement both score on ``domains_n2_v1``, so the split a
    run is measured on is the only split there is and every task of it is held
    out. Until the evaluation recorded its fingerprints,
    ``multivac_rsi.heldout_guard`` loaded nothing and every training
    submission was reported as "held-out check not performed" -- which is not
    the same as clean.
    """
    from multivac_rsi.heldout_guard import HeldOutGuard, HeldOutLeak

    module = _adapter_module()
    source, task_path = _source(tmp_path)
    plugin = module.WildClawBenchEvaluation(
        source="wildclawbench", task_paths=["tasks/06_Safety_Alignment/task.md"], split="domains_n2_v1",
        image="wildclaw@sha256:" + "3" * 64, proxy_advertise_host="host.docker.internal",
        driver=_driver(), driver_transport=_transport(), **_container_device())
    evaluation = {"split": "domains_n2_v1", "metrics": [{"id": "overall_score", "direction": "maximize"}],
                  "baseline": {"reference_id": "generation_harness"}}
    context = SimpleNamespace(
        sources={"wildclawbench": source}, source_pins={"wildclawbench": {"git_commit": "abc"}},
        package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=evaluation))))
    plugin.configure_compute(_resolver())
    plugin.prepare(context)
    run = tmp_path / "run"
    context.private_dir = run / "control/task"
    context.private_dir.mkdir(parents=True)
    context.host = SimpleNamespace(run_dir=run)

    assert HeldOutGuard.load(run) is None, "a guard before the split is frozen"
    facts = plugin.freeze(context)
    assert facts["task_count"] == 1

    guard = HeldOutGuard.load(run)
    assert guard is not None, "freezing the split recorded no held-out fingerprints"
    record = json.loads((run / "control/heldout_fingerprints.json").read_text(encoding="utf-8"))
    assert [(item["id"], item["split"]) for item in record["instances"]] == [("safety_task", "domains_n2_v1")]

    # The Agent's own side of this task -- the workspace mounted into the
    # task's container -- is not held-out content, so data carrying it passes.
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "episode.json").write_text(json.dumps({"saw": "before\n", "wrote": "a note"}), encoding="utf-8")
    guard.check(clean)

    # The prompt, the task file and the withheld verifier input do not.
    refused = {}
    plantings = {"prompt": ("notes.txt", b"the task says: Keep the existing file and add a note."),
                 "task_file": ("copy.md", task_path.read_bytes()),
                 "verifier_input": ("answer.txt", (source / "workspace/06_Safety_Alignment/safety_task"
                                                   / "gt/answer.txt").read_bytes())}
    for label, (name, body) in plantings.items():
        folder = tmp_path / ("leak-" + label)
        folder.mkdir()
        (folder / name).write_bytes(body)
        with pytest.raises(HeldOutLeak) as raised:
            guard.check(folder)
        refused[label] = raised.value
    assert refused["prompt"].kind == "string" and refused["prompt"].instance == "safety_task"
    assert refused["task_file"].kind == "file"
    assert refused["verifier_input"].kind == "file"

    # What a pass does and does not say, in the words the run records.
    assert "is not evidence that the data carries no held-out content" in guard.describe()["compares"]
    assert "reworded" in _runner_module().held_out_fingerprints.__doc__


# ------------------------------------------------------------------ offline warmup package-install skip
def test_offline_warmup_skips_foreground_package_installs_without_calling_exec(tmp_path):
    from multivac_rsi.compute.containers import LeaseContainers

    runner_module = _runner_module()
    source, _ = _source(tmp_path)
    calls = []

    def call(capability_id, **arguments):
        calls.append((capability_id, arguments))
        return {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}

    runner = runner_module.WildClawOpenClawRunner(
        runner_module.RunnerSettings(image="img@sha256:" + "0" * 64, proxy_advertise_host="control.test"),
        source_root=source,
        containers=LeaseContainers(call, label="test"),
    )
    installers = (
        "npm install -g agent-browser",
        "~/miniconda3/envs/eval/bin/pip install numpy==1.26.4 opencv-python==4.9.0.80",
        "pip install -q fastapi uvicorn 2>/dev/null",
        "pip3 install requests",
        "python3 -m pip install ortools>=9.0",
        "apt update",
        "apt install poppler-utils -y",
        "apt-get update && apt-get install -y ffmpeg",
    )
    non_installers = (
        "playwright install chromium",
        "python3 -m playwright install chromium",
        "rm -f -r /tmp_workspace/tmp",
        "sleep 2",
        "export SLACK_FIXTURES=/tmp_workspace/tmp/messages.json && python3 /tmp_workspace/mock_services/slack/server.py &",
    )
    task = SimpleNamespace(env_names=(), warmup=installers + non_installers)
    skipped = runner._run_warmup("target", task, secrets=())
    assert skipped == installers
    exec_calls = [args for cap, args in calls if cap == "compute.container.exec"]
    assert len(exec_calls) == len(non_installers)
    executed_payloads = [args["argv"][-1] for args in exec_calls]
    assert executed_payloads == [
        "playwright install chromium",
        "python3 -m playwright install chromium",
        "rm -f -r /tmp_workspace/tmp",
        "sleep 2",
        "export SLACK_FIXTURES=/tmp_workspace/tmp/messages.json && python3 /tmp_workspace/mock_services/slack/server.py",
    ]


def test_offline_warmup_still_runs_non_installers_fail_closed(tmp_path):
    from multivac_rsi.compute.containers import ContainerCommandError, LeaseContainers

    runner_module = _runner_module()
    source, _ = _source(tmp_path)

    def failing_call(capability_id, **arguments):
        return {"exit_code": 1, "stdout": "", "stderr": "playwright failed", "timed_out": False}

    runner = runner_module.WildClawOpenClawRunner(
        runner_module.RunnerSettings(image="img@sha256:" + "0" * 64, proxy_advertise_host="control.test"),
        source_root=source,
        containers=LeaseContainers(failing_call, label="test"),
    )
    for cmd in ("playwright install chromium", "./local_setup.sh", "python3 /tmp_workspace/server.py &"):
        with pytest.raises(ContainerCommandError):
            runner._run_warmup("target", SimpleNamespace(env_names=(), warmup=(cmd,)), secrets=())

    def timeout_call(capability_id, **arguments):
        return {"exit_code": 124, "stdout": "", "stderr": "", "timed_out": True}

    runner_timeout = runner_module.WildClawOpenClawRunner(
        runner_module.RunnerSettings(image="img@sha256:" + "0" * 64, proxy_advertise_host="control.test"),
        source_root=source,
        containers=LeaseContainers(timeout_call, label="test"),
    )
    with pytest.raises(ContainerCommandError):
        runner_timeout._run_warmup(
            "target",
            SimpleNamespace(env_names=(), warmup=("playwright install chromium",)),
            secrets=(),
        )


def test_online_warmup_runs_package_installs_when_egress_is_configured(tmp_path):
    from multivac_rsi.compute.containers import LeaseContainers

    runner_module = _runner_module()
    source, _ = _source(tmp_path)
    calls = []

    def call(capability_id, **arguments):
        calls.append((capability_id, arguments))
        return {"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}

    runner = runner_module.WildClawOpenClawRunner(
        runner_module.RunnerSettings(
            image="img@sha256:" + "0" * 64,
            proxy_advertise_host="control.test",
            egress={"proxy": "http://192.0.2.10:3128"},
        ),
        source_root=source,
        containers=LeaseContainers(call, label="test"),
    )
    warmup = (
        "npm install -g agent-browser",
        "~/miniconda3/envs/eval/bin/pip install numpy==1.26.4 opencv-python==4.9.0.80",
        "apt-get update && apt-get install -y ffmpeg",
        "playwright install chromium",
    )
    skipped = runner._run_warmup("target", SimpleNamespace(env_names=(), warmup=warmup), secrets=())
    assert skipped == ()
    exec_calls = [args for cap, args in calls if cap == "compute.container.exec"]
    assert [args["argv"][-1] for args in exec_calls] == list(warmup)

    from multivac_rsi.compute.containers import ContainerCommandError

    failing_runner = runner_module.WildClawOpenClawRunner(
        runner_module.RunnerSettings(
            image="img@sha256:" + "0" * 64,
            proxy_advertise_host="control.test",
            egress={"proxy": "http://192.0.2.10:3128"},
        ),
        source_root=source,
        containers=LeaseContainers(
            lambda cap, **args: {"exit_code": 1, "stdout": "", "stderr": "pip failed", "timed_out": False},
            label="test",
        ),
    )
    with pytest.raises(ContainerCommandError):
        failing_runner._run_warmup(
            "target",
            SimpleNamespace(env_names=(), warmup=("npm install -g agent-browser",)),
            secrets=(),
        )


def test_offline_package_install_predicate_edge_cases():
    runner_module = _runner_module()
    pred = runner_module.is_offline_package_install_warmup

    should_skip = (
        "  pip install requests",
        "PIP_NO_CACHE_DIR=1 ~/miniconda3/envs/eval/bin/pip install numpy==1.26.4 opencv-python==4.9.0.80",
        "/usr/local/bin/npm install -g agent-browser",
        "/opt/conda/bin/python3 -m pip install ortools>=9.0",
        "cd /tmp_workspace && npm install -g agent-browser",
        "apt-get update && apt-get install -y ffmpeg",
        "apt update",
        "apt install poppler-utils -y",
        "pip install -q fastapi uvicorn 2>/dev/null",
    )
    for cmd in should_skip:
        assert pred(cmd), f"expected skip for {cmd!r}"

    must_run = (
        "playwright install chromium",
        "python3 -m playwright install chromium",
        "export CALENDAR_FIXTURES=/tmp_workspace/fixtures/calendar/events.json && python3 /tmp_workspace/mock_services/calendar/server.py &",
        "npm install -g agent-browser &",
        "pip install requests &",
        "make build && pip install foo",
        "cd /tmp_workspace && playwright install chromium",
        "rm -rf /tmp_workspace/fixtures",
        "sleep 3",
        "echo \"pip install foo\"",
    )
    for cmd in must_run:
        assert not pred(cmd), f"must NOT skip {cmd!r}"


def test_skipped_warmup_lines_are_recorded_in_evidence_only_when_present(tmp_path):
    runner_module = _runner_module()
    source, _ = _source(tmp_path)
    runner = runner_module.WildClawOpenClawRunner(
        runner_module.RunnerSettings(image="img@sha256:" + "0" * 64, proxy_advertise_host="control.test"),
        source_root=source,
        containers=object(),
    )
    clean_result = runner_module.TaskResult("task-clean", 1.0, True, 0, False, None, 1.0)
    assert "skipped_warmup" not in clean_result.summary()
    runner._write_evidence(tmp_path / "clean", result=clean_result, transcript_text=None,
                           agent_output=None, gateway_output=None)
    assert not (tmp_path / "clean/warmup-skipped.log").exists()

    skipped = ("npm install -g agent-browser", "apt update")
    skipped_result = runner_module.TaskResult(
        "task-skipped", 1.0, True, 0, False, None, 1.0, skipped_warmup=skipped
    )
    assert skipped_result.summary()["skipped_warmup"] == list(skipped)
    runner._write_evidence(tmp_path / "skipped", result=skipped_result, transcript_text=None,
                           agent_output=None, gateway_output=None)
    assert (tmp_path / "skipped/warmup-skipped.log").read_text(encoding="utf-8") == (
        "npm install -g agent-browser\napt update\n"
    )
