"""Contract tests for the package-local OSWorld harness evaluators.

These tests deliberately use synthetic, instruction-free task fixtures.  They
exercise the frozen profile shape and evaluator wiring without starting a VM or
sending a model request.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.plugin_reference import resolve


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/osworld_harness"


def _adapter_module():
    entry, = resolve("rsiplat.task_evaluations", ("osworld=package:adapters:OsWorldHarnessEvaluation",),
                     package_root=PACKAGE)
    factory = entry.load()
    return __import__(factory.__module__, fromlist=["*"])


def _runner_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".runner")


def _outer_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".outer_harness_evaluation")


def _outer_worker_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".outer_harness_worker")


def _target_harness(path: Path, text: str = "Observe before acting.\n") -> Path:
    path.mkdir(parents=True)
    (path / "AGENTS.md").write_text(text, encoding="utf-8")
    return path


def _outer_harness(path: Path) -> Path:
    return _target_harness(path, "Guide the downstream builder carefully.\n")


def _driver():
    return {
        "kind": "openai_compatible",
        "base_url": "http://gateway.test:3888/v1",
        "model": "deepseek-v4.1-flash",
        "api_key_env": "RSI_TEST_UPSTREAM_KEY",
        "timeout_s": 60,
        "api_protocol": "chat_completions",
        "output_limit_parameter": "max_tokens",
    }


def _transport():
    return {
        "kind": "budgeted_proxy",
        "bounds_plugin": "declared-api-limits",
        "options": {"max_output_tokens": 4096},
        "listen_host": "0.0.0.0",
        "advertise_host": "host.docker.internal",
        "port": 0,
    }


VM_IMAGE = "registry.test/osworld-vm@sha256:" + "1" * 64
ENV_IMAGE = "registry.test/osworld-env@sha256:" + "2" * 64


def _device_options(tmp_path: Path, **overrides):
    """The evaluator's container device: a fake backend selected through the run's resolver."""
    disk = tmp_path / "vms/ubuntu/Ubuntu.qcow2"
    return {"vm_image": VM_IMAGE, "env_image": ENV_IMAGE, "path_to_vm": str(disk),
            "container_compute": {"backend": "fake-container-device", "options": {}},
            "container_unit": {"image": "registry.test/unit@sha256:" + "3" * 64}, **overrides}


def _resolver(devices=("container", "kvm")):
    from rsiplat.compute.backend import Capabilities
    from rsiplat.compute.resolver import ComputeBackendResolver

    created = []

    class Device:
        def __init__(self, **options):
            created.append(options)

        def capabilities(self):
            return Capabilities(name="fake-container-device", devices=frozenset(devices))

    return ComputeBackendResolver({"fake-container-device": Device}), created


def _source_and_profile(tmp_path: Path):
    runner = _runner_module()
    source = tmp_path / "osworld"
    (source / "desktop_env").mkdir(parents=True)
    (source / "desktop_env/__init__.py").write_text("", encoding="utf-8")
    task_path = source / "evaluation_examples/examples/chrome/unit-task.json"
    task_path.parent.mkdir(parents=True)
    raw = json.dumps({
        "id": "unit-task",
        "instruction": "Perform the requested visible UI work.",
        "config": [],
        "evaluator": {},
    }, sort_keys=True).encode("utf-8")
    task_path.write_bytes(raw)
    entry = {
        "category": "chrome",
        "task_id": "unit-task",
        "task_path": "evaluation_examples/examples/chrome/unit-task.json",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    profile = {
        "id": "unit",
        "selection": (entry,),
        "coverage": {"task_count": 1, "category_counts": {"chrome": 1}},
        "upstream_git_commit": "unit-pin",
        "sha256": "a" * 64,
    }
    return runner, source, entry, profile


def test_fixed_profile_has_thirty_balanced_tasks():
    runner = _runner_module()
    profile = runner.load_task_profile("domains_n3_v1")
    assert profile["coverage"]["task_count"] == 30
    assert profile["coverage"]["category_counts"] == {
        "chrome": 3,
        "gimp": 3,
        "libreoffice_calc": 3,
        "libreoffice_impress": 3,
        "libreoffice_writer": 3,
        "multi_apps": 3,
        "os": 3,
        "thunderbird": 3,
        "vlc": 3,
        "vs_code": 3,
    }
    assert len(profile["selection"]) == 30


def test_selected_task_digest_and_metadata_are_verified(tmp_path):
    runner, source, entry, _ = _source_and_profile(tmp_path)
    task = runner.parse_task(source, entry)
    assert task.category == "chrome" and task.task_id == "unit-task"
    path = source / entry["task_path"]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="pinned profile digest"):
        runner.parse_task(source, entry)


def test_target_harness_contract_and_action_translation_are_closed(tmp_path):
    runner = _runner_module()
    harness = _target_harness(tmp_path / "harness")
    assert runner.validate_osworld_harness(harness) == ["AGENTS.md"]
    command, kind = runner._action_to_command({"action": "click", "x": 4, "y": 5}, width=10, height=10)
    assert command == "pyautogui.click(4, 5)" and kind == "click"
    with pytest.raises(runner.ModelRequestFailure, match="invalid_x"):
        runner._action_to_command({"action": "click", "x": -1, "y": 5}, width=10, height=10)
    (harness / "unexpected.txt").write_text("not a harness file\n", encoding="utf-8")
    with pytest.raises(ValueError, match="skills"):
        runner.validate_osworld_harness(harness)


def test_inner_adapter_compares_a_reference_without_task_level_feedback(tmp_path):
    evaluation = _adapter_module()
    runner = _runner_module()
    baseline, candidate = _target_harness(tmp_path / "baseline"), _target_harness(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest" if Path(path) == baseline else "candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.4 if baseline else 0.7
            return [runner.TaskResult("chrome", "unit-task", score, True, 2, 0.1, None)]

    receipt_path = tmp_path / "baseline-receipt.json"
    adapter = evaluation.OsWorldHarnessAdapter(FakeScorer(), fingerprint="inner-fp", split="unit",
                                                baseline_receipt_path=receipt_path)
    adapter.score(baseline, {"split": "unit", "execution_context": {"purpose": "reference",
                  "candidate_sha256": "baseline-digest"}}, run_dir=tmp_path / "reference")
    candidate_receipt = adapter.score(candidate, {"split": "unit", "execution_context": {"purpose": "candidate",
                                      "candidate_sha256": "candidate-digest"}}, run_dir=tmp_path / "candidate-eval")
    assert candidate_receipt.metrics["overall_score_gain"] == pytest.approx(0.3)
    assert "unit-task" not in (tmp_path / "candidate-eval/receipt.json").read_text(encoding="utf-8")


def test_outer_adapter_hides_builder_response_and_compares_outer_profiles(tmp_path):
    outer = _outer_module()
    runner = _runner_module()
    baseline, candidate = _outer_harness(tmp_path / "baseline"), _outer_harness(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline" if Path(path) == baseline else "outer-candidate"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.25 if baseline else 0.5
            return outer.OuterHarnessScore(
                (runner.TaskResult("chrome", "unit-task", score, True, 1, 0.1, None),),
                {"status": "ok", "turn_status": "ok", "generated_harness": {"files": ["AGENTS.md"],
                                                                             "size_bytes": 32},
                 "model_response": "must not reach a receipt"},
            )

    adapter = outer.OsWorldOuterHarnessAdapter(FakeScorer(), fingerprint="outer-fp", split="unit",
                                                baseline_receipt_path=tmp_path / "baseline-receipt.json")
    adapter.score(baseline, {"split": "unit", "execution_context": {"purpose": "reference",
                  "candidate_sha256": "outer-baseline"}}, run_dir=tmp_path / "reference")
    receipt = adapter.score(candidate, {"split": "unit", "execution_context": {"purpose": "candidate",
                            "candidate_sha256": "outer-candidate"}}, run_dir=tmp_path / "candidate-eval")
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.25)
    assert receipt.metadata["builder"] == {"status": "ok", "turn_status": "ok",
                                           "generated_file_count": 1, "generated_size_bytes": 32}
    assert "model_response" not in (tmp_path / "candidate-eval/receipt.json").read_text(encoding="utf-8")


def test_inner_and_outer_plugins_prepare_a_pinned_synthetic_protocol(tmp_path):
    evaluation = _adapter_module()
    outer = _outer_module()
    _, source, _, profile = _source_and_profile(tmp_path)
    seed = _target_harness(tmp_path / "seed")
    run_evaluation = {"split": "unit", "metrics": [{"id": "overall_score", "direction": "maximize"}],
                      "baseline": {"reference_id": "generation_harness"}}
    context = SimpleNamespace(
        sources={"osworld": source, "seed": seed},
        source_pins={"osworld": {"git_commit": "unit-pin"}, "seed": {}},
        package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=run_evaluation))),
    )
    inner = evaluation.OsWorldHarnessEvaluation(source="osworld", split="unit", driver=_driver(),
                                                 driver_transport=_transport(), **_device_options(tmp_path))
    inner.task_profile = profile
    resolver, created = _resolver()
    inner.configure_compute(resolver)
    fields = inner.prepare(context)
    assert fields["adapter"] == "osworld_harness"
    assert fields["evaluator_runtime"]["target_runtime"] == "osworld"
    assert fields["evaluator_runtime"]["fingerprint"].startswith("osworld-harness@sha256:")
    assert fields["evaluator_runtime"]["vm_image"] == VM_IMAGE
    # The unit mounts the VM disk's directory; the run config named the disk once.
    assert created[-1]["host_data_dirs"] == [str(tmp_path / "vms/ubuntu")]

    nested = outer.OsWorldOuterHarnessEvaluation(
        source="osworld", inner_seed_source="seed", split="unit", driver=_driver(), driver_transport=_transport(),
        outer_driver=_driver(), outer_driver_transport=_transport(),
        outer_worker_image="worker@sha256:" + "1" * 64, runtime_source_root=ROOT, **_device_options(tmp_path),
    )
    nested.task_profile = profile
    nested.configure_compute(resolver)
    nested_fields = nested.prepare(context)
    assert nested_fields["adapter"] == "osworld_outer_harness"
    assert nested_fields["evaluator_runtime"]["outer_runtime"] == "dsh"


def test_outer_builder_returns_only_a_target_harness_manifest(tmp_path, monkeypatch):
    worker = _outer_worker_module()
    outer, seed = _outer_harness(tmp_path / "outer"), _target_harness(tmp_path / "seed")
    prompt, credential = tmp_path / "prompt.md", tmp_path / "credential"
    prompt.write_text("Build a target harness.\n", encoding="utf-8")
    secret = "scoped-credential-must-not-escape"
    credential.write_text(secret, encoding="utf-8")

    class FakeHarness:
        def start(self, *, workdir, config):
            self.workdir = Path(workdir)
            assert config["agent_driver"]["api_key_env"] == "RSI_TEST_SCOPED_KEY"

        def run_turn(self, prompt, *, session_id):
            assert prompt == "Build a target harness.\n" and session_id == "one-turn"
            (self.workdir / "self/harness/AGENTS.md").write_text("A fresh visual policy.\n", encoding="utf-8")
            return SimpleNamespace(status="ok", final_response=secret)

        def stop(self):
            pass

    import rsiplat.runner.engines as engines
    monkeypatch.setattr(engines, "DshHarness", FakeHarness)
    config = {
        "schema_version": worker.SCHEMA_VERSION,
        "outer_harness": str(outer), "inner_seed": str(seed), "workdir": str(tmp_path / "work"),
        "output": str(tmp_path / "out"), "prompt": str(prompt), "credential_file": str(credential),
        "driver": {"kind": "openai_compatible", "base_url": "http://proxy.test/v1", "model": "test",
                   "api_key_env": "RSI_TEST_SCOPED_KEY", "timeout_s": 60},
        "session_id": "one-turn",
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert worker._run(config_path) == 0
    manifest = (tmp_path / "out/manifest.json").read_text(encoding="utf-8")
    assert secret not in manifest and "final_response" not in manifest
    assert json.loads(manifest)["generated_harness"]["files"] == ["AGENTS.md"]


def test_osworld_target_runtime_is_not_an_outer_profile_runtime(tmp_path):
    evaluation = _adapter_module()
    with pytest.raises(ValueError, match="target_runtime=osworld"):
        evaluation.OsWorldHarnessEvaluation(source="osworld", split="unit", driver=_driver(),
                                             driver_transport=_transport(), target_runtime="codex",
                                             **_device_options(tmp_path))


def test_the_vm_runs_on_a_container_device_with_kvm_never_the_control_host(tmp_path):
    """Refused at prepare -- before any source, proxy or lease -- when the device lacks KVM."""
    from rsiplat.compute.devices import DeviceRequirementError

    evaluation = _adapter_module()
    plugin = evaluation.OsWorldHarnessEvaluation(source="osworld", split="unit", driver=_driver(),
                                                  driver_transport=_transport(), **_device_options(tmp_path))
    assert not hasattr(plugin, "validate_backend")  # nothing is checked on the control host
    resolver, _ = _resolver(devices=("container",))
    plugin.configure_compute(resolver)
    context = SimpleNamespace(sources={}, source_pins={})
    with pytest.raises(DeviceRequirementError, match="fake-container-device.*device kvm"):
        plugin.prepare(context)
    with pytest.raises(ValueError, match="mem_gb"):
        evaluation.OsWorldHarnessEvaluation(source="osworld", split="unit", driver=_driver(),
                                             driver_transport=_transport(),
                                             **_device_options(tmp_path, container_unit={"image": "u", "mem_gb": 8}))
    with pytest.raises(ValueError, match="provider_name=docker"):
        evaluation.OsWorldHarnessEvaluation(source="osworld", split="unit", driver=_driver(),
                                             driver_transport=_transport(),
                                             **_device_options(tmp_path, provider_name="aws"))


class _RecordingDevice:
    """``compute.container.*`` as the platform's LeaseContainers sends them, answered in memory."""

    def __init__(self, tmp_path: Path, *, loop_stdout: str):
        self.calls: list[tuple[str, dict]] = []
        self.loop_stdout = loop_stdout
        self.tmp_path = tmp_path

    def __call__(self, capability_id, **arguments):
        self.calls.append((capability_id, arguments))
        if capability_id == "compute.container.exec" and arguments["argv"][:2] == ["python3", "/opt/rsi-osworld/unit_loop.py"]:
            return {"exit_code": 0, "stdout": self.loop_stdout, "stderr": "upstream log text"}
        if capability_id == "compute.container.copy_out":
            Path(arguments["dst"]).write_bytes(b"\x89PNG fake")
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    def named(self, capability_id):
        return [arguments for called, arguments in self.calls if called == capability_id]


def test_a_task_runs_in_a_fresh_vm_container_beside_the_loop(tmp_path):
    from rsiplat.compute.containers import LeaseContainers

    runner, source, entry, _ = _source_and_profile(tmp_path)
    task = runner.parse_task(source, entry)
    settings = runner.RunnerSettings(vm_image=VM_IMAGE, env_image=ENV_IMAGE, path_to_vm="/data/vms/Ubuntu.qcow2")
    line = runner.RESULT_MARKER + json.dumps({"score": 0.0, "scored": True, "steps": 1, "error": None,
                                              "timings": {"vm_ready_s": 41.5, "first_screenshot_s": 60.0}})
    device = _RecordingDevice(tmp_path, loop_stdout="noise\n" + line + "\n")
    boxes = LeaseContainers(device, label="osworld")
    unit = runner.OsWorldUnitRunner(settings, source_root=source, containers=boxes)
    with unit.loop() as loop:
        result = unit.run_task(loop, task, harness="Observe before acting.",
                               scripted_actions=[{"action": "click", "x": 3, "y": 4}],
                               screenshot_to=tmp_path / "first.png")
    assert (result.score, result.scored, result.steps, result.error) == (0.0, True, 1, None)
    assert unit.timings[-1]["vm_ready_s"] == 41.5
    runs = device.named("compute.container.run")
    loop_run, vm_run = runs
    assert loop_run["image"] == ENV_IMAGE and loop_run["network"] == "default" and not loop_run["devices"]
    # The VM joins the loop's network namespace: its ports are the loop's localhost.
    assert vm_run["image"] == VM_IMAGE and vm_run["network"] == "container:" + loop_run["name"]
    assert vm_run["devices"] == ["kvm"]
    assert vm_run["mounts"] == [{"src": "/data/vms/Ubuntu.qcow2", "dst": "/System.qcow2", "read_only": True}]
    assert vm_run["env"]["NETWORK"] == "user" and vm_run["env"]["USER_PORTS"] == "5000,9222,8080"
    copied = [arguments["dst"] for arguments in device.named("compute.container.copy_in")]
    assert copied == ["/opt/rsi-osworld/source/desktop_env", "/opt/rsi-osworld/unit_loop.py"]
    removed = [arguments["name"] for arguments in device.named("compute.container.remove")]
    assert removed == [vm_run["name"], loop_run["name"]] and not boxes.started
    request = json.loads(next(arguments["input_text"] for arguments in device.named("compute.container.exec")
                              if arguments["argv"][-1].endswith("/request.json")))
    assert request["model"] is None and request["scripted_actions"] == [{"action": "click", "x": 3, "y": 4}]
    assert (tmp_path / "first.png").read_bytes().startswith(b"\x89PNG")


def test_a_scored_task_reaches_the_model_only_through_the_loop_relay(tmp_path):
    from rsiplat.compute.containers import LeaseContainers

    runner, source, entry, _ = _source_and_profile(tmp_path)
    task = runner.parse_task(source, entry)
    settings = runner.RunnerSettings(vm_image=VM_IMAGE, env_image=ENV_IMAGE, path_to_vm="/data/vms/Ubuntu.qcow2")
    device = _RecordingDevice(tmp_path, loop_stdout="no result line")
    endpoint = runner.DriverEndpoint("http://control.test:1/v1", "scoped-key-value", "m", 60, scope_id="s",
                                     transport="shared_file", bridge_root="/workspace/mount_space/bridge-1")
    unit = runner.OsWorldUnitRunner(settings, source_root=source, containers=LeaseContainers(device, label="t"))
    harness = _target_harness(tmp_path / "harness")
    results = unit.evaluate(harness, [task], endpoint)
    assert results[0].error == "loop_result_missing" and not results[0].scored
    loop_run = device.named("compute.container.run")[0]
    assert loop_run["mounts"] == [{"src": "/workspace/mount_space/bridge-1", "dst": "/run/rsi-osworld-bridge"}]
    request = json.loads(next(arguments["input_text"] for arguments in device.named("compute.container.exec")
                              if arguments["argv"][-1].endswith("/request.json")))
    assert request["model"]["base_url"] == "http://127.0.0.1:18790/v1" and request["scripted_actions"] is None
    # The scoped key travels only on exec stdin, never in an argv.
    assert all("scoped-key-value" not in " ".join(map(str, arguments.get("argv", ())))
               for _, arguments in device.calls)
    assert not device.named("compute.container.copy_out")  # no screenshot leaves a scored task


def test_the_unit_loop_attaches_to_the_sibling_vm_and_reports_structure_only():
    loop = importlib.import_module(_adapter_module().__package__ + ".unit_loop")
    provider = loop.AttachedProvider(ready_timeout_s=1)
    assert provider.get_ip_address("attached") == "localhost:5000:9222:8006:8080"
    with pytest.raises(loop.LoopError, match="vm_reuse_refused"):
        provider.revert_to_snapshot("attached", "init_state")
    runner = _runner_module()
    parsed = runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(
        {"score": 1, "scored": True, "steps": 2, "error": None, "timings": {"x": 1}, "instruction": "dropped"}))
    assert parsed == {"score": 1.0, "scored": True, "steps": 2, "error": None, "timings": {"x": 1.0}}
    with pytest.raises(runner.OsWorldRunnerError, match="loop_result_invalid"):
        runner.parse_loop_result(loop.RESULT_MARKER + json.dumps({"score": True, "scored": True, "steps": 0}))
