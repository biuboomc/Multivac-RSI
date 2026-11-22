"""Contract tests for the package-local OSWorld harness evaluators.

These tests deliberately use synthetic, instruction-free task fixtures.  They
exercise the frozen profile shape and evaluator wiring without starting a VM or
sending a model request.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import inspect
import pathlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.plugin_reference import resolve


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/osworld_harness"


def _adapter_module():
    entry, = resolve("multivac_rsi.task_evaluations", ("osworld=package:adapters:OsWorldHarnessEvaluation",),
                     package_root=PACKAGE)
    factory = entry.load()
    return __import__(factory.__module__, fromlist=["*"])


def _runner_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".runner")


def _outer_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".outer_harness_evaluation")


def _serving_module():
    module = _adapter_module()
    return importlib.import_module(module.__package__ + ".target_serving")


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
    from multivac_rsi.compute.backend import Capabilities
    from multivac_rsi.compute.resolver import ComputeBackendResolver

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


def _task_record(round_dir, task_id, score, *, scored=True, domain="chrome"):
    """One task's record where a round leaves it, so the arms can be paired."""
    runner = _runner_module()
    task = Path(round_dir) / ("task-" + task_id)
    task.mkdir(parents=True, exist_ok=True)
    (task / runner.TASK_RECORD_FILE).write_text(json.dumps(
        {"schema_version": runner.TASK_RECORD_SCHEMA, "task_id": task_id, "score": score,
         "scored": scored, "domain": domain}), encoding="utf-8")
    return Path(round_dir)


def test_inner_adapter_compares_a_reference_without_task_level_feedback(tmp_path):
    evaluation = _adapter_module()
    runner = _runner_module()
    baseline, candidate = _target_harness(tmp_path / "baseline"), _target_harness(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest" if Path(path) == baseline else "candidate-digest"

        def __call__(self, path, *, baseline, run_dir, split):
            assert split == "unit"
            score = 0.4 if baseline else 0.7
            _task_record(run_dir, "unit-task", score)
            return [runner.TaskResult("chrome", "unit-task", score, True, 2, 0.1, None)]

    receipt_path = tmp_path / "baseline-receipt.json"
    adapter = evaluation.OsWorldHarnessAdapter(FakeScorer(), fingerprint="inner-fp", splits=("unit",),
                                                gate_split="unit", baseline_receipt_path=receipt_path)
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
            _task_record(Path(run_dir) / "target_evaluation", "unit-task", score)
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
    inner = evaluation.OsWorldHarnessEvaluation(source="osworld", split="domains_n3_v1", driver=_driver(),
                                                 driver_transport=_transport(), **_device_options(tmp_path))
    inner.split = "unit"
    inner.task_sets = _serving_module().TaskSets({"unit": profile}, gate="unit")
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

    import multivac_rsi.runner.engines as engines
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
        evaluation.OsWorldHarnessEvaluation(source="osworld", split="domains_n3_v1", driver=_driver(),
                                             driver_transport=_transport(), target_runtime="codex",
                                             **_device_options(tmp_path))


def test_the_vm_runs_on_a_container_device_with_kvm_never_the_control_host(tmp_path):
    """Refused at prepare -- before any source, proxy or lease -- when the device lacks KVM."""
    from multivac_rsi.compute.devices import DeviceRequirementError

    evaluation = _adapter_module()
    plugin = evaluation.OsWorldHarnessEvaluation(source="osworld", split="domains_n3_v1", driver=_driver(),
                                                  driver_transport=_transport(), **_device_options(tmp_path))
    assert not hasattr(plugin, "validate_backend")  # nothing is checked on the control host
    resolver, _ = _resolver(devices=("container",))
    plugin.configure_compute(resolver)
    context = SimpleNamespace(sources={}, source_pins={})
    with pytest.raises(DeviceRequirementError, match="fake-container-device.*device kvm"):
        plugin.prepare(context)
    with pytest.raises(ValueError, match="mem_gb"):
        evaluation.OsWorldHarnessEvaluation(source="osworld", split="domains_n3_v1", driver=_driver(),
                                             driver_transport=_transport(),
                                             **_device_options(tmp_path, container_unit={"image": "u", "mem_gb": 8}))
    with pytest.raises(ValueError, match="provider_name=docker"):
        evaluation.OsWorldHarnessEvaluation(source="osworld", split="domains_n3_v1", driver=_driver(),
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
    from multivac_rsi.compute.containers import LeaseContainers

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
    # The loop checks screenshots against the endpoint bound's own image limit.
    from multivac_rsi.declared_driver_bounds import MAX_INLINE_IMAGE_BYTES
    assert request["screenshot_limits"] == {"max_bytes": MAX_INLINE_IMAGE_BYTES}
    assert (tmp_path / "first.png").read_bytes().startswith(b"\x89PNG")


def test_a_scored_task_reaches_the_model_only_through_the_loop_relay(tmp_path):
    from multivac_rsi.compute.containers import LeaseContainers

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
    assert parsed == {"score": 1.0, "scored": True, "steps": 2, "invalid_replies": 0, "error": None,
                      "screenshot_invalid": None, "timings": {"x": 1.0}, "action_kinds": {},
                      "artifacts": {"files": [], "count": 0, "bytes": 0, "truncated": False},
                      # A loop that was not asked for a trajectory reports none; one that
                      # was reports counts only, never a prompt or a reply.
                      "trajectory": {},
                      # An endpoint that reported no usage leaves the tally empty; it
                      # is attribution and never ends a task.
                      "tokens": {}}
    assert runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(
        {"score": 0, "scored": True, "steps": 1, "invalid_replies": 3, "error": None}))["invalid_replies"] == 3
    with pytest.raises(runner.OsWorldRunnerError, match="loop_result_invalid"):
        runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(
            {"score": 0, "scored": True, "steps": 1, "invalid_replies": -1, "error": None}))
    with pytest.raises(runner.OsWorldRunnerError, match="loop_result_invalid"):
        runner.parse_loop_result(loop.RESULT_MARKER + json.dumps({"score": True, "scored": True, "steps": 0}))


# ----------------------------------------------- invalid model replies (upstream semantics)
# Reply shapes seen from the run-c target model (deepseek-v4.1-flash) with the
# loop's own prompt; the contents are synthetic, only the shapes are real.
_BARE = '{"action": "wait"}'
_TWO_CONCATENATED = '{"action": "click", "x": 3, "y": 4}{"action": "done"}'
_MARKUP_WRAPPED = "<answer>\nclick the address bar, then wait for the page\n</answer>"
_FENCED_WITH_PROSE = 'I will open the menu.\n```json\n{"action": "click", "x": 3, "y": 4}\n```\nThen wait.'


def _loop_module():
    return importlib.import_module(_adapter_module().__package__ + ".unit_loop")


def test_reply_parsing_follows_upstream_parse_actions_from_string():
    loop = _loop_module()
    assert loop.extract_actions(_BARE) == [{"action": "wait"}]
    assert loop.extract_actions(_FENCED_WITH_PROSE) == [{"action": "click", "x": 3, "y": 4}]
    assert loop.extract_actions('```JSON\n{"action": "done"}\n```') == [{"action": "done"}]
    assert loop.extract_actions('a\n```json\n{"action": "wait"}\n```\nb\n```json\n{"action": "done"}\n```') == [
        {"action": "wait"}, {"action": "done"}]
    assert loop.extract_actions('```\n{"action": "wait"}\n```') == [{"action": "wait"}]
    assert loop.extract_actions(" DONE\n") == [{"action": "done"}]
    for reply in (_TWO_CONCATENATED, _MARKUP_WRAPPED, "", '[{"action": "wait"}]', "```json\nnot json\n```"):
        with pytest.raises(loop.ModelResponseInvalid, match="model_response_invalid"):
            loop.extract_actions(reply)
    assert issubclass(loop.ModelResponseInvalid, loop.ModelRequestFailure)


def test_key_names_are_case_insensitive_like_upstream():
    loop = _loop_module()
    assert loop.action_to_command({"action": "hotkey", "keys": ["Ctrl", "L"]}, width=10, height=10) == (
        "pyautogui.hotkey('ctrl', 'l')", "hotkey")
    assert loop.action_to_command({"action": "press", "key": "Enter"}, width=10, height=10)[0] == (
        "pyautogui.press('enter', presses=1)")
    for keys in (["ctrl", "a b"], [], ["a"] * 5, "ctrl"):
        with pytest.raises(loop.ModelResponseInvalid, match="model_action_invalid_hotkey"):
            loop.action_to_command({"action": "hotkey", "keys": keys}, width=10, height=10)


_SHOT = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


class _FakeController:
    def __init__(self):
        self.retakes = []  # what each get_screenshot() returns, in order; then a valid shot
        self.calls = 0

    def get_screenshot(self):
        self.calls += 1
        shot = self.retakes.pop(0) if self.retakes else _SHOT
        if isinstance(shot, Exception):
            raise shot
        return shot


class _FakeDesktopEnv:
    executed: list = []
    first_shot: object = _SHOT
    controller = None

    def __init__(self, **kwargs):
        self.controller = _FakeDesktopEnv.controller

    def reset(self, task):
        return {"screenshot": _FakeDesktopEnv.first_shot}

    def step(self, command, pause=0):
        _FakeDesktopEnv.executed.append(command)
        return {"screenshot": _SHOT}, 0, command == "DONE", {}

    def evaluate(self):
        return 1.0

    def close(self):
        pass


def _run_loop(tmp_path, monkeypatch, replies, **request):
    import sys
    import types

    loop = _loop_module()
    package = types.ModuleType("desktop_env")
    upstream = types.ModuleType("desktop_env.desktop_env")
    upstream.DesktopEnv = globals()["_FakeDesktopEnv"]
    package.desktop_env = upstream
    monkeypatch.setitem(sys.modules, "desktop_env", package)
    monkeypatch.setitem(sys.modules, "desktop_env.desktop_env", upstream)
    pending, asked = list(replies), []

    class _Response:
        def __init__(self, text):
            self._body = json.dumps({"choices": [{"message": {"content": text}}]}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self._body

    class _Opener:
        def open(self, request, timeout):
            asked.append(json.loads(request.data)["messages"][1]["content"][0]["text"].rsplit(": ", 1)[1])
            return _Response(pending.pop(0))

    monkeypatch.setattr(loop, "build_opener", lambda *handlers: _Opener())
    monkeypatch.setattr(loop, "SCREENSHOT_RETAKE_WAIT_S", 0)
    _FakeDesktopEnv.executed = []
    _FakeDesktopEnv.first_shot = request.pop("first_shot", _SHOT)
    _FakeDesktopEnv.controller = _FakeController()
    _FakeDesktopEnv.controller.retakes = list(request.pop("retakes", []))
    task = tmp_path / "task.json"
    task.write_text(json.dumps({"instruction": "synthetic"}), encoding="utf-8")
    full = {"screen_width": 100, "screen_height": 100, "max_steps": 15, "action_pause_s": 0, "task_timeout_s": 60,
            "task_path": str(task), "harness": "", "model_max_tokens": 64, "source_root": str(tmp_path),
            "vm_ready_timeout_s": 1, "cache_dir": str(tmp_path / "cache"),
            "model": {"model": "m", "base_url": "http://127.0.0.1:1/v1", "api_key": "k", "timeout_s": 5}}
    full.update(request)
    return loop.run(full), list(_FakeDesktopEnv.executed), asked


def test_an_invalid_reply_spends_the_step_and_the_model_is_asked_again(tmp_path, monkeypatch):
    result, executed, asked = _run_loop(
        tmp_path, monkeypatch, [_MARKUP_WRAPPED, _TWO_CONCATENATED, _FENCED_WITH_PROSE, "DONE"])
    assert result["error"] is None and result["scored"] and result["score"] == 1.0
    assert result["invalid_replies"] == 2 and result["steps"] == 2
    assert executed == ["pyautogui.click(3, 4)", "DONE"]
    assert asked == ["none", "invalid", "invalid, invalid", "invalid, invalid, click"]


def test_invalid_replies_never_outlast_max_steps(tmp_path, monkeypatch):
    result, executed, _ = _run_loop(tmp_path, monkeypatch, [_MARKUP_WRAPPED] * 3, max_steps=3)
    assert result["error"] is None and result["scored"]
    assert (result["steps"], result["invalid_replies"], executed) == (0, 3, [])


def test_one_bad_action_in_a_reply_executes_none_of_it(tmp_path, monkeypatch):
    reply = '```json\n{"action": "click", "x": 3, "y": 4}\n```\n```json\n{"action": "hotkey", "keys": []}\n```'
    result, executed, _ = _run_loop(tmp_path, monkeypatch, [reply, "DONE"])
    assert (result["invalid_replies"], executed) == (1, ["DONE"])


def test_max_invalid_replies_bounds_the_retries_and_the_task_is_still_graded(tmp_path, monkeypatch):
    result, executed, _ = _run_loop(tmp_path, monkeypatch, [_MARKUP_WRAPPED], max_invalid_replies=0)
    assert result["error"] == "model_response_invalid" and result["scored"]
    assert (result["invalid_replies"], executed) == (1, [])
    result, _, _ = _run_loop(tmp_path, monkeypatch, [_BARE, "x", "x", "x"], max_invalid_replies=2)
    assert result["error"] == "model_response_invalid" and result["invalid_replies"] == 3 and result["steps"] == 1


# ----------------------------------------------- screenshots the endpoint would refuse
@pytest.mark.parametrize("data, problem", [
    (b"", "empty"), (None, "empty"), ("text", "empty"),
    (b"\xff\xd8\xff\xe0 jpeg", "signature"), (b"png", "signature"),
    (_SHOT + b"\x00" * 100, "size"),
])
def test_a_screenshot_check_names_the_failed_check(data, problem):
    loop = _loop_module()
    assert loop.screenshot_problem(data, max_bytes=64) == problem
    assert loop.screenshot_problem(_SHOT, max_bytes=64) is None


def test_an_invalid_screenshot_is_retaken_before_the_model_is_asked(tmp_path, monkeypatch):
    result, executed, asked = _run_loop(tmp_path, monkeypatch, ["DONE"], first_shot=b"", retakes=[b"\x00" * 8])
    assert result["error"] is None and result["scored"] and executed == ["DONE"]
    assert _FakeDesktopEnv.controller.calls == 2 and asked == ["none"]
    assert "screenshot_invalid" not in result


def test_a_screenshot_still_invalid_after_two_retakes_ends_the_task_without_a_model_call(tmp_path, monkeypatch):
    bad = b"\xff\xd8\xff\xe0" + b"\x00" * 40
    result, executed, asked = _run_loop(tmp_path, monkeypatch, [], first_shot=b"",
                                        retakes=[RuntimeError("vm"), bad])
    assert result["error"] == "screenshot_invalid" and result["scored"] and result["score"] == 1.0
    assert (executed, asked, _FakeDesktopEnv.controller.calls) == ([], [], 2)
    assert result["screenshot_invalid"] == {"check": "signature", "bytes": 44, "head": bad[:8].hex()}


def test_a_screenshot_over_the_adapter_limit_is_refused_by_size(tmp_path, monkeypatch):
    big = _SHOT + b"\x00" * 200
    result, _, asked = _run_loop(tmp_path, monkeypatch, [], first_shot=big, retakes=[big, big],
                                 screenshot_limits={"max_bytes": 100})
    assert result["error"] == "screenshot_invalid" and asked == []
    assert result["screenshot_invalid"] == {"check": "size", "bytes": len(big), "head": _SHOT[:8].hex()}
    loop, runner = _loop_module(), _runner_module()
    parsed = runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(result))
    assert parsed["error"] == "screenshot_invalid" and parsed["screenshot_invalid"] == result["screenshot_invalid"]


@pytest.mark.parametrize("facts", [
    {"check": "size", "bytes": 1}, {"check": "other", "bytes": 1, "head": "00"},
    {"check": "size", "bytes": -1, "head": "00"}, {"check": "size", "bytes": 1, "head": "zz"},
    {"check": "size", "bytes": 1, "head": "00" * 9}, {"check": "size", "bytes": True, "head": "00"}, "size",
])
def test_malformed_screenshot_facts_are_refused(facts):
    loop, runner = _loop_module(), _runner_module()
    with pytest.raises(runner.OsWorldRunnerError, match="loop_result_invalid"):
        runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(
            {"score": 0, "scored": True, "steps": 0, "error": "screenshot_invalid", "screenshot_invalid": facts}))


def test_max_invalid_replies_is_an_adapter_option_with_the_upstream_default():
    runner = _runner_module()
    settings = dict(vm_image="vm:1", env_image="env:1", path_to_vm="/System.qcow2")
    assert runner.RunnerSettings(**settings).max_invalid_replies is None
    assert runner.RunnerSettings(**settings).protocol()["max_invalid_replies"] is None
    assert runner.RunnerSettings(**settings, max_invalid_replies=0).max_invalid_replies == 0
    for bad in (-1, 16, True, 1.0):
        with pytest.raises(ValueError, match="max_invalid_replies"):
            runner.RunnerSettings(**settings, max_invalid_replies=bad)


# ------------------------------------------------------------------ declared egress
_EGRESS = {"proxy": "http://192.0.2.10:3128"}


def test_egress_reaches_the_loop_container_and_the_vm_guest_only(tmp_path):
    from multivac_rsi.compute.containers import LeaseContainers

    runner, source, entry, _ = _source_and_profile(tmp_path)
    task = runner.parse_task(source, entry)
    settings = runner.RunnerSettings(vm_image=VM_IMAGE, env_image=ENV_IMAGE, path_to_vm="/data/vms/Ubuntu.qcow2",
                                     egress=_EGRESS)
    device = _RecordingDevice(tmp_path, loop_stdout="no result line")
    endpoint = runner.DriverEndpoint("http://control.test:1/v1", "scoped-key-value", "m", 60, scope_id="s",
                                     transport="tcp")
    unit = runner.OsWorldUnitRunner(settings, source_root=source, containers=LeaseContainers(device, label="t"))
    unit.evaluate(_target_harness(tmp_path / "harness"), [task], endpoint)
    loop_run, vm_run = device.named("compute.container.run")
    assert loop_run["env"]["HTTPS_PROXY"] == "http://192.0.2.10:3128"
    # The model endpoint is never reached through the egress proxy.
    assert "control.test" in loop_run["env"]["NO_PROXY"].split(",")
    assert not any("proxy" in key.lower() for key in vm_run["env"])  # QEMU itself needs none
    request = json.loads(next(arguments["input_text"] for arguments in device.named("compute.container.exec")
                              if arguments["argv"][-1].endswith("/request.json")))
    assert request["guest_proxy"]["https_proxy"] == "http://192.0.2.10:3128"
    assert "192.0.2.10" not in json.dumps(settings.protocol())
    assert settings.protocol()["egress"]["enabled"] is True


def test_without_egress_nothing_carries_a_proxy(tmp_path):
    from multivac_rsi.compute.containers import LeaseContainers

    runner, source, entry, _ = _source_and_profile(tmp_path)
    task = runner.parse_task(source, entry)
    settings = runner.RunnerSettings(vm_image=VM_IMAGE, env_image=ENV_IMAGE, path_to_vm="/data/vms/Ubuntu.qcow2")
    device = _RecordingDevice(tmp_path, loop_stdout="no result line")
    unit = runner.OsWorldUnitRunner(settings, source_root=source, containers=LeaseContainers(device, label="t"))
    with unit.loop() as loop:
        unit.run_task(loop, task, harness="h", scripted_actions=[{"action": "done"}])
    for arguments in device.named("compute.container.run"):
        assert not any("proxy" in key.lower() for key in arguments.get("env", {}))
    request = json.loads(next(arguments["input_text"] for arguments in device.named("compute.container.exec")
                              if arguments["argv"][-1].endswith("/request.json")))
    assert request["guest_proxy"] is None and settings.protocol()["egress"] is None


def test_the_guest_gets_the_proxy_before_task_setup(tmp_path, monkeypatch):
    seen = []
    loop = _loop_module()

    def guest_execute(environment, script, timeout_s=90.0):
        seen.append(script)
        return "RSI_GUEST_EGRESS 200\n"

    monkeypatch.setattr(loop, "guest_execute", guest_execute)

    class _Env(_FakeDesktopEnv):
        def __init__(self, **kwargs):
            self.controller = SimpleNamespace(http_server="http://localhost:5000")

        def reset(self, task):
            seen.append("reset")
            return super().reset(task)

    monkeypatch.setattr(sys.modules[__name__], "_FakeDesktopEnv", _Env)
    result, _, _ = _run_loop(tmp_path, monkeypatch, ["DONE"],
                             guest_proxy={"https_proxy": "http://192.0.2.10:3128"})
    assert seen[1] == "reset" and "export https_proxy='http://192.0.2.10:3128'" in seen[0]
    assert "~/.bashrc" in seen[0] and "pip.conf" in seen[0]
    assert result["timings"]["guest_egress_status"] == 200.0


def test_guest_commands_go_to_the_vm_servers_execute_endpoint(monkeypatch):
    loop = _loop_module()
    sent = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"output": "RSI_GUEST_EGRESS 200\n", "returncode": 0}).encode()

    class _Opener:
        def open(self, request, timeout):
            sent.append((request.full_url, json.loads(request.data)))
            return _Response()

    monkeypatch.setattr(loop, "build_opener", lambda *handlers: _Opener())
    environment = SimpleNamespace(controller=SimpleNamespace(http_server="http://localhost:5000"))
    assert loop.configure_guest_proxy(environment, {"https_proxy": "http://192.0.2.10:3128"}) == 200.0
    (url, body), = sent
    assert url == "http://localhost:5000/execute" and body["shell"] is False and body["command"][:2] == ["bash", "-c"]


# ------------------------------------------- one per-task record for every scored task
def _loop_line(runner, **fields):
    """The loop's result line as a finished task prints it."""
    value = {"score": 0.0, "scored": True, "steps": 2, "error": None, "invalid_replies": 0,
             "timings": {"vm_ready_s": 41.5, "evaluated_s": 120.0},
             "action_kinds": {"click": 1, "done": 1},
             "artifacts": {"files": [{"path": "unit-task/result.txt", "bytes": 12, "sha256": "a" * 64}],
                           "count": 1, "bytes": 12, "truncated": False}}
    value.update(fields)
    return runner.RESULT_MARKER + json.dumps(value)


def _unit(tmp_path, device):
    from multivac_rsi.compute.containers import LeaseContainers

    runner, source, entry, _ = _source_and_profile(tmp_path)
    settings = runner.RunnerSettings(vm_image=VM_IMAGE, env_image=ENV_IMAGE, path_to_vm="/data/vms/Ubuntu.qcow2")
    unit = runner.OsWorldUnitRunner(settings, source_root=source, containers=LeaseContainers(device, label="t"))
    endpoint = runner.DriverEndpoint("http://control.test:1/v1", "scoped-key-value", "m", 60, scope_id="s",
                                     transport="shared_file", bridge_root="/workspace/mount_space/bridge-1")
    return runner, unit, runner.parse_task(source, entry), endpoint


def test_each_task_of_a_round_leaves_its_own_record(tmp_path):
    """Which task changed between two rounds is knowable only from these records.

    The gate decides on one task of thirty; a round that keeps just its
    aggregate cannot say which task that was, nor attribute an agent error.
    """
    device = _RecordingDevice(tmp_path, loop_stdout="noise\n" + _loop_line(_runner_module(), score=1.0))
    runner, unit, task, endpoint = _unit(tmp_path, device)
    round_dir = tmp_path / "evaluation_runs/att-0000000000"
    results = unit.evaluate(_target_harness(tmp_path / "harness"), [task], endpoint, record_dir=round_dir)
    assert (results[0].score, results[0].scored, results[0].timed_out) == (1.0, True, False)
    assert results[0].action_kinds == {"click": 1, "done": 1}
    text = (round_dir / "task-chrome-unit-task/result.json").read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["schema_version"] == runner.TASK_RECORD_SCHEMA
    assert (record["domain"], record["task_id"]) == ("chrome", "unit-task")
    assert (record["score"], record["scored"], record["error"], record["timed_out"]) == (1.0, True, None, False)
    assert (record["steps"], record["invalid_replies"]) == (2, 0)
    assert record["action_kinds"] == {"click": 1, "done": 1}
    assert record["timings"]["vm_ready_s"] == 41.5 and record["elapsed_s"] >= 0.0
    assert record["artifacts"] == {"files": [{"path": "unit-task/result.txt", "bytes": 12, "sha256": "a" * 64}],
                                   "count": 1, "bytes": 12, "truncated": False}
    assert (unit.records_written, unit.records_failed) == (1, 0)
    # References and scalars only: no instruction, no screenshot, no cached file.
    assert "Perform the requested visible UI work" not in text
    assert not device.named("compute.container.copy_out")


def test_a_task_that_scored_nothing_is_recorded_with_why(tmp_path):
    """A silent zero is the case attribution needs most."""
    device = _RecordingDevice(tmp_path, loop_stdout="no result line")
    runner, unit, task, endpoint = _unit(tmp_path, device)
    round_dir = tmp_path / "round"
    results = unit.evaluate(_target_harness(tmp_path / "harness"), [task], endpoint, record_dir=round_dir)
    record = json.loads((round_dir / "task-chrome-unit-task/result.json").read_text(encoding="utf-8"))
    assert results[0].error == "loop_result_missing"
    assert (record["error"], record["scored"], record["score"]) == ("loop_result_missing", False, 0.0)
    assert record["artifacts"] == {"files": [], "count": 0, "bytes": 0, "truncated": False}
    assert record["action_kinds"] == {}


def test_a_task_the_host_cut_off_is_recorded_as_timed_out(tmp_path):
    class _TimingOut(_RecordingDevice):
        def __call__(self, capability_id, **arguments):
            if (capability_id == "compute.container.exec"
                    and arguments["argv"][:2] == ["python3", "/opt/rsi-osworld/unit_loop.py"]):
                self.calls.append((capability_id, arguments))
                return {"exit_code": -1, "stdout": "", "stderr": "", "timed_out": True}
            return super().__call__(capability_id, **arguments)

    device = _TimingOut(tmp_path, loop_stdout="")
    runner, unit, task, endpoint = _unit(tmp_path, device)
    round_dir = tmp_path / "round"
    unit.evaluate(_target_harness(tmp_path / "harness"), [task], endpoint, record_dir=round_dir)
    record = json.loads((round_dir / "task-chrome-unit-task/result.json").read_text(encoding="utf-8"))
    assert (record["error"], record["timed_out"], record["scored"]) == ("task_timeout", True, False)


def test_a_record_that_cannot_be_written_never_fails_its_task(tmp_path):
    device = _RecordingDevice(tmp_path, loop_stdout=_loop_line(_runner_module(), score=1.0))
    runner, unit, task, endpoint = _unit(tmp_path, device)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where a record directory would go\n", encoding="utf-8")
    results = unit.evaluate(_target_harness(tmp_path / "harness"), [task], endpoint, record_dir=blocked)
    assert results[0].score == 1.0 and (unit.records_written, unit.records_failed) == (0, 1)


def test_a_record_is_bounded_and_keeps_its_scalars(tmp_path):
    runner = _runner_module()
    oversized = runner.TaskResult("chrome", "unit-task", 1.0, True, 3, 9.5, None, artifacts={
        "files": [{"path": "f" * 120, "bytes": 1} for _ in range(4000)],
        "count": 4000, "bytes": 4000, "truncated": False})
    directory = tmp_path / "task-chrome-unit-task"
    assert runner.write_task_record(directory, runner.task_record(oversized)) is True
    written = directory / runner.TASK_RECORD_FILE
    assert written.stat().st_size <= runner.MAX_TASK_RECORD_BYTES
    record = json.loads(written.read_text(encoding="utf-8"))
    assert record["score"] == 1.0 and record["steps"] == 3
    assert record["artifacts"]["files"] == [] and record["artifacts"]["truncated"] is True
    assert record["artifacts"]["count"] == 4000


def test_the_scorer_gives_each_round_its_own_record_directory(tmp_path, monkeypatch):
    """The round directory the Host already passes is where the records belong."""
    from contextlib import contextmanager, nullcontext

    evaluation = _adapter_module()
    runner, source, entry, _ = _source_and_profile(tmp_path)
    task = runner.parse_task(source, entry)
    harness = _target_harness(tmp_path / "harness")
    captured = {}

    class _Runner:
        def __init__(self, settings, *, source_root, containers):
            captured["containers"] = containers

        def evaluate(self, candidate, tasks, endpoint, *, record_dir=None):
            captured["record_dir"] = None if record_dir is None else Path(record_dir)
            return [runner.TaskResult("chrome", "unit-task", 0.25, True, 1, 0.1, None)]

    @contextmanager
    def _leases(container_host, unit, *, count=1, label="osworld"):
        yield [("compute", "lease-" + str(index + 1), "boxes") for index in range(count)]

    monkeypatch.setattr(evaluation, "container_leases", _leases)
    monkeypatch.setattr(evaluation, "session_endpoint",
                        lambda *args, **kwargs: nullcontext("endpoint"))
    settings = runner.RunnerSettings(vm_image=VM_IMAGE, env_image=ENV_IMAGE, path_to_vm="/data/vms/Ubuntu.qcow2")
    task_sets = _serving_module().TaskSets({"unit": {"selection": (), "sha256": "a" * 64,
                                                     "upstream_git_commit": "unit-pin"}}, gate="unit")
    task_sets.tasks["unit"] = (task,)
    task_sets.manifests["unit"] = runner.task_input_manifest((task,))
    scorer = evaluation.OsWorldHarnessScorer(object(), source_root=source, task_sets=task_sets, settings=settings,
                                             driver=_driver(),
                                             driver_transport=_transport(), runner_factory=_Runner,
                                             container_host=object(), container_unit={"image": "unit:1"})
    scorer.baseline_reference = harness
    results = scorer(harness, baseline=True, run_dir=tmp_path / "evaluation_runs/ref-1", split="unit")
    assert results[0].score == 0.25
    assert captured["record_dir"] == tmp_path / "evaluation_runs/ref-1"


def test_the_receipt_counts_a_rounds_records_without_naming_a_task(tmp_path):
    evaluation = _adapter_module()
    runner = _runner_module()
    baseline = _target_harness(tmp_path / "baseline")
    task = runner.TaskSpec("chrome", "unit-task", "evaluation_examples/examples/chrome/unit-task.json", "d" * 64)

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest"

        def __call__(self, path, *, baseline, run_dir, split):
            result = runner.TaskResult("chrome", "unit-task", 0.5, True, 1, 0.2, None)
            runner.write_task_record(Path(run_dir) / runner.task_record_dirname(task), runner.task_record(result))
            return [result]

    adapter = evaluation.OsWorldHarnessAdapter(FakeScorer(), fingerprint="inner-fp", splits=("unit",),
                                                gate_split="unit",
                                                baseline_receipt_path=tmp_path / "baseline-receipt.json")
    receipt = adapter.score(baseline, {"split": "unit", "execution_context": {"purpose": "reference",
                            "candidate_sha256": "baseline-digest"}}, run_dir=tmp_path / "reference")
    assert receipt.metadata["task_records"] == 1 and receipt.metrics["overall_score"] == pytest.approx(0.5)
    assert "unit-task" not in (tmp_path / "reference/receipt.json").read_text(encoding="utf-8")


def test_the_loop_describes_the_task_cache_by_reference_only(tmp_path):
    """Upstream's per-task cache holds task content, so only paths, sizes and digests are kept."""
    loop = _loop_module()
    cache = tmp_path / "cache/unit-task"
    cache.mkdir(parents=True)
    (cache / "gold.txt").write_bytes(b"gold answer bytes")
    (cache / "pulled.bin").write_bytes(b"\x00" * 64)
    manifest = loop.cache_artifacts(tmp_path / "cache", max_digest_bytes=20)
    assert (manifest["count"], manifest["bytes"], manifest["truncated"]) == (2, 17 + 64, False)
    entries = {item["path"]: item for item in manifest["files"]}
    assert set(entries) == {"unit-task/gold.txt", "unit-task/pulled.bin"}
    assert entries["unit-task/gold.txt"]["sha256"] == hashlib.sha256(b"gold answer bytes").hexdigest()
    assert "sha256" not in entries["unit-task/pulled.bin"]  # over the digest bound
    assert "gold answer" not in json.dumps(manifest)
    bounded = loop.cache_artifacts(tmp_path / "cache", limit=1)
    assert len(bounded["files"]) == 1 and bounded["count"] == 2 and bounded["truncated"] is True
    # A cache that is missing, unreadable or not a path at all is not a failure.
    assert loop.cache_artifacts(tmp_path / "absent") == {"files": [], "count": 0, "bytes": 0, "truncated": False}
    assert loop.cache_artifacts(None)["count"] == 0


def test_a_finished_task_reports_its_action_kinds_and_its_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache/unit-task"
    cache.mkdir(parents=True)
    (cache / "out.txt").write_bytes(b"xxxxx")
    result, executed, _ = _run_loop(tmp_path, monkeypatch, [_MARKUP_WRAPPED, _FENCED_WITH_PROSE, "DONE"])
    assert executed == ["pyautogui.click(3, 4)", "DONE"]
    assert result["action_kinds"] == {"click": 1, "done": 1, "invalid": 1}
    assert result["artifacts"]["files"] == [{"path": "unit-task/out.txt", "bytes": 5,
                                             "sha256": hashlib.sha256(b"xxxxx").hexdigest()}]
    runner = _runner_module()
    parsed = runner.parse_loop_result(_loop_module().RESULT_MARKER + json.dumps(result))
    assert parsed["action_kinds"] == result["action_kinds"] and parsed["artifacts"] == result["artifacts"]


@pytest.mark.parametrize("artifacts", [
    None, "none", 7, {}, {"files": "not a list"}, {"files": [["path"]]},
    {"files": [{"path": "/absolute", "bytes": 1}]}, {"files": [{"path": "../escape", "bytes": 1}]},
    {"files": [{"path": "bad\u0000name", "bytes": 1}]}, {"files": [{"path": "win\\\\path", "bytes": 1}]},
    {"files": [{"path": "", "bytes": 1}]}, {"files": [{"path": "ok", "bytes": -1}]},
    {"files": [{"path": "ok", "bytes": True}]}, {"files": [{"path": "ok"}]},
])
def test_a_malformed_artifact_manifest_is_dropped_and_the_task_still_scores(artifacts):
    """Attribution evidence may never cost a score: unlike the result line, it is not fatal."""
    loop, runner = _loop_module(), _runner_module()
    parsed = runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(
        {"score": 1, "scored": True, "steps": 1, "error": None, "artifacts": artifacts,
         "action_kinds": {"click": 1, "Bad Kind": 1, "x": -1, "y": True, "toolongkindnamethatkeepsgoingforever": 1}}))
    assert parsed["score"] == 1.0 and parsed["scored"] is True
    assert parsed["artifacts"]["files"] == []
    assert parsed["action_kinds"] == {"click": 1}


def test_a_digest_that_is_not_a_digest_leaves_the_reference_in_place():
    loop, runner = _loop_module(), _runner_module()
    parsed = runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(
        {"score": 0, "scored": True, "steps": 0, "error": None,
         "artifacts": {"files": [{"path": "unit-task/a.txt", "bytes": 4, "sha256": "zz"}],
                       "count": 9, "bytes": 40, "truncated": False}}))
    assert parsed["artifacts"]["files"] == [{"path": "unit-task/a.txt", "bytes": 4}]
    # A pulled file keeps the name upstream gave it, spaces included.
    kept = runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(
        {"score": 0, "scored": True, "steps": 0, "error": None,
         "artifacts": {"files": [{"path": "unit-task/My Report.ods", "bytes": 7}]}}))
    assert kept["artifacts"] == {"files": [{"path": "unit-task/My Report.ods", "bytes": 7}],
                                 "count": 1, "bytes": 7, "truncated": False}
    assert parsed["artifacts"]["count"] == 9 and parsed["artifacts"]["truncated"] is True


def test_paired_scored_gain_compares_only_what_both_arms_scored(tmp_path):
    """The headline averages an unscored task in as 0.0; the paired gain never sees it."""
    evaluation = _adapter_module()
    runner = _runner_module()

    def _round(directory, rows):
        directory.mkdir(parents=True, exist_ok=True)
        for task_id, score, scored in rows:
            task = directory / ("task-os-" + task_id)
            task.mkdir()
            (task / runner.TASK_RECORD_FILE).write_text(json.dumps({
                "schema_version": runner.TASK_RECORD_SCHEMA, "task_id": task_id, "score": score,
                "scored": scored, "domain": "os"}), encoding="utf-8")
        return directory

    reference = _round(tmp_path / "reference", [("a", 0.0, True), ("b", 0.0, True),
                                                ("c", 0.0, False), ("d", 1.0, True)])
    assert evaluation.round_task_scores(reference) == {"a": (0.0, True), "b": (0.0, True),
                                                       "c": (0.0, False), "d": (1.0, True)}

    def _result(task_id, score, scored):
        return runner.TaskResult(category="os", task_id=task_id, score=score, scored=scored,
                                 steps=1, elapsed_s=1.0)

    # a: both scored and the candidate won it. b: both scored, both zero.
    # c: the reference never scored it, so it is outside the pairing however
    # well the candidate did. d: the candidate lost it to the environment.
    results = [_result("a", 1.0, True), _result("b", 0.0, True),
               _result("c", 1.0, True), _result("d", 0.0, False)]
    gain, paired = evaluation.paired_scored_gain(results, reference)
    assert paired == 2 and gain == pytest.approx(0.5)  # a and b only: (1.0 + 0.0 - 1.0 - 0.0) / 2

    headline = runner.aggregate_task_results(results)
    assert headline["overall_score"] == pytest.approx(0.5) and headline["scored_task_rate"] == pytest.approx(0.75)

    empty = _round(tmp_path / "unmeasured", [("a", 0.0, False)])
    assert evaluation.paired_scored_gain([_result("a", 1.0, True)], empty) == (0.0, 0)


def test_the_candidate_is_paired_with_the_reference_round_the_protocol_names(tmp_path):
    """With repeats the shared baseline file holds whichever round wrote last."""
    evaluation = _adapter_module()
    runner = _runner_module()
    baseline, candidate = _target_harness(tmp_path / "baseline"), _target_harness(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest" if Path(path) == baseline else "candidate-digest"

        def __call__(self, path, *, baseline, run_dir, split):
            score = 0.4 if baseline else 0.7
            return [runner.TaskResult("chrome", "unit-task", score, True, 2, 0.1, None)]

    def _record(directory, score):
        task = directory / "task-chrome"
        task.mkdir(parents=True)
        (task / runner.TASK_RECORD_FILE).write_text(json.dumps({
            "schema_version": runner.TASK_RECORD_SCHEMA, "task_id": "unit-task", "score": score,
            "scored": True, "domain": "chrome"}), encoding="utf-8")
        return directory

    receipt_path = tmp_path / "heval/baseline-receipt.json"
    adapter = evaluation.OsWorldHarnessAdapter(FakeScorer(), fingerprint="inner-fp",
                                                splits=("unit",), gate_split="unit",
                                                baseline_receipt_path=receipt_path)
    reference = {"split": "unit", "execution_context": {"purpose": "reference",
                                                        "candidate_sha256": "baseline-digest"}}
    # Repeat 2 of the reference scored 0.6 on the task; repeat 1 scored 0.2 and
    # is the round that wrote the shared baseline receipt last.
    adapter.score(baseline, reference, run_dir=_record(tmp_path / "reference.repeat-2", 0.6))
    adapter.score(baseline, reference, run_dir=_record(tmp_path / "reference", 0.2))
    candidate_receipt = adapter.score(candidate, {"split": "unit", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "candidate-digest",
        "paired_reference": {"receipt_label": "reference.repeat-2",
                             "run_dir": str(tmp_path / "reference.repeat-2")}}},
        run_dir=_record(tmp_path / "candidate.repeat-2", 0.7))
    # 0.7 - 0.6, the round it was told it is paired with. Reading the shared
    # file instead would compare it against repeat 1 and report 0.5.
    assert candidate_receipt.metrics["paired_scored_gain"] == pytest.approx(0.1)
    assert candidate_receipt.metadata["paired_scored_tasks"] == 1
    # A protocol that names no pairing keeps reading the shared receipt.
    unpaired = adapter.score(candidate, {"split": "unit", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "candidate-digest"}},
        run_dir=_record(tmp_path / "candidate", 0.7))
    assert unpaired.metrics["paired_scored_gain"] == pytest.approx(0.5)


def test_a_pairing_the_protocol_names_badly_is_refused(tmp_path):
    evaluation = _adapter_module()
    runner = _runner_module()
    baseline = _target_harness(tmp_path / "baseline")

    class FakeScorer:
        baseline_reference = None

        def candidate_digest(self, path):
            return "candidate-digest"

        def __call__(self, path, *, baseline, run_dir, split):
            return [runner.TaskResult("chrome", "unit-task", 0.7, True, 2, 0.1, None)]

    adapter = evaluation.OsWorldHarnessAdapter(FakeScorer(), fingerprint="inner-fp",
                                                splits=("unit",), gate_split="unit",
                                                baseline_receipt_path=tmp_path / "baseline-receipt.json")
    def _score(paired, where):
        return adapter.score(baseline, {"split": "unit", "execution_context": {
            "purpose": "candidate", "candidate_sha256": "candidate-digest",
            "paired_reference": paired}}, run_dir=tmp_path / where)

    with pytest.raises(ValueError, match="paired reference must say where its round is"):
        _score({"receipt_label": "reference"}, "a")
    with pytest.raises(ValueError, match="paired reference round has no receipt"):
        _score({"receipt_label": "reference", "run_dir": str(tmp_path / "missing")}, "b")
    # A receipt from another protocol is refused with the pairing named.
    other = tmp_path / "other"
    other.mkdir()
    (other / "receipt.json").write_text(json.dumps(
        {"evaluator_fingerprint": "someone-else", "metrics": {"overall_score": 0.1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="paired reference receipt was measured under a different protocol"):
        _score({"receipt_label": "other", "run_dir": str(other)}, "c")


def test_an_osworld_round_that_shares_no_scored_task_with_its_reference_is_refused(tmp_path):
    """"Nothing was compared" is not "no change": the reporting path refuses it."""
    evaluation = _adapter_module()
    runner = _runner_module()
    outer = _outer_module()
    reference = tmp_path / "reference"
    (reference / "task-a").mkdir(parents=True)
    (reference / "task-a" / runner.TASK_RECORD_FILE).write_text(json.dumps(
        {"schema_version": runner.TASK_RECORD_SCHEMA, "task_id": "a", "score": 0.2,
         "scored": True, "domain": "chrome"}), encoding="utf-8")
    other = [runner.TaskResult("chrome", "b", 1.0, True, 2, 0.1, None)]
    # The pure helper still answers (0.0, 0): it is the reporting that refuses.
    assert evaluation.paired_scored_gain(other, reference) == (0.0, 0)
    with pytest.raises(ValueError, match="has nothing to compare"):
        evaluation.checked_paired_scored_gain(other, reference, where="paired comparison")
    assert evaluation.checked_paired_scored_gain(
        [runner.TaskResult("chrome", "a", 0.5, True, 2, 0.1, None)], reference,
        where="paired comparison") == (pytest.approx(0.3), 1)
    assert outer.checked_paired_scored_gain is evaluation.checked_paired_scored_gain


def test_an_outer_round_with_no_named_pairing_still_finds_the_reference_tasks(tmp_path):
    """The records are one level down, under ``target_evaluation``, not in the round dir.

    Every gate submission is scored through this path -- the gate names no
    pairing -- and so is every ``final.report_targets`` scoring. Reading the
    round directory itself found no task records at all, so all of them
    reported ``paired_scored_gain: 0.0`` over ``paired_scored_tasks: 0``:
    "nothing was compared" printed as "no change", two different answers to
    the only question the Agent is asking.
    """
    outer = _outer_module()
    runner = _runner_module()
    baseline, candidate = _target_harness(tmp_path / "baseline"), _target_harness(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest" if Path(path) == baseline else "outer-candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            score = 0.4 if baseline else 0.7
            # The real outer scorer runs the target tasks one level down,
            # under ``<round>/target_evaluation``, and each task's record
            # lands there.
            task = Path(run_dir) / "target_evaluation" / "task-chrome"
            task.mkdir(parents=True, exist_ok=True)
            (task / runner.TASK_RECORD_FILE).write_text(json.dumps({
                "schema_version": runner.TASK_RECORD_SCHEMA, "task_id": "unit-task", "score": score,
                "scored": True, "domain": "chrome"}), encoding="utf-8")
            return outer.OuterHarnessScore(
                (runner.TaskResult("chrome", "unit-task", score, True, 2, 0.1, None),),
                {"status": "ok", "turn_status": "ok",
                 "generated_harness": {"files": ["AGENTS.md"], "size_bytes": 32}})

    adapter = outer.OsWorldOuterHarnessAdapter(
        FakeScorer(), fingerprint="outer-fp", split="unit",
        baseline_receipt_path=tmp_path / "baseline-receipt.json")
    adapter.score(baseline, {"split": "unit", "execution_context": {
        "purpose": "reference", "candidate_sha256": "outer-baseline-digest"}},
        run_dir=tmp_path / "reference")
    receipt = adapter.score(candidate, {"split": "unit", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "outer-candidate-digest"}},
        run_dir=tmp_path / "candidate-eval")
    assert receipt.metrics["paired_scored_gain"] == pytest.approx(0.3)
    assert receipt.metadata["paired_scored_tasks"] == 1


def test_an_outer_osworld_builder_that_runs_out_of_its_own_time_scores_zero_and_measures_nothing(tmp_path):
    """The same verdict as the target runner's, so the two cannot disagree."""
    outer = _outer_module()
    runner = _runner_module()
    baseline, candidate = _target_harness(tmp_path / "baseline"), _target_harness(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "outer-baseline-digest" if Path(path) == baseline else "outer-candidate-digest"

        def __call__(self, path, *, baseline, run_dir):
            if baseline:
                return outer.OuterHarnessScore(
                    (runner.TaskResult("chrome", "unit-task", 0.4, True, 2, 0.1, None),),
                    {"status": "ok", "turn_status": "ok",
                     "generated_harness": {"files": ["AGENTS.md"], "size_bytes": 32}})
            return outer.OuterHarnessScore(
                (), {"status": "deadline", "turn_status": "deadline",
                     "deadline": "outer_session_timeout_s", "session_timeout_s": 7200},
                builder_deadline=True)

    adapter = outer.OsWorldOuterHarnessAdapter(
        FakeScorer(), fingerprint="outer-fp", split="unit",
        baseline_receipt_path=tmp_path / "baseline-receipt.json")
    adapter.score(baseline, {"split": "unit", "execution_context": {
        "purpose": "reference", "candidate_sha256": "outer-baseline-digest"}}, run_dir=tmp_path / "reference")
    receipt = adapter.score(candidate, {"split": "unit", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "outer-candidate-digest"}}, run_dir=tmp_path / "candidate-eval")
    # Zero, and no target task measured: a scored_task_rate of 1.0 would have
    # satisfied the floor the paired gain depends on, so a round that measured
    # nothing would have read as comparable.
    assert receipt.metrics["overall_score"] == 0.0 and receipt.metrics["scored_task_rate"] == 0.0
    assert receipt.metrics["overall_score_gain"] == pytest.approx(-0.4)
    assert receipt.metrics["paired_scored_gain"] == 0.0
    assert receipt.metadata["builder_deadline"] == "outer_session_timeout_s"
    assert outer.OsWorldOuterHarnessEvaluation.paired_reference_required is True


# ---------------- "not measured" is not zero, and the outer profile's split
def _paired_gain_fakes(tmp_path, evaluation, runner, scores):
    """An inner adapter over two splits, with a fake scorer returning ``scores``."""
    baseline = _target_harness(tmp_path / "baseline")
    candidate = _target_harness(tmp_path / "candidate")

    class FakeScorer:
        baseline_reference = baseline

        def candidate_digest(self, path):
            return "baseline-digest" if Path(path) == baseline else "candidate-digest"

        def __call__(self, path, *, baseline, run_dir, split):
            return [runner.TaskResult("chrome", "unit-task", scores[bool(baseline)], True, 2, 0.1, None)]

    adapter = evaluation.OsWorldHarnessAdapter(
        FakeScorer(), fingerprint="inner-fp", splits=("unit", "heldout"), gate_split="unit",
        baseline_receipt_path=tmp_path / "heval/baseline-receipt.json")
    return adapter, baseline, candidate


def _scored_round(directory, runner, score):
    task = directory / "task-chrome"
    task.mkdir(parents=True)
    (task / runner.TASK_RECORD_FILE).write_text(json.dumps({
        "schema_version": runner.TASK_RECORD_SCHEMA, "task_id": "unit-task", "score": score,
        "scored": True, "domain": "chrome"}), encoding="utf-8")
    return directory


def test_a_held_out_split_reports_no_measured_gain_rather_than_zero(tmp_path):
    """The one thing this branch keeps of its own gain handling.

    A held-out split has no reference round, so there is nothing to subtract.
    Writing 0.0 would be indistinguishable afterwards from a candidate that
    really did not move, so no numeric gain is written at all and
    ``gain_basis`` says why.
    """
    evaluation, runner = _adapter_module(), _runner_module()
    adapter, _, candidate = _paired_gain_fakes(tmp_path, evaluation, runner, {False: 0.7, True: 0.4})
    receipt = adapter.score(candidate, {"split": "heldout", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "candidate-digest"}},
        run_dir=_scored_round(tmp_path / "heldout", runner, 0.7))
    assert receipt.metadata["gain_basis"].startswith("none")
    assert "overall_score_gain" not in receipt.metrics, receipt.metrics
    assert "paired_scored_gain" not in receipt.metrics, receipt.metrics
    # The score itself is still measured; it is only the comparison that is not.
    assert receipt.metrics["overall_score"] == pytest.approx(0.7)
    assert receipt.metadata["split"] == "heldout"


def test_the_gate_split_still_gets_trunk_s_paired_gain(tmp_path):
    """The other half: on the gate split the mechanism is trunk's, unchanged."""
    evaluation, runner = _adapter_module(), _runner_module()
    adapter, baseline, candidate = _paired_gain_fakes(tmp_path, evaluation, runner,
                                                      {False: 0.7, True: 0.4})
    reference = {"split": "unit", "execution_context": {"purpose": "reference",
                                                        "candidate_sha256": "baseline-digest"}}
    adapter.score(baseline, reference, run_dir=_scored_round(tmp_path / "reference", runner, 0.4))
    receipt = adapter.score(candidate, {"split": "unit", "execution_context": {
        "purpose": "candidate", "candidate_sha256": "candidate-digest"}},
        run_dir=_scored_round(tmp_path / "candidate", runner, 0.7))
    assert receipt.metadata["gain_basis"] == "gate_split_reference"
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.7 - 0.4)
    assert receipt.metrics["paired_scored_gain"] == pytest.approx(0.7 - 0.4)


def test_a_reference_round_on_the_gate_split_has_both_gains_at_zero(tmp_path):
    """Zero *is* the right answer here: the reference is what everything else is measured against."""
    evaluation, runner = _adapter_module(), _runner_module()
    adapter, baseline, _ = _paired_gain_fakes(tmp_path, evaluation, runner, {False: 0.7, True: 0.4})
    receipt = adapter.score(baseline, {"split": "unit", "execution_context": {
        "purpose": "reference", "candidate_sha256": "baseline-digest"}},
        run_dir=_scored_round(tmp_path / "reference", runner, 0.4))
    assert receipt.metrics["overall_score_gain"] == 0.0
    assert receipt.metrics["paired_scored_gain"] == 0.0
    assert receipt.metadata["gain_basis"] == "gate_split_reference"


def _outer_scorer(outer, monkeypatch, *, generated, split="held-out"):
    """An outer scorer with only what its ``__call__`` touches, so the call site is the test."""
    import multivac_rsi.self_iteration as self_iteration

    monkeypatch.setattr(self_iteration, "validate_harness", lambda *a, **k: None)
    scorer = object.__new__(outer.OsWorldOuterHarnessScorer)
    scorer.baseline_reference = None
    scorer.forbidden_agent_root = None
    scorer.split = split
    scorer._build_inner_harness = lambda candidate, *, run_dir: (generated, {"built": generated is not None})
    return scorer


def test_the_outer_profile_hands_its_own_split_to_the_target_scorer(tmp_path, monkeypatch):
    """trunk's call omitted ``split``; this branch made it required.

    So the merged call does not score the wrong split -- it would raise
    TypeError. This pins that what reaches the target scorer is the profile's
    own split.
    """
    generated = tmp_path / "generated"
    generated.mkdir()
    scorer = _outer_scorer(_outer_module(), monkeypatch, generated=generated)
    seen = {}

    def target_scorer(path, *, baseline, run_dir, split):
        seen.update(baseline=baseline, split=split)
        return []

    scorer.target_scorer = target_scorer
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    outcome = scorer(candidate, baseline=False, run_dir=tmp_path / "round")
    assert seen["split"] == "held-out", seen
    assert seen["baseline"] is False
    assert outcome.builder_deadline is False


def test_an_outer_builder_that_ran_out_of_time_never_reaches_the_target_scorer(tmp_path, monkeypatch):
    """trunk's early return, kept: no target harness means there is nothing to score."""
    scorer = _outer_scorer(_outer_module(), monkeypatch, generated=None)
    called = []
    scorer.target_scorer = lambda *a, **k: (called.append(1), [])[1]
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    outcome = scorer(candidate, baseline=False, run_dir=tmp_path / "round")
    assert outcome.builder_deadline is True
    assert called == [], "the target scorer must not be called at all"
