"""Public Host startup consumes task and evaluator configuration directly."""

from pathlib import Path
import json
from conftest import make_task

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from test_eval_broker_adapter import _external_package


def test_host_startup_binds_configured_backend_monitor_and_agent_goal(tmp_path):
    target = {"adapter": "command", "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
              "modality": "llm", "suite": "public", "candidate_kind": "code", "metrics": [{"id": "score"}],
              "evaluator_runtime": {"fingerprint": "eval@sha256:test", "command": ["not-executed-at-startup", "{receipt}"]}}
    package = _external_package(target)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        assert host._eval_broker.evaluation_backend.capabilities().name == "command"
        assert host._eval_broker.monitor.journal is host.trajectory_journal()
        assert host._eval_broker.workroot == host.workspace
        assert host.authority.to_dict()["run_intent"]["evaluation"]["execution_mode"] == "async"
        goal = host.agent_context().task.extra["run_intent"]
        assert goal["evaluation"]["suite"] == "public"
        assert "evaluator_runtime" not in goal["evaluation"]
        assert (host.workspace / ".rsi" / "run_intent.json").is_file()
        assert (host.workspace / ".rsi" / "opening_brief.md").is_file()
    finally:
        host.close()


def test_library_task_needs_no_legacy_qa_profile_or_fake_gold_items(tmp_path):
    from multivac_rsi.task_package import load_task_package
    package_root = tmp_path / "package"
    package_root.mkdir()
    make_task(strict=False, train_gpu=0).save(package_root / "task.json")
    evaluation = {"config_id": "external", "benchmark": "library", "targets": [{
        "id": "main", "modality": "llm", "adapter": "command", "suite": "public-library-task",
        "candidate_kind": "code", "metrics": [{"id": "score"}], "backend_api_version": "multivac_rsi.evaluation_backend.v1",
        "evaluator_runtime": {"fingerprint": "eval@sha256:test", "command": ["not-executed", "{receipt}"]},
    }]}
    manifest = {"schema_version": "1.0.0", "package_id": "external", "task_spec": "task.json", "evaluation_config": evaluation,
                "opening_brief_text": "Use the configured public evaluation target."}
    (package_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    package = load_task_package(package_root)
    assert package.host.eval_profiles == ()
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        broker = host._eval_broker
        assert broker.profile is None
        assert not hasattr(broker, "heval")
        view = broker.task_view()
        assert view["suite"] == "public-library-task"
        assert view["metrics"][0]["id"] == "score"
        assert "gold" not in json.dumps(view)
    finally:
        host.close()


def test_agent_owned_stop_is_declared_once_in_evaluation_configuration(tmp_path):
    from multivac_rsi.task_package import load_task_package
    package_root = tmp_path / "package"
    package_root.mkdir()
    make_task(strict=False, train_gpu=0).save(package_root / "task.json")
    stop = {"mode": "attempts", "min_attempts": 2, "max_attempts": 5}
    manifest = {"schema_version": "1.0.0", "task_spec": "task.json", "evaluation_config": {
        "config_id": "external", "benchmark": "library", "ownership": "agent_owned", "targets": [{
            "id": "main", "modality": "llm", "adapter": "command", "suite": "library", "candidate_kind": "code",
            "metrics": [{"id": "score"}], "stop": stop, "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "evaluator_runtime": {"fingerprint": "eval@sha256:test", "command": ["not-executed", "{receipt}"]},
        }]}}
    (package_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    package = load_task_package(package_root)
    assert package.task_spec.extra["iteration_stop"] == stop
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        assert host._eval_broker.iteration_stop.max_attempts == 5
        # One policy, and the Agent's copy of it is named for what it is. This
        # package declares it once, on the evaluation target; ``task_package``
        # derives ``extra.iteration_stop`` and ``run_intent`` from that very
        # value (``primary.stop``), which is why a run override that updated
        # three of the copies and not the fourth produced an authority holding
        # {1,1} and {5,15} side by side under one word.
        projected = host.agent_context().task.extra["run_intent"]
        assert projected["iteration_stop"]["max_attempts"] == 5 and "stop" not in projected
    finally:
        host.close()
