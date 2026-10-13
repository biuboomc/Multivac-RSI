"""One configured lifecycle: tasks differ by options and a registered evaluation plugin."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import Requester
from rsiplat.host import Host
from rsiplat.run_config import RunConfig
from rsiplat.task_package import load_task_package
from rsiplat.task_setups import configured
from rsiplat.task_setups.configured import ConfiguredTaskSetup
from test_run_config import setup_config


class FakeEvaluation:
    def __init__(self, **options):
        self.options, self.calls = options, []

    def prepare(self, context):
        self.calls.append(("prepare", sorted(context.sources)))
        return {"baseline": {"required": False, "reference_id": "initial", "comparison": "matched", "metric": "score"}}

    def freeze(self, context):
        (context.private_dir / "protocol.json").write_text("{}")
        return {"primary_metric": "score"}

    def stage(self, context, stage):
        (stage / "validation_prompts.json").write_text("[]")

    def bind(self, context, registry, workspace):
        self.calls.append(("bind", workspace.name, (workspace / "solver.txt").read_text()))

    def reference_bound(self, reference_id, path):
        self.calls.append(("reference", reference_id, Path(path).name))

    def close(self, context):
        self.calls.append(("close",))


@pytest.fixture
def plugin(monkeypatch):
    created = []
    def load(name, options):
        assert name == "fake"
        created.append(FakeEvaluation(**options))
        return created[-1]
    monkeypatch.setattr(configured, "load_task_evaluation", load)
    return created


def _options(tmp_path):
    source = tmp_path / "upstream"
    (source / "datasets").mkdir(parents=True)
    (source / "datasets/data.txt").write_text("public rows")
    return {
        "evaluation": {"plugin": "fake", "options": {"limit": 3}},
        "sources": {"upstream": {"path": str(source),
                                 "files": {"datasets/data.txt": hashlib.sha256(b"public rows").hexdigest()}}},
        "agent": {"brief": ["package:agent_protocol.md"], "inventory": {"candidate_kind": "code"},
                  "files": {"solver.txt": "package:solver.txt"}},
        "workspace": {"seed": [{"from": "package:solver.txt", "to": "solver.txt", "mode": "666"},
                               {"from": "source:upstream/datasets/data.txt", "to": "data/data.txt"}],
                      "writable": ["data"]},
        "references": {"initial": {"from": "package:solver.txt", "as": "solver.txt"}},
        "final": {"candidates": ["initial", "selected"], "report": {"scope": "fixture"}},
    }


def _package(tmp_path):
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial solver")
    (config.package / "agent_protocol.md").write_text("Submit solver.txt and select a final attempt.")
    return config, load_task_package(config.package)


def test_configured_lifecycle_stages_seeds_binds_and_runs_final_protocol(tmp_path, plugin):
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**_options(tmp_path))
    package = setup.prepare_package(package)
    assert package.host.run_intent.evaluation["baseline"]["reference_id"] == "initial"
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir, defer_evaluation=True)
    try:
        stage = setup.prepare_agent(host, package)
        brief = (stage / ".rsi/opening_brief.md").read_text()
        assert "Improve a code candidate" in brief and "select a final attempt" in brief
        inventory = json.loads((stage / ".rsi/inventory.json").read_text())
        assert inventory["candidate_kind"] == "code" and inventory["primary_metric"] == "score"
        assert "iteration_stop" in inventory
        assert (stage / "solver.txt").read_text() == "initial solver"
        assert (stage / "validation_prompts.json").is_file()
        assert (host.run_dir / "control/task/protocol.json").is_file()
        mount = host.run_dir / "agent-child"
        mount.mkdir()
        setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                         agent_mount_path=lambda lease: "/research/work"), "lease")
        assert (mount / "solver.txt").stat().st_mode & 0o777 == 0o666
        assert (mount / "data/data.txt").read_text() == "public rows"
        assert (mount / "data").stat().st_mode & 0o777 == 0o777
        assert (host.run_dir / "control/references/initial/solver.txt").read_text() == "initial solver"
        calls = plugin[0].calls
        assert calls[0] == ("prepare", ["upstream"]) and calls[1] == ("bind", "agent-child", "initial solver")
        assert calls[2][:2] == ("reference", "initial")
        assert "/research/work" in (stage / ".rsi/opening_brief.md").read_text()
        (mount / "solver.txt").write_text("improved solver")
        ack = host._eval_broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
        assert host._eval_broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})["status"] == "completed"
        assert setup.finalize(host, package, {"ok": True})["ok"] is False
        host._eval_broker.request_final({"attempt_id": ack["attempt_id"]})
        final = setup.finalize(host, package, {"ok": True})
        assert final["ok"] is True and final["scope"] == "fixture"
        assert final["metrics"] == {"initial": {"score": 0.75}, "selected": {"score": 0.75}}
    finally:
        host.close()
        setup.close(host)
    assert plugin[0].calls[-1] == ("close",)


def test_pinned_source_digest_mismatch_fails_before_host(tmp_path, plugin):
    _config, package = _package(tmp_path)
    options = _options(tmp_path)
    (tmp_path / "upstream/datasets/data.txt").write_text("changed rows")
    with pytest.raises(ValueError, match="pinned digest"):
        ConfiguredTaskSetup(**options).prepare_package(package)


@pytest.mark.parametrize("change, message", [
    (lambda o: o["agent"].update(files={"x": "package:../escape"}), "relative path"),
    (lambda o: o["workspace"]["seed"].append({"from": "/abs/path", "to": "x"}), "must start with"),
    (lambda o: o["workspace"].update(extra=True), "unknown fields"),
    (lambda o: o["final"].update(candidates=["missing"]), "final.candidates"),
    (lambda o: o["workspace"]["seed"].append({"from": "package:solver.txt", "to": "y", "verify": "other"}), "verify"),
])
def test_invalid_configuration_is_rejected_before_plugin_load(tmp_path, plugin, change, message):
    options = _options(tmp_path)
    change(options)
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**options)
    assert plugin == []


def test_registered_plugins_satisfy_the_protocol():
    from rsiplat.task_evaluation import validate_task_evaluation
    from rsiplat.task_evaluations.aime import AimeOfficialEvaluation
    from rsiplat.task_evaluations.godel import GodelSolverEvaluation
    from rsiplat.task_evaluations.gpqa import GpqaWeightsEvaluation
    validate_task_evaluation(GpqaWeightsEvaluation())
    validate_task_evaluation(GodelSolverEvaluation(evaluator_compute={}, image="i", policy_model={}, datasets={}))
    validate_task_evaluation(AimeOfficialEvaluation(evaluator_compute={}, image="i"))


@pytest.mark.parametrize("name", ["rsibench_gpqa_configured", "godel_gpqa_drop_configured",
                                  "posttrain_aime2025_configured"])
def test_configured_examples_select_one_setup_and_a_registered_plugin(name):
    from rsiplat.config_snapshot import thaw_json
    source = Path(__file__).resolve().parents[1] / "examples/run_configs" / (name + ".json")
    config = RunConfig.load(source)
    assert config.task_setup == "configured"
    options = thaw_json(config.task_setup_options)
    setup = ConfiguredTaskSetup(**options)
    assert type(setup.plugin).__module__.startswith("rsiplat.task_evaluations.")
    for ref in options.get("agent", {}).get("brief", ()):
        assert (config.package / ref.split(":", 1)[1]).is_file()
