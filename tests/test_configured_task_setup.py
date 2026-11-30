"""One configured lifecycle: tasks differ by options and a registered evaluation plugin."""
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from site_examples import site_patch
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
        self.calls.append(("bind", workspace.name, (workspace / "solver.txt").read_text(), context.resume))

    def restore(self, context):
        self.calls.append(("restore",))

    def reference_bound(self, reference_id, path):
        self.calls.append(("reference", reference_id, Path(path).name))

    def close(self, context):
        self.calls.append(("close",))


def resolvable(monkeypatch, factory, name="fake"):
    """Make ``name`` resolve to ``factory``, the way an installed plugin resolves.

    A fixture that replaces ``configured.load_task_evaluation`` leaves the name
    unresolvable, and ``check()`` now refuses a name it cannot resolve -- a
    misspelled plugin used to turn two checks off instead (the options check and
    the evaluated-session half of the observation preflight, both of which
    swallow the resolution failure). Production resolves through
    ``resolve_task_evaluation`` on its way into the loader, so a stub that wants
    its run checked rather than waved through has to answer there too.
    """
    class Entry:
        def __init__(self):
            self.name = name

        def load(self):
            return factory

    monkeypatch.setattr("multivac_rsi.task_evaluation.resolve_task_evaluation",
                        lambda given, options=None, *, package_root=None: (Entry(), dict(options or {})))


@pytest.fixture
def plugin(monkeypatch):
    created = []
    def load(name, options):
        assert name == "fake"
        created.append(FakeEvaluation(**options))
        return created[-1]
    monkeypatch.setattr(configured, "load_task_evaluation", load)
    resolvable(monkeypatch, FakeEvaluation)
    return created


def _options(tmp_path):
    source = tmp_path / "upstream"
    (source / "datasets").mkdir(parents=True, exist_ok=True)
    (source / "datasets/data.txt").write_text("public rows")
    return {
        "evaluation": {"plugin": "fake", "options": {"limit": 3}},
        "sources": {"upstream": {"path": str(source),
                                 "files": {"datasets/data.txt": hashlib.sha256(b"public rows").hexdigest()}}},
        "agent": {"brief": ["package:agent_protocol.md"], "inventory": {"candidate_kind": "code"},
                  "files": {"solver.txt": "package:solver.txt"}},
        "workspace": {"seed": [{"from": "package:solver.txt", "to": "solver.txt", "mode": "666"},
                               {"from": "source:upstream/datasets", "to": "edit/datasets", "file_mode": "666"},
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
        assert (mount / "edit/datasets/data.txt").stat().st_mode & 0o777 == 0o666
        assert (mount / "data").stat().st_mode & 0o777 == 0o777
        assert (host.run_dir / "control/references/initial/solver.txt").read_text() == "initial solver"
        calls = plugin[0].calls
        assert calls[0] == ("prepare", ["upstream"]) and calls[1] == ("bind", "agent-child", "initial solver", False)
        assert calls[2][:2] == ("reference", "initial")
        assert setup.reference_paths["initial"].name == calls[2][2]  # the Broker-frozen copy
        assert setup.reference_paths["initial"].is_relative_to(host.run_dir / "heval")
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


def test_final_protocol_carries_the_selected_handoff_provenance(tmp_path, plugin, monkeypatch):
    from multivac_rsi import evaluation_runtime
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**_options(tmp_path))
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir, defer_evaluation=True)
    contexts, create = [], evaluation_runtime.evaluation_backend_from_config

    def recording(target, **kwargs):
        backend = create(target, **kwargs)
        evaluate = backend.evaluate
        def capture(source, configured, **options):
            contexts.append(configured["execution_context"])
            return evaluate(source, configured, **options)
        backend.evaluate = capture
        return backend
    monkeypatch.setattr(evaluation_runtime, "evaluation_backend_from_config", recording)
    try:
        setup.prepare_agent(host, package)
        mount = host.run_dir / "agent-child"
        mount.mkdir()
        setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                         agent_mount_path=lambda lease: "/research/work"), "lease")
        ack = host._eval_broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
        host._eval_broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})
        host._eval_broker.request_final({"attempt_id": ack["attempt_id"]})
        del contexts[:]
        provenance = {"job_id": "round-1", "artifact_sha256": "0" * 64}
        # The provenance a trusted handoff recorded travels with the designated
        # candidate: ``selected_identity`` is what the final session is handed.
        identity = host._eval_broker.selected_identity
        monkeypatch.setattr(host._eval_broker, "selected_identity",
                            lambda: {**identity(), "provenance": provenance})
        assert setup.finalize(host, package, {"ok": True})["ok"] is True
        assert [context["purpose"] for context in contexts] == ["reference", "selected"]
        assert contexts[0]["reference_id"] == "initial" and "artifact_source" not in contexts[0]
        assert contexts[1]["artifact_source"] == provenance
        # Every final measurement now carries the attempt id of the submission
        # that issued it, and the digest the gate recorded for the candidate.
        for context in contexts:
            assert context["attempt_id"].startswith("fin-")
        assert contexts[1]["candidate_sha256"] == identity()["recorded_sha256"]
    finally:
        host.close()
        setup.close(host)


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
    (lambda o: o["agent"].update(package_brief="no"), "package_brief must be a boolean"),
    (lambda o: o["agent"].update(package_brief=False, brief=[]), "requires a configured agent.brief"),
])
def test_invalid_configuration_is_rejected_before_plugin_load(tmp_path, plugin, change, message):
    options = _options(tmp_path)
    change(options)
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**options)
    assert plugin == []


def test_registered_plugins_satisfy_the_protocol():
    from multivac_rsi.task_evaluation import validate_task_evaluation
    from multivac_rsi_evals_posttrain.aime import AimeOfficialEvaluation
    from multivac_rsi_evals_solvers.godel import GodelSolverEvaluation
    from multivac_rsi_evals_rsibench.gpqa import GpqaWeightsEvaluation
    validate_task_evaluation(GpqaWeightsEvaluation())
    validate_task_evaluation(GodelSolverEvaluation(evaluator_compute={}, image="i", policy_model={}, datasets={},
                                                  reference_id="initial"))
    validate_task_evaluation(AimeOfficialEvaluation(evaluator_compute={}, image="i", reference_id="base",
        evaluate_sha256="e", template_sha256="t", dataset_revision="r", dataset_rows_sha256="d"))


def test_gpqa_candidate_source_selects_which_checkpoints_are_scoreable():
    from multivac_rsi_evals_rsibench.gpqa import GpqaWeightsEvaluation
    assert GpqaWeightsEvaluation().require_training_service is True
    assert GpqaWeightsEvaluation(candidate_source="agent").require_training_service is False
    with pytest.raises(ValueError, match="candidate_source"):
        GpqaWeightsEvaluation(candidate_source="anything")


@pytest.mark.parametrize("preset, fragments, service_only, infer_ssh", [
    ("original", ["gpqa_access_original"], ["train", "infer"], False),
    ("infer", ["framework_images_vllm_minicpm", "inference_vllm_minicpm",
               "gpqa_access_infer_setup"], ["train"], True),
    ("open", ["framework_images_vllm_minicpm", "inference_vllm_minicpm",
              "gpqa_access_open_setup"], [], True),
])
def test_gpqa_access_presets_prepare_the_real_package(preset, fragments, service_only, infer_ssh):
    from multivac_rsi.config_snapshot import thaw_json
    root = Path(__file__).resolve().parents[1] / "examples"
    patches = [json.loads((root / "config_fragments" / (name + ".json")).read_text())
               for name in fragments]
    stop = {"mode": "attempts", "min_attempts": 20, "max_attempts": 20}
    rounds = {"task_setup": {"options": {"overrides": {"stop": stop}}}}
    # The presets are what this test is about, and it binds no site profile: the
    # example's {site:agent_runner_image} would reach the resolver unbound, which
    # is refused so a run cannot carry braces into a registry host. Name an image
    # here instead; which image it is makes no difference to a preset.
    worker = {"agent": {"worker": {"image": "registry.example/agent@sha256:" + "a" * 64}}}
    config = RunConfig.load(root / "run_configs/layered_gpqa_base.json",
                            overlay=[*patches, rounds, worker])
    options = thaw_json(config.task_setup_options)
    if not Path(options["sources"]["model"]["path"]).is_dir():
        pytest.skip("the pinned MiniCPM source exists only on the cluster")
    setup = ConfiguredTaskSetup(**options)
    setup.validate_research_configuration(config)
    prepared = setup.prepare_package(load_task_package(config.package))
    spec = prepared.task_spec
    assert spec.extra["service_only_roles"] == service_only
    assert next(p for r, p in spec.roles.items() if r.value == "infer").direct_ssh is infer_ssh
    metrics = [goal["id"] for goal in prepared.host.run_intent.evaluation["metrics"]]
    assert ("invalid_answer_rate" in metrics) is (preset != "original")
    # The goals the Agent reads carry this run's stop and metrics, not the package's.
    for goals in (spec.extra["evaluation_goals"], prepared.agent.evaluation_goals):
        (target,) = goals["targets"]
        assert target["stop"] == stop
        assert ("invalid_answer_rate" in [m["id"] for m in target["metrics"]]) is (preset != "original")
    if preset != "original":
        assert spec.extra["lease_images"]["infer"] == config.inference["adapter_config"]["lease"]["image"]
    # Opening training while the evaluator still demands service checkpoints is refused.
    if preset == "open":
        options["evaluation"]["options"]["candidate_source"] = "training_service"
        conflicting = ConfiguredTaskSetup(**options)
        conflicting.validate_research_configuration(config)
        with pytest.raises(ValueError, match="service-only TRAIN"):
            conflicting.prepare_package(load_task_package(config.package))


@pytest.mark.parametrize("name", ["rsibench_gpqa_configured", "godel_gpqa_drop_configured",
                                  "posttrain_aime2025_configured", "aar_sycophancy_configured",
                                  "ai4ai_dpo_configured", "self_weights_gpqa", "self_weights_gpqa_chain",
                                  "self_adapter_gpqa_chain",
                                  "self_harness_gpqa"])
def test_configured_examples_select_one_setup_and_a_registered_plugin(name):
    from multivac_rsi.config_snapshot import thaw_json
    source = Path(__file__).resolve().parents[1] / "examples/run_configs" / (name + ".json")
    config = RunConfig.load(source, overlay=site_patch(source))
    assert config.task_setup == "configured"
    options = thaw_json(config.task_setup_options)
    setup = ConfiguredTaskSetup(**options)
    # Loaded through the entry point of the plugin distribution that registers it.
    from multivac_rsi.task_evaluation import resolve_task_evaluation
    entry, _options = resolve_task_evaluation(options["evaluation"]["plugin"], {})
    assert type(setup.plugin).__module__ == entry.value.partition(":")[0].strip()
    assert not type(setup.plugin).__module__.startswith("multivac_rsi.")
    for ref in options.get("agent", {}).get("brief", ()):
        assert (config.package / ref.split(":", 1)[1]).is_file()


def _bound(tmp_path, options):
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(package)
    backend = LocalProcessBackend(tmp_path / "units")
    host = Host.from_task_package(package, backend, config.run_dir, defer_evaluation=True)
    stage = setup.prepare_agent(host, package)
    mount = host.run_dir / "agent-child"
    mount.mkdir()
    compute = SimpleNamespace(host_mount_path=lambda lease: mount, agent_mount_path=lambda lease: "/research/work")
    setup.bind_worker(host, package, compute, "lease")
    host.close()
    setup.close(host)
    return config, package, setup, backend, stage, mount, compute


def test_rebind_takes_only_the_workspace_this_run_already_bound(tmp_path, plugin):
    """A replacement worker lease is this run's only if it kept this workspace.

    Everything :meth:`bind_worker` did is a property of that one directory, and
    it is a per-lease child of the run directory, so a replacement that resolved
    to a different one would be a fresh, empty workspace. Re-seeding it would
    throw away every candidate the run has produced, so this verifies and
    refuses rather than binding anything again. acc11o-1124a (2026-11-25) is the
    run that needs it: thirty completed attempts, then its worker was gone
    before the session was staged.
    """
    config, package, setup, backend, stage, mount, compute = _bound(tmp_path, _options(tmp_path))
    host = SimpleNamespace(run_dir=config.run_dir)
    (mount / "solver.txt").write_text("the candidate this run produced")

    assert setup.rebind_worker(host, package, compute, "replacement") == mount
    # Verified, not re-seeded.
    assert (mount / "solver.txt").read_text() == "the candidate this run produced"

    # A directory seeded exactly like this run's, and still not this run's. The
    # bare one below is refused by the seed check further down whether or not
    # the mount is compared, so it pinned the comparison through nothing: the
    # N7 mutation of the c3dd32e7 review turned that case red with "is missing
    # solver.txt". This one can only be refused by the mount itself, and it is
    # asked first so that it is the case a reverted comparison answers.
    twin = config.run_dir / "a-twin-child"
    shutil.copytree(mount, twin)
    seeded = SimpleNamespace(host_mount_path=lambda lease: twin,
                             agent_mount_path=compute.agent_mount_path)
    with pytest.raises(ValueError, match="did not keep"):
        setup.rebind_worker(host, package, seeded, "replacement")

    elsewhere = config.run_dir / "another-child"
    elsewhere.mkdir()
    other = SimpleNamespace(host_mount_path=lambda lease: elsewhere,
                            agent_mount_path=lambda lease: "/research/work")
    with pytest.raises(ValueError, match="did not keep"):
        setup.rebind_worker(host, package, other, "replacement")

    taken = mount / "data/data.txt"
    body = taken.read_bytes()
    taken.unlink()
    with pytest.raises(ValueError, match="is missing"):
        setup.rebind_worker(host, package, compute, "replacement")
    taken.write_bytes(body)

    (stage / ".rsi/submission_workspace.json").write_text(
        '{"workspace":"/different","path_mode":"workspace_relative"}')
    with pytest.raises(ValueError, match="mapping differs"):
        setup.rebind_worker(host, package, compute, "replacement")


def test_restore_rebinds_retained_workspace_without_restaging(tmp_path, plugin):
    FakeEvaluation.supports_resume = True
    try:
        config, package, setup, backend, stage, mount, compute = _bound(tmp_path, _options(tmp_path))
        (mount / "solver.txt").write_text("retained Agent edit")
        retained = {path: path.read_bytes() for path in (mount / "solver.txt", stage / ".rsi/opening_brief.md")}
        resumed = Host.from_task_package(package, backend, config.run_dir, defer_evaluation=True, resume=True)
        try:
            setup.restore_worker(resumed, package, compute, "restored-lease")
            assert resumed._eval_broker._resume
            assert set(resumed._eval_broker._reference_candidates) == {"initial"}
            restored = plugin[0].calls[plugin[0].calls.index(("restore",)):]
            assert restored[1] == ("bind", "agent-child", "retained Agent edit", True)
            assert all(path.read_bytes() == body for path, body in retained.items())
            (stage / ".rsi/submission_workspace.json").write_text('{"workspace":"/different"}')
            with pytest.raises(ValueError, match="mapping differs"):
                setup.restore_worker(resumed, package, compute, "wrong-lease")
        finally:
            resumed.close()
        historical = tmp_path / "other-version/control"
        historical.mkdir(parents=True)
        (historical / "authority.json").write_text(json.dumps({"configuration": {"run_intent": {
            "evaluation": {"evaluator_runtime": {"fingerprint": "different-version"}}}}}))
        with pytest.raises(ValueError, match="version differs"):
            ConfiguredTaskSetup(**_options(tmp_path)).restore_package(package, historical.parent)
    finally:
        del FakeEvaluation.supports_resume


def test_restore_is_refused_for_plugins_without_resume_support(tmp_path, plugin):
    config, package, setup, backend, _stage, _mount, compute = _bound(tmp_path, _options(tmp_path))
    resumed = Host.from_task_package(package, backend, config.run_dir, defer_evaluation=True, resume=True)
    try:
        with pytest.raises(ValueError, match="does not support restoration"):
            setup.restore_worker(resumed, package, compute, "restored-lease")
    finally:
        resumed.close()


def test_godel_retry_and_concurrency_are_optional_validated_protocol_fields():
    from multivac_rsi_evals_solvers.godel import GodelSolverEvaluation
    policy = {"base_url": "http://provider/v1", "model": "m", "api_key_env": "KEY", "temperature": 0.0,
              "max_tokens": 8, "timeout_s": 60, "max_calls_per_row": 1, "max_total_tokens": 100,
              "output_limit_parameter": "max_tokens"}
    def evaluation(extra=None, **kwargs):
        return GodelSolverEvaluation(evaluator_compute={}, image="i", policy_model={**policy, **(extra or {})},
                                     datasets={}, reference_id="initial", **kwargs)
    plain = evaluation()
    plain._validate_policy()
    assert "row_concurrency" not in plain.execution  # Unchanged default protocol identity.
    evaluation({"transport_retries": 3, "blocked_prompts": "score_wrong"}, row_concurrency=16)._validate_policy()
    for extra, kwargs in (({"transport_retries": -1}, {}), ({"transport_retries": 11}, {}),
                          ({"blocked_prompts": "skip"}, {}),
                          ({"undeclared": 1}, {}), ({}, {"row_concurrency": 0}), ({}, {"row_concurrency": 65})):
        with pytest.raises(ValueError):
            evaluation(extra, **kwargs)._validate_policy()


def test_godel_budget_scope_is_an_optional_validated_protocol_field():
    from multivac_rsi_evals_solvers.godel import GodelSolverEvaluation
    policy = {"base_url": "http://provider/v1", "model": "m", "api_key_env": "KEY", "temperature": 0.0,
              "max_tokens": 8, "timeout_s": 60, "max_calls_per_row": 1, "max_total_tokens": 100,
              "output_limit_parameter": "max_tokens"}
    def evaluation(extra):
        return GodelSolverEvaluation(evaluator_compute={}, image="i", policy_model={**policy, **extra},
                                     datasets={}, reference_id="initial")
    evaluation({"budget_scope": "run"})._validate_policy()
    evaluation({"budget_scope": "evaluation"})._validate_policy()
    evaluation({"budget_scope": "evaluation", "max_run_tokens": 100})._validate_policy()
    for extra in ({"budget_scope": "trial"}, {"max_run_tokens": 1000},
                  {"budget_scope": "evaluation", "max_run_tokens": 99},
                  {"budget_scope": "evaluation", "max_run_tokens": "1000"}):
        with pytest.raises(ValueError):
            evaluation(extra)._validate_policy()


def test_overrides_replace_package_budget_and_stop_for_this_run(tmp_path, plugin):
    config, package = _package(tmp_path)
    # Tightening: a package that declares no budget_ceilings binds every field.
    options = {**_options(tmp_path), "overrides": {"budget": {"gpu_s": 5000, "lease_count": 50},
                                                   "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 3}}}
    prepared = ConfiguredTaskSetup(**options).prepare_package(package)
    assert prepared.task_spec.budget.gpu_s == 5000 and prepared.task_spec.budget.lease_count == 50
    assert prepared.task_spec.budget.wall_s == package.task_spec.budget.wall_s
    stop = {"mode": "attempts", "min_attempts": 2, "max_attempts": 3}
    assert dict(prepared.host.run_intent.stop) == stop
    assert prepared.task_spec.extra["iteration_stop"] == stop
    assert prepared.agent.task["extra"]["iteration_stop"] == stop
    assert prepared.agent.budget_summary["gpu_s"] == 5000
    # No stale package stop is left where the Agent reads its goals.
    for goals in (prepared.task_spec.extra.get("evaluation_goals"), prepared.agent.evaluation_goals):
        for target in (goals or {}).get("targets", ()):
            assert target.get("stop", stop) == stop
    # Nor on the evaluation target inside the frozen run intent, which is the
    # fourth copy of this one policy and the only one an override used to miss.
    # aisle-color4targets-smoke-20261118a froze run_intent.stop {1,1} beside
    # run_intent.evaluation.stop {5,15}; the second was read as a 5-15 round
    # window the Agent had been given, and the run was launched on that reading.
    assert dict(prepared.host.run_intent.evaluation["stop"]) == stop
    # And the run says what it did to the package's declared budget.
    record = prepared.task_spec.extra["agent_iteration_budget"]
    assert record["effective"] == stop and record["configured_as"] == "overrides.stop"


def test_the_unambiguous_override_spelling_sets_the_same_budget(tmp_path, plugin):
    """``overrides.iteration_stop`` is the name of the thing being set.

    ``overrides.stop`` keeps working, because 84 example run configs and every
    launch config in the development records use it, and the composed run now
    records which spelling reached it.
    """
    stop = {"mode": "attempts", "min_attempts": 2, "max_attempts": 3}
    config, package = _package(tmp_path)
    prepared = ConfiguredTaskSetup(**{**_options(tmp_path),
                                      "overrides": {"iteration_stop": stop}}).prepare_package(package)
    assert prepared.task_spec.extra["iteration_stop"] == stop
    assert dict(prepared.host.run_intent.stop) == stop
    assert dict(prepared.host.run_intent.evaluation["stop"]) == stop
    assert prepared.task_spec.extra["agent_iteration_budget"]["configured_as"] == "overrides.iteration_stop"
    # Both spellings, differing, is refused rather than resolved.
    with pytest.raises(ValueError, match="given twice and differently"):
        ConfiguredTaskSetup(**{**_options(tmp_path),
                               "overrides": {"stop": stop,
                                             "iteration_stop": {"mode": "attempts", "min_attempts": 1,
                                                                "max_attempts": 1}}})


def test_a_run_that_narrows_the_packages_budget_says_so_in_the_journal(tmp_path, plugin):
    """The row an operator reading the trajectory from the top sees first.

    The launch config of aisle-color4targets-smoke-20261118a cut a declared
    5-15 attempts to 1-1. Nothing in the journal, the run summary, the console
    or the operator notes said the package had asked for more, so the run was
    believed to have 5-15 rounds while it had exactly one; it did one round and
    went to the final protocol, exactly as configured.
    """
    config, package = _package(tmp_path)
    declared = dict(package.task_spec.extra["iteration_stop"])
    narrow = {"mode": "attempts", "min_attempts": 1, "max_attempts": 1}
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": {"stop": narrow}})
    prepared = setup.prepare_package(package)
    host = Host.from_task_package(prepared, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    try:
        setup.prepare_agent(host, prepared)
        rows = [row for row in host.trajectory_journal().load()
                if row["event"] == "agent_iteration_budget"]
        assert len(rows) == 1, "exactly one budget row, at launch"
        row = rows[0]
        assert row["narrowed"] is True and row["differs_from_package"] is True and row["ok"] is False
        assert row["effective"]["max_attempts"] == 1
        # The package declares ``agent_decides``: no cap, the Agent iterates
        # until it is done. One attempt over that is the sharpest narrowing
        # there is, and no declared number had to get smaller for it to be one.
        assert declared == {"mode": "agent_decides"}
        assert row["package_declared"]["mode"] == "agent_decides"
        assert row["configured_as"] == "overrides.stop"
        assert "1-1 attempts" in row["reason"] and "agent_decides" in row["reason"]
        assert "attempts" in row["means"]
        # And rendered, so the .md beside the jsonl carries it too.
        assert "agent_iteration_budget" in host.trajectory_journal().render()
    finally:
        host.close()


def test_the_evaluator_environment_is_settable_per_run(tmp_path, plugin):
    """`overrides.evaluation.evaluator_env` reaches the evaluator's runtime.

    The case it exists for is outbound network access. A leased unit on a
    deployment like this one sets no proxy variable of its own, so a library
    whose work is to reach an endpoint needs the proxy *named in
    configuration* -- and until this existed the only place to put it was the
    task package, which every run on that package shares. The value itself is a
    site value: a fragment writes `REPLACE_WITH_EGRESS_PROXY` and
    `scripts/launch_example.py` substitutes it.

    It merges with the package's own environment rather than replacing it,
    because the package's entries are what make the evaluator work at all.
    """
    config, package = _package(tmp_path)
    raw = package.host.run_intent.to_dict()
    assert "evaluator_runtime" in raw["evaluation"], "the package's own runtime is the base"
    overrides = {"evaluation": {"evaluator_env": {"HTTPS_PROXY": "http://a-proxy:1",
                                                  "no_proxy": "localhost,127.0.0.1"}}}
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})
    prepared = setup.prepare_package(package)
    env = prepared.host.run_intent.evaluation["evaluator_runtime"]["env"]
    assert env["HTTPS_PROXY"] == "http://a-proxy:1"
    assert env["no_proxy"] == "localhost,127.0.0.1"


def test_a_credential_cannot_be_set_as_an_evaluator_environment(tmp_path, plugin):
    """`evaluator_env` is written in a config fragment, which is a tracked file."""
    overrides = {"evaluation": {"evaluator_env": {"OPENAI_API_KEY": "sk-whatever"}}}
    with pytest.raises(ValueError, match="must not carry a credential"):
        ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})


def test_the_two_waiting_limits_are_settable_per_run(tmp_path, plugin):
    """Both used to be package-only. The gateway already read
    `provisioning_timeout_s` off `TaskSpec.extra`, but `overrides` did not
    accept it, so the only way to set it was to edit the task package every
    run on that package shares; the outside-step deadline was not reachable
    from a run configuration at all."""
    from multivac_rsi.human_step import OutsidePolicy, Unreturned
    config, package = _package(tmp_path)
    overrides = {"provisioning_timeout_s": 240,
                 "outside_step": {"deadline_s": 3600, "unreturned": "stop"}}
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})
    package = setup.prepare_package(package)
    spec = package.task_spec
    assert spec.extra["provisioning_timeout_s"] == 240
    assert spec.extra["outside_step"] == {"deadline_s": 3600, "unreturned": "stop"}
    policy = OutsidePolicy.from_task(spec)
    assert policy.deadline_s == 3600.0 and policy.unreturned is Unreturned.STOP
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"),
                                  config.run_dir, defer_evaluation=True)
    try:
        assert host.gateway._provisioning_timeout_s == 240.0
    finally:
        host.close()


def test_a_run_can_switch_the_provisioning_deadline_off(tmp_path, plugin):
    """0 disables it, the same convention the inactivity deadline uses, and a
    run has to be able to say so without the package saying it."""
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": {"provisioning_timeout_s": 0}})
    package = setup.prepare_package(package)
    assert package.task_spec.extra["provisioning_timeout_s"] == 0
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"),
                                  config.run_dir, defer_evaluation=True)
    try:
        assert host.gateway._provisioning_timeout_s == 0.0
    finally:
        host.close()


@pytest.mark.parametrize("overrides, message", [
    ({"budget": {"gpus": 1}}, "unknown fields"),
    ({"budget": {"gpu_s": -1}}, "non-negative"),
    ({"stop": {"mode": "attempts", "min_attempts": 3, "max_attempts": 1}}, "max_attempts"),
    ({"limits": {}}, "unknown fields"),
    ({"provisioning_timeout_s": -1}, "non-negative"),
    ({"provisioning_timeout_s": "soon"}, "non-negative"),
    ({"provisioning_timeout_s": True}, "non-negative"),
    ({"outside_step": 5}, "must be an object"),
    ({"outside_step": {"deadline": 60}}, r"overrides\.outside_step has unknown fields"),
    ({"outside_step": {"unreturned": "ignore"}}, "unreturned must be one of"),
    ({"outside_step": {"unreturned": "re_ask", "re_asks": 0}}, "carry_forward spelled misleadingly"),
])
def test_invalid_overrides_are_rejected(tmp_path, plugin, overrides, message):
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})


_RECEIPT = {"schema_version": 1, "images": [{"role": "infer", "adapter": "vllm_batch", "image": "reg/vllm@sha256:" + "a" * 64,
                                              "python": "/usr/bin/python3", "version_package": "vllm",
                                              "packages": {"vllm": "1.0"}}]}


def test_access_overrides_open_roles_images_and_feedback_for_this_run(tmp_path, plugin):
    config, package = _package(tmp_path)
    overrides = {"roles": {"infer": {"max_gpu": 1, "allow_session": True, "direct_ssh": True}},
                 "service_only_roles": ["train"],
                 "lease_images": {"infer": "framework:infer/vllm_batch", "train": "reg/train@sha256:" + "b" * 64},
                 "evaluation": {"metrics": [{"id": "invalid_rate", "direction": "minimize", "public": True},
                                            {"id": "score", "minimum_delta": 0.01}]}}
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})
    setup.validate_research_configuration(SimpleNamespace(training=None, framework_images=_RECEIPT))
    prepared = setup.prepare_package(package)
    spec = prepared.task_spec
    infer = next(policy for role, policy in spec.roles.items() if role.value == "infer")
    assert (infer.max_gpu, infer.allow_session, infer.direct_ssh) == (1, True, True)
    assert spec.extra["service_only_roles"] == ["train"]
    assert spec.extra["lease_images"]["infer"] == _RECEIPT["images"][0]["image"]
    assert spec.extra["lease_images"]["train"].endswith("b" * 64)
    assert prepared.agent.task["gpu_max"]["infer"] == 1
    metrics = {goal["id"]: goal for goal in prepared.host.run_intent.evaluation["metrics"]}
    assert metrics["score"]["minimum_delta"] == 0.01 and metrics["score"]["direction"] == "maximize"
    assert metrics["invalid_rate"]["direction"] == "minimize"
    assert "invalid_rate" in {goal["id"] for goal in prepared.agent.run_intent["evaluation"]["metrics"]}
    access = setup.access_summary(prepared)
    assert access["infer"] == {"route": "direct", "max_gpu": 1, "session": True, "direct_ssh": True,
                               "image": _RECEIPT["images"][0]["image"]}
    assert access["train"]["route"] == "service"
    # Untouched package values stay as they were.
    assert spec.roles == {**package.task_spec.roles, **{role: policy for role, policy in spec.roles.items()
                                                         if role.value == "infer"}}


def test_access_overrides_reach_the_gateway_and_the_agent_inventory(tmp_path, plugin):
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": {"service_only_roles": ["train"]}})
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir, defer_evaluation=True)
    try:
        assert host.gateway.agent_request_routes()["train"]["direct"] is False
        assert host.gateway.agent_request_routes()["infer"]["direct"] is True
        stage = setup.prepare_agent(host, package)
        inventory = json.loads((stage / ".rsi/inventory.json").read_text())
        assert inventory["compute_access"]["train"]["route"] == "service"
    finally:
        host.close()


@pytest.mark.parametrize("overrides, message", [
    ({"roles": {"infer": {"gpus": 1}}}, "unknown fields"),
    ({"roles": {"oracle": {"max_gpu": 1}}}, "oracle"),
    ({"service_only_roles": ["train", "train"]}, "distinct"),
    ({"lease_images": {"infer": "framework:vllm_batch"}}, "framework:<role>/<adapter>"),
    ({"evaluation": {"feedback": "per_item"}}, "must be one of aggregate, none, per_task"),
    ({"evaluation": {"metrics": [{"direction": "minimize"}]}}, "with an id"),
])
def test_invalid_access_overrides_are_rejected(tmp_path, plugin, overrides, message):
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})


@pytest.mark.parametrize("overrides, receipt, message", [
    ({"roles": {"infer": {"direct_ssh": True, "allow_session": False}}}, None, "direct_ssh requires allow_session"),
    ({"lease_images": {"infer": "framework:infer/vllm_batch"}}, None, "no single entry"),
    ({"lease_images": {"train": "framework:train/llamafactory"}}, _RECEIPT, "no single entry"),
])
def test_access_overrides_pass_the_package_checks(tmp_path, plugin, overrides, receipt, message):
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})
    setup.validate_research_configuration(SimpleNamespace(training=None, framework_images=receipt))
    with pytest.raises(ValueError, match=message):
        setup.prepare_package(package)


def test_configured_brief_can_replace_the_package_brief(tmp_path, plugin):
    config, package = _package(tmp_path)
    options = _options(tmp_path)
    options["agent"]["package_brief"] = False
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir, defer_evaluation=True)
    try:
        brief = (setup.prepare_agent(host, package) / ".rsi/opening_brief.md").read_text()
        assert "Improve a code candidate" not in brief and "select a final attempt" in brief
    finally:
        host.close()
        setup.close(host)


def test_the_unselected_fallback_is_a_run_configuration_choice(tmp_path, plugin):
    """What finalization does without a selection belongs to the run, not the package."""
    setup = ConfiguredTaskSetup(**{**_options(tmp_path),
                                   "overrides": {"unselected_fallback": "best_scored"}})
    assert setup.overrides["unselected_fallback"] == "best_scored"
    # Omitting it is the platform's previous behaviour.
    assert "unselected_fallback" not in ConfiguredTaskSetup(**_options(tmp_path)).overrides


def test_an_unknown_unselected_fallback_is_refused_before_the_run_starts(tmp_path, plugin):
    """It is read at the very end of a run, so a typo would surface after the spend."""
    with pytest.raises(ValueError, match="unselected_fallback must be one of"):
        ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": {"unselected_fallback": "best"}})
    with pytest.raises(ValueError, match="unselected_fallback must be one of"):
        ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": {"unselected_fallback": True}})
    configured._check_finalization({"unselected_fallback": "none"})
    configured._check_finalization({})


def test_a_parent_carved_budget_may_exceed_the_child_package(tmp_path, plugin):
    """The carve is the parent's to bound; a standalone run still may not raise."""
    config, package = _package(tmp_path)
    options = {**_options(tmp_path), "overrides": {"budget": {"lease_count": package.task_spec.budget.lease_count + 100}}}
    with pytest.raises(ValueError, match="lease_count"):
        ConfiguredTaskSetup(**options).prepare_package(package)
    setup = ConfiguredTaskSetup(**options)
    setup.budget_carved_by_parent = True
    prepared = setup.prepare_package(package)
    assert prepared.task_spec.budget.lease_count == package.task_spec.budget.lease_count + 100


class DeclaresOneKindSetsAnother(FakeEvaluation):
    """A plugin that contradicts its own capability declaration."""
    declared_kind = "harness"
    prepared_kind = "weights"

    def evaluation_fields(self):
        return {"candidate_kind": self.declared_kind}

    def prepare(self, context):
        fields = dict(super().prepare(context))
        fields["candidate_kind"] = self.prepared_kind
        return fields


def _with_plugin(monkeypatch, factory):
    created = []
    def load(name, options):
        created.append(factory(**options))
        return created[-1]
    monkeypatch.setattr(configured, "load_task_evaluation", load)
    resolvable(monkeypatch, factory)
    return created


def test_prepare_may_not_set_a_candidate_kind_the_launch_check_was_not_told_about(tmp_path, monkeypatch):
    """The launch check reads the declaration; prepare sets the real kind.

    Nothing compared them, so a run could pass "training produces what the gate
    scores" about one kind and then score another -- found out at the gate,
    after the training it was meant to protect.
    """
    _with_plugin(monkeypatch, DeclaresOneKindSetsAnother)
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**_options(tmp_path))
    with pytest.raises(ValueError) as refused:
        setup.prepare_package(package)
    message = str(refused.value)
    assert "harness" in message and "weights" in message, message
    assert "does not score" in message


def test_a_prepare_that_keeps_its_declaration_is_prepared_as_before(tmp_path, monkeypatch):
    """The control: agreeing is not refused, and the kind still reaches the intent."""
    class Agrees(DeclaresOneKindSetsAnother):
        prepared_kind = DeclaresOneKindSetsAnother.declared_kind

    _with_plugin(monkeypatch, Agrees)
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**_options(tmp_path))
    prepared = setup.prepare_package(package)
    assert prepared.host.run_intent.evaluation["candidate_kind"] == "harness"


def test_the_transient_retry_and_drain_limits_are_settable_per_run(tmp_path, plugin):
    """FIX-B-2: the gateway reads `transient_retry_*` and the Host reads
    `evaluation_drain_timeout_s` off `TaskSpec.extra`, but `overrides` did not
    accept them, so only the task package could set them."""
    config, package = _package(tmp_path)
    overrides = {"transient_retry_attempts": 2, "transient_retry_total_s": 120,
                 "evaluation_drain_timeout_s": 1800}
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides})
    package = setup.prepare_package(package)
    assert {key: package.task_spec.extra[key] for key in overrides} == overrides
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"),
                                  config.run_dir, defer_evaluation=True)
    try:
        assert host.gateway._transient_retry_attempts == 2
        assert host.gateway._transient_retry_total_s == 120.0
        from multivac_rsi.host import evaluation_drain_timeout_s
        assert evaluation_drain_timeout_s(host.task) == 1800.0
    finally:
        host.close()


@pytest.mark.parametrize("key,value", [("transient_retry_attempts", -1),
                                       ("evaluation_drain_timeout_s", -5)])
def test_a_bad_retry_or_drain_override_is_refused_when_the_host_is_built(tmp_path, plugin, key, value):
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": {key: value}})
    package = setup.prepare_package(package)
    with pytest.raises(ValueError, match=key):
        Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"),
                               config.run_dir, defer_evaluation=True)


# ------------------------------------- how this run carries its service commands
def _policy(spec, role):
    from multivac_rsi.service_execution import ServiceExecutionPolicy

    return ServiceExecutionPolicy.from_task(spec, role)


def test_without_an_override_a_package_that_says_nothing_still_carries_commands_sync(tmp_path, plugin):
    """The default, so the override below is the only difference that follows."""
    config, package = _package(tmp_path)
    prepared = ConfiguredTaskSetup(**_options(tmp_path)).prepare_package(package)
    assert "service_execution" not in prepared.task_spec.extra
    assert _policy(prepared.task_spec, "train").mode == "sync"
    assert _policy(prepared.task_spec, "infer").mode == "sync"
    # And a backend with no tracked execution carries it, which is what a
    # package-level declaration would have taken away from every run of that
    # package.
    host = Host.from_task_package(prepared, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    host.close()


def test_a_run_may_declare_tracked_execution_without_editing_the_shared_package(tmp_path, plugin):
    """The decision belongs to the run: the package is shared with other runs.

    ``extra.service_execution`` could only be written in the task package, and
    a package hosts more than one kind of run -- ``osworld_harness`` and
    ``wildclawbench_openclaw`` each carry a harness variant and a weights
    variant. Declaring tracked there refuses every harness run on a backend
    without the capability, the local-process path among them. So a run says it
    for itself, and the package file is left exactly as it was.
    """
    config, package = _package(tmp_path)
    before = (config.package / "task.json").read_text(encoding="utf-8")
    overrides = {"service_execution": {"train": {"mode": "tracked", "poll_interval_s": 2.0},
                                       "infer": {"mode": "tracked", "poll_interval_s": 2.0}}}
    prepared = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides}).prepare_package(package)
    # The prepared spec is what the services read, so this is the policy the
    # run really uses.
    for role in ("train", "infer"):
        policy = _policy(prepared.task_spec, role)
        assert policy.mode == "tracked" and policy.poll_interval_s == 2.0
    # Nothing was written to the package, so another run of it is unaffected.
    assert (config.package / "task.json").read_text(encoding="utf-8") == before


def test_the_override_merges_with_what_the_package_declared_role_by_role(tmp_path, plugin):
    """A readiness window the package declared is not dropped by a mode override.

    ``rsibench_aime_self27b`` declares ``{"train": {"ready_timeout_s": 172800}}``
    and no mode. A run that wants tracked commands is answering a different
    question, and a replacing override would silently take that two-day window
    down to the default -- on a training job that needs it.
    """
    from dataclasses import replace

    from multivac_rsi.spec import TaskSpec

    config, package = _package(tmp_path)
    spec = package.task_spec
    replace(spec, extra={**spec.extra, "service_execution": {"train": {"ready_timeout_s": 172800}}}).save(
        config.package / "task.json")
    package = load_task_package(config.package)
    overrides = {"service_execution": {"train": {"mode": "tracked"}}}
    prepared = ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": overrides}).prepare_package(package)
    policy = _policy(prepared.task_spec, "train")
    assert policy.mode == "tracked"
    assert policy.ready_timeout_s == 172800
    assert isinstance(prepared.task_spec, TaskSpec)


@pytest.mark.parametrize("override, message", [
    ({"train": {"mode": "tracked"}, "deploy": {"mode": "tracked"}},
     "declares policies for train, infer or both"),
    ({}, "declares policies for train, infer or both"),
    ({"train": {"mode": "tracked", "timeout_s": 5}}, "overrides.service_execution.train"),
    ({"train": {"mode": "watched"}}, "mode must be sync or tracked"),
    ({"train": {"mode": "tracked", "poll_interval_s": 0}}, "poll interval must be finite and positive"),
    ({"train": ["tracked"]}, "overrides.service_execution.train must be an object"),
])
def test_an_unsound_service_execution_override_is_refused_when_the_configuration_is_read(tmp_path, override,
                                                                                        message):
    """Refused where it was written, not by the first Host that reads it.

    The rules are ``ServiceExecutionPolicy``'s own -- the same ones the task
    package's declaration is held to -- so the same text is refused for the
    same reason wherever it was written, and an operator hears it before a run
    starts rather than after.
    """
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**{**_options(tmp_path), "overrides": {"service_execution": override}})


def test_the_access_override_names_are_sliced_by_index_so_their_order_is_pinned():
    """``_access`` slices ``_ACCESS`` by index, which no test used to notice.

    ``keys = _ACCESS[:4] if lease_images else _ACCESS[:3]`` is which overrides
    that method applies. Inserting a name anywhere in the first five silently
    changes that set -- it would drop ``lease_images`` or ``service_only_roles``
    out of the launch check's view, with every test still green. So the order
    is the contract until the slice is replaced by names.
    """
    assert configured._ACCESS[:4] == ("roles", "agent_requestable", "service_only_roles", "lease_images")
    assert configured._ACCESS[4] == "evaluation"
    assert "service_execution" in configured._ACCESS[5:]


def _launch_refusal(tmp_path, package_policies, run_policies):
    """Run a configured run to the point of the startup check and return the refusal."""
    from dataclasses import replace

    from multivac_rsi.run_config import run_from_config
    from multivac_rsi.spec import TaskSpec
    from test_run_config import worker_settings

    path, raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial solver")
    (config.package / "agent_protocol.md").write_text("Submit solver.txt and select a final attempt.")
    if package_policies is not None:
        spec = TaskSpec.load(config.package / "task.json")
        replace(spec, extra={**spec.extra, "service_execution": package_policies}).save(
            config.package / "task.json")
    overrides = {} if run_policies is None else {"service_execution": run_policies}
    # The compute backend is still the local-process one, which declares no
    # tracked executions; the transport is only what this setup binds to.
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    raw["task_setup"] = {"plugin": "configured",
                         "options": {**_options(tmp_path), "overrides": overrides}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        run_from_config(RunConfig.load(path))
    return str(refusal.value)


def test_the_refusal_names_the_file_the_mode_itself_came_from(tmp_path, plugin):
    """Which file to edit is the ``mode`` key's provenance, not the block's.

    A run may override a role for a reason that has nothing to do with the
    mode -- a readiness window, say -- while the tracked mode is the task
    package's. Deciding provenance by "does the overrides block mention this
    role" then sends the operator to the run configuration, where deleting
    what they find changes nothing and the refusal repeats. So the question is
    narrower: did the run's override for this role carry ``mode``.
    """
    message = _launch_refusal(tmp_path, {"train": {"mode": "tracked"}},
                              {"train": {"ready_timeout_s": 172800}})
    assert "service_execution.train" in message and "tracked" in message
    assert "its task package" in message
    assert "run configuration" not in message


def test_a_run_level_tracked_override_is_refused_at_startup_and_names_the_run_configuration(tmp_path, plugin):
    """The refusal has to say which file to edit, and the two are different files.

    By the time the check reads it the mode is in the prepared spec, whether
    the package declared it or this run's overrides did. One of those files is
    shared with every other run of the same package, so an operator sent to the
    wrong one changes other runs to fix this one.
    """
    from multivac_rsi.run_config import run_from_config
    from test_run_config import worker_settings

    path, raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial solver")
    (config.package / "agent_protocol.md").write_text("Submit solver.txt and select a final attempt.")
    overrides = {"service_execution": {"train": {"mode": "tracked", "poll_interval_s": 2.0}}}
    # The compute backend is still the local-process one, which declares no
    # tracked executions; the transport is only what this setup binds to.
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    raw["task_setup"] = {"plugin": "configured",
                         "options": {**_options(tmp_path), "overrides": overrides}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        run_from_config(RunConfig.load(path))
    message = str(refusal.value)
    assert "service_execution.train" in message and "tracked" in message
    # Where it was written, and what the backend lacks.
    assert "task_setup.options.overrides.service_execution" in message
    assert "run configuration" in message
    assert "local-process" in message and "tracked_executions=False" in message
    assert "begin_execution" in message and "detached tracking" in message
