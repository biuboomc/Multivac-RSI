"""checked-plan-weights: Driver weights scored by sessions under a fixed harness.

``checked-plan-harness`` with the two roles swapped. The candidate is an
adapter the run's training service produced; the harness its sessions run
under is the generation's, frozen Host-side; the comparison arm is the
pristine base served with no adapter at all.

The candidate's own vLLM lease and the sessions themselves are replaced here
by canned replies -- everything after them is real: the fixed harness the
sessions are handed, plan extraction, the packed plan program, the offline
checker leases, the metrics, the receipt, and the two declarations the launch
check reads before anything is leased.
"""
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat import launch_readiness as readiness
from rsiplat.agent_driver import AgentDriverSpec
from rsiplat.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from rsiplat.spec import BudgetSpec
from rsiplat.task_evaluation import TaskContext
from rsiplat_evals_solvers import plan_harness_backend as harness_module
from rsiplat_evals_solvers import plan_weights_backend as weights_module
from rsiplat_evals_solvers.plan_weights import PlanWeightsEvaluation
from test_plan_harness_evaluation import ROOT, canned, harness, package, source
from test_solver_checker_evaluation import IMAGE

ADAPTER_CONFIG = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"],
                  "base_model_name_or_path": "base"}


def base_model(root):
    """A stand-in for the configured base: what the scorer checks for, nothing more."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (root / "model-00001-of-00001.safetensors").write_bytes(b"\0" * 64)
    return root


def adapter(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_config.json").write_text(json.dumps(ADAPTER_CONFIG))
    (root / "adapter_model.safetensors").write_bytes(b"\0" * 32)
    return root


def plugin(tmp_path, **changes):
    options = dict(evaluator_compute={"backend": "local", "options": {"root": str(tmp_path / "units")}},
        image=IMAGE, source="toy", reference_id="pristine_model", suite="toy plans", require_offline=False,
        splits={"dev": ["a"], "practice": ["f"], "validation": ["b", "c"], "test": ["d", "e"]},
        agent_splits=["dev", "practice"], feedback_split="practice", final_split="validation",
        checker={"argv": ["python3", "{checker}/check.py", "{instance}", "{output}"], "timeout_s": 20},
        metric={"id": "mean_items", "objective": "minimize", "score": "objective", "infeasible_score": 99.0},
        session_brief="session_brief.md", prompt_files=["items.json"], plan={"output": "picked.json"},
        session={"worker_image": IMAGE, "runtime_source_root": str(ROOT), "cpu": 2},
        counts={"solved": {"field": "feasible", "equals": True, "direction": "maximize"}},
        held_out={"numbers": ["values"]},
        harness=str(harness(tmp_path / "generation_harness", "Pick the largest values first.")),
        adapter_base=str(base_model(tmp_path / "base")),
        candidate_service={"image": IMAGE, "cpu": 2, "mem_gb": 8})
    options.update(changes)
    return PlanWeightsEvaluation(**options)


def bound(tmp_path, evaluation):
    context = TaskContext(package=package(tmp_path), sources={"toy": source(tmp_path)})
    fields = evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    facts = evaluation.freeze(context)
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    return {**fields, "feedback": "aggregate"}, facts, registry


def served(replies, record):
    """Stand in for the candidate's own vLLM lease: no lease, no server, one endpoint."""
    @contextmanager
    def serve(self):
        record.append(dict(self.candidate_facts))
        self.served = {"form": self.candidate_facts["form"], "served_name": "plan-candidate"}
        yield {"base_url": "http://candidate.invalid/v1", "model": "plan-candidate"}
    sessions, _driver, seen = canned(replies)
    return serve, sessions, seen


@contextmanager
def _no_proxy(self):
    """The metered proxy the sessions reach; its own test is below."""
    yield {"base_url": "http://proxy.invalid/v1"}, {}, None


# -- what the plugin declares -------------------------------------------------------------

def test_the_candidate_is_weights_and_the_backend_says_so(tmp_path):
    evaluation = plugin(tmp_path)
    capabilities = evaluation.evaluation_capabilities()
    assert capabilities.name == "checked_plan_weights" and capabilities.modalities == {"llm"}
    assert capabilities.candidate_kinds == {"weights"}
    target, facts, _registry = bound(tmp_path, evaluation)
    try:
        assert target["adapter"] == "checked_plan_weights" and target["candidate_kind"] == "weights"
        assert target["modality"] == "llm" and target["execution_mode"] == "async"
        assert target["baseline"]["reference_id"] == "pristine_model"
        assert [m["id"] for m in target["metrics"]] == ["mean_items", "feasible_rate", "solved"]
        assert facts["candidate_kind"] == "weights" and facts["candidate_source"] == "training_service"
        # The harness is part of what is measured, so it is part of the identity.
        assert facts["generation_harness_sha256"] == evaluation.protocol["generation_harness_sha256"]
        assert target["evaluator_runtime"]["fingerprint"].startswith("checked-plan-weights@sha256:")
    finally:
        evaluation.close(None)


def test_the_launch_check_reads_the_lease_and_the_producer_it_will_need(tmp_path):
    """Both halves of the 11-18 trap: a weights candidate nothing could score,
    and a GPU ceiling that could not hold the lease that scores it."""
    evaluation = plugin(tmp_path)
    leases = readiness.declared_gpu_leases([("evaluation 'checked-plan-weights'", evaluation)])
    assert leases == [{"label": "evaluation 'checked-plan-weights': the lease serving each candidate "
                                "(candidate_service)", "gpu": 1, "role": "deploy"}]
    assert readiness.declared_candidate_producer("evaluation", evaluation) == "training_service"
    # What the run produces is now what the evaluation consumes.
    assert readiness.check_training_handoff("weights", {"trl": {"weights", "final_model"}},
                                            "checked-plan-weights")["evaluation_candidate_kind"] == "weights"
    driver = [("the managed Driver service 'managed-vllm'", 1, "deploy")]
    train = [("a training lease (trl)", 1, "train")]
    # Under the AISLE packages' own ceiling of one concurrent GPU, the lease
    # that trains a candidate is what cannot start; the lease that serves one
    # fits only because the gateway lets a 1-GPU deploy hand over to a deploy
    # while a self-iteration run's rsi_id keys the overlap.
    with pytest.raises(readiness.LaunchRefusal, match="could never start"):
        readiness.check_gpu_demand(BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=1),
                                   held=driver, on_demand=train, evaluation=leases, rsi_identity=True)
    with pytest.raises(readiness.LaunchRefusal, match="could never be scored"):
        readiness.check_gpu_demand(BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=1),
                                   held=driver, on_demand=(), evaluation=leases, rsi_identity=False)
    fits = readiness.check_gpu_demand(BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=3),
                                      held=driver, on_demand=train, evaluation=leases, rsi_identity=True)
    assert fits["evaluation"] == [{"lease": leases[0]["label"], "gpu": 1, "role": "deploy"}]


def test_the_evaluated_session_is_declared_for_the_preflight(tmp_path):
    agent = SimpleNamespace(driver=AgentDriverSpec(kind="local_serve", base_url="http://m.invalid/v1",
                                                   model="self", image_input=True))
    engine, driver, transport, environment = PlanWeightsEvaluation.evaluated_session(
        {"image_input": True, "session": {"environment": {"RSI_DSH_FILE_TOOLS": "shell"}}}, agent)
    assert engine == "dsh" and driver.image_input is True and transport is None
    assert environment == {"RSI_DSH_FILE_TOOLS": "shell"}
    with pytest.raises(ValueError, match="checked-plan-weights image_input must equal"):
        PlanWeightsEvaluation.evaluated_session({"image_input": True}, SimpleNamespace(
            driver=AgentDriverSpec(kind="local_serve", base_url="http://m.invalid/v1", model="self")))


# -- what a candidate is ------------------------------------------------------------------

def test_an_adapter_is_a_candidate_and_the_configured_base_is_the_comparison_arm(tmp_path):
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        scorer = evaluation.scorer
        assert scorer._candidate(adapter(tmp_path / "cand")) == {
            "form": "adapter", "path": (tmp_path / "cand").resolve(), "rank": 8}
        assert scorer._candidate(tmp_path / "base")["form"] == "base"
        # A full checkpoint that is not the configured base is not scoreable here:
        # a served score belongs to the pair (base, adapter), never to other weights.
        with pytest.raises(ValueError, match="only full model directory it serves is that base"):
            scorer._candidate(base_model(tmp_path / "other"))
        with pytest.raises(ValueError, match="requires adapter_config.json|must be a directory|base"):
            scorer._candidate(harness(tmp_path / "a_harness"))
    finally:
        evaluation.close(None)


def test_the_frozen_pristine_reference_is_accepted_at_the_path_it_is_scored_from(tmp_path):
    """``bind_reference`` freezes a reference into Host storage and scores it
    there, so the comparison arm never arrives at the configured base's path."""
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        frozen = base_model(tmp_path / "run/frozen_candidates/reference-pristine_model/base")
        with pytest.raises(ValueError, match="only full model directory it serves is that base"):
            evaluation.scorer._candidate(frozen)
        evaluation.reference_bound("pristine_model", frozen)
        assert evaluation.scorer._candidate(frozen)["form"] == "base"
        assert evaluation.scorer._candidate(tmp_path / "base")["form"] == "base"
    finally:
        evaluation.close(None)


def test_the_broker_digest_is_the_one_this_backend_expects(tmp_path):
    from rsiplat.monitor import payload_digest
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        candidate = adapter(tmp_path / "cand")
        assert evaluation.candidate_digest(candidate) == payload_digest(kind="weights", answers={}, path=candidate)
    finally:
        evaluation.close(None)


def test_the_served_command_line_is_the_adapter_over_the_base_never_a_merge(tmp_path):
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        scorer = evaluation.scorer
        argv = scorer._serve_argv(Path("/job/base_model"), Path("/job/candidate_adapter"), 8, served="plan-candidate")
        assert "--enable-lora" in argv and "plan-candidate=/job/candidate_adapter" in argv
        assert argv[argv.index("--model") + 1] == "/job/base_model"
        assert int(argv[argv.index("--max-lora-rank") + 1]) >= 8
        plain = scorer._serve_argv(Path("/job/base_model"), None, None, served="plan-candidate")
        assert "--enable-lora" not in plain and plain[plain.index("--served-model-name") + 1] == "plan-candidate"
    finally:
        evaluation.close(None)


# -- one evaluation, end to end -----------------------------------------------------------

@pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")
def test_the_sessions_run_under_the_fixed_harness_driven_by_the_candidate(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    target, _facts, registry = bound(tmp_path, evaluation)
    record = []
    serve, sessions, seen = served({"b": "Largest first.\n```json\n[3]\n```", "c": "```json\n[0, 1, 2, 3]\n```"},
                                   record)
    monkeypatch.setattr(weights_module.PlanWeightsScorer, "_serve_candidate", serve)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_session_driver", _no_proxy)
    candidate = adapter(tmp_path / "cand")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        digest = evaluation.candidate_digest(candidate)
        configured = {**target, "split": "validation", "execution_context": {"candidate_sha256": digest}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/v")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        receipt = runner.receipt(handle)
        assert dict(receipt.metrics) == {"mean_items": 2.5, "feasible_rate": 1.0, "solved": 2.0}
        assert receipt.adapter == "checked_plan_weights" and receipt.model_fingerprint == digest
        # The sessions were handed the frozen generation harness, not the candidate.
        assert seen == [("validation", ["b", "c"], "Pick the largest values first.")]
        assert record == [{"form": "adapter", "path": candidate.resolve(), "rank": 8}]
        facts = json.loads((tmp_path / "eval/v/candidate_weights.json").read_text())
        assert facts["candidate_form"] == "adapter" and facts["candidate_rank"] == 8
        assert (tmp_path / "eval/v/plan_weights.json").is_file()
    finally:
        runner.close()
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")
def test_the_pristine_base_is_scored_through_the_same_evaluator(tmp_path, monkeypatch):
    """The comparison arm is one evaluation of this plugin, not a second configuration."""
    evaluation = plugin(tmp_path)
    target, _facts, registry = bound(tmp_path, evaluation)
    record = []
    serve, sessions, _seen = served({"b": "```json\n[3]\n```", "c": "```json\n[3]\n```"}, record)
    monkeypatch.setattr(weights_module.PlanWeightsScorer, "_serve_candidate", serve)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_session_driver", _no_proxy)
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        pristine = tmp_path / "base"
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(pristine),
                                            "purpose": "reference"}}
        handle = runner.evaluate(pristine, configured, run_dir=tmp_path / "eval/ref")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        assert record == [{"form": "base", "path": pristine.resolve(), "rank": None}]
        assert json.loads((tmp_path / "eval/ref/candidate_weights.json").read_text())["candidate_form"] == "base"
    finally:
        runner.close()
        evaluation.close(None)


# -- the candidate's tokens are metered like the Agent's own ------------------------------

def test_the_sessions_reach_the_candidate_through_the_runs_metered_proxy(tmp_path, monkeypatch):
    import rsiplat.driver_proxy as driver_proxy
    import rsiplat.driver_transport as driver_transport
    scorer = weights_module.PlanWeightsScorer.__new__(weights_module.PlanWeightsScorer)
    spec = AgentDriverSpec(kind="local_serve", base_url="http://10.1.2.3:8000/v1", model="qwen3-8-27b-driver",
                           timeout_s=600)
    journal = SimpleNamespace(append=lambda kind, **fields: None)
    scorer.host = SimpleNamespace(run_dir=tmp_path, trajectory_journal=lambda: journal,
                                  _managed_driver_spec=SimpleNamespace(driver=spec, driver_transport={
                                      "kind": "budgeted_proxy", "bounds_plugin": "vllm-reviewed-context",
                                      "options": {"context": 4096}, "listen_host": "0.0.0.0",
                                      "advertise_host": "10.9.9.9", "port": 0,
                                      "service_binding": "configured-driver", "service_identity": "process"}))
    scorer.session = {"image_input": False, "service": "configured-driver"}
    scorer.candidate_facts = {"form": "adapter", "path": tmp_path / "cand", "rank": 8}
    scorer.served = {}
    seen = {}

    @contextmanager
    def serve(self):
        yield {"base_url": "http://127.0.0.1:45001/v1", "model": "plan-candidate"}

    @contextmanager
    def client(host, driver, transport, *, purpose=None):
        seen.update(driver=driver, transport=transport, purpose=purpose)
        yield "metered-client"

    class Proxy:
        def __init__(self, upstream, **kw):
            seen["upstream"] = upstream
            self.server, self.scope_id, self.api_key = SimpleNamespace(server_port=4321), "scope-1", "proxy-key"

        def start(self):
            pass

        def close(self):
            seen["closed"] = True
    monkeypatch.setattr(weights_module.PlanWeightsScorer, "_serve_candidate", serve)
    monkeypatch.setattr(driver_transport, "configured_model_client", client)
    monkeypatch.setattr(driver_proxy, "DriverStreamProxy", Proxy)
    with scorer._session_driver() as (driver, environment, credential):
        # The worker reaches the Host proxy, never the forward to the candidate.
        assert driver["base_url"] == "http://10.9.9.9:4321/v1" and driver["model"] == "plan-candidate"
        assert "127.0.0.1" not in driver["base_url"]
        assert environment == {driver_transport.SCOPE_ENV: "scope-1"} and credential == "proxy-key"
    assert seen["driver"].base_url == "http://127.0.0.1:45001/v1" and seen["driver"].model == "plan-candidate"
    # The run's bound meters it; the Driver's own service binding does not come along.
    assert seen["transport"]["bounds_plugin"] == "vllm-reviewed-context"
    assert "service_binding" not in seen["transport"] and "service_identity" not in seen["transport"]
    assert seen["purpose"] == "weights_evaluation" and seen["closed"] is True


def test_served_weights_are_refused_without_the_runs_metered_transport(tmp_path, monkeypatch):
    from rsiplat.compute.backend import BackendError
    scorer = weights_module.PlanWeightsScorer.__new__(weights_module.PlanWeightsScorer)
    scorer.host = SimpleNamespace(run_dir=tmp_path)
    scorer.session = {"image_input": False}
    scorer._endpoint_now = {"base_url": "http://127.0.0.1:1/v1", "model": "plan-candidate"}
    with pytest.raises(BackendError, match="unmetered"):
        scorer._driver_spec()


# -- configuration refusals ---------------------------------------------------------------

@pytest.mark.parametrize("changes, message", [
    ({"candidate_source": "agent"}, "candidate_source must be one of"),
    ({"candidate_service": {"image": "plain:latest"}}, "digest"),
    ({"candidate_service": {"image": IMAGE, "cpu": 0}}, "candidate_service.cpu must be positive"),
    ({"candidate_service": {"image": IMAGE, "served_name": "not a name"}}, "served model name"),
    ({"harness": ""}, "harness must name a directory"),
    ({"adapter_base": ""}, "adapter_base must name a directory"),
])
def test_invalid_options_fail_at_construction(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        plugin(tmp_path, **changes)


def test_a_harness_that_is_not_a_harness_fails_before_any_lease(tmp_path):
    evaluation = plugin(tmp_path, harness=str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="harness is not a directory"):
        evaluation.prepare(TaskContext(package=package(tmp_path), sources={"toy": source(tmp_path)}))
