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

from multivac_rsi import launch_readiness as readiness
from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi.spec import BudgetSpec
from multivac_rsi.task_evaluation import TaskContext
from multivac_rsi_evals_solvers import plan_harness_backend as harness_module
from multivac_rsi_evals_solvers import plan_weights_backend as weights_module
from multivac_rsi_evals_solvers.plan_weights import PlanWeightsEvaluation
from test_plan_harness_evaluation import ROOT, canned, harness, package, source
from test_solver_checker_evaluation import IMAGE

ADAPTER_CONFIG = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"],
                  "base_model_name_or_path": "base"}
BASE_SHA = "8bcbfaff14b2b5c1603243474ed25a782ea35f655b3698476f988193b5146d9f"
#: What the shipped configuration declares for the candidate's own endpoint: a
#: bound that meters request bytes plus a declared output cap. A Driver's
#: reviewed-deployment bound cannot admit it (the test below builds both).
CANDIDATE_TRANSPORT = {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits",
                       "options": {"max_output_tokens": 32768}, "listen_host": "0.0.0.0",
                       "advertise_host": "10.0.0.5", "port": 0}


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
        adapter_base=str(base_model(tmp_path / "base")), adapter_base_sha256=BASE_SHA,
        candidate_service={"image": IMAGE, "python": "/usr/bin/python3.12", "cpu": 2, "mem_gb": 8},
        candidate_transport=dict(CANDIDATE_TRANSPORT))
    options.update(changes)
    return PlanWeightsEvaluation(**options)


def bound(tmp_path, evaluation, *, authorize=None):
    """Prepare, freeze and bind the plugin; ``authorize`` stands in for the training service."""
    context = TaskContext(package=package(tmp_path), sources={"toy": source(tmp_path)})
    fields = evaluation.prepare(context)
    action = None if authorize is None else SimpleNamespace(
        authorize_artifact=lambda provenance, path, require_gpu=False: authorize(provenance, path))
    context.host = SimpleNamespace(run_dir=tmp_path / "run", training_action=lambda: action)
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
        self.served = {"form": self.candidate_facts["form"], "served_name": "plan-candidate",
                       "base_directory": str(self.base_directory()),
                       "base_is_host_frozen": self.pristine_reference is not None,
                       "base_sha256": self.adapter_base_sha256}
        yield {"base_url": "http://candidate.invalid/v1", "model": "plan-candidate"}
    sessions, _driver, seen = canned(replies)
    return serve, sessions, seen


def authorized(record):
    """A stand-in for ``training_action.authorize_artifact``: it records what it was asked."""
    def authorize(provenance, path):
        record.append((provenance, Path(path).name))
        if not isinstance(provenance, dict):
            from multivac_rsi.task_actions import TaskActionError
            raise TaskActionError("training artifact provenance is missing")
        return {"job_id": provenance.get("job_id")}
    return authorize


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
    from multivac_rsi.monitor import payload_digest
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
    target, _facts, registry = bound(tmp_path, evaluation, authorize=authorized([]))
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
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": digest,
                                            "artifact_source": {"source": "training", "job_id": "round-1"}}}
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
        # Which base these weights were served over, and what the configuration
        # declared that base to be.
        assert facts["served"]["base_sha256"] == BASE_SHA
        assert facts["served"]["base_directory"] == str((tmp_path / "base").resolve())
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

def test_the_sessions_reach_the_candidate_through_its_own_metered_proxy(tmp_path, monkeypatch):
    import multivac_rsi.driver_proxy as driver_proxy
    import multivac_rsi.driver_transport as driver_transport
    scorer = weights_module.PlanWeightsScorer.__new__(weights_module.PlanWeightsScorer)
    journal = SimpleNamespace(append=lambda kind, **fields: None)
    scorer.host = SimpleNamespace(run_dir=tmp_path, trajectory_journal=lambda: journal)
    scorer.session = {"image_input": False, "request_timeout_s": 600}
    scorer.service = {"served_name": "plan-candidate"}
    scorer.candidate_transport = dict(CANDIDATE_TRANSPORT)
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
        assert driver["base_url"] == "http://10.0.0.5:4321/v1" and driver["model"] == "plan-candidate"
        assert "127.0.0.1" not in driver["base_url"]
        assert environment == {driver_transport.SCOPE_ENV: "scope-1"} and credential == "proxy-key"
    assert seen["driver"].base_url == "http://127.0.0.1:45001/v1" and seen["driver"].model == "plan-candidate"
    # The candidate's own transport and bound, never the Driver's service binding.
    assert seen["transport"]["bounds_plugin"] == "declared-api-limits"
    assert "service_binding" not in seen["transport"]
    assert seen["purpose"] == "weights_evaluation" and seen["closed"] is True


# -- the candidate's own server ------------------------------------------------------------

def test_the_candidates_server_loads_a_cache_manager_that_is_in_its_lease(tmp_path, monkeypatch):
    """The 11-19 reviews' first finding, with the OSWorld lane's measurement behind it.

    A serving image is a plain vLLM image: naming
    ``multivac_rsi.runtime_adapters.triton_atomic`` (what a Driver service's
    configuration names, because the Driver's lease is given this platform)
    made vLLM exit 1 about 15 s in with ``ModuleNotFoundError: No module named
    'multivac_rsi'``. So the compat module travels into the lease as a file and the
    serving command names it, exactly as ``multivac_rsi.trainers.trl`` does for a
    training unit. ``--check-only`` cannot see any of this, which is why it is
    a test.
    """
    import multivac_rsi.serve as serve_module
    from multivac_rsi_evals_solvers import plan_weights_backend as weights_module

    evaluation = plugin(tmp_path, candidate_service={"image": IMAGE, "python": "/usr/bin/python3.12", "cpu": 2, "mem_gb": 8,
                                                    "environment": {"HF_HUB_OFFLINE": "1"}})
    bound(tmp_path, evaluation)
    scorer, put, launched = evaluation.scorer, [], {}

    @contextmanager
    def forward(entry, identity, port):
        yield "http://candidate.invalid:%d" % int(port)

    monkeypatch.setattr(serve_module, "wait_serve_healthy", lambda *args, **kwargs: None)
    monkeypatch.setattr(weights_module, "host_forward", forward)
    monkeypatch.setattr(type(scorer), "_lease_path",
                        lambda self, compute, lease, path, target: target)
    compute = SimpleNamespace(machine_entry=lambda lease: {"host": "node"},
                              release=lambda lease: None,
                              put=lambda lease, source, target: put.append((Path(source), str(target))))
    scorer.host.host_compute = lambda: compute
    scorer.host.request_deploy = lambda label, **kwargs: "lease-candidate-1"
    scorer.host.launch_model_service = lambda lease, *, weight_dir, port, argv: (
        launched.update(argv=list(argv), weight_dir=str(weight_dir)) or "http://ignored")
    scorer.host.backend = SimpleNamespace(_identity_file=str(tmp_path / "identity"))
    # The pristine arm: the configured base itself, which is what the run compares against.
    scorer.candidate_facts = scorer._candidate(scorer.adapter_base)
    try:
        with scorer._serve_candidate() as endpoint:
            assert endpoint["model"] == "plan-candidate"
    finally:
        evaluation.close(None)

    # The platform's own compat module, as a file, before the server starts.
    assert put == [(weights_module.triton_compat_source(), "/job/triton_same_directory.py")]
    assert put[0][0].name == "triton_cache.py" and put[0][0].is_file()
    argv = launched["argv"]
    assert argv[0] == "env"
    prefix = dict(item.split("=", 1) for item in argv[1:] if "=" in item and not item.startswith("--"))
    assert prefix["PYTHONPATH"] == "/job"
    assert prefix["TRITON_CACHE_MANAGER"] == "triton_same_directory:SameDirectoryFileCacheManager"
    # The configured environment is still there, under the keys it does own.
    assert prefix["HF_HUB_OFFLINE"] == "1"
    assert scorer.served["triton_cache_manager"] == prefix["TRITON_CACHE_MANAGER"]
    assert scorer.served["triton_compat_in_lease"] == "/job/triton_same_directory.py"


def test_the_fingerprint_covers_the_compat_module_every_lease_receives(tmp_path, monkeypatch):
    """It is in no import graph, and it is in every candidate's lease.

    So a change to the cache manager the servers load is a change to what
    measured a candidate, and the fingerprint has to move with it -- the GPQA
    profile covers the same file for the same reason.
    """
    from multivac_rsi import plugin_trees
    from multivac_rsi_evals_solvers.plan_weights_backend import (_SOURCES, plan_weights_fingerprint,
                                                            triton_compat_source)

    name = "multivac_rsi/runtime_compat/triton_cache.py"
    assert name in _SOURCES
    assert triton_compat_source().name == "triton_cache.py"
    protocol = {"suite": "toy plans"}
    before = plan_weights_fingerprint(protocol)
    real = plugin_trees.package_file
    edited = tmp_path / "triton_cache.py"
    edited.write_bytes(real(name).read_bytes() + b"\n# one more line\n")
    monkeypatch.setattr(plugin_trees, "package_file",
                        lambda asked: edited if asked == name else real(asked))
    assert plan_weights_fingerprint(protocol) != before


@pytest.mark.parametrize("key", ["PYTHONPATH", "TRITON_CACHE_MANAGER"])
def test_a_candidate_service_may_not_set_what_the_serving_command_owns(tmp_path, key):
    with pytest.raises(ValueError, match="may not set " + key):
        plugin(tmp_path, candidate_service={"image": IMAGE, "python": "/usr/bin/python3.12", "cpu": 2, "mem_gb": 8,
                                            "environment": {key: "/somewhere/else"}})


# -- the bound that meters a candidate is built before any card -----------------------------

def test_a_drivers_reviewed_deployment_bound_cannot_meter_a_served_candidate():
    """The 11-19 review's first finding, with the real bound plugins and nothing stubbed.

    A Driver transport's bound reads deployment evidence for *that* Driver's
    endpoint and model and wants ``kind: local_serve``, so borrowing it for a
    candidate this evaluation serves itself is refused -- and before this was
    checked, it was refused only after a GPU lease, a 52 GiB base transfer and
    a vLLM start, on every attempt and on the pristine arm with them.
    """
    from multivac_rsi.compute.backend import BackendError
    spec = weights_module.candidate_driver_spec(served_name="plan-candidate", base_url="http://127.0.0.1:1/v1",
                                                image_input=False, timeout_s=600)
    reviewed = {**CANDIDATE_TRANSPORT, "bounds_plugin": "vllm-reviewed-context",
                "options": {"receipt": "/nonexistent/receipt.json", "receipt_sha256": "0" * 64}}
    with pytest.raises(BackendError, match="cannot meter a candidate this evaluation serves itself"):
        weights_module.check_candidate_bound(reviewed, spec)
    bound = weights_module.check_candidate_bound(dict(CANDIDATE_TRANSPORT), spec)
    assert bound["bounds_plugin"] == "declared-api-limits"
    assert bound["capabilities"]["enforced_total_tokens"] is True
    assert "chat_completions" in bound["capabilities"]["protocols"]


def test_the_candidates_bound_really_meters_its_requests():
    """Not just built: the bound counts one session's request against the budget."""
    from multivac_rsi.driver_transport import selected_bound_entry
    spec = weights_module.candidate_driver_spec(served_name="plan-candidate", base_url="http://127.0.0.1:1/v1",
                                                image_input=False, timeout_s=600)
    bound = selected_bound_entry("declared-api-limits").load()(driver=spec, max_output_tokens=32768)
    payload = json.dumps({"model": "plan-candidate", "max_tokens": 2048,
                          "messages": [{"role": "user", "content": "plan twelve recipes"}]})
    assert bound.bound_request("/chat/completions", payload) > 2048
    with pytest.raises(ValueError):
        # Another model on the same endpoint is not what was declared.
        bound.bound_request("/chat/completions", json.dumps(
            {"model": "something-else", "max_tokens": 16, "messages": [{"role": "user", "content": "x"}]}))


def test_a_bound_that_cannot_admit_the_candidate_is_refused_at_construction(tmp_path):
    """So a launch check says it, rather than the first attempt after its card.

    ``--check-plugins`` builds this plugin and never prepares it, so a bound
    built in ``prepare`` would still have failed only at controller start.
    """
    from multivac_rsi.compute.backend import BackendError
    with pytest.raises(BackendError, match="cannot meter a candidate"):
        plugin(tmp_path, candidate_transport={
            **CANDIDATE_TRANSPORT, "bounds_plugin": "vllm-reviewed-context",
            "options": {"receipt": "/nonexistent/receipt.json", "receipt_sha256": "0" * 64}})


@pytest.mark.parametrize("transport", [
    {**CANDIDATE_TRANSPORT, "service_binding": "configured-driver"},
    {key: value for key, value in CANDIDATE_TRANSPORT.items() if key != "advertise_host"},
])
def test_a_transport_that_cannot_meter_at_all_is_refused_at_construction(tmp_path, transport):
    with pytest.raises(ValueError, match="candidate_transport"):
        plugin(tmp_path, candidate_transport=transport)


# -- only the run's own training service may produce a candidate ----------------------------

def test_an_adapter_without_training_provenance_is_refused(tmp_path, monkeypatch):
    """A hand-written adapter would otherwise score, and promote, like a trained one."""
    from multivac_rsi.evaluation_backend import EvaluationExecutionError
    asked = []
    evaluation = plugin(tmp_path)
    target, _facts, registry = bound(tmp_path, evaluation, authorize=authorized(asked))
    serve, sessions, _seen = served({"b": "```json\n[3]\n```", "c": "```json\n[3]\n```"}, [])
    monkeypatch.setattr(weights_module.PlanWeightsScorer, "_serve_candidate", serve)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_session_driver", _no_proxy)
    candidate = adapter(tmp_path / "handwritten")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/hand")
        status = runner.wait(handle, timeout_s=120)
        assert status.state == "failed"
        assert "completed owned training job" in str(status.error)
        assert asked == [(None, "handwritten")]
        # Nothing was scored: no receipt, and the sessions never ran.
        assert not (tmp_path / "eval/hand/receipt.json").exists()
    finally:
        runner.close()
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")
def test_a_trained_adapter_is_scored_with_its_jobs_provenance(tmp_path, monkeypatch):
    asked = []
    evaluation = plugin(tmp_path)
    target, _facts, registry = bound(tmp_path, evaluation, authorize=authorized(asked))
    serve, sessions, _seen = served({"b": "```json\n[3]\n```", "c": "```json\n[3]\n```"}, [])
    monkeypatch.setattr(weights_module.PlanWeightsScorer, "_serve_candidate", serve)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(harness_module.PlanHarnessScorer, "_session_driver", _no_proxy)
    candidate = adapter(tmp_path / "trained")
    provenance = {"source": "training", "job_id": "round-1", "candidate_id": "c1",
                  "training_plan_sha256": "a" * 64}
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate),
                                            "artifact_source": provenance}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/trained")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        assert asked == [(provenance, "trained")]
    finally:
        runner.close()
        evaluation.close(None)


def test_the_pristine_arm_needs_no_training_provenance(tmp_path):
    """It is the Host-frozen reference, not a product of the training service."""
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation, authorize=None)
    try:
        instance = weights_module.PlanWeightsAdapter(evaluation.scorer, evaluation.protocol,
                                                     evaluation.fingerprint)
        # No authorizer is reachable (training_action() is None), and the base
        # arm must not consult one.
        instance._validate_candidate(tmp_path / "base", {"execution_context": {"purpose": "reference"}})
        with pytest.raises(ValueError, match="training service is not bound"):
            instance._validate_candidate(adapter(tmp_path / "cand2"), {"execution_context": {}})
    finally:
        evaluation.close(None)


# -- the base every candidate is served over ------------------------------------------------

def test_the_base_is_served_from_the_host_frozen_copy_when_the_run_has_one(tmp_path):
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        scorer = evaluation.scorer
        assert scorer.base_directory() == (tmp_path / "base").resolve()
        frozen = base_model(tmp_path / "run/frozen_candidates/reference-pristine_model/base")
        evaluation.reference_bound("pristine_model", frozen)
        assert scorer.base_directory() == frozen.resolve()
        assert scorer.adapter_base_sha256 == BASE_SHA
    finally:
        evaluation.close(None)


# -- configuration refusals ---------------------------------------------------------------

@pytest.mark.parametrize("changes, message", [
    ({"candidate_source": "agent"}, "candidate_source must be one of"),
    ({"candidate_service": {"image": "plain:latest", "python": "/usr/bin/python3.12"}}, "digest"),
    ({"candidate_service": {"image": IMAGE, "python": "/usr/bin/python3.12", "cpu": 0}}, "candidate_service.cpu must be positive"),
    ({"candidate_service": {"image": IMAGE, "python": "/usr/bin/python3.12", "served_name": "not a name"}}, "served model name"),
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
