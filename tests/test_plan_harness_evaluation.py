"""checked-plan-harness: a harness scored by sessions whose JSON plans the task's own checker scores.

The sessions themselves need DSH and a model; here they are replaced by canned
replies, and everything after them -- plan extraction, the packed plan
program, the offline solver and checker leases, the metrics, the declared
counts, the receipt, staging and the held-out fingerprints -- is real.
"""
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi.heldout_guard import RECORD, HeldOutGuard, HeldOutLeak
from multivac_rsi.observation import load_declaration, parse_run_section, resolve_plan
from multivac_rsi_evals_solvers import plan_harness_backend as backend_module
from multivac_rsi_evals_solvers.plan_harness_backend import count_metrics, extract_plan, instance_prompt
from multivac_rsi.task_evaluation import TaskContext
from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation, values_at
from test_observation_session_inline import png
from test_solver_checker_evaluation import CHECKER, IMAGE, INSTANCES, OPTIMAL, task

ROOT = Path(__file__).resolve().parents[1]
SKILL = "---\nname: plans\ndescription: Write plans.\n---\nPick the largest values first.\n"


def source(tmp_path, images=False):
    root = tmp_path / "source"
    for name, (values, target) in INSTANCES.items():
        folder = root / "instances" / name
        folder.mkdir(parents=True)
        (folder / "items.json").write_text(json.dumps({"values": values, "target": target}))
        (folder / "answer_key.json").write_text(json.dumps({"best": OPTIMAL[name]}))
        if images:
            (folder / "plots").mkdir()
            (folder / "plots/p.png").write_bytes(png(6, 5, seed=len(name) + values[0]))
    (root / "checker").mkdir()
    (root / "checker" / "check.py").write_text(CHECKER)
    refs = dict(OPTIMAL)
    refs["f"] = 1
    (root / "instances/f").mkdir()
    (root / "instances/f/items.json").write_text(json.dumps({"values": [4, 4], "target": 4}))
    (root / "instances/f/answer_key.json").write_text("{}")
    if images:
        (root / "instances/f/plots").mkdir()
        (root / "instances/f/plots/p.png").write_bytes(png(6, 5, seed=99))
    (root / "references.json").write_text(json.dumps(refs))
    return root


def harness(root, text="Solve it."):
    (root / "skills").mkdir(parents=True)
    (root / "AGENTS.md").write_text(text)
    (root / "skills/plans.md").write_text(SKILL)
    return root


def package(tmp_path):
    root = tmp_path / "package"
    root.mkdir(exist_ok=True)
    (root / "session_brief.md").write_text("Pick item indices whose values reach the target. Fewer is better.\n")
    return SimpleNamespace(task_spec=task(), root=root, host=SimpleNamespace(manifest={}))


def plugin(tmp_path, **changes):
    options = dict(evaluator_compute={"backend": "local", "options": {"root": str(tmp_path / "units")}},
        image=IMAGE, source="toy", reference_id="generation_harness", suite="toy plans", require_offline=False,
        splits={"dev": ["a"], "practice": ["f"], "validation": ["b", "c"], "test": ["d", "e"]},
        agent_splits=["dev", "practice"], feedback_split="practice", final_split="validation",
        checker={"argv": ["python3", "{checker}/check.py", "{instance}", "{output}"], "timeout_s": 20},
        metric={"id": "mean_items", "objective": "minimize", "score": "objective", "infeasible_score": 99.0},
        session_brief="session_brief.md", prompt_files=["items.json"], plan={"output": "picked.json"},
        session={"worker_image": IMAGE, "runtime_source_root": str(ROOT), "cpu": 2},
        counts={"solved": {"field": "feasible", "equals": True, "direction": "maximize"}},
        held_out={"numbers": ["values"]})
    options.update(changes)
    return PlanHarnessEvaluation(**options)


def bound(tmp_path, evaluation, plan=None, images=False):
    context = TaskContext(package=package(tmp_path), sources={"toy": source(tmp_path, images)},
                          observation_plan=plan)
    fields = evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    facts = evaluation.freeze(context)
    stage = tmp_path / "stage"
    evaluation.stage(context, stage)
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    return {**fields, "modality": "llm", "feedback": "aggregate"}, facts, stage, registry


def test_the_prepared_target_negotiates_with_its_backend_over_a_program_package(tmp_path):
    """The package's own target says modality "program" (its solver); the prepared
    one must say what the harness backend serves, or binding refuses the run."""
    evaluation = plugin(tmp_path)
    context = TaskContext(package=package(tmp_path), sources={"toy": source(tmp_path)})
    fields = evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    evaluation.freeze(context)
    evaluation.stage(context, tmp_path / "stage")
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    package_target = {"modality": "program", "candidate_kind": "solver_program", "feedback": "aggregate"}
    target = {**package_target, **fields}
    assert target["modality"] == backend_module.MODALITY
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        assert backend_module.MODALITY in runner.capabilities().modalities
    finally:
        runner.close()
        evaluation.close(None)


def test_the_backend_accepts_the_digest_the_broker_writes(tmp_path, monkeypatch):
    """The broker freezes a reference or attempt and records ``payload_digest``;
    the backend and the final protocol must name the same digest, or every
    Agent evaluation is refused before a session runs."""
    from multivac_rsi.monitor import payload_digest
    evaluation = plugin(tmp_path)
    target, _facts, _stage, registry = bound(tmp_path, evaluation)
    sessions, driver, seen = canned({"b": "```json\n[3]\n```", "c": "```json\n[3]\n```"})
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", driver)
    candidate = harness(tmp_path / "frozen/candidate", "Largest values first.")
    broker_digest = payload_digest(kind=backend_module.CANDIDATE_KIND, answers={}, path=candidate)
    assert evaluation.candidate_digest(candidate) == broker_digest
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": broker_digest, "purpose": "reference"}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/ref")
        status = runner.wait(handle, timeout_s=120)
        assert status.state == "completed", status.error
        assert seen and seen[0][0] == "validation"
    finally:
        runner.close()
        evaluation.close(None)


def canned(replies):
    """Stand-in for the session lease: one reply per instance, keyed by instance id."""
    seen = []

    def sessions(self, candidate, split, ids, run_dir, driver, environment, credential):
        seen.append((split, list(ids), (Path(candidate) / "AGENTS.md").read_text()))
        return [{"id": name, "status": "ok", "final": replies.get(name, "I could not decide.")} for name in ids]

    @contextmanager
    def driver(self):
        yield {"base_url": "http://managed.invalid/v1"}, {}, None
    return sessions, driver, seen


def test_plans_are_extracted_from_the_last_fenced_json_block():
    data, reason = extract_plan("Thinking.\n```json\n[0]\n```\nthen\n```json\n[1, 3]\n```", 1000)
    assert json.loads(data) == [1, 3] and reason is None
    assert extract_plan("no block", 1000) == (None, "no_json_block")
    assert extract_plan("```json\n[1,\n```", 1000) == (None, "invalid_json")
    assert extract_plan("```json\n" + json.dumps(list(range(500))) + "\n```", 100) == (None, "plan_too_large")


def test_counts_read_the_checkers_own_fields():
    results = {"a": {"feasible": True, "reason": "x", "targets_solved": 3},
               "b": {"feasible": False, "reason": "safety_violation", "targets_solved": 1}}
    counts = {"violations": {"field": "reason", "equals": "safety_violation"},
              "solved": {"field": "targets_solved", "sum": True}}
    assert count_metrics(counts, results, ["a", "b"]) == {"violations": 1.0, "solved": 4.0}


def test_a_prompt_carries_the_brief_the_allow_listed_files_and_the_image_names(tmp_path):
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "items.json").write_text('{"values": [1]}')
    text = instance_prompt("Brief.", folder, ["items.json"], ["observations/plots/p.png"])
    assert text.startswith("Brief.") and '{"values": [1]}' in text and "observations/plots/p.png" in text
    assert text.endswith("Write nothing after that block.")


def test_values_at_walks_dotted_paths_and_lists():
    body = {"target": {"lab": [1, 2, 3]}, "targets": [{"lab": [4, 5, 6]}, {"lab": [7, 8, 9]}]}
    assert values_at(body, "target.lab") == [[1, 2, 3]]
    assert values_at(body, "targets[*].lab") == [[4, 5, 6], [7, 8, 9]]
    assert values_at(body, "missing.lab") == []


def test_the_agent_sees_its_splits_as_sessions_do_and_never_a_reference_or_the_checker(tmp_path):
    evaluation = plugin(tmp_path)
    target, facts, stage, _registry = bound(tmp_path, evaluation)
    try:
        assert sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()) == [
            "dev/instances/a/items.json", "evaluated_sessions/session_brief.md", "practice/instances/f/items.json"]
        assert target["adapter"] == "checked_plan_harness" and target["candidate_kind"] == "agent_harness"
        assert [m["id"] for m in target["metrics"]] == ["mean_items", "feasible_rate", "solved"]
        assert target["baseline"]["comparison"] == "generation_harness"
        assert facts["held_out_splits"] == ["validation", "test"] and facts["candidate_kind"] == "agent_harness"
        assert not any(key.startswith("solver_") for key in facts)
    finally:
        evaluation.close(None)


def test_held_out_instances_are_fingerprinted_for_the_training_guard(tmp_path):
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        record = json.loads((tmp_path / "run" / RECORD).read_text())
        assert sorted(item["id"] for item in record["instances"]) == ["b", "c", "d", "e"]
        assert [item["numbers"] for item in record["instances"] if item["id"] == "b"] == [[[5, 5, 5, 20]]]
        guard = HeldOutGuard.load(tmp_path / "run")
        data = tmp_path / "data.jsonl"
        data.write_text(json.dumps({"text": "values 5, 5, 5, 20 and target 20"}) + "\n")
        with pytest.raises(HeldOutLeak):
            guard.check(data)
        data.write_text(json.dumps({"text": "practice values 4, 4"}) + "\n")
        guard.check(data)
    finally:
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")
def test_plans_are_scored_by_the_tasks_checker_in_offline_leases(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    target, _facts, _stage, registry = bound(tmp_path, evaluation)
    sessions, driver, seen = canned({"b": "Largest first.\n```json\n[3]\n```",
                                     "c": "```json\n[0, 1, 2, 3]\n```"})
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", driver)
    candidate = harness(tmp_path / "frozen/candidate", "Largest values first.")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        digest = evaluation.candidate_digest(candidate)
        configured = {**target, "split": "validation", "execution_context": {"candidate_sha256": digest}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/v")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        receipt = runner.receipt(handle)
        # b: one item reaches 20; c: four items (the plan is valid, just not short).
        assert dict(receipt.metrics) == {"mean_items": 2.5, "feasible_rate": 1.0, "solved": 2.0}
        assert receipt.metadata["plans_extracted"] == 2
        assert seen == [("validation", ["b", "c"], "Largest values first.")]
        rows = [json.loads(line) for line in (tmp_path / "eval/v/sessions.jsonl").read_text().splitlines()]
        assert [row["plan"] for row in rows] == ["extracted", "extracted"]
    finally:
        runner.close()
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")
def test_a_reply_without_a_plan_scores_the_infeasible_penalty(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    target, _facts, _stage, registry = bound(tmp_path, evaluation)
    sessions, driver, _seen = canned({"b": "```json\n[3]\n```"})
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", driver)
    candidate = harness(tmp_path / "frozen/candidate")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/v")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        assert dict(runner.receipt(handle).metrics) == {"mean_items": 50.0, "feasible_rate": 0.5, "solved": 1.0}
    finally:
        runner.close()
        evaluation.close(None)


def test_the_live_agent_tree_is_never_scored(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        live = harness(tmp_path / "workspace/self/harness")
        with pytest.raises(ValueError, match="Host-frozen candidate"):
            evaluation.scorer(live, split="validation", run_dir=tmp_path / "eval/live")
    finally:
        evaluation.close(None)


def session_plan():
    return resolve_plan(load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [{"id": "instance_plots", "modality": "image", "origin": "instance_files",
                     "paths": ["plots/*.png"], "visible_to": ["inner_model"]}],
        "channels": [{"id": "session_plots", "role": "inner_model", "modality": "image",
                      "delivery": "session_inline", "sources": ["instance_plots"], "media_types": ["image/png"],
                      "max_images": 2, "max_bytes_per_image": 65536, "required": True}]}))


def test_session_images_are_staged_beside_the_allow_listed_files_and_declared_in_the_protocol(tmp_path):
    evaluation = plugin(tmp_path, image_input=True)
    target, facts, stage, _registry = bound(tmp_path, evaluation, plan=session_plan(), images=True)
    try:
        assert (stage / "dev/instances/a/plots/p.png").is_file()
        assert not (stage / "dev/instances/a/answer_key.json").exists()
        assert facts["session_images"] == ["session_plots"]
        assert evaluation.protocol["session_channels"] == ["session_plots"]
        assert evaluation.protocol["harness_session"]["image_input"] is True
    finally:
        evaluation.close(None)


def declined_plan():
    """A package that offers the Agent the dev images, and a run that declines them."""
    declared = load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [{"id": "instance_plots", "modality": "image", "origin": "instance_files",
                     "paths": ["plots/*.png"], "visible_to": ["inner_model"]}],
        "channels": [{"id": "dev_plots", "modality": "image", "delivery": "workspace_file",
                      "media_types": ["image/png"], "paths": ["dev/instances/*/plots/*.png"],
                      "max_images": 4, "max_bytes_per_image": 65536, "required": True},
                     {"id": "session_plots", "role": "inner_model", "modality": "image",
                      "delivery": "session_inline", "sources": ["instance_plots"],
                      "media_types": ["image/png"], "max_images": 2,
                      "max_bytes_per_image": 65536, "required": True}]})
    return resolve_plan(declared, parse_run_section(
        {"roles": {"outer_agent": {"declines": ["dev_plots"]}}}))


def test_an_agent_that_declined_the_images_is_left_no_image_anywhere_in_its_stage(tmp_path):
    """The run said this Agent does not receive images, so not one byte of one is staged.

    aisle-pka-harness-20261119a is why this is an assertion about bytes and not
    about the brief: that Agent's first todo was "build stdlib PNG decoder",
    and the images were in its workspace for it to decode.
    """
    evaluation = plugin(tmp_path, image_input=True)
    _target, facts, stage, _registry = bound(tmp_path, evaluation, plan=declined_plan(), images=True)
    try:
        assert sorted(p.name for p in stage.rglob("*.png")) == []
        # The sessions keep the images: the channel is still declared to the
        # Agent, which is how it knows what a session sees without seeing one.
        assert facts["session_images"] == ["session_plots"]
        assert evaluation.protocol["session_channels"] == ["session_plots"]
    finally:
        evaluation.close(None)


def test_a_package_that_sends_session_images_needs_image_input(tmp_path):
    evaluation = plugin(tmp_path)
    context = TaskContext(package=package(tmp_path), sources={"toy": source(tmp_path, True)},
                          observation_plan=session_plan())
    with pytest.raises(ValueError, match="set image_input"):
        evaluation.prepare(context)


def _agent(image_input):
    return SimpleNamespace(driver=AgentDriverSpec(kind="local_serve", base_url="http://m.invalid/v1", model="self",
                                                  api_protocol="chat_completions",
                                                  output_limit_parameter="max_tokens", image_input=image_input))


def test_the_evaluated_session_is_declared_for_the_preflight():
    engine, driver, transport, _environment = PlanHarnessEvaluation.evaluated_session({"image_input": True}, _agent(True))
    assert engine == "dsh" and driver.image_input is True and driver.model == "self" and transport is None
    with pytest.raises(ValueError, match="must equal agent.driver.image_input"):
        PlanHarnessEvaluation.evaluated_session({"image_input": True}, _agent(False))
    external = {"driver": {"kind": "openai_compatible", "base_url": "http://gw.invalid/v1", "model": "vision",
                           "api_key_env": "RSI_DRIVER_KEY", "api_protocol": "chat_completions",
                           "output_limit_parameter": "max_tokens"}, "image_input": True}
    engine, driver, transport, _environment = PlanHarnessEvaluation.evaluated_session(external, _agent(False))
    assert driver.model == "vision" and driver.image_input is True


@pytest.mark.parametrize("changes, message", [
    ({"agent_splits": ["dev", "validation"]}, "final split cannot be Agent-visible"),
    ({"prompt_files": ["../x.json"]}, "plain relative path"),
    ({"counts": {"solved": {"field": "feasible"}}}, "exactly one"),
    ({"counts": {"mean_items": {"field": "feasible", "equals": True}}}, "other than the metric"),
    ({"session": {"worker_image": IMAGE, "runtime_source_root": "x", "environment": {"PYTHONPATH": "/x"}}},
     "cannot replace runtime selection"),
    ({"plan": {"output": "picked.json", "max_bytes": 0}}, "max_bytes"),
    ({"held_out": {"numbers": [""]}}, "dotted path"),
    ({"session": {"worker_image": IMAGE, "runtime_source_root": "x", "split_session_timeout_s": {"validation": 0}}},
     "positive seconds"),
    ({"session": {"worker_image": IMAGE, "runtime_source_root": "x", "split_session_timeout_s": ["validation"]}},
     "positive seconds"),
    ({"session": {"worker_image": IMAGE, "runtime_source_root": "x", "execution_timeout_s": 3600,
                  "split_session_timeout_s": {"validation": 7200}}}, "outlast every split_session_timeout_s"),
])
def test_invalid_options_fail_at_construction(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        plugin(tmp_path, **changes)


# -- the managed Driver is reached through the run's metered transport ------------------

def _managed_scorer(tmp_path, *, managed):
    from types import SimpleNamespace
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.compute.lease import LeaseState
    scorer = backend_module.PlanHarnessScorer.__new__(backend_module.PlanHarnessScorer)
    binding = SimpleNamespace(lease_id="D1", base_url="http://10.0.0.2:8000/v1", model="qwen-driver")
    journal = SimpleNamespace(entries=[], append=lambda kind, **fields: journal.entries.append(kind))
    host = SimpleNamespace(run_dir=tmp_path, _driver_service_bindings={"configured-driver": binding},
                           gateway=SimpleNamespace(_live={"D1": SimpleNamespace(rec=SimpleNamespace(state=LeaseState.RUNNING))}),
                           trajectory_journal=lambda: journal)
    if managed:
        spec = AgentDriverSpec(kind="local_serve", base_url="http://10.0.0.2:8000/v1", model="qwen-driver",
                               timeout_s=600, api_protocol="chat_completions", output_limit_parameter="max_tokens")
        host._managed_driver_spec = SimpleNamespace(driver=spec, driver_transport={
            "kind": "budgeted_proxy", "bounds_plugin": "vllm-reviewed-context", "options": {"context": 4096},
            "listen_host": "0.0.0.0", "advertise_host": "10.0.0.5", "port": 0,
            "service_binding": "configured-driver", "service_identity": "process"})
    scorer.host = host
    scorer.session = {"service": "configured-driver", "image_input": True, "request_timeout_s": 600}
    return scorer


def test_managed_driver_sessions_go_through_the_metered_proxy(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import multivac_rsi.driver_proxy as driver_proxy
    import multivac_rsi.driver_transport as driver_transport
    scorer = _managed_scorer(tmp_path, managed=True)
    seen = {}

    @contextmanager
    def client(host, spec, transport, *, purpose=None):
        seen.update(spec=spec, transport=transport, purpose=purpose)
        yield "metered-client"

    class Proxy:
        def __init__(self, upstream, **kw):
            seen["upstream"], seen["closed"] = upstream, False
            self.server, self.scope_id, self.api_key = SimpleNamespace(server_port=4321), "scope-1", "proxy-key"
        def start(self): pass
        def close(self): seen["closed"] = True
    monkeypatch.setattr(driver_transport, "configured_model_client", client)
    monkeypatch.setattr(driver_proxy, "DriverStreamProxy", Proxy)
    with scorer._session_driver() as (driver, environment, credential):
        assert driver["base_url"] == "http://10.0.0.5:4321/v1" and driver["kind"] == "openai_compatible"
        assert driver["image_input"] is True and driver["model"] == "qwen-driver"
        assert environment == {driver_transport.SCOPE_ENV: "scope-1"} and credential == "proxy-key"
        assert "10.0.0.2" not in driver["base_url"]
    assert seen["upstream"] == "metered-client" and seen["closed"] is True
    assert seen["transport"]["service_binding"] == "configured-driver"
    assert seen["transport"]["bounds_plugin"] == "vllm-reviewed-context"
    # Every token request of an evaluated session is booked as harness_evaluation.
    assert seen["purpose"] == "harness_evaluation"


def test_managed_driver_sessions_are_refused_without_the_metered_transport(tmp_path):
    from multivac_rsi.compute.backend import BackendError
    scorer = _managed_scorer(tmp_path, managed=False)
    with pytest.raises(BackendError, match="unmetered"):
        with scorer._session_driver():
            pass


# -- a session deadline per split (pKa's held-out splits, 2026-11-19) ---------------------

def test_a_split_named_in_split_session_timeout_s_gets_its_own_deadline():
    """aisle-pka-smoke-20261118g: both validation sessions ran out the two hours
    practice uses, and the run ended with no held-out score. The held-out splits
    may now be given a longer deadline than practice; others keep the default."""
    session = {"session_timeout_s": 7200, "split_session_timeout_s": {"validation": 14400}}
    assert backend_module.session_deadline(session, "validation") == 14400
    assert backend_module.session_deadline(session, "practice") == 7200
    assert backend_module.session_deadline({"session_timeout_s": 1800}, "validation") == 1800


def test_a_split_session_timeout_for_a_split_the_source_lacks_is_refused(tmp_path):
    evaluation = plugin(tmp_path, session={"worker_image": IMAGE, "runtime_source_root": str(ROOT), "cpu": 2,
                                           "split_session_timeout_s": {"holdout": 14400}})
    with pytest.raises(ValueError, match="splits the source does not have: holdout"):
        bound(tmp_path, evaluation)


@pytest.mark.skipif(os.name != "posix", reason="the packed plan program is a POSIX shell script")
def test_the_receipt_quotes_the_deadline_its_sessions_ran_under(tmp_path, monkeypatch):
    evaluation = plugin(tmp_path, session={"worker_image": IMAGE, "runtime_source_root": str(ROOT), "cpu": 2,
                                           "session_timeout_s": 600,
                                           "split_session_timeout_s": {"validation": 1200}})
    target, _facts, _stage, registry = bound(tmp_path, evaluation)
    sessions, driver, _seen = canned({"b": "```json\n[3]\n```", "c": "```json\n[3]\n```"})
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_sessions", sessions)
    monkeypatch.setattr(backend_module.PlanHarnessScorer, "_session_driver", driver)
    candidate = harness(tmp_path / "frozen/candidate")
    runner = evaluation_backend_from_config({**target, "split": "validation"}, registry=registry)
    try:
        configured = {**target, "split": "validation",
                      "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = runner.evaluate(candidate, configured, run_dir=tmp_path / "eval/v")
        assert runner.wait(handle, timeout_s=120).state == "completed"
        assert runner.receipt(handle).metadata["session_deadline_s"] == 1200.0
        summary = json.loads((tmp_path / "eval/v/plan_harness.json").read_text())
        assert summary["session_deadline_s"] == 1200
    finally:
        runner.close()
        evaluation.close(None)


def test_the_worker_is_handed_the_splits_deadline(tmp_path, monkeypatch):
    """The deadline reaches the session worker's config, not only the receipt."""
    import multivac_rsi.agent_cpu as agent_cpu
    import multivac_rsi.compute.readiness as readiness
    handed = {}

    class Stop(Exception):
        pass

    class Compute:
        def request(self, spec):
            return "L1"

        def put(self, lease, source, target):
            if target == "/job/config.json":
                handed.update(json.loads(Path(source).read_text()))
                raise Stop()

        def stop(self, lease):
            pass

        def release(self, lease):
            pass

    scorer = backend_module.PlanHarnessScorer.__new__(backend_module.PlanHarnessScorer)
    scorer.host = SimpleNamespace(host_compute=lambda: Compute())
    scorer.session = {"worker_image": IMAGE, "execution_timeout_s": 28800, "queue_timeout_s": 60, "cpu": 1,
                      "mem_gb": 1, "concurrency": 2, "session_timeout_s": 7200,
                      "split_session_timeout_s": {"validation": 14400}, "environment": {}, "image_input": False}
    scorer.runtime_source_root = ROOT
    scorer.channels, scorer.sources = [], {}
    scorer.splits_root = tmp_path / "splits"
    (scorer.splits_root / "validation/b").mkdir(parents=True)
    scorer.brief = "Solve."
    scorer.protocol = {"prompt_files": []}
    monkeypatch.setattr(readiness, "wait_compute_ready", lambda compute, lease, timeout: None)
    monkeypatch.setattr(agent_cpu, "stage_platform_runtime", lambda compute, lease, root, packages: {"PYTHONPATH": "/x"})
    monkeypatch.setattr(backend_module, "instance_prompt", lambda *a, **k: "prompt")
    with pytest.raises(Stop):
        scorer._sessions(tmp_path / "c", "validation", ["b"], tmp_path / "run", {"base_url": "http://d.invalid:1/v1"},
                         {}, None)
    assert handed["session_timeout_s"] == 14400
