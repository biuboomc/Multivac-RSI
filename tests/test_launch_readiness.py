"""``--check-plugins`` passing means the run can finish (platform line P1, 11-18).

Each test reproduces a run from this week's acceptance that passed the launch
check and then could not finish, or failed and did not say why:

1. AIME26 runs b and c: the Brainbox credential was absent from the controller
   and the Harbor evaluation's ``prepare`` found out after the run started.
2. The controller printed "configuration or run startup failed" and nothing
   that named the cause.
3. An AISLE weights configuration trained adapters for an evaluation that
   scores only harness candidates.
4. A configuration naming an evaluation plugin nobody registered passed the
   example tests.
5. A task package's ``max_concurrent_gpus: 1`` cannot hold a managed Driver and
   a training lease at once; the gateway refused the lease hours in.

And the three the first pass left open (11-18, same line):

6. The leases an evaluation plugin takes itself (Harbor serves every candidate
   on ``serve.gpu`` GPUs) were not counted against the run's GPU ceilings.
7. The other direction of the handoff: an evaluation whose candidates only a
   training service produces, in a run that configures none.
8. Only the evaluation plugin could declare the environment it reads; the task
   setup and the driver service had no way to.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi import launch_readiness as readiness
from multivac_rsi.failure_text import CREDENTIAL_NAMES_ENV, REDACTED, failure_text, raising_module, secret_values
from multivac_rsi.launch_readiness import LaunchRefusal
from multivac_rsi.run_config import RunConfig, main
from multivac_rsi.spec import BudgetSpec
from site_examples import site_patch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"
PLAN_HARNESS = CONFIGS / "aisle_color_001_self_harness.json"
GPQA_WEIGHTS = CONFIGS / "rsibench_gpqa_configured.json"
TWO_INFERENCE = CONFIGS / "val_gpqa_two_inference_libraries.json"
SECRET = "credential-value-that-must-never-be-exported"


def _overlay_file(tmp_path, path, extra=None):
    """The example's site values, plus ``extra`` merged on top, as an --overlay file."""
    from multivac_rsi.child_runs import merge_overlay
    patch = site_patch(path)
    if extra:
        patch = merge_overlay(patch, extra) if patch else extra
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps([patch]), encoding="utf-8")
    return overlay


def _check(tmp_path, capsys, path, extra=None):
    code = main([str(path), "--check-plugins", "--overlay", str(_overlay_file(tmp_path, path, extra))])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _driver_key(monkeypatch, path):
    """The example's own Driver key variable, given a value, so only the defect under test refuses."""
    name = (json.loads(path.read_text(encoding="utf-8"))["agent"].get("driver") or {}).get("api_key_env")
    if name:
        monkeypatch.setenv(name, "driver-key-for-the-check")
    return name


# ---- 1. the environment a plugin declares ------------------------------------
def test_a_missing_or_blank_variable_is_refused_by_name_only():
    required = {"RSI_SANDBOX_KEY": ["evaluation plugin 'x'"], "RSI_SANDBOX_BASE": ["evaluation plugin 'x'"],
                "PRESENT": ["evaluation plugin 'x'"]}
    environ = {"RSI_SANDBOX_KEY": "   ", "PRESENT": SECRET}
    with pytest.raises(LaunchRefusal) as refused:
        readiness.check_environment(required, environ)
    message = refused.value.public_message
    assert "RSI_SANDBOX_BASE (required by evaluation plugin 'x')" in message
    assert "RSI_SANDBOX_KEY" in message and "PRESENT" not in message and SECRET not in message
    assert readiness.check_environment({"PRESENT": ["p"]}, environ) == {"required": ["PRESENT"]}


def test_a_declaration_must_be_variable_names():
    class Plugin:
        def __init__(self, names):
            self.names = names

        def required_environment(self):
            return self.names

    assert readiness.declared_environment([("a", Plugin(["K1"])), ("b", Plugin(("K1", "K2"))),
                                           ("c", object())]) == {"K1": ["a", "b"], "K2": ["b"]}
    for bad in ("K1", ["not a name"], [None]):
        with pytest.raises(TypeError, match="required_environment"):
            readiness.declared_environment([("a", Plugin(bad))])


def test_harbor_declares_the_credentials_it_reads_from_the_controller():
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    from multivac_rsi_evals_harbor.harbor_harness import HarborHarnessEvaluation
    for cls in (HarborWeightsEvaluation, HarborHarnessEvaluation):
        plugin = object.__new__(cls)
        plugin.credential_files = {"RSI_BRAINBOX_KEY": None, "RSI_BRAINBOX_API_BASE": None,
                                   "FROM_A_FILE": "/abs/path"}
        assert plugin.required_environment() == ["RSI_BRAINBOX_API_BASE", "RSI_BRAINBOX_KEY"]


def test_aar_declares_the_keys_its_monitor_and_judge_read_with_or_without_a_transport():
    from types import SimpleNamespace
    from multivac_rsi_evals_aar.aar import AarSycophancyEvaluation
    plugin = object.__new__(AarSycophancyEvaluation)
    plugin.monitor_spec, plugin.judge_spec = SimpleNamespace(api_key_env="MONITOR_KEY"), SimpleNamespace(api_key_env="JUDGE_KEY")
    plugin.monitor_transport = plugin.judge_transport = None
    assert plugin.required_environment() == ["MONITOR_KEY", "JUDGE_KEY"]
    # A transport only meters: configured_model_client still reads the key from the controller.
    plugin.monitor_transport = plugin.judge_transport = {"bounds_plugin": "x"}
    assert plugin.required_environment() == ["MONITOR_KEY", "JUDGE_KEY"]


def _declare(monkeypatch, names):
    """The AISLE harness evaluation, declaring ``names`` the way Harbor declares its sandbox credentials.

    The AIME26 Harbor examples cannot load on the template site (their Harbor
    interpreter is a site path that does not exist here), so the mechanism is
    exercised through a plugin that loads; Harbor's own declaration is
    :func:`test_harbor_declares_the_credentials_it_reads_from_the_controller`.
    """
    from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
    monkeypatch.setattr(PlanHarnessEvaluation, "required_environment", lambda self: list(names), raising=False)


def test_a_controller_without_a_declared_credential_fails_the_check(tmp_path, capsys, monkeypatch):
    """AIME26 runs b and c, reproduced: the check now refuses what prepare found out later."""
    _driver_key(monkeypatch, PLAN_HARNESS)
    _declare(monkeypatch, ["RSI_P1_SANDBOX_KEY", "RSI_P1_SANDBOX_BASE"])
    monkeypatch.delenv("RSI_P1_SANDBOX_KEY", raising=False)
    monkeypatch.setenv("RSI_P1_SANDBOX_BASE", "")
    code, report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 2 and report["error_type"] == "LaunchRefusal"
    assert "RSI_P1_SANDBOX_BASE (required by evaluation plugin 'checked-plan-harness')" in report["refusal"]
    assert "RSI_P1_SANDBOX_KEY (required by evaluation plugin 'checked-plan-harness')" in report["refusal"]
    assert "error" not in report, "a refusal is printed once"


def test_a_controller_with_the_declared_credentials_passes_and_reports_what_it_checked(tmp_path, capsys,
                                                                                       monkeypatch):
    _driver_key(monkeypatch, PLAN_HARNESS)
    _declare(monkeypatch, ["RSI_P1_SANDBOX_KEY"])
    monkeypatch.setenv("RSI_P1_SANDBOX_KEY", SECRET)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 0, report
    assert "RSI_P1_SANDBOX_KEY" in report["launch_readiness"]["environment"]["required"]
    assert SECRET not in json.dumps(report)


def test_the_driver_key_variable_is_required_too(tmp_path, capsys, monkeypatch):
    path = GPQA_WEIGHTS
    name = _driver_key(monkeypatch, path)
    assert name, "the GPQA example names its Driver key variable"
    monkeypatch.delenv(name)
    code, report = _check(tmp_path, capsys, path)
    assert code == 2 and "%s (required by agent.driver api_key_env)" % name in report["refusal"]


# ---- 2. the concrete error text, redacted by real secret values -------------
def test_secret_values_are_found_by_variable_name_and_by_the_launcher_mark():
    environ = {"SERVICE_TOKEN": SECRET, "SANDBOX_THING": "marked-value-123", "PLAIN": "ordinary-value",
               "SHORT_KEY": "abc", CREDENTIAL_NAMES_ENV: "SANDBOX_THING"}
    assert secret_values(environ) == {SECRET, "marked-value-123"}


def test_platform_text_is_kept_and_redacted_and_foreign_text_is_withheld(monkeypatch):
    from multivac_rsi.plugin_reference import resolve
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)
    with pytest.raises(ValueError) as raised:
        resolve("multivac_rsi.task_setups", ("no-such-setup-" + SECRET,))
    kept = failure_text(raised.value)
    assert kept["error_raised_in"] == "multivac_rsi.plugin_reference"
    assert "multivac_rsi.task_setups:no-such-setup-" + REDACTED in kept["error"] and SECRET not in kept["error"]

    def foreign():
        raise ValueError(SECRET + " from code nobody vouches for")
    with pytest.raises(ValueError) as raised:
        foreign()
    assert raising_module(raised.value) is None and failure_text(raised.value) == {}


def test_a_declared_key_under_an_ordinary_name_is_redacted(tmp_path, capsys, monkeypatch):
    """``JUDGE_SK`` looks like no secret; the plugin's declaration is what marks it."""
    from multivac_rsi import failure_text as module
    from multivac_rsi.plugin_reference import resolve
    monkeypatch.setattr(module, "_DECLARED", set())
    monkeypatch.setenv("JUDGE_SK", SECRET)
    with pytest.raises(ValueError) as raised:
        resolve("multivac_rsi.task_setups", ("echoes-" + SECRET,))
    assert SECRET in failure_text(raised.value)["error"], "not marked yet: kept, as before"
    _driver_key(monkeypatch, PLAN_HARNESS)
    _declare(monkeypatch, ["JUDGE_SK"])
    code, _report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 0 and "JUDGE_SK" in module._DECLARED
    assert failure_text(raised.value)["error"].endswith("echoes-" + REDACTED + "; found 0 "
                                                        "(nothing installed in multivac_rsi.task_setups has that name)")


def test_a_run_declares_its_driver_key_for_redaction(tmp_path, monkeypatch):
    from multivac_rsi import failure_text as module
    from multivac_rsi.run_config import _declare_run_secrets
    from test_run_config import setup_config
    monkeypatch.setattr(module, "_DECLARED", set())
    path, raw = setup_config(tmp_path)
    raw["agent"]["driver"]["api_key_env"] = "DRIVER_SK"
    path.write_text(json.dumps(raw))
    _declare_run_secrets(RunConfig.load(path))
    monkeypatch.setenv("DRIVER_SK", SECRET)
    assert SECRET in secret_values()


def test_a_refusal_is_kept_whole_and_long_text_is_bounded():
    assert failure_text(LaunchRefusal("names only")) == {"error": "names only"}
    from multivac_rsi.failure_text import TEXT_LIMIT
    with pytest.raises(LaunchRefusal) as raised:
        readiness.check_environment({"V" + str(i): ["x" * 40] for i in range(200)}, {})
    assert len(failure_text(raised.value)["error"]) <= TEXT_LIMIT + len("... [truncated]")


def test_a_platform_failure_at_runtime_keeps_its_text_in_the_run_records(tmp_path, monkeypatch):
    from test_run_config import setup_config
    from multivac_rsi.run_config import run_from_config
    path, _ = setup_config(tmp_path)
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)

    def failed_launch(host, spec):
        readiness.check_environment({"RSI_SANDBOX_KEY": ["evaluation plugin 'x'"]}, {"RSI_SANDBOX_KEY": ""})

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", failed_launch)
    with pytest.raises(LaunchRefusal):
        run_from_config(RunConfig.load(path))
    diagnostic = json.loads((tmp_path / "run/control/runtime_failure.json").read_text())
    assert "RSI_SANDBOX_KEY (required by evaluation plugin 'x')" in diagnostic["error"]
    assert diagnostic["error_raised_in"] == "multivac_rsi.launch_readiness"
    assert "RSI_SANDBOX_KEY" in diagnostic["abort"]["error"]
    from multivac_rsi.run_result import write_result
    write_result(tmp_path / "run")
    result = json.loads((tmp_path / "run/control/result.json").read_text())
    assert "RSI_SANDBOX_KEY (required by evaluation plugin" in result["verdict"]["failure_error"]
    journal = (tmp_path / "run/monitor_trajectory.jsonl")
    if journal.is_file():
        aborted = [json.loads(line) for line in journal.read_text().splitlines() if '"run_aborted"' in line]
        assert aborted and "RSI_SANDBOX_KEY" in aborted[-1]["error"]


def test_a_platform_failure_redacts_a_secret_the_controller_holds(tmp_path, monkeypatch):
    from test_run_config import setup_config
    from multivac_rsi.plugin_reference import resolve
    from multivac_rsi.run_config import run_from_config
    path, _ = setup_config(tmp_path)
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)

    def failed_launch(host, spec):
        resolve("multivac_rsi.task_setups", ("echoes-" + SECRET,))

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", failed_launch)
    with pytest.raises(ValueError):
        run_from_config(RunConfig.load(path))
    text = (tmp_path / "run/control/runtime_failure.json").read_text()
    assert SECRET not in text and "echoes-" + REDACTED in json.loads(text)["error"]


# ---- 3. what the run produces vs what its evaluation scores -------------------
def test_training_outputs_must_include_the_kind_the_evaluation_scores():
    with pytest.raises(LaunchRefusal) as refused:
        readiness.check_training_handoff("agent_harness", {"trl": {"weights", "final_model"}}, "checked-plan-harness")
    message = refused.value.public_message
    assert "trains with trl" in message and "'checked-plan-harness' scores only 'agent_harness'" in message
    assert readiness.check_training_handoff("weights", {"trl": {"weights"}}, "e")["evaluation_candidate_kind"] == "weights"
    assert readiness.check_training_handoff(None, {"trl": {"weights"}}, "e")["unchecked"]
    assert readiness.check_training_handoff("anything", {}, "e") == {}


def test_a_weights_run_whose_evaluation_scores_weights_passes(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS)
    assert code == 0, report
    handoff = report["launch_readiness"]["training_handoff"]
    assert handoff["evaluation_candidate_kind"] in handoff["training_outputs"]["llamafactory"]


def test_a_training_run_with_a_harness_evaluation_is_refused_before_any_lease(tmp_path, capsys, monkeypatch):
    """The AISLE weights trap, in its smallest form: the same training, an evaluation that scores harnesses."""
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    original = ConfiguredTaskSetup.gate_target
    monkeypatch.setattr(ConfiguredTaskSetup, "gate_target",
                        lambda self, package, *, prepared: {**original(self, package, prepared=prepared),
                                                            "candidate_kind": "agent_harness"})
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS)
    assert code == 2 and report["error_type"] == "LaunchRefusal"
    assert "trains with llamafactory" in report["refusal"] and "'agent_harness'" in report["refusal"]


# ---- 4. a plugin that does not exist ------------------------------------------
def test_an_unknown_evaluation_plugin_is_refused_and_named(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, PLAN_HARNESS)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS,
                          {"task_setup": {"options": {"evaluation": {"plugin": "checked-plan-nothing"}}}})
    assert code == 2
    assert "checked-plan-nothing" in report["error"] and "multivac_rsi.task_evaluations" in report["error"]


def test_an_unknown_training_library_is_refused_at_the_check(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS,
                          {"training": {"adapter_config": {"adapter": "no-such-trainer"}}})
    assert code == 2 and "no-such-trainer" in report.get("error", "")


# ---- 5. the GPU budget the configuration needs -------------------------------
def test_a_driver_and_a_training_lease_cannot_share_one_gpu():
    budget = BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=1)
    with pytest.raises(LaunchRefusal) as refused:
        readiness.check_gpu_demand(budget, held=[("the managed Driver service 'managed-vllm'", 1)],
                                   on_demand=[("a training lease (trl)", 1)], ceilings={"max_concurrent_gpus"})
    message = refused.value.public_message
    assert "a training lease (trl) needs 1 GPU while the managed Driver service 'managed-vllm' (1 GPU) is held" in message
    assert "max_concurrent_gpus=1" in message and "task package declares" in message
    fits = readiness.check_gpu_demand(BudgetSpec(wall_s=10, max_concurrent_gpus=2),
                                      held=[("driver", 1)], on_demand=[("training", 1)])
    assert fits["max_concurrent_gpus"] == 2


def test_a_lease_over_the_per_lease_ceiling_is_refused():
    with pytest.raises(LaunchRefusal, match="asks for 2 GPU, over max_gpu_per_lease=1"):
        readiness.check_gpu_demand(BudgetSpec(wall_s=10), held=[], on_demand=[("a training lease (x)", 2)])
    with pytest.raises(LaunchRefusal, match="held for the whole session need 2 GPU"):
        readiness.check_gpu_demand(BudgetSpec(wall_s=10, max_concurrent_gpus=1),
                                   held=[("driver a", 1), ("driver b", 1)], on_demand=[])


def test_raising_a_package_ceiling_says_which_field_and_how_to_lift_it():
    from multivac_rsi.task_setups.configured import _tighten_only_budget
    with pytest.raises(LaunchRefusal) as refused:
        _tighten_only_budget(BudgetSpec(wall_s=10, max_concurrent_gpus=1), {"max_concurrent_gpus": 2},
                             {"max_concurrent_gpus"})
    message = refused.value.public_message
    assert "max_concurrent_gpus: the task package allows 1 and this run asks for 2" in message
    assert "extra.budget_ceilings" in message


def test_a_weights_run_tightened_below_what_it_needs_is_refused(tmp_path, capsys, monkeypatch):
    """GPQA trains on one GPU; tightening its GPU allowance to zero leaves training nowhere to run."""
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS,
                          {"task_setup": {"options": {"overrides": {"budget": {"max_concurrent_gpus": 0}}}}})
    assert code == 2, report
    assert "a training lease (llamafactory) needs 1 GPU" in report["refusal"]
    assert "max_concurrent_gpus=0" in report["refusal"]


# ---- 6. the leases the evaluation plugin takes itself ------------------------
class Leases:
    """A plugin that declares leases, as an evaluation plugin's options let it."""

    def __init__(self, declared):
        self._declared = declared

    def required_gpu_leases(self):
        return self._declared


def test_a_plugin_that_declares_no_lease_declares_nothing():
    assert readiness.declared_gpu_leases([("evaluation plugin 'x'", object())]) == []
    assert readiness.declared_gpu_leases([("evaluation plugin 'x'", Leases(()))]) == []


def test_a_declared_lease_must_name_whole_gpus_and_a_role_the_gateway_knows():
    for bad in ({"gpu": 1, "role": "scoring"}, {"gpu": -1}, {"gpu": 1.0}, {"gpu": True},
                {"gpu": 1, "cpu": 8}, {"role": "heval"}):
        with pytest.raises(TypeError, match="declared lease"):
            readiness.declared_gpu_leases([("evaluation plugin 'x'", Leases([bad]))])
    with pytest.raises(TypeError, match="required_gpu_leases"):
        readiness.declared_gpu_leases([("evaluation plugin 'x'", Leases({"gpu": 1}))])
    declared = readiness.declared_gpu_leases([("evaluation plugin 'x'", Leases([{"gpu": 2, "role": "deploy"}]))])
    assert declared == [{"label": "evaluation plugin 'x': a lease", "gpu": 2, "role": "deploy"}]


def test_harbor_declares_the_lease_it_serves_each_candidate_on():
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    from multivac_rsi_evals_harbor.harbor_harness import HarborHarnessEvaluation
    for cls in (HarborWeightsEvaluation, HarborHarnessEvaluation):
        plugin = object.__new__(cls)
        plugin.serve = {"gpu": 2, "image": "x"}
        lease, = plugin.required_gpu_leases()
        assert lease["gpu"] == 2 and lease["role"] == "deploy" and "serve.gpu" in lease["label"]
    plugin = object.__new__(HarborWeightsEvaluation)
    plugin.serve = {"image": "x"}
    assert plugin.required_gpu_leases()[0]["gpu"] == 1, "serve.gpu defaults to one, as the scorer does"


def test_a_framework_group_declares_its_scoring_lease_only_when_it_takes_one():
    from multivac_rsi_evals_frameworks.framework_group import FrameworkTaskGroup
    plugin = object.__new__(FrameworkTaskGroup)
    plugin.execution, plugin.lease = "compute", {"gpu": 1, "image": "x"}
    lease, = plugin.required_gpu_leases()
    assert lease == {"gpu": 1, "role": "heval", "label": "the scoring lease (execution compute)"}
    plugin.execution = "local"
    assert plugin.required_gpu_leases() == ()


def test_aar_declares_the_one_gpu_lease_its_composite_scores_in():
    from multivac_rsi_evals_aar.aar import AarSycophancyEvaluation
    lease, = object.__new__(AarSycophancyEvaluation).required_gpu_leases()
    assert lease["gpu"] == 1 and lease["role"] == "heval"


def test_a_scoring_lease_is_counted_against_the_run_ceiling():
    """One GPU for the Driver and two to score a candidate do not fit under a ceiling of two."""
    budget = BudgetSpec(wall_s=10, max_gpu_per_lease=2, max_concurrent_gpus=2)
    with pytest.raises(LaunchRefusal) as refused:
        readiness.check_gpu_demand(budget, held=[("the managed Driver service 'managed-vllm'", 1)], on_demand=[],
                                   evaluation=[{"label": "the lease serving each candidate", "gpu": 2,
                                                "role": "deploy"}],
                                   ceilings={"max_concurrent_gpus"})
    message = refused.value.public_message
    assert "the lease serving each candidate needs 2 GPU while the managed Driver service" in message
    assert "the candidate could never be scored" in message and "task package declares" in message


def test_the_two_allowances_the_gateway_makes_are_not_refused_here():
    """A 1-GPU heval may sit one GPU past the ceiling, and a deploy may hand over to a deploy."""
    budget = BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=1)
    held = [{"label": "the managed Driver service 'managed-vllm'", "gpu": 1, "role": "deploy"}]
    for role in ("heval", "deploy"):
        fits = readiness.check_gpu_demand(budget, held=held, on_demand=[], rsi_identity=True,
                                          evaluation=[{"label": "scoring", "gpu": 1, "role": role}])
        assert fits["evaluation"] == [{"lease": "scoring", "gpu": 1, "role": role}]
    # Two held GPUs are not a handover, so the ceiling is the configured one again.
    with pytest.raises(LaunchRefusal, match="the candidate could never be scored"):
        readiness.check_gpu_demand(BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=2),
                                   held=[("driver a", 1), ("driver b", 1)], on_demand=[], rsi_identity=True,
                                   evaluation=[{"label": "scoring", "gpu": 1, "role": "deploy"}])


def test_a_run_with_no_rsi_id_gets_no_handover_allowance():
    """The gateway keys the deploy handover by ``rsi_id``, which only a self-iteration run sets.

    Without it the gateway refuses the scoring deploy lease outright, and
    ``request_deploy`` then waits out ``queue_timeout_s`` (default two days).
    """
    budget = BudgetSpec(wall_s=10, max_gpu_per_lease=1, max_concurrent_gpus=1)
    held = [{"label": "the managed Driver service 'managed-vllm'", "gpu": 1, "role": "deploy"}]
    serving = [{"label": "the lease serving each candidate", "gpu": 1, "role": "deploy"}]
    with pytest.raises(LaunchRefusal) as refused:
        readiness.check_gpu_demand(budget, held=held, on_demand=[], evaluation=serving)
    message = refused.value.public_message
    assert "needs the run's rsi_id, which only a self_iteration run sets" in message
    assert "could never be scored" in message
    # The heval allowance does not depend on an rsi_id.
    assert readiness.check_gpu_demand(budget, held=held, on_demand=[],
                                      evaluation=[{"label": "scoring", "gpu": 1, "role": "heval"}])


def test_only_a_self_iteration_run_claims_the_handover_allowance(tmp_path, capsys, monkeypatch):
    """The AISLE harness example is a self-iteration run; the GPQA example is not."""
    asked = []
    measured = readiness.check_gpu_demand

    def record(budget, **kwargs):
        asked.append(kwargs["rsi_identity"])
        return measured(budget, **kwargs)

    monkeypatch.setattr(readiness, "check_gpu_demand", record)
    _driver_key(monkeypatch, PLAN_HARNESS)
    assert _check(tmp_path, capsys, PLAN_HARNESS)[0] == 0
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    assert _check(tmp_path, capsys, GPQA_WEIGHTS)[0] == 0
    assert asked == [True, False]


def test_an_evaluation_allowance_of_its_own_is_checked_against_itself():
    """``max_concurrent_eval_gpus`` is evaluation's own ceiling; work leases do not count against it."""
    budget = BudgetSpec(wall_s=10, max_gpu_per_lease=2, max_concurrent_gpus=2, max_concurrent_eval_gpus=1)
    fits = readiness.check_gpu_demand(budget, held=[("driver a", 1), ("driver b", 1)], on_demand=[],
                                      evaluation=[{"label": "scoring", "gpu": 1, "role": "heval"}])
    assert fits["max_concurrent_eval_gpus"] == 1
    with pytest.raises(LaunchRefusal, match="over max_concurrent_eval_gpus=1"):
        readiness.check_gpu_demand(budget, held=[], on_demand=[],
                                   evaluation=[{"label": "scoring", "gpu": 2, "role": "heval"}])


def test_the_check_reports_the_lease_the_gpqa_evaluation_will_take(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS)
    assert code == 0, report
    lease, = report["launch_readiness"]["gpu"]["evaluation"]
    assert lease["gpu"] == 1 and lease["role"] == "deploy"


def test_a_scoring_lease_that_cannot_fit_refuses_the_launch(tmp_path, capsys, monkeypatch):
    """The AISLE harness run holds a Driver; an evaluation asking for a GPU beside it does not fit."""
    from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
    _driver_key(monkeypatch, PLAN_HARNESS)
    monkeypatch.setattr(PlanHarnessEvaluation, "required_gpu_leases",
                        lambda self: ({"gpu": 1, "role": "train", "label": "a scoring job"},), raising=False)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS,
                          {"task_setup": {"options": {"overrides": {"budget": {"max_concurrent_gpus": 1}}}}})
    assert code == 2, report
    assert "a scoring job needs 1 GPU" in report["refusal"] and "could never be scored" in report["refusal"]


# ---- 7. something in the run must produce what the evaluation scores ---------
def test_an_evaluation_that_only_takes_the_training_service_needs_one():
    with pytest.raises(LaunchRefusal) as refused:
        readiness.check_candidate_production("weights", {}, "harbor-weights", producer="training_service")
    message = refused.value.public_message
    assert "configures no training service" in message and "candidate_source" in message
    assert readiness.check_candidate_production("weights", {"trl": ["weights"]}, "harbor-weights",
                                                producer="training_service")["candidate_producer"] == "training_service"
    # The Agent trains in its own workspace, or the plugin trains what it scores.
    for producer in ("agent", "evaluation"):
        assert readiness.check_candidate_production("weights", {}, "harbor-weights", producer=producer)


def test_weights_nothing_in_the_run_could_train_are_refused():
    with pytest.raises(LaunchRefusal) as refused:
        readiness.check_candidate_production("weights", {}, "some-weights-evaluation")
    message = refused.value.public_message
    assert "only training produces" in message and "agent_requestable" in message
    # Each of the three ways a candidate can appear is enough.
    assert readiness.check_candidate_production("final_model", {"trl": ["final_model"]}, "x")
    assert readiness.check_candidate_production("weights", {}, "x", plugin_leases=[{"gpu": 1, "role": "train"}])
    assert readiness.check_candidate_production("weights", {}, "x", agent_gpu_roles=["train"])["agent_gpu_roles"] == ["train"]
    # A kind the Agent writes itself is never this refusal.
    assert readiness.check_candidate_production("agent_harness", {}, "x")
    assert readiness.check_candidate_production("source_solver", {}, "x")


def _spec(train_gpu, requestable):
    from multivac_rsi.spec import ComputeMode, FeedbackGranularity, Role, TaskSpec, strict_role_table
    return TaskSpec(task_id="t", run_id="r", goal="g", domain="d", feedback=FeedbackGranularity.AGGREGATE,
                    compute_mode=ComputeMode.JOB, budget=BudgetSpec(wall_s=10),
                    roles=strict_role_table(train_gpu=train_gpu),
                    agent_requestable=frozenset(Role(name) for name in requestable))


def test_the_agent_gpu_roles_follow_the_runs_own_access_overrides():
    """Both directions: a run may give its Agent a GPU role, or take one away.

    ``ConfiguredTaskSetup`` applies ``overrides.roles`` and
    ``overrides.agent_requestable`` at prepare; reading the package's own role
    table instead refused a run that had granted a GPU role and passed one
    that had removed it.
    """
    from types import SimpleNamespace
    from multivac_rsi.run_config import _agent_gpu_roles
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    setup = object.__new__(ConfiguredTaskSetup)
    setup.overrides = {}
    without = SimpleNamespace(task_spec=_spec(0, ["train"]))
    assert _agent_gpu_roles(without) == [] and _agent_gpu_roles(without, setup) == []
    setup.overrides = {"roles": {"train": {"max_gpu": 1}}}
    assert _agent_gpu_roles(without, setup) == ["train"], "the run granted the Agent a GPU role"
    with_gpu = SimpleNamespace(task_spec=_spec(1, ["train", "infer"]))
    assert _agent_gpu_roles(with_gpu) == ["infer", "train"]
    setup.overrides = {"agent_requestable": ["env"]}
    assert _agent_gpu_roles(with_gpu, setup) == [], "the run took the Agent's GPU roles away"


def test_a_run_whose_role_images_are_probed_at_launch_still_checks(tmp_path, capsys, monkeypatch):
    """This example's overrides name ``framework:`` role images, probed only at launch.

    Reading the run's access overrides at check time must not resolve those:
    resolving them refused a configuration that is fine, because nothing has
    been probed yet when the check runs.
    """
    _driver_key(monkeypatch, TWO_INFERENCE)
    code, report = _check(tmp_path, capsys, TWO_INFERENCE)
    assert code == 0, report
    assert report["launch_readiness"]["candidate_production"]["agent_gpu_roles"] == ["infer", "train"]


def test_the_gpu_roles_a_run_removes_are_what_the_check_reads(tmp_path, capsys, monkeypatch):
    """End to end: the GPQA package lets its Agent train, and a run may stop it.

    The check used to read the package's own role table, which a run's
    ``overrides.agent_requestable`` has not been applied to yet.
    """
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS)
    assert code == 0, report
    assert report["launch_readiness"]["candidate_production"]["agent_gpu_roles"] == ["infer", "train"]
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS,
                          {"task_setup": {"options": {"overrides": {"agent_requestable": ["env"]}}}})
    assert code == 0, report
    assert report["launch_readiness"]["candidate_production"]["agent_gpu_roles"] == []


def test_a_declared_producer_must_be_one_the_platform_knows():
    class Plugin:
        def required_candidate_producer(self):
            return "somewhere else"

    with pytest.raises(TypeError, match="required_candidate_producer"):
        readiness.declared_candidate_producer("evaluation plugin 'x'", Plugin())
    assert readiness.declared_candidate_producer("evaluation plugin 'x'", object()) is None


def test_harbor_and_gpqa_declare_where_their_candidates_come_from():
    from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation
    from multivac_rsi_evals_rsibench.gpqa import GpqaWeightsEvaluation
    plugin = object.__new__(HarborWeightsEvaluation)
    plugin.candidate_source = "agent"
    assert plugin.required_candidate_producer() == "agent"
    assert GpqaWeightsEvaluation().required_candidate_producer() == "training_service"
    assert GpqaWeightsEvaluation(candidate_source="agent").required_candidate_producer() == "agent"


def test_a_weights_run_that_forgot_its_training_service_is_refused(tmp_path, capsys, monkeypatch):
    """The GPQA profile scores only what the run's training service produced."""
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    # Two patches, not one merged: a null inside a merge patch removes the key
    # from the patch, and only a patch of its own removes it from the config.
    overlay = tmp_path / "drop-training.json"
    overlay.write_text(json.dumps([patch for patch in (site_patch(GPQA_WEIGHTS), {"training": None}) if patch]),
                       encoding="utf-8")
    code = main([str(GPQA_WEIGHTS), "--check-plugins", "--overlay", str(overlay)])
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 2, report
    assert "accepts a candidate only from the run's configured training service" in report["refusal"]
    assert "rsibench-gpqa-weights" in report["refusal"]


def test_the_check_reports_what_produces_the_candidate(tmp_path, capsys, monkeypatch):
    _driver_key(monkeypatch, GPQA_WEIGHTS)
    code, report = _check(tmp_path, capsys, GPQA_WEIGHTS)
    assert code == 0, report
    produced = report["launch_readiness"]["candidate_production"]
    assert produced["candidate_producer"] == "training_service" and produced["evaluation_candidate_kind"] == "weights"


# ---- 8. the task setup and the driver service declare the same way ----------
def test_a_hook_on_a_plugin_class_must_be_a_classmethod():
    """A driver service is never constructed before launch, so its provider is the class."""
    class Service:
        def required_environment(self):
            return ["RSI_SERVICE_KEY"]

    with pytest.raises(TypeError, match="classmethod"):
        readiness.declared_environment([("driver service 'managed-vllm'", Service)])

    class Declared:
        @classmethod
        def required_environment(cls):
            return ["RSI_SERVICE_KEY"]

    assert readiness.declared_environment([("driver service 'managed-vllm'", Declared)]) == {
        "RSI_SERVICE_KEY": ["driver service 'managed-vllm'"]}
    assert readiness.declared_environment([("task setup 'configured'", Service())]) == {
        "RSI_SERVICE_KEY": ["task setup 'configured'"]}


def test_a_driver_service_that_reads_a_variable_is_checked_too(tmp_path, capsys, monkeypatch):
    from multivac_rsi.driver_services.vllm import ManagedVllmService
    _driver_key(monkeypatch, PLAN_HARNESS)
    monkeypatch.setattr(ManagedVllmService, "required_environment",
                        classmethod(lambda cls: ["RSI_P1_SERVICE_KEY"]), raising=False)
    monkeypatch.delenv("RSI_P1_SERVICE_KEY", raising=False)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 2, report
    assert "RSI_P1_SERVICE_KEY (required by driver service 'managed-vllm')" in report["refusal"]


def test_a_task_setup_that_reads_a_variable_is_checked_too(tmp_path, capsys, monkeypatch):
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    _driver_key(monkeypatch, PLAN_HARNESS)
    monkeypatch.setattr(ConfiguredTaskSetup, "required_environment",
                        lambda self: ["RSI_P1_SETUP_KEY"], raising=False)
    monkeypatch.delenv("RSI_P1_SETUP_KEY", raising=False)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 2, report
    assert "RSI_P1_SETUP_KEY (required by task setup 'configured')" in report["refusal"]
    monkeypatch.setenv("RSI_P1_SETUP_KEY", SECRET)
    code, report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 0, report
    assert "RSI_P1_SETUP_KEY" in report["launch_readiness"]["environment"]["required"]
    assert SECRET not in json.dumps(report), "a declared variable's value is a secret"


# ---- 9. the budget a child run was checked against ---------------------------
CPU_CEILINGS = CONFIGS / "fewshots_p006_labs_100_configured.json"
#: What a parent writes into a child's overlay (``multivac_rsi.child_runs``).
CHILD = {"child_control": {"child_id": "l001-abc123", "purpose": "layer",
                           "socket": "/tmp/multivac-rsi-check/control.sock", "parent_pid": 2, "ssh": False}}
#: This package declares max_concurrent_gpus a ceiling, and it is 0: a CPU task.
RAISED = {"task_setup": {"options": {"overrides": {"budget": {"max_concurrent_gpus": 2}}}}}


def test_a_standalone_run_may_not_raise_a_ceiling_its_package_declared(tmp_path, capsys, monkeypatch):
    """The control: what the child exemption is an exemption from."""
    _driver_key(monkeypatch, CPU_CEILINGS)
    code, report = _check(tmp_path, capsys, CPU_CEILINGS, RAISED)
    assert code != 0, report
    assert "may only tighten" in json.dumps(report)
    assert "max_concurrent_gpus" in json.dumps(report)


def test_a_child_runs_gpu_and_lease_findings_name_the_ceilings_nobody_applied(
        tmp_path, capsys, monkeypatch):
    """A child's budget is its parent's to carve, so the two findings say so.

    ``check()`` exempts a child from the package's ceilings on purpose -- the
    parent carves the child's budget out of its own and writes it into the
    child's overrides as the last overlay, so the child cannot tell a carved
    field from one its own configuration asked for. What was missing is that
    the gpu and lease findings are computed against that budget and reported as
    "checked", while the bound they were checked against is in the parent's run
    and not in this configuration at all.
    """
    _driver_key(monkeypatch, CPU_CEILINGS)
    code, report = _check(tmp_path, capsys, CPU_CEILINGS, {**CHILD, **RAISED})
    assert code == 0, report
    findings = report["launch_readiness"]
    note = findings["gpu"]["package_ceilings_not_applied"]
    assert "child run" in note and "max_concurrent_gpus" in note, note
    assert findings["leases"]["package_ceilings_not_applied"] == note
    # The reason sits beside the finding, not instead of it: both still passed.
    from multivac_rsi.launch_readiness import item_status
    assert item_status(findings["gpu"]) == "checked"
    assert item_status(findings["leases"]) == "checked"


def test_a_child_that_raises_nothing_keeps_a_plain_finding(tmp_path, capsys, monkeypatch):
    """Being a child is not itself the exemption; asking for a declared field is."""
    _driver_key(monkeypatch, CPU_CEILINGS)
    code, report = _check(tmp_path, capsys, CPU_CEILINGS, CHILD)
    assert code == 0, report
    assert "package_ceilings_not_applied" not in report["launch_readiness"]["gpu"]
    assert "package_ceilings_not_applied" not in report["launch_readiness"]["leases"]
