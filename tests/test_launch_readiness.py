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
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsiplat import launch_readiness as readiness
from rsiplat.failure_text import CREDENTIAL_NAMES_ENV, REDACTED, failure_text, raising_module, secret_values
from rsiplat.launch_readiness import LaunchRefusal
from rsiplat.run_config import RunConfig, main
from rsiplat.spec import BudgetSpec
from site_examples import site_patch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"
PLAN_HARNESS = CONFIGS / "aisle_color_001_self_harness.json"
GPQA_WEIGHTS = CONFIGS / "rsibench_gpqa_configured.json"
SECRET = "credential-value-that-must-never-be-exported"


def _overlay_file(tmp_path, path, extra=None):
    """The example's site values, plus ``extra`` merged on top, as an --overlay file."""
    from rsiplat.child_runs import merge_overlay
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
    from rsiplat_evals_harbor.harbor import HarborWeightsEvaluation
    from rsiplat_evals_harbor.harbor_harness import HarborHarnessEvaluation
    for cls in (HarborWeightsEvaluation, HarborHarnessEvaluation):
        plugin = object.__new__(cls)
        plugin.credential_files = {"RSI_BRAINBOX_KEY": None, "RSI_BRAINBOX_API_BASE": None,
                                   "FROM_A_FILE": "/abs/path"}
        assert plugin.required_environment() == ["RSI_BRAINBOX_API_BASE", "RSI_BRAINBOX_KEY"]


def test_aar_declares_the_keys_its_monitor_and_judge_read_with_or_without_a_transport():
    from types import SimpleNamespace
    from rsiplat_evals_aar.aar import AarSycophancyEvaluation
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
    from rsiplat_evals_solvers.plan_harness import PlanHarnessEvaluation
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
    from rsiplat.plugin_reference import resolve
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)
    with pytest.raises(ValueError) as raised:
        resolve("rsiplat.task_setups", ("no-such-setup-" + SECRET,))
    kept = failure_text(raised.value)
    assert kept["error_raised_in"] == "rsiplat.plugin_reference"
    assert "rsiplat.task_setups:no-such-setup-" + REDACTED in kept["error"] and SECRET not in kept["error"]

    def foreign():
        raise ValueError(SECRET + " from code nobody vouches for")
    with pytest.raises(ValueError) as raised:
        foreign()
    assert raising_module(raised.value) is None and failure_text(raised.value) == {}


def test_a_declared_key_under_an_ordinary_name_is_redacted(tmp_path, capsys, monkeypatch):
    """``JUDGE_SK`` looks like no secret; the plugin's declaration is what marks it."""
    from rsiplat import failure_text as module
    from rsiplat.plugin_reference import resolve
    monkeypatch.setattr(module, "_DECLARED", set())
    monkeypatch.setenv("JUDGE_SK", SECRET)
    with pytest.raises(ValueError) as raised:
        resolve("rsiplat.task_setups", ("echoes-" + SECRET,))
    assert SECRET in failure_text(raised.value)["error"], "not marked yet: kept, as before"
    _driver_key(monkeypatch, PLAN_HARNESS)
    _declare(monkeypatch, ["JUDGE_SK"])
    code, _report = _check(tmp_path, capsys, PLAN_HARNESS)
    assert code == 0 and "JUDGE_SK" in module._DECLARED
    assert failure_text(raised.value)["error"].endswith("echoes-" + REDACTED + "; found 0 "
                                                        "(nothing installed in rsiplat.task_setups has that name)")


def test_a_run_declares_its_driver_key_for_redaction(tmp_path, monkeypatch):
    from rsiplat import failure_text as module
    from rsiplat.run_config import _declare_run_secrets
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
    from rsiplat.failure_text import TEXT_LIMIT
    with pytest.raises(LaunchRefusal) as raised:
        readiness.check_environment({"V" + str(i): ["x" * 40] for i in range(200)}, {})
    assert len(failure_text(raised.value)["error"]) <= TEXT_LIMIT + len("... [truncated]")


def test_a_platform_failure_at_runtime_keeps_its_text_in_the_run_records(tmp_path, monkeypatch):
    from test_run_config import setup_config
    from rsiplat.run_config import run_from_config
    path, _ = setup_config(tmp_path)
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)

    def failed_launch(host, spec):
        readiness.check_environment({"RSI_SANDBOX_KEY": ["evaluation plugin 'x'"]}, {"RSI_SANDBOX_KEY": ""})

    monkeypatch.setattr("rsiplat.run_config.run_agent_process", failed_launch)
    with pytest.raises(LaunchRefusal):
        run_from_config(RunConfig.load(path))
    diagnostic = json.loads((tmp_path / "run/control/runtime_failure.json").read_text())
    assert "RSI_SANDBOX_KEY (required by evaluation plugin 'x')" in diagnostic["error"]
    assert diagnostic["error_raised_in"] == "rsiplat.launch_readiness"
    assert "RSI_SANDBOX_KEY" in diagnostic["abort"]["error"]
    from rsiplat.run_result import write_result
    write_result(tmp_path / "run")
    result = json.loads((tmp_path / "run/control/result.json").read_text())
    assert "RSI_SANDBOX_KEY (required by evaluation plugin" in result["verdict"]["failure_error"]
    journal = (tmp_path / "run/monitor_trajectory.jsonl")
    if journal.is_file():
        aborted = [json.loads(line) for line in journal.read_text().splitlines() if '"run_aborted"' in line]
        assert aborted and "RSI_SANDBOX_KEY" in aborted[-1]["error"]


def test_a_platform_failure_redacts_a_secret_the_controller_holds(tmp_path, monkeypatch):
    from test_run_config import setup_config
    from rsiplat.plugin_reference import resolve
    from rsiplat.run_config import run_from_config
    path, _ = setup_config(tmp_path)
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)

    def failed_launch(host, spec):
        resolve("rsiplat.task_setups", ("echoes-" + SECRET,))

    monkeypatch.setattr("rsiplat.run_config.run_agent_process", failed_launch)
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
    from rsiplat.task_setups.configured import ConfiguredTaskSetup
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
                          {"task_setup": {"options": {"evaluation": {"plugin": "checked-plan-weights"}}}})
    assert code == 2
    assert "checked-plan-weights" in report["error"] and "rsiplat.task_evaluations" in report["error"]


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
    from rsiplat.task_setups.configured import _tighten_only_budget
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
