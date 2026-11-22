"""The evaluation capability check runs in ``--check-plugins`` and after ``prepare``, before any lease.

Two runs were refused only when a session opened (``EvaluationCapabilityError``),
after their leases were up:

* the RoboCasa harness package declares its targets ``modality: embodied`` and
  its backend declared ``{"agent", "vision"}``;
* the checked-plan harness kept its package's ``modality: program`` (the
  solver's) while its backend declares ``llm``.

Each is reproduced here by restoring the old declaration and checking the
shipped run configuration the way ``--check-plugins`` does.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationCapabilityError
from multivac_rsi.evaluation_preflight import check_targets, final_target, run_targets
from multivac_rsi.run_config import RunConfig
from site_examples import site_patch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"
ROBOCASA = CONFIGS / "robocasa365_harness_configured.json"
PLAN_HARNESS = CONFIGS / "aisle_color_001_self_harness.json"


def _load(path):
    return RunConfig.load(path, overlay=site_patch(path))


def _preflight(path):
    config = _load(path)
    from multivac_rsi.task_package import load_task_package
    return config.evaluation_capability_preflight(load_task_package(config.package))


class _Declared:
    def __init__(self, capabilities):
        self.capabilities = capabilities

    def evaluation_capabilities(self):
        return self.capabilities


def test_every_target_form_is_checked_with_the_reasons_negotiation_gives():
    target = {"adapter": "x", "modality": "embodied", "candidate_kind": "agent_harness", "feedback": "per_task"}
    final = {"target": {"split": "test"}, "report_targets": {"extra": {"split": "extra"}}}
    probe = {"set": "probe", "target": {"split": "probe"}}
    targets = run_targets(target, final_config=final, probe_config=probe)
    assert [role for role, _ in targets] == ["gate", "probe:probe", "final", "report:extra"]
    assert targets[2][1] == final_target(target, final) == {**target, "split": "test", "feedback": "none"}
    old = EvaluationCapabilities(name="x", modalities=frozenset({"agent", "vision"}),
                                 candidate_kinds=frozenset({"agent_harness"}),
                                 feedback_modes=frozenset({"aggregate", "none", "per_task"}))
    with pytest.raises(EvaluationCapabilityError) as refused:
        check_targets(targets, _Declared(old))
    message = str(refused.value)
    assert "unsupported modality=embodied" in message
    assert all(role in message for role in ("gate target", "probe:probe target", "final target", "report:extra target"))
    accepted = check_targets(targets, _Declared({"x": EvaluationCapabilities(
        name="x", modalities=frozenset({"embodied"}), candidate_kinds=frozenset({"agent_harness"}),
        feedback_modes=frozenset({"aggregate", "none", "per_task"}))}))
    assert [row["role"] for row in accepted["checked"]] == ["gate", "probe:probe", "final", "report:extra"]


def test_a_plugin_without_a_declaration_is_reported_unchecked_not_refused():
    report = check_targets([("gate", {"adapter": "x", "modality": "anything"})], object())
    assert report["checked"] == [] and report["unchecked"][0]["role"] == "gate"
    # The lifecycle fields every session checks are still checked.
    with pytest.raises(EvaluationCapabilityError, match="execution_mode"):
        check_targets([("gate", {"adapter": "x", "execution_mode": "later"})], object())


def test_robocasa_package_targets_pass_with_the_backend_it_registers():
    report = _preflight(ROBOCASA)
    roles = {row["role"]: row for row in report["checked"]}
    assert set(roles) >= {"gate", "final"}
    assert roles["gate"]["modality"] == "embodied" and roles["final"]["feedback"] == "none"


def test_robocasa_old_backend_declaration_is_refused_before_any_lease(monkeypatch):
    # c7-harness-20261116f: evaluation.json says modality "embodied" and the backend
    # declared {"agent", "vision"}; it aborted 13 s after its Agent lease came up.
    from multivac_rsi.plugin_reference import resolve
    entry, = resolve("multivac_rsi.task_evaluations",
                     ("robocasa365_harness=package:adapters:RoboCasaHarnessEvaluation",),
                     package_root=ROOT / "examples/task_packages/robocasa365_harness")
    module = __import__(entry.load().__module__, fromlist=["*"])
    current = module.backend_capabilities()
    monkeypatch.setattr(module, "backend_capabilities", lambda: EvaluationCapabilities(
        name=current.name, modalities=frozenset({"agent", "vision"}), candidate_kinds=current.candidate_kinds,
        feedback_modes=current.feedback_modes))
    with pytest.raises(EvaluationCapabilityError, match="unsupported modality=embodied") as refused:
        _preflight(ROBOCASA)
    assert "gate target" in str(refused.value) and "final target" in str(refused.value)


def test_checked_plan_harness_targets_pass_with_the_harness_modality():
    report = _preflight(PLAN_HARNESS)
    assert report["unchecked"] == []
    assert {row["modality"] for row in report["checked"]} == {"llm"}
    assert {"gate", "final"} <= {row["role"] for row in report["checked"]}


def test_checked_plan_harness_keeping_the_package_modality_is_refused_before_any_lease(monkeypatch):
    # aisle-color001-smoke-20261116e: the prepared target kept the package's
    # modality "program" and binding refused it after the Driver and Agent leases.
    from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
    from multivac_rsi_evals_solvers.plan_harness_backend import CANDIDATE_KIND, NAME
    package_modality = json.loads((ROOT / "examples/task_packages").joinpath(
        _load(PLAN_HARNESS).package.name, "evaluation.json").read_text(encoding="utf-8"))["targets"][0]["modality"]
    assert package_modality == "program"
    monkeypatch.setattr(PlanHarnessEvaluation, "evaluation_fields", lambda self: {
        **SolverCheckerEvaluation.evaluation_fields(self), "adapter": NAME, "candidate_kind": CANDIDATE_KIND})
    with pytest.raises(EvaluationCapabilityError, match="unsupported modality=program"):
        _preflight(PLAN_HARNESS)


def test_prepare_sets_the_fields_the_check_before_prepare_assumed(tmp_path):
    from multivac_rsi.task_evaluation import TaskContext
    from test_plan_harness_evaluation import package, plugin, source
    evaluation = plugin(tmp_path)
    fields = evaluation.prepare(TaskContext(package=package(tmp_path), sources={"toy": source(tmp_path)}))
    declared = evaluation.evaluation_fields()
    assert declared["modality"] == "llm"
    assert {key: fields[key] for key in declared} == declared


def test_check_plugins_reports_the_capability_check(tmp_path, capsys):
    from multivac_rsi.run_config import main
    overlay = tmp_path / "site.json"
    overlay.write_text(json.dumps(site_patch(PLAN_HARNESS)), encoding="utf-8")
    assert main([str(PLAN_HARNESS), "--check-plugins", "--overlay", str(overlay)]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["evaluation_capabilities"]["checked"]
