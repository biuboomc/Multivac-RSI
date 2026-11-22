"""The external-algorithm acceptance harness scores through the platform.

``examples/algorithm_packages/epfl6_objective.py`` used to run ``run.sh`` and
the task package's ``checker/score.py`` with ``subprocess`` and scrape a number
off stdout, so the three external algorithms accepted on epfl6 were accepted on
numbers nothing had issued. It now opens the package's own registered
solver-checker evaluation, a Host for it and one ``EvalBroker`` per evaluation
collection, and every score comes back from ``submit_attempt``.

These tests use a toy source laid out exactly like the epfl6 source
(``instances/<id>/circuit.aig``, ``checker/score.py``, ``references.json``,
``splits.json``, ``SHA256SUMS``) with a solver and a checker that need no ABC,
so the whole platform path -- checksum verification, freezing, leases, the
broker, the Monitor, the levels -- runs here. What they assert is what the
bypass made unprovable:

* a probe goes through the broker, is unbilled, and lands outside every
  official receipt tree;
* a level the configuration did not declare is refused, not quietly served;
* a collection that is not the training one refuses an unbilled call, and the
  training collection refuses a billed one;
* part of a split is refused rather than evaluated locally;
* the billed gate score is an attempt with a receipt, counted once;
* the per-instance rows ``analyze`` reads come from the platform, each one the
  instance's own measured figure, and the whole ``rollout`` -> ``analyze``
  chain runs on them through the real :class:`~multivac_rsi.loop_runner.LoopRunner`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "examples/algorithm_packages"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from multivac_rsi.eval_levels import (  # noqa: E402
    AccessVolume,
    InvocationLevel,
    Openness,
    ProfilePurpose,
    ScoreGranularity,
)

IMAGE = "registry.example/toy@sha256:" + "0" * 64

# The toy task: ``circuit.aig`` lists integers, the solver writes the ones it
# keeps, the checker counts them. Fewer is better, so ``ratio`` scoring and a
# minimised objective are the epfl6 metric block unchanged.
SOLVER = """#!/bin/sh
# $1 instance circuit, $2 output, $3 time limit
sed -n "1,${KEEP:-2}p" "$1" > "$2"
"""
CHECKER = """import json, sys
lines = [l for l in open(sys.argv[2]).read().split() if l.strip()]
want = set(open(sys.argv[1] + "/circuit.aig").read().split())
ok = bool(lines) and set(lines) <= want
print(json.dumps({"feasible": ok, "objective": len(lines) if ok else None}))
"""
#: One candidate line per row, so "keep the first N lines" keeps N of them.
INSTANCES = {name: "\n".join(str(10 * index + step) for step in range(1, 5))
             for index, name in enumerate("abcde")}
SPLITS = {"dev": ["a", "b"], "validation": ["c", "d"], "test": ["e"]}
REFERENCES = {name: 2 for name in INSTANCES}


def probe_level(granularity=ScoreGranularity.PER_TASK, **access) -> InvocationLevel:
    """The probe the four RSIHub configurations declare: per-task, because the
    ``analyze`` operator they feed reads one row per instance."""
    return InvocationLevel(
        name="probe",
        openness=Openness(purpose=ProfilePurpose.TRAIN, granularity=granularity),
        access=AccessVolume(**{"billed": False, "max_candidates": 4, **access}),
        receipt_root="probe_evaluation")


def gate_level() -> InvocationLevel:
    return InvocationLevel(name="gate", openness=Openness(purpose=ProfilePurpose.GATE),
                           access=AccessVolume(billed=True, max_candidates=1),
                           receipt_root="heval")


def sealed_level() -> InvocationLevel:
    return InvocationLevel(name="sealed", openness=Openness(purpose=ProfilePurpose.SEALED),
                           access=AccessVolume(billed=True, max_candidates=1),
                           receipt_root="formal_evaluation")


def source(tmp_path: Path) -> Path:
    from multivac_rsi_evals_solvers.solver_checker import write_checksums
    root = tmp_path / "source"
    for name, body in INSTANCES.items():
        (root / "instances" / name).mkdir(parents=True)
        (root / "instances" / name / "circuit.aig").write_text(body + "\n")
    (root / "checker").mkdir()
    (root / "checker" / "score.py").write_text(CHECKER)
    (root / "references.json").write_text(json.dumps(REFERENCES))
    (root / "splits.json").write_text(json.dumps(SPLITS))
    write_checksums(root)
    return root


def package(tmp_path: Path) -> Path:
    """A task package with the epfl6 shape, so the real loader reads it."""
    import shutil
    root = tmp_path / "package"
    shutil.copytree(ROOT / "examples/task_packages/epfl_lut6_synthesis", root)
    return root


def solver_tree(workroot: Path, name: str, keep: int) -> Path:
    root = workroot / name / "solver"
    root.mkdir(parents=True)
    (root / "run.sh").write_text(SOLVER.replace("${KEEP:-2}", str(keep)))
    return root


def bench(tmp_path: Path, *, levels=None, monitor_rules=None, splits=None):
    from epfl6_objective import Epfl6Bench
    run_dir = tmp_path / "run"
    return Epfl6Bench(
        source(tmp_path), package(tmp_path), run_dir=run_dir,
        splits=splits or {"train": "dev", "gate": "validation", "sealed": "test"},
        levels=levels if levels is not None else {
            "probe": probe_level(), "gate": gate_level(), "sealed": sealed_level()},
        monitor_rules=monitor_rules,
        options={"evaluation": {"evaluator_compute": {"backend": "local", "options": {}},
                                "image": IMAGE, "require_offline": False,
                                "solver_cpu": 1, "checker_cpu": 1},
                 "time_limit_s": 30, "grace_s": 5, "checker_timeout_s": 30},
        time_limit_s=30, grace_s=5, checker_timeout_s=30)


# The toy solver is a POSIX shell entrypoint, exactly as epfl6's is.
pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX shell entrypoint")


@pytest.fixture
def harness(tmp_path):
    made = bench(tmp_path)
    try:
        yield made
    finally:
        made.close()


def test_a_probe_goes_through_the_broker_unbilled_and_outside_the_official_trees(harness):
    """The claim the bypass made unprovable: the inner loop's cheap evaluation
    is the platform's, and nothing bills it."""
    solver = solver_tree(harness.workroot, "cand", keep=2)
    result = harness.evaluate(solver, "dev", level="probe", billed=False,
                              rationale="two kept lines", changed_surface="solver",
                              moves=("baseline",))
    assert result.billed is False and result.level == "probe"
    assert result.collection == "train" and result.split == "dev"
    assert result.mean_lut_ratio == pytest.approx(1.0)
    assert result.feasible_rate == pytest.approx(1.0)
    # It is the broker's own call id, and the receipt is under the level's root.
    assert result.attempt_id.startswith("probe-")
    receipt = Path(result.receipt_dir) / "receipt.json"
    assert receipt.is_file()
    assert "probe_evaluation" in str(receipt)

    broker = harness.sessions()["train"]
    status = broker.iteration_status()
    assert status["completed_attempts"] == 0
    assert (status["billed_calls"], status["unbilled_calls"]) == (0, 1)
    # No official tree was touched by the probe.
    root = Path(broker._run_root())
    assert not (root / "evaluation_runs").exists()
    for official in ("heval", "formal_evaluation", "final_evaluation"):
        assert not (root / official).exists()
    # And the per-instance rows are the platform's now, not rows this harness
    # produced by reading the checker itself.
    assert [row.name for row in result.per_instance] == ["a", "b"]
    for row in result.per_instance:
        # Each instance's own count, and the record it is measured against. No
        # per-instance ratio: a relative score reads as a ceiling, which is the
        # defect the measured_value / record_value pair closed.
        assert row.feasible is True and row.objective == 2.0 and row.reference == 2.0
        assert row.score is None


def test_a_level_the_configuration_did_not_declare_is_refused(tmp_path):
    """Not "widen the built-in probe": a probe allowance is declared or absent."""
    from epfl6_objective import Epfl6EvalError
    made = bench(tmp_path, levels={"gate": gate_level(), "sealed": sealed_level()})
    try:
        solver = solver_tree(made.workroot, "cand", keep=2)
        with pytest.raises(Epfl6EvalError, match="declares no unbilled invocation level"):
            made.evaluate(solver, "dev", level="probe", billed=False)
    finally:
        made.close()


def test_an_undeclared_level_name_is_refused_by_the_broker(harness):
    from epfl6_objective import Epfl6EvalError
    solver = solver_tree(harness.workroot, "cand", keep=2)
    harness.evaluate(solver, "dev", level="probe", billed=False)
    with pytest.raises(Epfl6EvalError, match="this broker does not do|unknown invocation level"):
        harness.evaluate(solver, "dev", level="sealed", billed=False)


def test_an_unbilled_call_binds_the_training_collection_and_no_other(harness):
    """``eval_levels.resolve_probe_profile``'s rule, enforced where the split
    is chosen: probing the measured set would make it the searched set."""
    from epfl6_objective import Epfl6EvalError
    solver = solver_tree(harness.workroot, "cand", keep=2)
    for split, collection in (("validation", "gate"), ("test", "sealed")):
        with pytest.raises(Epfl6EvalError, match="unbilled level binds the training"):
            harness.evaluate(solver, split, level="probe", billed=False)
        assert collection not in harness.sessions()


def test_the_training_collection_refuses_a_billed_score(harness):
    from epfl6_objective import Epfl6EvalError
    solver = solver_tree(harness.workroot, "cand", keep=2)
    with pytest.raises(Epfl6EvalError, match="performs unbilled levels only"):
        harness.evaluate(solver, "dev", level="gate", billed=True)


def test_part_of_a_split_is_refused_rather_than_evaluated_here(harness):
    """An invocation level names a split and the frozen protocol checks the
    split is exactly the frozen set. The old harness answered a subset by
    running the checker itself."""
    from epfl6_objective import Epfl6EvalError
    solver = solver_tree(harness.workroot, "cand", keep=2)
    with pytest.raises(Epfl6EvalError, match="evaluates a declared split in full"):
        harness.evaluate(solver, "dev", level="probe", billed=False, names=["a"])
    # The whole split is served.
    assert harness.evaluate(solver, "dev", level="probe", billed=False,
                            names=["a", "b"]).billed is False


def test_the_gate_score_is_a_billed_attempt_with_a_receipt_counted_once(harness):
    """The reference first, because the task's evaluation configuration
    requires a matched reference solver before any candidate is scored."""
    baseline = solver_tree(harness.workroot, "base", keep=2)
    candidate = solver_tree(harness.workroot, "cand", keep=1)
    reference = harness.evaluate(baseline, "validation", level="gate", billed=True,
                                 reference=True)
    assert reference.purpose == "reference" and reference.attempt_id.startswith("ref-")
    assert reference.mean_lut_ratio == pytest.approx(1.0)

    gate = harness.evaluate(candidate, "validation", level="gate", billed=True,
                            rationale="keep one line", changed_surface="solver",
                            moves=("shorten",))
    assert gate.billed is True and gate.collection == "gate"
    assert gate.attempt_id.startswith("att-")
    assert gate.mean_lut_ratio == pytest.approx(0.5)
    assert (Path(gate.receipt_dir) / "receipt.json").is_file()
    # The billed path serves the rows the target declares. It has to: the gate
    # level is the one the broker performs and a second billed level is
    # refused, so reading a level flag here would leave per-task feedback
    # reachable only unbilled.
    assert [row.name for row in gate.per_instance] == ["c", "d"]
    assert [row.objective for row in gate.per_instance] == [1.0, 1.0]
    assert [row.reference for row in gate.per_instance] == [2.0, 2.0]

    broker = harness.sessions()["gate"]
    status = broker.iteration_status()
    assert status["completed_attempts"] == 1
    assert (status["billed_calls"], status["unbilled_calls"]) == (1, 0)
    accounting = harness.accounting()["gate"]
    assert accounting["reference_attempt_id"] == reference.attempt_id
    assert accounting["split"] == "validation"


def test_a_required_submission_field_the_host_cannot_fill_is_refused(tmp_path):
    """The layered monitor rules are enforced on every submission now; the old
    harness resolved them into a file and nothing read it at submit time."""
    from epfl6_objective import Epfl6EvalError
    from multivac_rsi.monitor import MonitorRuleSet
    rules = MonitorRuleSet(required_submission_fields=("rationale", "changed_surface",
                                                       "provenance"))
    made = bench(tmp_path, monitor_rules=rules)
    try:
        solver = solver_tree(made.workroot, "cand", keep=2)
        with pytest.raises(Epfl6EvalError, match="required submission field: provenance"):
            made.evaluate(solver, "dev", level="probe", billed=False)
    finally:
        made.close()


def test_an_unbilled_level_that_asked_for_aggregate_gets_aggregate(tmp_path):
    """A level's openness can narrow disclosure and never widen it, so a probe
    declaring ``aggregate`` sees no rows even though the target would serve
    them. Unbilled can see less than billed; it must never see more."""
    made = bench(tmp_path, levels={"probe": probe_level(ScoreGranularity.AGGREGATE),
                                   "gate": gate_level(), "sealed": sealed_level()})
    try:
        solver = solver_tree(made.workroot, "cand", keep=2)
        result = made.evaluate(solver, "dev", level="probe", billed=False)
        assert result.mean_lut_ratio == pytest.approx(1.0)
        assert result.per_instance == []
    finally:
        made.close()


def test_the_sealed_collection_is_a_session_of_its_own(harness):
    """Three collections, three targets. A session is bound to one target, so
    nothing a probe may ask for can reach the sealed set -- and the sealed
    target declares ``aggregate``, so no per-instance figure of the sealed set
    is projected at all."""
    baseline = solver_tree(harness.workroot, "base", keep=2)
    harness.evaluate(baseline, "dev", level="probe", billed=False)
    sealed = harness.evaluate(baseline, "test", level="sealed", billed=True,
                              reference=True)
    assert sealed.collection == "sealed" and sealed.billed is True
    assert sealed.mean_lut_ratio == pytest.approx(1.0)
    assert sealed.per_instance == []
    assert harness._target("test")["feedback"] == "aggregate"
    assert harness._target("dev")["feedback"] == "per_task"
    assert harness._target("validation")["feedback"] == "per_task"
    train_root = Path(harness.sessions()["train"]._run_root())
    sealed_root = Path(harness.sessions()["sealed"]._run_root())
    assert train_root != sealed_root
    assert "sealed" in str(sealed_root)
    assert sorted(harness.accounting()) == ["sealed", "train"]


def test_the_harness_declares_no_agent_visible_split_so_every_split_is_scorable(harness):
    """Why the src change was needed: the solver-checker protocol never scores
    the Agent-visible split, and the training split is the Agent-visible one in
    a configured run. With no Agent there is no such split."""
    assert harness.protocol["agent_split"] is None
    assert sorted(harness.protocol["splits"]) == ["dev", "test", "validation"]
    receipt = json.loads((harness.run_dir / "platform_evaluation.json").read_text())
    assert receipt["agent_split"] is None
    assert receipt["evaluator_fingerprint"] == harness.fingerprint
    assert receipt["collections"]["train"]["split"] == "dev"


def test_the_analyze_channel_carries_the_platforms_rows(harness, tmp_path):
    """The second half of what was missing, end to end.

    ``library/rollout.py`` builds its ``cases`` from the platform's
    per-instance rows and ``library/analyze.py`` distils them into the bounded
    evidence ``mutate`` reads. With aggregate-only feedback ``cases`` was empty
    and the operator distilled an empty string every round -- exit 0, nothing
    observed, which is the failure mode ``loop_runner``'s docstring records.

    This runs the two real operators at the real positions through the real
    :class:`~multivac_rsi.loop_runner.LoopRunner`, on rows that came back from
    ``submit_attempt``, and writes the lap's observation out as an artefact.
    """
    from multivac_rsi.loop_runner import LoopRunner
    from multivac_rsi.loop_structure import parse_declared_loop

    solver = solver_tree(harness.workroot, "parent", keep=3)
    parent = {"version_id": "v1", "solver_dir": solver, "pipeline": ["strash"]}
    recorded = []
    only_observe = {
        "observe->change": {"nobody": "this test runs the observe fill alone"},
        "change": {"nobody": "this test runs the observe fill alone"},
        "change->experiment": {"nobody": "this test runs the observe fill alone"},
        "experiment": {"framework": "the harness evaluates the candidate"},
        "experiment->observe": {"nobody": "this test runs the observe fill alone"}}
    structure = parse_declared_loop({
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": {**only_observe, "observe": [
            {"name": "rollout",
             "plugin": "rollout_parent = package:library:rollout.parent_evaluation",
             "outputs": ["rollout"], "options": {"level": "probe"}},
            {"name": "analyze",
             "plugin": "analyze_failure_patterns = package:library:analyze.failure_patterns",
             "inputs": ["rollout"], "outputs": ["observation"],
             "options": {"max_chars": 30000, "top_k": 5, "slow_s": 60}}]}})
    assert structure.is_total
    runner = LoopRunner(
        structure, package_root=HARNESS, run_dir=tmp_path / "loop",
        services={"state": {"rows": {"v1": parent}, "parents": ["v1"]},
                  "bench": harness, "levels": harness.levels,
                  "splits": {"train": "dev"},
                  "record_result": lambda version_id, result: recorded.append(
                      (version_id, result))})
    lap = runner.lap(1)

    rollout = lap.carried["rollout"]
    assert [case["instance"] for case in rollout["cases"]] == ["a", "b"]
    assert rollout["summary"]["level"] == "probe"
    assert rollout["summary"]["billed"] is False
    # The row the operator reads is the instance's own count and the record it
    # is measured against; the ratio it used to be handed is not there.
    assert all(case["ratio"] is None for case in rollout["cases"])
    assert all(case["lut_count"] == 3 and case["reference"] == 2
               for case in rollout["cases"])

    observation = lap.carried["observation"]
    assert observation["feedback"], "the analyze channel is empty"
    assert "3 LUTs vs best-known 2 (+1)" in observation["feedback"]
    assert observation["worst_instance"] in {"a", "b"}
    assert observation["infeasible"] == []
    assert [name for name, _ in recorded] == ["v1"]

    artefact = tmp_path / "analyze_evidence.json"
    artefact.write_text(json.dumps({"rollout": rollout, "observation": observation},
                                   indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert json.loads(artefact.read_text())["observation"]["feedback"]


def test_rollout_says_so_when_the_channel_would_be_empty(harness, tmp_path):
    """An empty observation in every round is how the wrong stage table went
    unnoticed, so the operator refuses instead of distilling nothing."""
    from library import rollout as rollout_op
    solver = solver_tree(harness.workroot, "quiet", keep=2)
    parent = {"version_id": "v1", "solver_dir": solver, "pipeline": []}
    ctx = {"state": {"rows": {"v1": parent}, "parents": ["v1"]},
           "options": {"level": "aggregate_probe"}, "bench": harness,
           "levels": {"aggregate_probe": InvocationLevel(
               name="aggregate_probe",
               openness=Openness(purpose=ProfilePurpose.TRAIN,
                                 granularity=ScoreGranularity.AGGREGATE),
               access=AccessVolume(billed=False, max_candidates=4),
               receipt_root="probe_evaluation")},
           "splits": {"train": "dev"}, "record_result": lambda *a: None}
    harness.levels["aggregate_probe"] = ctx["levels"]["aggregate_probe"]
    with pytest.raises(ValueError, match="analyze has nothing to read"):
        rollout_op.parent_evaluation(ctx)


#: Modules under ``examples/`` that start a process, and why each one is not an
#: evaluation. A task package's own checker is what the *platform* runs, so
#: ``examples/task_packages/`` is not part of this scan.
PROCESS_STARTERS = {
    "examples/algorithm_packages/submit_rjob.py":
        "submits the job to the scheduler; it evaluates nothing",
}


def test_no_example_scores_a_candidate_by_starting_a_process():
    """The audit's acceptance line.

    The harness's checker command line is still written down -- it is what the
    frozen protocol hands the platform's evaluator -- so the scan is for a
    module that both starts a process and names a scorer, plus an allow-list
    that has to say why each remaining process start is not an evaluation.
    """
    import ast
    import re
    scorer = re.compile(r"score\.py|checker/|run\.sh")
    offenders, unexplained = [], []
    for path in sorted((ROOT / "examples").rglob("*.py")):
        if "task_packages" in path.parts:
            continue
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        # Read the code, not the prose: ``library/select.py`` explains in its
        # docstring why a loop operation has no subprocess contract, and a
        # module that says "subprocess" is not a module that starts one.
        used, strings = set(), []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                used.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                used.add(node.module.split(".")[0])
            elif isinstance(node, ast.Attribute):
                used.add(ast.unparse(node))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.append(node.value)
        starts = bool({"subprocess", "multiprocessing", "pty"} & used) or any(
            name.startswith(("os.system", "os.exec", "os.popen", "os.spawn",
                             "os.fork")) for name in used)
        if not starts:
            continue
        if any(scorer.search(text) for text in strings):
            offenders.append(rel)
        elif rel not in PROCESS_STARTERS:
            unexplained.append(rel)
    assert offenders == [], offenders
    assert unexplained == [], unexplained


def test_the_group_evaluation_demo_submits_through_a_broker(tmp_path, monkeypatch, capsys):
    """The second bypass the audit found: ``examples/evaluators/run_group_demo.py``
    drove the registered backend directly, so its number had no attempt id, no
    receipt tree, no Monitor and nothing counting it."""
    plugin_dir = ROOT / "examples/plugins/json_accuracy"
    monkeypatch.syspath_prepend(str(plugin_dir))
    monkeypatch.syspath_prepend(str(ROOT / "examples/evaluators"))
    import json_accuracy

    import run_group_demo

    def registry():
        from multivac_rsi.evaluation_runtime import default_evaluation_registry
        made = default_evaluation_registry()
        made.register("evaluation_backend", "json_accuracy", json_accuracy.backend_factory)
        return made

    monkeypatch.setattr(run_group_demo, "default_evaluation_registry", registry)
    keys = []
    for index, answers in enumerate(({"q1": "a", "q2": "b"}, {"q3": "c", "q4": "d"})):
        path = tmp_path / ("key%d.json" % index)
        path.write_text(json.dumps(answers))
        keys.append("suite%d=%s" % (index, path))
    candidate = tmp_path / "answers.json"
    candidate.write_text(json.dumps({"q1": "a", "q2": "b", "q3": "c", "q4": "wrong"}))
    out = tmp_path / "group"
    monkeypatch.setattr(
        "sys.argv", ["run_group_demo", "--candidate", str(candidate),
                     "--suite", keys[0], "--suite", keys[1], "--out", str(out)])
    run_group_demo.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["attempt_id"].startswith("att-")
    assert printed["billed_calls"] == 1
    assert printed["metrics"] == {"suite0/accuracy": 1.0, "suite1/accuracy": 0.5}
    # One billed attempt means one receipt tree, which is what the direct
    # backend call never produced.
    assert Path(printed["receipt_dir"]).is_dir()
    assert (out / "broker_state.json").is_file()


def test_the_harness_objective_starts_no_process_of_its_own():
    text = (HARNESS / "epfl6_objective.py").read_text(encoding="utf-8")
    assert "import subprocess" not in text
    assert "subprocess." not in text
    # The checker command line is still declared: it is what the frozen
    # solver-checker protocol hands the platform's own evaluator.
    assert "CHECKER_ARGV" in text and "{checker}/score.py" in text
