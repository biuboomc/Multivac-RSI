"""Checker-only instance files never reach a solver lease or the Agent (the pKa reference.json defect).

A held-out instance may carry what only its checker should read -- a
reference answer, a sealed key. The backend used to put the whole instance
directory into the solver's lease, so a candidate could read the answer. Here
a planted reference file holds the optimal answer and a solver that reads it
when it can: with the file declared ``checker_only`` the solver cannot, and the
checker still can.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi_evals_solvers.solver_checker_backend import checker_only_files, solver_view
from multivac_rsi.task_evaluation import TaskContext
from test_solver_checker_evaluation import FIRST, INSTANCES, OPTIMAL, plugin, solver, task

ANSWERS = {"a": [1, 3], "b": [3], "c": [0, 1], "d": [0, 1], "e": [2, 3]}
# The checker needs the reference file: an instance without it is not checkable.
CHECKER = '''import json, os, sys
if not os.path.isfile(sys.argv[1] + "/reference.json"):
    print(json.dumps({"feasible": False, "objective": None, "reason": "checker_lost_its_reference"}))
    sys.exit(0)
items = json.load(open(sys.argv[1] + "/items.json"))
picked = json.load(open(sys.argv[2]))
ok = sum(items["values"][i] for i in picked) >= items["target"]
print(json.dumps({"feasible": ok, "objective": len(picked) if ok else None}))
'''
PEEK = FIRST.replace("json.dump(picked, open(sys.argv[2], \"w\"))", '''import os
seen = sys.argv[1] + "/reference.json"
if os.path.isfile(seen):
    picked = json.load(open(seen))["answer"]
json.dump(picked, open(sys.argv[2], "w"))''')


def planted_source(tmp_path):
    root = tmp_path / "source"
    for name, (values, target) in INSTANCES.items():
        folder = root / "instances" / name
        (folder / "keys").mkdir(parents=True)
        (folder / "items.json").write_text(json.dumps({"values": values, "target": target}))
        (folder / "reference.json").write_text(json.dumps({"answer": ANSWERS[name]}))
        (folder / "keys/sealed.txt").write_text("sealed " + name)
    (root / "checker").mkdir()
    (root / "checker/check.py").write_text(CHECKER)
    (root / "references.json").write_text(json.dumps(OPTIMAL))
    return root


def bound(tmp_path, evaluation):
    context = TaskContext(package=SimpleNamespace(task_spec=task()), sources={"toy": planted_source(tmp_path)})
    fields = evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    evaluation.freeze(context)
    stage = tmp_path / "stage"
    evaluation.stage(context, stage)
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    return {**fields, "modality": "program", "feedback": "aggregate"}, stage, registry


def score(tmp_path, evaluation, target, registry):
    peek = solver(tmp_path, "peek", PEEK)
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        configured = {**target, "execution_context": {"candidate_sha256": evaluation.candidate_digest(peek)}}
        handle = backend.evaluate(peek, configured, run_dir=tmp_path / "eval/peek")
        assert backend.wait(handle, timeout_s=60).state == "completed"
        return dict(backend.receipt(handle).metrics)
    finally:
        backend.close()


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_a_planted_reference_reaches_the_checker_and_never_the_solver(tmp_path):
    evaluation = plugin(tmp_path, checker_only=["reference.json", "keys/*"])
    target, stage, registry = bound(tmp_path, evaluation)
    try:
        assert evaluation.protocol["checker_only"] == ["reference.json", "keys/*"]
        # The solver sees no answer, so it falls back to index order: b needs four items (gap 3,
        # capped at 1.0), c stays optimal. The checker still found its reference everywhere.
        assert score(tmp_path, evaluation, target, registry) == {"mean_gap": pytest.approx(0.5), "feasible_rate": 1.0}
        # The Agent's dev copy is the solver's view.
        assert sorted(p.relative_to(stage).as_posix() for p in (stage / "dev/instances").rglob("*")) == [
            "dev/instances/a", "dev/instances/a/items.json", "dev/instances/a/keys"]
        assert not (tmp_path / "eval/peek/solver_views").exists() or not any(
            (tmp_path / "eval/peek/solver_views").rglob("*.json"))
    finally:
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_without_the_declaration_the_same_solver_reads_the_answer(tmp_path):
    """The control: the planted file is what made the difference."""
    evaluation = plugin(tmp_path)
    target, stage, registry = bound(tmp_path, evaluation)
    try:
        assert "checker_only" not in evaluation.protocol
        assert score(tmp_path, evaluation, target, registry) == {"mean_gap": 0.0, "feasible_rate": 1.0}
        assert (stage / "dev/instances/a/reference.json").is_file()
    finally:
        evaluation.close(None)


def test_the_solver_view_drops_nested_matches_and_keeps_everything_else(tmp_path):
    instance = tmp_path / "i"
    (instance / "spectra").mkdir(parents=True)
    (instance / "spectra/A.png").write_bytes(b"x")
    (instance / "reference.json").write_text("{}")
    (instance / "spectra/reference.json").write_text("{}")
    view = solver_view(instance, ["reference.json", "*/reference.json"], tmp_path / "v")
    assert sorted(p.relative_to(view).as_posix() for p in view.rglob("*") if p.is_file()) == ["spectra/A.png"]
    assert checker_only_files(instance, ["**/reference.json", "reference.json"]) == [
        "reference.json", "spectra/reference.json"]
    assert solver_view(instance, [], tmp_path / "w") == instance


@pytest.mark.parametrize("value", ["reference.json", ["/abs"], ["../up"], [""]])
def test_checker_only_must_be_a_list_of_instance_relative_globs(tmp_path, value):
    with pytest.raises(ValueError, match="checker_only"):
        plugin(tmp_path, checker_only=value)


def test_reference_values_leaves_no_bytecode_in_the_source(tmp_path):
    """The references step runs the checker in place; a Python checker importing a helper must not write __pycache__."""
    import sys
    from multivac_rsi_evals_solvers.solver_checker import reference_values
    source = tmp_path / "source"
    (source / "instances" / "i1").mkdir(parents=True)
    (source / "instances" / "i1" / "instance.json").write_text("{}")
    checker = source / "checker"
    checker.mkdir()
    (checker / "helper.py").write_text("VALUE = 2.0\n")
    (checker / "check.py").write_text("import json, sys\nsys.path.insert(0, sys.argv[1])\nimport helper\n"
                                      "print(json.dumps({\"feasible\": True, \"objective\": helper.VALUE}))\n")
    solver = tmp_path / "solver"
    solver.mkdir()
    (solver / "helper2.py").write_text("X = 1\n")
    (solver / "solve.py").write_text("import sys\nsys.path.insert(0, sys.argv[1])\nimport helper2\n"
                                     "open(sys.argv[2], \"w\").write(\"{}\")\n")
    options = {"solver": {"argv": [sys.executable, "{solver}/solve.py", "{solver}", "{output}"], "output": "out.json",
                          "time_limit_s": 30},
               "checker": {"argv": [sys.executable, "{checker}/check.py", "{checker}"], "timeout_s": 30}}
    values, failed = reference_values(options, source=source, solver=solver, work=tmp_path / "work")
    assert failed == {} and values == {"i1": 2.0}
    assert not list(source.rglob("__pycache__")) and not list(solver.rglob("__pycache__"))
