"""Solver plugins record what identifies each instance, as the task package declares it.

The platform's practice-carryover scan knows no task; ``solver-checker`` and
``checked-plan-harness`` read the package's ``extra.instance_fingerprints``
(instance-file fields, never values), record those values for every instance
of every split while freezing, and say which splits the Agent saw, which scored
its feedback and which is final.
"""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.practice_carryover import RECORD, scan_candidate
from multivac_rsi.task_evaluation import TaskContext
from multivac_rsi_evals_solvers.solver_checker import fingerprint_declaration, instance_fingerprints
import test_plan_harness_evaluation as plan
from test_solver_checker_evaluation import plugin, source, task

DECLARED = {"numbers": [{"file": "items.json", "path": "values", "decimals": 0}],
            "note": "An instance is its item values."}


def _freeze(tmp_path, evaluation, declaration, package=None, sources=None):
    spec = replace(task(), extra={} if declaration is None else {"instance_fingerprints": declaration})
    package = package if package is not None else SimpleNamespace()
    package.task_spec = spec
    context = TaskContext(package=package, sources=sources or {"toy": source(tmp_path)})
    evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    evaluation.freeze(context)
    record = tmp_path / "run" / RECORD
    return json.loads(record.read_text()) if record.is_file() else None


def test_solver_checker_records_every_split_with_its_role_from_the_frozen_instances(tmp_path):
    record = _freeze(tmp_path, plugin(tmp_path), DECLARED)
    assert record["splits"] == {
        "dev": {"agent_visible": True, "feedback": False, "final": False},
        "validation": {"agent_visible": False, "feedback": True, "final": False},
        "test": {"agent_visible": False, "feedback": False, "final": True}}
    assert [(item["id"], item["split"], item["numbers"][0]["values"]) for item in record["instances"]] == [
        ("a", "dev", [1, 9, 2, 8]), ("b", "validation", [5, 5, 5, 20]), ("c", "validation", [3, 3, 3, 3]),
        ("d", "test", [7, 1, 1, 1]), ("e", "test", [2, 2, 9, 9])]
    assert record["instances"][0]["numbers"][0]["field"] == "items.json:values"
    assert record["declared_by"] == "task package toy: task_spec.json extra.instance_fingerprints"
    assert record["note"] == DECLARED["note"] and record["source"] == "toy"
    # The platform's scan reads the record as recorded: a solver keyed by the dev instance is reported.
    (tmp_path / "solver").mkdir()
    (tmp_path / "solver/solve.py").write_text("KNOWN = {(1, 9, 2, 8): [1, 3]}\n")
    report = scan_candidate(tmp_path / "solver", record)
    assert report["carried_instances"] == {"dev": ["a"]} and report["containers"][0]["name"] == "KNOWN"


def test_a_package_that_declares_nothing_records_nothing(tmp_path):
    assert _freeze(tmp_path, plugin(tmp_path), None) is None


def test_a_declared_field_no_instance_has_is_refused_while_freezing(tmp_path):
    declaration = {"numbers": [{"file": "items.json", "path": "valuez", "decimals": 0}]}
    with pytest.raises(ValueError, match=r"no instance has a value for: numbers\[0\] items.json:valuez"):
        _freeze(tmp_path, plugin(tmp_path), declaration)


@pytest.mark.parametrize("raw, message", [
    ({"numbers": [{"file": "../items.json", "path": "values", "decimals": 0}]}, "relative path of a JSON file"),
    ({"numbers": [{"file": "items.txt", "path": "values", "decimals": 0}]}, "relative path of a JSON file"),
    ({"numbers": [{"file": "items.json", "path": "a..b", "decimals": 0}]}, "dotted path"),
    ({"numbers": [{"file": "items.json", "path": "values", "decimals": True}]}, "printed precision"),
    ({"numbers": [{"file": "items.json", "path": "values"}]}, r"is \{decimals, file, path\}"),
    ({"strings": [{"file": "items.json"}]}, r"is \{file, path\}"),
    ({"strings": []}, "declares no strings and no numbers"),
    ({"numbers": [], "values": []}, r"is \{strings\?, numbers\?, note\?\}"),
    ({"strings": [{"file": "items.json", "path": "id"}], "note": 3}, "note is text"),
])
def test_a_malformed_declaration_is_refused(raw, message):
    with pytest.raises(ValueError, match=message):
        fingerprint_declaration(raw)


def test_prepare_refuses_a_malformed_package_declaration_before_anything_is_frozen(tmp_path):
    with pytest.raises(ValueError, match="declares no strings and no numbers"):
        _freeze(tmp_path, plugin(tmp_path), {"strings": []})
    assert not (tmp_path / "run").exists()


def test_an_instance_is_identified_by_its_directory_name_and_each_declared_value_once(tmp_path):
    folder = tmp_path / "inst-0001"
    folder.mkdir()
    (folder / "instance.json").write_text(json.dumps({
        "instance_id": "inst-0001", "target": {"id": "INST-0001", "lab": [1.5, 2.25, -3.0]},
        "targets": [{"lab": [1, 2]}, {"lab": "n/a"}], "short": "abc"}))
    declaration = fingerprint_declaration({
        "strings": [{"file": "instance.json", "path": "instance_id"}, {"file": "instance.json", "path": "target.id"},
                    {"file": "instance.json", "path": "short"}],
        "numbers": [{"file": "instance.json", "path": "target.lab", "decimals": 2},
                    {"file": "instance.json", "path": "targets[*].lab", "decimals": 1},
                    {"file": "missing.json", "path": "x", "decimals": 1}]})
    strings, numbers, found = instance_fingerprints(folder, declaration, "inst-0001")
    assert strings == [{"field": "instance directory name", "value": "inst-0001"}]
    assert numbers == [{"field": "instance.json:target.lab", "values": [1.5, 2.25, -3.0], "decimals": 2},
                       {"field": "instance.json:targets[*].lab", "values": [1, 2], "decimals": 1}]
    assert found == {("strings", 0), ("strings", 1), ("numbers", 0), ("numbers", 1)}


def test_the_plan_harness_records_its_agent_splits_as_seen(tmp_path):
    evaluation = plan.plugin(tmp_path)
    record = _freeze(tmp_path, evaluation, DECLARED, package=plan.package(tmp_path),
                     sources={"toy": plan.source(tmp_path)})
    assert record["splits"] == {
        "dev": {"agent_visible": True, "feedback": False, "final": False},
        "practice": {"agent_visible": True, "feedback": True, "final": False},
        "validation": {"agent_visible": False, "feedback": False, "final": True},
        "test": {"agent_visible": False, "feedback": False, "final": False}}
    assert ("f", "practice") in [(item["id"], item["split"]) for item in record["instances"]]
    # The held-out guard's own record is untouched beside it.
    assert (tmp_path / "run/control/heldout_fingerprints.json").is_file()
