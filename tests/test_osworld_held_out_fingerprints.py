"""The OSWorld weights evaluator registers its held-out splits with the training guard.

A weights run trains the target model, and ``multivac_rsi.heldout_guard``
compares every snapshot the Agent submits against the fingerprints the
evaluation recorded when it froze its splits. This evaluator recorded none, so
every submission of a 30-submission run was reported as "held-out check not
performed" -- a state a reader cannot tell apart from a checked one unless the
record says which it was.
"""
import hashlib
import importlib
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.heldout_guard import HeldOutGuard, HeldOutLeak


def _module(name):
    return importlib.import_module("examples.task_packages.osworld_harness.adapters." + name)


runner = _module("runner")
trajectory_seal = _module("trajectory_seal")
weights_evaluation = _module("weights_evaluation")

#: Two task sets as an evaluator binds them: the split a run scores its
#: attempts on (its gate, which an Agent therefore sees) and one it does not.
SETS = {"practice": (("libreoffice_calc", "aaaa1111", b'{"id": "aaaa1111", "instruction": "practice"}'),),
        "final": (("libreoffice_calc", "bbbb2222", b'{"id": "bbbb2222", "instruction": "held out"}'),
                  ("os", "cccc3333", b'{"id": "cccc3333", "instruction": "held out too"}'))}
BODIES = {row[1]: row[2] for rows in SETS.values() for row in rows}


def task_sets():
    tasks = {}
    for split, rows in SETS.items():
        tasks[split] = tuple(runner.TaskSpec(category=category, task_id=task_id,
                                             task_path="evaluation_examples/" + task_id + ".json",
                                             sha256=hashlib.sha256(body).hexdigest())
                             for category, task_id, body in rows)
    return SimpleNamespace(
        splits=tuple(tasks), gate="practice", of=tasks.__getitem__,
        protocol=lambda: {"splits": sorted(tasks)},
        freeze_record=lambda: {"split_sizes": {split: len(rows) for split, rows in tasks.items()}})


def test_only_the_splits_no_agent_scores_on_are_fingerprinted():
    """The gate split is the one an Agent is scored on, so it is not held out."""
    sets = task_sets()
    held = trajectory_seal.held_out_fingerprints(sets, gate=sets.gate)

    assert {(item["id"], item["split"]) for item in held} == {
        ("task-libreoffice_calc-bbbb2222", "final"), ("task-os-cccc3333", "final")}
    assert held[0]["strings"] == [held[0]["id"]]
    assert {item["files"][0]["sha256"] for item in held} == {
        hashlib.sha256(BODIES["bbbb2222"]).hexdigest(), hashlib.sha256(BODIES["cccc3333"]).hexdigest()}


def test_freezing_the_splits_writes_the_record_the_training_guard_reads(tmp_path):
    """And the guard then refuses the two things this evaluator can recognise."""
    evaluation = weights_evaluation.OsWorldWeightsEvaluation.__new__(
        weights_evaluation.OsWorldWeightsEvaluation)
    evaluation.source_root = tmp_path / "source"
    evaluation.harness_path = tmp_path / "harness"
    evaluation.harness_sha256 = "0" * 64
    evaluation.fingerprint = "fingerprint"
    evaluation.target_runtime = "docker"
    evaluation.source_name = "osworld"
    evaluation.task_sets = task_sets()
    evaluation.serve = SimpleNamespace(protocol=lambda: {})
    run = tmp_path / "run"
    private = run / "control/task"
    private.mkdir(parents=True)
    context = SimpleNamespace(private_dir=private, host=SimpleNamespace(run_dir=run))

    assert HeldOutGuard.load(run) is None, "a guard before the splits are frozen"
    evaluation.freeze(context)

    guard = HeldOutGuard.load(run)
    assert guard is not None, "freezing the splits recorded no held-out fingerprints"
    assert guard.describe()["held_out_instances"] == 2
    record = json.loads((run / "control/heldout_fingerprints.json").read_text(encoding="utf-8"))
    assert record["source"] == "osworld"

    # Training data naming only the split the Agent is scored on passes.
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "episodes.jsonl").write_text(
        json.dumps({"task": "task-libreoffice_calc-aaaa1111", "reward": 1}) + "\n", encoding="utf-8")
    (clean / "upstream.json").write_bytes(BODIES["aaaa1111"])
    guard.check(clean)

    # A held-out task id, and a verbatim copy of a held-out task file, do not.
    named = tmp_path / "named"
    named.mkdir()
    (named / "episodes.jsonl").write_text(
        json.dumps({"task": "task-os-cccc3333", "reward": 1}) + "\n", encoding="utf-8")
    with pytest.raises(HeldOutLeak) as by_name:
        guard.check(named)
    assert by_name.value.kind == "string" and by_name.value.split == "final"

    copied = tmp_path / "copied"
    copied.mkdir()
    (copied / "task.json").write_bytes(BODIES["bbbb2222"])
    with pytest.raises(HeldOutLeak) as by_file:
        guard.check(copied)
    assert by_file.value.kind == "file" and by_file.value.instance == "task-libreoffice_calc-bbbb2222"


def test_what_this_record_cannot_catch_is_said_where_it_is_built():
    """The limit is in the function's own words, because a pass is read as proof."""
    assert "reworded" in trajectory_seal.held_out_fingerprints.__doc__
