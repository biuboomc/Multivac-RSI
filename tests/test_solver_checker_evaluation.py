"""Solver-checker plugin: real local leases, a toy checker and Host-side scoring."""
import json
import os
from pathlib import Path
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_solvers.solver_checker_backend import instance_score
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
from multivac_rsi.task_evaluation import TaskContext
from multivac_rsi_evals_solvers.solver_checker import (SolverCheckerEvaluation, finalize_source,
                                                       reference_values, write_checksums)

IMAGE = "registry.example/toy@sha256:" + "0" * 64
# Toy task: pick item indices whose values reach the target; fewer items is better.
CHECKER = '''import json, sys
items = json.load(open(sys.argv[1] + "/items.json"))
try:
    picked = json.load(open(sys.argv[2]))
    ok = (isinstance(picked, list) and len(set(picked)) == len(picked)
          and all(type(i) is int and 0 <= i < len(items["values"]) for i in picked)
          and sum(items["values"][i] for i in picked) >= items["target"])
except ValueError:
    ok, picked = False, []
print(json.dumps({"feasible": ok, "objective": len(picked) if ok else None}))
'''
GREEDY = '''import json, sys
items = json.load(open(sys.argv[1] + "/items.json"))
order = sorted(range(len(items["values"])), key=lambda i: -items["values"][i])
picked, total = [], 0
for i in order:
    if total >= items["target"]:
        break
    picked.append(i); total += items["values"][i]
json.dump(picked, open(sys.argv[2], "w"))
'''
FIRST = GREEDY.replace("key=lambda i: -items[\"values\"][i]", "key=lambda i: i")
INSTANCES = {"a": ([1, 9, 2, 8], 10), "b": ([5, 5, 5, 20], 20), "c": ([3, 3, 3, 3], 6),
             "d": ([7, 1, 1, 1], 8), "e": ([2, 2, 9, 9], 18)}
OPTIMAL = {"a": 2, "b": 1, "c": 2, "d": 2, "e": 2}


def source(tmp_path):
    root = tmp_path / "source"
    for name, (values, target) in INSTANCES.items():
        (root / "instances" / name).mkdir(parents=True)
        (root / "instances" / name / "items.json").write_text(json.dumps({"values": values, "target": target}))
    (root / "checker").mkdir()
    (root / "checker" / "check.py").write_text(CHECKER)
    (root / "references.json").write_text(json.dumps(OPTIMAL))
    return root


def solver(tmp_path, name, program):
    root = tmp_path / name
    root.mkdir()
    (root / "solve.py").write_text(program)
    (root / "run.sh").write_text("#!/bin/sh\nexec python3 \"$(dirname \"$0\")/solve.py\" \"$1\" \"$2\"\n")
    return root


def plugin(tmp_path, **changes):
    options = dict(evaluator_compute={"backend": "local", "options": {"root": str(tmp_path / "units")}},
        image=IMAGE, source="toy", reference_id="greedy", suite="toy subset", require_offline=False,
        splits={"dev": ["a"], "validation": ["b", "c"], "test": ["d", "e"]},
        solver={"argv": ["python3", "{solver}/solve.py", "{instance}", "{output}"], "time_limit_s": 20,
                "output": "picked.json"},
        checker={"argv": ["python3", "{checker}/check.py", "{instance}", "{output}"], "timeout_s": 20},
        metric={"id": "mean_gap", "objective": "minimize", "score": "relative_gap", "infeasible_score": 1.0})
    options.update(changes)
    return SolverCheckerEvaluation(**options)


def task():
    return TaskSpec(task_id="toy", run_id="toy", goal="toy", domain="optimization",
        feedback=FeedbackGranularity.AGGREGATE, compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=600, gpu_s=0, llm_tokens=None, lease_count=20, max_concurrent_leases=4,
                          max_gpu_per_lease=0, max_concurrent_gpus=0),
        roles=dev_open_role_table(), isolation_label="dev-open")


def bound(tmp_path, evaluation):
    context = TaskContext(package=SimpleNamespace(task_spec=task()), sources={"toy": source(tmp_path)})
    fields = evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    facts = evaluation.freeze(context)
    stage = tmp_path / "stage"
    evaluation.stage(context, stage)
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    target = {**fields, "modality": "program", "feedback": "aggregate"}
    return target, facts, stage, registry


#: What identifies one toy instance, as a task package declares it
#: (``task_spec.json`` ``extra.instance_fingerprints``): the id the instance
#: carries, and the values it is scored on.
FINGERPRINTS = {"strings": [{"file": "instance.json", "path": "instance_id"}],
                "numbers": [{"file": "items.json", "path": "values", "decimals": 0}],
                "note": "the instance id and the values it is scored on"}


def prepared_with_fingerprints(tmp_path):
    """A prepared toy evaluation whose package declares what identifies an instance."""
    root = source(tmp_path)
    for name in INSTANCES:
        (root / "instances" / name / "instance.json").write_text(
            json.dumps({"instance_id": "inst-" + name}), encoding="utf-8")
    spec = replace(task(), extra={"instance_fingerprints": FINGERPRINTS})
    context = TaskContext(package=SimpleNamespace(task_spec=spec), sources={"toy": root})
    evaluation = plugin(tmp_path)
    evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    return evaluation, context


def test_freezing_the_splits_registers_the_held_out_ones_with_the_training_guard(tmp_path):
    """A weights run on this task was training with no held-out check at all.

    Only the Agent's own split is visible; the other two are the measurement.
    Until this record exists ``HeldOutGuard.load`` finds nothing, and every
    training submission is recorded as "held-out check not performed" -- which
    is not the same as clean. Once it exists the same submissions are compared
    against the held-out instances' ids, their value tuples and the bytes of
    their frozen files.
    """
    from multivac_rsi.heldout_guard import HeldOutGuard, HeldOutLeak

    evaluation, context = prepared_with_fingerprints(tmp_path)
    run = context.host.run_dir
    assert HeldOutGuard.load(run) is None, "a guard before the splits are frozen"

    evaluation.freeze(context)

    guard = HeldOutGuard.load(run)
    assert guard is not None, "freezing the splits recorded no held-out fingerprints"
    record = json.loads((run / "control/heldout_fingerprints.json").read_text(encoding="utf-8"))
    assert {(item["id"], item["split"]) for item in record["instances"]} == {
        ("b", "validation"), ("c", "validation"), ("d", "test"), ("e", "test")}, \
        "the Agent's own split is not held out from it"

    # Training data that carries the Agent's own split passes; each of the three
    # kinds of held-out content is refused, and the refusal names the instance.
    agent_side = tmp_path / "clean"
    agent_side.mkdir()
    (agent_side / "notes.jsonl").write_text(
        json.dumps({"instance": "inst-a", "picked": 2}) + "\n", encoding="utf-8")
    guard.check(agent_side)

    frozen = evaluation.private / "splits/validation/b"
    planted = {"string": json.dumps({"seen": "inst-b"}).encode("utf-8"),
               "numbers": json.dumps({"values": INSTANCES["b"][0]}).encode("utf-8"),
               "file": (frozen / "items.json").read_bytes()}
    refused = {}
    for label, body in planted.items():
        folder = tmp_path / ("leak-" + label)
        folder.mkdir()
        (folder / "train.json").write_bytes(body)
        with pytest.raises(HeldOutLeak) as raised:
            guard.check(folder)
        refused[label] = raised.value
    assert refused["string"].kind == "string" and refused["string"].instance == "b"
    assert refused["numbers"].kind == "numbers" and refused["numbers"].split == "validation"
    assert refused["file"].kind == "file" and refused["file"].instance == "b"

    # And what the run will record of a submission that matched nothing: checked,
    # against these fingerprints -- not "clean".
    described = guard.describe()
    assert described["held_out_instances"] == 4
    assert "is not evidence that the data carries no held-out content" in described["compares"]


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_solver_runs_offline_lease_and_checker_scores_on_host(tmp_path):
    evaluation = plugin(tmp_path)
    target, facts, stage, registry = bound(tmp_path, evaluation)
    try:
        assert sorted(p.name for p in (stage / "dev/instances").iterdir()) == ["a"]
        assert (stage / "dev/checker/check.py").is_file()
        assert json.loads((stage / "dev/references.json").read_text()) == {"a": 2}
        assert facts["split_sizes"] == {"dev": 1, "validation": 2, "test": 2}
        greedy, first = solver(tmp_path, "greedy", GREEDY), solver(tmp_path, "first", FIRST)
        backend = evaluation_backend_from_config(target, registry=registry)
        try:
            results = {}
            for name, path in (("greedy", greedy), ("first", first)):
                digest = evaluation.candidate_digest(path)
                assert digest == payload_digest(kind="solver_program", answers={}, path=path)
                configured = {**target, "execution_context": {"candidate_sha256": digest}}
                handle = backend.evaluate(path, configured, run_dir=tmp_path / "eval" / name)
                assert backend.wait(handle, timeout_s=60).state == "completed"
                results[name] = dict(backend.receipt(handle).metrics)
            # validation b, c: greedy is optimal; index order needs 4 items on b (gap 3, capped at the
            # infeasible penalty 1.0) and stays optimal on c.
            assert results["greedy"] == {"mean_gap": 0.0, "feasible_rate": 1.0}
            assert results["first"] == {"mean_gap": pytest.approx(0.5), "feasible_rate": 1.0}
            detail = json.loads((tmp_path / "eval/first/private_instance_results.json").read_text())
            assert detail["b"]["objective"] == 4 and detail["b"]["reference"] == 1
            test = {**target, "split": "test", "execution_context": {"candidate_sha256": evaluation.candidate_digest(greedy)}}
            handle = backend.evaluate(greedy, test, run_dir=tmp_path / "eval/final")
            assert backend.wait(handle, timeout_s=60).state == "completed"
            assert dict(backend.receipt(handle).metrics) == {"mean_gap": 0.0, "feasible_rate": 1.0}
        finally:
            backend.close()
    finally:
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_broken_slow_and_missing_outputs_score_as_infeasible(tmp_path):
    evaluation = plugin(tmp_path, solver={"argv": ["python3", "{solver}/solve.py", "{instance}", "{output}"],
                                          "time_limit_s": 1, "grace_s": 1, "output": "picked.json"})
    target, _, _, registry = bound(tmp_path, evaluation)
    program = ('import json, sys, time\nname = sys.argv[1].rstrip("/").split("/")[-1]\n'
               'time.sleep(5) if name == "b" else json.dump([0], open(sys.argv[2], "w"))\n')
    slow = solver(tmp_path, "slow", program)
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        configured = {**target, "execution_context": {"candidate_sha256": evaluation.candidate_digest(slow)}}
        handle = backend.evaluate(slow, configured, run_dir=tmp_path / "eval/slow")
        assert backend.wait(handle, timeout_s=60).state == "completed"
        # b times out; c gets one item of value 3 < 6 and is infeasible.
        assert dict(backend.receipt(handle).metrics) == {"mean_gap": 1.0, "feasible_rate": 0.0}
        detail = json.loads((tmp_path / "eval/slow/private_instance_results.json").read_text())
        assert detail["b"]["reason"] == "timeout" and detail["c"]["reason"] == "infeasible"
    finally:
        backend.close()
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_a_checker_that_refuses_the_instance_keeps_its_own_reason(tmp_path):
    """An unreadable instance must not reach the results as an infeasible solution."""
    refusing = ('import json, sys\n'
                'print(json.dumps({"feasible": False, "objective": None, "reason": "model_unreadable"}))\n')
    root = source(tmp_path)
    (root / "checker" / "check.py").write_text(refusing)
    evaluation = plugin(tmp_path)
    context = TaskContext(package=SimpleNamespace(task_spec=task()), sources={"toy": root})
    fields = evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    evaluation.freeze(context)
    evaluation.stage(context, tmp_path / "stage")
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    target = {**fields, "modality": "program", "feedback": "aggregate"}
    try:
        metrics, detail = _evaluate(tmp_path, evaluation, registry, target, GREEDY, "refused")
        assert metrics == {"mean_gap": 1.0, "feasible_rate": 0.0}
        assert {entry["reason"] for entry in detail.values()} == {"model_unreadable"}
    finally:
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_a_single_instance_split_reports_its_measurement_and_record(tmp_path):
    """A gap of zero must arrive beside the numbers it came from."""
    evaluation = plugin(tmp_path, splits={"dev": ["a"], "validation": ["b"], "test": ["c"]})
    target, _, _, registry = bound(tmp_path, evaluation)
    declared = {m["id"]: m for m in target["metrics"]}
    assert "measured_value" in declared and "record_value" in declared
    assert declared["measured_value"]["public"] is True
    metrics, _ = _evaluate(tmp_path, evaluation, registry, target, GREEDY, "single")
    # Instance b needs 20 and one item of value 20 reaches it: one item, the record.
    assert metrics["measured_value"] == 1.0 and metrics["record_value"] == float(OPTIMAL["b"])
    assert metrics["mean_gap"] == 0.0, "the gap is zero while the numbers say 1 against a record of 1"
    evaluation.close(None)


def _vector_references(tmp_path, evaluation):
    """``bound``, with the frozen source's references in the official shape.

    A near-copy rather than a flag on ``bound``: the references have to be
    rewritten between building the source and ``freeze``, which is where they
    are validated, and ``source`` is not idempotent so it cannot be called a
    second time around it.
    """
    root = source(tmp_path)
    (root / "references.json").write_text(json.dumps(
        {name: {"objective": value, "saturations_rle": [[float(value), 2]],
                "saturations_decimal_places": 6} for name, value in OPTIMAL.items()}), encoding="utf-8")
    context = TaskContext(package=SimpleNamespace(task_spec=task()), sources={"toy": root})
    fields = evaluation.prepare(context)
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    evaluation.freeze(context)
    evaluation.stage(context, tmp_path / "stage")
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    return {**fields, "modality": "program", "feedback": "aggregate"}, registry


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_a_reference_that_carries_a_vector_freezes_scores_and_reports(tmp_path):
    """A pool score ranks load vectors, so the official source's references map
    an instance to a mapping instead of a number. Four separate places read a
    reference as a number, and this runs all four in one evaluation: ``freeze``
    validates every reference, ``instance_rows`` discloses the record on each
    per-task row, ``instance_score`` converts before dispatching on the mode,
    and a single-instance split reports the record beside the measurement.

    A failure here surfaces as ``state == "completed"`` not holding, which
    names nothing: the cause is in the evaluation's own log under the run dir.
    """
    evaluation = plugin(tmp_path, splits={"dev": ["a"], "validation": ["b"], "test": ["c"]})
    target, registry = _vector_references(tmp_path, evaluation)
    metrics, detail = _evaluate(tmp_path, evaluation, registry, target, GREEDY, "vector")

    assert metrics["record_value"] == float(OPTIMAL["b"]), "the number comes out of the mapping"
    assert metrics["mean_gap"] == 0.0
    # The detail file keeps the reference whole, which is what makes it the
    # pool's own baseline: ``pool_vectors`` reads the vector back out of here
    # and needs no second source for it.
    assert detail["b"]["reference"] == {"objective": OPTIMAL["b"], "saturations_rle": [[1.0, 2]],
                                        "saturations_decimal_places": 6}

    staged = json.loads((tmp_path / "stage/dev/references.json").read_text(encoding="utf-8"))
    # The Agent is handed its split's reference whole, vector included. Whether
    # the baseline's load profile belongs in Agent-visible feedback beside its
    # objective is a question for the official package's configuration, not for
    # this plugin; it is pinned here so deciding it changes a test rather than
    # passing unnoticed.
    assert staged["a"]["saturations_rle"] == [[float(OPTIMAL["a"]), 2]]
    evaluation.close(None)


def test_an_objective_score_reports_the_number_itself_and_no_record(tmp_path):
    """A record is somebody else's published value, so a gap against it is only as
    current as our copy. An objective score needs none: it is what the candidate
    achieved, and the Agent is handed no reference values at all."""
    evaluation = plugin(tmp_path, splits={"dev": ["a"], "validation": ["b"], "test": ["c"]},
                        metric={"id": "items", "objective": "maximize", "score": "objective",
                                "infeasible_score": 0.0})
    target, _, _, registry = bound(tmp_path, evaluation)
    # Nothing beside the scored pair: the metric already *is* the measurement.
    assert {m["id"] for m in target["metrics"]} == {"items", "feasible_rate"}
    metrics, _ = _evaluate(tmp_path, evaluation, registry, target, GREEDY, "single")
    assert metrics["items"] == 1.0, "one item fits instance b, and that is the score"
    assert "record_value" not in metrics and "measured_value" not in metrics
    evaluation.close(None)


def test_an_objective_score_hands_the_agent_no_reference_values(tmp_path):
    evaluation = plugin(tmp_path, metric={"id": "items", "objective": "maximize",
                                          "score": "objective", "infeasible_score": 0.0})
    _target, facts, stage, _registry = bound(tmp_path, evaluation)
    assert (stage / "dev/instances").is_dir() and not (stage / "dev/references.json").exists()
    assert "dev_references" not in facts, "a record we copied once is not handed over as fact"
    evaluation.close(None)


def test_a_many_instance_split_keeps_reporting_the_gap_alone(tmp_path):
    """No single number is "the" measurement across instances, so none is claimed."""
    evaluation = plugin(tmp_path)
    target, _, _, _ = bound(tmp_path, evaluation)
    assert {m["id"] for m in target["metrics"]} == {"mean_gap", "feasible_rate"}
    evaluation.close(None)


#: The worst-instance protocol of ``roadef2026_segment_routing_worst``, in the
#: toy task's terms: the problem's own figure, the worst instance of the split,
#: and the mean of the same figures reported beside it and never optimised.
WORST = {"id": "worst_instance", "objective": "minimize", "score": "objective",
         "infeasible_score": 20.0, "aggregate": "max"}
ALSO_MEAN = [{"id": "mean_instance", "score": "objective", "aggregate": "mean"}]


def test_a_protocol_that_declares_no_aggregate_does_not_carry_the_key(tmp_path):
    """Which is why every protocol frozen before this key existed keeps its fingerprint.

    The evaluator fingerprint is a digest of the protocol dict, so a key that
    appears with its default value would move the fingerprint of nine shipped
    packages and refuse every run resumed against one.
    """
    evaluation = plugin(tmp_path)
    bound(tmp_path, evaluation)
    try:
        assert "aggregate" not in evaluation.protocol["metric"]
        assert "also" not in evaluation.protocol
    finally:
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_the_worst_instance_aggregate_reports_the_worst_and_not_the_mean(tmp_path):
    """Validation is two instances; ``first`` is optimal on one and not the other.

    The mean averages that away -- which is the whole reason this aggregate
    exists -- so the two numbers are different numbers on the same results, and
    the worst one is the one the gate reads.
    """
    evaluation = plugin(tmp_path, metric=dict(WORST), also=list(ALSO_MEAN))
    target, facts, _, registry = bound(tmp_path, evaluation)
    try:
        assert [m["id"] for m in target["metrics"]] == ["worst_instance", "feasible_rate",
                                                        "mean_instance"]
        assert facts["metrics"] == ["worst_instance", "feasible_rate", "mean_instance"]
        assert facts["primary_metric"] == "worst_instance" and facts["aggregate"] == "max"
        metrics, detail = _evaluate(tmp_path, evaluation, registry, target, FIRST, "worst")
        objectives = sorted(detail[name]["objective"] for name in detail)
        assert objectives == [2, 4], "index order needs four items on b and is optimal on c"
        assert metrics == {"worst_instance": 4.0, "mean_instance": 3.0, "feasible_rate": 1.0}
    finally:
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_one_unanswered_instance_makes_the_whole_attempt_the_worst_it_can_be(tmp_path):
    """What ``max`` and the penalty say together, and the reason to say it.

    A worst-case objective that let an infeasible instance be averaged away
    would be answering a different question than the one it was configured for.
    """
    evaluation = plugin(tmp_path, metric=dict(WORST), also=list(ALSO_MEAN),
                        solver={"argv": ["python3", "{solver}/solve.py", "{instance}", "{output}"],
                                "time_limit_s": 1, "grace_s": 1, "output": "picked.json"})
    target, _, _, registry = bound(tmp_path, evaluation)
    program = ('import json, sys, time\nname = sys.argv[1].rstrip("/").split("/")[-1]\n'
               'time.sleep(5) if name == "b" else json.dump([0, 1], open(sys.argv[2], "w"))\n')
    try:
        metrics, detail = _evaluate(tmp_path, evaluation, registry, target, program, "timeout")
        assert detail["b"]["reason"] == "timeout" and detail["c"]["feasible"] is True
        assert metrics["worst_instance"] == 20.0, "the penalty, which is worse than any answer"
        assert metrics["mean_instance"] == 11.0 and metrics["feasible_rate"] == 0.5
    finally:
        evaluation.close(None)


@pytest.mark.parametrize("changes,message", [
    ({"metric": {**WORST, "aggregate": "median"}}, "metric.aggregate is one of"),
    ({"metric": dict(WORST), "also": [{"id": "worst_instance", "score": "objective"}]},
     "distinct from the scored metric"),
    ({"metric": dict(WORST), "also": [{"id": "feasible_rate", "score": "objective"}]},
     "distinct from the scored metric"),
    ({"metric": dict(WORST), "also": [{"id": "x", "score": "objective"},
                                      {"id": "x", "score": "relative_gap"}]},
     "from each other"),
    ({"metric": dict(WORST), "also": [{"id": "x", "score": "nonsense"}]}, "also\\[\\].score is one of"),
    ({"metric": dict(WORST), "also": [{"id": "x", "score": "objective", "aggregate": "p95"}]},
     "also\\[\\].aggregate is one of"),
    ({"metric": dict(WORST), "also": [{"score": "objective"}]}, "also"),
])
def test_a_second_metric_that_shadows_or_misnames_itself_is_refused(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        plugin(tmp_path, **changes)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_a_second_metric_may_score_differently_from_the_one_that_is_optimised(tmp_path):
    """``also`` inherits the scored metric and states only what differs.

    Here the reported one is the old mean relative gap over the same results,
    which is how one line can be read in another's terms without the gate ever
    reading it. It states no aggregate and is a mean, not the worst case it
    would inherit: the entry reads ``mean_gap`` and that is what it is.
    """
    evaluation = plugin(tmp_path, metric=dict(WORST),
                        also=[{"id": "mean_gap", "score": "relative_gap", "infeasible_score": 1.0}])
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        metrics, _ = _evaluate(tmp_path, evaluation, registry, target, FIRST, "mixed")
        # The same numbers the mean-gap protocol reports for this candidate.
        assert metrics == {"worst_instance": 4.0, "mean_gap": pytest.approx(0.5),
                           "feasible_rate": 1.0}
    finally:
        evaluation.close(None)


def test_a_target_that_leaves_out_a_reported_metric_is_refused(tmp_path):
    """The adapter is held to the metric list its protocol declares, in order."""
    evaluation = plugin(tmp_path, metric=dict(WORST), also=list(ALSO_MEAN))
    target, _, _, _ = bound(tmp_path, evaluation)
    from multivac_rsi_evals_solvers.solver_checker_backend import SolverCheckerAdapter, SolverCheckerError
    checker = SolverCheckerAdapter(None, evaluation.protocol, evaluation.fingerprint)
    try:
        checker.validate_target(target)
        thinner = {**target, "metrics": [m for m in target["metrics"] if m["id"] != "mean_instance"]}
        with pytest.raises(SolverCheckerError, match="then every metric the protocol also reports"):
            checker.validate_target(thinner)
    finally:
        evaluation.close(None)


def test_a_wrong_contract_is_rejected(tmp_path):
    """``{"split": "dev"}`` used to be in this list, as a stand-in for "a split
    the Host never froze". Every split is frozen now, so an unknown split is
    what is left to refuse -- see
    ``test_the_agent_split_is_scored_from_the_frozen_copy`` for what replaced
    the agent-split rule itself."""
    evaluation = plugin(tmp_path)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        for change in ({"split": "nope"}, {"split": ""}, {"candidate_kind": "code"},
                       {"metrics": [{"id": "mean_gap"}]},
                       {"evaluator_runtime": {"fingerprint": "other"}}):
            with pytest.raises(ValueError):
                evaluation_backend_from_config({**target, **change}, registry=registry)
    finally:
        evaluation.close(None)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_the_agent_split_is_scored_from_the_frozen_copy(tmp_path):
    """An unbilled level may be scored on the split staged for the Agent, and
    what it measures is the Host's frozen copy.

    This is the whole safety of letting a probe read the training split: the
    staged directory is writable, so a score read off it would report whatever
    the Agent last left there. Here the staged copy is replaced with a
    different problem before the split is scored, and the score still belongs
    to the original instance.
    """
    evaluation = plugin(tmp_path)
    target, facts, stage, registry = bound(tmp_path, evaluation)
    try:
        frozen = tmp_path / "run/control/task/solver_checker/splits/dev/a/items.json"
        assert json.loads(frozen.read_text()) == {"values": [1, 9, 2, 8], "target": 10}
        # The Agent's own copy becomes a different problem: on this one the
        # greedy solver has to take all four items, so an objective of 2 can
        # only have come from the frozen instance.
        (stage / "dev/instances/a/items.json").write_text(
            json.dumps({"values": [1, 1, 1, 1], "target": 4}))

        greedy = solver(tmp_path, "greedy", GREEDY)
        backend = evaluation_backend_from_config({**target, "split": "dev"}, registry=registry)
        try:
            configured = {**target, "split": "dev",
                          "execution_context": {"candidate_sha256": evaluation.candidate_digest(greedy)}}
            handle = backend.evaluate(greedy, configured, run_dir=tmp_path / "eval/dev")
            assert backend.wait(handle, timeout_s=60).state == "completed"
            # This fixture's dev split holds one instance, and a one-instance
            # split also reports what was measured and the record it was
            # measured against -- which is the evidence itself here: the
            # tampered copy would have measured 4. (epfl6's dev split has
            # seven, so a real run reports the scored pair alone.)
            assert dict(backend.receipt(handle).metrics) == {
                "mean_gap": 0.0, "feasible_rate": 1.0,
                "measured_value": 2.0, "record_value": 2.0}
            detail = json.loads((tmp_path / "eval/dev/private_instance_results.json").read_text())
            assert detail["a"]["objective"] == 2 and detail["a"]["reference"] == 2
        finally:
            backend.close()
        assert json.loads(frozen.read_text()) == {"values": [1, 9, 2, 8], "target": 10}
    finally:
        evaluation.close(None)


@pytest.mark.parametrize("changes", [
    {"splits": {"dev": ["a"], "validation": ["b", "a"], "test": ["d"]}},
    {"splits": {"dev": ["a"], "validation": ["b"]}},
    {"metric": {"id": "feasible_rate", "objective": "minimize", "score": "relative_gap", "infeasible_score": 1}},
    {"metric": {"id": "aep", "objective": "maximize", "score": "ratio", "infeasible_score": 1}},
    {"solver": {"argv": ["{unknown}"], "time_limit_s": 1, "output": "x"}},
    {"solver": {"argv": ["run"], "time_limit_s": 1, "output": "out/x"}},
    {"solver": {"argv": ["run"], "time_limit_s": 1, "grace_s": 1, "overrun_s": 2, "output": "x"}},
])
def test_invalid_protocol_options_fail_at_construction(tmp_path, changes):
    with pytest.raises(ValueError):
        plugin(tmp_path, **changes)


def test_missing_reference_for_hidden_instance_fails_prepare(tmp_path):
    root = source(tmp_path)
    (root / "references.json").write_text(json.dumps({"a": 2, "b": 1}))
    context = TaskContext(package=SimpleNamespace(task_spec=task()), sources={"toy": root})
    with pytest.raises(ValueError, match="reference values"):
        plugin(tmp_path).prepare(context)


@pytest.mark.parametrize("mode,objective,reference,result", [
    ("relative_gap", "minimize", 100, 0.05), ("relative_gap", "maximize", 100, 0.05),
    ("primal_gap", "minimize", 100, 5 / 105), ("ratio", "minimize", 100, 1.05),
])
def test_score_modes_orient_lower_as_better(mode, objective, reference, result):
    metric = {"score": mode, "objective": objective, "infeasible_score": 10.0}
    value = 105 if objective == "minimize" else 95
    assert instance_score({"feasible": True, "objective": value}, reference, metric) == pytest.approx(result)
    assert instance_score({"feasible": False, "objective": value}, reference, metric) == 10.0
    assert instance_score({"feasible": True, "objective": float("nan")}, reference, metric) == 10.0


@pytest.mark.parametrize("objective,penalty,value", [("minimize", 1000.0, 105), ("maximize", 0.0, 95)])
def test_an_objective_score_is_the_value_and_its_penalty_is_the_worse_side(objective, penalty, value):
    """No reference is consulted, and a feasible result never scores worse than an
    infeasible one, whichever way the problem points."""
    metric = {"score": "objective", "objective": objective, "infeasible_score": penalty}
    for reference in (100, 0, -7):
        assert instance_score({"feasible": True, "objective": value}, reference, metric) == value
    assert instance_score({"feasible": False, "objective": value}, 100, metric) == penalty
    assert instance_score({"feasible": True, "objective": float("nan")}, 100, metric) == penalty
    beyond = penalty + 1 if objective == "minimize" else penalty - 1
    assert instance_score({"feasible": True, "objective": beyond}, 100, metric) == penalty


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_split_file_checksums_and_shards_give_the_same_scores(tmp_path):
    root = source(tmp_path)
    (root / "splits.json").write_text(json.dumps({"dev": ["a"], "validation": ["b", "c"], "test": ["d", "e"]}))
    write_checksums(root)
    evaluation = plugin(tmp_path, splits="splits.json", checksums="SHA256SUMS", shards=2)
    context = TaskContext(package=SimpleNamespace(task_spec=task()), sources={"toy": root})
    fields = evaluation.prepare(context)
    assert evaluation.splits["validation"] == ["b", "c"]
    context.host = SimpleNamespace(run_dir=tmp_path / "run")
    context.private_dir = tmp_path / "run/control/task"
    context.private_dir.mkdir(parents=True)
    evaluation.freeze(context)
    registry = default_evaluation_registry()
    evaluation.bind(context, registry, tmp_path / "workspace")
    target = {**fields, "modality": "program", "feedback": "aggregate"}
    first = solver(tmp_path, "first", FIRST)
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        configured = {**target, "execution_context": {"candidate_sha256": evaluation.candidate_digest(first)}}
        handle = backend.evaluate(first, configured, run_dir=tmp_path / "eval/sharded")
        assert backend.wait(handle, timeout_s=60).state == "completed"
        assert dict(backend.receipt(handle).metrics) == {"mean_gap": pytest.approx(0.5), "feasible_rate": 1.0}
        assert sorted(p.name for p in (tmp_path / "eval/sharded/solver_logs").glob("*.stdout")) == ["b.stdout", "c.stdout"]
    finally:
        backend.close()
        evaluation.close(None)


def test_changed_instance_breaks_the_checksum_pin(tmp_path):
    root = source(tmp_path)
    (root / "splits.json").write_text(json.dumps({"dev": ["a"], "validation": ["b", "c"], "test": ["d", "e"]}))
    write_checksums(root)
    (root / "instances/d/items.json").write_text(json.dumps({"values": [1], "target": 1}))
    context = TaskContext(package=SimpleNamespace(task_spec=task()), sources={"toy": root})
    with pytest.raises(ValueError, match="checksum"):
        plugin(tmp_path, splits="splits.json", checksums="SHA256SUMS").prepare(context)


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_reference_values_run_a_trusted_solver_with_the_configured_commands(tmp_path):
    root = source(tmp_path)
    options = {"solver": {"argv": ["sh", "{solver}/run.sh", "{instance}", "{output}"], "time_limit_s": 20,
                          "output": "picked.json"},
               "checker": {"argv": ["python3", "{checker}/check.py", "{instance}", "{output}"], "timeout_s": 20}}
    values, failed = reference_values(options, source=root, solver=solver(tmp_path, "greedy", GREEDY),
                                      work=tmp_path / "refs", jobs=2)
    assert values == OPTIMAL and failed == {}


#: A checker that reports a load vector, and one field a source must not pin.
VECTOR_CHECKER = CHECKER.replace(
    'print(json.dumps({"feasible": ok, "objective": len(picked) if ok else None}))',
    'print(json.dumps({"feasible": ok, "objective": len(picked) if ok else None,\n'
    '    "saturations_rle": [[float(len(picked)), 2]], "saturations_decimal_places": 6,\n'
    '    "total_segments": 99}))')


def _reference_options(checker_name):
    return {"solver": {"argv": ["sh", "{solver}/run.sh", "{instance}", "{output}"], "time_limit_s": 20,
                       "output": "picked.json"},
            "checker": {"argv": ["python3", "{checker}/" + checker_name, "{instance}", "{output}"],
                        "timeout_s": 20}}


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_reference_values_keeps_the_bare_number_by_default(tmp_path):
    """Every frozen source but the official one carries plain numbers. Adding a
    key nothing there reads would change their checksums, and so the evaluator
    fingerprint of tasks that have already been measured -- so the new shape is
    opt-in and this is the case that holds the default in place."""
    root = source(tmp_path)
    (root / "checker" / "vector.py").write_text(VECTOR_CHECKER, encoding="utf-8")
    values, failed = reference_values(_reference_options("vector.py"), source=root,
                                      solver=solver(tmp_path, "greedy", GREEDY),
                                      work=tmp_path / "refs", jobs=2)
    assert values == OPTIMAL and failed == {}


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_reference_values_can_carry_the_fields_a_pool_score_compares(tmp_path):
    """A pool score ranks whole load vectors, so the baseline needs its vector
    pinned beside its objective -- and the only program holding the vector is
    this one, at the moment it runs the checker. Asking a second program for it
    later would be a second producer of the same number.

    ``total_segments`` is in the checker's output and must *not* arrive: a
    reference is pinned into the source, so folding in fields nothing scores
    against would make the source's checksum depend on them.
    """
    root = source(tmp_path)
    (root / "checker" / "vector.py").write_text(VECTOR_CHECKER, encoding="utf-8")
    values, failed = reference_values(_reference_options("vector.py"), source=root,
                                      solver=solver(tmp_path, "greedy", GREEDY),
                                      work=tmp_path / "refs", jobs=2, detail=True)

    assert failed == {}
    assert values == {name: {"objective": float(count), "saturations_rle": [[float(count), 2]],
                             "saturations_decimal_places": 6}
                      for name, count in OPTIMAL.items()}


@pytest.mark.skipif(os.name != "posix", reason="toy solver uses a POSIX shell entrypoint")
def test_a_detailed_reference_from_a_checker_with_no_vector_is_the_number_alone(tmp_path):
    """``detail`` asks for whatever the checker reported, not for fields to be
    invented: a task whose checker has no vector still finalizes, because
    ``{"objective": x}`` is a shape the readers accept."""
    root = source(tmp_path)
    values, _failed = reference_values(_reference_options("check.py"), source=root,
                                       solver=solver(tmp_path, "greedy", GREEDY),
                                       work=tmp_path / "refs", detail=True)
    assert values == {name: {"objective": float(count)} for name, count in OPTIMAL.items()}
    # ``source`` hands the splits to the plugin as a dict, so the file a frozen
    # source carries has to be written here before it can be finalized.
    (root / "splits.json").write_text(json.dumps({"dev": ["a"], "validation": ["b", "c"],
                                                  "test": ["d", "e"]}), encoding="utf-8")
    finalize_source(root, references=values)
    written = json.loads((root / "references.json").read_text(encoding="utf-8"))
    assert written == {name: {"objective": float(count)} for name, count in OPTIMAL.items()}


def _evaluate(tmp_path, evaluation, registry, target, program, label):
    candidate = solver(tmp_path, label, program)
    backend = evaluation_backend_from_config(target, registry=registry)
    try:
        configured = {**target, "execution_context": {"candidate_sha256": evaluation.candidate_digest(candidate)}}
        handle = backend.evaluate(candidate, configured, run_dir=tmp_path / "eval" / label)
        assert backend.wait(handle, timeout_s=60).state == "completed"
        detail = json.loads((tmp_path / "eval" / label / "private_instance_results.json").read_text())
        return dict(backend.receipt(handle).metrics), detail
    finally:
        backend.close()


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="the solver launcher reads /proc")
def test_detached_solver_processes_die_with_their_instance(tmp_path):
    # Each run leaves a detached grandchild (setsid and a double fork) that would write the answer
    # a second later and then a marker; the launcher kills it when run.sh exits, so neither appears.
    marks = tmp_path / "marks"
    marks.mkdir()
    body = "\n".join("        " + line for line in GREEDY.splitlines()[1:])
    program = ("import json, os, sys, time\n"
               "name = sys.argv[1].rstrip('/').split('/')[-1]\n"
               "if os.fork() == 0:\n"
               "    os.setsid()\n"
               "    if os.fork() == 0:\n"
               "        time.sleep(1)\n" + body + "\n"
               "        time.sleep(1)\n"
               "        open(" + repr(str(marks)) + " + '/' + name, 'w').close()\n"
               "    os._exit(0)\n"
               "os.wait()\n")
    evaluation = plugin(tmp_path)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        metrics, detail = _evaluate(tmp_path, evaluation, registry, target, program, "detached")
        assert metrics == {"mean_gap": 1.0, "feasible_rate": 0.0}
        assert {detail[name]["reason"] for name in ("b", "c")} == {"no_output"}
        assert all(detail[name]["killed_processes"] >= 1 for name in ("b", "c"))
        time.sleep(3)
        assert list(marks.iterdir()) == []
    finally:
        evaluation.close(None)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="the solver launcher reads /proc")
def test_a_run_past_its_time_limit_times_out_within_the_grace(tmp_path):
    evaluation = plugin(tmp_path, solver={"argv": ["python3", "{solver}/solve.py", "{instance}", "{output}"],
                                          "time_limit_s": 1, "grace_s": 5, "overrun_s": 0.5, "output": "picked.json"})
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        metrics, detail = _evaluate(tmp_path, evaluation, registry, target, "import time\ntime.sleep(2)\n" + GREEDY, "late")
        # The answers are written, but after 2 s of a 1 s limit: both instances time out.
        assert metrics == {"mean_gap": 1.0, "feasible_rate": 0.0}
        assert detail["b"]["reason"] == "timeout" and detail["b"]["duration_s"] >= 2
    finally:
        evaluation.close(None)


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="the solver launcher reads /proc")
def test_only_the_running_instance_is_in_the_solver_unit(tmp_path):
    alone = ("import os, sys\n"
             "here = sys.argv[1].rstrip('/')\n"
             "if os.listdir(os.path.dirname(here)) != [os.path.basename(here)]:\n"
             "    open(sys.argv[2], 'w').write('[]')\n"
             "    raise SystemExit\n") + GREEDY
    evaluation = plugin(tmp_path)
    target, _, _, registry = bound(tmp_path, evaluation)
    try:
        metrics, _ = _evaluate(tmp_path, evaluation, registry, target, alone, "alone")
        assert metrics == {"mean_gap": 0.0, "feasible_rate": 1.0}
    finally:
        evaluation.close(None)
