"""An unbilled invocation level runs, and is billed by nothing.

Being billed in ``EvalBroker`` *is* being in ``_history``: there is one append,
in ``_complete_record``, and ``completed_attempts`` / ``_stop_holds_research_open``
read its length. So these tests ask the question that matters -- did the probe
execute, and did anything count it -- rather than whether a flag was set.

Three restore invariants pin where an evaluation may live: a saved reference
handle must be under ``<broker root>/evaluation_runs``, a saved candidate
handle must equal ``<broker root>/evaluation_runs/<aid>`` exactly, and *every*
directory under ``evaluation_runs`` must correspond to a saved attempt
identity. An unbilled call has no saved identity, so it writes under its own
receipt root -- and ``test_a_resume_after_an_unbilled_call_still_restores``
is the check that none of the three had to be weakened to allow it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.eval_levels import (
    AccessVolume,
    EvalLevelError,
    InvocationLevel,
    Openness,
    ProfilePurpose,
    ScoreGranularity,
)

METRIC = "mean_lut_ratio"


def probe_level(**access) -> InvocationLevel:
    """The epfl6 shape: an unbilled level whose target reports one scalar."""
    return InvocationLevel(
        name="probe",
        openness=Openness(purpose=ProfilePurpose.TRAIN,
                          granularity=ScoreGranularity.AGGREGATE),
        access=AccessVolume(**{"billed": False, "max_candidates": 4, **access}),
        receipt_root="probe_evaluation")


class Adapter:
    """A scorer that records which paths it was handed and where it wrote."""

    name = "solver-checker"

    def __init__(self):
        self.scored: list[tuple[Path, Path]] = []

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return Path(run_dir) / "prepared.json"

    def score(self, value, target, *, run_dir):
        from multivac_rsi.adapters import EvaluationReceipt
        self.scored.append((Path(value), Path(run_dir)))
        return EvaluationReceipt(
            adapter=self.name, evaluator_fingerprint="eval@sha256:test",
            model_fingerprint=target["execution_context"]["candidate_sha256"],
            metrics={METRIC: 1.0 - 0.1 * len(self.scored)})

    def receipt(self):
        return None

    def project_feedback(self, receipt, *, policy):
        return {"metrics": dict(receipt.metrics)}


def session(tmp_path, *, levels=(), resume=False, candidates=("solver", "solver_b")):
    workroot = tmp_path / "work"
    for name in candidates:
        (workroot / name).mkdir(parents=True, exist_ok=True)
        (workroot / name / "run.sh").write_text(f"echo {name}\n", encoding="utf-8")
    adapter = Adapter()
    broker = EvalBroker.open(
        None, workroot=workroot, run_dir=tmp_path / "run/heval",
        evaluation_adapter=adapter,
        evaluation_target={"config_id": "epfl6", "suite": "epfl", "split": "validation",
                           "candidate_kind": "solver_program", "feedback": "aggregate",
                           "metrics": [{"id": METRIC, "direction": "minimize"}]},
        levels=levels, resume=resume)
    return broker, adapter, workroot


def heval(tmp_path) -> Path:
    return tmp_path / "run/heval"


# ------------------------------------------------------- it has to be declared

def test_an_unbilled_level_is_refused_until_this_session_performs_it(tmp_path):
    """Unchanged from before: naming a level nobody performs is not ignored."""
    broker, adapter, _ = session(tmp_path)
    with pytest.raises(EvalBrokerError, match="this broker does not do"):
        broker.submit_attempt({"kind": "solver_program", "path": "solver",
                               "rationale": "probe it", "changed_surface": "solver",
                               "level": "probe"})
    assert broker._history == [] and adapter.scored == []


def test_a_second_billed_level_is_refused_because_nothing_would_bill_it(tmp_path):
    billed = InvocationLevel(name="second", openness=Openness(purpose=ProfilePurpose.GATE),
                             receipt_root="heval")
    with pytest.raises(ValueError, match="must be unbilled"):
        session(tmp_path, levels=(billed,))
    with pytest.raises(ValueError, match="already performs"):
        session(tmp_path, levels=(InvocationLevel(
            name="gate", openness=Openness(purpose=ProfilePurpose.TRAIN),
            access=AccessVolume(billed=False), receipt_root="probe_evaluation"),))


def test_an_unbilled_level_cannot_be_declared_into_the_official_tree():
    """The level model already refuses this; nothing downstream has to."""
    with pytest.raises(EvalLevelError, match="official receipt path"):
        InvocationLevel(name="probe", openness=Openness(purpose=ProfilePurpose.TRAIN),
                        access=AccessVolume(billed=False), receipt_root="heval")


# ------------------------------------------------------------- it has to run

def test_an_unbilled_call_is_scored_and_billed_by_nothing(tmp_path):
    broker, adapter, _ = session(tmp_path, levels=(probe_level(),))
    answer = broker.submit_attempt({
        "kind": "solver_program", "level": "probe",
        "candidates": ["solver", "solver_b"],
        "rationale": "two cut-enumeration limits, before spending an attempt",
        "changed_surface": "solver"})

    # It ran: both candidates were handed to the evaluator.
    assert [path.name for path, _ in adapter.scored] == ["solver", "solver_b"]
    assert answer["billed"] is False and answer["level"] == "probe"
    assert [row["path"] for row in answer["candidates"]] == ["solver", "solver_b"]
    assert all(row["metrics"][METRIC] > 0 for row in answer["candidates"])

    # Nothing billed it. This is the whole claim.
    assert broker._history == []
    status = broker.iteration_status()
    assert status["completed_attempts"] == 0
    assert (status["billed_calls"], status["unbilled_calls"]) == (0, 1)

    # And it wrote outside every official tree.
    assert not (heval(tmp_path) / "evaluation_runs").exists()
    receipts = heval(tmp_path) / "probe_evaluation/evaluation_runs"
    assert sorted(p.name for p in receipts.glob("*/*")) == ["0", "1"]
    for _, run_dir in adapter.scored:
        assert run_dir.is_relative_to(receipts)


def test_a_billed_attempt_beside_an_unbilled_call_is_counted_once(tmp_path):
    broker, adapter, _ = session(tmp_path, levels=(probe_level(),))
    broker.submit_attempt({"kind": "solver_program", "level": "probe", "path": None,
                           "candidates": ["solver"], "rationale": "look first",
                           "changed_surface": "solver"})
    broker.submit_attempt({"kind": "solver_program", "path": "solver",
                           "rationale": "map through a smaller cut",
                           "changed_surface": "solver"})
    status = broker.iteration_status()
    assert status["completed_attempts"] == 1
    assert (status["billed_calls"], status["unbilled_calls"]) == (1, 1)
    assert len(broker._history) == 1
    assert [p.name for p in (heval(tmp_path) / "evaluation_runs").iterdir()] == [
        broker._history[0].attempt_id]


def test_a_resume_after_an_unbilled_call_still_restores(tmp_path):
    """The invariant that would have broken: every directory under
    ``evaluation_runs`` must have a saved attempt identity. A separate tree
    means it does not have to be relaxed."""
    broker, _, _ = session(tmp_path, levels=(probe_level(),))
    broker.submit_attempt({"kind": "solver_program", "path": "solver",
                           "rationale": "the billed one", "changed_surface": "solver"})
    broker.submit_attempt({"kind": "solver_program", "level": "probe",
                           "candidates": ["solver_b"], "rationale": "the unbilled one",
                           "changed_surface": "solver"})
    again, _, _ = session(tmp_path, levels=(probe_level(),), resume=True)
    status = again.iteration_status()
    assert status["completed_attempts"] == 1
    assert [item.rationale for item in again._history] == ["the billed one"]
    # The unbilled count is read from the level's own log, so it survives the
    # resume that deliberately does not reattach the tree it describes.
    assert (status["billed_calls"], status["unbilled_calls"]) == (0, 1)


# ----------------------------------------------------------- the three refusals

def test_a_level_refuses_more_candidates_in_one_call_than_it_evaluates(tmp_path):
    broker, adapter, _ = session(tmp_path, levels=(probe_level(max_candidates=2),),
                                 candidates=("a", "b", "c"))
    with pytest.raises(EvalBrokerError, match="at most 2 candidate"):
        broker.submit_attempt({"kind": "solver_program", "level": "probe",
                               "candidates": ["a", "b", "c"], "rationale": "too many",
                               "changed_surface": "solver"})
    assert adapter.scored == [] and broker._history == []


def test_the_billed_level_does_not_read_a_candidates_list(tmp_path):
    """A key the gate path would ignore is refused instead of ignored."""
    broker, adapter, _ = session(tmp_path, levels=(probe_level(),))
    with pytest.raises(EvalBrokerError, match="the one candidate the submission names"):
        broker.submit_attempt({"kind": "solver_program", "candidates": ["solver"],
                               "rationale": "batch at the gate", "changed_surface": "solver"})
    assert adapter.scored == []


def test_an_unbilled_level_stops_at_its_call_budget_and_a_resume_does_not_reset_it(tmp_path):
    """Unbilled is not free, and the budget is read from the level's own log
    because a resumed session deliberately does not restore that tree."""
    level = probe_level(max_calls=2)
    broker, adapter, _ = session(tmp_path, levels=(level,))
    for index in range(2):
        broker.submit_attempt({"kind": "solver_program", "level": "probe",
                               "candidates": ["solver"], "rationale": f"call {index}",
                               "changed_surface": "solver"})
    with pytest.raises(EvalBrokerError, match="allows 2 call"):
        broker.submit_attempt({"kind": "solver_program", "level": "probe",
                               "candidates": ["solver"], "rationale": "one too many",
                               "changed_surface": "solver"})
    assert len(adapter.scored) == 2
    again, adapter_two, _ = session(tmp_path, levels=(level,), resume=True)
    with pytest.raises(EvalBrokerError, match="allows 2 call"):
        again.submit_attempt({"kind": "solver_program", "level": "probe",
                              "candidates": ["solver"], "rationale": "after a resume",
                              "changed_surface": "solver"})
    assert adapter_two.scored == []
    log = heval(tmp_path) / "probe_evaluation/calls.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [row["billed"] for row in rows] == [False, False]


def test_a_per_task_level_is_refused_against_a_target_that_reports_one_scalar(tmp_path):
    """Promising per-task scores over an aggregate target would fabricate the
    breakdown. The fix is a task-package migration, so this refuses and says so."""
    per_task = InvocationLevel(
        name="probe", openness=Openness(purpose=ProfilePurpose.TRAIN,
                                        granularity=ScoreGranularity.PER_TASK),
        access=AccessVolume(billed=False, max_candidates=8),
        receipt_root="probe_evaluation")
    broker, adapter, _ = session(tmp_path, levels=(per_task,))
    with pytest.raises(EvalBrokerError, match="task-package migration"):
        broker.submit_attempt({"kind": "solver_program", "level": "probe",
                               "candidates": ["solver"], "rationale": "per task please",
                               "changed_surface": "solver"})
    assert adapter.scored == []


# ----------------------------------------------- what an unbilled call may not be

def test_an_unbilled_call_is_not_an_attempt_and_takes_no_attempt_id(tmp_path):
    broker, _, _ = session(tmp_path, levels=(probe_level(),))
    with pytest.raises(EvalBrokerError, match="does not take an attempt_id"):
        broker.submit_attempt({"kind": "solver_program", "level": "probe",
                               "attempt_id": "att-mine", "candidates": ["solver"],
                               "rationale": "named", "changed_surface": "solver"})


def test_an_unbilled_call_is_synchronous_because_its_tree_is_not_restored(tmp_path):
    broker, _, _ = session(tmp_path, levels=(probe_level(),))
    with pytest.raises(EvalBrokerError, match="deliberately not restored"):
        broker.submit_attempt({"kind": "solver_program", "level": "probe", "async": True,
                               "candidates": ["solver"], "rationale": "later",
                               "changed_surface": "solver"})


def test_an_unbilled_level_cannot_be_bound_to_a_package_that_declares_no_training_profile(tmp_path):
    """``resolve_probe_profile``: a probe binds to the training set, and
    silently probing the gate set instead is an openness change nobody asked
    for. A package with no profiles at all has one set, and is left alone."""
    from types import SimpleNamespace

    def profile(pid, purpose=""):
        # profile_purpose / sealed_by_position read exactly these two attributes.
        return SimpleNamespace(profile_id=pid, purpose=purpose)

    package = SimpleNamespace(host=SimpleNamespace(eval_profiles=(profile("gate"),)))
    with pytest.raises(EvalLevelError, match="declares none"):
        EvalBroker._bind_levels(package, (probe_level(),))
    positional = SimpleNamespace(host=SimpleNamespace(
        eval_profiles=(profile("first"), profile("second"))))
    with pytest.raises(ValueError, match="sealed only by their position"):
        EvalBroker._bind_levels(positional, (probe_level(),))
    # Declared, and the training profile is the one this session evaluates.
    ok = SimpleNamespace(host=SimpleNamespace(eval_profiles=(profile("t", "train"),)))
    assert EvalBroker._bind_levels(ok, (probe_level(),))[0].name == "probe"
    # No profiles: the run has one set and the level is bound without a question.
    bare = SimpleNamespace(host=SimpleNamespace(eval_profiles=()))
    assert EvalBroker._bind_levels(bare, (probe_level(),))[0].name == "probe"

# ------------------------------------------------- the certified verdict

def certify_session(tmp_path, stop, *, metric_direction="minimize"):
    from multivac_rsi.iteration_stop import IterationStop
    from multivac_rsi.monitor import Monitor, TrajectoryJournal

    workroot = tmp_path / "work"
    (workroot / "solver").mkdir(parents=True)
    (workroot / "solver/run.sh").write_text("echo hi\n", encoding="utf-8")
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    adapter = Adapter()
    broker = EvalBroker.open(
        None, workroot=workroot, run_dir=tmp_path / "run/heval", evaluation_adapter=adapter,
        monitor=Monitor(journal=journal), journal=journal,
        iteration_stop=IterationStop.from_mapping(stop),
        evaluation_target={"config_id": "epfl6", "candidate_kind": "solver_program",
                           "feedback": "aggregate",
                           "metrics": [{"id": METRIC, "direction": metric_direction}]})
    return broker, journal


def verdicts(journal):
    return [json.loads(line) for line in
            Path(journal.path).read_text(encoding="utf-8").splitlines()
            if json.loads(line)["event"] == "certified_verdict"]


def test_a_score_stop_round_records_a_certified_verdict(tmp_path):
    """The comparison was already being made and produced no readable verdict."""
    broker, journal = certify_session(
        tmp_path, {"mode": "score", "threshold": 0.95, "min_attempts": 1})
    broker.submit_attempt({"kind": "solver_program", "path": "solver",
                           "rationale": "map through a smaller cut", "changed_surface": "solver"})
    verdict, = verdicts(journal)
    # The adapter returns 0.9 and the task minimizes, so 0.9 <= 0.95 is met.
    assert verdict["metric"] == METRIC and verdict["value"] == pytest.approx(0.9)
    assert verdict["threshold"] == pytest.approx(0.95) and verdict["direction"] == "minimize"
    assert verdict["met"] is True and verdict["level"] == "gate"
    assert verdict["profile_id"] == "epfl6"
    # And the stop policy still decides, on the same comparison.
    assert broker.iteration_status()["target_attempt_id"] is not None


def test_a_verdict_names_the_declared_direction_rather_than_assuming_one(tmp_path):
    broker, journal = certify_session(
        tmp_path, {"mode": "score", "threshold": 0.95, "min_attempts": 1},
        metric_direction="maximize")
    broker.submit_attempt({"kind": "solver_program", "path": "solver",
                           "rationale": "map through a smaller cut", "changed_surface": "solver"})
    verdict, = verdicts(journal)
    assert verdict["direction"] == "maximize" and verdict["met"] is False


def test_a_stop_with_no_score_threshold_has_nothing_to_certify(tmp_path):
    """Which is most runs today, epfl6 among them: it stops on attempts."""
    broker, journal = certify_session(
        tmp_path, {"mode": "attempts", "min_attempts": 1, "max_attempts": 3})
    broker.submit_attempt({"kind": "solver_program", "path": "solver",
                           "rationale": "map through a smaller cut", "changed_surface": "solver"})
    assert verdicts(journal) == []


@pytest.mark.parametrize("module_path", [
    "multivac_rsi_algo_rsihub.operations",
    "multivac_rsi_algo_flashrsi.operations",
    "multivac_rsi_algo_gepa.operations",
    "multivac_rsi.loop_operations.panel",
])
def test_a_billed_level_is_not_handed_over_as_the_free_probe(module_path):
    """_unbilled_level is not read from the name, in any of the four copies.

    Each adapted algorithm asks the session which level it may measure at for
    free. ``gate`` is the billed level the broker has always performed, but a
    run may declare a billed level under any name, and four copies of this
    function returned the first level *not called* ``gate`` -- so such a level
    would be handed over as the free probe and every measurement the algorithm
    believed was free would be billed against its candidate budget.
    """
    import importlib

    from multivac_rsi.eval_levels import BUILTIN_LEVELS, GATE_LEVEL

    operations = importlib.import_module(module_path)
    gate = BUILTIN_LEVELS[GATE_LEVEL.name]

    def level(billed: bool) -> InvocationLevel:
        return InvocationLevel(
            name="rehearsal",
            openness=Openness(purpose=ProfilePurpose.TRAIN,
                              granularity=ScoreGranularity.AGGREGATE),
            access=AccessVolume(billed=billed, max_candidates=4),
            receipt_root="rehearsal_evaluation")

    billed_elsewhere = {GATE_LEVEL.name: gate, "rehearsal": level(True)}
    assert operations._unbilled_level({"levels": billed_elsewhere}) is None
    free = {GATE_LEVEL.name: gate, "rehearsal": level(False)}
    assert operations._unbilled_level({"levels": free}) == "rehearsal"

    # A caller that supplies bare names has said nothing about billing, so the
    # name is all there is to go on and the older reading stands.
    assert operations._unbilled_level({"levels": ["gate", "probe"]}) == "probe"
    assert operations._unbilled_level({"levels": {}}) is None
    assert operations._unbilled_level({}) is None
