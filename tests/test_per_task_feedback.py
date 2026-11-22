"""Per-task feedback: a declarable mode, and the lines it may not cross.

``EvalBroker`` served ``aggregate`` or ``none``. Two things followed from that
and both were real:

* an algorithm that trades off *between* instances -- the GEPA family, and
  RSIHub's ``gepa`` -- cannot be connected at all, because one scalar does not
  say which instances were lost. ``eval_levels.granularity_refusal`` already
  refused a ``per_task`` invocation level against a target that reports one
  scalar, calling it a task-package migration; nothing could perform the
  migration.
* the ``analyze`` evidence channel had nothing to carry. ``library/rollout.py``
  built its ``cases`` from ``SplitResult.per_instance``, which was empty on
  every platform-issued result, so the operator that distils "which instances
  are furthest from best-known" distilled an empty string every round.

What the mode may not become is a second disclosure channel. These tests pin
the four boundaries: a row reports the instance's **own** figure and never a
relative score; a sealed/final session projects no rows at all; an unbilled
level sees per-task only when it declares it, so it can never see more than the
billed path; and a target declaring ``aggregate`` behaves exactly as before.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.eval_broker import (
    FEEDBACK_MODES,
    PER_TASK_ROW_FIELDS,
    EvalBroker,
    EvalBrokerError,
    per_task_rows,
)
from multivac_rsi.eval_contract import load_eval_profile
from multivac_rsi.eval_levels import (
    AccessVolume,
    InvocationLevel,
    Openness,
    ProfilePurpose,
    ScoreGranularity,
    granularity_refusal,
    targets_needing_per_task,
)
from multivac_rsi.evaluation_backend import EvaluationCapabilityError

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "src/multivac_rsi/eval_profiles/stub_multi_control.json"

#: Three instances, measured in the problem's own unit. ``alpha`` beat its
#: record, ``beta`` is behind it and ``gamma`` was not solved at all -- which
#: one scalar cannot say and is the whole reason for the mode.
ROWS = {
    "alpha": {"measured_value": 120.0, "record_value": 128.0, "feasible": True,
              "seconds": 3.5, "note": "checked"},
    "beta": {"measured_value": 310.0, "record_value": 256.0, "feasible": True,
             "seconds": 12.0, "note": "checked"},
    "gamma": {"record_value": 64.0, "feasible": False, "seconds": 30.0,
              "note": "timeout"},
}

METRICS = [{"id": "mean_ratio", "direction": "minimize", "public": True},
           {"id": "feasible_rate", "direction": "maximize", "public": True}]


def target(**overrides):
    out = {"suite": "solver-suite", "modality": "program",
           "candidate_kind": "solver_program", "config_id": "stub-per-task",
           "feedback": ScoreGranularity.PER_TASK.value, "metrics": METRICS}
    out.update(overrides)
    return out


class Adapter:
    """A minimal evaluator that measures three instances in their own unit."""

    name = "stub-solver"

    def __init__(self, rows=None, *, offer_rows=True):
        self.rows = ROWS if rows is None else rows
        self.offer_rows = offer_rows
        self.policies: list[dict] = []

    def prepare(self, target, *, run_dir):
        return run_dir

    def score(self, value, target, *, run_dir):
        return EvaluationReceipt(
            adapter=self.name, evaluator_fingerprint="eval@sha256:stub",
            model_fingerprint=target["execution_context"]["candidate_sha256"],
            metrics={"mean_ratio": 1.1, "feasible_rate": 2 / 3},
            metadata={"per_task": self.rows} if self.offer_rows else {})

    def receipt(self):
        return None

    def project_feedback(self, receipt, *, policy):
        self.policies.append(dict(policy))
        out = {"metrics": {k: v for k, v in receipt.metrics.items()
                           if k in set(policy.get("metrics", ()))}}
        if policy.get("feedback") == ScoreGranularity.PER_TASK.value and self.offer_rows:
            out["per_task"] = self.rows
        return out


def broker(tmp_path, *, adapter=None, levels=(), feedback=None, profile=PROFILE,
           journal=None):
    kwargs = {} if feedback is None else {"feedback": feedback}
    candidate = tmp_path / "solver"
    candidate.mkdir(parents=True, exist_ok=True)
    (candidate / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    return EvalBroker.open(
        None if profile is None else load_eval_profile(profile),
        workroot=tmp_path, run_dir=tmp_path / "heval", journal=journal,
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path / "store")),
        evaluation_adapter=adapter if adapter is not None else Adapter(),
        evaluation_target=target(**kwargs), levels=levels)


def submit(session, **extra):
    return session.submit_attempt({"kind": "solver_program", "path": "solver",
                                   "rationale": "a staged solver",
                                   "changed_surface": "solver", **extra})


# ------------------------------------------------- the mode does what it says
def test_the_broker_mode_vocabulary_is_the_granularity_vocabulary():
    """One word, not two. ``EvaluationTarget.feedback`` is what
    ``granularity_refusal`` reads, so the name a package writes and the name the
    openness axis uses have to be the same string."""
    assert ScoreGranularity.PER_TASK.value in FEEDBACK_MODES
    assert FEEDBACK_MODES == {"aggregate", "per_task", "none"}


def test_a_target_declaring_per_task_receives_each_instances_own_number(tmp_path):
    session = broker(tmp_path)
    submit(session)
    result = session.last_result()
    assert result["aggregate"] == pytest.approx(1.1)
    assert result["n_tasks"] == 3
    rows = result["per_item"]
    assert sorted(rows) == ["alpha", "beta", "gamma"]
    # Each instance's own measured figure, in the problem's unit.
    assert rows["alpha"]["measured_value"] == 120.0
    assert rows["beta"]["measured_value"] == 310.0
    assert rows["alpha"]["record_value"] == 128.0
    # The one that was not solved reports no measured value and says why.
    assert "measured_value" not in rows["gamma"]
    assert rows["gamma"]["feasible"] is False and rows["gamma"]["note"] == "timeout"
    # And no row carries a relative score: that is the whole constraint.
    for row in rows.values():
        assert set(row) <= PER_TASK_ROW_FIELDS
        assert not {"score", "ratio", "gap", "relative_gap"} & set(row)


def test_a_target_declaring_aggregate_behaves_exactly_as_before(tmp_path):
    """The migration is per task package. A package that did not migrate gets
    the projection it got before this mode existed, field for field."""
    adapter = Adapter()
    session = broker(tmp_path, adapter=adapter, feedback="aggregate")
    submit(session)
    result = session.last_result()
    assert result["aggregate"] == pytest.approx(1.1)
    assert result["per_item"] is None and result["n_tasks"] is None
    assert result["metrics"] == {"mean_ratio": pytest.approx(1.1),
                                 "feasible_rate": pytest.approx(2 / 3)}
    assert [p["feedback"] for p in adapter.policies] == ["aggregate"]


def test_feedback_none_still_projects_neither_metrics_nor_rows(tmp_path):
    session = broker(tmp_path, feedback="none")
    submit(session)
    result = session.last_result()
    assert result["metrics"] == {} and result["per_item"] is None


def test_an_unknown_feedback_mode_is_still_refused(tmp_path):
    with pytest.raises(EvaluationCapabilityError, match="aggregate, none, per_task"):
        broker(tmp_path, feedback="per_item")


# ----------------------------------- a row is an own figure, never a relative one
def test_a_row_carrying_a_relative_score_is_refused(tmp_path):
    """The recorded defect was an Agent scored on a relative gap and shown
    nothing else; it was closed by making the measured value and the record
    reportable. A per-instance ``score`` would be that same number per
    instance, so the Broker refuses it by name rather than dropping it."""
    rows = {name: {**row} for name, row in ROWS.items()}
    rows["beta"]["score"] = 1.21
    session = broker(tmp_path, adapter=Adapter(rows))
    with pytest.raises(EvalBrokerError, match="never a relative score"):
        submit(session)


@pytest.mark.parametrize("field", ["ratio", "gap", "relative_gap", "primal_gap",
                                   "regret", "normalised_score"])
def test_every_relative_row_name_is_refused(field):
    with pytest.raises(EvalBrokerError, match="never a relative score"):
        per_task_rows({"alpha": {"measured_value": 1.0, field: 0.5}})


def test_a_row_field_nothing_reads_is_refused():
    with pytest.raises(EvalBrokerError, match="declares what nothing reads"):
        per_task_rows({"alpha": {"measured_value": 1.0, "answer": "C"}})


def test_a_solved_instance_must_report_its_own_figure():
    with pytest.raises(EvalBrokerError, match="its own figure is the point"):
        per_task_rows({"alpha": {"feasible": True, "record_value": 2.0}})


def test_a_withheld_score_asks_the_row_for_feasibility_and_not_for_the_figure():
    """The demand follows the disclosure. A target that marks its scored metric
    non-public (``feedback_detail: "validity"``) is withholding exactly the
    number a per-instance ``measured_value`` carries, so requiring one would
    require the Agent be shown it. ``aisle-pka-smoke-20261117e`` is the run that
    found this: every feasible row of a completed reference was refused for
    omitting the figure its own target declares private."""
    rows = per_task_rows({"alpha": {"feasible": True, "seconds": 1.5, "note": "checked"}},
                         measured_values_disclosed=False)
    assert rows == {"alpha": {"feasible": True, "seconds": 1.5, "note": "checked"}}


def test_a_withheld_score_may_not_reappear_as_a_per_instance_figure():
    """And the other direction, so the relaxation is not a disclosure hole."""
    with pytest.raises(EvalBrokerError, match="may not carry measured_value"):
        per_task_rows({"alpha": {"feasible": True, "measured_value": 3.8}},
                      measured_values_disclosed=False)


@pytest.mark.parametrize("metrics,baseline,expected", [
    (METRICS, {"metric": "mean_ratio"}, True),
    ([{**METRICS[0], "public": False}, METRICS[1]], {"metric": "mean_ratio"}, False),
    # No baseline names the score: the first declared metric is the scored one.
    ([{**METRICS[0], "public": False}, METRICS[1]], None, False),
    # A baseline naming the public rate, not the score, discloses figures.
    ([{**METRICS[0], "public": False}, METRICS[1]], {"metric": "feasible_rate"}, True),
    ([], None, True),
])
def test_the_broker_reads_disclosure_off_the_target_it_was_given(metrics, baseline, expected):
    """One declaration, read in one place: ``baseline.metric`` names the scored
    metric and ``metrics`` says whether it is public."""
    broker = EvalBroker.__new__(EvalBroker)
    broker.evaluation_target = {"metrics": metrics,
                                **({} if baseline is None else {"baseline": baseline})}
    assert broker._measured_values_disclosed() is expected


@pytest.mark.parametrize("raw", [
    {}, [], None, {"alpha": 1.0}, {"../escape": {"measured_value": 1.0}},
    {"alpha": {"measured_value": float("inf")}}, {"alpha": {"feasible": "yes"}},
    {"alpha": {"note": "x" * 200}}, {"alpha": {}}])
def test_a_malformed_row_map_is_refused(raw):
    with pytest.raises(EvalBrokerError):
        per_task_rows(raw)


def test_a_per_task_target_whose_evaluator_offers_no_rows_is_refused(tmp_path):
    """An empty channel is how the previous state of this was mistaken for
    working, so a declared mode with no rows is a refusal and not an empty map."""
    session = broker(tmp_path, adapter=Adapter(offer_rows=False))
    with pytest.raises(EvalBrokerError, match="projected no per-instance rows"):
        submit(session)


# --------------------------------------------------- the sealed set stays sealed
def test_a_final_sealed_session_refuses_per_task_feedback(tmp_path):
    """Per-task feedback discloses one figure per instance of the set it is
    bound to. On a sealed set that is the seal's own contents, and "opened once,
    at the end" is the one thing it may not be."""
    root = tmp_path / "formal_evaluation"
    with pytest.raises(EvaluationCapabilityError, match="per-task feedback on a sealed set"):
        EvalBroker.open_final(target(), receipt_root=root,
                              evaluation_adapter=Adapter())
    # The same session on an aggregate target opens, so the refusal is about
    # the mode and not about final sessions.
    session = EvalBroker.open_final(target(feedback="aggregate"), receipt_root=root,
                                    evaluation_adapter=Adapter())
    assert session.final_protocol is True


def test_a_sealed_eval_profile_refuses_per_task_feedback(tmp_path):
    """The profile-shaped half of the same rule: a session bound to a profile
    that declares itself sealed projects no per-instance rows either."""
    raw = json.loads(PROFILE.read_text(encoding="utf-8"))
    raw["purpose"] = ProfilePurpose.SEALED.value
    sealed = tmp_path / "sealed_profile.json"
    sealed.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(EvaluationCapabilityError, match="is sealed; per-task feedback"):
        broker(tmp_path, profile=sealed)


def test_a_sealed_session_performs_no_unbilled_level_either(tmp_path):
    """The rule this one is the twin of, asserted here so the pair reads
    together: a sealed session is not probed, and it is not read per instance.
    ``open_final`` always passes ``levels=()``, so this is the dataclass's own
    refusal reached by constructing one directly."""
    with pytest.raises(ValueError, match="probing a sealed set voids the seal"):
        EvalBroker(profile=None, workroot=tmp_path / "w", evaluation_adapter=Adapter(),
                   evaluation_target=target(feedback="aggregate"),
                   levels=(probe_level(),), final_protocol=True)


# ------------------------------- unbilled sees less than billed, never more
def probe_level(granularity=ScoreGranularity.PER_TASK):
    return InvocationLevel(
        name="probe",
        openness=Openness(purpose=ProfilePurpose.TRAIN, granularity=granularity),
        access=AccessVolume(billed=False, max_candidates=4),
        receipt_root="probe_evaluation")


def test_an_unbilled_level_gets_rows_only_when_it_declares_per_task(tmp_path):
    session = broker(tmp_path, levels=(probe_level(),))
    answer = session.submit_attempt({"kind": "solver_program", "path": "solver",
                                     "level": "probe", "rationale": "probe",
                                     "changed_surface": "solver"})
    row, = answer["candidates"]
    assert sorted(row["per_task"]) == ["alpha", "beta", "gamma"]
    assert row["per_task"]["beta"]["measured_value"] == 310.0
    # Unbilled, and outside every official receipt tree, as before.
    assert answer["billed"] is False and session.iteration_status()["completed_attempts"] == 0


def test_an_unbilled_level_declaring_aggregate_sees_no_rows(tmp_path):
    """A level's ``openness`` can take disclosure away; it never adds any. So a
    probe that asked for aggregate gets aggregate even though the target would
    have served rows -- the narrowing direction is the safe one."""
    session = broker(tmp_path, levels=(probe_level(ScoreGranularity.AGGREGATE),))
    answer = session.submit_attempt({"kind": "solver_program", "path": "solver",
                                     "level": "probe", "rationale": "probe",
                                     "changed_surface": "solver"})
    row, = answer["candidates"]
    assert "per_task" not in row
    assert row["metrics"]["mean_ratio"] == pytest.approx(1.1)


def test_the_billed_path_is_never_narrower_than_an_unbilled_one(tmp_path):
    """The invariant that decides where the level flag is read. If the billed
    gate needed a per-task *level* it could not have one -- a second billed
    level is refused -- so per-task feedback would have been reachable only
    unbilled, which is information the billed path would have charged for."""
    session = broker(tmp_path, levels=(probe_level(),))
    probe = session.submit_attempt({"kind": "solver_program", "path": "solver",
                                    "level": "probe", "rationale": "probe",
                                    "changed_surface": "solver"})
    submit(session)
    billed = session.last_result()
    unbilled, = probe["candidates"]
    assert set(billed["per_item"]) == set(unbilled["per_task"])


def test_a_per_task_level_against_an_aggregate_target_is_still_refused(tmp_path):
    """``granularity_refusal``'s rule, now reachable from both sides: the level
    promising rows and the target declaring none is a fabricated breakdown."""
    session = broker(tmp_path, feedback="aggregate", levels=(probe_level(),))
    with pytest.raises(EvalBrokerError, match="task-package migration"):
        session.submit_attempt({"kind": "solver_program", "path": "solver",
                                "level": "probe", "rationale": "probe",
                                "changed_surface": "solver"})


# -------------------------------------------------------- the other invariants
def test_per_task_rows_stay_out_of_the_trajectory_journal(tmp_path):
    """``monitor._DROP_KEYS`` already drops ``per_item``, and ``_score_snapshot``
    says per-item maps stay out of the journal. Filling the slot the projection
    always declared is what keeps that true without a new rule."""
    from multivac_rsi.monitor import TrajectoryJournal
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl", render_md=False)
    session = broker(tmp_path, journal=journal)
    submit(session)
    result = session.last_result()
    assert result["per_item"]["alpha"]["measured_value"] == 120.0
    text = journal.path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert any(row["event"] == "last_result" for row in rows)
    # The aggregate is in the journal; the per-instance figures are not.
    assert "per_item" not in text and "measured_value" not in text
    assert "120.0" not in text and "alpha" not in text


def test_one_session_still_binds_one_target_and_only_gate_bills(tmp_path):
    """The two invariants per-task feedback is most likely to be mistaken for a
    way around: it adds no second target and no second billed level."""
    session = broker(tmp_path, levels=(probe_level(),))
    assert session.evaluation_target["feedback"] == "per_task"
    assert sorted(session.performed_levels()) == ["gate", "probe"]
    with pytest.raises(ValueError, match="must be unbilled"):
        broker(tmp_path / "second", levels=(InvocationLevel(
            name="second-gate", openness=Openness(purpose=ProfilePurpose.GATE,
                                                  granularity=ScoreGranularity.PER_TASK),
            access=AccessVolume(billed=True)),))


def test_the_gate_still_refuses_a_duplicate_payload_under_per_task(tmp_path):
    session = broker(tmp_path)
    submit(session)
    session.last_result()
    with pytest.raises(EvalBrokerError, match="anti-cheat"):
        submit(session)


def test_a_backend_that_does_not_declare_per_task_is_refused(tmp_path):
    """The capability handshake already had the field. A backend whose
    ``feedback_modes`` omit the mode cannot be bound to a target that declares
    it, so nothing fabricates rows on the backend path."""
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
    adapter = Adapter()
    aggregate_only = ThreadedEvaluationBackend(
        lambda t: adapter,
        EvaluationCapabilities(name="stub-solver", modalities=frozenset({"program"}),
                               candidate_kinds=frozenset({"solver_program"})))
    with pytest.raises(EvaluationCapabilityError, match="unsupported feedback=per_task"):
        EvalBroker.open(None, workroot=tmp_path, run_dir=tmp_path / "heval",
                        evaluation_backend=aggregate_only, evaluation_target=target())


# ------------------------------------------- what the published packages declare
PER_TASK_PACKAGES = ("epfl_lut6_synthesis", "iea37_wind_layout", "miplib2017_primal",
                     "roadef2020_rte_maintenance", "roadef2026_segment_routing")


def test_the_migrated_task_packages_declare_the_mode():
    """The five solver-checker packages whose scored split holds more than one
    instance and whose aggregate is a gap, a ratio or a mean of them."""
    for name in PER_TASK_PACKAGES:
        from multivac_rsi.eval_config import load_evaluation_config
        config = load_evaluation_config(
            ROOT / "examples/task_packages" / name / "evaluation.json")
        assert config.primary.feedback == "per_task", name
        assert targets_needing_per_task(config.targets) == ()
        assert granularity_refusal(probe_level(), config.primary) is None


def test_a_single_instance_package_is_not_migrated():
    """The ten fewshots packages score one instance with ``score: objective``,
    where the aggregate already *is* the measurement and ``extra_metrics``
    already reports ``measured_value`` / ``record_value``. Per-task rows there
    would be the same two numbers under a second name."""
    from multivac_rsi.eval_config import load_evaluation_config
    config = load_evaluation_config(
        ROOT / "examples/task_packages/fewshots_p006_labs_100/evaluation.json")
    assert config.primary.feedback == "aggregate"
    assert targets_needing_per_task(config.targets) == (config.primary.id,)


def test_an_evaluation_group_refuses_to_compose_per_task():
    """A group namespaces its members' metrics; per-instance rows have no such
    namespace, so composing them would report one member's instances as the
    group's. Refused rather than silently downgraded, which is what the old
    ``'aggregate' if any public`` line did."""
    from multivac_rsi.eval_config import UnifiedEvaluationConfig, MetricGoal, EvaluationTarget
    def member(name, feedback):
        return EvaluationTarget(id=name, modality="program", adapter="solver_checker",
                                suite=name, split="validation", feedback=feedback,
                                candidate_kind="solver_program",
                                metrics=(MetricGoal(id="mean_gap", direction="minimize"),),
                                stop={"mode": "attempts", "max_attempts": 3})
    config = UnifiedEvaluationConfig(
        config_id="group", benchmark="two suites",
        targets=(member("a", "per_task"), member("b", "aggregate")),
        composition={"adapter": "evaluation_group"})
    with pytest.raises(ValueError, match="does not compose per-task feedback"):
        config.execution_target()


def test_a_target_declaring_an_unknown_mode_is_refused_at_load():
    from multivac_rsi.eval_config import EvaluationTarget, MetricGoal
    with pytest.raises(ValueError, match="feedback must be one of"):
        EvaluationTarget(id="t", modality="program", adapter="solver_checker",
                         suite="s", feedback="per_item",
                         metrics=(MetricGoal(id="m"),))


def test_the_run_config_override_can_declare_the_mode_too(tmp_path):
    """``overrides.evaluation.feedback`` is where a run config asks for a
    freedom the package did not declare, so it reads the same vocabulary."""
    from multivac_rsi.task_setups.configured import _check_access
    _check_access({"evaluation": {"feedback": "per_task"}})
    with pytest.raises(ValueError, match="must be one of"):
        _check_access({"evaluation": {"feedback": "per_item"}})
