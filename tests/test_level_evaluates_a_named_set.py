"""A level may be scored on a set this session does not evaluate.

An ``EvalBroker`` session is bound to one evaluation target: it is frozen in
``__post_init__`` and the backend is negotiated once against it. So the probe
set being a *different* set from the gate set cannot be a second target on one
session -- ``_bind_levels`` says as much, refusing a probe whose training
profile is not the one the session evaluates, because "routing a call at a
second profile is not built".

This is that routing, built the way the seal already was: a second session on
that set, and a level that names it. These tests ask the question that matters
-- when the Agent calls the probe level, *which session's evaluator ran, on
which target, and where did the receipt land* -- rather than whether a field
was copied.

The sibling is a scoring engine, not an entry point: the Agent still arrives at
the gate session, which still refuses a level it does not perform. The sibling
is never asked whether it performs the level, and
``test_the_sibling_is_not_a_second_door_into_the_run`` is the check on that.
"""
from __future__ import annotations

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
    load_invocation_level,
)

METRIC = "mean_lut_ratio"
DEV = "epfl6-dev"


def probe_level(*, evaluates: str = "") -> InvocationLevel:
    return InvocationLevel(
        name="probe",
        openness=Openness(purpose=ProfilePurpose.TRAIN,
                          granularity=ScoreGranularity.AGGREGATE),
        access=AccessVolume(billed=False, max_candidates=4),
        receipt_root="probe_evaluation",
        evaluates=evaluates)


class Adapter:
    """A scorer that records the target it was handed and where it wrote."""

    name = "solver-checker"

    def __init__(self, tag):
        self.tag = tag
        self.calls: list[tuple[Path, str, Path]] = []

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return Path(run_dir) / "prepared.json"

    def score(self, value, target, *, run_dir):
        from multivac_rsi.adapters import EvaluationReceipt
        self.calls.append((Path(value), str(target.get("split")), Path(run_dir)))
        return EvaluationReceipt(
            adapter=self.name, evaluator_fingerprint="eval@sha256:" + self.tag,
            model_fingerprint=target["execution_context"]["candidate_sha256"],
            metrics={METRIC: 1.0 - 0.1 * len(self.calls)})

    def receipt(self):
        return None

    def project_feedback(self, receipt, *, policy):
        return {"metrics": dict(receipt.metrics)}


def open_session(tmp_path, *, split, where, levels=(), level_sessions=None,
                 workroot=None, **kw):
    work = workroot if workroot is not None else tmp_path / "work"
    for name in ("solver", "solver_b"):
        (work / name).mkdir(parents=True, exist_ok=True)
        (work / name / "run.sh").write_text("echo " + name + "\n", encoding="utf-8")
    adapter = Adapter(split)
    broker = EvalBroker.open(
        None, workroot=work, run_dir=tmp_path / where,
        evaluation_adapter=adapter,
        evaluation_target={"config_id": "epfl6", "suite": "epfl", "split": split,
                           "candidate_kind": "solver_program", "feedback": "aggregate",
                           "metrics": [{"id": METRIC, "direction": "minimize"}]},
        levels=levels, level_sessions=level_sessions, **kw)
    return broker, adapter, work


def gate_and_dev(tmp_path, *, evaluates=DEV):
    """A gate session on validation, holding a dev session for the probe."""
    dev, dev_adapter, work = open_session(tmp_path, split="dev", where="run/dev")
    gate, gate_adapter, _ = open_session(
        tmp_path, split="validation", where="run/heval", workroot=work,
        levels=(probe_level(evaluates=evaluates),), level_sessions={DEV: dev})
    return gate, gate_adapter, dev, dev_adapter


PROBE = {"kind": "solver_program", "path": "solver", "rationale": "probe it",
         "changed_surface": "solver", "level": "probe"}


# ------------------------------------------------------------ the routing runs

def test_a_level_scored_on_a_named_set_is_measured_by_that_sets_session(tmp_path):
    """The whole point: the probe is measured on dev, the gate stays on validation."""
    gate, gate_adapter, dev, dev_adapter = gate_and_dev(tmp_path)
    answer = gate.submit_attempt(PROBE)

    assert answer["accepted"] is True and answer["billed"] is False
    # The dev session's evaluator ran, on the dev target.
    assert [split for _path, split, _dir in dev_adapter.calls] == ["dev"]
    # The gate session's evaluator did not run at all.
    assert gate_adapter.calls == []
    # Nothing was billed: being billed here is being in _history.
    assert gate._history == [] and dev._history == []


def test_the_receipt_lands_where_it_was_measured_and_the_call_where_it_was_made(tmp_path):
    """Two different trees, because they record two different facts.

    The *receipt* is the measurement, so it belongs to the session that holds
    the set it was measured on. The *call* is the Agent having spent an
    unbilled call at this level, so it belongs to the session the Agent called
    -- and that is not bookkeeping pedantry: ``_calls_made`` reads the log
    under ``self._run_root()`` to enforce ``max_calls`` across a resume, so a
    log written into the sibling's tree would silently reset the gate
    session's allowance every time it reopened.
    """
    gate, _gate_adapter, _dev, dev_adapter = gate_and_dev(tmp_path)
    gate.submit_attempt(PROBE)

    (_path, _split, run_dir), = dev_adapter.calls
    assert (tmp_path / "run/dev/probe_evaluation") in run_dir.parents
    assert not (tmp_path / "run/dev/probe_evaluation/calls.jsonl").exists()

    log = tmp_path / "run/heval/probe_evaluation/calls.jsonl"
    assert log.exists() and gate._calls_made(probe_level(evaluates=DEV)) == 1
    assert not (tmp_path / "run/heval/probe_evaluation/evaluation_runs").exists()


def test_a_level_naming_no_set_is_measured_by_this_session(tmp_path):
    """The behaviour of every level before this field existed, unchanged."""
    gate, gate_adapter, _ = open_session(
        tmp_path, split="validation", where="run/heval", levels=(probe_level(),))
    gate.submit_attempt(PROBE)

    assert [split for _path, split, _dir in gate_adapter.calls] == ["validation"]
    assert gate._session_for(probe_level()) is gate


def test_the_sibling_is_not_a_second_door_into_the_run(tmp_path):
    """The gate session still decides which levels exist; the sibling scores."""
    gate, _gate_adapter, dev, dev_adapter = gate_and_dev(tmp_path)
    # The sibling was never told it performs the probe level...
    assert dev.levels == ()
    # ...so asking *it* is refused, exactly as asking any session for a level
    # it does not perform is refused.
    with pytest.raises(EvalBrokerError, match="this broker does not do"):
        dev.submit_attempt(PROBE)
    assert dev_adapter.calls == []


# --------------------------------------------------- the naming has to be real

def test_a_level_naming_a_set_with_no_session_is_refused_at_open(tmp_path):
    """Otherwise the level reads "scored on dev" and the call lands on validation."""
    with pytest.raises(ValueError, match="no session was opened on that set"):
        open_session(tmp_path, split="validation", where="run/heval",
                     levels=(probe_level(evaluates=DEV),))


def test_a_level_naming_a_set_no_session_was_opened_for_is_refused(tmp_path):
    """A mapping that answers for a different set does not answer for this one."""
    dev, _adapter, work = open_session(tmp_path, split="dev", where="run/dev")
    with pytest.raises(ValueError, match="no session was opened on that set"):
        open_session(tmp_path, split="validation", where="run/heval", workroot=work,
                     levels=(probe_level(evaluates="epfl6-test"),),
                     level_sessions={DEV: dev})


def test_a_billed_level_may_not_name_a_second_set():
    """A billed score is the set its own session evaluates, by definition."""
    with pytest.raises(EvalLevelError, match="for unbilled levels only"):
        InvocationLevel(name="gate", openness=Openness(purpose=ProfilePurpose.GATE),
                        access=AccessVolume(billed=True), receipt_root="heval",
                        evaluates=DEV)


def test_a_session_is_not_its_own_sibling(tmp_path):
    gate, _adapter, _work = open_session(tmp_path, split="validation", where="run/heval")
    with pytest.raises(ValueError, match="not its own sibling"):
        gate.level_sessions = {DEV: gate}
        gate._validated_level_sessions({DEV: gate})


def test_a_sibling_holds_no_siblings_of_its_own(tmp_path):
    """One hop, so the session a level reaches is the one measuring it."""
    inner, _a, work = open_session(tmp_path, split="test", where="run/test")
    middle, _b, _w = open_session(tmp_path, split="dev", where="run/dev", workroot=work,
                                  level_sessions={"epfl6-test": inner})
    with pytest.raises(ValueError, match="one hop only"):
        open_session(tmp_path, split="validation", where="run/heval", workroot=work,
                     levels=(probe_level(evaluates=DEV),),
                     level_sessions={DEV: middle})


def test_a_final_session_holds_no_sibling_session(tmp_path):
    """It performs its billed measurement and nothing else."""
    dev, _adapter, work = open_session(tmp_path, split="dev", where="run/dev")
    with pytest.raises(ValueError, match="holds no sibling session"):
        open_session(tmp_path, split="test", where="run/formal_evaluation", workroot=work,
                     level_sessions={DEV: dev}, final_protocol=True)


# ------------------------------------------------------------- on the record

def test_the_named_set_is_on_the_record_only_when_named():
    """Receipts already written recorded no such key; a default would rewrite them."""
    assert "evaluates" not in probe_level().to_dict()
    assert probe_level(evaluates=DEV).to_dict()["evaluates"] == DEV


def test_the_loader_reads_the_name_and_still_refuses_an_unknown_key():
    raw = {"name": "probe", "receipt_root": "probe_evaluation", "evaluates": DEV,
           "openness": {"purpose": "train"}, "access": {"billed": False}}
    assert load_invocation_level(raw).evaluates == DEV
    with pytest.raises(EvalLevelError, match="declares what nothing reads"):
        load_invocation_level({**raw, "evaluated_on": DEV})


# ------------------------------------------- what _bind_levels now accepts

def package(*profiles):
    """A package whose host declares these eval profiles, in this order."""
    from types import SimpleNamespace
    return SimpleNamespace(host=SimpleNamespace(eval_profiles=tuple(
        SimpleNamespace(profile_id=pid, purpose=purpose) for pid, purpose in profiles)))


def test_a_named_training_profile_binds_even_when_it_is_not_the_sessions_own():
    """The case the old refusal called "not built": now it is the built one.

    The gate set is the profile this session evaluates and the training set is
    a second profile, so before this a package shaped like epfl6's could bind
    no unbilled level at all.
    """
    pkg = package(("epfl6-validation", "gate"), (DEV, "train"))
    bound = EvalBroker._bind_levels(pkg, (probe_level(evaluates=DEV),))
    assert [level.evaluates for level in bound] == [DEV]


def test_a_level_that_names_nothing_is_still_refused_in_the_same_case():
    """Unchanged: silently probing the gate set is the openness change."""
    pkg = package(("epfl6-validation", "gate"), (DEV, "train"))
    with pytest.raises(ValueError, match="does not say it is scored elsewhere"):
        EvalBroker._bind_levels(pkg, (probe_level(),))


def test_a_level_may_not_name_a_set_the_package_does_not_declare():
    pkg = package((DEV, "train"))
    with pytest.raises(ValueError, match="does not declare"):
        EvalBroker._bind_levels(pkg, (probe_level(evaluates="epfl6-held-out"),))


@pytest.mark.parametrize("purpose", ["gate", "sealed"])
def test_a_level_may_not_name_the_gate_or_the_sealed_set(purpose):
    """Probing the gate set is an openness change; probing a sealed one voids it."""
    pkg = package((DEV, "train"), ("other", purpose))
    with pytest.raises(ValueError, match="only open the training set"):
        EvalBroker._bind_levels(pkg, (probe_level(evaluates="other"),))


def test_a_package_with_no_profiles_is_still_left_alone():
    """The decision recorded in test_unbilled_level.py: one set, no question.

    Kept here as well because this file is where someone adding a rule about
    named sets will look, and the rule they must not add is this one's inverse.
    """
    from types import SimpleNamespace
    bare = SimpleNamespace(host=SimpleNamespace(eval_profiles=()))
    assert EvalBroker._bind_levels(bare, (probe_level(),))[0].name == "probe"
