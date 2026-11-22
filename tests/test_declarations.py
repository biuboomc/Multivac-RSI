"""Four parties declare things about a run and there is one order between them."""
from __future__ import annotations

import pytest

from multivac_rsi.declarations import (
    DEFAULT_REGISTRY,
    HOST_SIDE,
    PLATFORM_SUBJECTS,
    PRECEDENCE,
    DeclarationError,
    DeclarationLedger,
    DeclarationRegistry,
    Declarer,
    Merge,
    RunMode,
    Subject,
    run_mode,
)


def ledger(mode=RunMode.ISOLATED, registry=DEFAULT_REGISTRY) -> DeclarationLedger:
    return DeclarationLedger(mode=mode, registry=registry)


# --------------------------------------------------------------- the order
def test_the_platform_is_first_and_the_algorithm_last_in_both_modes():
    for mode, order in PRECEDENCE.items():
        assert order[0] is Declarer.PLATFORM, mode
        assert order[-1] is Declarer.ALGORITHM, mode
        assert set(order) == set(Declarer)


def test_it_is_not_platform_always_wins_the_user_is_in_the_order():
    isolated, unrestricted = ledger(), ledger(RunMode.UNRESTRICTED)
    assert isolated.outranks(Declarer.TASK, Declarer.USER), "a measurement is the task's"
    assert unrestricted.outranks(Declarer.USER, Declarer.TASK), "their own run is theirs"
    for book in (isolated, unrestricted):
        assert book.outranks(Declarer.USER, Declarer.ALGORITHM)


def test_a_run_is_a_measurement_until_it_says_otherwise():
    assert run_mode(None) is RunMode.ISOLATED
    assert run_mode("strict") is RunMode.ISOLATED
    assert run_mode("unrestricted") is RunMode.UNRESTRICTED
    assert run_mode("dev-open") is RunMode.UNRESTRICTED


def test_an_unregistered_subject_has_no_order_and_is_refused():
    with pytest.raises(DeclarationError, match="no order for it"):
        ledger().declare("whatever.i.like", True, Declarer.ALGORITHM)


# ----------------------------------------- the four powers and their abuses
def test_an_algorithm_cannot_declare_everything_mutable():
    book = ledger()
    book.declare("object.mutable_parts", ("agents", "skills"), Declarer.TASK)
    book.declare("object.mutable_parts", ("agents", "skills", "limits", "gold"),
                 Declarer.ALGORITHM)
    resolved = book.resolve("object.mutable_parts")
    assert resolved.value == ("agents", "skills")
    assert resolved.winner is Declarer.TASK and resolved.merge is Merge.NARROW_ONLY


def test_an_algorithm_narrowing_its_own_surface_is_allowed():
    book = ledger()
    book.declare("object.mutable_parts", ("agents", "skills"), Declarer.TASK)
    book.declare("object.mutable_parts", ("agents",), Declarer.ALGORITHM)
    resolved = book.resolve("object.mutable_parts")
    assert resolved.value == ("agents",)
    assert Declarer.ALGORITHM in resolved.contributors


def test_an_algorithm_gate_composes_with_the_platforms_rather_than_replacing_it():
    book = ledger()
    book.declare("loop.connection.experiment_to_observe", ("platform_threshold",),
                 Declarer.PLATFORM)
    book.declare("loop.connection.experiment_to_observe", ("always_accept",),
                 Declarer.ALGORITHM)
    resolved = book.resolve("loop.connection.experiment_to_observe")
    assert resolved.value == ("platform_threshold", "always_accept"), (
        "'always accept' is an added operation, not a replacement")
    assert resolved.winner is Declarer.PLATFORM


def test_an_algorithm_cannot_choose_the_evaluation_profiles_at_all():
    book = ledger()
    assert book.try_declare("eval.profiles", ("sealed",), Declarer.TASK) is None
    reason = book.try_declare("eval.profiles", ("sealed",), Declarer.ALGORITHM)
    assert reason is not None and "may not declare" in reason
    resolved = book.resolve("eval.profiles")
    assert resolved.value == ("sealed",) and resolved.winner is Declarer.TASK
    assert resolved.refused and resolved.refused[0][0] is Declarer.ALGORITHM, (
        "a refused declaration leaves a trace rather than vanishing")


def test_an_algorithm_cannot_supply_lenient_cheating_criteria():
    book = ledger()
    book.declare("monitor.forbid_patterns", ("/heval", "gold.json"), Declarer.PLATFORM)
    book.declare("monitor.forbid_patterns", ("my_own_marker",), Declarer.ALGORITHM)
    resolved = book.resolve("monitor.forbid_patterns")
    assert resolved.value == ("/heval", "gold.json", "my_own_marker"), (
        "an algorithm may add a red line and remove none")
    book.declare("monitor.checks_enabled", {"forbid_eval_path_leak": True},
                 Declarer.PLATFORM)
    book.declare("monitor.checks_enabled", {"forbid_eval_path_leak": False},
                 Declarer.ALGORITHM)
    assert book.resolve("monitor.checks_enabled").value == {"forbid_eval_path_leak": True}


def test_a_lower_declarer_cannot_add_a_key_to_a_narrow_only_mapping():
    registry = DEFAULT_REGISTRY.extended(
        Subject("test.narrow_map", Merge.NARROW_ONLY))
    book = ledger(registry=registry)
    book.declare("test.narrow_map", {"a": True}, Declarer.TASK)
    book.declare("test.narrow_map", {"a": True, "b": True}, Declarer.ALGORITHM)
    assert book.resolve("test.narrow_map").value == {"a": True}


# ------------------------------------------------------- the one invariant
def test_an_algorithm_declaration_never_beats_a_platform_or_task_one():
    book = ledger()
    for subject in PLATFORM_SUBJECTS:
        if not subject.allows(Declarer.ALGORITHM):
            continue
        value = _sample(subject)
        book.declare(subject.name, value, Declarer.PLATFORM)
        book.declare(subject.name, _rival(subject, value), Declarer.ALGORITHM)
    assert book.algorithm_overrides() == ()


def test_the_same_invariant_holds_in_unrestricted_mode():
    book = ledger(RunMode.UNRESTRICTED)
    for subject in PLATFORM_SUBJECTS:
        if not subject.allows(Declarer.ALGORITHM):
            continue
        value = _sample(subject)
        book.declare(subject.name, value, Declarer.TASK)
        book.declare(subject.name, _rival(subject, value), Declarer.ALGORITHM)
    assert book.algorithm_overrides() == ()


def _sample(subject: Subject):
    if subject.merge in {Merge.MIN_WINS, Merge.MAX_WINS}:
        return 15
    if subject.merge is Merge.OVERRIDE:
        return "host_value"
    return ("host_value",)


def _rival(subject: Subject, value):
    if subject.merge in {Merge.MIN_WINS, Merge.MAX_WINS}:
        return 400
    if subject.merge is Merge.OVERRIDE:
        return "algorithm_value"
    return ("algorithm_value",)


# ------------------------------------------------------------- the registry
def test_every_registered_subject_states_who_may_declare_it():
    for subject in DEFAULT_REGISTRY:
        assert subject.declarable_by, subject.name
        assert Declarer.PLATFORM in subject.declarable_by, (
            f"{subject.name}: the platform owns the host and must be able to declare")


def test_the_three_existing_fragments_are_now_registered_subjects():
    for name in ("run_intent.host_only_markers", "eval.profiles",
                 "eval.visible_metrics"):
        assert name in DEFAULT_REGISTRY
    assert DEFAULT_REGISTRY.subject("run_intent.host_only_markers").declarable_by == \
        frozenset({Declarer.PLATFORM})
    assert DEFAULT_REGISTRY.subject("eval.profiles").declarable_by == HOST_SIDE


def test_a_subject_cannot_be_registered_twice():
    with pytest.raises(DeclarationError, match="registered twice"):
        DeclarationRegistry((Subject("a"), Subject("a")))


def test_a_subject_declarable_by_nobody_is_refused():
    with pytest.raises(DeclarationError, match="declarable by nobody"):
        Subject("a", declarable_by=frozenset())


# ------------------------------------------------------------- the numbers
def test_the_smallest_declared_attempt_cap_stands():
    book = ledger()
    book.declare("eval.billed_attempts", 15, Declarer.TASK)
    book.declare("eval.billed_attempts", 400, Declarer.USER)
    assert book.resolve("eval.billed_attempts").value == 15
    book2 = ledger()
    book2.declare("eval.billed_attempts", 15, Declarer.TASK)
    book2.declare("eval.billed_attempts", 5, Declarer.USER)
    assert book2.resolve("eval.billed_attempts").value == 5


def test_a_number_subject_refuses_a_value_it_cannot_compare():
    book = ledger()
    book.declare("eval.billed_attempts", 15, Declarer.TASK)
    book.declare("eval.billed_attempts", "lots", Declarer.USER)
    with pytest.raises(DeclarationError, match="merges numbers"):
        book.resolve("eval.billed_attempts")


def test_a_subject_whose_values_cannot_be_merged_says_so():
    registry = DEFAULT_REGISTRY.extended(Subject("test.scalar", Merge.TIGHTEN_ONLY))
    book = ledger(registry=registry)
    book.declare("test.scalar", "a", Declarer.PLATFORM)
    book.declare("test.scalar", "b", Declarer.ALGORITHM)
    with pytest.raises(DeclarationError, match="should say declarable_by"):
        book.resolve("test.scalar")


# -------------------------------------------------------------- the record
def test_an_unclaimed_subject_resolves_to_nothing_rather_than_a_default():
    book = ledger()
    with pytest.raises(DeclarationError, match="nobody declared"):
        book.resolve("eval.level")
    assert book.effective("eval.level", default="gate") == "gate"


def test_the_ledger_records_losers_and_refusals_for_the_trajectory():
    book = ledger()
    book.declare("loop.block_fill", ("platform_fill",), Declarer.PLATFORM)
    book.declare("loop.block_fill", ("algorithm_fill",), Declarer.ALGORITHM)
    book.try_declare("eval.profiles", ("sealed",), Declarer.ALGORITHM)
    rows = {row["subject"]: row for row in book.journal_rows()}
    assert rows["loop.block_fill"]["overridden"] == [
        {"declarer": "algorithm", "value": ["algorithm_fill"]}]
    assert rows["eval.profiles"]["refused"][0]["declarer"] == "algorithm"
    blob = book.to_dict()
    assert blob["order"] == [d.value for d in book.order]
    assert blob["mode"] == "isolated"
