"""The gate in front of finalizing a run after the fact.

Every fixture here is the shape of a real run that ended this way --
``acc11o-1124a``: ``ended: true``, ``stop: staging_error``,
``agent_stop: not_started``, ``acceptance.selection: null``, a
``loop/summary.json`` with ``rounds_run: 30`` / ``failure: null`` /
``stopped: "evaluation attempt limit reached (30)"``, a gate state of
``multivac_rsi.eval_broker_state.v2`` with 30 history entries, and
``final.candidates == ["baseline-solver", "selected"]`` on split ``test``. The
refusal fixtures each change one of those fields to what another real run
recorded, so what is tested is the difference between runs that may be
finalized after the fact and runs that may not -- not a shape invented here.

The one that matters most is ``acc11o-1126a``: the same task, the same
configuration, and a loop that died in round 10 with
``stopped: "operation_failed"`` at 8 of 30 attempts. Finalizing that one would
publish a held-out number for a run that measured a prefix, so it is refused by
name, and that is the test below with ``loop_failure``.
"""
import json
import time

import pytest

from multivac_rsi import post_hoc_finalize as post_hoc
from multivac_rsi.legacy_identifiers import NEW_PACKAGE, OLD_PACKAGE
from multivac_rsi.run_resumability import BROKER_STATE_SCHEMA

CANDIDATES = ("baseline-solver", "selected")
LOOP_STOPPED = "evaluation attempt limit reached (30)"


def authorized():
    """What an operator states on the command for a 0-card post-hoc finalize."""
    return post_hoc.PostHocBudget.authorized(evaluations=2, wall_s=3600.0, card_hours=0.0)


def launch_not_checked(monkeypatch):
    """For a run written by :func:`write_run`: its configuration is a record, not a launch.

    `write_run` writes the fields admission reads and no package, so
    `post_hoc.launch_check` -- which loads and checks the configuration the
    overlay would launch with -- refuses it ("package is required"), as it
    should. Tests about admission, naming and the claim use this; the launch
    check itself is tested on a run the platform launched
    (`test_post_hoc_finalize_end_to_end.py`).
    """
    from multivac_rsi import post_hoc_finalize as post_hoc
    monkeypatch.setattr(post_hoc, "launch_check",
                        lambda admission, overlay: {"config_checked": False,
                                                    "stand_in": "write_run"})


def write_run(root, *, ended=True, recorded=True, loop_failure=None, rounds_run=30,
              rounds_configured="until_stop", stopped=LOOP_STOPPED,
              attempts=30, min_attempts=30, selection=None, repeats=None,
              candidates=CANDIDATES, schema=BROKER_STATE_SCHEMA, final=True,
              authority=True, owner=None, layered=False, children=()):
    """One run directory in the shape ``acc11o-1124a`` left on disk."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "control").mkdir(exist_ok=True)
    (root / "loop").mkdir(exist_ok=True)
    (root / "heval").mkdir(exist_ok=True)
    verdict = {"run": ".", "recorded": recorded, "ok": False, "stop": "staging_error",
               "agent_stop": "not_started", "failure_stage": "staging",
               "failure_type": "BackendError",
               "failure_error": "rjob left queue into gone before READY", "level": "run"}
    (root / "control" / "result.json").write_text(json.dumps({
        "schema_version": "multivac_rsi.run_result.v1", "run_id": "run", "ended": ended,
        "layered": layered, "verdict": verdict, "run_verdict": verdict,
        "candidate": None, "held_out": None,
        "acceptance": {"stop": "staging_error", "selection": selection, "selected_by": None,
                       "handover": None, "final_protocol": None, "final_requested": False,
                       "gate": None, "gate_feedback": None, "scope": None},
        "agent_iteration_budget": {"effective": {"mode": "attempts",
                                                 "min_attempts": min_attempts,
                                                 "max_attempts": 30}},
    }), encoding="utf-8")
    (root / "loop" / "summary.json").write_text(json.dumps({
        "schema_version": "multivac_rsi.configured_loop.v1",
        "rounds_configured": rounds_configured,
        "rounds_run": rounds_run,
        "stopped": stopped if loop_failure is None else "operation_failed",
        "failure": loop_failure, "laps": [], "selection": {"declared": False,
                                                           "performer": "agent",
                                                           "selected": False},
    }), encoding="utf-8")
    # What the gate's own tree looks like beside the state: the candidates its
    # history names and the references it verifies by digest.
    for index in range(attempts):
        frozen = root / "heval" / "frozen_candidates" / ("att-%04d" % index)
        frozen.mkdir(parents=True, exist_ok=True)
        (frozen / "solver.txt").write_text("candidate %d" % index, encoding="utf-8")
    (root / "control" / "references" / "initial").mkdir(parents=True, exist_ok=True)
    (root / "control" / "references" / "initial" / "solver.txt").write_text(
        "initial solver", encoding="utf-8")
    (root / "heval" / "broker_state.json").write_text(json.dumps({
        "schema": schema,
        "history": [{"attempt_id": "att-%04d" % index, "payload_sha256": "0" * 64,
                     "payload_path": "solver.txt",
                     "candidate_ref": {"frozen_path": str(
                         root / "heval/frozen_candidates" / ("att-%04d" % index))}}
                    for index in range(attempts)],
        "scores": {"att-%04d" % index: 1.0 for index in range(attempts)},
        "selected_attempt_id": None,
        "references": {"initial": {"path": str(root / "heval/frozen_candidates/reference-initial"),
                                   "candidate_sha256": "b" * 64}},
    }), encoding="utf-8")
    options = {"overrides": {"unselected_fallback": "best_scored"}}
    if final:
        protocol = {"candidates": list(candidates), "target": {"split": "test"},
                    "report": {}}
        if repeats is not None:
            protocol["repeats"] = repeats
        options["final"] = protocol
    (root / "control" / "run_config.json").write_text(json.dumps({
        "schema_version": "multivac_rsi.run_config.v1", "run_dir": str(root),
        "task_setup": {"options": options},
    }), encoding="utf-8")
    # What the online finalization reads its session ending from; a run that
    # ended without a session still has it (acc11o-1124a: session_stop
    # "not_started", completed_attempts 30).
    (root / "control" / "monitor_result.json").write_text(json.dumps({
        "schema_version": "multivac_rsi.monitor.result.v1", "ok": False,
        "stop": "staging_error", "agent_stop": "not_started",
        "failure_stage": "staging", "task_finalization": None,
        "agent_session": {"agent_stop": "not_started", "session_stop": "not_started",
                          "completed_attempts": attempts},
    }), encoding="utf-8")
    if authority:
        (root / "control" / "authority.json").write_text(json.dumps({
            "schema_version": "multivac_rsi.run_authority.v1", "sha256": "a" * 64,
            "configuration": {},
        }), encoding="utf-8")
    if owner is not None:
        (root / "control" / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
    for name in children:
        write_run(root / "children" / name / "run")
    return root


def tree_of(root):
    """Every path under ``root`` with its size and mtime -- what a read must not change."""
    return {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in sorted(root.rglob("*")) if path.is_file()}


def test_a_closed_loop_with_no_final_is_admitted(tmp_path):
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    assert admission.labels == CANDIDATES
    assert (admission.gate_attempts, admission.attempt_floor) == (30, 30)
    assert admission.loop_stopped == LOOP_STOPPED
    assert admission.verdict["stop"] == "staging_error"
    assert admission.rounds_run == 30
    assert admission.layered is False and admission.children == ()
    # Provenance has to be able to name what it read.
    assert len(admission.gate_state_sha256) == 64
    assert admission.authority["sha256"] == "a" * 64
    assert admission.ownership["reason"] == "no_owner"


def test_the_gate_writes_nothing(tmp_path):
    """Asking costs the run nothing, whether the answer is yes or no."""
    run = write_run(tmp_path / "acc11o")
    before = tree_of(run)
    post_hoc.admit(run, budget=authorized())
    assert tree_of(run) == before
    (run / "control" / "self_iteration").mkdir()
    (run / "control" / "self_iteration" / "promotion.json").write_text("{}", encoding="utf-8")
    refused = tree_of(run)
    with pytest.raises(post_hoc.PostHocRefused):
        post_hoc.admit(run, budget=authorized())
    assert tree_of(run) == refused


def test_a_run_that_never_recorded_an_ending_is_refused(tmp_path):
    run = write_run(tmp_path / "live", ended=False)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "run_is_not_ended"


def test_a_run_with_no_recorded_verdict_is_refused(tmp_path):
    run = write_run(tmp_path / "novedict", recorded=False)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "run_is_not_ended"


def test_a_run_a_controller_still_holds_is_refused(tmp_path):
    """A fresh heartbeat from a record this process cannot identify is a live controller."""
    # ``pid`` is what makes it a claim at all (``run_takeover.owner_record``), and
    # with no boot id or pid namespace in the record this process cannot compare
    # that pid to anything -- which is exactly the cross-machine case, where the
    # heartbeat is all there is and a fresh one means a live controller.
    run = write_run(tmp_path / "owned", owner={
        "schema_version": "multivac_rsi.run_owner.v1", "host": "another-host",
        "pid": 999999, "heartbeat_at_wall": time.time(), "heartbeat_interval_s": 30.0,
        "heartbeat_expiry_intervals": 3, "started_at_wall": time.time() - 60.0})
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "run_is_still_owned"
    assert caught.value.detail["ownership"] == "heartbeat_fresh"


def test_a_released_owner_does_not_hold_the_run(tmp_path):
    run = write_run(tmp_path / "released", owner={
        "schema_version": "multivac_rsi.run_owner.v1", "host": "another-host",
        "pid": 999999, "heartbeat_at_wall": time.time(), "released_at_wall": time.time(),
        "heartbeat_interval_s": 30.0, "heartbeat_expiry_intervals": 3})
    assert post_hoc.admit(run, budget=authorized()).ownership["reason"] == "released"


def test_a_loop_that_died_mid_round_is_refused(tmp_path):
    """``acc11o-1126a``: an operation raised in round 10, at 8 of 30 attempts."""
    run = write_run(tmp_path / "acc11o1126a", attempts=8, rounds_run=9, loop_failure={
        "stage": "lap", "round": 10, "step": "round/10/change/0", "operation": "evolve",
        "error_type": "EvalBrokerError"})
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "loop_did_not_close"
    assert caught.value.detail["failure"]["operation"] == "evolve"


def test_a_loop_that_ran_out_its_declared_rounds_is_admitted_with_no_stop(tmp_path):
    """Nothing stopped it, so its summary carries no ending -- the cleanest one.

    The journal drops a field whose value is None, so a loop that ran its
    declared rounds has no `stopped` at all. Refusing that shape would refuse
    the runs this path exists for.
    """
    run = write_run(tmp_path / "ranout", rounds_configured=1, rounds_run=1,
                    stopped=None, attempts=1, min_attempts=1)
    admission = post_hoc.admit(run, budget=authorized())
    assert admission.loop_stopped is None and admission.rounds_run == 1


def test_a_loop_with_no_ending_that_did_not_run_out_its_rounds_is_refused(tmp_path):
    """An `until_stop` loop has to say what stopped it."""
    run = write_run(tmp_path / "noending", stopped=None)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "loop_did_not_close"
    assert caught.value.detail == {"rounds_configured": "until_stop", "rounds_run": 30}


def test_an_empty_ending_reads_the_same_as_none(tmp_path):
    """`loop_host` writes `stopped = ended or closed`, so nothing stopping it is ''."""
    run = write_run(tmp_path / "emptystop", rounds_configured=1, rounds_run=1,
                    stopped="", attempts=1, min_attempts=1)
    assert post_hoc.admit(run, budget=authorized()).loop_stopped is None


def test_an_unreadable_loop_ending_is_refused(tmp_path):
    run = write_run(tmp_path / "weird", stopped=17)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "loop_did_not_close"


def test_a_prefix_of_the_attempts_is_refused(tmp_path):
    """A loop that closed cleanly but short of this run's own floor is still a prefix."""
    run = write_run(tmp_path / "shortrun", attempts=8, min_attempts=30)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "loop_did_not_close"
    assert caught.value.detail == {"gate_attempts": 8, "attempt_floor": 30}


def test_a_final_receipt_already_on_disk_is_refused(tmp_path):
    run = write_run(tmp_path / "done")
    (run / post_hoc.FINAL_RECEIPT_ROOT / "selected").mkdir(parents=True)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "finalize_already_recorded"
    assert caught.value.detail["labels"] == ["selected"]


def test_a_repeat_receipt_already_on_disk_is_refused(tmp_path):
    """The label set the check uses is the configuration's, repeats included."""
    run = write_run(tmp_path / "repeated", repeats=2)
    (run / post_hoc.FINAL_RECEIPT_ROOT / "selected.repeat-2").mkdir(parents=True)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.detail["labels"] == ["selected.repeat-2"]


def test_a_recorded_promotion_is_refused(tmp_path):
    run = write_run(tmp_path / "promoted")
    run.joinpath(*post_hoc.PROMOTION_PATH).parent.mkdir(parents=True)
    run.joinpath(*post_hoc.PROMOTION_PATH).write_text("{}", encoding="utf-8")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "finalize_already_recorded"


def test_a_recorded_selection_is_refused(tmp_path):
    run = write_run(tmp_path / "selected", selection="att-0007")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "finalize_already_recorded"


@pytest.mark.parametrize("schema", ["multivac_rsi.eval_broker_state.v1", "", None])
def test_a_gate_state_of_another_schema_is_refused(tmp_path, schema):
    run = write_run(tmp_path / "otherschema", schema=schema)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "gate_state_missing"


def test_a_legacy_named_gate_state_still_restores(tmp_path):
    """The old product name is the same state; the comparison goes through the map.

    The old spelling is built from the map rather than typed, both because the
    rename guard allows it nowhere else and because a test that typed it would
    keep passing if the map stopped carrying it.
    """
    legacy = BROKER_STATE_SCHEMA.replace(NEW_PACKAGE, OLD_PACKAGE, 1)
    assert legacy != BROKER_STATE_SCHEMA, "the state schema id must carry the package name"
    run = write_run(tmp_path / "legacyname", schema=legacy)
    assert post_hoc.admit(run, budget=authorized()).gate_attempts == 30


def test_a_gate_with_no_history_is_refused(tmp_path):
    run = write_run(tmp_path / "nohistory", attempts=0, min_attempts=0)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "gate_state_missing"


def test_a_missing_gate_state_is_refused(tmp_path):
    run = write_run(tmp_path / "nostate")
    run.joinpath(*post_hoc.GATE_STATE_PATH).unlink()
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "gate_state_missing"


def test_a_run_without_a_final_protocol_is_refused(tmp_path):
    run = write_run(tmp_path / "nofinal", final=False)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "no_final_protocol"


def test_a_final_protocol_with_no_split_is_refused(tmp_path):
    run = write_run(tmp_path / "nosplit")
    config = json.loads((run / "control" / "run_config.json").read_text(encoding="utf-8"))
    config["task_setup"]["options"]["final"]["target"] = {}
    (run / "control" / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "no_final_protocol"


def test_a_run_that_did_not_record_its_authority_is_refused(tmp_path):
    run = write_run(tmp_path / "noauthority", authority=False)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "protocol_differs"


def test_the_labels_are_the_online_rule_and_the_online_order():
    """``_receipt_label`` / ``DesignatedCandidate.receipt_label``: repeat-major order."""
    assert post_hoc.receipt_labels({"candidates": ["a", "b"]}) == ("a", "b")
    assert post_hoc.receipt_labels({"candidates": ["a", "b"], "repeats": 3}) == (
        "a", "b", "a.repeat-2", "b.repeat-2", "a.repeat-3", "b.repeat-3")


@pytest.mark.parametrize("repeats", [0, 33, True, 1.0, "2"])
def test_an_unusable_repeat_count_is_refused(repeats):
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.receipt_labels({"candidates": ["a"], "repeats": repeats})
    assert caught.value.reason == "no_final_protocol"


@pytest.mark.parametrize("left_out", ["evaluations", "wall_s", "card_hours"])
def test_every_bound_must_be_authorized_on_the_command(left_out):
    stated = {"evaluations": 2, "wall_s": 3600.0, "card_hours": 0.0}
    stated.pop(left_out)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.PostHocBudget.authorized(**stated)
    assert caught.value.reason == "post_hoc_budget_not_authorized"
    assert caught.value.detail["missing"] == [left_out]


def test_no_cards_is_an_authorized_bound_and_no_wall_is_not():
    assert authorized().card_hours == 0.0
    with pytest.raises(post_hoc.PostHocRefused):
        post_hoc.PostHocBudget.authorized(evaluations=2, wall_s=0.0, card_hours=0.0)
    with pytest.raises(post_hoc.PostHocRefused):
        post_hoc.PostHocBudget.authorized(evaluations=0, wall_s=60.0, card_hours=0.0)


def test_a_budget_that_was_never_authorized_cannot_be_passed(tmp_path):
    run = write_run(tmp_path / "unbudgeted")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget={"evaluations": 2})
    assert caught.value.reason == "post_hoc_budget_not_authorized"


def test_a_layered_run_lists_its_lower_runs_in_order(tmp_path):
    run = write_run(tmp_path / "acc12g", layered=True, children=["l001-43f9d4", "l000-aaaaaa"])
    admission = post_hoc.admit(run, budget=authorized())
    assert admission.layered is True
    assert [path.parent.name for path in admission.children] == ["l000-aaaaaa", "l001-43f9d4"]


def test_every_refusal_names_one_of_the_declared_reasons():
    with pytest.raises(ValueError):
        post_hoc.PostHocRefused("something_went_wrong", "no")


def test_an_authorization_below_the_protocol_s_evaluation_count_is_refused(tmp_path):
    """The one bound that was recorded and never compared against anything.

    The final protocol measures one candidate per receipt label, so the number
    of evaluations it will bill is known before anything is spent. Authorizing
    fewer and proceeding would spend through the authorization; the wall and the
    0-card spec were the only two bounds this path actually enforced.
    """
    run = write_run(tmp_path / "acc11o")
    budget = post_hoc.PostHocBudget.authorized(evaluations=1, wall_s=600.0, card_hours=0.0)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=budget)
    assert caught.value.reason == "post_hoc_budget_not_authorized"
    assert caught.value.detail["needed"] == 2 and caught.value.detail["authorized"] == 1
    assert "baseline-solver" in str(caught.value)


def test_authorizing_exactly_what_the_protocol_measures_is_enough(tmp_path):
    run = write_run(tmp_path / "acc11o")
    budget = post_hoc.PostHocBudget.authorized(evaluations=2, wall_s=600.0, card_hours=0.0)
    assert len(post_hoc.admit(run, budget=budget).labels) == 2


def test_authorizing_more_than_the_protocol_measures_is_not_an_error(tmp_path):
    """Headroom is the operator's business; only too little is a refusal."""
    run = write_run(tmp_path / "acc11o")
    budget = post_hoc.PostHocBudget.authorized(evaluations=9, wall_s=600.0, card_hours=0.0)
    assert len(post_hoc.admit(run, budget=budget).labels) == 2


def test_a_run_that_may_not_be_finalized_says_so_rather_than_naming_the_budget(tmp_path):
    """Two true refusals, and the run's own state is the one worth reading.

    A run whose receipts are already on disk may not be finalized at all, so
    the authorization is beside the point; the repeat protocol below also
    measures more candidates than this budget authorizes, and the refusal must
    still be the one about the run.
    """
    run = write_run(tmp_path / "repeated", repeats=2)
    # A label this protocol really writes -- checked, because a made-up name
    # would find no receipt and let the budget refusal win for the wrong reason.
    import json
    final = json.loads((run / "control" / "run_config.json").read_text(
        encoding="utf-8"))["task_setup"]["options"]["final"]
    labels = post_hoc.receipt_labels(final)
    assert "selected.repeat-2" in labels and len(labels) > authorized().evaluations
    (run / post_hoc.FINAL_RECEIPT_ROOT / "selected.repeat-2").mkdir(parents=True)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "finalize_already_recorded"


@pytest.mark.parametrize("cards", [0.5, 1.0, 8.0])
def test_card_hours_above_zero_is_refused_because_nothing_could_hold_it(cards):
    """The card bound is a per-lease ceiling of 0; it cannot say "this many"."""
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.PostHocBudget.authorized(evaluations=2, wall_s=600.0, card_hours=cards)
    assert caught.value.reason == "post_hoc_budget_not_authorized"
    assert "0 cards" in str(caught.value)


def _with_seeds(run, seeds):
    import json
    config = run / "control" / "run_config.json"
    document = json.loads(config.read_text(encoding="utf-8"))
    document["task_setup"]["options"]["workspace"] = {"seed": seeds}
    config.write_text(json.dumps(document), encoding="utf-8")


def test_a_run_that_seeds_a_model_generation_is_refused_before_anything_is_spent(tmp_path):
    """The shape of the aime26/gpqa configured runs: `self/base` from a generation."""
    run = write_run(tmp_path / "weights")
    _with_seeds(run, [{"from": "package:solver.txt", "to": "solver.txt"},
                      {"from": "source:model", "to": "self/base", "generation": "base"}])
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "seed_needs_a_model_copy"
    assert caught.value.detail["seeds"] == ["self/base"]


def test_ordinary_file_seeds_do_not_stop_a_finalize(tmp_path):
    """The fixture plugin reads `solver.txt`; seeding files is what binding needs."""
    run = write_run(tmp_path / "files")
    _with_seeds(run, [{"from": "package:solver.txt", "to": "solver.txt"}])
    assert post_hoc.admit(run, budget=authorized()).gate_attempts == 30
