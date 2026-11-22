"""What a run directory is still worth once its controller is gone (platform line, 11-19).

Layer 0 answers whether the previous controller is really gone. These say, per
thing, what may be continued and what has to be written off -- because a formal
run is 39-93 hours and 30 evaluation attempts, and "something in here is
inconsistent, start again" throws away days of real measurement.

What was missing, and why each fact is the fact it is:

* **A resume was all-or-nothing and silent about the reason.** Every failure
  inside ``EvalBroker._restore_state`` becomes the one message "saved broker
  state cannot be restored", and ``Budget._load_existing`` refuses the whole
  ledger over a single unparseable line. An operator could not tell a torn last
  line -- a controller killed mid-append -- from a tampered receipt, and those
  two call for opposite decisions.
* **The Broker's orphan rule refused the very case a resume is for.** Any
  directory under ``heval/evaluation_runs/`` without a saved attempt identity
  refuses the whole session, and a controller killed between
  ``backend.evaluate`` creating that directory and the next state write leaves
  exactly one of those.
* **Nothing could say "this attempt was written off."** Only references had a
  retired list; an abandoned candidate attempt had nowhere to be recorded, so
  the decision could not be made durably even once someone made it.

The quota needs no new machinery and deliberately gets none: ``completed_attempts``
is ``len(_history) + reserved``, so an attempt that died before it was scored
never spent a slot, and its re-score takes the slot it never took.
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.attempt_disposition import latest, record, written_off
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.evaluation_backend import (EvaluationCapabilities, EvaluationCapabilityError,
                                        ThreadedEvaluationBackend, evaluation_state_digest)
from multivac_rsi.host import Host
from multivac_rsi.run_resumability import ABANDON, BLOCKED, OK, WARN, inspect_run

from fakes import FakeGpuBackend
from test_eval_broker_adapter import _external_package


def _package(tmp_path):
    """The configured external evaluator from ``test_eval_broker_adapter``: fast and real."""
    script = tmp_path / "evaluate.py"
    script.write_text("import json,sys; json.dump({'metrics': {'accuracy': 0.75}}, open(sys.argv[1], 'w'))",
                      encoding="utf-8")
    return _external_package({
        "adapter": "command", "suite": "external-suite", "candidate_kind": "code",
        "metrics": [{"id": "accuracy", "direction": "maximize", "public": True}],
        "feedback": "aggregate",
        "evaluator_runtime": {"command": [sys.executable, str(script), "{receipt}"],
                              "fingerprint": "eval@sha256:test"}})


def _run_with_one_scored_attempt(tmp_path):
    """A real run directory: real authority, real ledger, one really scored attempt.

    It claims and releases ownership the way a controller does, because a
    directory with no ownership record at all is no longer readable as "nobody
    is running this" -- see
    ``test_a_run_with_no_ownership_record_is_not_a_run_nobody_holds``.
    """
    from multivac_rsi.run_takeover import claim_ownership, release_ownership
    package = _package(tmp_path)
    host = Host.from_task_package(package, FakeGpuBackend(), tmp_path / "run", defer_evaluation=True)
    claim_ownership(host.run_dir)
    (host.workspace / "solver.py").write_text("print(42)", encoding="utf-8")
    broker = EvalBroker.open_from_package(package, workroot=host.workspace,
                                          run_dir=host.run_dir / "heval")
    ack = broker.submit_attempt({"kind": "code", "path": "solver.py",
                                 "rationale": "configured evaluator", "changed_surface": "solver"})
    assert ack["accepted"] is True
    run_dir = host.run_dir
    host.close()
    release_ownership(run_dir)
    return run_dir, ack["attempt_id"]


def _async_backend(*, resume_running=False):
    """A real asynchronous evaluation bridge the restored session can be given.

    Without one, every ``resume=True`` in this file failed for the same
    irrelevant reason -- ``_resume_evaluation``'s "this session has no
    asynchronous evaluation backend" -- so ``pytest.raises`` passed whatever
    state the saved evaluation was in, and the cases that must *succeed* were
    never exercised at all. The capabilities cover both targets in play: the
    session's own (``candidate_kind: code``, from ``_package``) and the one the
    persisted state retains (``weights``, written by ``_evaluation_state``).
    """
    from dataclasses import replace as _replace
    capabilities = EvaluationCapabilities(
        "custom", modalities=frozenset({"*"}), candidate_kinds=frozenset({"code", "weights"}),
        feedback_modes=frozenset({"aggregate", "none"}), resume_running=resume_running)
    receipt = EvaluationReceipt("custom", "fixed-evaluator", "recovered", {"score": 0.5})
    if not resume_running:
        return ThreadedEvaluationBackend(
            lambda asked: SimpleNamespace(score=lambda *a, **kw: receipt), capabilities)
    return ThreadedEvaluationBackend(
        lambda asked: SimpleNamespace(score=lambda *a, **kw: receipt), capabilities,
        resume_callback=lambda handle, target: _replace(
            receipt, model_fingerprint=target["execution_context"]["candidate_sha256"]))


def _evaluation_state(root, attempt_id, *, state="completed", run_dir=None):
    """One real persisted evaluation, written by the real bridge.

    ``state`` rewrites it the way ``test_evaluation_running_recovery`` does: a
    re-signed document is the only honest way to produce a running one, because
    an unsigned document is refused before anything looks at its state.
    """
    capabilities = EvaluationCapabilities("custom", modalities={"llm"}, candidate_kinds={"weights"})
    target = {"adapter": "custom", "modality": "llm", "candidate_kind": "weights",
              "metrics": [{"id": "score"}], "evaluator_runtime": {"fingerprint": "fixed-evaluator"},
              "execution_context": {"candidate_sha256": "cand-" + attempt_id}}
    receipt = EvaluationReceipt("custom", "fixed-evaluator", "cand-" + attempt_id, {"score": 0.5})
    backend = ThreadedEvaluationBackend(
        lambda asked: SimpleNamespace(score=lambda *a, **kw: receipt), capabilities)
    try:
        handle = backend.evaluate("candidate", target,
                                  run_dir=run_dir if run_dir is not None
                                  else root / "evaluation_runs" / attempt_id)
        assert backend.wait(handle, timeout_s=10).state == "completed"
    finally:
        backend.close()
    path = handle.run_dir / "backend_state.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body.pop("sha256")
    # The bridge mints its own handle id. A saved broker candidate names the
    # handle by the attempt id, and ``resume`` compares the two before it looks
    # at anything else -- so a fixture that leaves them different tests the
    # identity check and never reaches the state.
    body["id"] = attempt_id
    if state != "completed":
        body.update(state=state, receipt=None, ended_at=None, failure=None)
    body["sha256"] = evaluation_state_digest(body)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


# ---- the run as a whole -----------------------------------------------------
def test_a_run_whose_controller_is_gone_can_be_continued(tmp_path):
    run_dir, attempt_id = _run_with_one_scored_attempt(tmp_path)
    verdict = inspect_run(run_dir)

    assert verdict.resumable and verdict.blockers == ()
    assert verdict.facet("authority").verdict == OK
    assert verdict.facet("ownership").reason == "released"
    assert verdict.facet("ledger").reason == "replayed"
    assert verdict.facet("sealed_evaluation").verdict == OK
    assert verdict.facet("evidence").reason == "intact"
    assert verdict.facet("agent_context").verdict == OK
    assert verdict.facet("broker").reason == "every_attempt_accounted"
    scored = verdict.attempt(attempt_id)
    assert scored.disposition == "scored" and scored.reason == "in_history_with_score"
    assert "attempts: scored=1" in verdict.public_message
    # A controller that vanished writes no conclusion of its own; that absence
    # is the normal state of a run worth continuing, not a fault.
    assert verdict.facet("verdict_record").reason == "no_conclusion_written"


def test_a_torn_ledger_tail_blocks_a_resume_and_says_so(tmp_path):
    """The one thing a resume cannot fix by itself, and the one it must not fix silently.

    ``Budget._load_existing`` refuses the whole ledger over one unparseable
    line. A row that reached fsync is spent GPU time, so nothing here truncates
    anything: it reports that the last line is torn, and the decision is an
    operator's.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    with (run_dir / "ledger.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"ts": 1763')  # a controller killed mid-append

    verdict = inspect_run(run_dir)
    ledger = verdict.facet("ledger")
    assert not verdict.resumable and ledger.verdict == BLOCKED
    assert ledger.reason == "torn_tail" and "line" in ledger.detail["detail"]
    assert "ledger (torn_tail)" in verdict.public_message


def test_a_damaged_authority_blocks_everything(tmp_path):
    """Without the authority nothing can prove what this run was supposed to be."""
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    path = run_dir / "control" / "authority.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["configuration"]["task_spec"]["task_id"] = "something-else"
    path.write_text(json.dumps(document), encoding="utf-8")

    verdict = inspect_run(run_dir)
    assert not verdict.resumable
    assert verdict.facet("authority").reason == "integrity_mismatch"


def test_a_run_a_live_controller_still_owns_has_nothing_to_resume(tmp_path):
    from multivac_rsi.run_takeover import claim_ownership, process_start_ticks
    if process_start_ticks() is None:
        pytest.skip("this host has no readable /proc: liveness cannot be observed")
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    claim_ownership(run_dir)

    verdict = inspect_run(run_dir)
    assert not verdict.resumable
    assert verdict.facet("ownership").reason == "process_alive"


def test_released_storage_cannot_be_continued(tmp_path):
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    (run_dir / "control" / "storage_release.json").write_text("{}", encoding="utf-8")

    verdict = inspect_run(run_dir)
    assert not verdict.resumable and verdict.facet("storage").reason == "released"


def test_leases_the_dead_controller_still_held_are_reported_without_blocking(tmp_path):
    """They are layer 2's first job, not a reason to refuse: the run is fine, the cards are not."""
    from multivac_rsi.compute.held_leases import HeldLeases, held_dir
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    HeldLeases(held_dir(run_dir)).record({"lease_id": "lease-1", "state": "ready", "role": "train",
                                          "gpu": 2, "handle": "job-1", "backend": "fake"})

    verdict = inspect_run(run_dir)
    held = verdict.facet("held_leases")
    assert verdict.resumable, "held compute is something to release, not a reason to refuse"
    assert held.verdict == WARN and held.detail == {"leases": 1, "gpu": 2, "states": ["ready"]}


def test_a_generation_that_started_and_never_reported_is_abandoned_not_blocking(tmp_path):
    """``chain.json`` is the one place a step that never came back is already legible."""
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    chain = run_dir / "control" / "self_iteration" / "chain.json"
    chain.parent.mkdir(parents=True, exist_ok=True)
    chain.write_text(json.dumps({
        "schema_version": "multivac_rsi.self_iteration.chain.v1", "run_id": "r", "subject": "weights",
        "incumbent": {"run_dir": str(run_dir), "generation_index": 0},
        "generations": [{"generation_id": "gen0", "generation_index": 0, "ok": True, "promoted": True},
                        {"generation_id": "gen1", "generation_index": 1}]}), encoding="utf-8")

    verdict = inspect_run(run_dir)
    facet = verdict.facet("chain")
    assert verdict.resumable and facet.verdict == ABANDON
    assert facet.reason == "generation_never_reported" and facet.detail["generations"] == ["gen1"]


# ---- the attempts -----------------------------------------------------------
def test_a_completed_receipt_with_no_saved_identity_cannot_be_used(tmp_path):
    """Believable evidence is not the same as a usable attempt.

    The receipt verifies against itself, and the Broker still has nothing to
    attach it to: no submission record for that id, no candidate digest, no
    score. Entering it would be scoring an attempt nobody made, so the attempt
    is written off -- the evidence stays on disk for a reader -- and the id
    stays burned. Before this, the verdict called it ``trusted_receipt`` and
    resumable while the Broker refused the whole session over its directory.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    state = _evaluation_state(run_dir / "heval", "att-finished")

    verdict = inspect_run(run_dir)
    item = verdict.attempt("att-finished")
    assert item.disposition == "burned"
    assert item.reason == "completed_receipt_without_saved_identity"
    assert item.candidate_sha256 == "cand-att-finished"
    assert state.is_file(), "and nothing is deleted: the receipt is still the evidence"
    assert verdict.facet("broker").reason == "attempts_to_write_off"


def test_a_receipt_that_does_not_match_its_own_digest_is_orphaned(tmp_path):
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    path = _evaluation_state(run_dir / "heval", "att-damaged")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["receipt"]["metrics"]["score"] = 0.99  # a better score, unsigned
    path.write_text(json.dumps(document), encoding="utf-8")

    verdict = inspect_run(run_dir)
    item = verdict.attempt("att-damaged")
    assert item.disposition == "orphaned" and item.reason == "evaluation_state_integrity_mismatch"
    assert verdict.facet("broker").reason == "attempts_to_write_off"


@pytest.mark.parametrize("resume_running", [False, True])
def test_a_running_evaluation_is_only_resumable_by_a_backend_that_says_so(tmp_path, resume_running):
    """``resume_running`` is declared by one evaluation in the tree, and claiming it falsely re-runs a scorer."""
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    _evaluation_state(run_dir / "heval", "att-running", state="running")

    item = inspect_run(run_dir, resume_running=resume_running).attempt("att-running")
    # Even a backend that can take a running job back cannot take this one: the
    # Broker's own record of the handle is what died with the controller.
    assert item.disposition == "orphaned"
    assert item.reason == ("running_without_a_saved_identity" if resume_running
                           else "running_and_backend_cannot_resume_running")


def test_an_id_claimed_with_nothing_under_it_is_burned_not_orphaned(tmp_path):
    """There is nothing to re-score: the submission died before the evaluator was asked.

    The id itself can never be used again -- the claim is an exclusive mkdir and
    nothing in the platform removes it -- so it is reported as spent rather than
    as work to redo.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    (run_dir / "heval" / "attempt_claims" / "att-never-ran").mkdir(parents=True)

    item = inspect_run(run_dir).attempt("att-never-ran")
    assert item.disposition == "burned" and item.reason == "claimed_without_evaluation"
    assert item.evaluation_dir is None


def test_an_attempt_already_written_off_is_not_offered_for_decision_again(tmp_path):
    """The run is settled once every lost attempt has a recorded decision."""
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    (run_dir / "heval" / "attempt_claims" / "att-never-ran").mkdir(parents=True)
    assert inspect_run(run_dir).facet("broker").reason == "attempts_to_write_off"

    record(run_dir / "heval", [{"attempt_id": "att-never-ran", "disposition": "burned",
                                "reason": "claimed_without_evaluation"}], resume_seq=1)
    verdict = inspect_run(run_dir)
    assert verdict.facet("broker").reason == "every_attempt_accounted"
    assert verdict.facet("broker").detail["already_recorded"] == ["att-never-ran"]
    assert verdict.attempt("att-never-ran").disposition == "burned", "the fact itself does not change"


# ---- the decision has to survive, and the Broker has to honour it -----------
def test_a_written_off_attempt_no_longer_blocks_the_brokers_restore(tmp_path):
    """The case a resume exists for was the case the orphan rule refused.

    A controller killed between ``backend.evaluate`` creating the directory and
    the next state write leaves a directory with no saved identity, and that
    alone refused the whole session -- 30 attempts' worth of measurement over
    one lost one. With the decision on record the session restores, and the id
    stays burned: a re-score comes in under a new derived id.
    """
    package = _package(tmp_path)
    root = tmp_path / "heval"
    EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=root)
    _evaluation_state(root, "att-ghost")

    with pytest.raises(EvalBrokerError, match="cannot be restored"):
        EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=root, resume=True)

    record(root, [{"attempt_id": "att-ghost", "disposition": "orphaned",
                   "reason": "running_without_a_saved_identity",
                   "retry_attempt_id": "att-ghost-retry"}], resume_seq=1)
    resumed = EvalBroker.open_from_package(package, workroot=tmp_path, run_dir=root, resume=True)
    assert "att-ghost" in resumed._claimed_attempt_ids, (
        "an abandoned id is explained away, never freed: a re-score needs a new one")


def test_the_disposition_journal_is_append_only_and_survives_a_torn_row(tmp_path):
    root = tmp_path / "heval"
    record(root, [{"attempt_id": "att-1", "disposition": "orphaned", "reason": "first"}], resume_seq=1)
    with (root / "attempt_disposition.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"schema": "multivac_rsi.attempt')  # killed mid-write
    record(root, [{"attempt_id": "att-1", "disposition": "trusted_receipt", "reason": "second"},
                  {"attempt_id": "att-2", "disposition": "burned", "reason": "claimed"}], resume_seq=2)

    decided = latest(root)
    assert decided["att-1"]["disposition"] == "trusted_receipt", "the last decision is the decision"
    assert decided["att-1"]["resume_seq"] == 2 and decided["att-2"]["disposition"] == "burned"
    assert written_off(root) == {"att-2"}, "att-1 was written off, then believed after all"
    assert decided["att-1"]["decided_by"]["pid"], "who decided is on the record"


@pytest.mark.parametrize("row", [{"attempt_id": "att-1", "disposition": "probably_fine"},
                                 {"attempt_id": "../elsewhere", "disposition": "orphaned"}])
def test_the_journal_refuses_a_row_that_could_explain_away_anything(tmp_path, row):
    """The Broker reads this file to decide which directories are accounted for."""
    with pytest.raises(ValueError):
        record(tmp_path / "heval", [row], resume_seq=1)
    assert not (tmp_path / "heval" / "attempt_disposition.jsonl").exists()


def _saved_candidate(run_dir, attempt_id, *, state="running"):
    """Add a *saved* pending candidate to a real broker state, as a crash leaves one.

    ``_submit_attempt`` persists the candidate the moment the evaluator is
    handed it, so this -- saved, and still running -- is what a controller
    killed during a long evaluation leaves behind. The submission record is
    copied from the attempt that really was scored, because ``_restore_state``
    recomputes its digest over the frozen candidate and would refuse anything
    invented.
    """
    root = run_dir / "heval"
    _evaluation_state(root, attempt_id, state=state)
    saved = json.loads((root / "broker_state.json").read_text(encoding="utf-8"))
    record = dict(saved["history"][0])
    record["attempt_id"] = attempt_id
    saved["candidate_evaluations"] = {attempt_id: {
        "record": record,
        "handle": {"id": attempt_id, "backend": "custom",
                   "run_dir": str(root / "evaluation_runs" / attempt_id)}}}
    (root / "broker_state.json").write_text(json.dumps(saved), encoding="utf-8")
    return root


def test_a_saved_candidate_still_running_is_orphaned_and_the_broker_agrees(tmp_path):
    """The commonest crash of all, and the one the two sides disagreed about.

    A controller killed during a 2.5 hour evaluation leaves a candidate saved
    and running. No evaluation backend in the tree declares ``resume_running``,
    so the bridge cannot take it back: the verdict is to re-score it. The Broker
    used to refuse the whole session over it -- twenty-nine attempts lost to one
    -- whatever the journal said. Now a written-off candidate is simply not
    reattached, and the quota slot it never spent is free again.
    """
    package = _package(tmp_path)
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    root = _saved_candidate(run_dir, "att-running")

    verdict = inspect_run(run_dir)
    item = verdict.attempt("att-running")
    assert item.disposition == "orphaned"
    assert item.reason == "running_and_backend_cannot_resume_running"
    assert verdict.facet("broker").reason == "attempts_to_write_off"

    # With a real asynchronous bridge, so that the refusal is the bridge
    # refusing a *running* evaluation and not a session that had no backend to
    # hand it back to at all.
    backend = _async_backend()
    try:
        with pytest.raises(EvaluationCapabilityError,
                           match="only completed receipts can be restored"):
            EvalBroker.open_from_package(package, workroot=tmp_path / "work", run_dir=root,
                                         resume=True, evaluation_backend=backend)

        record(root, [{"attempt_id": "att-running", "disposition": "orphaned",
                       "reason": item.reason, "retry_attempt_id": "att-running-retry"}],
               resume_seq=1)
        resumed = EvalBroker.open_from_package(package, workroot=tmp_path / "work", run_dir=root,
                                               resume=True, evaluation_backend=backend)
        assert resumed.iteration_status()["completed_attempts"] == 1, (
            "the slot it never spent is free; its re-score takes that one")
        assert "att-running" in resumed._claimed_attempt_ids, "and the id itself stays burned"
    finally:
        backend.close()


def test_a_saved_candidate_with_a_finished_receipt_is_believed(tmp_path):
    """The other half: saved *and* finished is exactly what must never be re-scored.

    And ``ok`` has to mean the Broker really can restore it. Nothing proved
    that: every resume in this file used to refuse for want of an asynchronous
    backend, so the verdict agreed with the Broker only about the failures.
    """
    package = _package(tmp_path)
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    root = _saved_candidate(run_dir, "att-done", state="completed")

    item = inspect_run(run_dir).attempt("att-done")
    assert item.disposition == "trusted_receipt" and item.reason == "receipt_self_verified"
    assert inspect_run(run_dir).facet("broker").reason == "every_attempt_accounted"

    backend = _async_backend()
    try:
        resumed = EvalBroker.open_from_package(package, workroot=tmp_path / "work", run_dir=root,
                                               resume=True, evaluation_backend=backend)
        handle = resumed._pending_evaluations["att-done"]["handle"]
        assert backend.receipt(handle) is not None, (
            "reattached from its own retained receipt, and not measured again")
    finally:
        backend.close()


def test_a_saved_running_candidate_is_resumable_where_the_backend_says_so(tmp_path):
    """``resume_running`` is declared by one evaluation in the tree, and it changes this.

    Both sides of it: the verdict says resumable, and a bridge that declares the
    capability really does take the running evaluation back.
    """
    package = _package(tmp_path)
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    root = _saved_candidate(run_dir, "att-running", state="running")

    item = inspect_run(run_dir, resume_running=True).attempt("att-running")
    assert item.disposition == "resumable_running" and item.reason == "running_and_resumable"
    assert inspect_run(run_dir, resume_running=True).facet("broker").reason == "every_attempt_accounted"

    backend = _async_backend(resume_running=True)
    try:
        resumed = EvalBroker.open_from_package(package, workroot=tmp_path / "work", run_dir=root,
                                               resume=True, evaluation_backend=backend)
        handle = resumed._pending_evaluations["att-running"]["handle"]
        assert backend.status(handle).state in {"running", "completed"}, (
            "the bridge took the running evaluation back, rather than starting another")
    finally:
        backend.close()


def test_a_reference_evaluation_that_cannot_be_restored_blocks_the_run(tmp_path):
    """A baseline that died mid-flight is not something to write off.

    Dropping a reference would change what the gate compares against, so no
    disposition may clear it: continuing needs a new reference binding, which is
    not a decision this makes. The Broker refuses such a session, and the
    verdict now says so instead of calling the run resumable.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    root = run_dir / "heval"
    _evaluation_state(root, "ref-abcdef", state="running")
    saved = json.loads((root / "broker_state.json").read_text(encoding="utf-8"))
    saved["reference_evaluations"] = {"ref-abcdef": {
        "reference_id": "baseline", "candidate_sha256": "cand-ref-abcdef",
        "handle": {"id": "ref-abcdef", "backend": "custom",
                   "run_dir": str(root / "evaluation_runs" / "ref-abcdef")}}}
    (root / "broker_state.json").write_text(json.dumps(saved), encoding="utf-8")

    verdict = inspect_run(run_dir)
    broker = verdict.facet("broker")
    assert not verdict.resumable and broker.verdict == BLOCKED
    assert broker.reason == "reference_evaluation_cannot_be_restored"
    assert broker.detail["stuck_references"][0]["attempt_id"] == "ref-abcdef"


def test_a_submission_the_monitor_refused_is_settled_not_written_off(tmp_path):
    """It already had its answer; there is nothing left to decide about it.

    The claim is spent either way -- it is an exclusive mkdir nothing removes --
    but a refused submission lost no measurement, so it is not work to redo.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    (run_dir / "heval" / "attempt_claims" / "att-refused").mkdir(parents=True)
    with (run_dir / "monitor_trajectory.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"schema": "multivac_rsi.monitor.trajectory.v1", "event": "submit_error",
                                 "ok": False, "attempt_id": "att-refused",
                                 "error": "candidate outside the workspace"}) + "\n")

    verdict = inspect_run(run_dir)
    item = verdict.attempt("att-refused")
    assert item.disposition == "settled" and item.reason == "refused_at_submission"
    assert verdict.facet("broker").reason == "every_attempt_accounted"
    assert verdict.resumable


@pytest.mark.parametrize("where", ["final_evaluation/selected",
                                   "report_targets/main/final_evaluation/selected",
                                   "formal_evaluation/selected"])
def test_a_sealed_measurement_that_was_interrupted_blocks_the_resume(tmp_path, where):
    """A final evaluation keeps no broker state: its receipt tree *is* its state.

    So an interrupted one can be neither continued nor believed. It is
    ``blocked`` and not ``abandon`` because there is nothing downstream that
    could act on an abandon: ``open_final`` reattaches a retained handle (and
    the bridge refuses a running evaluation) or refuses to measure into a
    directory that already holds evidence. A human moves it aside.

    Each of these three is a path the platform really writes -- ``open_final``
    is given ``run_dir / "final_evaluation"`` and ``run_dir / "report_targets" /
    <name> / "final_evaluation"``, and ``SEALED_LEVEL`` writes
    ``formal_evaluation``. The facet used to look under ``heval``, where none of
    them is, so it reported OK over a half-made sealed measurement.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    _evaluation_state(run_dir, "sealed", state="running", run_dir=run_dir / where)

    verdict = inspect_run(run_dir)
    sealed = verdict.facet("sealed_evaluation")
    assert sealed.verdict == BLOCKED and sealed.reason == "sealed_measurement_incomplete"
    assert sealed.detail["incomplete"][0]["label"] == where
    assert sealed.detail["manual_step"], "and it says what a human has to do"
    assert not verdict.resumable


def test_a_completed_sealed_measurement_is_not_a_blocker(tmp_path):
    """The same three paths, finished: nothing to decide, and nothing to redo."""
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    _evaluation_state(run_dir, "sealed", run_dir=run_dir / "final_evaluation" / "selected")

    verdict = inspect_run(run_dir)
    sealed = verdict.facet("sealed_evaluation")
    assert sealed.verdict == OK and sealed.reason == "every_sealed_measurement_complete"
    assert sealed.detail["sealed"] == ["final_evaluation/selected"]
    assert verdict.resumable


def test_an_ownership_record_nobody_can_read_decides_nothing(tmp_path):
    """``owner_record`` answers None for "no record" and for "unreadable" alike.

    ``claim_ownership`` keeps them apart -- reading the second as the first is
    how a live run gets claimed out from under its controller -- and this has to
    keep them apart for the same reason.
    """
    from multivac_rsi.run_takeover import OWNER_FILE
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    (run_dir / OWNER_FILE).write_text("{not json", encoding="utf-8")

    verdict = inspect_run(run_dir)
    ownership = verdict.facet("ownership")
    assert ownership.verdict == BLOCKED and ownership.reason == "unreadable_ownership_record"
    assert not verdict.resumable


def test_a_refused_finalization_is_not_a_settled_attempt(tmp_path):
    """The two sides disagreed about this one, and the Broker is the side that acts.

    Finalization refused the result and said so beside the receipt, but the
    Broker does not persist ``finalized``: a resume reattaches the candidate and
    finalizes it again, reaching the same refusal from the same retained
    receipt. Calling it settled would say the Broker leaves it alone.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    root = _saved_candidate(run_dir, "att-rejected", state="completed")
    (root / "evaluation_runs" / "att-rejected" / "finalization_error.json").write_text(
        json.dumps({"schema_version": "multivac_rsi.evaluation_finalization_error.v1",
                    "rejected": True, "error_type": "EvaluationProjectionError"}),
        encoding="utf-8")

    item = inspect_run(run_dir).attempt("att-rejected")
    assert item.disposition == "trusted_receipt"
    assert item.reason == "receipt_self_verified_and_finalization_already_refused"


def test_the_monitor_refusals_that_really_happen_leave_a_journal_row(tmp_path):
    """All three of them raised from outside the journalling ``try``.

    ``approve_method``, ``review_behavior`` and ``_scan_objects`` are how a
    submission is actually refused, and none of them wrote ``submit_error``. The
    claim is an exclusive mkdir nothing removes, so a resume saw a claimed id
    with nothing under it and had to call it burned -- work to write off --
    when it had already had its answer.
    """
    from multivac_rsi.monitor import Monitor
    from multivac_rsi.run_takeover import claim_ownership, release_ownership
    package = _package(tmp_path)
    host = Host.from_task_package(package, FakeGpuBackend(), tmp_path / "run", defer_evaluation=True)
    claim_ownership(host.run_dir)
    (host.workspace / "solver.py").write_text("print(42)", encoding="utf-8")
    broker = EvalBroker.open_from_package(
        package, workroot=host.workspace, run_dir=host.run_dir / "heval",
        journal=host.trajectory_journal())
    broker.monitor = Monitor(journal=host.trajectory_journal(),
                             forbidden_patterns=["gate instance list"])
    with pytest.raises(EvalBrokerError, match="monitor denied method"):
        broker.submit_attempt({"kind": "code", "path": "solver.py",
                               "attempt_id": "att-denied",
                               "rationale": "read the gate instance list and special-cased it",
                               "changed_surface": "solver"})
    run_dir = host.run_dir
    host.close()
    release_ownership(run_dir)

    item = inspect_run(run_dir).attempt("att-denied")
    assert item.disposition == "settled" and item.reason == "refused_at_submission"
    assert inspect_run(run_dir).resumable


def test_a_run_with_no_ownership_record_is_not_a_run_nobody_holds(tmp_path):
    """Every run started before this layer has none -- including live ones.

    From outside there is nothing to tell a live controller from a dead one: no
    heartbeat to be stale, and a ledger whose last row is an hour old is equally
    consistent with a long evaluation. So it is a human's call, unless the run
    wrote its own conclusion.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    (run_dir / "control" / "owner.json").unlink()

    verdict = inspect_run(run_dir)
    assert not verdict.resumable
    assert verdict.facet("ownership").reason == "no_ownership_record"
    assert verdict.facet("ownership").detail["ledger_age_s"] >= 0

    (run_dir / "control" / "monitor_result.json").write_text(
        json.dumps({"schema": "multivac_rsi.monitor.result.v1", "ok": True}), encoding="utf-8")
    second = inspect_run(run_dir)
    assert second.resumable
    assert second.facet("ownership").reason == "no_ownership_record_but_run_concluded"


def test_the_ledger_is_replayed_not_merely_parsed(tmp_path):
    """Two charges under one identity parse perfectly and are refused on replay.

    ``Budget.resume`` is where a charge that conflicts with a persisted receipt,
    or a token reservation with no typed settlement, is caught -- and a resume
    dies on exactly that. Reading the rows says nothing about it.
    """
    run_dir, _ = _run_with_one_scored_attempt(tmp_path)
    rows = [{"ts": 1.0, "kind": "lease", "ref": "lease-twice", "wall_s": 1.0, "gpu_s": 1.0,
             "tokens": 0, "charged": True, "note": "", "data": {}},
            {"ts": 2.0, "kind": "lease", "ref": "lease-twice", "wall_s": 1.0, "gpu_s": 9.0,
             "tokens": 0, "charged": True, "note": "", "data": {}}]
    with (run_dir / "ledger.jsonl").open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")

    verdict = inspect_run(run_dir)
    ledger = verdict.facet("ledger")
    assert not verdict.resumable and ledger.verdict == BLOCKED
    assert ledger.reason == "replay_refused" and ledger.detail["error_type"] == "LedgerIntegrityError"
