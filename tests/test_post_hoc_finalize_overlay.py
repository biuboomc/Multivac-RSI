"""Where a post-hoc finalize writes: an overlay, and one pointer into the run.

The run directory this reads is finished evidence. It holds the attempts that
were billed, the receipts that were validated, the ledger they were charged
against and the trajectory that records all of it, and a finalize performed
after the fact must not be able to rewrite any of that -- not by overwriting a
file and not by appending a row. So the post-hoc Host is given a *different*
run directory: an overlay under the original run, with the inputs the online
code reads copied into it. The online code then writes its journal, its
receipts, its promotion and its result where it always does, relative to the
run directory it was given, and every one of those lands in the overlay.

What the original run gets is one file that did not exist before,
``control/finalized_after_the_fact.json``, pointing at the overlay. The tests
below pin exactly that: after preparing an overlay and recording a result, the
only new paths in the run are the overlay and that pointer, and the four
documents that carry the run's own evidence have the same sha256 they had
before.

An input the overlay does not hold is a named refusal, never a read of the
original directory. That is the difference between an overlay and a
half-overlay: a path that silently falls back would let the online code open
the original gate state and write its selection into it.
"""
import hashlib
import json
import types
from pathlib import Path

import pytest

from multivac_rsi import post_hoc_finalize as post_hoc
from multivac_rsi.run_config import _initial_run_dir_available
from test_post_hoc_finalize_admission import authorized, launch_not_checked, write_run

EVIDENCE = ("control/result.json", "heval/broker_state.json", "loop/summary.json",
            "control/run_config.json")


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths_of(root):
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}


def outside(root, overlay, paths):
    """``paths`` that are not inside the overlay -- by path component, not by text.

    ``s1.provenance.json`` starts with ``s1`` as a string and is not in it.
    """
    inside = str(overlay.path.relative_to(root)) + "/"
    return {path for path in paths if not path.startswith(inside)}


def test_the_overlay_is_a_run_directory_of_its_own_inside_the_run(tmp_path):
    run = write_run(tmp_path / "acc11o")
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="20261127T040000Z")
    assert overlay.path == run.joinpath(*post_hoc.OVERLAY_ROOT) / "20261127T040000Z"
    assert overlay.run_dir == overlay.path
    assert overlay.path.is_dir()


def launch_check(overlay):
    """The online launch check itself, on the overlay: it reads these two fields."""
    return _initial_run_dir_available(
        types.SimpleNamespace(run_dir=overlay.path, source_path=overlay.launch))


def test_the_prepared_overlay_is_a_directory_the_online_launch_check_allows(tmp_path):
    """The narrow path goes through that refusal, not around it.

    ``_initial_run_dir_available`` allows exactly one shape beside an ownership
    claim: ``source_path`` is ``run_dir/launch.json`` and every entry is one of
    ``launch.json``, ``controller.stdout.log``, ``controller.stderr.log``, each
    a plain file. So the overlay is left holding that one file and nothing
    else, and this asserts it with the real function rather than by restating
    its rule.
    """
    run = write_run(tmp_path / "acc11o")
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="s1")
    assert [path.name for path in sorted(overlay.path.iterdir())] == [post_hoc.LAUNCH_FILE]
    assert launch_check(overlay) is True


def test_the_gate_state_is_staged_after_that_check_and_not_before(tmp_path):
    """The ordering is load-bearing: ``heval/`` present at launch time is refused.

    This is why :func:`stage` is separate from :func:`prepare` -- not style. If
    a later change copies the gate state while preparing, this fails.
    """
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="s1")
    staged = post_hoc.stage(admission, overlay)
    assert [path.relative_to(overlay.path) for path in staged.staged] == [
        Path(*relative) for relative in post_hoc.STAGED_INPUTS + post_hoc.STAGED_IF_PRESENT
        if relative in post_hoc.STAGED_INPUTS or run.joinpath(*relative).exists()]
    assert launch_check(staged) is False
    # The gate's state is a copy -- the selection the finalize designates
    # rewrites `broker_state.json`, and it must rewrite the copy. The copy is
    # the original with two kinds of path moved to where the bytes now are and
    # nothing else, which is what `staged.json` records.
    original = json.loads(run.joinpath(*post_hoc.GATE_STATE_PATH).read_text(encoding="utf-8"))
    copied = json.loads(overlay.path.joinpath(*post_hoc.GATE_STATE_PATH)
                        .read_text(encoding="utf-8"))
    here, there = str(run.resolve()), str(overlay.path.resolve())
    assert json.dumps(copied, sort_keys=True).replace(there, here) == json.dumps(
        original, sort_keys=True)
    record = json.loads((overlay.path / "staged.json").read_text(encoding="utf-8"))
    assert record["gate_state_sha256_original"] == admission.gate_state_sha256
    assert record["moved_paths"] == staged.moved


def test_provenance_sits_beside_the_overlay_and_not_inside_it(tmp_path):
    run = write_run(tmp_path / "acc11o")
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="s1")
    assert overlay.provenance.parent == overlay.path.parent
    assert overlay.provenance.name == "s1.provenance.json"
    assert launch_check(overlay) is True


def test_an_input_that_cannot_be_staged_is_a_named_refusal(tmp_path, monkeypatch):
    """Never a silent read of the original: that is how a selection reaches real evidence."""
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="s1")
    monkeypatch.setattr(post_hoc, "STAGED_INPUTS",
                        post_hoc.STAGED_INPUTS + (("heval", "heldout_fingerprints.json"),))
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.stage(admission, overlay)
    assert caught.value.reason == "overlay_missing_input"
    assert caught.value.detail["path"] == "heval/heldout_fingerprints.json"


def test_the_copied_configuration_points_at_the_overlay(tmp_path):
    """Whatever the online code resolves against ``run_dir`` lands in the overlay."""
    run = write_run(tmp_path / "acc11o")
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="s1")
    copied = json.loads(overlay.launch.read_text(encoding="utf-8"))
    assert copied["run_dir"] == str(overlay.path)
    original = json.loads((run / "control" / "run_config.json").read_text(encoding="utf-8"))
    assert original["run_dir"] == str(run)


def test_the_provenance_says_what_was_read_and_what_was_authorized(tmp_path):
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="20261127T040000Z")
    document = json.loads(overlay.provenance.read_text(encoding="utf-8"))
    assert document["schema_version"] == post_hoc.PROVENANCE_SCHEMA
    assert document["run_dir"] == str(run) and document["overlay"] == str(overlay.path)
    assert document["launch"] == str(overlay.launch)
    assert document["prepared_at"] == "20261127T040000Z"
    # The ending this finalize will be performed against, from the run's record.
    assert document["original"] == {"ended": True, "stop": "staging_error",
                                    "agent_stop": "not_started", "ok": False,
                                    "failure_stage": "staging",
                                    "loop_stopped": admission.loop_stopped}
    assert document["gate"] == {"attempts": 30, "attempt_floor": 30,
                                "state_sha256": admission.gate_state_sha256,
                                "selected_attempt_id": None}
    assert document["authority_sha256"] == "a" * 64
    assert document["labels"] == list(admission.labels)
    # The three bounds an operator put their name to, and that this is new money.
    assert document["budget"] == {"evaluations": 2, "wall_s": 3600.0, "card_hours": 0.0,
                                  "spent_by": "post_hoc_finalize",
                                  "charged_to_the_original_run": False}
    assert document["platform"]["code_sha256"] or document["platform"]["version"]


def test_preparing_an_overlay_changes_nothing_else_in_the_run(tmp_path):
    run = write_run(tmp_path / "acc11o")
    before = {name: sha256_of(run / name) for name in EVIDENCE}
    paths = paths_of(run)
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="s1")
    assert {name: sha256_of(run / name) for name in EVIDENCE} == before
    # The overlay's own subtree is excluded; provenance sits beside it, and the
    # pointer is the claim `prepare` takes before anything is spent.
    assert outside(run, overlay, paths_of(run) - paths) == {
        str(overlay.provenance.relative_to(run)),
        str(run.joinpath(*post_hoc.POINTER_PATH).relative_to(run))}


def test_recording_the_result_adds_exactly_one_file_to_the_run(tmp_path):
    """One file outside the overlay, over the whole finalize: the pointer.

    `prepare` writes it as the pending claim and `record` rewrites it in place,
    so recording adds no path at all -- it changes the one that is there.
    """
    run = write_run(tmp_path / "acc11o")
    paths_at_start = paths_of(run)
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="s1")
    before = {name: sha256_of(run / name) for name in EVIDENCE}
    paths = paths_of(run)
    # The shape run_from_config returns: the held-out measurement is the
    # finalization's per-label metrics. There is no top-level ``held_out``
    # (that is run_result's summary field); a stand-in that had one is why the
    # pointers of #12 and #14 recorded ``held_out: null``.
    pointer = post_hoc.record(admission, overlay, {
        "ok": False, "stop": "staging_error",
        "task_finalization": {"ok": True, "selected_attempt_id": "att-0007",
                              "selected_by": "host_fallback",
                              "metrics": {"baseline-solver": {"quality": 0.71},
                                          "selected": {"quality": 0.83}}}})
    assert pointer == run.joinpath(*post_hoc.POINTER_PATH)
    assert {name: sha256_of(run / name) for name in EVIDENCE} == before
    assert paths_of(run) - paths == set()
    assert outside(run, overlay, paths_of(run) - paths_at_start) == {
        str(pointer.relative_to(run)), str(overlay.provenance.relative_to(run))}
    document = json.loads(pointer.read_text(encoding="utf-8"))
    assert document["schema_version"] == post_hoc.PROVENANCE_SCHEMA
    assert document["overlay"] == str(overlay.path)
    assert document["selected_attempt_id"] == "att-0007"
    assert document["held_out"] == {"baseline-solver": {"quality": 0.71},
                                    "selected": {"quality": 0.83}}
    assert document["ok"] is True and document["run_ok"] is False


def test_a_second_ask_is_refused_once_the_pointer_is_there(tmp_path):
    """Idempotence: the run's own record says a post-hoc finalize happened."""
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    post_hoc.record(admission, post_hoc.prepare(admission, stamp="s1"), {"ok": True})
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "finalize_already_recorded"
    assert "post-hoc" in str(caught.value)


def test_the_pointer_is_never_overwritten(tmp_path):
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="s1")
    post_hoc.record(admission, overlay, {"ok": True})
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.record(admission, overlay, {"ok": False})
    assert caught.value.reason == "finalize_already_recorded"


def test_two_overlays_cannot_share_a_stamp(tmp_path):
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    post_hoc.prepare(admission, stamp="s1")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.prepare(admission, stamp="s1")
    assert caught.value.reason == "finalize_already_recorded"


def test_the_stamp_defaults_to_the_time_in_utc(tmp_path):
    run = write_run(tmp_path / "acc11o")
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()))
    assert overlay.path.name.endswith("Z") and len(overlay.path.name) == 16


def test_a_dry_run_names_the_overlay_it_would_write_and_not_the_run_s_own_tree(tmp_path, monkeypatch):
    """What an operator reads before they spend: the destination, correctly.

    A dry run that printed `<run>/final_evaluation/<label>` would describe the
    one thing this design promises not to do -- write into the finished run's
    own tree -- and an operator would reasonably refuse on that basis, or worse,
    accept it believing the receipts land there.
    """
    run = write_run(tmp_path / "acc11o")
    launch_not_checked(monkeypatch)
    answer = post_hoc.finalize_after_the_fact(run, budget=authorized(), dry_run=True,
                                              stamp="s1")
    overlay = run.joinpath(*post_hoc.OVERLAY_ROOT) / "s1"
    assert answer["overlay"] == str(overlay)
    assert answer["would_write"] == [str(overlay / post_hoc.FINAL_RECEIPT_ROOT / label)
                                     for label in answer["labels"]]
    assert not any(path.startswith(str(run / post_hoc.FINAL_RECEIPT_ROOT))
                   for path in answer["would_write"])
    # And it is still a dry run: no overlay, no pointer, nothing written.
    assert not run.joinpath(*post_hoc.OVERLAY_ROOT).exists()


def test_without_a_stamp_the_overlay_name_is_shown_as_a_placeholder(tmp_path, monkeypatch):
    """The stamp is taken when the overlay is made, so a dry run cannot know it."""
    run = write_run(tmp_path / "acc11o")
    launch_not_checked(monkeypatch)
    answer = post_hoc.finalize_after_the_fact(run, budget=authorized(), dry_run=True)
    assert answer["overlay"].endswith("/<stamp>")
    assert str(run.joinpath(*post_hoc.OVERLAY_ROOT)) in answer["overlay"]


def test_the_overlay_carries_the_0_card_ceiling_the_gateway_enforces(tmp_path):
    """`card_hours = 0` is enforced through the run's own budget, not recorded beside it."""
    run = write_run(tmp_path / "acc11o")
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="s1")
    launch = json.loads(overlay.launch.read_text(encoding="utf-8"))
    assert launch["task_setup"]["options"]["overrides"]["budget"]["max_gpu_per_lease"] == 0
    provenance = json.loads(overlay.provenance.read_text(encoding="utf-8"))
    assert provenance["budget_ceiling_written"] == {"max_gpu_per_lease": 0}
    # And only the overlay's copy: the run's own configuration is untouched.
    original = json.loads((run / "control/run_config.json").read_text(encoding="utf-8"))
    assert "budget" not in original["task_setup"]["options"].get("overrides", {})


def test_the_ceiling_tightens_a_budget_the_run_already_overrode(tmp_path):
    run = write_run(tmp_path / "acc11o")
    config = run / "control/run_config.json"
    document = json.loads(config.read_text(encoding="utf-8"))
    document["task_setup"]["options"]["overrides"] = {"budget": {"max_gpu_per_lease": 2,
                                                                 "wall_s": 999}}
    config.write_text(json.dumps(document), encoding="utf-8")
    overlay = post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="s1")
    budget = json.loads(overlay.launch.read_text(encoding="utf-8"))[
        "task_setup"]["options"]["overrides"]["budget"]
    assert budget == {"max_gpu_per_lease": 0, "wall_s": 999}


def test_a_gate_state_that_changed_after_admission_is_not_staged(tmp_path):
    """Admission digests the state; staging copies it later. They must be the same bytes."""
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="s1")
    state = run / "heval" / "broker_state.json"
    state.write_text(state.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.stage(admission, overlay)
    assert caught.value.reason == "gate_state_changed"
    assert caught.value.detail["admitted"] == admission.gate_state_sha256
    assert not (overlay.path / "staged.json").exists()


def test_only_paths_inside_the_run_are_moved_and_a_sibling_is_not(tmp_path):
    """`<run>-backup/...` starts with the run's name and is not inside it."""
    run = (tmp_path / "acc11o").resolve()
    overlay = run / "control" / "finalize_after_the_fact" / "s1"
    (overlay / "heval").mkdir(parents=True)
    inside = str(run / "heval" / "frozen_candidates" / "att-0001")
    sibling = str(tmp_path.resolve() / "acc11o-backup" / "heval" / "frozen_candidates" / "att-0002")
    (overlay / "heval" / "broker_state.json").write_text(json.dumps({
        "references": {"initial": {"path": sibling}},
        "history": [{"candidate_ref": {"frozen_path": inside}},
                     {"candidate_ref": {"frozen_path": sibling}}],
    }), encoding="utf-8")
    counts = post_hoc._move_staged_paths(run, overlay)
    document = json.loads((overlay / "heval" / "broker_state.json").read_text(encoding="utf-8"))
    assert counts == {"history": 1}
    assert document["references"]["initial"]["path"] == sibling
    assert document["history"][0]["candidate_ref"]["frozen_path"] == str(
        overlay.resolve() / "heval" / "frozen_candidates" / "att-0001")
    assert document["history"][1]["candidate_ref"]["frozen_path"] == sibling


def _pointer(run):
    return json.loads(run.joinpath(*post_hoc.POINTER_PATH).read_text(encoding="utf-8"))


def test_prepare_claims_the_run_before_anything_is_spent(tmp_path):
    """Two finalizes started together: the second is refused at `prepare`, not at `record`."""
    run = write_run(tmp_path / "acc11o")
    first = post_hoc.admit(run, budget=authorized())
    second = post_hoc.admit(run, budget=authorized())  # both admit: admission takes nothing
    overlay = post_hoc.prepare(first, stamp="s1")
    assert _pointer(run) == {"schema_version": post_hoc.PROVENANCE_SCHEMA, "state": "pending",
                             "overlay": str(overlay.path), "prepared_at": "s1"}
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.prepare(second, stamp="s2")
    assert caught.value.reason == "finalize_already_recorded"
    assert caught.value.detail["state"] == "pending"
    # Refused before its overlay existed: nothing of the second was made.
    assert sorted(p.name for p in run.joinpath(*post_hoc.OVERLAY_ROOT).iterdir()
                  if p.is_dir()) == ["s1"]


def test_record_turns_the_claim_into_the_finalize_s_record(tmp_path):
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="s1")
    post_hoc.record(admission, overlay, {"ok": False, "task_finalization": {"ok": True}})
    pointer = _pointer(run)
    assert pointer["state"] == "finalized" and pointer["ok"] is True
    assert pointer["overlay"] == str(overlay.path)
    assert not run.joinpath(*post_hoc.POINTER_PATH[:-1],
                            post_hoc.POINTER_PATH[-1] + ".writing").exists()


def test_record_refuses_a_claim_that_is_not_its_own(tmp_path):
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    overlay = post_hoc.prepare(admission, stamp="s1")
    stranger = post_hoc.Overlay(path=overlay.path.parent / "s9", run_dir=run,
                                launch=overlay.launch, provenance=overlay.provenance,
                                staged=(), moved={})
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.record(admission, stranger, {"ok": True})
    assert caught.value.reason == "finalize_already_recorded"
    assert _pointer(run)["state"] == "pending"


def test_a_finalize_that_fails_leaves_a_failed_claim_that_keeps_refusing(tmp_path, monkeypatch):
    """It may have spent evaluations; the next ask is told so, not let through."""
    import multivac_rsi.run_config as run_config
    run = write_run(tmp_path / "acc11o")
    launch_not_checked(monkeypatch)
    monkeypatch.setattr(run_config.RunConfig, "load", classmethod(lambda cls, path: object()))

    def broken(*args, **kwargs):
        raise RuntimeError("the evaluator lease never became ready")

    monkeypatch.setattr(run_config, "run_from_config", broken)
    with pytest.raises(RuntimeError):
        post_hoc.finalize_after_the_fact(run, budget=authorized(), stamp="s1")
    pointer = _pointer(run)
    assert pointer["state"] == "failed"
    assert "never became ready" in pointer["error"]
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.admit(run, budget=authorized())
    assert caught.value.reason == "finalize_already_recorded"
    assert caught.value.detail["state"] == "failed"
    assert "may have spent evaluations" in str(caught.value)


def test_a_prepare_refused_after_its_claim_gives_the_claim_up(tmp_path):
    """A reused stamp: nothing was spent, so the pointer must not say it might have been."""
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    existing = run.joinpath(*post_hoc.OVERLAY_ROOT) / "s1"
    existing.mkdir(parents=True)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.prepare(admission, stamp="s1")
    assert caught.value.reason == "finalize_already_recorded"
    assert not run.joinpath(*post_hoc.POINTER_PATH).exists()
    assert existing.is_dir()  # what was there before is not this prepare's to remove
    # And the run can be finalized afterwards under another name.
    assert post_hoc.prepare(post_hoc.admit(run, budget=authorized()), stamp="s2").path.is_dir()


def test_a_prepare_that_cannot_read_the_configuration_leaves_nothing_behind(tmp_path):
    run = write_run(tmp_path / "acc11o")
    admission = post_hoc.admit(run, budget=authorized())
    (run / "control" / "run_config.json").unlink()
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.prepare(admission, stamp="s1")
    assert caught.value.reason == "overlay_missing_input"
    assert not run.joinpath(*post_hoc.POINTER_PATH).exists()
    assert not (run.joinpath(*post_hoc.OVERLAY_ROOT) / "s1").exists()


def test_an_unobserved_evaluation_is_staged_and_restores_from_its_receipt(tmp_path):
    """#12's fourth finalize: "saved reference handle is outside this run".

    #12 ended with two evaluations ``completed`` in their own backend state and
    never observed by the gate, so the saved state still holds their handles,
    naming the original run. Restoring the gate on the overlay reattaches each
    one through the evaluation backend, which reads the receipt back from
    ``<handle.run_dir>/backend_state.json`` -- a document that names its own
    folder and is sealed with a digest over itself. The backend here is the
    platform's own, writing that document the way #12's did; the restore is the
    same bridge reading it back on the staged copy, with the evaluator gone so
    nothing can be run again.
    """
    import sys
    from multivac_rsi.evaluation_backend import (EvaluationCapabilities, EvaluationHandle,
                                                 ThreadedEvaluationBackend)
    from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter
    run = (tmp_path / "acc11o").resolve()
    (run / "heval" / "frozen_candidates").mkdir(parents=True)
    script = tmp_path / "evaluate.py"
    script.write_text("import json,sys; json.dump({'metrics': {'score': 0.8}},open(sys.argv[2],'w'))",
                      encoding="utf-8")
    candidate = tmp_path / "candidate"
    candidate.write_text("solver", encoding="utf-8")
    target = {"adapter": "command", "modality": "llm", "candidate_kind": "code", "feedback": "aggregate",
              "metrics": [{"id": "score"}], "evaluator_runtime": {"fingerprint": "eval@sha256:test"}}
    caps = EvaluationCapabilities(name="command", modalities=frozenset({"llm"}),
                                  candidate_kinds=frozenset({"code"}))

    def factory(_target):
        return CommandEvaluationAdapter("command", (sys.executable, str(script), "{candidate}", "{receipt}"),
                                        "eval@sha256:test")
    first = ThreadedEvaluationBackend(factory, caps)
    try:
        handle = first.evaluate(candidate, target, run_dir=run / "heval" / "evaluation_runs" / "att-0031")
        first.wait(handle, timeout_s=5)
    finally:
        first.close()
    backend_state = run / "heval" / "evaluation_runs" / "att-0031" / "backend_state.json"
    original_bytes = backend_state.read_bytes()
    (run / "heval" / "broker_state.json").write_text(json.dumps({
        "reference_evaluations": {},
        "candidate_evaluations": {"att-0031": {"handle": {
            "id": handle.id, "backend": handle.backend, "run_dir": str(handle.run_dir)}}},
        "history": []}), encoding="utf-8")
    overlay = run / "control" / "finalize_after_the_fact" / "s1"
    overlay.mkdir(parents=True)

    post_hoc.stage_tree(run, overlay)

    state = json.loads((overlay / "heval" / "broker_state.json").read_text(encoding="utf-8"))
    moved = state["candidate_evaluations"]["att-0031"]["handle"]["run_dir"]
    assert moved == str(overlay / "heval" / "evaluation_runs" / "att-0031")
    script.unlink()  # restoring must not run the evaluator again
    resumed = ThreadedEvaluationBackend(factory, caps)
    try:
        staged = EvaluationHandle(handle.id, handle.backend, Path(moved))
        assert resumed.resume(staged) == staged
        assert resumed.receipt(staged).metrics == {"score": 0.8}
    finally:
        resumed.close()
    # The run's own folder is byte for byte what it was; the copy was resealed,
    # and staged.json says so with both digests.
    assert backend_state.read_bytes() == original_bytes
    record = json.loads((overlay / "staged.json").read_text(encoding="utf-8"))
    row = record["pending_evaluations_resealed"]["att-0031"]
    assert row["sha256_original"] == json.loads(original_bytes)["sha256"]
    assert row["sha256_staged"] != row["sha256_original"]
    # What moved, by name: the folder and the receipt, nothing of the target.
    assert sorted(row["moved_pointers"]) == ["/receipt/artifact", "/run_dir"]


def test_an_unobserved_evaluation_whose_target_names_the_run_is_refused(tmp_path):
    """Its target is the identity the receipt was measured under: it is not moved."""
    from multivac_rsi.evaluation_backend import evaluation_state_digest
    run = (tmp_path / "acc11o").resolve()
    (run / "heval" / "frozen_candidates").mkdir(parents=True)
    folder = run / "heval" / "evaluation_runs" / "att-0031"
    folder.mkdir(parents=True)
    document = {"run_dir": str(folder), "state": "completed",
                "target": {"adapter": "command", "data": str(run / "inputs")}}
    document["sha256"] = evaluation_state_digest(document)
    (folder / "backend_state.json").write_text(json.dumps(document), encoding="utf-8")
    (run / "heval" / "broker_state.json").write_text(json.dumps({
        "reference_evaluations": {},
        "candidate_evaluations": {"att-0031": {"handle": {"id": "e", "backend": "command",
                                                          "run_dir": str(folder)}}},
        "history": []}), encoding="utf-8")
    overlay = run / "control" / "finalize_after_the_fact" / "s1"
    overlay.mkdir(parents=True)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.stage_tree(run, overlay)
    assert caught.value.reason == "evaluation_target_names_the_run"
    assert caught.value.detail["pointers"] == ["/target/data"]
