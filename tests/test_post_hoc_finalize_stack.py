"""A layer stack finalized after the fact: the lower run, not the upper layer.

`acc12g-1125a` is the shape. The upper layer bills no attempt of its own, so
its gate state carries no history and the admission gate refuses it by name --
which is right: there is nothing there to designate. The lower run is where the
thirty attempts, the scores and the frozen candidates are, and it is what this
finalizes.

What the upper layer would conclude once its lower run has a held-out number is
deliberately not decided here. That run recorded `accepted: base` when the lower
run had not finished; whether finalizing it afterwards changes the stack's
verdict is a question about what the number means. So the refusal is reported
and the stack's own record is left alone.
"""
import pytest

from multivac_rsi import post_hoc_finalize as post_hoc
from test_post_hoc_finalize_admission import authorized, write_run


def test_the_lower_run_is_what_gets_finalized(tmp_path, monkeypatch):
    run = write_run(tmp_path / "acc12g", layered=True, children=["l001-43f9d4"])
    # The upper layer bills nothing of its own, as a real one does not.
    state = run / "heval" / "broker_state.json"
    state.write_text(state.read_text(encoding="utf-8").replace(
        '"history":', '"history_was":').replace('"scores":', '"history": [], "scores":'),
        encoding="utf-8")

    performed = []
    monkeypatch.setattr(post_hoc, "finalize_after_the_fact",
                        lambda child, **kwargs: performed.append(child) or {"ok": True})
    answer = post_hoc.finalize_stack_after_the_fact(run, budget=authorized())
    assert [path.parent.name for path in performed] == ["l001-43f9d4"]
    assert answer["upper_layer"]["refused"] == "gate_state_missing"
    assert answer["upper_layer"]["attempted"] is False


def test_a_lower_run_that_cannot_be_finalized_is_named_and_not_attempted(tmp_path, monkeypatch):
    run = write_run(tmp_path / "acc12g", layered=True, children=["l001-43f9d4"])
    child = run / "children" / "l001-43f9d4" / "run"
    summary = child / "loop" / "summary.json"
    import json
    document = json.loads(summary.read_text(encoding="utf-8"))
    document["failure"] = {"stage": "lap", "round": 10}
    summary.write_text(json.dumps(document), encoding="utf-8")

    monkeypatch.setattr(post_hoc, "finalize_after_the_fact",
                        lambda child, **kwargs: pytest.fail("must not be attempted"))
    answer = post_hoc.finalize_stack_after_the_fact(run, budget=authorized())
    assert answer["refused"][str(child)] == "loop_did_not_close"
    assert answer["finalized"] == {}


def test_two_finalizable_lower_runs_need_two_authorizations(tmp_path, monkeypatch):
    run = write_run(tmp_path / "acc12g", layered=True,
                    children=["l000-aaaaaa", "l001-bbbbbb"])
    monkeypatch.setattr(post_hoc, "finalize_after_the_fact",
                        lambda child, **kwargs: pytest.fail("must not spend twice"))
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.finalize_stack_after_the_fact(run, budget=authorized())
    assert caught.value.reason == "post_hoc_budget_not_authorized"
    assert len(caught.value.detail["runs"]) == 2


def test_the_children_are_the_ones_the_run_recorded_in_order(tmp_path):
    run = write_run(tmp_path / "acc12g", layered=True,
                    children=["l001-second", "l000-first"])
    assert [path.parent.name for path in post_hoc.children_of(run)] == [
        "l000-first", "l001-second"]
    assert post_hoc.children_of(tmp_path / "nothing-here") == ()


def test_a_lower_run_that_cannot_be_judged_now_refuses_the_whole_stack(tmp_path, monkeypatch):
    """Still running is not "not a candidate": the authorization must not move to a sibling."""
    run = write_run(tmp_path / "acc12g", layered=True,
                    children=["l000-running", "l001-finished"])
    write_run(run / "children" / "l000-running" / "run", ended=False)
    monkeypatch.setattr(post_hoc, "finalize_after_the_fact",
                        lambda child, **kwargs: pytest.fail("must not spend on the sibling"))
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.finalize_stack_after_the_fact(run, budget=authorized())
    assert caught.value.reason == "run_is_not_ended"
    assert list(caught.value.detail["runs"]) == [
        str(run / "children" / "l000-running" / "run")]


def test_a_lower_run_that_is_not_a_candidate_leaves_its_sibling_to_be_finalized(tmp_path,
                                                                                  monkeypatch):
    run = write_run(tmp_path / "acc12g", layered=True,
                    children=["l000-done", "l001-finished"])
    done = run / "children" / "l000-done" / "run"
    done.joinpath(*post_hoc.POINTER_PATH).write_text("{}", encoding="utf-8")
    performed = []
    monkeypatch.setattr(post_hoc, "finalize_after_the_fact",
                        lambda child, **kwargs: performed.append(child) or {"ok": True})
    answer = post_hoc.finalize_stack_after_the_fact(run, budget=authorized())
    assert [path.parent.name for path in performed] == ["l001-finished"]
    assert answer["refused"] == {str(done): "finalize_already_recorded"}


def test_the_upper_layer_s_answer_carries_a_reason_code_either_way(tmp_path, monkeypatch):
    run = write_run(tmp_path / "acc12g", layered=True, children=["l001-43f9d4"])
    monkeypatch.setattr(post_hoc, "finalize_after_the_fact", lambda child, **kwargs: {"ok": True})
    # This fixture's upper layer has a gate history, so it admits.
    answer = post_hoc.finalize_stack_after_the_fact(run, budget=authorized())
    assert answer["upper_layer"]["reason"] == "conclusion_is_a_decision"
    assert answer["upper_layer"]["attempted"] is False


def test_the_classes_are_drawn_from_the_registry():
    assert set(post_hoc.NOT_A_CANDIDATE) < set(post_hoc.REFUSALS)
