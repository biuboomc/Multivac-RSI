"""What a trajectory entry is about, decided once for every console.

The three consoles must not each decide this. A run that reads one way in the
terminal console and another way in the web console is a run whose record
depends on where it was opened.
"""

from __future__ import annotations

from multivac_rsi.run_facts import FIELD_CHARS, NOTABLE, highlights


def test_an_agents_own_words_come_before_its_identifiers():
    """Measured from a real ``method`` row of ``ac001-val-gepa-20261106a``."""
    pairs = highlights({
        "quiet": False, "event": "method", "ok": True,
        "attempt_id": "probe-c22554cd3e/0", "kind": "solver_program",
        "path": "gepa-candidate-r2", "decision": "allow",
        "declared": "GEPA pre-promotion filter: the child's figure on each instance"})
    assert [name for name, _ in pairs] == [
        "declared", "decision", "kind", "path", "attempt_id"]
    assert pairs[0][1].startswith("GEPA pre-promotion filter")


def test_a_score_is_rendered_without_losing_a_digit():
    pairs = dict(highlights({"quiet": False, "event": "submit", "ok": True,
                             "aggregate": 1.4728758176399233}))
    assert pairs["aggregate"] == "1.4728758176399233"


def test_a_metrics_mapping_is_spelled_out_rather_than_dumped_as_json():
    pairs = dict(highlights({
        "quiet": False, "event": "final_evaluation_completed", "ok": True,
        "metrics": {"mean_lut_ratio": 1.9255725086499347, "feasible_rate": 1.0}}))
    assert pairs["metrics"] == "mean_lut_ratio=1.9255725086499347, feasible_rate=1.0"


def test_a_field_nothing_emits_is_not_invented():
    assert highlights({"quiet": False, "event": "describe", "ok": True}) == []
    assert "aggregate" not in dict(highlights(
        {"quiet": False, "event": "eval.status", "ok": True}))


def test_a_failed_row_says_so_even_when_it_carries_nothing_else():
    assert highlights({"quiet": False, "event": "layer.describe", "ok": False}) == [
        ("ok", "false")]


def test_a_failed_row_that_carries_its_error_does_not_also_say_ok_false():
    pairs = highlights({"quiet": False, "event": "eval.submit_attempt", "ok": False,
                        "error": "the attempt was refused"})
    assert pairs == [("error", "the attempt was refused")]


def test_a_collapsed_wait_reports_how_long_it_waited_and_on_what():
    pairs = highlights({"quiet": True, "count": 313, "span_s": 14040.0,
                        "kinds": {"layer.await": 300, "layer.turn_end": 13}})
    assert pairs[0] == ("waited", "313x")
    assert pairs[1][0] == "over"
    assert dict(pairs)["on"] == "layer.await, layer.turn_end"


def test_a_wait_with_an_unreadable_span_still_reports_its_count():
    pairs = highlights({"quiet": True, "count": 4, "span_s": None, "kinds": {"eval.wait": 4}})
    assert [name for name, _ in pairs] == ["waited", "on"]


def test_a_long_field_is_cut_and_marked_rather_than_silently_truncated():
    pairs = dict(highlights({"quiet": False, "event": "method", "ok": True,
                             "declared": "x" * (FIELD_CHARS + 50)}))
    assert len(pairs["declared"]) == FIELD_CHARS + 1
    assert pairs["declared"].endswith("\u2026")


def test_an_empty_string_is_not_reported_as_content():
    assert highlights({"quiet": False, "event": "method", "ok": True,
                       "declared": "   ", "decision": "allow"}) == [("decision", "allow")]


def test_the_notable_names_are_unique_so_no_field_is_reported_twice():
    assert len(NOTABLE) == len(set(NOTABLE))


def test_a_loop_step_reaches_the_reader_with_its_four_fields():
    """A row whose whole content is the loop position was rendered blank.

    Measured on two real runs: of 198 rows in ac001-val-gepa-20261106a, 24
    reached the narrative with no highlight at all, 20 of them
    ``loop_step_started`` -- whose only fields are these four. Every reader
    shares `highlights`, so the fix is one tuple, not three displays.
    """
    row = {"event": "loop_step_started", "ts": "2026-11-06T00:00:00Z",
           "step": "round/1/observe/0", "operation": "pareto_select",
           "position": "observe", "performer": "plugin"}
    shown = dict(highlights(row))
    assert shown == {"step": "round/1/observe/0", "operation": "pareto_select",
                     "position": "observe", "performer": "plugin"}


def test_appending_the_four_reordered_no_existing_line():
    """A row that already said something keeps saying it first."""
    row = {"event": "submit", "aggregate": 1.4728758176399233,
           "changed_surface": "solver", "position": "act", "performer": "agent"}
    shown = highlights(row)
    assert [name for name, _ in shown] == [
        "aggregate", "changed_surface", "position", "performer"]
