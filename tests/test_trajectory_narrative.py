"""A trajectory read as what happened, not as every row the channel wrote.

The rule under test is that "this row said nothing" is computed from the row
rather than matched against a list of event names. The names that poll are not
fixed, so a reader holding a list would stop collapsing the next one.
"""

from __future__ import annotations

import json

from multivac_rsi.run_facts import narrative, quiet_row


def _write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _envelope(event, ts, **rest):
    return {"event": event, "schema": "multivac_rsi.monitor.trajectory.v1", "ts": ts, "ok": True, **rest}


def test_a_row_carrying_only_the_envelope_said_nothing():
    assert quiet_row(_envelope("eval.wait", "2026-11-07T14:09:24Z"))
    assert quiet_row(_envelope("layer.await", "2026-11-07T14:09:25Z"))


def test_a_failed_call_is_news_however_little_it_carries():
    row = _envelope("eval.wait", "2026-11-07T14:09:24Z")
    row["ok"] = False
    assert not quiet_row(row)


def test_any_field_beyond_the_envelope_makes_a_row_loud():
    assert not quiet_row(_envelope("eval.submit_attempt", "2026-11-07T14:09:24Z", error="refused"))
    assert not quiet_row(_envelope("submit", "2026-11-07T14:09:24Z", aggregate=1.47))


def test_the_rule_is_computed_so_an_unseen_polling_name_collapses_too(tmp_path):
    rows = [_envelope("a.brand.new.poll", f"2026-11-07T14:0{n}:00Z") for n in range(5)]
    rows.append(_envelope("submit", "2026-11-07T14:06:00Z", aggregate=1.0))
    out = narrative(_write(tmp_path / "t.jsonl", rows), limit=0)
    assert [entry.get("quiet") for entry in out] == [True, False]
    assert out[0]["count"] == 5
    assert out[0]["kinds"] == {"a.brand.new.poll": 5}


def test_consecutive_quiet_rows_become_one_entry_that_counts_them(tmp_path):
    rows = [_envelope("eval.wait", f"2026-11-07T14:{n:02d}:00Z") for n in range(3)]
    rows += [_envelope("layer.await", "2026-11-07T14:03:00Z")]
    out = narrative(_write(tmp_path / "t.jsonl", rows), limit=0)
    assert len(out) == 1
    assert out[0]["count"] == 4
    assert out[0]["kinds"] == {"eval.wait": 3, "layer.await": 1}
    assert out[0]["ts"] == "2026-11-07T14:00:00Z"
    assert out[0]["until"] == "2026-11-07T14:03:00Z"


def test_a_collapsed_run_reports_the_seconds_it_spanned(tmp_path):
    rows = [_envelope("eval.wait", "2026-11-07T14:00:00Z"),
            _envelope("eval.wait", "2026-11-07T14:02:30Z")]
    out = narrative(_write(tmp_path / "t.jsonl", rows), limit=0)
    assert out[0]["span_s"] == 150.0


def test_a_numeric_stamp_spans_too_and_an_unreadable_one_does_not(tmp_path):
    numeric = narrative(_write(tmp_path / "n.jsonl", [
        _envelope("eval.wait", 100.0), _envelope("eval.wait", 175.5)]), limit=0)
    assert numeric[0]["span_s"] == 75.5
    broken = narrative(_write(tmp_path / "b.jsonl", [
        _envelope("eval.wait", "whenever"), _envelope("eval.wait", "later")]), limit=0)
    assert broken[0]["span_s"] is None


def test_a_loud_row_keeps_its_own_fields(tmp_path):
    rows = [_envelope("submit", "2026-11-07T14:00:00Z", aggregate=1.4728758176399233,
                      rationale="framework-owned evaluation", changed_surface="solver")]
    out = narrative(_write(tmp_path / "t.jsonl", rows), limit=0)
    assert out[0]["quiet"] is False
    assert out[0]["aggregate"] == 1.4728758176399233
    assert out[0]["rationale"] == "framework-owned evaluation"
    assert out[0]["changed_surface"] == "solver"


def test_waiting_does_not_consume_the_window_the_way_a_tail_does(tmp_path):
    """The defect this reader exists for: a tail window fills with polling.

    One real layered run wrote 712 rows of which 619 were ``layer.await``, and a
    60-row tail of it held 55 of those and neither of the two rows carrying its
    layer decisions. Here the same shape is built small: the decision at the top
    survives a window of three, because the 500 quiet rows between cost one
    entry rather than five hundred.
    """
    rows = [_envelope("layer_activation_closed", "2026-11-07T14:00:00Z", decision="apply")]
    rows += [_envelope("layer.await", "2026-11-07T14:00:01Z") for _ in range(500)]
    rows += [_envelope("child_run_finished", "2026-11-07T23:00:00Z", returncode=0)]
    out = narrative(_write(tmp_path / "t.jsonl", rows), limit=3)
    assert [entry.get("event") for entry in out] == [
        "layer_activation_closed", None, "child_run_finished"]
    assert out[1]["count"] == 500
    assert out[0]["decision"] == "apply"


def test_a_quiet_run_at_the_end_of_the_file_is_not_dropped(tmp_path):
    rows = [_envelope("submit", "2026-11-07T14:00:00Z", aggregate=1.0)]
    rows += [_envelope("eval.wait", "2026-11-07T14:00:01Z") for _ in range(7)]
    out = narrative(_write(tmp_path / "t.jsonl", rows), limit=0)
    assert [entry.get("quiet") for entry in out] == [False, True]
    assert out[-1]["count"] == 7


def test_a_missing_journal_reads_as_nothing_happening(tmp_path):
    assert narrative(tmp_path / "absent.jsonl", limit=0) == []


def test_an_undecodable_line_is_skipped_rather_than_ending_the_read(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(
        json.dumps(_envelope("submit", "2026-11-07T14:00:00Z", aggregate=1.0)) + "\n"
        + "{not json\n"
        + json.dumps(_envelope("submit", "2026-11-07T14:01:00Z", aggregate=2.0)) + "\n",
        encoding="utf-8")
    out = narrative(path, limit=0)
    assert [entry["aggregate"] for entry in out] == [1.0, 2.0]


def test_the_limit_keeps_the_most_recent_entries_and_zero_keeps_all(tmp_path):
    rows = [_envelope("submit", f"2026-11-07T14:{n:02d}:00Z", aggregate=float(n)) for n in range(10)]
    path = _write(tmp_path / "t.jsonl", rows)
    assert [entry["aggregate"] for entry in narrative(path, limit=3)] == [7.0, 8.0, 9.0]
    assert len(narrative(path, limit=0)) == 10
