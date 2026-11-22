"""A trajectory row says when it cut a list, instead of just cutting it.

KNOWN_ISSUES 6 was written from a misreading, not from the code: a configured
RSIHub loop resolved nine operations, ``loop_started`` wrote eight, and the
person reading the eight concluded that resolution had failed. The cap itself
is right -- a row is a redacted summary and not a copy -- so what is fixed
here is the silence, the way ``loop_runner.STATED_CHARS`` already declares its
own truncation.
"""
import json

from multivac_rsi.monitor import LISTED_ITEMS, TRUNCATION_KEY, TrajectoryJournal


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _journal(tmp_path):
    path = tmp_path / "monitor_trajectory.jsonl"
    return TrajectoryJournal(path), path


def test_a_list_within_the_cap_is_written_whole_and_declares_nothing(tmp_path):
    journal, path = _journal(tmp_path)
    journal.append("loop_started", operations=["a", "b", "c"])
    row = _rows(path)[0]
    assert row["operations"] == ["a", "b", "c"]
    assert TRUNCATION_KEY not in row


def test_a_longer_list_is_cut_and_says_so(tmp_path):
    """The nine-operation case the issue was written from."""
    journal, path = _journal(tmp_path)
    journal.append("loop_started", operations=["op%d" % n for n in range(9)])
    row = _rows(path)[0]
    assert len(row["operations"]) == LISTED_ITEMS
    assert row[TRUNCATION_KEY] == {"operations": {"total": 9, "shown": LISTED_ITEMS}}


def test_the_declaration_names_each_field_that_was_cut(tmp_path):
    journal, path = _journal(tmp_path)
    journal.append("loop_started", operations=["op%d" % n for n in range(9)],
                   positions=["p%d" % n for n in range(12)], rounds=3)
    row = _rows(path)[0]
    assert row[TRUNCATION_KEY] == {"operations": {"total": 9, "shown": 8},
                                   "positions": {"total": 12, "shown": 8}}
    assert row["rounds"] == 3


def test_an_item_lost_to_redaction_is_declared_too(tmp_path):
    """Not only the cap loses items: an element that redacts to nothing does.

    A reader counting the field could not tell either had happened."""
    journal, path = _journal(tmp_path)
    journal.append("observed", checks=["a:ok", "", "b:fail"])
    row = _rows(path)[0]
    assert row["checks"] == ["a:ok", "b:fail"]
    assert row[TRUNCATION_KEY] == {"checks": {"total": 3, "shown": 2}}


def test_a_caller_cannot_overwrite_the_declaration(tmp_path):
    """The key is the journal's own, so a field by that name is dropped."""
    journal, path = _journal(tmp_path)
    journal.append("loop_started", operations=["op%d" % n for n in range(9)],
                   **{TRUNCATION_KEY: "mine"})
    row = _rows(path)[0]
    assert row[TRUNCATION_KEY] == {"operations": {"total": 9, "shown": 8}}


def test_a_list_that_redacts_to_nothing_at_all_still_declares(tmp_path):
    journal, path = _journal(tmp_path)
    journal.append("observed", checks=["", ""])
    row = _rows(path)[0]
    assert "checks" not in row
    assert row[TRUNCATION_KEY] == {"checks": {"total": 2, "shown": 0}}


def test_the_harness_cycle_no_longer_hides_the_count_before_the_journal(tmp_path):
    """note_harness_cycle used to cut the checks list itself, which took the

    real count away from the declaration the journal would have made."""
    from types import SimpleNamespace

    from multivac_rsi.monitor import note_harness_cycle

    journal, path = _journal(tmp_path)
    checks = [SimpleNamespace(name="c%d" % n, ok=True) for n in range(11)]
    note_harness_cycle(journal, cycle=1,
                       observation=SimpleNamespace(ok=True, summary="s", checks=checks))
    row = _rows(path)[0]
    assert len(row["checks"]) == LISTED_ITEMS
    assert row[TRUNCATION_KEY] == {"checks": {"total": 11, "shown": LISTED_ITEMS}}
