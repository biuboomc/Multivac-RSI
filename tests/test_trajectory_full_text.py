"""The Agent's whole per-round reason, kept beside the trajectory row that cuts it.

A trajectory row keeps 240 characters of each string field. On
v02gpu-c2-aime26h-20261118d that cut every round's ``declared`` and
``rationale`` mid-sentence, so the Agent's reasoning per round was nowhere in
the journal. The whole text now goes, bounded and once, to
``monitor_trajectory_texts.jsonl``, and the row says where.
"""

from __future__ import annotations

import json

from rsiplat.monitor import FULL_TEXT_KEY, TrajectoryJournal


def test_a_reason_longer_than_the_row_keeps_is_whole_beside_the_journal(tmp_path):
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    reason = ("Round 2 bounds the episode: " + "the base model repeats itself in long chains; " * 12
              + "so cap the turns and summarise earlier.")
    method = journal.append("method", attempt_id="att-2", declared=reason)
    submit = journal.append("submit", attempt_id="att-2", rationale=reason)
    short = journal.append("submit", attempt_id="att-3", rationale="small change")
    # The row is the summary it always was: the first 240 characters.
    assert method["declared"] == reason[:240] and submit["rationale"] == reason[:240]
    pointer = method[FULL_TEXT_KEY]["declared"]
    assert pointer == {"file": "monitor_trajectory_texts.jsonl", "sha256": pointer["sha256"],
                       "chars": len(reason), "kept_chars": len(reason)}
    assert submit[FULL_TEXT_KEY]["rationale"]["sha256"] == pointer["sha256"]
    assert FULL_TEXT_KEY not in short
    assert journal.full_text(pointer["sha256"]) == reason
    # Kept once however many rows quote it, and found again after a restart.
    kept = (tmp_path / "monitor_trajectory_texts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(kept) == 1 and json.loads(kept[0])["field"] == "declared"
    again = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    again.append("evidence", rationale=reason)
    assert len((tmp_path / "monitor_trajectory_texts.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_the_kept_text_is_bounded_and_says_so_when_it_cannot_be_kept(tmp_path, monkeypatch):
    from rsiplat import monitor
    monkeypatch.setattr(monitor, "FULL_TEXT_CHARS", 300)
    monkeypatch.setattr(monitor, "FULL_TEXT_FILE_BYTES", 1000)
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    first = journal.append("submit", rationale="a" * 1000)
    assert first[FULL_TEXT_KEY]["rationale"]["chars"] == 1000
    assert first[FULL_TEXT_KEY]["rationale"]["kept_chars"] == 300
    second = journal.append("submit", rationale="b" * 1000)
    third = journal.append("submit", rationale="c" * 1000)
    assert "kept" not in second[FULL_TEXT_KEY]["rationale"]
    assert third[FULL_TEXT_KEY]["rationale"] == {"kept": False, "chars": 1000,
                                                 "reason": "the full-text file reached its bound"}
    assert (tmp_path / "monitor_trajectory_texts.jsonl").stat().st_size <= 1000
    # Secret markers are stripped from the kept text as from the row.
    leaked = journal.append("submit", rationale="d" * 300 + " then sk-live-abc")
    assert "sk-" not in json.dumps(leaked)
    assert "sk-" not in (tmp_path / "monitor_trajectory_texts.jsonl").read_text(encoding="utf-8")


def test_a_caller_cannot_pass_the_pointer_field_itself(tmp_path):
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    row = journal.append("submit", full_text={"declared": "forged"})
    assert FULL_TEXT_KEY not in row
