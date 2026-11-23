"""The Agent's whole per-round reason, kept beside the trajectory row that cuts it.

A trajectory row keeps 240 characters of each string field. On
v02gpu-c2-aime26h-20261118d that cut every round's ``declared`` and
``rationale`` mid-sentence, so the Agent's reasoning per round was nowhere in
the journal. The whole text now goes, bounded, to
``monitor_trajectory_texts.jsonl``, and the row says where. Keeping it never
fails the row, and the two fields are redacted by the controller's real secret
values rather than cut at ``sk-``.
"""

from __future__ import annotations

import json

from multivac_rsi import failure_text
from multivac_rsi.monitor import FULL_TEXT_KEY, TrajectoryJournal


def _texts(tmp_path):
    return tmp_path / "monitor_trajectory_texts.jsonl"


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
    # Kept once however many rows of this controller quote it.
    kept = _texts(tmp_path).read_text(encoding="utf-8").splitlines()
    assert len(kept) == 1 and json.loads(kept[0])["field"] == "declared"
    # A resumed controller does not read the file back; it may keep the text once more.
    again = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    again.append("evidence", rationale=reason)
    again.append("submit", rationale=reason)
    assert len(_texts(tmp_path).read_text(encoding="utf-8").splitlines()) == 2


def test_the_kept_text_is_bounded_and_says_so_when_it_cannot_be_kept(tmp_path, monkeypatch):
    from multivac_rsi import monitor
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
    assert _texts(tmp_path).stat().st_size <= 1000


def test_a_file_torn_mid_character_by_a_killed_controller_never_fails_a_row(tmp_path):
    """A controller OOM-killed while writing a line leaves half a multi-byte character."""
    torn = json.dumps({"sha256": "x", "text": "推理" * 40}, ensure_ascii=False).encode("utf-8")
    _texts(tmp_path).write_bytes(torn[:-5])  # cut inside a three-byte character, no newline
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    reason = "第二轮：限制回合数，提前总结。" * 30
    row = journal.append("submit", attempt_id="att-4", rationale=reason)
    pointer = row[FULL_TEXT_KEY]["rationale"]
    assert row["rationale"] == reason[:240] and "kept" not in pointer
    # The torn line is closed off, the new line stands on its own and is found.
    assert journal.full_text(pointer["sha256"]) == reason
    lines = _texts(tmp_path).read_bytes().split(b"\n")
    assert lines[0] == torn[:-5] and json.loads(lines[1].decode("utf-8"))["sha256"] == pointer["sha256"]
    assert (tmp_path / "monitor_trajectory.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_a_texts_file_that_cannot_be_written_still_lets_the_row_through(tmp_path):
    _texts(tmp_path).mkdir()  # a directory where the file should be
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    row = journal.append("method", declared="w" * 500)
    assert row["declared"] == "w" * 240
    assert row[FULL_TEXT_KEY]["declared"]["kept"] is False
    assert journal.full_text("anything") is None


def test_ordinary_words_holding_sk_are_kept_and_real_secret_values_are_redacted(tmp_path, monkeypatch):
    """By value, never by prefix: ``task-07``, ``risk-averse`` and ``disk-bound`` all hold ``sk-``."""
    secret = "tensoris-7f3a9c2e1b8d"
    monkeypatch.setenv("RSI_DRIVER_KEY", secret)
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    reason = ("task-07 is risk-averse and disk-bound; " * 8) + "the key " + secret + " leaked into my notes."
    row = journal.append("submit", rationale=reason)
    assert row["rationale"] == reason.replace(secret, failure_text.REDACTED)[:240]
    assert row["rationale"].startswith("task-07 is risk-averse and disk-bound; task-07")
    kept = journal.full_text(row[FULL_TEXT_KEY]["rationale"]["sha256"])
    assert kept == reason.replace(secret, failure_text.REDACTED)
    assert secret not in _texts(tmp_path).read_text(encoding="utf-8")
    assert secret not in (tmp_path / "monitor_trajectory.jsonl").read_text(encoding="utf-8")
    # A short reason is redacted the same way, with no full text to keep.
    short = journal.append("method", declared="fixed task-07 with " + secret)
    assert short["declared"] == "fixed task-07 with " + failure_text.REDACTED and FULL_TEXT_KEY not in short


def test_other_fields_hide_credentials_by_shape_and_keep_words(tmp_path):
    # Audit 二.28: these fields were cut at any "sk-" or "bearer " (task-07 became "ta…").
    # A credential is now hidden where it stands; a word that holds "sk-" is kept.
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    token = "Zq7mR2xW9kLp4NvB8cTy3HdF6gJs1QeU"
    row = journal.append("worker", error="request failed with bearer " + token + " for task-07",
                         path="task-07/answer")
    assert token not in row["error"] and row["error"].endswith("for task-07")
    assert row["path"] == "task-07/answer"


def test_a_caller_cannot_pass_the_pointer_field_itself(tmp_path):
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    row = journal.append("submit", full_text={"declared": "forged"})
    assert FULL_TEXT_KEY not in row
