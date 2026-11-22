"""What a session's end says about turns that did not finish, as the readers show it.

The 11-22 verification run R1 ended with ``turns_abandoned: 1``: dsh's one turn, cut at ``agent.timeout_s``.
The name reads as "a rewrite given up". The runner now also counts ``turns_at_deadline``, and every reader
says it in words: ``1 turn cut at the session time limit``. A report from before that counter existed does
not carry it, and a reader must not show its absence as 0.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from multivac_rsi import activity, runs_web
from multivac_rsi.activity import __main__ as activity_cli
from multivac_rsi.activity import session_end, session_end_text, turns_text
from multivac_rsi.activity.feed import Feed
from tests.test_runs_console import _consoles_closed, plain_run  # noqa: F401 - autouse
from tests.test_ui_second_batch import SaidTwelve, terminal_run_screen

#: The R1 row, as the controller wrote it: a runner from before turns_at_deadline.
R1_ROW = {"turns_rewritten": 0, "turns_abandoned": 1, "callback_errors": 0}
#: The same session from a runner that counts it.
NOW_ROW = {"turns_rewritten": 0, "turns_abandoned": 1, "turns_at_deadline": 1, "callback_errors": 0}


def a_run_whose_session_ended(root: Path, counts: dict) -> Path:
    run = root / "ended"
    (run / "control").mkdir(parents=True)
    rows = [{"event": "agent_session_start", "ts": "2026-11-22T17:40:00Z", "session_id": "s-1"},
            {"event": "agent_session_end", "ts": "2026-11-22T18:40:00Z", "session_id": "s-1", "ok": False,
             "stop_reason": "session_time", "harness_events_rewrites": counts}]
    (run / "monitor_trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return run


def test_a_turn_cut_at_the_time_limit_is_said_so():
    assert turns_text(NOW_ROW) == "1 turn cut at the session time limit"
    assert turns_text({"turns_abandoned": 3, "turns_at_deadline": 1}) == (
        "1 turn cut at the session time limit; 2 turns ended without returning")
    assert turns_text({"turns_abandoned": 2, "turns_at_deadline": 0}) == "2 turns ended without returning"
    assert turns_text({"turns_abandoned": 0, "turns_at_deadline": 0}) is None


def test_a_report_without_the_counter_is_not_counted_never_zero():
    entry = session_end(R1_ROW)
    assert "turns_at_deadline" not in entry
    assert entry["said"] == "1 turn did not return (whether the session time limit stopped it was not recorded)"
    assert "0" not in entry["said"]
    # And a value that is not a whole number is not taken for one.
    assert "turns_at_deadline" not in session_end({**R1_ROW, "turns_at_deadline": "1"})
    assert "turns_at_deadline" not in session_end({**R1_ROW, "turns_at_deadline": True})


@pytest.mark.parametrize("counts, said", [
    (NOW_ROW, "1 turn cut at the session time limit"),
    (R1_ROW, "1 turn did not return (whether the session time limit stopped it was not recorded)"),
    ({"turns_rewritten": 2, "turns_abandoned": 0, "turns_at_deadline": 0, "callback_errors": 0}, None),
])
def test_read_run_carries_each_session_end_and_what_it_says(tmp_path, counts, said):
    run = a_run_whose_session_ended(tmp_path / "runs", counts)
    ends = activity.read_run(run, secrets=[])["summary"]["session_ends"]
    assert ends == [{**counts, "said": said}]
    assert session_end_text({"session_ends": ends}) == said


def test_the_activity_command_s_summary_says_it_in_words(tmp_path, capsys):
    run = a_run_whose_session_ended(tmp_path / "runs", NOW_ROW)
    assert activity_cli.main([str(run)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["session_ends"][0]["said"] == "1 turn cut at the session time limit"


def test_the_feed_says_it_for_the_pages(tmp_path):
    run = a_run_whose_session_ended(tmp_path / "runs", NOW_ROW)
    feed = Feed(run, secrets=[])
    assert feed.session_ended() is None  # nothing read yet
    feed.refresh()
    assert feed.session_ended() == "1 turn cut at the session time limit"


class SaidAndCut(SaidTwelve):
    def session_ended(self):
        return "1 turn cut at the session time limit"


def test_the_terminal_says_it_under_what_it_did(tmp_path, monkeypatch):
    run = plain_run(tmp_path / "runs")
    lines = terminal_run_screen(tmp_path, monkeypatch, run, width=140, live=True, activity=SaidAndCut)
    did = next(y for y, line in enumerate(lines) if "── what it did" in line)
    assert "1 turn cut at the session time limit" in lines[did + 1]


@pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")
def test_the_conversation_note_says_it(tmp_path):
    # The note's lines, run against a stub answer: what the page writes under the conversation.
    script = re.findall(r"<script>(.*?)</script>", runs_web.PAGE, re.S)[0]
    start = script.index("    const kinds = (answer.summary && answer.summary.kinds)")
    end = script.index("    drawConversationSide();", start)
    code = r"""
const esc = s => String(s == null ? "" : s);
const isoWhen = String;
const note = { innerHTML: "" };
const document = { getElementById: () => note };
const answer = { read_at: "2026-11-22T18:40:00Z", summary: { kinds: { tool: 3 }, traces: [],
  session_ends: [{ turns_abandoned: 1, turns_at_deadline: 1, said: "1 turn cut at the session time limit" }] } };
""" + script[start:end] + "\nconsole.log(note.innerHTML);\n"
    probe = tmp_path / "note.js"
    probe.write_text(code, encoding="utf-8")
    done = subprocess.run(["node", str(probe)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert '<span class="warn" data-turns="1">1 turn cut at the session time limit</span>' in done.stdout
