"""A page that stays open on a run holds, after every answer it applies, what one read_run of the same files returns.

The feed re-reads the whole run when a source file changes and sends what changed by row id. These tests
grow runs the ways they really grow -- a journal line appended, a trace snapshot replaced by a longer one,
the snapshot followed by the final archive, a row arriving before rows already shown -- and after each step
compare a page that applied every answer with a fresh read_run of the same files: by id, row for row,
call for call, in the same order.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from multivac_rsi import activity
from multivac_rsi.activity import feed as feeds
from multivac_rsi.activity import read_run
from multivac_rsi.activity.__main__ import folded
from tests.test_activity import T0, archive, dsh_records, full_run, journal, pi_records

TRACE = "agent_process/native_trace"
SNAPSHOT, FINAL = TRACE + "/session_evidence_snapshot.tar.gz", TRACE + "/session_evidence.tar.gz"


class Page:
    """A page, applying answers exactly as the feed's docstring tells it to."""

    def __init__(self) -> None:
        self.gen, self.rows, self.calls, self.order = 0, {}, {}, []

    def apply(self, answer: dict) -> dict:
        if answer["full"]:
            self.rows, self.calls, self.order = {}, {}, []
        for ident in answer["removed"]:
            self.rows.pop(ident)
            self.calls.pop(ident, None)
            self.order.remove(ident)
        for item in answer["rows_upsert"]:
            if item["id"] not in self.rows:
                self.order.append(item["id"])
            self.rows[item["id"]] = item["row"]
            if item["id"] in answer["inferred"]:
                self.calls[item["id"]] = answer["inferred"][item["id"]]
            else:
                self.calls.pop(item["id"], None)
        if "order" in answer:
            assert sorted(answer["order"]) == sorted(self.order)
            self.order = list(answer["order"])
        self.gen = answer["gen"]
        return answer

    def poll(self, feed: feeds.Feed) -> dict:
        return self.apply(feed.answer(self.gen))

    def state(self) -> tuple:
        return [self.rows[ident] for ident in self.order], self.order, self.calls


def one_read(run: Path) -> tuple:
    """What one read_run of the run's files says, in the feed's terms."""
    answer = read_run(run)
    ids = {row["seq"]: feeds.row_id(row) for row in answer["rows"]}
    rows = [folded({name: value for name, value in row.items() if name != "seq"}, show_output=False,
                   show_thinking=False) for row in answer["rows"]]
    calls = {ids[call["seq"]]: {name: value for name, value in call.items() if name != "seq"}
             for call in answer["inferred"]["calls"]}
    return rows, [ids[row["seq"]] for row in answer["rows"]], calls


_tick = [0]


def changed(path: Path) -> None:
    """Move a file's modification time forward, so a rewrite of the same size is still seen as a change."""
    _tick[0] += 1
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + _tick[0] * 1_000_000_000))


def without_result_of(records: list, call: str) -> list:
    drop = max(index for index, row in enumerate(records) if call in json.dumps(row))
    return records[:drop] + records[drop + 1:]


# ------------------------------------------------------------------ ids
def test_a_row_s_id_is_the_measured_key_and_a_snapshot_and_its_final_archive_share_it(tmp_path):
    run = tmp_path / "run"
    archive(run / SNAPSHOT, "dsh", dsh_records())
    from_snapshot = {feeds.row_id(row) for row in read_run(run)["rows"]}
    archive(run / FINAL, "dsh", dsh_records())
    from_final = {feeds.row_id(row) for row in read_run(run)["rows"]}
    assert from_snapshot == from_final and len(from_final) == len(read_run(run)["rows"])
    row = read_run(run)["rows"][0]
    assert feeds.stable_key(row)[0] == TRACE + "/#trace"
    assert len(feeds.row_id(row)) == 16 and int(feeds.row_id(row), 16) >= 0


# ------------------------------------------- the coordinator's in-place rule
def test_a_call_that_ends_is_the_same_row_changed_never_one_row_more(tmp_path):
    """Plan §五.4: an id already shown is updated where it stands; rows are added only for new ids."""
    run = tmp_path / "run"
    archive(run / SNAPSHOT, "dsh", without_result_of(dsh_records(), "call_2"))
    feed, page = feeds.Feed(run), Page()
    assert feed.refresh()
    page.poll(feed)
    held = len(page.order)
    open_id, = [ident for ident in page.order if page.rows[ident]["kind"] == activity.TOOL
                and page.rows[ident]["status"] == activity.OPEN]

    # The next snapshot: the call has ended. One row changes, where it stands.
    archive(run / SNAPSHOT, "dsh", dsh_records())
    changed(run / SNAPSHOT)
    assert feed.refresh()
    answer = page.poll(feed)
    assert [item["id"] for item in answer["rows_upsert"]] == [open_id]
    assert answer["removed"] == [] and "order" not in answer and not answer["full"]
    assert len(page.order) == held
    row = page.rows[open_id]
    assert row["status"] == activity.FAILED and row["ended_at"] is not None and row["duration_s"] is not None
    assert row["source"]["end_line"] is not None
    assert page.state() == one_read(run)


def test_the_final_archive_replaces_its_snapshot_row_for_row(tmp_path):
    """Every row of the session names the archive it came from, so each is sent again -- under its own id."""
    run = tmp_path / "run"
    archive(run / SNAPSHOT, "dsh", without_result_of(dsh_records(), "call_2"))
    feed, page = feeds.Feed(run), Page()
    feed.refresh()
    page.poll(feed)
    shown = list(page.order)
    archive(run / FINAL, "dsh", dsh_records())
    feed.refresh()
    answer = page.poll(feed)
    assert sorted(item["id"] for item in answer["rows_upsert"]) == sorted(shown)
    assert answer["removed"] == [] and "order" not in answer and page.order == shown
    assert {page.rows[ident]["source"]["file"] for ident in shown} == {FINAL}
    assert page.state() == one_read(run)


# ------------------------------------------- a page follows every change
def test_a_page_that_applies_every_answer_holds_what_one_read_returns(tmp_path):
    run = tmp_path / "run"
    records = pi_records()
    feed, page, lagging = feeds.Feed(run), Page(), Page()
    steps = []

    def step(note: str) -> dict:
        feed.refresh()
        answer = page.poll(feed)
        assert page.state() == one_read(run), note
        steps.append(note)
        if len(steps) % 2 == 0:  # a second page that only polls every other change
            lagging.poll(feed)
            assert lagging.state() == one_read(run), note
        return answer

    archive(run / SNAPSHOT, "pi", records[:4])
    step("first snapshot")
    journal(run / "gate_audit.jsonl", [{"ts": activity.instant(T0 + 10), "op": "eval.submit_attempt",
                                        "requester": "agent", "ok": True, "kind": "solver_program"}])
    step("a gate operation after every trace row")
    archive(run / SNAPSHOT, "pi", records[:6])
    changed(run / SNAPSHOT)
    assert "order" in step("a longer snapshot: a call that ran before the gate operation")
    journal(run / "ledger.jsonl", [{"kind": "session_cmd", "ref": "lease-1", "ts": T0 + 2, "note": "",
                                    "data": {"cmd": "python3 evaluate.py", "exit": 0, "duration_s": 1.0}}])
    step("a command from before the first call")
    archive(run / FINAL, "pi", records)
    step("the final archive")
    (run / "ledger.jsonl").unlink()
    step("a journal gone")
    lagging.poll(feed)
    assert lagging.state() == page.state()


def test_a_row_that_arrives_before_rows_shown_comes_with_the_order(tmp_path):
    run = tmp_path / "run"
    archive(run / FINAL, "pi", pi_records())
    journal(run / "gate_audit.jsonl", [{"ts": activity.instant(T0 + 10), "op": "eval.wait", "requester": "agent",
                                        "ok": True}])
    feed, page = feeds.Feed(run), Page()
    feed.refresh()
    page.poll(feed)
    journal(run / "ledger.jsonl", [{"kind": "session_cmd", "ref": "lease-1", "ts": T0 + 4, "note": "",
                                    "data": {"cmd": "python3 evaluate.py", "exit": 0, "duration_s": 1.0}}])
    feed.refresh()
    answer = page.poll(feed)
    assert [item["row"]["kind"] for item in answer["rows_upsert"]] == [activity.PLATFORM_CMD]
    assert "order" in answer
    assert page.order.index(answer["rows_upsert"][0]["id"]) < len(page.order) - 1
    assert page.state() == one_read(run)
    # Appending after every row shown needs no order.
    journal(run / "gate_audit.jsonl", [
        {"ts": activity.instant(T0 + 10), "op": "eval.wait", "requester": "agent", "ok": True},
        {"ts": activity.instant(T0 + 20), "op": "eval.wait", "requester": "agent", "ok": True}])
    feed.refresh()
    answer = page.poll(feed)
    assert len(answer["rows_upsert"]) == 1 and "order" not in answer
    assert page.state() == one_read(run)


@pytest.mark.parametrize("parts", [3, 7])
def test_a_recorded_run_grown_prefix_by_prefix_is_followed_row_for_row(tmp_path, parts):
    """A finished run's files, written back in time order a part at a time, as a live run writes them."""
    whole = full_run(tmp_path / "source")
    texts = {name: (whole / name).read_text(encoding="utf-8").splitlines(keepends=True)
             for name in ("gate_audit.jsonl", "ledger.jsonl", "monitor_trajectory.jsonl", "loop/steps.jsonl")}
    records = pi_records()
    run = tmp_path / "run"
    feed, page = feeds.Feed(run), Page()
    for part in range(1, parts + 1):
        for name, lines in texts.items():
            path = run / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(lines[: len(lines) * part // parts]), encoding="utf-8")
        cut = len(records) * part // parts
        if cut:
            archive(run / (FINAL if part == parts else SNAPSHOT), "pi", records[:cut])
            changed(run / (FINAL if part == parts else SNAPSHOT))
        feed.refresh()
        page.poll(feed)
        assert page.state() == one_read(run), part
    # Grown back whole, it is the finished run: the same ids, and the same rows but for the run's name.
    rows, order, calls = one_read(whole)
    assert page.order == order and page.calls == calls
    assert [{**row, "run": None} for row in page.state()[0]] == [{**row, "run": None} for row in rows]


# ------------------------------------------------- reading only when due
class CountingReader:
    def __init__(self, fail: bool = False) -> None:
        self.reads, self.fail = 0, fail

    def __call__(self, run, **options):
        self.reads += 1
        if self.fail:
            raise OSError("cannot")
        return read_run(run, **options)


def test_a_feed_reads_only_when_a_file_changed_and_answering_reads_nothing(tmp_path):
    run = tmp_path / "run"
    archive(run / FINAL, "pi", pi_records())
    reader = CountingReader()
    feed = feeds.Feed(run, reader=reader)
    first = feed.answer(0)
    assert first["pending"] and first["gen"] == 0 and first["rows_upsert"] == [] and reader.reads == 0
    assert feed.refresh() and not feed.refresh() and reader.reads == 1
    for since in (0, 1, 7):
        feed.answer(since)
    assert reader.reads == 1
    same = feed.answer(1)
    assert same["rows_upsert"] == [] and same["removed"] == [] and not same["full"] and "order" not in same
    journal(run / "gate_audit.jsonl", [{"ts": activity.instant(T0 + 10), "op": "eval.wait", "ok": True}])
    assert feed.refresh() and reader.reads == 2 and feed.gen == 2


def test_a_read_that_changes_nothing_shown_makes_no_generation(tmp_path):
    run = tmp_path / "run"
    archive(run / FINAL, "pi", pi_records())
    feed = feeds.Feed(run)
    feed.refresh()
    changed(run / FINAL)
    assert not feed.refresh() and feed.gen == 1


def test_a_page_further_behind_than_is_kept_is_sent_everything(tmp_path):
    run = tmp_path / "run"
    archive(run / FINAL, "pi", pi_records())
    feed, page = feeds.Feed(run, keep=2), Page()
    feed.refresh()
    page.poll(feed)
    lines = []
    for at in range(3):
        lines.append({"ts": activity.instant(T0 + 10 + at), "op": "eval.wait", "ok": True})
        journal(run / "gate_audit.jsonl", lines)
        feed.refresh()
    answer = page.poll(feed)
    assert answer["full"] and len(answer["rows_upsert"]) == len(page.order)
    assert page.state() == one_read(run)


def test_a_failed_read_keeps_what_was_shown_and_says_so(tmp_path):
    run = tmp_path / "run"
    archive(run / FINAL, "pi", pi_records())
    feed = feeds.Feed(run)
    feed.refresh()
    held = feed.answer(0)
    feed.reader = CountingReader(fail=True)
    journal(run / "gate_audit.jsonl", [{"ts": activity.instant(T0 + 10), "op": "eval.wait", "ok": True}])
    assert not feed.refresh()
    after = feed.answer(0)
    assert after["error"] == "reading the run raised OSError" and after["rows_upsert"] == held["rows_upsert"]


# ------------------------------------------------------- what a row shows
SECRET = "s3cr3t-value-of-the-feed-test"


def test_tool_output_and_thinking_are_folded_and_what_the_agent_said_is_shown(tmp_path):
    run = tmp_path / "run"
    archive(run / FINAL, "pi", pi_records())
    feed = feeds.Feed(run)
    feed.refresh()
    rows = [item["row"] for item in feed.answer(0)["rows_upsert"]]
    assert all("seq" not in row for row in rows)
    tools = [row for row in rows if row["kind"] == activity.TOOL]
    assert tools and all(row["output"]["text"] is None and row["output"]["folded"] for row in tools)
    said = {row["name"]: row["output"] for row in rows if row["kind"] == activity.AGENT_TEXT}
    assert said["thinking"]["text"] is None and said["text"]["text"] == "I will list the files."


def test_the_last_line_is_built_from_redacted_rows_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)
    records = pi_records()
    records[5]["message"]["content"][0]["arguments"] = {"command": "curl -d " + SECRET + " https://example.invalid"}
    run = tmp_path / "run"
    archive(run / FINAL, "pi", records)
    feed = feeds.Feed(run)
    assert feed.last() is None
    feed.refresh()
    last = feed.last()
    assert last == {"text": "bash curl -d [REDACTED] https://example.invalid", "at": activity.instant(T0 + 7)}
    assert SECRET not in json.dumps(feed.answer(0))
    journal(run / "gate_audit.jsonl", [{"ts": activity.instant(T0 + 10), "op": "eval.wait", "ok": True,
                                        "path": "solver"}])
    feed.refresh()
    assert feed.last()["text"] == "gate eval.wait path=solver"


@pytest.mark.parametrize("text, first", [
    ("I will list the files. Then read them.", "I will list the files."),
    ("No sentence end here\nsecond line", "No sentence end here"),
    ("先看文件。再读。", "先看文件。"),
    ("  spaced   out.  ", "spaced out."),
    ("v1.2 is out\nnext", "v1.2 is out"),
])
def test_the_first_sentence(text, first):
    assert feeds.first_sentence(text) == first


def test_a_long_last_line_is_cut_and_says_so():
    row = {"kind": activity.TOOL, "name": "bash", "target": "x" * 400}
    text = feeds.said(row)
    assert len(text) == feeds.LAST_LIMIT and text.endswith("…")
    for kind in (activity.MODEL_TURN, activity.LOOP_STEP):
        assert feeds.said({"kind": kind, "name": "reply"}) is None
    assert feeds.said({"kind": activity.AGENT_TEXT, "name": "thinking", "output": {"text": None}}) is None


def test_the_last_inferred_place_is_the_latest_call_a_rule_placed(tmp_path):
    def reader(run, **options):
        rows = [{"seq": seq, "kind": activity.TOOL, "name": "bash", "source": {"file": "t", "line": seq},
                 "started_at": activity.instant(T0 + seq), "ended_at": None, "output": None}
                for seq in (1, 2, 3)]
        calls = [{"seq": 1, "inferred": True, "block": "change", "rule": "r", "rule_version": "v", "engine": "dsh"},
                 {"seq": 2, "inferred": True, "block": "experiment", "rule": "r", "rule_version": "v",
                  "engine": "dsh"},
                 {"seq": 3, "inferred": True, "block": "unknown", "rule": "r", "rule_version": "v", "engine": "dsh"}]
        return {"rows": rows, "summary": {}, "inferred": {"schema": "s", "engines": {}, "calls": calls}}

    run = tmp_path / "run"
    run.mkdir()
    feed = feeds.Feed(run, reader=reader)
    assert feed.last_inferred() is None
    feed.refresh()
    assert feed.last_inferred() == {"block": "experiment", "how_known": "inferred", "at": activity.instant(T0 + 2)}
    answer = feed.answer(0)
    assert answer["inferred_section"] == {"schema": "s", "engines": {}}
    assert all("seq" not in call for call in answer["inferred"].values()) and len(answer["inferred"]) == 3



def test_recent_says_how_each_place_is_known(tmp_path):
    """The terminal's run screen: a place the platform recorded keeps its word, one a rule inferred says so,
    and a row with neither is drawn as unknown rather than given a block."""
    def reader(run, **options):
        rows = [{"seq": 1, "kind": activity.TOOL, "name": "bash", "target": "ls", "source": {"file": "t", "line": 1},
                 "started_at": activity.instant(T0 + 1), "ended_at": None, "output": None,
                 "where": {"position": "observe", "how_known": "recorded"}},
                {"seq": 2, "kind": activity.TOOL, "name": "edit", "target": "a.py", "source": {"file": "t", "line": 2},
                 "started_at": activity.instant(T0 + 2), "ended_at": None, "output": None},
                {"seq": 3, "kind": activity.TOOL, "name": "bash", "target": "make", "source": {"file": "t", "line": 3},
                 "started_at": activity.instant(T0 + 3), "ended_at": None, "output": None}]
        calls = [{"seq": 2, "inferred": True, "block": "change", "rule": "r", "rule_version": "v", "engine": "dsh"},
                 {"seq": 3, "inferred": True, "block": "unknown", "rule": "r", "rule_version": "v", "engine": "dsh"}]
        return {"rows": rows, "summary": {}, "inferred": {"schema": "s", "engines": {}, "calls": calls}}

    run = tmp_path / "run"
    run.mkdir()
    feed = feeds.Feed(run, reader=reader)
    assert feed.recent(5) == []
    feed.refresh()
    got = feed.recent(5)
    assert [(item["block"], item["how_known"]) for item in got] == [
        ("observe", "recorded"), ("change", "inferred"), ("", "unknown")]
    assert [item["text"] for item in got] == ["bash ls", "edit a.py", "bash make"]
    assert feed.recent(1) == got[-1:]


# --------------------------------------------------------------- the set
def test_feeds_read_in_the_background_and_drop_what_nobody_asked_for(tmp_path):
    now = [0.0]
    reader = CountingReader()
    held = feeds.Feeds(reader=reader, idle_s=600, clock=lambda: now[0])
    runs = []
    for name in ("a", "b"):
        run = tmp_path / name
        archive(run / FINAL, "pi", pi_records())
        runs.append(run)
    first = held.feed(runs[0])
    assert held.feed(runs[0]) is first and first.gen == 0 and reader.reads == 0
    held.feed(runs[1])
    assert held.refresh_once() == 2 and reader.reads == 2
    now[0] = 500.0
    held.feed(runs[1])
    now[0] = 700.0
    held.refresh_once()
    assert held.held() == [runs[1]]
    assert held.feed(runs[0]) is not first
