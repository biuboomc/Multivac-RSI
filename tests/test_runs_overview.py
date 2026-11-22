"""The all-runs page's top (/api/overview), and the two things that froze or re-read a whole volume.

* The task roll-up ran inside the terminal's key loop and froze it for 184 s; it now has a worker, and
  nothing that answers waits for it.
* "Measure the volume" could start a second scan beside a running one, from the same console after an
  "off", or from the other console, and started again the moment one finished. Now: one at a time, in
  this process and across consoles (a lock in the console's own cache directory), and 10 minutes apart.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from multivac_rsi import runs as runs_module
from multivac_rsi import runs_web
from multivac_rsi.run_compare import TaskRollup
from multivac_rsi.run_facts import summary_steps
from multivac_rsi.runs import ScanGuard, cache_home, lock_path
from multivac_rsi.runs_web import Catalog, serve, token_limit
from tests.test_activity import archive, journal, pi_records
from tests.test_runs_web import a_run, fetch

FINAL = "agent_process/native_trace/session_evidence.tar.gz"
SECRET = "s3cr3t-value-of-the-overview"


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    """The console's cache directory, apart from the runs root and the store (three disjoint folders)."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))


def until(check, within: float = 30.0):
    deadline = time.monotonic() + within
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


# ------------------------------------------------------- the roll-up
def test_a_roll_up_being_computed_never_holds_up_an_answer():
    released, calls = threading.Event(), []

    def compute(members):
        calls.append(len(members))
        released.wait(30)
        return [{"task": "t", "by_layers": []}]

    rollups = TaskRollup(compute)
    assert rollups.answer() == {"tasks": None, "computing": False, "at": None, "error": ""}
    assert rollups.request(["a", "b"]) is True
    state = rollups.answer()
    assert state["computing"] and state["tasks"] is None
    assert rollups.request(["a", "b"]) is False, "a second ask while one runs starts nothing"
    released.set()
    rollups.wait()
    assert rollups.answer()["tasks"] == [{"task": "t", "by_layers": []}] and calls == [2]
    assert rollups.request(["a"], older_than=60.0) is False, "a fresh answer is not computed again"
    assert rollups.request(["a"]) is True
    rollups.wait()
    assert calls == [2, 1]


def test_a_roll_up_that_fails_keeps_the_last_answer_and_says_why():
    answers = iter([[{"task": "t"}], RuntimeError("boom")])

    def compute(members):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    rollups = TaskRollup(compute)
    rollups.request([])
    rollups.wait()
    rollups.request([])
    rollups.wait()
    assert rollups.answer()["tasks"] == [{"task": "t"}] and rollups.answer()["error"] == "RuntimeError"


def test_the_terminal_tasks_screen_draws_at_once_while_the_roll_up_is_read(tmp_path):
    """The freeze: pressing T ran rollup() before the next redraw. Now the redraw comes first."""
    from tests.test_runs_console import Screen, two_tasks
    runs, store = two_tasks(tmp_path)
    console = runs_module.Console(runs, store, quiet_s=0.0)
    released = threading.Event()
    console.rollups.compute = lambda members: (released.wait(30), [])[1]
    console.rollups.request(console.facts)  # what the T key does
    screen = Screen()
    console.draw_tasks(screen)  # returns although the roll-up is held
    assert "reading every run's curve" in screen.lines[2]
    released.set()
    console.rollups.wait()
    console.draw_tasks(screen)
    assert "reading" not in "".join(screen.lines.values())


def test_the_web_tasks_answer_says_when_it_is_still_being_read(tmp_path):
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store")
    released = threading.Event()
    real = running.catalog.rollups.compute
    running.catalog.rollups.compute = lambda members: (released.wait(30), real(members))[1]
    try:
        status, first = fetch(running.url + "api/tasks")
        assert status == 200 and first["computing"] and not first["ready"] and first["tasks"] == []
        released.set()
        assert until(lambda: fetch(running.url + "api/tasks")[1]["ready"])
        assert [task["task"] for task in fetch(running.url + "api/tasks")[1]["tasks"]] == ["rsibench_gpqa"]
    finally:
        running.stop()


# ----------------------------------------------------- the size scan
class CountedScan(threading.Thread):
    """A scan that does nothing but count its starts and wait to be let go."""

    started_scans: list = []

    def __init__(self, runs_root, store, *, cache=None, hold=None):
        super().__init__(daemon=True)
        self.hold, self.cache = hold, cache
        self.stopped, self.release = threading.Event(), threading.Event()
        self.finished, self.completed_at = False, None

    def start(self):
        CountedScan.started_scans.append(self)
        super().start()

    def apply_to(self, facts):
        pass

    def progress(self):
        return "" if self.finished else "sizing"

    def summary(self):
        return {}

    def run(self):
        self.release.wait(30)
        if not self.stopped.is_set():
            self.completed_at = time.time()
        self.finished = True
        if self.hold is not None:
            self.hold.close()


@pytest.fixture()
def counted(tmp_path):
    CountedScan.started_scans = []
    runs, store = tmp_path / "runs", tmp_path / "store"
    runs.mkdir()
    store.mkdir()
    yield runs, store
    for scan in CountedScan.started_scans:
        scan.release.set()


def test_two_ons_in_a_row_start_one_scan(counted):
    runs, store = counted
    guard = ScanGuard(runs, store, scan_class=CountedScan)
    first, note = guard.start()
    second, again = guard.start()
    assert first is second and note == again == "measuring" and len(CountedScan.started_scans) == 1


def test_off_then_on_before_the_old_scan_is_out_starts_none(counted):
    runs, store = counted
    guard = ScanGuard(runs, store, scan_class=CountedScan)
    first, _ = guard.start()
    first.stopped.set()  # "off"
    second, note = guard.start()  # "on", the old thread still alive
    assert second is first and not first.stopped.is_set() and note == "measuring"
    assert len(CountedScan.started_scans) == 1


def test_within_ten_minutes_of_a_finished_scan_its_numbers_are_the_answer(counted):
    runs, store = counted
    now = [1000.0]
    guard = ScanGuard(runs, store, scan_class=CountedScan, clock=lambda: now[0])
    first, _ = guard.start()
    first.release.set()
    first.join(10)
    first.completed_at = now[0]
    now[0] += 9 * 60
    again, note = guard.start()
    assert again is first and "measured 9 min ago" in note and len(CountedScan.started_scans) == 1
    now[0] += 2 * 60
    later, note = guard.start()
    assert later is not first and note == "measuring" and len(CountedScan.started_scans) == 2


def test_a_scan_another_console_finished_recently_is_not_repeated(counted, tmp_path):
    runs, store = counted
    cache = runs_module.cache_path(runs, store)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"measured_at": time.time() - 60, "total": {}, "reclaim": {}}), encoding="utf-8")
    scan, note = ScanGuard(runs, store, cache=cache, scan_class=CountedScan).start()
    assert scan is None and "measured 1 min ago" in note and CountedScan.started_scans == []


def test_while_another_process_holds_the_volume_s_lock_nothing_starts(counted):
    runs, store = counted
    lock = lock_path(runs, store)
    lock.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [sys.executable, "-c", "import fcntl, sys, time\n"
         "handle = open(sys.argv[1], 'a+')\nfcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
         "print('held', flush=True)\ntime.sleep(60)\n", str(lock)],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        scan, note = ScanGuard(runs, store, scan_class=CountedScan).start()
        assert scan is None and note == "another console is measuring this volume"
        assert CountedScan.started_scans == []
    finally:
        holder.kill()
        holder.wait(10)
    scan, note = ScanGuard(runs, store, scan_class=CountedScan).start()
    assert scan is not None and note == "measuring"


def test_a_cache_that_cannot_be_written_is_not_called_another_console(counted, tmp_path, monkeypatch):
    """Both used to read "another console is measuring this volume", which sent the operator of a deployment
    whose home cannot be written to look for a console that does not exist."""
    runs, store = counted
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("", encoding="utf-8")
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocked))
    scan, note = ScanGuard(runs, store, scan_class=CountedScan).start()
    assert scan is None and CountedScan.started_scans == []
    assert note.startswith("not measuring: the scan lock cannot be taken") and "another console" not in note
    assert "Not a directory" in note


def test_the_lock_lives_in_the_console_s_cache_and_never_on_the_volume(counted, tmp_path):
    runs, store = counted
    xdg = tmp_path / "xdg"
    for where in (runs, store):
        assert not str(xdg).startswith(str(where)) and not str(where).startswith(str(xdg))
    assert lock_path(runs, store).parent == cache_home() == xdg / "multivac-rsi"
    # Whether or not a cache file was given: a catalog without one still locks there.
    catalog = Catalog(runs, store, cache=None)
    catalog.guard.scan_class = CountedScan
    catalog.measure(True)
    assert len(CountedScan.started_scans) == 1
    made = {path for path in tmp_path.rglob("*") if path.is_file()}
    assert made == {lock_path(runs, store)}
    assert not any(path.is_relative_to(runs) or path.is_relative_to(store) for path in made)


# ------------------------------------------------------- the overview
def live(monkeypatch, *runs):
    monkeypatch.setattr(runs_web, "live_runs", lambda: {Path(run).resolve() for run in runs})


@pytest.fixture()
def overview_console(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    running = a_run(root, "web-live")
    a_run(root, "web-done")
    archive(running / FINAL, "pi", pi_records())
    (tmp_path / "store").mkdir()
    live(monkeypatch, running)
    service = serve(root, tmp_path / "store")
    yield service, running
    service.stop()


def test_the_overview_counts_and_draws_a_card_only_for_what_is_running(overview_console):
    service, running = overview_console
    status, answer = fetch(service.url + "api/overview")
    assert status == 200
    assert answer["counts"] == {"running": 1, "waiting": 0, "runs": 2, "tasks": 1}
    assert [card["run"] for card in answer["running"]] == ["web-live"]
    assert "free_bytes" in answer["volume"] or answer["volume"]["unreadable"]
    card = answer["running"][0]
    assert set(card) == {"run", "task", "driver", "layers", "lap", "best", "direction", "metric", "attempts",
                         "summarised", "steps", "placement", "ring", "tokens", "last"}
    assert card["placement"] is None, "no lease waiting: nothing on compute_device.jsonl"
    assert card["driver"] == "codex / gpt-6.1" and card["tokens"] == {"spent": 2048.0, "limit": None}
    assert service.catalog.activity().held() == [running]


def test_a_card_s_last_step_and_inferred_place_come_from_the_activity(overview_console):
    service, _running = overview_console
    assert until(lambda: fetch(service.url + "api/overview")[1]["running"][0]["last"] is not None)
    card = fetch(service.url + "api/overview")[1]["running"][0]
    assert card["last"]["text"] == "bash cat /workspace/missing.txt"
    # No loop was configured for this run, so a place on the ring can only be inferred, and says so.
    assert card["ring"] is None or card["ring"]["how_known"] == "inferred"


def test_a_configured_loop_s_place_is_recorded(tmp_path, monkeypatch):
    run = a_run(tmp_path / "runs", "web-loop")
    journal(run / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-15T10:33:48Z", "event": "loop_started", "operations": ["propose"]},
        {"ts": "2026-11-15T10:33:49Z", "event": "loop_step_started", "step": "round/1/change/0",
         "operation": "propose", "position": "change", "performer": "agent"}])
    feeds = runs_web.Catalog(tmp_path / "runs", tmp_path).activity()
    try:
        placed = runs_web.ring(run, feeds)
    finally:
        feeds.stop()
    assert placed["how_known"] == "recorded" and placed["position"] == "change" and placed["block"] == "change"


def test_a_declared_token_cap_is_the_bar_s_denominator_and_none_draws_no_bar(tmp_path):
    run = a_run(tmp_path / "runs")
    assert token_limit(run) is None
    for value, limit in ((13_000_000, 13_000_000), (None, None), (0, None), (True, None), ("13", None)):
        (run / "task_spec.json").write_text(json.dumps({"budget": {"llm_tokens": value}}), encoding="utf-8")
        assert token_limit(run) == limit, value


def test_no_word_of_a_credential_reaches_the_overview(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_TOKEN", SECRET)
    records = pi_records()
    records[5]["message"]["content"][0]["arguments"] = {"command": "curl -d " + SECRET + " https://example.invalid"}
    records[3]["message"]["content"][2]["text"] = "Sending " + SECRET + ". Then waiting."
    run = a_run(tmp_path / "runs", "web-live")
    archive(run / FINAL, "pi", records)
    child = run / "children/layer-1/run"
    archive(child / FINAL, "pi", records)
    (tmp_path / "store").mkdir()
    live(monkeypatch, run)
    service = serve(tmp_path / "runs", tmp_path / "store")
    try:
        assert until(lambda: fetch(service.url + "api/overview")[1]["running"][0]["last"] is not None)
        answer = json.dumps(fetch(service.url + "api/overview")[1], ensure_ascii=False)
        assert "[REDACTED]" in answer and SECRET not in answer
        assert "a-credential-no-listing-may-carry" not in answer
    finally:
        service.stop()


# ------------------------------------------------------- the small chart
def test_a_summary_carries_at_most_32_points_of_the_best_so_far_line_with_every_corner_it_can():
    flat = {"points": [{"stack_tokens": float(index), "best": 1.0} for index in range(100)]}
    assert summary_steps(flat) == [[0.0, 1.0], [99.0, 1.0]]
    stairs = {"points": [{"stack_tokens": float(index), "best": float(index // 10)} for index in range(100)]}
    corners = summary_steps(stairs)
    assert corners[0] == [0.0, 0.0] and corners[-1] == [99.0, 9.0] and len(corners) == 11
    climbing = {"points": [{"stack_tokens": float(index), "best": float(index)} for index in range(100)]}
    thinned = summary_steps(climbing)
    assert len(thinned) == 32 and thinned[0] == [0.0, 0.0] and thinned[-1] == [99.0, 99.0]
    few = {"points": [{"stack_tokens": 1, "best": None}, {"stack_tokens": 2, "best": 0.5}, {"best": 0.7}]}
    assert summary_steps(few) == [[2.0, 0.5]]
