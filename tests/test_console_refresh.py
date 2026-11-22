"""The console's listing on a host with hundreds of runs: what it reads, and on which thread.

Measured on the control host on 2026-11-22 (401 runs; notes ui-console-slowness-and-blank-card-1122.md): a
pass over the runs root took 4-5 s, every request that found the listing older than 1.5 s made one while
holding the catalog's lock, and the facts cache -- 256 entries, emptied when full, against 714 asked for in
one pass -- never answered once. Answers took 3-17 s, and in a run's first minutes went past the page's 30 s
limit, which emptied the overview.

Every assertion here counts reads or names threads; none times anything. Wall-clock numbers are reported
from the host, never asserted: a test that times itself goes red whenever the host is busy.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pytest

from multivac_rsi import run_facts, runs_web
from multivac_rsi.runs_web import Catalog, serve
from tests.test_runs_web import a_run, fetch

RUNS = 400


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    # A table of this test's own, so what another test left in it cannot answer for this one.
    monkeypatch.setattr(run_facts, "_cache", OrderedDict())


def many_runs(root: Path, count: int = RUNS) -> list[Path]:
    """``count`` runs, each with a ledger and a trajectory: the two journals a listing passes over."""
    out = []
    for index in range(count):
        run = root / f"run-{index:04d}"
        (run / "control").mkdir(parents=True)
        (run / "ledger.jsonl").write_text(json.dumps({"ts": 1000.0 + index, "kind": "note"}) + "\n",
                                          encoding="utf-8")
        (run / "monitor_trajectory.jsonl").write_text(json.dumps({"event": "loop_started"}) + "\n",
                                                      encoding="utf-8")
        out.append(run)
    # Runs with no journal at all are listed too, and their absence is remembered rather than re-read.
    for index in range(10):
        (root / f"bare-{index:02d}").mkdir()
    return out


@pytest.fixture
def journal_reads(monkeypatch):
    """Every journal a listing passes over, by path, as the pass opens it."""
    seen: list[Path] = []
    real = run_facts.stream_lines

    def counting(path, *args, **kwargs):
        seen.append(Path(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(run_facts, "stream_lines", counting)
    return seen


def test_a_second_pass_over_400_unchanged_runs_reads_no_journal(tmp_path, journal_reads):
    many_runs(tmp_path / "runs")
    run_facts.list_facts(tmp_path / "runs")
    first = len(journal_reads)
    assert first >= 2 * RUNS  # every run's ledger and trajectory, once
    journal_reads.clear()
    run_facts.list_facts(tmp_path / "runs")
    assert journal_reads == []


def test_only_the_journals_that_changed_are_read_again(tmp_path, journal_reads):
    runs = many_runs(tmp_path / "runs")
    run_facts.list_facts(tmp_path / "runs")
    touched = runs[7], runs[123], runs[399]
    for run in touched:
        with (run / "ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"ts": 9999.0, "kind": "note", "pad": "x" * 7}) + "\n")
    journal_reads.clear()
    run_facts.list_facts(tmp_path / "runs")
    assert sorted(journal_reads) == sorted(run / "ledger.jsonl" for run in touched)


def test_a_journal_that_appears_is_a_change(tmp_path, journal_reads):
    run = tmp_path / "runs" / "late"
    (run / "control").mkdir(parents=True)
    assert run_facts.read_facts(run).started is None
    (run / "ledger.jsonl").write_text(json.dumps({"ts": 42.0, "kind": "note"}) + "\n", encoding="utf-8")
    assert run_facts.read_facts(run).started == 42.0


def test_the_table_drops_its_least_recent_entry_and_is_never_emptied(tmp_path, monkeypatch, journal_reads):
    monkeypatch.setattr(run_facts, "CACHE_LIMIT", 50)
    many_runs(tmp_path / "runs", count=40)
    run_facts.list_facts(tmp_path / "runs")
    # 40 runs x (span + scores) + 10 bare runs x (span + scores) = 100 asked, 50 kept: the last 50.
    assert len(run_facts._cache) == 50
    journal_reads.clear()
    run_facts.list_facts(tmp_path / "runs")
    # The shipped table was emptied when full, so a pass larger than it found nothing it had kept. Here a pass
    # twice the table's size reads every entry again -- least recently used is exactly that -- but the table
    # is still full afterwards, not empty.
    assert len(run_facts._cache) == 50 and len(journal_reads) == 100


# ------------------------------------------------------------------ the request path
def listed_on(monkeypatch) -> list[str]:
    """The name of each thread that read the runs root, in order."""
    names: list[str] = []
    real = runs_web.list_facts

    def recording(root):
        names.append(threading.current_thread().name)
        return real(root)

    monkeypatch.setattr(runs_web, "list_facts", recording)
    return names


def test_a_served_console_never_reads_the_runs_root_on_a_request(tmp_path, monkeypatch):
    names = listed_on(monkeypatch)
    many_runs(tmp_path / "runs", count=30)
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    service = serve(tmp_path / "runs", tmp_path / "store")
    try:
        at_start = len(names)
        for _ in range(3):
            for path in ("api/runs", "api/overview", "api/desk", "api/storage", "api/activity/web-demo",
                         "api/run/web-demo"):
                status, _body = fetch(service.url + path)
                assert status == 200, path
            time.sleep(runs_web.MIN_REFRESH_S)
        # The requests asked for passes, and the refresher made them.
        deadline = time.monotonic() + 30
        while service.catalog.passes < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        service.stop()
    assert service.catalog.passes >= 2
    on_requests = [name for name in names[at_start:] if name != "catalog-refresh"]
    assert on_requests == []


def test_a_catalog_used_on_its_own_still_reads_when_asked(tmp_path, monkeypatch):
    names = listed_on(monkeypatch)
    a_run(tmp_path / "runs")
    catalog = Catalog(tmp_path / "runs", tmp_path / "store")
    (tmp_path / "runs" / "web-demo-2").mkdir()
    catalog.at = 0.0
    assert [item["name"] for item in catalog.listing()["runs"]].count("web-demo-2") == 1
    assert len(names) == 2  # the constructor's pass and this one


def test_a_write_still_reads_before_it_answers(tmp_path, monkeypatch):
    # A refresh forced by a write waits for a pass the refresher has under way and then makes its own.
    a_run(tmp_path / "runs")
    catalog = Catalog(tmp_path / "runs", tmp_path / "store")
    before = catalog.passes
    (tmp_path / "runs" / "made-by-a-write").mkdir()
    catalog.refresh(force=True)
    assert catalog.passes == before + 1
    assert any(item.name == "made-by-a-write" for item in catalog.facts)


def test_a_console_nobody_asks_reads_nothing(tmp_path, monkeypatch):
    names = listed_on(monkeypatch)
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    service = serve(tmp_path / "runs", tmp_path / "store")
    try:
        time.sleep(2 * runs_web.MIN_REFRESH_S)
    finally:
        service.stop()
    assert names == ["MainThread"]


def test_the_listing_says_running_for_the_run_a_controller_holds(tmp_path, monkeypatch):
    # Worked out once a pass from the resolved paths, and read per request without resolving.
    run = a_run(tmp_path / "runs")
    monkeypatch.setattr(runs_web, "live_runs", lambda: {run.resolve()})
    catalog = Catalog(tmp_path / "runs", tmp_path / "store")
    try:
        assert catalog.running == {run}
        states = {item["name"]: item["state"] for item in catalog.listing()["runs"]}
        assert states["web-demo"] == "running"
        assert [card["run"] for card in runs_web.overview(catalog)["running"]] == ["web-demo"]
    finally:
        catalog.close()


# ------------------------------------------------------------------ the page
node = pytest.mark.skipif(shutil.which("node") is None, reason="no node on this machine")


def _script() -> str:
    return re.findall(r"<script>(.*?)</script>", runs_web.PAGE, re.S)[0]


def _between(script: str, start: str, end: str) -> str:
    return script[script.index(start):script.index(end)]


PAGE_STUBS = r"""
const esc = s => String(s == null ? "" : s);
const fmt = n => String(n);
const isoWhen = ts => String(ts);
const READING = "...";
const MultivacRsiUI = { miniRing() {}, spark() {}, tokens: String };
const box = { innerHTML: "", querySelectorAll: () => [] };
const document = { getElementById: () => box };
const state = { runs: [], filter: "", overview: null, overviewError: "", overviewBusy: false };
const CARD = { run: "the-run", task: "t", driver: "dsh / m", layers: 1, summarised: true, best: null,
               steps: [], ring: null, tokens: {}, placement: null, last: { at: "2026-11-22T17:41:35", text: "said" } };
const ANSWER = { counts: { running: 1, waiting: 0, runs: 1, tasks: 1 }, volume: {}, running: [CARD], waiting: [] };
"""


@node
def test_a_failed_overview_read_keeps_the_card_and_says_it_is_stale(tmp_path):
    script = _script()
    code = PAGE_STUBS + _between(script, "function cardHTML", "\n// --- one run") + r"""
let calls = 0;
async function api(path) {
  calls += 1;
  if (calls === 1) return ANSWER;
  throw new Error("no answer in 30s: " + path);
}
(async () => {
  await loadOverview();
  const first = box.innerHTML;
  await loadOverview();
  console.log(JSON.stringify({ first: first.includes("the-run"), kept: box.innerHTML.includes("the-run"),
                               stale: box.innerHTML.includes('data-stale="1"'), overview: state.overview !== null }));
})();
"""
    probe = tmp_path / "overview.js"
    probe.write_text(code, encoding="utf-8")
    done = subprocess.run(["node", str(probe)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout) == {"first": True, "kept": True, "stale": True, "overview": True}


@node
def test_overview_reads_never_overlap(tmp_path):
    script = _script()
    code = PAGE_STUBS + _between(script, "function cardHTML", "\n// --- one run") + r"""
let calls = 0;
const api = path => { calls += 1; return new Promise(resolve => setTimeout(() => resolve(ANSWER), 100)); };
(async () => {
  await Promise.all([loadOverview(), loadOverview(), loadOverview()]);
  const during = calls;
  await loadOverview();
  console.log(JSON.stringify({ during, after: calls }));
})();
"""
    probe = tmp_path / "overlap.js"
    probe.write_text(code, encoding="utf-8")
    done = subprocess.run(["node", str(probe)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout) == {"during": 1, "after": 2}


@node
def test_the_overview_is_asked_for_beside_the_listing_not_after_it(tmp_path):
    script = _script()
    code = r"""
const order = [];
const state = { busy: false };
const document = { getElementById: () => ({ setAttribute() {}, innerHTML: "" }) };
function drawHead() {} function drawRows() {} function drawSummary() {} function loadDesk() {}
function drawOverview() { order.push("drawOverview"); }
function loadOverview() { order.push("overview asked"); }
const esc = String;
const api = path => new Promise(resolve => setTimeout(() => { order.push(path + " answered");
  resolve({ zone: "UTC", runs: [], sizes: { on: false }, can_launch: false, can_release: false }); }, 50));
""" + _between(script, "async function load()", "\ndocument.getElementById(\"rows\")") + r"""
(async () => { await load(); console.log(JSON.stringify(order)); })();
"""
    probe = tmp_path / "load.js"
    probe.write_text(code, encoding="utf-8")
    done = subprocess.run(["node", str(probe)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout) == ["overview asked", "api/runs answered", "drawOverview"]
