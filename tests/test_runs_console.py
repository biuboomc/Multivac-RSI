"""The console reads a run correctly and reclaims it only through the storage guards."""

from __future__ import annotations

import curses
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from multivac_rsi import runs_web, storage
from multivac_rsi.runs import (Console, GROUPS, HERE, SizeScan, cache_path, load_sizes,
                          lock_path, operator_ssh, score_text, site_roots, web_public_base)
from multivac_rsi.run_facts import FRAMEWORK_STEP, cycle, list_facts, read_facts, receipts


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    """A size scan holds a lock in the console's cache directory (multivac_rsi.runs.lock_path); a test's goes
    in its own temporary folder, not in the home directory of whoever runs the suite."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))


@pytest.fixture(autouse=True)
def _consoles_closed(monkeypatch):
    """Every console a test makes is closed after it. A run screen starts the activity feeds' worker, which
    otherwise outlives the test and wakes every two seconds for the rest of the session."""
    made = []
    real_init = Console.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(Console, "__init__", init)
    yield made
    for console in made:
        console.close()


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n" if not isinstance(payload, str) else payload,
                    encoding="utf-8")


def journal(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def layered_run(root: Path, name: str = "layered-demo") -> Path:
    """A three-layer run that submitted twice, with a committed layer version."""
    run = root / name
    # Every layer of a stack is configured with the layer plugin, so the top
    # config's own package is the layer task; the real one is at the bottom.
    base = {"package": "/somewhere/examples/task_packages/fewshots_p008_aes_sbox_circuit",
            "task_setup": {"options": {"evaluation": {"plugin": "solver-checker"}}}}
    write(run / "control/run_config.json",
          {"package": "/somewhere/examples/task_packages/rsi_layer",
           "agent": {"harness": "claude-code", "driver": {"model": "claude-opus-5-5"},
                     # A real config also carries the gateway and the worker environment.
                     "env": {"SECRET_LOOKING_VALUE": "must-never-be-read"}},
           "task_setup": {"options": {"evaluation": {"plugin": "layer",
                                                   "options": {"base_config": base}}}}})
    write(run / "control/layer/history.json",
          {"schema_version": "multivac_rsi.layer.v1", "index": 2,
           "rounds": [{"round": 1, "attempt_id": "att-a", "score": 0.0192},
                      {"round": 2, "attempt_id": "att-b", "score": 0.0096}]})
    write(run / "control/monitor_result.json",
          {"ok": False, "stop": "task_finalization_failed",
           "task_finalization": {"activations": [{"id": "a001", "kind": "round",
                                                  "decision": {"kind": "commit", "version": "v001"}}]}})
    journal(run / "ledger.jsonl",
            [{"ts": 1000.0, "kind": "note", "wall_s": 0.0, "gpu_s": 0.0, "tokens": 0},
             {"ts": 8200.0, "kind": "llm", "wall_s": 7200.0, "gpu_s": 0.0, "tokens": 1500},
             {"ts": 8200.0, "kind": "lease", "wall_s": 7200.0, "gpu_s": 0.0, "tokens": 0,
              "note": "role=agent state=RELEASED"}])
    (run / "children/l001-abc").mkdir(parents=True)
    return run


def plain_run(root: Path, name: str = "single-demo") -> Path:
    """A run with no layer above it, whose attempts are only in the trajectory."""
    run = root / name
    write(run / "control/run_config.json",
          {"package": "/somewhere/examples/task_packages/rsibench_aime26_harbor",
           "agent": {"harness": "dsh", "driver": {"model": "deepseek-v4.1-flash"}}})
    # Enough filler that the first attempt sits beyond the tail window.
    rows = [{"ts": "x", "event": "infer.status", "ok": True} for _ in range(6000)]
    rows.insert(0, {"event": "eval.last_result", "attempt_id": "eval-1", "aggregate": 0.0333})
    rows.insert(1, {"event": "reference_completed", "attempt_id": "ref-1",
                    "metrics": {"accuracy": 0.3167}})
    # The same attempt reported twice must count once.
    rows += [{"event": "eval.last_result", "attempt_id": "eval-2", "metrics": {"accuracy": 0.6333}},
             {"event": "eval.last_result", "attempt_id": "eval-2", "metrics": {"accuracy": 0.6333}}]
    journal(run / "monitor_trajectory.jsonl", rows)
    journal(run / "ledger.jsonl", [{"ts": 10.0, "kind": "note", "wall_s": 0.0}])
    return run


def test_a_stacks_height_is_the_top_layers_index_not_the_config_nesting(tmp_path):
    """A stack nests through child runs, so one config wrapper can mean three layers."""
    run = layered_run(tmp_path)
    facts = read_facts(run)
    assert facts.layers == 3
    # Not "rsi_layer", which is what every layer of the stack is configured as.
    assert facts.task == "fewshots_p008_aes_sbox_circuit"
    assert facts.harness == "claude-code" and facts.model == "claude-opus-5-5"
    assert facts.scores == (0.0192, 0.0096)
    assert facts.stop == "task_finalization_failed"
    assert facts.children == 1
    assert len(facts.activations) == 1


def test_an_attempt_at_the_top_of_a_long_journal_is_still_counted(tmp_path):
    """A tail-only reader would lose the first attempts of a long run."""
    run = plain_run(tmp_path)
    assert (run / "monitor_trajectory.jsonl").stat().st_size > 256 * 1024
    facts = read_facts(run)
    # Two distinct attempts; the duplicate report and the reference are not attempts.
    assert sorted(facts.scores) == [0.0333, 0.6333]
    assert facts.layers == 1


def test_the_listing_says_nothing_about_a_runs_environment(tmp_path):
    """Whatever a run config carries beside the description stays unread."""
    layered_run(tmp_path)
    blob = json.dumps([vars(item) | {"path": str(item.path)} for item in list_facts(tmp_path)],
                      default=str)
    assert "must-never-be-read" not in blob and "SECRET_LOOKING_VALUE" not in blob


def test_scores_read_as_a_count_and_a_range_without_assuming_a_direction(tmp_path):
    """A gap task improves downwards, an accuracy task upwards; the column claims neither."""
    facts = read_facts(layered_run(tmp_path))
    assert score_text(facts) == "2 0.0096…0.0192"
    facts.scores = ()
    assert score_text(facts) == "0"


def store_with_shared_payload(tmp_path):
    """Two runs linking one store object, and one run holding a file of its own."""
    store, runs = tmp_path / "store", tmp_path / "runs"
    (store / "objects/aa").mkdir(parents=True)
    shared = store / "objects/aa/payload"
    shared.write_bytes(b"s" * 4096)
    (store / "objects/aa/complete").write_text("", encoding="utf-8")
    for name in ("run-one", "run-two"):
        run = runs / name
        (run / "control").mkdir(parents=True)
        os.link(shared, run / "linked.bin")
    (runs / "run-one/own.bin").write_bytes(b"o" * 2048)
    return runs, store


def test_the_consoles_sizes_are_the_same_accounting_as_storage_status(tmp_path):
    """The scanner must not grow a second opinion about what a release frees."""
    runs, store = store_with_shared_payload(tmp_path)
    report = {item["run"]: item for item in storage.status(runs, store)["runs"]}
    scan = SizeScan(runs, store)
    scan.run()
    assert scan.reclaim == {name: item["reclaim_if_released_bytes"] for name, item in report.items()}
    # A payload two runs link comes back on neither release.
    assert scan.reclaim["run-two"] == 0
    assert scan.reclaim["run-one"] == 2048
    assert scan.total["run-one"] == 4096 + 2048


def test_release_refuses_a_pinned_or_busy_run_through_the_storage_guards(tmp_path, monkeypatch):
    """The console adds no path around the guards that protect a run."""
    runs, store = store_with_shared_payload(tmp_path)
    run = runs / "run-one"
    asked = []

    class Window:
        def getmaxyx(self):
            return (24, 100)

    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(Console, "ask", lambda self, window, prompt: asked.pop(0))

    storage.pin(run)
    asked[:] = ["delete"]
    console.release(Window(), read_facts(run))
    assert "pinned" in console.message and run.is_dir()

    storage.pin(run, remove=True)
    monkeypatch.setattr(storage, "controller_active", lambda path: True)
    asked[:] = ["delete"]
    console.release(Window(), read_facts(run))
    assert "controller" in console.message and run.is_dir()


def test_delete_happens_only_when_the_run_name_is_typed_back(tmp_path, monkeypatch):
    """A y/n is too cheap a gate for an irreversible removal."""
    runs, store = store_with_shared_payload(tmp_path)
    run = runs / "run-one"
    os.utime(run / "control", (time.time() - 10000, time.time() - 10000))
    answers = []

    class Window:
        def getmaxyx(self):
            return (24, 100)

    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(Console, "ask", lambda self, window, prompt: answers.pop(0))
    monkeypatch.setattr(storage, "controller_active", lambda path: False)

    answers[:] = ["delete", "yes"]
    console.release(Window(), read_facts(run))
    assert console.message == "cancelled" and run.is_dir()

    answers[:] = ["delete", "run-one"]
    console.release(Window(), read_facts(run))
    assert not run.is_dir() and "deleted run-one" in console.message
    # The shared payload stays: the other run still links it.
    assert (store / "objects/aa/payload").is_file()


def test_collecting_says_so_when_every_payload_is_still_linked(tmp_path, monkeypatch):
    runs, store = store_with_shared_payload(tmp_path)

    class Window:
        def getmaxyx(self):
            return (24, 100)

    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(Console, "ask", lambda self, window, prompt: pytest.fail("must not ask"))
    console.collect(Window())
    assert "still linked" in console.message
def test_a_finished_scan_is_remembered_and_the_next_console_starts_from_it(tmp_path):
    """Measuring a full volume takes tens of minutes; a console that forgot would be useless."""
    runs, store = store_with_shared_payload(tmp_path)
    cache = tmp_path / "cache/sizes.json"
    scan = SizeScan(runs, store, cache=cache)
    scan.run()
    remembered = load_sizes(cache)
    assert remembered["total"]["run-one"] == 4096 + 2048
    assert remembered["reclaim"] == scan.reclaim
    assert remembered["measured_at"] > 0

    console = Console(runs, store, quiet_s=0.0, cache=cache, sizes=True)
    assert {item.name: item.reclaim_bytes for item in console.facts} == scan.reclaim


def test_a_missing_or_damaged_cache_is_not_an_error(tmp_path):
    runs, store = store_with_shared_payload(tmp_path)
    assert load_sizes(tmp_path / "cache/none.json") == {}
    damaged = tmp_path / "cache/bad.json"
    damaged.parent.mkdir(parents=True)
    damaged.write_text("{not json", encoding="utf-8")
    assert load_sizes(damaged) == {}
    # What the volume really holds, measured by the product's own scanner, so the
    # claim below is about where a number came from rather than about a size
    # written out by hand here.
    truth = SizeScan(runs, store)
    truth.run()
    assert set(truth.total) == {"run-one", "run-two"} and truth.completed_at

    console = Console(runs, store, quiet_s=0.0, cache=damaged, sizes=True)
    # The damaged file contributed nothing: not through `remembered`, and not as a
    # size on any run. Until 2026-11-25 this was `all(total_bytes is None)`, which
    # is a different claim and a race -- the same reload() starts the size scan and
    # then publishes what it already has through resort(), so on a fast machine the
    # first runs are measured before __init__ returns. That is the console doing its
    # job ("the columns fill in as runs are counted"), and a run's number can only
    # be one the scan measured; what a damaged cache must never do is put a number
    # of its own there, which is what these two lines say.
    assert console.remembered == {}
    assert console.scan_note == "measuring", "the sizes path has to have been taken"
    assert len(console.facts) == 2, "an empty list would satisfy every claim below"
    assert all(item.total_bytes in (None, truth.total[item.name]) for item in console.facts)
    assert all(item.reclaim_bytes in (None, truth.reclaim[item.name]) for item in console.facts)


def test_with_nothing_remembered_the_size_columns_start_empty(tmp_path):
    """The other half of that claim, in a console with no scan of its own to race.

    While another console measures this volume, ScanGuard starts no scan here, so
    a size on this screen could only have come from the cache -- and a damaged
    cache remembers nothing, so the columns are empty. Which is the assertion the
    test above carried until the scan it starts itself grew fast enough to beat it.
    """
    runs, store = store_with_shared_payload(tmp_path)
    damaged = tmp_path / "cache/bad.json"
    damaged.parent.mkdir(parents=True)
    damaged.write_text("{not json", encoding="utf-8")
    lock = lock_path(runs, store)
    lock.parent.mkdir(parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [sys.executable, "-c", "import fcntl, sys, time\n"
         "handle = open(sys.argv[1], 'a+')\nfcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
         "print('held', flush=True)\ntime.sleep(60)\n", str(lock)],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        console = Console(runs, store, quiet_s=0.0, cache=damaged, sizes=True)
        assert console.scan is None, "no scan may start while another console holds the lock"
        assert console.scan_note == "another console is measuring this volume"
        assert len(console.facts) == 2, "an empty list would satisfy the claim below"
        assert all(item.total_bytes is None and item.reclaim_bytes is None for item in console.facts)
    finally:
        holder.kill()
        holder.wait(10)


def test_the_cache_is_separate_for_each_pair_of_roots(tmp_path):
    assert cache_path(tmp_path, tmp_path / "a") != cache_path(tmp_path, tmp_path / "b")


def test_the_progress_line_names_the_phase_rather_than_looking_stuck(tmp_path):
    """Indexing the store happens before any run is measured, and takes minutes."""
    runs, store = store_with_shared_payload(tmp_path)
    scan = SizeScan(runs, store)
    assert scan.progress() == "indexing store"
    scan.run()
    assert scan.progress() == ""


def test_the_roots_come_from_the_site_profile_so_neither_is_typed_by_hand(tmp_path):
    """Both roots are written down already; a mistyped path is a needless way to fail."""
    profile = tmp_path / "site.json"
    profile.write_text(json.dumps({
        "schema_version": "multivac_rsi.site.v1",
        "runs_root": "/somewhere/rsi/runs",
        "values": {"rsi_root": "/somewhere/rsi"},
    }), encoding="utf-8")
    runs_root, store = site_roots(profile)
    assert runs_root == Path("/somewhere/rsi/runs")
    # Where every run config puts it: {site:rsi_root}/artifact_objects.
    assert store == Path("/somewhere/rsi/artifact_objects")


def test_a_profile_that_records_neither_root_is_skipped_rather_than_half_used(tmp_path):
    profile = tmp_path / "site.json"
    profile.write_text(json.dumps({"runs_root": "/only/this"}), encoding="utf-8")
    assert site_roots(profile) == (None, None)
    damaged = tmp_path / "bad.json"
    damaged.write_text("{not json", encoding="utf-8")
    assert site_roots(damaged) == (None, None)


def test_opening_the_console_reads_no_run_size_at_all(tmp_path):
    """Measuring a volume reads every file of every run; the plain listing must not."""
    runs, store = store_with_shared_payload(tmp_path)
    console = Console(runs, store, quiet_s=0.0, cache=tmp_path / "c.json")
    assert console.show_sizes is False
    assert console.scan is None, "no scan may start before it is asked for"
    assert all(item.total_bytes is None and item.reclaim_bytes is None for item in console.facts)
    # Sorting by a number nothing has measured is not offered.
    assert "size" not in console.orders


def test_asking_for_sizes_starts_the_scan_and_withdrawing_stops_it(tmp_path):
    runs, store = store_with_shared_payload(tmp_path)
    console = Console(runs, store, quiet_s=0.0, cache=tmp_path / "c.json")
    console.measure(True)
    assert console.show_sizes and console.scan is not None
    assert "size" in console.orders
    console.scan.join(timeout=30)
    console.resort()  # what each redraw does, and where measured bytes reach the rows
    assert any(item.total_bytes for item in console.facts)

    console.order = "size"
    console.measure(False)
    assert console.show_sizes is False and console.scan is None
    assert all(item.total_bytes is None for item in console.facts)
    # A sort that is no longer offered must not be left selected.
    assert console.order == "activity"


def test_a_scan_asked_to_stop_remembers_nothing(tmp_path):
    """Half a volume's numbers must not be cached as if they were the whole."""
    runs, store = store_with_shared_payload(tmp_path)
    cache = tmp_path / "c.json"
    scan = SizeScan(runs, store, cache=cache)
    scan.stopped.set()
    scan.run()
    assert load_sizes(cache) == {}
    assert scan.reclaim == {}


def two_tasks(tmp_path):
    """Four runs: two of one task under two drivers, two of another."""
    runs = tmp_path / "runs"
    for name, task, harness, model in (
        ("a-opus", "fewshots_p008_aes_sbox_circuit", "claude-code", "claude-opus-5-5"),
        ("b-dsh", "fewshots_p008_aes_sbox_circuit", "dsh", "deepseek-v4.1-flash"),
        ("c-opus", "miplib2017_primal", "claude-code", "claude-opus-5-5"),
        ("d-opus", "miplib2017_primal", "claude-code", "claude-opus-5-5"),
    ):
        run = runs / name
        write(run / "control/run_config.json",
              {"package": f"/p/examples/task_packages/{task}",
               "agent": {"harness": harness, "driver": {"model": model}}})
        journal(run / "ledger.jsonl", [{"ts": 10.0, "kind": "note"}])
    (tmp_path / "store/objects").mkdir(parents=True)
    return runs, tmp_path / "store"


def test_grouping_puts_a_heading_before_each_groups_runs_and_keeps_every_run(tmp_path):
    runs, store = two_tasks(tmp_path)
    console = Console(runs, store, quiet_s=0.0)
    assert [kind for kind, _ in console.shown] == ["run"] * 4

    console.group = "task"
    rows = console.shown
    assert [kind for kind, _ in rows].count("group") == 2
    # Every run still appears exactly once, under its own heading.
    listed = [item.name for kind, item in rows if kind == "run"]
    assert sorted(listed) == ["a-opus", "b-dsh", "c-opus", "d-opus"]
    assert len(console.group_runs("miplib2017_primal")) == 2

    console.group = "driver"
    assert len(console.group_runs("claude-code / claude-opus-5-5")) == 3
    console.group = "agent"
    assert len(console.group_runs("dsh")) == 1
    assert len(console.group_runs("claude-code")) == 3


def test_a_heading_is_not_a_run_so_watching_it_does_nothing(tmp_path):
    runs, store = two_tasks(tmp_path)
    console = Console(runs, store, quiet_s=0.0)
    console.group = "task"
    console.cursor = 0
    assert isinstance(console.selected, tuple) and console.selected[0] == "group"
    assert console.selected_run is None
    console.cursor = 1
    assert console.selected_run is not None


def test_releasing_a_group_needs_its_name_and_reports_what_was_refused(tmp_path, monkeypatch):
    """One pinned run in the group must be named, not quietly skipped."""
    runs, store = two_tasks(tmp_path)
    for name in ("c-opus", "d-opus"):
        import os
        import time
        os.utime(runs / name / "control", (time.time() - 10000,) * 2)
    answers = []

    class Window:
        def getmaxyx(self):
            return (24, 100)

    console = Console(runs, store, quiet_s=0.0)
    console.group = "task"
    monkeypatch.setattr(Console, "ask", lambda self, window, prompt: answers.pop(0))
    monkeypatch.setattr(storage, "controller_active", lambda path: False)
    storage.pin(runs / "d-opus")

    answers[:] = ["delete", "wrong-name"]
    console.release_group(Window(), "miplib2017_primal")
    assert console.message.startswith("cancelled") and (runs / "c-opus").is_dir()

    answers[:] = ["delete", "miplib2017_primal"]
    console.release_group(Window(), "miplib2017_primal")
    assert not (runs / "c-opus").is_dir(), "the releasable run should be gone"
    assert (runs / "d-opus").is_dir(), "the pinned run must survive"
    assert "d-opus" in console.message and "pinned" in console.message
    # The other task is untouched.
    assert (runs / "a-opus").is_dir() and (runs / "b-dsh").is_dir()


def test_every_grouping_the_console_offers_can_be_applied(tmp_path):
    runs, store = two_tasks(tmp_path)
    console = Console(runs, store, quiet_s=0.0)
    for name in GROUPS:
        console.group = name
        assert console.shown, name


# The two faults an operator hit ------------------------------------------------


class Screen:
    """Enough of a curses window to draw a whole list into."""

    def __init__(self, height=24, width=120):
        self.size = (height, width)
        self.lines: dict = {}

    def getmaxyx(self):
        return self.size

    def erase(self):
        self.lines.clear()

    def addnstr(self, y, x, text, n, attr=0):
        self.lines[y] = self.lines.get(y, "")[:x] + text[:n]

    def clrtoeol(self):
        pass

    def noutrefresh(self):
        pass


def test_a_volume_that_will_not_answer_does_not_end_the_console(tmp_path, monkeypatch):
    """statvfs on a shared volume can block and can fail. Reading it inside the
    redraw froze one console and then ended it with a traceback over the screen
    it had been drawing, so the header says so instead."""
    runs, store = two_tasks(tmp_path)
    console = Console(runs, store, quiet_s=0.0)
    console.facts = list_facts(runs)

    monkeypatch.setattr("multivac_rsi.runs.shutil.disk_usage",
                        lambda path: (_ for _ in ()).throw(OSError(5, "Input/output error")))
    console.volume = type(console.volume)(store, every_s=0.0)
    screen = Screen()
    for _ in range(3):  # sample, then read what the sample left
        console.draw_list(screen)
        time.sleep(0.2)
    assert "volume unreadable" in screen.lines[0], screen.lines[0]
    assert "runs" in screen.lines[0], "the listing is still drawn"

    # And once it answers again, the numbers come back without a restart.
    monkeypatch.undo()
    time.sleep(0.2)
    console.draw_list(screen)
    time.sleep(0.3)
    console.draw_list(screen)
    assert "volume " in screen.lines[0] and "unreadable" not in screen.lines[0], screen.lines[0]


def test_the_volume_is_never_read_on_the_drawing_path(tmp_path, monkeypatch):
    """A redraw happens on every keypress, so it may not make a filesystem call
    that can block for minutes."""
    runs, store = two_tasks(tmp_path)
    console = Console(runs, store, quiet_s=0.0)
    called = []
    answer = shutil.disk_usage(store)

    def sample(path):
        called.append(threading.current_thread().name)
        return answer

    monkeypatch.setattr("multivac_rsi.runs.shutil.disk_usage", sample)
    console.volume = type(console.volume)(store, every_s=3600.0)
    for _ in range(5):
        console.draw_list(Screen())
    time.sleep(0.3)
    assert called, "the volume is still sampled"
    assert all(name != "MainThread" for name in called), called
    assert len(called) == 1, "sampled once for five redraws, not five times"



def test_remote_banner_offers_connection_help_without_assuming_forwarding_is_missing(tmp_path, monkeypatch):
    runs, store = two_tasks(tmp_path)
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 55000 203.0.113.4 22")
    monkeypatch.setenv("USER", "operator")
    console = Console(runs, store, quiet_s=0.0)
    console.web_console(True)
    try:
        banner = console.web_banner()
        assert console.web.url in banner
        assert "SSH forwarding help: ?" in banner
        assert "ssh -N -L" not in banner, "full instructions belong in the help screen"
        assert "(read-only)" in banner, "a page that may not reclaim says so"
        assert "if unreachable" in console.message and "press ?" in console.message
    finally:
        console.web_console(False)
    assert console.web is None and "closed" in console.message


def test_a_tunnel_hint_without_an_ssh_session_says_so_rather_than_guessing(tmp_path, monkeypatch):
    runs, store = two_tasks(tmp_path)
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    console = Console(runs, store, quiet_s=0.0)
    console.web_console(True)
    try:
        assert console.web.tunnel().endswith("<how you reach this host>")
    finally:
        console.web_console(False)


def test_the_tunnel_names_the_destination_the_site_recorded(tmp_path, monkeypatch):
    """An operator copied the arrival address out of this banner and got a
    connection timed out: behind a gateway that address is carrier-NAT and only
    the server can see it. The route in belongs to the deployment, so when the
    profile states one it is what the banner prints."""
    runs, store = two_tasks(tmp_path)
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 55000 100.64.0.1 22")
    monkeypatch.setenv("USER", "operator")
    console = Console(runs, store, quiet_s=0.0, operator_ssh="the-alias-that-works")
    console.web_console(True)
    try:
        help_text = console.web.connection_help(console.operator_ssh)
        assert "Host the-alias-that-works" in help_text and "100.64.0.1" not in help_text
        assert "ssh the-alias-that-works" in help_text
        assert console.web.tunnel(console.operator_ssh) in help_text
    finally:
        console.web_console(False)


def test_the_destination_is_read_from_the_profile_and_is_optional(tmp_path):
    profile = tmp_path / "site.json"
    profile.write_text(json.dumps({"operator_ssh": "operator@gateway"}), encoding="utf-8")
    assert operator_ssh(profile) == "operator@gateway"
    # A deployment that has not recorded one gets the placeholder, not a guess.
    profile.write_text(json.dumps({"runs_root": "/srv/runs"}), encoding="utf-8")
    assert operator_ssh(profile) == ""
    assert operator_ssh(tmp_path / "absent.json") == ""


def test_with_a_proxy_in_front_the_banner_gives_one_address_and_no_tunnel(tmp_path, monkeypatch):
    """The operator is already on this host and asked not to have to tunnel to
    look at the page. Where the deployment fronts the machine with something
    authenticated, there is nothing to tunnel."""
    runs, store = two_tasks(tmp_path)
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 55000 203.0.113.4 22")
    console = Console(runs, store, quiet_s=0.0, operator_ssh="an-alias",
                      public_base="https://console.example.org/jupyter/proxy/{port}/")
    console.web_console(True)
    try:
        banner = console.web_banner()
        assert "ssh -N -L" not in banner and "an-alias" not in banner, banner
        assert f"/proxy/{console.web.port}/{console.web.token}/" in banner
        assert "(read-only)" in banner
        assert "no tunnel" in console.message and "ssh" not in console.message
    finally:
        console.web_console(False)


def test_local_console_opens_its_url_without_ssh_instructions(tmp_path, monkeypatch):
    for key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        monkeypatch.delenv(key, raising=False)
    runs, store = two_tasks(tmp_path)
    console = Console(runs, store, quiet_s=0.0, operator_ssh="an-alias")
    console.web_console(True)
    try:
        assert console.web.url in console.web_banner()
        assert "SSH" not in console.web_banner()
        assert "ssh -N -L" not in console.web.connection_help()
    finally:
        console.web_console(False)


def test_the_proxy_template_is_read_from_the_site_profile(tmp_path, monkeypatch):
    profile = tmp_path / "site.json"
    profile.write_text(json.dumps(
        {"web_public_base": "https://console.example.org/jupyter/proxy/{port}/"}), encoding="utf-8")
    assert web_public_base(profile).endswith("/proxy/{port}/")
    # No field and nothing to find: no address, rather than a guessed one.
    profile.write_text(json.dumps({"runs_root": "/srv/runs"}), encoding="utf-8")
    assert web_public_base(profile) == ""


def test_a_fixed_path_proxy_needs_no_port_in_the_address(tmp_path):
    """A proxy can route by port, or serve one fixed path. The second shape has
    no port to substitute, and refusing it would leave such a deployment with
    no way to say its own address at all."""
    runs, store = two_tasks(tmp_path)
    service = runs_web.serve(runs, store, quiet_s=0.0, host="127.0.0.1", port=0,
                             path_secret=False)
    try:
        by_port = service.public_url("https://console.example.org/proxy/{port}/")
        assert by_port == f"https://console.example.org/proxy/{service.port}/"
        # Written without a trailing slash, to check it is still a prefix.
        assert service.public_url("https://console.example.org/runs") == \
            "https://console.example.org/runs/"
        assert service.public_url("") == ""
        assert service.connection_help("my-cluster", public_base="https://x.example.org/runs/") \
            == "Open in your browser: https://x.example.org/runs/"
    finally:
        service.stop()


def test_an_unconfigured_proxy_is_not_discovered_from_platform_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_DAEMON_JUPYTER_BASE_URL", "/some-platform-path")
    monkeypatch.setenv("BRAIN_DAEMON_JUPYTER_PORT", "1234")
    typed = tmp_path / "site.json"
    typed.write_text(json.dumps(
        {"web_public_base": "https://typed-in.example.org/proxy/{port}/"}), encoding="utf-8")
    assert web_public_base(typed).startswith("https://typed-in.example.org")
    blank = tmp_path / "blank.json"
    blank.write_text("{}", encoding="utf-8")
    assert web_public_base(blank) == ""


def test_the_banner_names_the_rights_the_page_was_given(tmp_path):
    """A page that may stop a run is not read-only, whatever it may not do to
    storage: the two are separate permissions and the label has to follow both."""
    runs, store = two_tasks(tmp_path)
    for release, launch, expected in ((False, False, "(read-only)"),
                                      (True, False, "(may reclaim)"),
                                      (False, True, "(may start and stop runs)"),
                                      (True, True, "(may reclaim and start and stop runs)")):
        console = Console(runs, store, quiet_s=0.0, web_release=release, web_launch=launch)
        console.web_console(True)
        try:
            assert expected in console.web_banner(), (release, launch)
        finally:
            console.web_console(False)


@pytest.mark.parametrize("extra, expected", [([], 8765), (["--web-port", "9876"], 9876)])
def test_web_entry_uses_a_stable_port_and_prints_reconnect_help(tmp_path, monkeypatch, capsys, extra, expected):
    from multivac_rsi import runs as module
    runs, store = two_tasks(tmp_path)
    monkeypatch.setenv("SSH_TTY", "/dev/pts/1")
    monkeypatch.setattr(module, "site_roots", lambda _site: (runs, store))
    monkeypatch.setattr(module, "operator_ssh", lambda _site: "my-cluster")
    monkeypatch.setattr(module, "web_public_base", lambda _site: "")
    monkeypatch.setattr(module, "open_browser", lambda _url: None)
    actual_serve = runs_web.serve
    requested = []

    def serve_for_test(*args, **kwargs):
        requested.append(kwargs["port"])
        # Keep the test isolated from the real default port, while exercising
        # the actual server startup, emitted help and shutdown.
        kwargs["port"] = 0
        service = actual_serve(*args, **kwargs)
        monkeypatch.setattr(service.thread, "join", lambda: None)
        return service

    monkeypatch.setattr(runs_web, "serve", serve_for_test)
    assert module.main(["--web", *extra]) == 0
    assert requested == [expected]
    text = capsys.readouterr().out
    assert "Host my-cluster" in text and "LocalForward" in text
    assert "does not change an existing SSH connection" in text


def test_remote_browser_is_not_opened_on_the_control_host(monkeypatch):
    from multivac_rsi import runs as module
    import webbrowser
    opened = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("SSH_TTY", "/dev/pts/1")
    module.open_browser("http://127.0.0.1:8765/test/")
    assert opened == []
    for key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        monkeypatch.delenv(key, raising=False)
    module.open_browser("http://127.0.0.1:8765/test/")
    assert opened == ["http://127.0.0.1:8765/test/"]


def test_the_trail_screen_reads_a_run_as_what_happened(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "trail-demo"
    journal(run / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-06T03:07:44Z", "event": "method", "ok": True, "decision": "allow",
         "declared": "GEPA rollout: the parent's own figure on each instance"},
        {"ts": "2026-11-06T03:20:04Z", "event": "submit", "ok": True,
         "aggregate": 1.4728758176399233, "changed_surface": "solver"},
    ])
    console = Console(runs, store, quiet_s=0.0)
    lines = console.trail_display(read_facts(run), 120)
    text = "\n".join(line for line, _ink in lines)
    assert "method" in text and "submit" in text
    assert "GEPA rollout" in text
    assert "1.4728758176399233" in text
    assert "03:07:44" in text or "11:07:44" in text  # local time of the stamp


def test_the_trail_screen_shows_waiting_as_waiting_and_not_as_content(tmp_path):
    """The shape of a real layered run: 619 of its 712 rows were layer.await."""
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "trail-waits"
    rows = [{"ts": "2026-11-07T14:00:00Z", "event": "layer_activation_closed", "ok": True,
             "decision": "no_decision", "turns": 40, "answered_turns": 40}]
    rows += [{"ts": "2026-11-07T14:00:01Z", "event": "layer.await", "ok": True,
              "schema": "multivac_rsi.monitor.trajectory.v1"} for _ in range(300)]
    journal(run / "monitor_trajectory.jsonl", rows)
    console = Console(runs, store, quiet_s=0.0)
    lines = console.trail_display(read_facts(run), 120)
    assert len(lines) < 20, "300 rows of waiting must not become 300 lines"
    waiting = [line for line, ink in lines if ink == "dim"]
    assert len(waiting) == 1
    assert "waiting" in waiting[0] and "300x" in waiting[0]
    assert "layer.await" in waiting[0]
    assert any("no_decision" in line for line, _ink in lines)


def test_a_failed_row_is_inked_as_bad_rather_than_read_as_ordinary(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "trail-bad"
    journal(run / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-07T23:03:29Z", "event": "agent_session_end", "ok": False,
         "stop_reason": "missing_session_report"}])
    console = Console(runs, store, quiet_s=0.0)
    lines = console.trail_display(read_facts(run), 120)
    assert lines[0][1] == "bad"
    assert any("missing_session_report" in line for line, _ink in lines)


def test_a_run_with_no_trajectory_yet_reads_as_nothing_rather_than_failing(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "trail-empty"
    journal(run / "ledger.jsonl", [{"ts": 1000.0, "kind": "note"}])
    console = Console(runs, store, quiet_s=0.0)
    assert console.trail_display(read_facts(run), 120) == []


def module_source(module) -> str:
    """A module's own text, read from its file.

    Not ``inspect.getsource``: that slices the file *on disk* using the line
    numbers recorded when the module was imported, so once the file has been
    edited since -- which is every run of this suite against a working tree --
    it returns whatever now sits at those lines. It handed this suite the body
    of ``draw_curve`` when asked for ``draw_run``, and the assertion then
    passes or fails depending on how many lines someone added above.
    """
    return Path(module.__file__).read_text(encoding="utf-8")


def method_body(source: str, name: str) -> str:
    """One method's text, located by its name rather than by a line number."""
    head = f"\n    def {name}("
    start = source.index(head) + 1
    rest = source.find("\n    def ", start + 1)
    return source[start:rest if rest != -1 else len(source)]


def test_the_watch_screen_advertises_every_reading_it_can_open(tmp_path):
    """A screen nothing points at is a screen nobody opens."""
    from multivac_rsi import runs as module
    source = module_source(module)
    for label in ("v what happened", "b what it charged",
                  "l the loop", "m what it measured"):
        assert label in source, f"the watch footer does not advertise {label!r}"
    for call in ("self.trail(window, watching)",
                 "self.charges_screen(window, watching)",
                 "self.cycle_screen(window, watching)",
                 "self.measured_screen(window, watching)"):
        assert call in method_body(source, "loop"), f"{call} is not wired to a key"


def test_the_charges_screen_shows_the_lease_and_every_entry(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "charge-demo"
    journal(run / "ledger.jsonl", [
        {"ts": 1000.0, "kind": "lease", "ref": "lease-9e2d201ad062", "charged": True,
         "note": "role=agent state=RELEASED", "wall_s": 8264.2, "gpu_s": 0.0, "tokens": 0,
         "data": {"role": "agent", "state": "RELEASED", "provisioning_s": 42.36}},
        {"ts": 1002.0, "kind": "llm_request", "ref": "driver-request:abc", "charged": False,
         "note": "", "wall_s": 0.0, "gpu_s": 0.0, "tokens": 0, "data": {"state": "reserved"}},
        {"ts": 1004.0, "kind": "llm", "ref": "driver-request:abc", "charged": True,
         "note": "", "wall_s": 2.0, "gpu_s": 0.0, "tokens": 129762,
         "data": {"state": "settled"}},
    ])
    console = Console(runs, store, quiet_s=0.0)
    text = "\n".join(line for line, _ink in console.spend_display(read_facts(run), 110))
    assert "leases it held" in text
    assert "lease-9e2d201ad062" in text and "state=RELEASED" in text
    assert "wall 2.30h" in text
    assert "every charge" in text
    assert "129,762" in text
    assert "not charged" in text


def test_the_charges_screen_says_so_when_no_lease_was_recorded(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "charge-none"
    journal(run / "ledger.jsonl", [
        {"ts": 1000.0, "kind": "llm", "ref": "driver-request:abc", "charged": True,
         "note": "", "wall_s": 1.0, "gpu_s": 0.0, "tokens": 5, "data": {}}])
    console = Console(runs, store, quiet_s=0.0)
    text = "\n".join(line for line, _ink in console.spend_display(read_facts(run), 110))
    assert "the ledger records no lease for this run" in text


def test_every_long_reading_of_a_run_shares_one_scrolling_screen(tmp_path):
    """Five screens, one loop: a scroll fixed in one must not need fixing five times.

    The journal screen is the fifth, added for v0.2 item 4. It is the reason the
    key tuple is asserted rather than the screens alone: a new reading that
    opens its own loop would still pass the first half of this test.
    """
    from multivac_rsi import runs as module
    source = module_source(module)
    for name in ("trail", "journal_screen", "charges_screen", "cycle_screen",
                 "measured_screen"):
        assert "self.scroll_screen(" in method_body(source, name), \
            f"{name} does not scroll through the shared screen"
    assert 'key in (ord("v"), ord("b"), ord("l"), ord("m"), ord("J"))' \
        in method_body(source, "loop")



# --- the loop: which of the six positions a run is in, and every step taken ---

SCHEMA = "multivac_rsi.monitor.trajectory.v1"


def step_row(ts: str, step_id: str, operation: str, performer: str = "plugin") -> dict:
    """One ``loop_step_started``, shaped as loop_host writes it."""
    return {"ts": ts, "event": "loop_step_started", "schema": SCHEMA, "step": step_id,
            "operation": operation, "position": step_id.split("/")[2],
            "performer": performer}


def loop_run(root: Path, name: str, rows) -> Path:
    """A run whose trajectory records a declared loop and nothing else of note."""
    run = root / name
    write(run / "control/run_config.json",
          {"package": "/somewhere/examples/task_packages/rsibench_iea37_windfarm",
           "agent": {"harness": "dsh", "driver": {"model": "deepseek-v4.1-flash"}}})
    journal(run / "ledger.jsonl", [{"ts": 1000.0, "kind": "note", "wall_s": 0.0}])
    journal(run / "monitor_trajectory.jsonl", rows)
    return run


def whole_lap(**started) -> list:
    """One lap that touched all six positions, five declared and one framework-owned."""
    opening = {"ts": "2026-11-06T03:00:00Z", "event": "loop_started", "schema": SCHEMA,
               "rounds": 2, "depth": 1, "free_positions": [], "agent_positions": [],
               "operations": ["check", "edit", "frame", "look", "record"]}
    opening.update(started)
    return [
        opening,
        step_row("2026-11-06T03:00:01Z", "round/1/observe/0", "look"),
        step_row("2026-11-06T03:00:02Z", "round/1/observe->change/0", "frame"),
        step_row("2026-11-06T03:00:03Z", "round/1/change/0", "edit"),
        step_row("2026-11-06T03:00:04Z", "round/1/change->experiment/0", "check"),
        # The position no operator fills leaves this behind instead.
        {"ts": "2026-11-06T03:05:00Z", "event": "loop_framework_evaluation", "schema": SCHEMA,
         "ok": True, "step": "round/1/experiment/0", "attempt_id": "att-cc81ab80dc"},
        step_row("2026-11-06T03:05:01Z", "round/1/experiment->observe/0", "record"),
        {"ts": "2026-11-06T03:05:02Z", "event": "loop_finished", "schema": SCHEMA,
         "rounds_run": 1, "stopped": "score_reached"},
    ]


def test_one_lap_reads_as_all_six_positions_in_cycle_order(tmp_path):
    """Three fills and the three connections between them, in the order of a lap."""
    loop = cycle(loop_run(tmp_path, "loop-full", whole_lap()))
    assert loop["configured"] is True and loop["reason"] == ""
    assert [row["position"] for row in loop["positions"]] == [
        "observe", "observe->change", "change", "change->experiment",
        "experiment", "experiment->observe"]
    assert [row["order"] for row in loop["positions"]] == [1, 2, 3, 4, 5, 6]
    assert [row["fill"] for row in loop["positions"]] == [True, False, True, False, True, False]
    assert [row["block"] for row in loop["positions"]] == [
        "observe", "", "change", "", "experiment", ""]
    # Every position has a step, and the one at experiment came from the
    # framework event: a reader of loop_step_started alone sees five of six.
    assert [row["steps"] for row in loop["positions"]] == [1, 1, 1, 1, 1, 1]
    assert [row["state"] for row in loop["positions"]] == [
        "ran", "ran", "ran", "ran", "framework", "ran"]
    assert loop["positions"][4]["operations"] == []
    assert loop["steps"][4]["framework"] is True
    assert loop["steps"][4]["operation"] == FRAMEWORK_STEP
    assert ("attempt_id", "att-cc81ab80dc") in loop["steps"][4]["about"]
    # A lap that came all the way round ends on the connection that closes it.
    assert loop["at"] == "experiment->observe"
    assert (loop["at_step"], loop["of"]) == (6, 6)
    assert loop["at_round"] == 1 and loop["positions"][5]["current"] is True
    assert loop["rounds_declared"] == 2 and loop["rounds_run"] == 1
    assert loop["finished"] is True and loop["stopped"] == "score_reached"
    assert loop["unreached"] == []
    assert [step["operation"] for step in loop["steps"]] == [
        "look", "frame", "edit", "check", FRAMEWORK_STEP, "record"]
    assert [("performer", "plugin")] == loop["steps"][0]["about"]


def test_a_run_with_no_loop_says_so_instead_of_showing_six_empty_positions(tmp_path):
    """The shape of a real layered run: it decides its own order, so it declares none."""
    rows = [{"ts": "2026-11-07T14:00:00Z", "event": "layer_activation_opened", "ok": True,
             "round": 1}]
    rows += [{"ts": "2026-11-07T14:00:01Z", "event": "layer.await", "ok": True,
              "schema": SCHEMA} for _ in range(50)]
    loop = cycle(loop_run(tmp_path, "loop-none", rows))
    assert loop["configured"] is False
    assert loop["positions"] == [] and loop["steps"] == []
    assert "no loop was configured for it" in loop["reason"]
    # Not an error and not a zero: the fields a view reads are all answerable.
    assert loop["at"] is None and loop["at_step"] is None and loop["of"] == 6
    assert loop["rounds_run"] is None and loop["laps_seen"] == 0


def test_a_position_declared_but_not_reached_is_not_a_position_left_empty(tmp_path):
    """Four silences, and the view must not spell them all "nothing here"."""
    rows = [
        {"ts": "2026-11-06T03:00:00Z", "event": "loop_started", "schema": SCHEMA,
         "rounds": "until_stop", "depth": 2,
         "operations": ["check", "edit", "look", "record"],
         "free_positions": ["observe->change"],
         "agent_positions": ["experiment->observe"],
         "unoccupied": {"observe->change": "this algorithm observes and mutates in one step"}},
        step_row("2026-11-06T03:00:01Z", "round/1/observe/0", "look"),
        step_row("2026-11-06T03:00:02Z", "round/1/change/0", "edit", performer="human"),
    ]
    loop = cycle(loop_run(tmp_path, "loop-part", rows))
    by_name = {row["position"]: row for row in loop["positions"]}
    assert by_name["observe"]["state"] == "ran"
    assert by_name["change"]["state"] == "ran"
    assert by_name["change"]["performers"] == ["human"]
    # Declared nobody, with the reason the declaration recorded.
    assert by_name["observe->change"]["state"] == "empty"
    assert by_name["observe->change"]["reason"].startswith("this algorithm observes")
    # Declared, and the run simply has not got there yet.
    assert by_name["change->experiment"]["state"] == "unreached"
    assert by_name["change->experiment"]["steps"] == 0
    # The harness owns this one however it is declared.
    assert by_name["experiment"]["state"] == "framework"
    # The Agent's, which is neither an operation nor an absence.
    assert by_name["experiment->observe"]["state"] == "agent"
    # Each of the five reads as different words, not as five blanks.
    assert len({row["says"] for row in loop["positions"]}) == 5
    assert loop["unreached"] == ["check", "record"]
    assert loop["at"] == "change" and loop["at_step"] == 3
    assert loop["rounds_declared"] == "until_stop"
    assert loop["rounds_run"] is None and loop["laps_seen"] == 1
    assert loop["finished"] is False and loop["depth"] == 2
    assert loop["accounted"] is True


def test_a_run_that_recorded_no_reasons_does_not_claim_the_declaration_gave_none(tmp_path):
    """free_positions has carried two meanings; only what both agree on is shown.

    Until da6bf738 it meant "no operation is accountable for this position" and
    after it means "declared nobody, with a reason". ac001-val-gepa-20261106a
    was launched before that commit landed the same day, so its own record has
    free positions and no reasons at all.
    """
    loop = cycle(loop_run(tmp_path, "loop-old", whole_lap(
        free_positions=["observe->change", "experiment"],
        operations=["check", "edit", "look", "record"])))
    assert loop["accounted"] is False
    assert all(row["reason"] == "" for row in loop["positions"])
    # experiment is in free_positions here, and is still the harness's.
    assert loop["positions"][4]["state"] == "framework"


def test_a_nested_loops_step_keeps_its_own_place_and_is_not_counted_above(tmp_path):
    """A step id can carry the step it ran inside: round/1/change/0/round/1/observe/0."""
    rows = [
        {"ts": "2026-11-06T03:00:00Z", "event": "loop_started", "schema": SCHEMA,
         "rounds": 1, "depth": 2, "operations": ["edit", "inner"],
         "free_positions": [], "agent_positions": []},
        step_row("2026-11-06T03:00:01Z", "round/1/change/0", "edit"),
        {"ts": "2026-11-06T03:00:02Z", "event": "loop_step_started", "schema": SCHEMA,
         "step": "round/1/change/0/round/1/observe/0", "operation": "inner",
         "position": "observe", "performer": "agent"},
    ]
    loop = cycle(loop_run(tmp_path, "loop-nested", rows))
    assert [step["nested"] for step in loop["steps"]] == [0, 1]
    assert loop["steps"][1]["position"] == "observe" and loop["steps"][1]["round"] == 1
    by_name = {row["position"]: row for row in loop["positions"]}
    # The inner step belongs to the lower loop, so this loop's observe is untouched.
    assert by_name["observe"]["steps"] == 0 and by_name["observe"]["state"] == "unreached"
    assert by_name["change"]["steps"] == 1
    # And "where it is" is a position of this loop, not of the one inside it.
    assert loop["at"] == "change"
    assert loop["unreached"] == []


def test_the_loop_is_read_from_the_top_of_a_journal_and_not_its_tail(tmp_path):
    """loop_started is written before the first lap, so a tail reader loses the shape."""
    rows = whole_lap()
    rows[1:1] = [{"ts": "x", "event": "eval.wait", "ok": True, "schema": SCHEMA}
                 for _ in range(6000)]
    run = loop_run(tmp_path, "loop-long", rows)
    assert (run / "monitor_trajectory.jsonl").stat().st_size > 256 * 1024
    loop = cycle(run)
    assert loop["configured"] is True and loop["depth"] == 1
    assert len(loop["steps"]) == 6


def test_the_loop_screen_shows_the_six_positions_and_every_atomic_operation(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = loop_run(runs, "loop-screen", whole_lap())
    console = Console(runs, store, quiet_s=0.0)
    lines = console.cycle_display(read_facts(run), 120)
    text = "\n".join(line for line, _ink in lines)
    assert "2 rounds declared" in text and "1 run" in text and "depth 1" in text
    # This run finished, so it is not "now" anywhere.
    assert "ended at experiment->observe" in text and "step 6 of 6" in text
    assert "now at" not in text
    for position in ("observe", "observe->change", "change", "change->experiment",
                     "experiment", "experiment->observe"):
        assert position in text
    for operation in ("look", "frame", "edit", "check", "record"):
        assert operation in text
    assert FRAMEWORK_STEP in text
    assert "att-cc81ab80dc" in text
    assert "every atomic operation (6)" in text
    # The position the loop is in is marked by a glyph and by words, so the
    # palette's "nothing by colour alone" holds.
    marked = [line for line, _ink in lines if HERE in line]
    assert len(marked) == 2 and any("experiment->observe" in line for line in marked)
    assert any(ink == "good" for _line, ink in lines)


def test_the_loop_screen_on_a_run_with_no_loop_reads_as_having_none(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = loop_run(runs, "loop-screen-none",
                   [{"ts": "2026-11-07T14:00:01Z", "event": "layer.await", "ok": True}])
    console = Console(runs, store, quiet_s=0.0)
    lines = console.cycle_display(read_facts(run), 120)
    text = "\n".join(line for line, _ink in lines)
    assert "this run has no configured loop" in text
    assert "no loop was configured for it" in text
    # No table of six empty rows, and no crash reading one.
    assert "observe->change" not in text


def test_the_measured_screen_never_shows_a_score_without_its_scale(tmp_path):
    """1.9255725086499347 is that number on test, over 7 instances, as a ratio."""
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = loop_run(runs, "loop-receipts", whole_lap())
    write(run / "final_evaluation/baseline-solver/receipt.json",
          {"adapter": "solver-checker", "evaluator_fingerprint": "sha256:abc",
           "metadata": {"split": "test", "instances": 7, "score": "ratio"},
           "metrics": {"feasible_rate": 1.0, "mean_lut_ratio": 1.9255725086499347}})
    write(run / "heval/evaluation_runs/att-cc81ab80dc/receipt.json",
          {"adapter": "solver-checker",
           "metadata": {"split": "validation", "instances": 5, "score": "ratio"},
           "metrics": {"mean_lut_ratio": 1.4728758176399233}})
    # A receipt whose metadata recorded no scale at all.
    write(run / "heval/evaluation_runs/att-nothing/receipt.json",
          {"adapter": "solver-checker", "metadata": {}, "metrics": {"mean_lut_ratio": 2.0}})
    console = Console(runs, store, quiet_s=0.0)
    lines = console.measured_display(read_facts(run), 120)
    text = "\n".join(line for line, _ink in lines)
    assert "1.9255725086499347" in text
    assert "split test" in text and "instances 7" in text and "score ratio" in text
    # The same run's attempt was measured on a different split, which is the
    # whole reason a bare number cannot be reported.
    assert "1.4728758176399233" in text
    assert "split validation" in text and "instances 5" in text
    assert "final" in text and "attempt" in text
    assert "not reportable" in text
    assert any(ink == "bad" for _line, ink in lines)


def test_the_measured_screen_says_so_when_a_run_produced_no_receipt(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = loop_run(runs, "loop-no-receipts", whole_lap())
    console = Console(runs, store, quiet_s=0.0)
    lines = console.measured_display(read_facts(run), 120)
    assert [line for line, _ink in lines] == ["this run has produced no receipt"]


def test_a_probes_numbered_arm_is_named_by_the_probe_and_not_by_its_index(tmp_path):
    """Found on real data: all seven probe receipts of one run read as "0".

    A probe fans out and numbers its arms, so the directory a receipt sits in
    is a bare index. Labelling by that directory made the list of receipts
    seven identical rows with the ids only in the paths underneath them.
    """
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = loop_run(runs, "probe-labels", whole_lap())
    for probe in ("probe-144be3969e", "probe-3e4f13333f"):
        write(run / f"heval/probe_evaluation/evaluation_runs/{probe}/0/receipt.json",
              {"metadata": {"split": "validation", "instances": 5, "score": "ratio"},
               "metrics": {"mean_lut_ratio": 1.3}})
    rows = receipts(run)
    assert [row["label"] for row in rows] == ["probe-144be3969e", "probe-3e4f13333f"]
    assert all(row["probe"] is True and row["final"] is False for row in rows)
    # The full path is still there for a reader who wants the arm.
    assert rows[0]["where"].endswith("probe-144be3969e/0")


# --- the journal itself, and starting from somewhere ---------------------
#
# The trail is a reading of the trajectory. These are the rows.


def test_the_journal_screen_shows_every_field_a_row_carries(tmp_path):
    """A real ``monitor_rules_layered`` row, from ac001-val-gepa-20261106a.

    This example used to be that run's ``loop_step_started`` rows, until
    ``NOTABLE`` gained the four fields a loop step is. Re-measured on the same
    run afterwards: 69 of its 198 rows still carry no field ``NOTABLE`` names,
    and this is one of them -- its six fields are the whole of what the monitor
    was told to enforce, and the trail shows it as a bare event name. The
    journal screen is where such a row can be read.
    """
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "journal-demo"
    journal(run / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-06T03:07:44Z", "event": "monitor_rules_layered",
         "schema": "multivac_rsi.monitor.trajectory.v1", "declarations": 10,
         "forbid_patterns": 9, "sources": ["task", "user"],
         "required_submission_fields": ["rationale", "changed_surface"]},
        {"ts": "2026-11-06T03:20:04Z", "event": "submit", "ok": True,
         "attempt_id": "att-cc81ab80dc", "aggregate": 1.4728758176399233},
    ])
    console = Console(runs, store, quiet_s=0.0)
    facts = read_facts(run)
    trail = "\n".join(line for line, _ink in console.trail_display(facts, 120))
    assert "forbid_patterns" not in trail, "the trail has no name for that row's fields"
    text = "\n".join(line for line, _ink in console.journal_display(facts, 120))
    assert "monitor_rules_layered" in text
    assert "forbid_patterns" in text and "declarations" in text
    assert "required_submission_fields" in text and "changed_surface" in text
    # Numbered by place in the file, so a reader can say which row they mean.
    assert "#0" in text and "#1" in text


def test_the_journal_screen_says_what_the_file_is_made_of(tmp_path):
    """The shape of a real layered run: 619 of 712 rows were the same wait."""
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = runs / "journal-waits"
    rows = [{"ts": "2026-11-07T14:00:00Z", "event": "layer_started", "ok": True}]
    rows += [{"ts": "2026-11-07T14:00:01Z", "event": "layer.await", "ok": True}
             for _ in range(300)]
    rows += [{"ts": "2026-11-07T23:00:00Z", "event": "child_run_finished", "ok": False,
              "returncode": 1}]
    journal(run / "monitor_trajectory.jsonl", rows)
    console = Console(runs, store, quiet_s=0.0)
    lines = console.journal_display(read_facts(run), 120)
    text = "\n".join(line for line, _ink in lines)
    assert "302 rows" in text
    head = text.splitlines()[:6]
    assert any("layer.await" in line and "300" in line for line in head), head
    # The failed row is marked as failed and not left looking like the rest.
    assert any(ink == "bad" for _line, ink in lines)


def test_a_journal_with_nothing_in_it_is_not_an_error(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    (runs / "empty-demo" / "control").mkdir(parents=True)
    console = Console(runs, store, quiet_s=0.0)
    lines = console.journal_display(read_facts(runs / "empty-demo"), 120)
    assert [line for line, _ink in lines] == ["0 rows recorded"]


def test_starting_a_run_can_continue_a_generation_or_resume_a_node(tmp_path, monkeypatch):
    """``scripts/launch_example.py`` takes --parent-run and --from-node and
    ``run_control.launch`` passes both on; the console asked for neither, so a
    continuation could be started by hand and not from the console."""
    from multivac_rsi import run_control

    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    plain_run(runs)
    calls = []

    def record(site_path, site, example, run_id, **rest):
        calls.append({"example": example, "run_id": run_id, **rest})
        return {"check_ok": True, "ok": True, "pid": 4242}

    monkeypatch.setattr(run_control, "launch", record)
    monkeypatch.setattr(run_control, "examples", lambda repo=None: ["demo-config"])
    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(console, "site", lambda: (tmp_path / "site.json", {}))
    monkeypatch.setattr(console, "draw_list", lambda window: None)
    answers = ["demo-config", "new-run", "", "single-demo", "single-demo:node-7", "yes"]
    monkeypatch.setattr(console, "ask", lambda window, prompt: answers.pop(0))
    monkeypatch.setattr(curses, "doupdate", lambda: None)
    console.start_run(None)
    assert answers == [], f"a prompt went unasked: {answers}"
    assert len(calls) == 2, calls
    for call in calls:
        assert call["parent_run"] == "single-demo"
        assert call["from_node"] == "single-demo:node-7"
    assert calls[0]["check_only"] is True
    assert "launched new-run" in console.message


def test_a_launch_with_no_continuation_passes_none_and_not_an_empty_string(tmp_path,
                                                                          monkeypatch):
    """An empty answer is no answer; ``launch`` must not be handed ``""``."""
    from multivac_rsi import run_control

    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    plain_run(runs)
    calls = []
    monkeypatch.setattr(run_control, "launch",
                        lambda site_path, site, example, run_id, **rest:
                        calls.append(rest) or {"check_ok": True, "ok": True})
    monkeypatch.setattr(run_control, "examples", lambda repo=None: ["demo-config"])
    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(console, "site", lambda: (tmp_path / "site.json", {}))
    monkeypatch.setattr(console, "draw_list", lambda window: None)
    answers = ["demo-config", "new-run", "", "", "", "yes"]
    monkeypatch.setattr(console, "ask", lambda window, prompt: answers.pop(0))
    monkeypatch.setattr(curses, "doupdate", lambda: None)
    console.start_run(None)
    assert calls and calls[0]["parent_run"] is None and calls[0]["from_node"] is None


# --- restore, compare, and pinning one node -------------------------------


def scored_run(root: Path, name: str, best: float, task: str = "rsibench_gpqa") -> Path:
    """A run with the task spec a curve needs, a reference and one scored attempt."""
    run = root / name
    write(run / "control/run_config.json",
          {"package": f"/somewhere/examples/task_packages/{task}",
           "agent": {"harness": "codex", "driver": {"model": "gpt-6.1"}}})
    write(run / "task_spec.json",
          {"task_id": task, "extra": {"evaluation_goals": {
              "baseline": {"metric": "accuracy"},
              "targets": [{"metrics": [{"id": "accuracy", "direction": "maximize"}]}]}}})
    journal(run / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-01T00:00:00Z", "event": "reference_completed", "ok": True,
         "attempt_id": "ref-1", "metrics": {"accuracy": 0.30}},
        {"ts": "2026-11-01T01:00:00Z", "event": "submit", "ok": True,
         "attempt_id": "att-1", "aggregate": best},
        {"ts": "2026-11-01T01:00:00Z", "event": "eval.last_result", "ok": True,
         "attempt_id": "att-1", "aggregate": best},
    ])
    journal(run / "ledger.jsonl", [{"ts": 10.0, "kind": "note", "wall_s": 0.0}])
    return run


def test_the_console_restores_an_object_the_collect_moved_to_trash(tmp_path, monkeypatch):
    runs, store = tmp_path / "runs", tmp_path / "store"
    (store / "objects").mkdir(parents=True)
    digest = "b" * 64
    (store / "trash" / f"{digest}@100").mkdir(parents=True)
    plain_run(runs)
    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(console, "ask", lambda window, prompt: digest)
    console.restore(None)
    assert (store / "objects" / digest).is_dir(), console.message
    assert digest[:12] in console.message
    console.restore(None)
    assert "trash" in console.message


def test_the_console_restores_nothing_that_is_not_a_digest(tmp_path, monkeypatch):
    runs, store = tmp_path / "runs", tmp_path / "store"
    (store / "objects").mkdir(parents=True)
    plain_run(runs)
    console = Console(runs, store, quiet_s=0.0)
    for bad in ("../../etc", "b" * 63, "B" * 64, "*"):
        monkeypatch.setattr(console, "ask", lambda window, prompt, answer=bad: answer)
        console.restore(None)
        assert "sha256" in console.message, (bad, console.message)
    monkeypatch.setattr(console, "ask", lambda window, prompt: "")
    console.restore(None)
    assert console.message == "cancelled"
    assert not list((store / "objects").iterdir())


def test_comparing_picked_runs_reads_them_on_one_axis(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    scored_run(runs, "cmp-a", 0.42)
    scored_run(runs, "cmp-b", 0.51)
    console = Console(runs, store, quiet_s=0.0)
    console.picked = {"cmp-a", "cmp-b"}
    text = "\n".join(line for line, _ink in console.compare_display(120))
    assert "cmp-a" in text and "cmp-b" in text
    assert "accuracy" in text and "maximize" in text
    assert "0.51" in text and "0.42" in text
    assert "comparable" in text


def test_comparing_names_what_makes_two_runs_incomparable(tmp_path):
    """run_compare already decides this, so the console must not decide it again."""
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    scored_run(runs, "cmp-a", 0.42, task="rsibench_gpqa")
    scored_run(runs, "cmp-other", 0.91, task="posttrain_aime26")
    console = Console(runs, store, quiet_s=0.0)
    console.picked = {"cmp-a", "cmp-other"}
    text = "\n".join(line for line, _ink in console.compare_display(120))
    assert "different tasks" in text
    assert "rsibench_gpqa" in text and "posttrain_aime26" in text


def test_a_run_with_no_curve_is_named_as_such_rather_than_left_out(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    scored_run(runs, "cmp-a", 0.42)
    plain_run(runs, "cmp-nocurve")
    console = Console(runs, store, quiet_s=0.0)
    console.picked = {"cmp-a", "cmp-nocurve"}
    text = "\n".join(line for line, _ink in console.compare_display(120))
    assert "cmp-nocurve" in text


def test_comparing_nothing_says_how_to_pick_instead_of_drawing_an_empty_axis(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    scored_run(runs, "cmp-a", 0.42)
    console = Console(runs, store, quiet_s=0.0)
    text = "\n".join(line for line, _ink in console.compare_display(120))
    assert "nothing picked" in text and "press c" in text


def test_a_pick_survives_a_reload_and_a_run_that_went_away_does_not(tmp_path):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    scored_run(runs, "cmp-a", 0.42)
    scored_run(runs, "cmp-b", 0.51)
    console = Console(runs, store, quiet_s=0.0)
    console.toggle_pick(read_facts(runs / "cmp-a"))
    console.toggle_pick(read_facts(runs / "cmp-b"))
    assert console.picked == {"cmp-a", "cmp-b"}
    console.toggle_pick(read_facts(runs / "cmp-a"))
    assert console.picked == {"cmp-b"}
    shutil.rmtree(runs / "cmp-b")
    console.reload()
    text = "\n".join(line for line, _ink in console.compare_display(120))
    assert "nothing picked" in text, text


def test_a_recorded_node_can_be_pinned_with_a_reason(tmp_path, monkeypatch):
    from multivac_rsi.run_nodes import NODES_DIR, PIN

    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = plain_run(runs)
    node = run / NODES_DIR / "node-7"
    node.mkdir(parents=True)
    write(node / "node.json", {"kind": "startup", "recorded_at": 1.0, "bytes": 4096})
    console = Console(runs, store, quiet_s=0.0)
    facts = read_facts(run)
    answers = ["node-7", "the gen0 weights"]
    monkeypatch.setattr(console, "ask", lambda window, prompt: answers.pop(0))
    console.pin_node(None, facts)
    assert answers == [], f"a prompt went unasked: {answers}"
    assert (node / PIN).is_file(), console.message
    assert "the gen0 weights" in (node / PIN).read_text(encoding="utf-8")
    assert not (run / "control/storage_pin.json").exists()
    # Again, and it unpins -- and asks no reason, because there is none to record.
    answers[:] = ["node-7"]
    console.pin_node(None, facts)
    assert answers == []
    assert not (node / PIN).exists()


def test_an_empty_node_means_the_whole_run_and_still_records_the_reason(tmp_path,
                                                                       monkeypatch):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = plain_run(runs)
    console = Console(runs, store, quiet_s=0.0)
    answers = ["", "keeping this one for the report"]
    monkeypatch.setattr(console, "ask", lambda window, prompt: answers.pop(0))
    console.pin_node(None, read_facts(run))
    marker = run / "control/storage_pin.json"
    assert marker.is_file(), console.message
    assert "keeping this one for the report" in marker.read_text(encoding="utf-8")


def test_pinning_a_node_that_was_never_recorded_says_so(tmp_path, monkeypatch):
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    run = plain_run(runs)
    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(console, "ask", lambda window, prompt: "nope")
    console.pin_node(None, read_facts(run))
    assert "not recorded" in console.message


def test_every_operation_the_listing_offers_has_a_key(tmp_path):
    from multivac_rsi import runs as module
    source = module_source(module)
    body = method_body(source, "loop")
    for key, what in (('ord("G")', "restore"), ('ord("c")', "pick for compare"),
                      ('ord("C")', "the compare screen"), ('ord("P")', "pin a node")):
        assert key in body, f"{what} has no key on the listing"


# --- the console defects found driving both consoles on 11-12 ----------------


def minimised_run(root: Path, name: str = "gap-demo", scores=(1.5, 1.2, 1.3)) -> Path:
    """A run whose metric improves downwards, scored three times after its reference."""
    run = root / name
    write(run / "control/run_config.json",
          {"package": "/somewhere/examples/task_packages/epfl_lut6_synthesis",
           "agent": {"harness": "claude-code", "driver": {"model": "claude-opus-5-5"}}})
    write(run / "task_spec.json",
          {"task_id": "epfl6", "extra": {"evaluation_goals": {
              "baseline": {"metric": "relative_gap"},
              "targets": [{"metrics": [{"id": "relative_gap", "direction": "minimize"}]}]}}})
    rows = [{"ts": "2026-11-06T03:00:00Z", "event": "reference_completed", "ok": True,
             "attempt_id": "ref-1", "metrics": {"relative_gap": 1.9}}]
    for n, score in enumerate(scores, 1):
        at = f"2026-11-06T0{3 + n}:20:04Z"
        rows += [{"ts": at, "event": "submit", "ok": True, "attempt_id": f"att-{n}",
                  "aggregate": score},
                 {"ts": at, "event": "eval.last_result", "ok": True, "attempt_id": f"att-{n}",
                  "aggregate": score}]
    journal(run / "monitor_trajectory.jsonl", rows)
    journal(run / "ledger.jsonl", [{"ts": 1762398000.0, "kind": "note", "wall_s": 0.0}])
    return run


def test_the_list_best_follows_the_declared_direction_and_is_the_detail_pages_best(tmp_path):
    """gepa listed best 2.116 (the largest) for a minimised metric whose detail
    page said 1.279; the list and the detail now read one attempt set."""
    from multivac_rsi.run_facts import AttemptSummaries, attempt_summary, chart
    run = minimised_run(tmp_path)
    curve = chart(run)
    attempts = [p["score"] for p in curve["points"] if p["kind"] != "reference"]
    summary = attempt_summary(run)
    assert summary["direction"] == "minimize"
    assert summary["attempts"] == len(attempts) == 3
    assert summary["best"] == min(attempts) == 1.2
    assert summary["gain"] == pytest.approx(0.3), "an improvement is positive in either direction"

    facts = list_facts(tmp_path)
    summaries = AttemptSummaries()
    summaries.apply_to(facts)
    summaries.wait()
    summaries.apply_to(facts)
    assert facts[0].attempts == summary
    assert score_text(facts[0]) == "3 best 1.2↓"


def test_every_console_time_is_in_one_zone_whatever_the_process_zone(tmp_path, monkeypatch):
    """The page listed 03:07 and the terminal 11:07 for one start; the terminal's
    attempts were UTC beside a local window. One zone, printed beside it."""
    from multivac_rsi.run_facts import ZONE, clock
    monkeypatch.setenv("TZ", "Asia/Shanghai")
    time.tzset()
    try:
        assert ZONE == "UTC"
        assert clock(1762398420.0) == "11-06 03:07"
        assert clock("2026-11-06T03:07:00Z") == "11-06 03:07", "seconds and ISO text agree"
        console = Console(tmp_path, tmp_path, quiet_s=0.0)
        minimised_run(tmp_path)
        console.reload()
        screen = Screen(height=60, width=160)
        console.draw_list(screen)
        assert "started UTC" in screen.lines[1]
        console.draw_run(screen, console.facts[0])
        drawn = "\n".join(screen.lines.values())
        assert "11-06 03:00 →" in drawn and " UTC" in drawn
        assert "11-06 04:20" in drawn, "an attempt's time is the same zone as the window"
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


def test_the_list_finds_a_run_launched_from_it_once_the_run_appears(tmp_path, monkeypatch):
    """The launch returns before the controller makes the run directory, so the
    one reload after it found nothing and the new run was missing until r."""
    from multivac_rsi import run_control
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    plain_run(runs)
    monkeypatch.setattr(run_control, "launch", lambda *args, **rest: {"check_ok": True, "ok": True})
    monkeypatch.setattr(run_control, "examples", lambda repo=None: ["demo-config"])
    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(console, "site", lambda: (tmp_path / "site.json", {}))
    monkeypatch.setattr(console, "draw_list", lambda window: None)
    answers = ["demo-config", "fresh-run", "", "", "", "yes"]
    monkeypatch.setattr(console, "ask", lambda window, prompt: answers.pop(0))
    monkeypatch.setattr(curses, "doupdate", lambda: None)
    console.start_run(None)
    assert console.expecting and console.expecting[0] == "fresh-run"
    assert "fresh-run" not in [item.name for item in console.facts]
    plain_run(runs, "fresh-run")  # the controller gets there
    console.look_for_launch()
    assert console.selected_run is not None and console.selected_run.name == "fresh-run"
    assert console.expecting is None


def test_keys_typed_for_a_prompt_that_never_opened_are_not_shortcuts(tmp_path, monkeypatch):
    """A stop on a row whose controller was gone asked nothing, and the run
    name typed for it went to the list: t regrouped it, s re-sorted it."""
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    plain_run(runs)
    console = Console(runs, store, quiet_s=0.0)
    monkeypatch.setattr(console, "site", lambda: (tmp_path / "site.json",
                                                  {"records_root": str(tmp_path / "records")}))
    flushed = []
    monkeypatch.setattr(curses, "flushinp", lambda: flushed.append(True))
    asked = []
    monkeypatch.setattr(console, "ask", lambda window, prompt: asked.append(prompt) or "")
    console.stop_run(None, console.facts[0])
    assert not asked and flushed, "refused without a prompt, and the typed-ahead keys dropped"


def test_a_prompt_hands_the_list_back_its_refresh_pace(monkeypatch):
    """ask() left the window non-blocking with no timeout, so after any prompt
    getch returned at once and the list redrew as fast as it could."""
    from multivac_rsi.runs import REFRESH_MS

    class Window(Screen):
        def __init__(self):
            super().__init__()
            self.calls = []

        def refresh(self):
            pass

        def nodelay(self, on):
            self.calls.append(("nodelay", on))

        def timeout(self, ms):
            self.calls.append(("timeout", ms))

        def getstr(self, y, x, n):
            return b"typed"

    for name in ("echo", "noecho", "curs_set"):
        monkeypatch.setattr(curses, name, lambda *args: None)
    window = Window()
    assert Console.ask(Console.__new__(Console), window, "name:") == "typed"
    assert window.calls[-1] == ("timeout", REFRESH_MS)


def operator_stopped_run(root: Path, name: str = "stopped-demo") -> Path:
    """What a controller from before the fix left: stop null, a ControllerStop."""
    run = plain_run(root, name)
    write(run / "control/monitor_result.json", {"ok": False, "stop": None})
    write(run / "control/runtime_failure.json",
          {"error_type": "ControllerStop", "failure_stage": None})
    return run


def test_a_stopped_run_lists_as_stopped_and_says_who_stopped_it(tmp_path):
    run = operator_stopped_run(tmp_path)
    facts = read_facts(run)
    assert facts.state == "stopped" and facts.stop == "controller_signal"
    write(run / "control/stop_request.json",
          {"reason": "operator_stop", "by": "someone", "via": "terminal console",
           "at": 1762398420.0})
    facts = read_facts(run)
    assert facts.state == "stopped" and facts.stop == "operator_stop"
    assert facts.verdict["ok"] is False
    assert "stopped by someone from the terminal console at 11-06 03:07:00 UTC" in facts.verdict["line"]


def test_the_run_screen_shows_the_verdict_and_its_reason(tmp_path):
    facts = read_facts(layered_run(tmp_path))
    assert facts.verdict["line"].startswith("failed · stop task_finalization_failed")
    console = Console(tmp_path, tmp_path, quiet_s=0.0)
    screen = Screen(height=40, width=140)
    console.draw_run(screen, facts)
    drawn = "\n".join(screen.lines.values())
    assert "verdict" in drawn and "task_finalization_failed" in drawn
    assert "the final evaluation did not complete" in drawn


def test_reclaiming_everything_lists_each_run_at_once_and_measures_nothing_first(tmp_path,
                                                                               monkeypatch):
    """D froze the screen for 17 minutes and then showed four totals. The first
    pass now lists every run, what would refuse it and its last measured size,
    and the exact plan is only computed when asked for."""
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    plain_run(runs, "quiet-one")
    plain_run(runs, "pinned-one")
    write(runs / "pinned-one/control/storage_pin.json", {"reason": "keep"})
    (runs / "not-a-run").mkdir()
    for name in ("quiet-one", "pinned-one"):
        os.utime(runs / name / "ledger.jsonl", (1.0, 1.0))
        os.utime(runs / name / "monitor_trajectory.jsonl", (1.0, 1.0))
    console = Console(runs, store, quiet_s=60.0)
    console.remembered = {"measured_at": time.time() - 60, "reclaim": {"quiet-one": 5 << 30}}
    monkeypatch.setattr(storage, "reclaim", lambda *a, **k: pytest.fail("the exact plan ran first"))
    monkeypatch.setattr(console, "draw_list", lambda window: None)
    monkeypatch.setattr(curses, "doupdate", lambda: None)
    shown = []
    monkeypatch.setattr(console, "scroll_screen",
                        lambda window, title, make, top=False: shown.append(make(160)))
    answers = ["trajectories", "no", ""]
    monkeypatch.setattr(console, "ask", lambda window, prompt: answers.pop(0))
    console.reclaim_all(None)
    assert answers == [] and console.message == "cancelled"
    text = "\n".join(line for line, _ink in shown[0])
    assert "release  quiet-one" in text and "5.0G" in text
    assert "refused  pinned-one" in text and "pinned" in text
    assert "stray    not-a-run" in text


def test_a_child_is_titled_by_where_it_is_and_one_line_stays_one_line(tmp_path):
    """A child's screen was titled "run"; a ledger note with a newline drew
    "Co20:27:44 child_run" over the next line; "no_decision" ran into its note."""
    run = layered_run(tmp_path)
    write(run / "control/monitor_result.json",
          {"ok": False, "stop": "x", "task_finalization": {"activations": [
              {"id": "a001", "kind": "round",
               "decision": {"kind": "no_decision", "note": "no decision within 40 turns"}}]}})
    child = run / "children/l001-abc/run"
    write(child / "control/run_config.json", {"package": "/x/rsi_layer"})
    journal(child / "ledger.jsonl", [{"ts": 10.0, "kind": "note", "wall_s": 0.0}])
    journal(run / "ledger.jsonl", [
        {"ts": 1000.0, "kind": "note", "wall_s": 0.0, "note": "Co"},
        {"ts": 1001.0, "kind": "child_run", "wall_s": 0.0, "note": "child\nrun closed by r"}])
    console = Console(tmp_path, tmp_path, quiet_s=0.0)
    console.message = ""
    parent = read_facts(run)
    opened = console.choose_child(None, parent)
    assert opened.name == "layered-demo/children/l001-abc/run"
    screen = Screen(height=40, width=140)
    console.draw_run(screen, opened)
    assert screen.lines[0].strip().startswith("layered-demo/children/l001-abc/run")
    console.draw_run(screen, parent)
    drawn = list(screen.lines.values())
    assert not any("\n" in line for line in drawn)
    assert any("child run closed by r" in line for line in drawn)
    assert any("no_decision no decision within 40 turns" in line for line in drawn)


def test_the_journal_signature_marks_a_missing_file_absent(tmp_path):
    """``_cached`` skips its cache when none of a journal's files exist yet.

    v02/console-fixes and v02/loop-defined-layers each added a module-level
    ``_signature`` to run_facts; the later one shadowed the first and never
    returns an all-false signature, so the console cached a pass over files
    that were not there.
    """
    from multivac_rsi import run_facts
    present = tmp_path / "present.jsonl"
    present.write_text("{}\n", encoding="utf-8")
    assert run_facts._signature([tmp_path / "missing.jsonl"]) == (None,)
    assert run_facts._signature([present])[0] == (present.stat().st_size, present.stat().st_mtime)
    assert not any(run_facts._signature([tmp_path / "a", tmp_path / "b"]))


def test_a_run_that_ended_with_a_result_lists_as_ok(tmp_path):
    """Every run that selected a result records a stop, and a stop used to be
    all ``state`` read: the 97 runs on this site that ended with a result all
    listed as ``stopped``."""
    run = plain_run(tmp_path)
    write(run / "control/monitor_result.json", {"ok": True, "stop": "selected"})
    facts = read_facts(run)
    assert facts.stop == "selected" and facts.verdict["ok"] is True
    assert facts.state == "ok"


def test_a_run_that_recorded_no_ending_is_not_called_finished(tmp_path):
    """``finished`` was the word for "idle, and no stop recorded". Of 107 runs
    listed that way not one had recorded a successful ending."""
    run = plain_run(tmp_path)
    an_hour_ago = time.time() - 3600
    for name in ("ledger.jsonl", "monitor_trajectory.jsonl"):
        os.utime(run / name, (an_hour_ago, an_hour_ago))
    facts = read_facts(run)
    assert facts.verdict == {} and facts.stop == ""
    assert facts.state == "unrecorded"
    # Still writing, and nothing recorded yet: that is a run in progress.
    os.utime(run / "ledger.jsonl", None)
    assert read_facts(run).state == "active"
    # A directory that holds no run at all says the same thing a silent run does.
    (tmp_path / "left-by-another-tool").mkdir()
    assert read_facts(tmp_path / "left-by-another-tool").state == "unrecorded"


def test_a_run_that_failed_before_it_recorded_a_stop_lists_as_failed(tmp_path):
    run = plain_run(tmp_path)
    write(run / "control/runtime_failure.json",
          {"error_type": "PartEditRefused", "failure_stage": "configured_loop"})
    facts = read_facts(run)
    assert facts.stop == "" and facts.verdict["ok"] is False
    assert facts.state == "failed"
    # A result that says neither way is the verdict's own third word.
    write(run / "control/runtime_failure.json", {})
    write(run / "control/monitor_result.json", {"stop": "something_new"})
    assert read_facts(run).state == "unknown"


def test_the_list_word_is_the_verdicts_word_and_every_word_has_an_ink(tmp_path):
    from multivac_rsi import run_facts

    assert "finished" not in run_facts.STATE_INK
    assert set(run_facts.STATE_INK) == {"running", "active", "released", "stopped",
                                        "ok", "failed", "unknown", "unrecorded"}
    run = plain_run(tmp_path)
    for ok, word in ((True, "ok"), (False, "failed")):
        write(run / "control/monitor_result.json", {"ok": ok, "stop": "selected" if ok else "x"})
        facts = read_facts(run)
        assert facts.state == word and facts.verdict["line"].startswith(word)
    # Released is a fact about the directory and wins over how the run ended.
    write(run / "control/storage_release.json", {})
    assert read_facts(run).state == "released"


def test_the_list_draws_the_state_whole(tmp_path):
    """The column was nine wide and cut the word; ``unrecord`` is not a state."""
    runs, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir()
    run = plain_run(runs)
    an_hour_ago = time.time() - 3600
    for name in ("ledger.jsonl", "monitor_trajectory.jsonl"):
        os.utime(run / name, (an_hour_ago, an_hour_ago))
    console = Console(runs, store, quiet_s=0.0)
    console.facts = list_facts(runs)
    console.live = set()
    screen = Screen(height=12, width=170)
    console.draw_list(screen)
    row = next(line for line in screen.lines.values() if "single-demo" in line)
    assert " unrecorded " in row
    header = screen.lines[1]
    assert header.index("state") == row.index("unrecorded")


def test_a_command_the_platform_ran_is_shown_with_what_it_was(tmp_path):
    """``session_cmd`` entries carry the command, its exit and its duration. The
    whitelist of fields a ledger entry is shown with named none of the three, so
    399 of one run's 735 entries reached every screen as the kind and nothing
    else."""
    from multivac_rsi.run_facts import entry_line, spend

    run = plain_run(tmp_path)
    journal(run / "ledger.jsonl", [
        {"ts": 10.0, "kind": "session_cmd", "ref": "lease-1", "note": "", "charged": False,
         "data": {"cmd": "python3 -m serve --port 8000", "exit": 0, "duration_s": 0.7856,
                  "denied": False}},
        {"ts": 11.0, "kind": "session_cmd", "ref": "lease-1", "note": "", "charged": False,
         "data": {"cmd": "bash run_all.sh", "exit": 1, "duration_s": 612.4, "denied": False}},
        {"ts": 12.0, "kind": "session_cmd", "ref": "lease-1", "note": "denied by policy",
         "charged": False,
         "data": {"cmd": "shutdown now", "exit": None, "duration_s": None, "denied": True}},
        {"ts": 13.0, "kind": "lease", "ref": "lease-1", "note": "role=deploy state=RELEASED",
         "data": {"state": "RELEASED", "role": "deploy"}}])
    rows = spend(run, 0)
    assert rows[0]["about"] == [("cmd", "python3 -m serve --port 8000"), ("exit", "0"),
                                ("duration_s", "0.79")]
    assert rows[1]["about"] == [("cmd", "bash run_all.sh"), ("exit", "1"), ("duration_s", "612")]
    # A refused command has neither an exit nor a duration, and says it was refused.
    assert rows[2]["about"] == [("cmd", "shutdown now"), ("denied", "true")]
    # Entries of other kinds read as they did.
    assert rows[3]["about"] == [("state", "RELEASED"), ("role", "deploy")]
    # One line is cut at the screen's edge, so what is short comes first.
    assert entry_line({"note": "", "data": {"cmd": "ls", "exit": 0, "duration_s": 0.01}}) == (
        "exit 0   duration_s 0.01   cmd ls")
    assert entry_line({"note": "said so", "data": {"cmd": "ls"}}) == "said so"

    console = Console(tmp_path, tmp_path, quiet_s=0.0)
    console.message = ""
    screen = Screen(height=40, width=140)
    console.draw_run(screen, read_facts(run))
    drawn = list(screen.lines.values())
    assert any("session_cmd" in line and "exit 0   duration_s 0.79   cmd python3 -m serve --port 8000"
               in line for line in drawn), drawn[-8:]
    shown = console.spend_display(read_facts(run), 140)
    assert any("cmd python3 -m serve --port 8000" in text for text, _ink in shown)


def test_a_shown_command_keeps_its_words_and_loses_its_credentials(monkeypatch):
    from multivac_rsi.run_facts import command_text

    monkeypatch.setenv("RSI_DRIVER_KEY", "a-value-this-process-holds")
    shown = command_text(
        "env OPENAI_API_KEY=abcdef123456 HTTPS_PROXY='http://proxy.invalid:3128' "
        "TOKENIZERS_PARALLELISM=false PYTHONPATH=/job/compat "
        "python3 -c 'print(json.dumps(x, sort_keys=True))' --max-tokens 4096 "
        "--key a-value-this-process-holds -H 'Authorization: Bearer abc.def.ghi'")
    for gone in ("abcdef123456", "proxy.invalid", "a-value-this-process-holds", "abc.def.ghi"):
        assert gone not in shown, gone
    assert "OPENAI_API_KEY=[REDACTED]" in shown and "HTTPS_PROXY=[REDACTED]" in shown
    assert "--key [REDACTED]" in shown and "Authorization: Bearer [REDACTED]" in shown
    # What is not a credential stays as it was run: the rule reads an
    # assignment's name, and never guesses from the shape of a value.
    for kept in ("TOKENIZERS_PARALLELISM=false", "PYTHONPATH=/job/compat",
                 "sort_keys=True", "--max-tokens 4096"):
        assert kept in shown, kept


def test_the_child_prompt_names_what_each_number_opens(tmp_path, monkeypatch):
    """With two children the prompt offered "[1-2]" and nothing said which was
    which: the names were written to the status line one over the other, and
    the prompt was asked before the screen was drawn again."""
    from multivac_rsi.child_runs import child_run_id, child_runs
    from multivac_rsi.runs import child_choices

    run = layered_run(tmp_path)
    for name in ("l001-abc", "l001-def"):
        child = run / "children" / name / "run"
        write(child / "control/run_config.json", {"package": "/x/rsi_layer"})
        journal(child / "ledger.jsonl", [{"ts": 10.0, "kind": "note", "wall_s": 0.0}])
    found = child_runs(run)
    assert len(found) == 2
    names = [child_run_id(run, child) for child in found]
    assert len(set(names)) == 2
    assert child_choices(run, found) == [f"   1  {names[0]}", f"   2  {names[1]}"]

    console = Console(tmp_path, tmp_path, quiet_s=0.0)
    console.message = ""
    screen = Screen(height=20, width=100)
    asked = []

    def ask(window, prompt):
        asked.append((prompt, dict(window.lines)))
        return "2"

    monkeypatch.setattr(console, "ask", ask)
    opened = console.choose_child(screen, read_facts(run))
    prompt, drawn = asked[0]
    assert prompt == "child to open [1-2]:"
    lines = [line.rstrip() for line in drawn.values()]
    assert f"   1  {names[0]}" in lines and f"   2  {names[1]}" in lines
    assert opened.path == found[1]
