"""The console reads a run correctly and reclaims it only through the storage guards."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import pytest

from rsiplat import runs_web, storage
from rsiplat.runs import (Console, GROUPS, SizeScan, cache_path, load_sizes, operator_ssh,
                          score_text, site_roots, web_public_base)
from rsiplat.run_facts import list_facts, read_facts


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
          {"schema_version": "rsiplat.layer.v1", "index": 2,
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
    console = Console(runs, store, quiet_s=0.0, cache=damaged, sizes=True)
    assert all(item.total_bytes is None for item in console.facts)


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
        "schema_version": "rsiplat.site.v1",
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

    monkeypatch.setattr("rsiplat.runs.shutil.disk_usage",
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

    monkeypatch.setattr("rsiplat.runs.shutil.disk_usage", sample)
    console.volume = type(console.volume)(store, every_s=3600.0)
    for _ in range(5):
        console.draw_list(Screen())
    time.sleep(0.3)
    assert called, "the volume is still sampled"
    assert all(name != "MainThread" for name in called), called
    assert len(called) == 1, "sampled once for five redraws, not five times"



def test_remote_banner_offers_connection_help_without_assuming_forwarding_is_missing(tmp_path, monkeypatch):
    runs, store = two_tasks(tmp_path)
    monkeypatch.setenv("SSH_CONNECTION", "10.1.2.3 55000 93.184.216.34 22")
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
    monkeypatch.setenv("SSH_CONNECTION", "10.1.2.3 55000 100.64.0.1 22")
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
    monkeypatch.setenv("SSH_CONNECTION", "10.1.2.3 55000 93.184.216.34 22")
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
    from rsiplat import runs as module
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
    from rsiplat import runs as module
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
              "schema": "rsiplat.monitor.trajectory.v1"} for _ in range(300)]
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


def test_the_watch_screen_advertises_the_trail_screen(tmp_path):
    """A screen nothing points at is a screen nobody opens."""
    import inspect

    from rsiplat import runs as module
    source = inspect.getsource(module.Console.draw_run)
    assert "v what happened" in source
    dispatch = inspect.getsource(module.Console.loop)
    assert 'key == ord("v")' in dispatch and "self.trail(window, watching)" in dispatch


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


def test_both_long_readings_of_a_run_share_one_scrolling_screen(tmp_path):
    """Two screens, one loop: a scroll fixed in one must not need fixing twice."""
    import inspect

    from rsiplat import runs as module
    for name in ("trail", "charges_screen"):
        assert "self.scroll_screen(" in inspect.getsource(getattr(module.Console, name))
    dispatch = inspect.getsource(module.Console.loop)
    assert 'key in (ord("v"), ord("b"))' in dispatch
    assert "b what it charged" in inspect.getsource(module.Console.draw_run)

