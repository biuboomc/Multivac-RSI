"""The web console serves the same runs, and refuses what it was not opened to do."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from multivac_rsi import runs_web
from multivac_rsi.runs_web import PAGE, Catalog, describe, serve
from multivac_rsi.run_facts import read_facts


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    """A size scan holds a lock in the console's cache directory (multivac_rsi.runs.lock_path); a test's goes
    in its own temporary folder, not in the home directory of whoever runs the suite."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))


def a_run(root: Path, name: str = "web-demo") -> Path:
    """One scored run: the fields a listing reads, the journals a curve needs,
    and a credential in its configuration that neither may carry."""
    run = root / name
    (run / "control").mkdir(parents=True)
    (run / "control/run_config.json").write_text(json.dumps({
        "package": "/somewhere/examples/task_packages/rsibench_gpqa",
        "agent": {"harness": "codex", "driver": {"model": "gpt-6.1"},
                  "env": {"OPENAI_API_KEY": "a-credential-no-listing-may-carry"}},
    }), encoding="utf-8")
    # The curve reads the task spec for the primary metric and its direction.
    (run / "task_spec.json").write_text(json.dumps({
        "task_id": "rsibench-gpqa", "extra": {"evaluation_goals": {
            "baseline": {"metric": "accuracy"},
            "targets": [{"metrics": [{"id": "accuracy", "direction": "maximize"}]}]}},
    }), encoding="utf-8")
    (run / "ledger.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [
        {"ts": 1000.0, "kind": "note", "wall_s": 0.0, "gpu_s": 0.0, "tokens": 0, "charged": True},
        {"ts": 4600.0, "kind": "llm", "wall_s": 3600.0, "gpu_s": 1800.0, "tokens": 2048,
         "charged": True},
    ]), encoding="utf-8")
    # eval.last_result is what the listing counts; reference_completed and
    # submit are what the curve plots. A real run writes both.
    (run / "monitor_trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [
        {"ts": "2026-10-29T00:00:00Z", "event": "reference_completed", "ok": True,
         "attempt_id": "att-0000", "metrics": {"accuracy": 0.31}},
        {"ts": "2026-10-29T00:30:00Z", "event": "eval.last_result", "ok": True,
         "attempt_id": "att-0001", "aggregate": 0.31},
        {"ts": "2026-10-29T01:00:00Z", "event": "submit", "ok": True,
         "attempt_id": "att-0002", "aggregate": 0.42},
        {"ts": "2026-10-29T01:00:00Z", "event": "eval.last_result", "ok": True,
         "attempt_id": "att-0002", "aggregate": 0.42},
    ]), encoding="utf-8")
    (run / "gate_audit.jsonl").write_text(json.dumps(
        {"ts": "2026-10-29T00:50:00Z", "op": "eval.submit_attempt", "ok": True,
         "attempt_id": "att-0002"}) + "\n", encoding="utf-8")
    return run


@pytest.fixture()
def service(tmp_path):
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json")
    yield running
    running.stop()


def fetch(url: str, payload=None, *, header: bool = True):
    """Return (status, body) without raising, so a refusal can be asserted."""
    request = urllib.request.Request(url, method="POST" if payload is not None else "GET")
    if payload is not None:
        request.add_header("Content-Type", "application/json")
        if header:
            request.add_header("X-Multivac-Rsi-Console", "1")
        request.data = json.dumps(payload).encode()
    def decode(status, body):
        try:
            return status, json.loads(body or b"null")
        except ValueError:
            return status, body.decode("utf-8", "replace")

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return decode(response.status, response.read())
    except urllib.error.HTTPError as error:
        return decode(error.code, error.read())


def test_the_listing_describes_a_run_the_way_the_terminal_console_does(service, tmp_path):
    # The score columns come from a summary a worker reads off the drawing
    # path, so a listing served before it lands carries no best at all -- a
    # state of its own, pinned by the test below. Without this wait, whether
    # this asserts on the summary or on its absence is a millisecond-wide
    # race, and it loses about one run in four whatever else the suite ran.
    service.catalog.summaries.wait()
    status, payload = fetch(service.url + "api/runs")
    assert status == 200
    assert [run["name"] for run in payload["runs"]] == ["web-demo"]
    run = payload["runs"][0]
    assert run["task"] == "rsibench_gpqa"
    assert run["driver"] == "codex / gpt-6.1"
    assert run["summarised"] is True and run["best"] == 0.42
    assert payload["roots"]["runs"] == str(tmp_path / "runs")
    assert payload["sizes"]["on"] is False


def test_a_listing_served_before_the_summary_lands_says_so(tmp_path, monkeypatch):
    """The score columns are filled by :class:`AttemptSummaries`, which reads a
    run's whole journals -- about 45 s for this site's 226 runs -- so the
    listing route may not wait for it, and the first listing after a console
    starts is served with nothing from it. (The detail route does read one
    synchronously: it is drawing that run's curve anyway.)

    What the listing may not do is report that absence as the answer. ``best``
    was ``null`` both for a run the worker had not reached and for a run that
    has no best, and the page drew both as an empty cell, so a console's first
    page read as a site where nothing had ever scored -- for up to the 4 s
    until the page refreshed itself, and for the whole first pass on a site
    with runs enough to matter. ``summarised`` separates them, and the page
    now prints an ellipsis in every column the summary fills.
    """
    from multivac_rsi import run_facts

    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    landed = threading.Event()
    read_it = run_facts.attempt_summary

    def held(run):
        assert landed.wait(30), "the summary worker was never released"
        return read_it(run)

    monkeypatch.setattr(run_facts, "attempt_summary", held)
    running = serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json")
    try:
        status, payload = fetch(running.url + "api/runs")
        row = payload["runs"][0]
        assert status == 200 and row["name"] == "web-demo"
        # Named, dated and sized as ever: only the summary is missing.
        assert row["task"] == "rsibench_gpqa" and row["driver"] == "codex / gpt-6.1"
        assert row["summarised"] is False
        for key in ("attempts", "best", "first", "delta", "direction", "metric"):
            assert row[key] is None, key
        # The same run, once the worker has read it, names the best.
        landed.set()
        running.catalog.summaries.wait()
        _status, payload = fetch(running.url + "api/runs")
        row = payload["runs"][0]
        assert row["summarised"] is True
        assert row["attempts"] == 1 and row["best"] == 0.42 and row["direction"] == "maximize"
    finally:
        landed.set()
        running.catalog.summaries.wait()
        running.stop()
    # Not read yet is an ellipsis in all three columns the summary fills; an
    # empty cell is "read, and there is no number here" -- a task that
    # declares no direction, so no best is named.
    assert "const READING = " in PAGE
    for column in ('{ key: "attempts", label: "scored"',
                   '{ key: "best", label: "best"',
                   '{ key: "delta", label: "Δ"'):
        assert column in PAGE, column
        assert "!r.summarised ? READING" in PAGE[PAGE.index(column):][:340], column


def test_a_listing_carries_no_credential_from_the_run_it_describes(service, tmp_path):
    """The run config holds the worker's environment, the gateway key among it."""
    _status, payload = fetch(service.url + "api/runs")
    assert "a-credential-no-listing-may-carry" not in json.dumps(payload)
    _status, detail = fetch(service.url + "api/run/web-demo")
    assert "a-credential-no-listing-may-carry" not in json.dumps(detail)


def test_the_secret_in_the_path_gates_every_route(service):
    wrong = service.url.replace(service.token, "x" * len(service.token))
    for path in ("", "api/runs", "api/run/web-demo"):
        status, _payload = fetch(wrong + path)
        assert status == 404
    assert fetch(service.url)[0] == 200


def test_a_page_on_another_site_cannot_post_here(service):
    """A cross-site form can carry the browser's cookies but cannot set a header."""
    status, payload = fetch(service.url + "api/sizes", {"on": True}, header=False)
    assert status == 403 and "console's own requests" in payload["error"]
    assert service.catalog.show_sizes is False


def test_a_read_only_console_refuses_to_reclaim_anything(service):
    for route, payload in (("api/release", {"run": "web-demo", "level": "delete", "apply": True,
                                            "confirm": "web-demo"}),
                           ("api/collect", {"apply": True})):
        status, body = fetch(service.url + route, payload)
        assert status == 403 and "read-only" in body["error"]
    assert (service.catalog.runs_root / "web-demo").is_dir()


def test_a_writable_console_still_asks_for_the_runs_name(tmp_path):
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True, quiet_s=0.0)
    try:
        status, body = fetch(running.url + "api/release",
                             {"run": "web-demo", "level": "delete", "apply": True,
                              "confirm": "not-the-name"})
        assert status == 400 and "type the run's name" in body["error"]
        assert (tmp_path / "runs/web-demo").is_dir()
        # A plan reads what it would free and removes nothing.
        status, body = fetch(running.url + "api/release",
                             {"run": "web-demo", "level": "delete", "apply": False})
        assert status == 200 and body["applied"] is False
        assert (tmp_path / "runs/web-demo").is_dir()
    finally:
        running.stop()


def test_a_request_can_only_name_a_run_never_a_path(service):
    for name in ("../../etc", "web-demo/../..", "%2e%2e%2fetc"):
        status, _body = fetch(service.url + "api/run/" + name)
        assert status == 404
    for name in ("../../etc", ""):
        status, _body = fetch(service.url + "api/compare", {"runs": [name]})
        assert status == 404


def test_a_pin_can_only_name_a_run_never_a_path(tmp_path):
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True)
    try:
        for name in ("../../etc", ""):
            status, _body = fetch(running.url + "api/pin", {"run": name})
            assert status == 404
    finally:
        running.stop()


def test_the_page_loads_nothing_from_anywhere_else(service):
    """The console may be reached through a tunnel from a machine with no route
    to the internet, and a page that fetched a stylesheet would render bare."""
    assert "http://" not in PAGE and "https://" not in PAGE
    assert "<script" in PAGE and "src=" not in PAGE
    status, body = fetch(service.url)
    assert status == 200 or body


def test_the_tunnel_command_names_the_port_it_actually_bound(service, monkeypatch):
    assert f"-L {service.port}:127.0.0.1:{service.port}" in service.tunnel("control-host")
    assert service.tunnel("control-host").endswith("control-host")
    # Unasked, it uses the address this session arrived on, because that is one
    # the client demonstrably reached; the host's own hostname is not, and
    # printing that gives a command that looks right and does not work.
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 55000 93.184.216.34 22")
    monkeypatch.setenv("USER", "operator")
    assert service.tunnel().endswith("operator@93.184.216.34")
    monkeypatch.delenv("SSH_CONNECTION")
    assert service.tunnel().endswith("<how you reach this host>")


@pytest.mark.parametrize("arrival", ["100.64.0.1", "10.0.0.2", "192.168.0.2", "127.0.0.1", "not-an-address"])
def test_an_address_the_network_will_not_route_is_not_suggested(service, monkeypatch, arrival):
    """The address this shell arrived on is the server's own, and behind a gateway
    it is carrier-NAT: an operator copied one and got a connection timed out. A
    suggestion that looks authoritative and fails is worse than none."""
    monkeypatch.setenv("SSH_CONNECTION", f"10.0.0.2 55000 {arrival} 22")
    monkeypatch.setenv("USER", "operator")
    command = service.tunnel()
    # The loopback address belongs to the forwarding spec, so read the destination alone.
    forwarding = f"-L {service.port}:127.0.0.1:{service.port} "
    assert forwarding in command, command
    destination = command.split(forwarding, 1)[1]
    assert destination == "<how you reach this host>", command
    assert "operator" not in destination and arrival not in destination


def test_measuring_is_off_until_the_page_asks_for_it(service):
    assert service.catalog.scan is None
    status, body = fetch(service.url + "api/sizes", {"on": True})
    assert status == 200 and body["on"] is True
    assert service.catalog.scan is not None
    fetch(service.url + "api/sizes", {"on": False})
    assert service.catalog.scan is None


def test_describe_reports_the_same_facts_the_terminal_console_shows(tmp_path):
    run = a_run(tmp_path / "runs")
    facts = read_facts(run)
    described = describe(facts, set())
    assert described["name"] == facts.name and described["task"] == facts.task
    assert described["layers"] == facts.layers and described["state"] == facts.state
    assert described["scores"] == list(facts.scores)


def test_the_page_has_a_pill_for_every_state_a_run_can_be_listed_in():
    """The pill's class is the state word. A word with no rule of its own was
    drawn like any other, which is how ``finished`` came to look like success."""
    from multivac_rsi.run_facts import STATE_INK

    for word in STATE_INK:
        assert f".pill.{word}" in PAGE, word
    assert ".pill.finished" not in PAGE


def test_a_catalog_answers_from_one_snapshot_rather_than_a_walk_per_request(tmp_path):
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    catalog = Catalog(tmp_path / "runs", tmp_path / "store")
    first = catalog.at
    catalog.refresh()
    assert catalog.at == first, "a refresh inside the minimum interval re-reads nothing"
    catalog.refresh(force=True)
    assert catalog.at > first


# The views and the lifecycle --------------------------------------------------


def test_the_task_rollup_is_served_from_the_same_listing(service):
    # The roll-up is read by a worker (run_compare.TaskRollup); the first answers say it is being read.
    import time
    deadline = time.monotonic() + 30
    status, payload = fetch(service.url + "api/tasks")
    while status == 200 and not payload["ready"] and time.monotonic() < deadline:
        time.sleep(0.05)
        status, payload = fetch(service.url + "api/tasks")
    assert status == 200 and payload["ready"]
    assert [task["task"] for task in payload["tasks"]] == ["rsibench_gpqa"]
    row = payload["tasks"][0]["by_layers"][0]
    assert row["layers"] == 1 and row["runs"] == 1
    assert payload["tasks"][0]["metric"] == "accuracy"
    assert row["references"] == [0.31] and row["best_candidate"] == 0.42
    assert row["gained_best"] == pytest.approx(0.11) and row["improved_runs"] == 1
    # One stack height is not a comparison, and the roll-up says so rather than
    # letting a reader take one group for a result.
    assert payload["tasks"][0]["has_control"] is False


def test_comparing_runs_answers_with_their_curves(service):
    status, payload = fetch(service.url + "api/compare", {"runs": ["web-demo"]})
    assert status == 200 and payload["asked"] == 1
    assert payload["series"][0]["run"] == "web-demo"
    assert payload["series"][0]["status"] == "ok"
    assert payload["series"][0]["best_candidate"] == 0.42
    # One run is not a comparison either.
    assert payload["comparable"] is False


def test_comparing_a_run_that_is_not_there_is_refused(service):
    status, payload = fetch(service.url + "api/compare", {"runs": ["../etc", "no-such-run"]})
    assert status == 404 and "no such run" in payload["error"]


def test_a_console_without_launch_rights_starts_and_stops_nothing(service):
    """Reclaiming storage and spending a site's compute are separate decisions,
    so one permission does not carry the other."""
    for route, payload in (("api/launch", {"example": "demo", "run_id": "x"}),
                           ("api/stop", {"run": "web-demo", "confirm": "web-demo"}),
                           ("api/clone", {"run": "web-demo", "new_run_id": "x"})):
        status, body = fetch(service.url + route, payload)
        assert status == 403 and "launch rights" in body["error"], route
    status, body = fetch(service.url + "api/launch/options")
    assert status == 403


def test_launch_rights_do_not_carry_reclaim_rights(tmp_path):
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_launch=True)
    try:
        status, body = fetch(running.url + "api/release",
                             {"run": "web-demo", "level": "delete", "apply": True,
                              "confirm": "web-demo"})
        assert status == 403 and "read-only" in body["error"]
        assert (tmp_path / "runs/web-demo").is_dir()
        # And the options it may ask for are there.
        status, options = fetch(running.url + "api/launch/options")
        assert status == 200 and options["examples"] and options["fragments"]
    finally:
        running.stop()


def test_stopping_still_wants_the_runs_own_name(tmp_path, monkeypatch):
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_launch=True)
    monkeypatch.setattr(running.catalog, "site", lambda: (tmp_path / "site.json", {}))
    try:
        status, body = fetch(running.url + "api/stop", {"run": "web-demo", "confirm": "nope"})
        assert status == 400 and "type the run's name" in body["error"]
    finally:
        running.stop()


def test_the_page_offers_every_view_it_has_a_route_for():
    for marker in ('data-view="runs"', 'data-view="tasks"', 'data-view="compare"',
                   'api/tasks', 'api/compare', 'api/launch', 'api/stop', 'api/clone'):
        assert marker in PAGE, marker


def test_the_page_never_shows_the_bound_configuration(service):
    """The launch record holds the site's own paths and endpoints; only the
    inputs that make a repeat possible reach the page."""
    _status, detail = fetch(service.url + "api/run/web-demo")
    assert "launch_inputs" in detail and "launch" not in set(detail) - {"launch_inputs"}
    if detail["launch_inputs"] is not None:
        assert set(detail["launch_inputs"]) <= {"example", "patches", "parent_run",
                                                "from_node", "commit"}


def test_behind_an_authenticated_proxy_the_page_needs_no_secret(tmp_path):
    """This deployment has exactly one entry a browser can already reach: an
    authenticated proxy on this host. Behind it a secret in the path buys
    nothing and costs the only thing being asked for, an address that can be
    opened by clicking."""
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", path_secret=False)
    try:
        assert running.url == f"http://127.0.0.1:{running.port}/"
        status, _page = fetch(running.url)
        assert status == 200
        status, payload = fetch(running.url + "api/runs")
        assert status == 200 and [run["name"] for run in payload["runs"]] == ["web-demo"]
        # An absent secret is not one every caller happens to know.
        assert running.authorized("") is False and running.authorized("whatever") is False
    finally:
        running.stop()


def test_without_the_secret_a_bind_nothing_sits_in_front_of_is_refused(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "store").mkdir()
    with pytest.raises(ValueError, match="loopback"):
        serve(tmp_path / "runs", tmp_path / "store", host="0.0.0.0", path_secret=False)


def test_the_secret_is_still_required_when_it_is_the_only_thing_in_front(service):
    status, _body = fetch(service.url.replace(service.token, "not-the-secret"))
    assert status == 404
    status, _body = fetch(f"http://127.0.0.1:{service.port}/api/runs")
    assert status == 404, "a path with no secret must not reach the api"


def test_a_proxy_in_front_turns_the_page_into_an_address_to_open(service):
    """When the deployment already exposes this host's loopback ports through
    something authenticated, the tunnel is redundant and the page simply has an
    address. Only the site knows that address, so it gives the template."""
    base = "https://console.example.org/workspace/w-1/jupyter/proxy/{port}/"
    assert service.public_url(base) == (
        f"https://console.example.org/workspace/w-1/jupyter/proxy/{service.port}/"
        f"{service.token}/")
    # No template is no address: a guess here would be a link that fails. An
    # address with no ``{port}`` is not a broken template, though -- it is what
    # a proxy serving one fixed path has to give, which is how this deployment
    # serves the console (an nginx ``location``), so it is used as written.
    assert service.public_url("") == ""
    assert service.public_url("https://console.example.org/no-port/") == (
        f"https://console.example.org/no-port/{service.token}/")


def test_a_missing_trailing_slash_in_the_template_is_not_the_site_problem(service):
    base = "https://console.example.org/proxy/{port}"
    assert service.public_url(base).endswith(f"/{service.port}/{service.token}/")


def test_ssh_help_covers_existing_forwarding_config_and_a_second_terminal(service, monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "10.0.0.2 55000 100.64.0.1 22")
    text = service.connection_help("my-cluster")
    assert service.url in text
    assert "Already forwarding" in text and "cannot check" in text
    assert "~/.ssh/config" in text and "%USERPROFILE%\\.ssh\\config" in text
    assert "Host my-cluster" in text
    assert f"LocalForward 127.0.0.1:{service.port} 127.0.0.1:{service.port}" in text
    assert "Then reconnect: ssh my-cluster" in text
    assert "does not change an existing SSH connection" in text
    assert service.tunnel("my-cluster") in text


def test_local_help_needs_no_tunnel_and_an_explicit_proxy_needs_no_detection(service, monkeypatch):
    for key in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        monkeypatch.delenv(key, raising=False)
    text = service.connection_help()
    assert service.url in text and "LocalForward" not in text
    monkeypatch.setenv("SSH_TTY", "/dev/pts/1")
    text = service.connection_help(public_base="https://console.example.org/proxy/{port}/")
    assert service.public_url("https://console.example.org/proxy/{port}/") in text
    assert "LocalForward" not in text


def test_ssh_config_host_pattern_does_not_include_the_login_user(service, monkeypatch):
    monkeypatch.setenv("SSH_TTY", "/dev/pts/1")
    text = service.connection_help("operator@control.example")
    assert "Host control.example" in text
    assert "Host operator@control.example" not in text
    assert "Then reconnect: ssh operator@control.example" in text


def test_the_detail_carries_what_happened_and_not_the_raw_tail(service):
    _status, detail = fetch(service.url + "api/run/web-demo")
    assert "tail" not in detail
    entries = detail["trajectory"]
    assert [entry["event"] for entry in entries] == [
        "reference_completed", "eval.last_result", "submit", "eval.last_result"]
    submit = entries[2]
    assert submit["quiet"] is False
    assert ["aggregate", "0.42"] in submit["highlights"]


def test_waiting_arrives_collapsed_so_a_decision_is_not_pushed_out_of_view(tmp_path):
    """The shape of a real layered run: 619 of its 712 rows were layer.await."""
    run = a_run(tmp_path / "runs", "web-waits")
    rows = [{"ts": "2026-11-07T14:00:00Z", "event": "layer_activation_closed", "ok": True,
             "decision": "apply", "round": 1}]
    rows += [{"ts": "2026-11-07T14:00:01Z", "event": "layer.await", "ok": True,
              "schema": "multivac_rsi.monitor.trajectory.v1"} for _ in range(400)]
    rows += [{"ts": "2026-11-07T23:00:00Z", "event": "child_run_finished", "ok": True,
              "returncode": 0, "state": "completed"}]
    (run / "monitor_trajectory.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json")
    try:
        _status, detail = fetch(running.url + "api/run/web-waits")
    finally:
        running.stop()
    entries = detail["trajectory"]
    assert [entry["quiet"] for entry in entries] == [False, True, False]
    assert entries[0]["highlights"][0] == ["decision", "apply"]
    assert ["waited", "400x"] in entries[1]["highlights"]
    assert entries[2]["event"] == "child_run_finished"


def test_the_page_asks_the_host_what_a_row_is_about(service):
    """The field names live in run_facts.NOTABLE, so the page must not label any.

    Checked as a label and as a property read rather than as a bare substring
    anywhere in the page. ``declared`` is also an ordinary English word, and
    the loop panel has every right to it -- a loop declares its rounds and its
    positions -- so a plain ``in PAGE`` search read ``rounds_declared`` as the
    NOTABLE field of the same name and failed on a page that was doing nothing
    wrong. What the rule is actually about is the page never naming a field of
    a trajectory row, which is what these three forms cover.
    """
    assert "entry.highlights" in PAGE
    for name in ("declared", "rationale", "stop_reason", "changed_surface"):
        assert f"<b>{name}</b>" not in PAGE, f"the page labels the field {name!r}"
        assert f'"{name}"' not in PAGE and f"'{name}'" not in PAGE
        assert f".{name}" not in PAGE, f"the page reads the field {name!r} itself"


def test_the_detail_carries_every_charge_and_the_leases_the_ledger_records(service):
    _status, detail = fetch(service.url + "api/run/web-demo")
    assert [row["kind"] for row in detail["spend"]] == ["note", "llm"]
    assert detail["spend"][1]["tokens"] == 2048
    assert detail["spend"][1]["when"] and detail["spend"][1]["when"] != "-"
    assert detail["leases"] == []
    assert "every charge" in PAGE and "leases it held" in PAGE



# --- the loop, and what the run measured ------------------------------------

SCHEMA = "multivac_rsi.monitor.trajectory.v1"


def with_a_loop(root: Path, name: str = "web-loop") -> Path:
    """A run whose trajectory records one lap over all six positions."""
    run = a_run(root, name)

    def step(ts, step_id, operation):
        return {"ts": ts, "event": "loop_step_started", "schema": SCHEMA, "step": step_id,
                "operation": operation, "position": step_id.split("/")[2],
                "performer": "plugin"}

    rows = [
        {"ts": "2026-11-06T03:00:00Z", "event": "loop_started", "schema": SCHEMA,
         "rounds": 2, "depth": 1, "free_positions": ["observe->change"],
         "agent_positions": [], "operations": ["check", "edit", "look", "record"],
         "unoccupied": {"observe->change": "this algorithm observes and mutates in one step"}},
        step("2026-11-06T03:00:01Z", "round/1/observe/0", "look"),
        step("2026-11-06T03:00:02Z", "round/1/change/0", "edit"),
        step("2026-11-06T03:00:03Z", "round/1/change->experiment/0", "check"),
        {"ts": "2026-11-06T03:05:00Z", "event": "loop_framework_evaluation", "schema": SCHEMA,
         "ok": True, "step": "round/1/experiment/0", "attempt_id": "att-cc81ab80dc"},
    ]
    (run / "monitor_trajectory.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (run / "final_evaluation/selected").mkdir(parents=True)
    (run / "final_evaluation/selected/receipt.json").write_text(json.dumps({
        "adapter": "solver-checker", "evaluator_fingerprint": "sha256:abc",
        "metadata": {"split": "test", "instances": 7, "score": "ratio"},
        "metrics": {"feasible_rate": 1.0, "mean_lut_ratio": 1.9255725086499347},
    }), encoding="utf-8")
    return run


def serving(tmp_path):
    """One console over a runs root the caller has already filled."""
    (tmp_path / "store").mkdir(exist_ok=True)
    return serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json")


def test_the_detail_says_which_of_the_six_positions_the_loop_is_in(tmp_path):
    with_a_loop(tmp_path / "runs")
    running = serving(tmp_path)
    try:
        _status, detail = fetch(running.url + "api/run/web-loop")
    finally:
        running.stop()
    loop = detail["cycle"]
    assert loop["configured"] is True
    assert [row["position"] for row in loop["positions"]] == [
        "observe", "observe->change", "change", "change->experiment",
        "experiment", "experiment->observe"]
    assert [row["state"] for row in loop["positions"]] == [
        "ran", "empty", "ran", "ran", "framework", "unreached"]
    assert loop["positions"][1]["reason"].startswith("this algorithm observes")
    # Mid-lap: the last step was the framework evaluation at position five.
    assert loop["at"] == "experiment" and loop["at_step"] == 5 and loop["of"] == 6
    assert loop["rounds_declared"] == 2 and loop["rounds_run"] is None
    assert loop["finished"] is False and loop["unreached"] == ["record"]
    assert [step["operation"] for step in loop["steps"]][:3] == ["look", "edit", "check"]
    assert loop["steps"][3]["framework"] is True
    assert loop["steps"][0]["when"] and loop["steps"][0]["when"] != "-"


def test_a_run_with_no_loop_reaches_the_page_as_having_none(tmp_path):
    """A layered run decides its own order, so it declares no loop and must not error."""
    run = a_run(tmp_path / "runs", "web-noloop")
    rows = [{"ts": "2026-11-07T14:00:01Z", "event": "layer.await", "ok": True,
             "schema": SCHEMA} for _ in range(40)]
    (run / "monitor_trajectory.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    running = serving(tmp_path)
    try:
        status, detail = fetch(running.url + "api/run/web-noloop")
    finally:
        running.stop()
    assert status == 200
    assert detail["cycle"]["configured"] is False
    assert detail["cycle"]["positions"] == []
    assert "no loop was configured for it" in detail["cycle"]["reason"]
    assert detail["receipts"] == []


def test_the_detail_carries_every_receipt_beside_the_scale_it_was_measured_on(tmp_path):
    """A score alone is not reportable, so the split and the count travel with it."""
    with_a_loop(tmp_path / "runs", "web-receipts")
    running = serving(tmp_path)
    try:
        _status, detail = fetch(running.url + "api/run/web-receipts")
    finally:
        running.stop()
    assert len(detail["receipts"]) == 1
    row = detail["receipts"][0]
    assert row["final"] is True and row["label"] == "selected"
    assert row["metrics"]["mean_lut_ratio"] == 1.9255725086499347
    assert row["scale"] == [["split", "test"], ["instances", "7"], ["score", "ratio"]]
    assert "what it measured" in PAGE and "where it is in the loop" in PAGE


def test_the_loop_and_receipt_panels_ask_the_host_what_a_field_is(service):
    """These names live in run_facts' constants, so no panel may label one itself.

    The rule the trajectory panel already follows: if the page named the
    fields, the terminal console and the web console would each hold an opinion
    about what a step or a receipt is, and one run would read two ways. Checked
    over the two new panels rather than the whole page, because ``score`` and
    ``attempt_id`` are legitimately written out elsewhere -- by the curve's
    axis label and by the attempts list -- and a blanket search would pass only
    by accident of which names happen to collide.
    """
    from multivac_rsi.run_facts import SCALE, STEPPED
    panels = PAGE.split("function loopPanel(")[1].split("function drawDetail(")[0]
    assert "s.about" in panels and "r.scale" in panels
    for name in STEPPED + SCALE:
        assert f"<b>{name}</b>" not in panels, f"a panel labels {name!r} itself"
        assert f'"{name}"' not in panels and f"'{name}'" not in panels


# --- storage, the journal, and starting from somewhere ----------------------
#
# Three gaps the parity walk found, in the order they cost an operator most.
# Every one of them was a thing the command line could do and the page could
# not, and the first of the three was a route the page never called.


def test_the_storage_view_reports_the_volume_without_walking_it(service):
    """``storage status`` reads every file to attribute bytes to runs; this does
    not, because the number an operator reclaims against is the free space and
    that must not be behind a walk that takes minutes."""
    from multivac_rsi import storage

    status, payload = fetch(service.url + "api/storage")
    assert status == 200, payload
    assert payload["volume"]["free_bytes"] > 0
    assert payload["volume"]["free_human"]
    assert payload["volume"]["unreadable"] == ""
    assert payload["runs"] == {"count": 1, "live": 0, "pinned": 0, "released": 0}
    assert payload["store"] == {"objects": 0, "staging": 0, "trash": 0}
    assert payload["defaults"]["min_free_bytes"] == storage.STORAGE_DEFAULTS["min_free_bytes"]
    assert payload["can_release"] is False


def test_the_page_calls_every_route_the_server_answers(service):
    """``/api/collect`` shipped with nothing on the page that called it: the
    terminal console could collect the store with ``g`` and the browser could
    not, although the server had been answering the request all along."""
    for marker in ('data-view="storage"', "api/storage", "api/collect",
                   "api/release-group", "api/journal/"):
        assert marker in PAGE, marker


def test_collecting_from_the_page_goes_through_the_same_store_guards(tmp_path):
    a_run(tmp_path / "runs")
    store = tmp_path / "store"
    (store / "objects").mkdir(parents=True)
    running = serve(tmp_path / "runs", store, cache=tmp_path / "sizes.json", allow_release=True)
    try:
        status, payload = fetch(running.url + "api/collect", {"apply": False})
        assert status == 200 and payload["plan"]["to_trash"] == []
        _status, reported = fetch(running.url + "api/storage")
        assert reported["can_release"] is True
    finally:
        running.stop()


def test_a_group_is_reclaimed_by_typing_the_headings_own_name(tmp_path):
    """The terminal console reclaims a whole heading at once and asks for the
    heading's name, not a run's. The page drew the same headings and could only
    release the runs under them one at a time."""
    a_run(tmp_path / "runs", "group-a")
    a_run(tmp_path / "runs", "group-b")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True, quiet_s=0.0)
    try:
        status, planned = fetch(running.url + "api/release-group",
                                {"name": "rsibench_gpqa", "level": "compact", "apply": False,
                                 "runs": ["group-a", "group-b"]})
        assert status == 200, planned
        assert [item["run"] for item in planned["released"]] == ["group-a", "group-b"]
        assert planned["applied"] is False and planned["refused"] == []
        assert planned["freed_human"]
        # A run's own name is not the group's name, so it does not confirm one.
        status, refused = fetch(running.url + "api/release-group",
                                {"name": "rsibench_gpqa", "level": "delete", "apply": True,
                                 "runs": ["group-a"], "confirm": "group-a"})
        assert status == 400 and "group" in refused["error"]
        assert (tmp_path / "runs/group-a").is_dir()
    finally:
        running.stop()


def test_the_page_offers_the_children_beside_the_rows():
    """Which child to open is a question the journal view has to answer itself.

    Rendered with the real row from ac001-val-ai4ai-double-20261109b it reads
    ``l001-9f97a4 \u00b7 256 rows``, and the strip is empty for a run with no
    children. ``node --check`` passes on the page's one script block.
    """
    assert 'data-child=""' in PAGE and "this run" in PAGE
    assert "state.detail && state.detail.children" in PAGE
    # The request has to carry it, or the buttons change nothing.
    assert "&child=${encodeURIComponent(at.child" in PAGE
    # And the view has to start on the run itself.
    assert 'only: "", child: "", open: false' in PAGE


def _a_child_of(run, rows=12, name="l001-abc"):
    """A layered run's child, where loop_host puts one."""
    child = run / "children" / name / "run"
    (child / "control").mkdir(parents=True)
    (child / "control/run_config.json").write_text(json.dumps({"package": "/p"}),
                                                   encoding="utf-8")
    (child / "monitor_trajectory.jsonl").write_text(
        "".join(json.dumps({"ts": "2026-11-10T00:00:0%dZ" % (i % 10),
                            "event": "lease.exec", "n": i}) + "\n" for i in range(rows)),
        encoding="utf-8")
    return child


def test_a_runs_detail_names_the_children_that_hold_its_work(tmp_path):
    """A layered run's own journal is mostly layer.await; the child has the work."""
    run = a_run(tmp_path / "runs", "layered")
    _a_child_of(run, rows=12)
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        status, detail = fetch(running.url + "api/run/layered")
        assert status == 200, detail
        assert detail["children"] == [{"id": "children/l001-abc/run", "name": "l001-abc",
                                       "depth": 1, "rows": 12}]
    finally:
        running.stop()


def test_the_journal_reads_a_child_by_the_id_the_detail_gave(tmp_path):
    run = a_run(tmp_path / "runs", "layered")
    _a_child_of(run, rows=12)
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        status, parent = fetch(running.url + "api/journal/layered")
        assert status == 200 and parent["child"] == ""
        status, child = fetch(running.url
                              + "api/journal/layered?child=children%2Fl001-abc%2Frun")
        assert status == 200, child
        assert child["child"] == "children/l001-abc/run"
        assert child["total"] == 12
        assert child["census"] == [{"event": "lease.exec", "count": 12}]
        assert parent["total"] != child["total"]
    finally:
        running.stop()


def test_a_child_id_never_builds_a_path_by_itself(tmp_path):
    a_run(tmp_path / "runs", "layered")
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        for invented in ("children%2F..%2F..%2Fetc%2Frun", "children%2Fnope%2Frun"):
            status, body = fetch(running.url + "api/journal/layered?child=" + invented)
            assert status == 404 and body["error"] == "no such child run"
    finally:
        running.stop()


def _ask_on_the_desk(run, step="deploy-and-measure"):
    """Put one open outside request under a run, where a loop puts it."""
    from multivac_rsi.human_step import EvidenceKind, OutsideRequest, desk_for_run
    from multivac_rsi.loop_structure import Performer
    desk_for_run(run).open(OutsideRequest(
        step=step, operation="evaluate", performer=Performer.HUMAN,
        asks="run the candidate against the live fleet and report p95",
        metric="p95_latency_ms", objective="minimize",
        evidence=EvidenceKind.REAL_DEPLOYMENT))


def test_the_page_shows_what_a_run_is_waiting_to_be_told(tmp_path):
    """Reading a desk is reading the run's own record, so it needs no rights."""
    run = a_run(tmp_path / "runs", "waiting")
    _ask_on_the_desk(run)
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        status, payload = fetch(running.url + "api/desk")
        assert status == 200, payload
        assert payload["can_answer"] is False
        (row,) = payload["open"]
        assert row["run"] == "waiting" and row["step"] == "deploy-and-measure"
        assert row["metric"] == "p95_latency_ms"
        # What happens if nobody answers is the one thing a reader needs told.
        assert row["unreturned"]
    finally:
        running.stop()


def test_a_read_only_page_may_read_the_desk_but_not_answer_it(tmp_path):
    run = a_run(tmp_path / "runs", "waiting")
    _ask_on_the_desk(run)
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        status, body = fetch(running.url + "api/desk",
                             {"run": "waiting", "step": "deploy-and-measure", "value": 1.0})
        assert status == 403 and "web-allow-desk" in body["error"]
        from multivac_rsi.human_step import pending_for_run
        assert len(pending_for_run(run)) == 1
    finally:
        running.stop()


def test_the_page_answers_an_outside_step_and_the_run_stops_waiting(tmp_path):
    """The hole this closes: a console could watch a run ask and not reply."""
    from multivac_rsi.human_step import desk_for_run, pending_for_run
    run = a_run(tmp_path / "runs", "waiting")
    _ask_on_the_desk(run)
    running = serve(tmp_path / "runs", tmp_path / "store", allow_desk=True)
    try:
        status, body = fetch(running.url + "api/desk",
                             {"run": "waiting", "step": "deploy-and-measure",
                              "value": 182.5, "by": "an operator"})
        assert status == 200, body
        assert body["declined"] is False and body["run"] == "waiting"
        assert pending_for_run(run) == ()
        written = json.loads((desk_for_run(run).folder("deploy-and-measure")
                              / "result.json").read_text(encoding="utf-8"))
        assert written["value"] == 182.5 and written["reported_by"] == "an operator"
    finally:
        running.stop()


def test_the_page_may_decline_a_request_too(tmp_path):
    from multivac_rsi.human_step import desk_for_run, pending_for_run
    run = a_run(tmp_path / "runs", "waiting")
    _ask_on_the_desk(run)
    running = serve(tmp_path / "runs", tmp_path / "store", allow_desk=True)
    try:
        status, body = fetch(running.url + "api/desk",
                             {"run": "waiting", "step": "deploy-and-measure",
                              "declined": True, "note": "the fleet is frozen this week"})
        assert status == 200, body
        assert body["declined"] is True
        assert pending_for_run(run) == ()
        written = json.loads((desk_for_run(run).folder("deploy-and-measure")
                              / "result.json").read_text(encoding="utf-8"))
        assert written["declined"] is True and "frozen" in written["note"]
    finally:
        running.stop()


def test_answering_a_step_nothing_asked_about_is_refused(tmp_path):
    a_run(tmp_path / "runs", "waiting")
    running = serve(tmp_path / "runs", tmp_path / "store", allow_desk=True)
    try:
        status, body = fetch(running.url + "api/desk",
                             {"run": "waiting", "step": "no-such-step", "value": 1.0})
        assert status == 409 and body["error"]
    finally:
        running.stop()


def test_the_page_reclaims_the_whole_root_and_asks_for_its_path(tmp_path):
    """The page could release runs one at a time and headings at a time, but the

    whole root was a command line only. Confirmed by the root's full path: a
    run's name would be the wrong promise for an action about all of them."""
    a_run(tmp_path / "runs", "bulk-a")
    a_run(tmp_path / "runs", "bulk-b")
    # reclaim indexes the store, which release never had to.
    (tmp_path / "store/objects").mkdir(parents=True)
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True, quiet_s=0.0)
    try:
        status, planned = fetch(running.url + "api/reclaim", {"keep": "trajectories"})
        assert status == 200, planned
        assert planned["applied"] is False and planned["keep"] == "trajectories"
        assert planned["runs_root"] == str(tmp_path / "runs")
        assert [item["run"] for item in planned["plan"]["runs"]] == ["bulk-a", "bulk-b"]
        assert "freed_human" in planned
        # A run's name does not confirm the root.
        status, refused = fetch(running.url + "api/reclaim",
                                {"keep": "trajectories", "apply": True, "confirm": "bulk-a"})
        assert status == 400 and str(tmp_path / "runs") in refused["error"]
        assert (tmp_path / "runs/bulk-a").is_dir()
    finally:
        running.stop()


@pytest.mark.parametrize("asked, word", [
    ({"keep": "nothing"}, "keep=nothing"),
    ({"keep": "trajectories", "strays": True}, "strays"),
    ({"keep": "trajectories", "now": True}, "restored"),
])
def test_the_page_refuses_what_belongs_to_a_shell(tmp_path, asked, word):
    """Deleting the runs, removing non-runs, and collecting past the grace

    periods are three things a reader of a web page should not be one click
    from; the last has no undo at all."""
    a_run(tmp_path / "runs", "bulk-c")
    (tmp_path / "store/objects").mkdir(parents=True)
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True, quiet_s=0.0)
    try:
        status, body = fetch(running.url + "api/reclaim", asked)
        assert status == 400 and word in body["error"]
        assert (tmp_path / "runs/bulk-c").is_dir()
    finally:
        running.stop()


def test_a_read_only_console_reclaims_nothing_at_all(service):
    status, body = fetch(service.url + "api/reclaim",
                         {"keep": "trajectories", "apply": True,
                          "confirm": str(service.catalog.runs_root)})
    assert status == 403 and "read-only" in body["error"]
    assert (service.catalog.runs_root / "web-demo").is_dir()


def test_a_read_only_console_reclaims_no_group_either(service):
    status, body = fetch(service.url + "api/release-group",
                         {"name": "rsibench_gpqa", "level": "delete", "apply": True,
                          "runs": ["web-demo"], "confirm": "rsibench_gpqa"})
    assert status == 403 and "read-only" in body["error"]
    assert (service.catalog.runs_root / "web-demo").is_dir()


def test_the_journal_answers_with_the_rows_as_they_were_written(service):
    status, payload = fetch(service.url + "api/journal/web-demo")
    assert status == 200, payload
    assert payload["total"] == 4 and payload["matched"] == 4
    assert [item["n"] for item in payload["rows"]] == [0, 1, 2, 3]
    assert payload["rows"][2]["row"]["event"] == "submit"
    assert payload["rows"][2]["row"]["aggregate"] == 0.42
    assert {"event": "eval.last_result", "count": 2} in payload["census"]


def test_the_journal_carries_no_credential_either(service):
    # The status is asserted first on purpose: a 404 answers every assertion
    # below it, and a guard that a missing route satisfies is not a guard.
    status, payload = fetch(service.url + "api/journal/web-demo")
    assert status == 200 and payload["rows"]
    assert "a-credential-no-listing-may-carry" not in json.dumps(payload)


def test_the_journal_names_a_run_and_never_a_path(service):
    status, body = fetch(service.url + "api/journal/web-demo")
    assert status == 200 and body["total"] == 4
    for name in ("../../etc", "web-demo/../..", "nope", ""):
        status, _body = fetch(service.url + "api/journal/" + name)
        assert status == 404, name


def test_the_journal_shows_a_row_whose_fields_the_narrative_has_no_name_for(tmp_path):
    """A real ``monitor_rules_layered`` row, from ac001-val-gepa-20261106a.

    This example used to be that run's ``loop_step_started`` rows, until
    ``NOTABLE`` gained the four fields a loop step is. Re-measured on the same
    run afterwards: 69 of its 198 rows still carry no field ``NOTABLE`` names
    -- 45 ``eval.wait``, 12 ``eval.status``, and this one, whose six fields are
    the whole of what the monitor was told to enforce. The raw journal is where
    rows the narrative has no name for can be read."""
    run = a_run(tmp_path / "runs", "web-steps")
    (run / "monitor_trajectory.jsonl").write_text(json.dumps(
        {"ts": "2026-11-06T03:07:44Z", "event": "monitor_rules_layered",
         "schema": "multivac_rsi.monitor.trajectory.v1", "declarations": 10,
         "forbid_patterns": 9, "sources": ["task", "user"],
         "required_submission_fields": ["rationale", "changed_surface"]}) + "\n",
        encoding="utf-8")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json")
    try:
        _status, detail = fetch(running.url + "api/run/web-steps")
        assert detail["trajectory"][0]["highlights"] == []
        _status, raw = fetch(running.url + "api/journal/web-steps")
    finally:
        running.stop()
    row = raw["rows"][0]["row"]
    assert row["declarations"] == 10 and row["forbid_patterns"] == 9
    assert row["sources"] == ["task", "user"]
    assert row["required_submission_fields"] == ["rationale", "changed_surface"]


def test_the_journal_narrows_to_one_event_and_pages_from_either_end(tmp_path):
    """The shape of a real layered run again: the waiting outnumbers everything,
    so a reader needs the rows of one event and both ends of the file."""
    run = a_run(tmp_path / "runs", "web-many")
    rows = [{"ts": "2026-11-07T14:00:00Z", "event": "layer_started", "ok": True}]
    rows += [{"ts": "2026-11-07T14:00:01Z", "event": "layer.await", "ok": True,
              "index": n} for n in range(300)]
    rows += [{"ts": "2026-11-07T23:00:00Z", "event": "child_run_finished", "ok": False,
              "returncode": 1}]
    (run / "monitor_trajectory.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json")
    try:
        _status, head = fetch(running.url + "api/journal/web-many?start=0&limit=3")
        _status, tail = fetch(running.url + "api/journal/web-many?start=-1&limit=3")
        _status, only = fetch(running.url + "api/journal/web-many?event=layer_started")
    finally:
        running.stop()
    assert head["total"] == 302 and [item["n"] for item in head["rows"]] == [0, 1, 2]
    assert [item["n"] for item in tail["rows"]] == [299, 300, 301]
    assert tail["start"] == 299
    assert tail["rows"][-1]["row"]["ok"] is False
    assert only["event"] == "layer_started" and only["matched"] == 1
    assert only["total"] == 302 and [item["n"] for item in only["rows"]] == [0]
    assert only["census"][0] == {"event": "layer.await", "count": 300}


def test_a_launch_can_continue_a_generation_or_start_from_a_recorded_node(tmp_path, monkeypatch):
    """``scripts/launch_example.py`` takes --parent-run and --from-node, and
    ``run_control.launch`` has always passed both on. The page sent neither, so
    a continuation could be started from a terminal and not from a browser."""
    from multivac_rsi import run_control

    seen = {}

    def record(site_path, site, example, run_id, **rest):
        seen.update(example=example, run_id=run_id, **rest)
        return {"check_ok": True, "ok": True, "run_id": run_id}

    monkeypatch.setattr(run_control, "launch", record)
    a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_launch=True)
    monkeypatch.setattr(running.catalog, "site", lambda: (tmp_path / "site.json", {}))
    try:
        status, body = fetch(running.url + "api/launch",
                             {"example": "demo", "run_id": "web-next", "check_only": True,
                              "parent_run": "web-demo", "from_node": "web-demo:node-7"})
        assert status == 200, body
    finally:
        running.stop()
    assert seen["parent_run"] == "web-demo"
    assert seen["from_node"] == "web-demo:node-7"


def test_the_launcher_is_told_which_runs_have_a_node_to_start_from(tmp_path):
    from multivac_rsi.run_nodes import NODES_DIR

    run = a_run(tmp_path / "runs")
    node = run / NODES_DIR / "node-7"
    node.mkdir(parents=True)
    (node / "node.json").write_text(json.dumps({"kind": "startup", "recorded_at": 1.0}),
                                    encoding="utf-8")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_launch=True)
    try:
        _status, options = fetch(running.url + "api/launch/options")
    finally:
        running.stop()
    assert options["nodes"] == {"web-demo": ["node-7"]}


# --- restoring an object, and pinning one node of a run --------------------
#
# ``storage gc --restore SHA256`` is the undo for everything a collect does and
# neither console had it. ``storage pin --node`` pins one recorded node, which
# matters now that a launch can start from one: a reader could start from a node
# they could not keep.


def a_node(run: Path, node_id: str = "node-7", **extra) -> Path:
    from multivac_rsi.run_nodes import NODES_DIR

    node = run / NODES_DIR / node_id
    node.mkdir(parents=True)
    (node / "node.json").write_text(json.dumps(
        {"kind": "startup", "recorded_at": 1.0, "bytes": 2048, **extra}), encoding="utf-8")
    return node


def test_an_object_the_collect_moved_to_trash_can_be_restored(tmp_path):
    a_run(tmp_path / "runs")
    store = tmp_path / "store"
    (store / "objects").mkdir(parents=True)
    digest = "a" * 64
    (store / "trash" / f"{digest}@100").mkdir(parents=True)
    running = serve(tmp_path / "runs", store, allow_release=True)
    try:
        status, body = fetch(running.url + "api/restore", {"sha256": digest})
        assert status == 200, body
        assert body["ok"] is True and body["sha256"] == digest
        assert (store / "objects" / digest).is_dir()
        assert not list((store / "trash").glob(digest + "@*"))
        # Asked again it says there is nothing there rather than pretending.
        status, body = fetch(running.url + "api/restore", {"sha256": digest})
        assert status == 409 and "trash" in body["error"]
    finally:
        running.stop()


def test_restoring_takes_a_digest_and_nothing_else(tmp_path):
    """``restore`` globs the trash with whatever it is handed, so the identity
    is checked against the store's own rule -- ObjectStore.lookup's -- before
    anything reaches the filesystem."""
    a_run(tmp_path / "runs")
    store = tmp_path / "store"
    (store / "objects").mkdir(parents=True)
    running = serve(tmp_path / "runs", store, allow_release=True)
    try:
        for bad in ("", "a" * 63, "a" * 65, "../../etc", "A" * 64, "z" * 64,
                    "a" * 64 + "@1", "*"):
            status, body = fetch(running.url + "api/restore", {"sha256": bad})
            assert status == 400 and "sha256" in body["error"], bad
    finally:
        running.stop()


def test_a_read_only_console_restores_nothing(service):
    status, body = fetch(service.url + "api/restore", {"sha256": "a" * 64})
    assert status == 403 and "read-only" in body["error"]


def test_the_detail_lists_the_nodes_a_run_recorded(tmp_path):
    run = a_run(tmp_path / "runs")
    a_node(run)
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        _status, detail = fetch(running.url + "api/run/web-demo")
    finally:
        running.stop()
    assert detail["nodes"] == [
        {"node_id": "node-7", "kind": "startup", "bytes": 2048, "pinned": False}]
    # list_nodes answers with the node's path too, and that is the site's.
    assert "path" not in detail["nodes"][0]
    assert str(tmp_path) not in json.dumps(detail["nodes"])


def test_a_recorded_node_is_pinned_and_unpinned_through_the_same_route(tmp_path):
    from multivac_rsi.run_nodes import PIN

    run = a_run(tmp_path / "runs")
    node = a_node(run)
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True)
    try:
        status, body = fetch(running.url + "api/pin",
                             {"run": "web-demo", "node": "node-7",
                              "reason": "the gen0 weights"})
        assert status == 200, body
        assert body["pinned"] is True and body["node"] == "node-7"
        assert (node / PIN).is_file()
        assert "the gen0 weights" in (node / PIN).read_text(encoding="utf-8")
        # A node of a run is a different object from the run: pinning one does
        # not pin the other, and whether it is pinned is read from its own marker.
        assert not (run / "control/storage_pin.json").exists()
        _status, detail = fetch(running.url + "api/run/web-demo")
        assert detail["nodes"][0]["pinned"] is True
        assert detail["facts"]["pinned"] is False
        status, body = fetch(running.url + "api/pin", {"run": "web-demo", "node": "node-7"})
        assert status == 200 and body["pinned"] is False
        assert not (node / PIN).exists()
    finally:
        running.stop()


def test_pinning_a_node_that_was_never_recorded_is_refused_not_created(tmp_path):
    run = a_run(tmp_path / "runs")
    a_node(run)
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True)
    try:
        status, body = fetch(running.url + "api/pin", {"run": "web-demo", "node": "nope"})
        assert status == 409 and "not recorded" in body["error"]
        for bad in ("../../etc", "a/b"):
            status, body = fetch(running.url + "api/pin", {"run": "web-demo", "node": bad})
            assert status == 400 and "node id" in body["error"], bad
    finally:
        running.stop()


def test_the_run_pin_still_toggles_with_no_node_named(tmp_path):
    run = a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", allow_release=True)
    try:
        status, body = fetch(running.url + "api/pin", {"run": "web-demo"})
        assert status == 200 and body["pinned"] is True and body["node"] == ""
        assert (run / "control/storage_pin.json").is_file()
        status, body = fetch(running.url + "api/pin", {"run": "web-demo"})
        assert status == 200 and body["pinned"] is False
        assert not (run / "control/storage_pin.json").exists()
    finally:
        running.stop()


def test_a_read_only_console_does_not_pin_or_unpin_anything(tmp_path):
    """``/api/pin`` was routed above the permission checks. A console opened
    with no rights printed "read-only" and still wrote the pin marker into the
    run directory for whoever clicked, and removed one the same way -- and an
    unpin is what lets a later release take the run."""
    from multivac_rsi import storage
    from multivac_rsi.run_nodes import PIN

    run = a_run(tmp_path / "runs")
    node = a_node(run)
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store")
    try:
        before = sorted(str(path.relative_to(run)) for path in run.rglob("*"))
        for payload in ({"run": "web-demo"}, {"run": "web-demo", "node": "node-7"}):
            status, body = fetch(running.url + "api/pin", payload)
            assert status == 403 and "--web-allow-release" in body["error"], payload
        assert sorted(str(path.relative_to(run)) for path in run.rglob("*")) == before
        # And it does not take away a pin somebody with the rights put there.
        storage.pin(run, reason="kept on the host")
        storage.pin(run, node="node-7", reason="kept on the host")
        for payload in ({"run": "web-demo"}, {"run": "web-demo", "node": "node-7"}):
            status, _body = fetch(running.url + "api/pin", payload)
            assert status == 403, payload
        assert (run / "control/storage_pin.json").is_file() and (node / PIN).is_file()
        # The page is told, so it offers neither button.
        _status, detail = fetch(running.url + "api/run/web-demo")
        assert detail["can_release"] is False
    finally:
        running.stop()


def test_the_page_offers_a_pin_only_where_the_console_may_pin():
    at = PAGE.index('data-act="pin"')
    assert "data.can_release ?" in PAGE[at - 60:at], "the pin button is drawn whatever the rights"
    at = PAGE.index('data-node="')
    assert "data.can_release ?" in PAGE[at - 60:at], "a node's pin button is drawn whatever the rights"


def test_the_page_offers_the_two_new_operations_it_has_routes_for(service):
    for marker in ("api/restore", "data-node"):
        assert marker in PAGE, marker


# --- the console defects found driving both consoles on 11-12 ----------------


def test_the_listed_best_is_the_detail_pages_best_in_the_declared_direction(tmp_path):
    """The list took max() of the history's scores whatever the metric's
    direction, and a layered run's rounds rather than its base's attempts."""
    from test_runs_console import minimised_run
    minimised_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json")
    try:
        running.catalog.summaries.wait()
        status, listing = fetch(running.url + "api/runs")
        assert status == 200 and listing["zone"] == "UTC"
        row = listing["runs"][0]
        status, detail = fetch(running.url + "api/run/gap-demo")
        attempts = [p["score"] for p in detail["chart"]["points"] if p["kind"] != "reference"]
        assert row["direction"] == "minimize" and row["best"] == min(attempts) == 1.2
        assert row["attempts"] == len(attempts) and row["delta"] == pytest.approx(0.3)
        assert detail["facts"]["best"] == row["best"] and detail["zone"] == "UTC"
    finally:
        running.stop()


def test_the_page_prints_its_zone_and_every_time_through_one_formatter():
    assert "column.zoned" in PAGE and 'key: "started", label: "started", zoned: true' in PAGE
    # The narrative's own clock, not a slice of an ISO string with no date.
    assert "entry.when ||" in PAGE and '(entry.ts || "").slice(11, 19)' not in PAGE
    assert "times in ${esc(data.zone || state.zone)}" in PAGE


def test_a_trajectory_row_carries_its_time_dated_and_in_the_zone(service):
    status, body = fetch(service.url + "api/run/web-demo")
    assert status == 200
    assert [row["when"] for row in body["trajectory"]][:1] == ["10-29 00:00:00"]


def test_a_run_carries_its_verdict_to_the_page(tmp_path):
    run = a_run(tmp_path / "runs")
    (run / "control/monitor_result.json").write_text(json.dumps(
        {"ok": False, "stop": "task_finalization_failed", "agent_stop": "budget_exhausted"}),
        encoding="utf-8")
    described = describe(read_facts(run), set())
    assert described["verdict"]["ok"] is False
    assert described["verdict"]["line"] == (
        "failed · stop task_finalization_failed — the final evaluation did not"
        " complete after the agent stopped with budget_exhausted")
    assert 'id="verdict"' in PAGE and "f.verdict.line" in PAGE


def test_a_page_stop_records_who_stopped_and_the_run_reads_as_stopped(tmp_path, monkeypatch):
    run = a_run(tmp_path / "runs")
    (tmp_path / "store").mkdir()
    records = tmp_path / "records" / "web-demo"
    records.mkdir(parents=True)
    import os
    (records / "controller.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    site = {"runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records")}
    sent = []
    monkeypatch.setattr("multivac_rsi.run_control.os.kill", lambda pid, sig: sent.append(sig))
    running = serve(tmp_path / "runs", tmp_path / "store", cache=tmp_path / "sizes.json",
                    allow_launch=True)
    monkeypatch.setattr(running.catalog, "site", lambda: (tmp_path / "site.json", site))
    try:
        status, body = fetch(running.url + "api/stop", {"run": "web-demo", "confirm": "web-demo"})
        assert status == 200 and body["signalled"] is True
        request = json.loads((run / "control/stop_request.json").read_text(encoding="utf-8"))
        assert request["reason"] == "operator_stop" and request["via"] == "web console"
        assert request["by"]
    finally:
        running.stop()
