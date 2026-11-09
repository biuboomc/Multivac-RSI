"""The web console serves the same runs, and refuses what it was not opened to do."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from rsiplat import runs_web
from rsiplat.runs_web import PAGE, Catalog, describe, serve
from rsiplat.run_facts import read_facts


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
            request.add_header("X-Rsiplat-Console", "1")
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
    status, payload = fetch(service.url + "api/runs")
    assert status == 200
    assert [run["name"] for run in payload["runs"]] == ["web-demo"]
    run = payload["runs"][0]
    assert run["task"] == "rsibench_gpqa"
    assert run["driver"] == "codex / gpt-6.1"
    assert run["best"] == 0.42
    assert payload["roots"]["runs"] == str(tmp_path / "runs")
    assert payload["sizes"]["on"] is False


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
        status, _body = fetch(service.url + "api/pin", {"run": name})
        assert status == 404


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
    monkeypatch.setenv("SSH_CONNECTION", "10.1.2.3 55000 93.184.216.34 22")
    monkeypatch.setenv("USER", "operator")
    assert service.tunnel().endswith("operator@93.184.216.34")
    monkeypatch.delenv("SSH_CONNECTION")
    assert service.tunnel().endswith("<how you reach this host>")


@pytest.mark.parametrize("arrival", ["100.64.0.1", "10.4.0.35", "192.168.1.5", "127.0.0.1", "not-an-address"])
def test_an_address_the_network_will_not_route_is_not_suggested(service, monkeypatch, arrival):
    """The address this shell arrived on is the server's own, and behind a gateway
    it is carrier-NAT: an operator copied one and got a connection timed out. A
    suggestion that looks authoritative and fails is worse than none."""
    monkeypatch.setenv("SSH_CONNECTION", f"10.1.2.3 55000 {arrival} 22")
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
    status, payload = fetch(service.url + "api/tasks")
    assert status == 200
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
    # A template with no port is not one, and no template is no address: either
    # way a guess here would be a link that fails.
    assert service.public_url("") == ""
    assert service.public_url("https://console.example.org/no-port/") == ""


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
              "schema": "rsiplat.monitor.trajectory.v1"} for _ in range(400)]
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
    """The field names live in run_facts.NOTABLE, so the page must not list any."""
    assert "entry.highlights" in PAGE
    for name in ("declared", "rationale", "stop_reason", "changed_surface"):
        assert name not in PAGE


def test_the_detail_carries_every_charge_and_the_leases_the_ledger_records(service):
    _status, detail = fetch(service.url + "api/run/web-demo")
    assert [row["kind"] for row in detail["spend"]] == ["note", "llm"]
    assert detail["spend"][1]["tokens"] == 2048
    assert detail["spend"][1]["when"] and detail["spend"][1]["when"] != "-"
    assert detail["leases"] == []
    assert "every charge" in PAGE and "leases it held" in PAGE

