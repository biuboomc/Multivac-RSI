"""The web console serves the same runs, and refuses what it was not opened to do."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from rsiplat.runs_web import PAGE, Catalog, describe, serve
from rsiplat.run_facts import read_facts


def a_run(root: Path, name: str = "web-demo") -> Path:
    """One run with the fields a listing reads, and a secret it must not read."""
    run = root / name
    (run / "control").mkdir(parents=True)
    (run / "control/run_config.json").write_text(json.dumps({
        "package": "/somewhere/examples/task_packages/rsibench_gpqa",
        "agent": {"harness": "codex", "driver": {"model": "gpt-6.1"},
                  "env": {"OPENAI_API_KEY": "a-credential-no-listing-may-carry"}},
    }), encoding="utf-8")
    (run / "ledger.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [
        {"ts": 1000.0, "kind": "note", "wall_s": 0.0, "gpu_s": 0.0, "tokens": 0},
        {"ts": 4600.0, "kind": "llm", "wall_s": 3600.0, "gpu_s": 1800.0, "tokens": 2048},
    ]), encoding="utf-8")
    (run / "monitor_trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [
        {"ts": "2026-10-29T00:00:00Z", "event": "eval.last_result", "ok": True,
         "attempt_id": "att-0001", "aggregate": 0.31},
        {"ts": "2026-10-29T01:00:00Z", "event": "eval.last_result", "ok": True,
         "attempt_id": "att-0002", "aggregate": 0.42},
    ]), encoding="utf-8")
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


def test_the_tunnel_command_names_the_port_it_actually_bound(service):
    assert f"-L {service.port}:127.0.0.1:{service.port}" in service.tunnel("control-host")
    assert service.tunnel("control-host").endswith("control-host")
    # Unasked, the destination stays a placeholder: the host's own hostname is
    # not what an ssh config reaches it by, so printing it would be a command
    # that looks right and does not work.
    assert service.tunnel().endswith("<this host>")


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
