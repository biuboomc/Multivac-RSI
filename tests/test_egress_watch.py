"""Driver-only egress for evaluated sessions: advisory proxy variables plus sampled detection."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.egress_watch import (CLOSED_PROXY, Watch, advisory_environment, main, outbound_violations,
                                  parse_table)

HEADER = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"


def _row(local, remote, state):
    return "   0: %s %s %s 00000000:00000000 00:00000000 00000000  1000        0 1 1\n" % (local, remote, state)


# 0100007F = 127.0.0.1, 0A0B0C64 = 100.12.11.10, 22D7B85D = 93.184.215.34 (little-endian words)
TCP = HEADER + "".join([
    _row("00000000:0016", "00000000:0000", "0A"),            # sshd listening on 22
    _row("0A0B0C64:0016", "0B0B0C64:D431", "01"),            # inbound shell on 22: not egress
    _row("0A0B0C64:A000", "0A0B0C64:A0FB", "01"),            # to the Driver proxy 100.12.11.10:41211
    _row("0100007F:9000", "0100007F:0009", "02"),            # loopback
    _row("0A0B0C64:A001", "22D7B85D:01BB", "06"),            # to 93.184.215.34:443, closed (TIME_WAIT)
])


def test_tables_parse_into_endpoints_and_states():
    rows = parse_table(TCP, proto="tcp", family=4)
    assert rows[0]["state"] == "LISTEN" and rows[0]["local"] == ("0.0.0.0", 22)
    assert rows[2]["remote"] == ("100.12.11.10", 41211)
    assert rows[4]["remote"] == ("93.184.215.34", 443) and rows[4]["state"] == "TIME_WAIT"


def test_only_outbound_non_driver_non_loopback_connections_count():
    rows = parse_table(TCP, proto="tcp", family=4)
    found = outbound_violations(rows, {("100.12.11.10", 41211)})
    assert [row["remote"] for row in found] == [("93.184.215.34", 443)]


def test_ipv6_tables_and_mapped_addresses(tmp_path):
    mapped = "0000000000000000FFFF00000A0B0C64:A0FB"  # ::ffff:100.12.11.10
    text = HEADER + _row("00000000000000000000000000000000:A002", mapped, "01")
    assert parse_table(text, proto="tcp6", family=6)[0]["remote"] == ("100.12.11.10", 41211)


def test_a_watch_accumulates_distinct_endpoints_and_reports_advisory(tmp_path):
    (tmp_path / "tcp").write_text(TCP)
    (tmp_path / "udp").write_text(HEADER + _row("0A0B0C64:B000", "08080808:0035", "01"))  # DNS to 8.8.8.8
    watch = Watch({("100.12.11.10", 41211)}, proc_net=tmp_path)
    watch.sample()
    watch.sample()
    report = watch.report(interval_s=0.25, exit_code=0)
    assert report["enforcement"] == "advisory" and report["samples"] == 2
    assert report["non_driver_endpoints"] == 2
    assert {item["remote"] for item in report["endpoints"]} == {"93.184.215.34:443", "8.8.8.8:53"}
    assert report["unreadable_tables"] == ["tcp6", "udp6"]


def test_advisory_variables_send_honouring_clients_nowhere_but_the_driver():
    env = advisory_environment("100.12.11.10")
    assert env["HTTPS_PROXY"] == env["http_proxy"] == env["ALL_PROXY"] == CLOSED_PROXY
    assert env["NO_PROXY"] == env["no_proxy"] == "localhost,127.0.0.1,::1,100.12.11.10"
    with pytest.raises(ValueError):
        advisory_environment("")


@pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="needs Linux /proc/net")
def test_the_wrapper_runs_the_command_and_writes_its_report(tmp_path):
    out = tmp_path / "egress.json"
    code = main(["--allow", "127.0.0.1:1", "--out", str(out), "--interval", "0.05", "--",
                 sys.executable, "-c", "import sys; sys.exit(3)"])
    report = json.loads(out.read_text())
    assert code == 3 and report["command_exit_code"] == 3 and report["samples"] >= 2
    assert report["allowed"] == ["127.0.0.1:1"]


def test_driver_only_sessions_are_wrapped_routed_and_recorded(tmp_path, monkeypatch):
    import rsiplat.agent_cpu as agent_cpu
    import rsiplat.compute.readiness as readiness
    from rsiplat.compute.backend import BackendError
    from rsiplat_evals_solvers.plan_harness_backend import PlanHarnessScorer
    monkeypatch.setattr(readiness, "wait_compute_ready", lambda *a, **k: None)
    monkeypatch.setattr(agent_cpu, "stage_platform_runtime", lambda *a, **k: {"PYTHONPATH": "/rt"})
    (tmp_path / "splits/test/a").mkdir(parents=True)
    (tmp_path / "splits/test/a/items.json").write_text("{}")
    calls, journal = {}, []
    egress = {"non_driver_endpoints": 1, "samples": 9}

    class Compute:
        def request(self, spec):
            return "lease-1"

        def put(self, *args):
            pass

        def connect_exec(self, lease, argv, timeout_s):
            calls["argv"] = argv
            return SimpleNamespace(exit_code=0, timed_out=False, stdout="", stderr="")

        def get(self, lease, path):
            target = tmp_path / ("got-" + Path(path).name)
            target.write_text(json.dumps(egress) if path.endswith("egress.json")
                              else json.dumps({"id": "a", "final": "x"}) + "\n")
            return target

        def release(self, lease):
            pass

    host = SimpleNamespace(host_compute=lambda: Compute(),
                           artifacts=SimpleNamespace(resolve=lambda artifact: artifact),
                           trajectory_journal=lambda: SimpleNamespace(append=lambda event, **f: journal.append((event, f))))
    scorer = object.__new__(PlanHarnessScorer)
    scorer.host, scorer.splits_root, scorer.brief = host, tmp_path / "splits", "Brief."
    scorer.channels, scorer.sources, scorer.runtime_source_root = [], {}, tmp_path
    scorer.protocol = {"prompt_files": ["items.json"]}
    scorer.session_trace_max_bytes = 0
    scorer.session = {"worker_image": "img", "execution_timeout_s": 60, "cpu": 1, "mem_gb": 1, "queue_timeout_s": 60,
                      "concurrency": 1, "session_timeout_s": 60, "environment": {}, "image_input": False,
                      "python": "python3", "egress": "driver_only"}
    driver = {"base_url": "http://100.12.11.10:41211/v1"}
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = scorer._sessions(tmp_path, "test", ["a"], run_dir, driver, {}, None)
    assert rows == [{"id": "a", "final": "x"}]
    argv = calls["argv"]
    assert "HTTPS_PROXY=" + CLOSED_PROXY in argv and "RSI_DSH_WEB_TOOLS=disabled" in argv
    assert "NO_PROXY=localhost,127.0.0.1,::1,100.12.11.10" in argv
    wrapped = argv[argv.index("rsiplat.egress_watch") - 2:]
    assert wrapped[:6] == ["python3", "-m", "rsiplat.egress_watch", "--allow", "100.12.11.10:41211", "--out"]
    assert wrapped[-2:] == ["rsiplat_evals_harness_support.dsh_harness_worker", "/job/config.json"]
    assert json.loads((run_dir / "egress.json").read_text()) == egress
    assert journal[-1][0] == "evaluated_session_egress" and journal[-1][1]["non_driver_endpoints"] == 1
    scorer.session["egress_violation"] = "fail"
    with pytest.raises(BackendError, match="other than the Driver proxy"):
        scorer._sessions(tmp_path, "test", ["a"], run_dir, driver, {}, None)


def test_driver_only_options_are_validated(tmp_path):
    from test_plan_harness_evaluation import ROOT, plugin
    from test_solver_checker_evaluation import IMAGE
    session = {"worker_image": IMAGE, "runtime_source_root": str(ROOT)}
    assert plugin(tmp_path, session={**session, "egress": "driver_only", "egress_violation": "fail"})
    for bad, message in (({"egress": "closed"}, "egress is"), ({"egress_violation": "fail"}, "applies to"),
                         ({"egress": "driver_only", "environment": {"HTTPS_PROXY": "http://x:1"}}, "egress proxy")):
        with pytest.raises(ValueError, match=message):
            plugin(tmp_path, session={**session, **bad})
