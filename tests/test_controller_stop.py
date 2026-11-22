"""Operator stop signals release leases instead of draining or leaking them."""
import os
import signal

import pytest
from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.gateway import abort_active_leases
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.controller_stop import close_pool, request_stop, stop_requested
from multivac_rsi.run_config import ControllerStop, RunConfig, _install_stop_signals, run_from_config
from test_run_config import setup_config


@pytest.fixture(autouse=True)
def fresh_stop(monkeypatch):
    """A stop is process-wide; keep it from leaking into other tests."""
    import threading
    monkeypatch.setattr("multivac_rsi.controller_stop._STOP", threading.Event())


def test_abort_kills_live_leases_with_a_receipted_note(gpu_host):
    lid = gpu_host.host_compute().request(LeaseSpec(role=Role.HEVAL, image="img", timeout_s=60, gpu=1))
    assert gpu_host.gateway.state(lid) == LeaseState.READY
    assert abort_active_leases("controller stop: SIGTERM") >= 1
    assert gpu_host.gateway.state(lid) == LeaseState.KILLED
    assert any("controller stop" in entry.note for entry in gpu_host.ledger.of_kind(LedgerKind.NOTE))
    assert lid not in gpu_host.gateway.active_leases()


def test_first_signal_unwinds_and_second_is_fatal():
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        _install_stop_signals()
        assert not stop_requested()
        with pytest.raises(ControllerStop, match="SIGTERM"):
            os.kill(os.getpid(), signal.SIGTERM)
        assert stop_requested()
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGINT) is signal.SIG_DFL
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def test_stop_during_agent_run_releases_leases_before_closing(tmp_path, monkeypatch):
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    seen = {}

    def interrupted(host, spec):
        lid = host.host_compute().request(LeaseSpec(role=Role.HEVAL, image="img", timeout_s=60, gpu=0))
        seen["host"], seen["lid"] = host, lid
        raise ControllerStop("SIGTERM")

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", interrupted)
    with pytest.raises(ControllerStop):
        run_from_config(config)
    host = seen["host"]
    assert host.gateway.state(seen["lid"]) == LeaseState.KILLED
    # Killed by the stop path before Host.close drains; shutdown uses another reason.
    notes = [entry.note for entry in host.ledger.of_kind(LedgerKind.NOTE)]
    assert "killed: controller stop: SIGTERM" in notes and "killed: gateway shutdown" not in notes
    events = [path for path in config.run_dir.rglob("*") if path.is_file() and path.suffix in {".jsonl", ".md"}
              and "controller_stop" in path.read_text(encoding="utf-8", errors="replace")]
    assert events


def test_abort_interrupts_an_exec_that_holds_the_lease(gpu_host, monkeypatch):
    import threading
    import time
    from multivac_rsi.compute.backend import BackendError

    backend = gpu_host.gateway.backend
    destroyed, started = threading.Event(), threading.Event()
    original_destroy = backend.destroy

    def blocking_exec(handle, argv, env, timeout_s):
        started.set()
        if not destroyed.wait(30):
            raise AssertionError("abort never ended the remote unit")
        raise BackendError("unit destroyed during exec")

    def destroy(handle):
        destroyed.set()
        return original_destroy(handle)

    monkeypatch.setattr(backend, "exec", blocking_exec)
    monkeypatch.setattr(backend, "destroy", destroy)
    lid = gpu_host.host_compute().request(LeaseSpec(role=Role.HEVAL, image="img", timeout_s=600, gpu=1))
    worker = threading.Thread(target=lambda: pytest.raises(BackendError, gpu_host.gateway.exec, lid, ["sleep"], 600))
    worker.start()
    assert started.wait(10)
    began = time.monotonic()
    assert gpu_host.gateway.abort(lid, "controller stop: SIGTERM", grace_s=0.2) is True
    worker.join(10)
    assert not worker.is_alive() and time.monotonic() - began < 10
    assert gpu_host.gateway.state(lid).terminal
    notes = [entry.note for entry in gpu_host.ledger.of_kind(LedgerKind.NOTE)]
    assert "interrupting exec: controller stop: SIGTERM" in notes


def test_stopped_pools_do_not_wait_for_hung_work():
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    release, started = threading.Event(), threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        def hung():
            started.set()
            release.wait(30)
        running = pool.submit(hung)
        queued = pool.submit(lambda: None)
        assert started.wait(10)
        request_stop()
        began = time.monotonic()
        close_pool(pool)
        assert time.monotonic() - began < 5
        assert queued.cancelled() and not running.done()
    finally:
        release.set()


def test_stop_abandons_a_hung_final_evaluation(tmp_path, monkeypatch):
    """A stop during a fixed final protocol releases leases instead of joining it."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    release, started = threading.Event(), threading.Event()
    seen = {}

    def interrupted(host, spec):
        lid = host.host_compute().request(LeaseSpec(role=Role.HEVAL, image="img", timeout_s=60, gpu=0))
        seen["host"], seen["lid"] = host, lid
        pool = ThreadPoolExecutor(max_workers=1)
        pool.submit(lambda: (started.set(), release.wait(30)))
        assert started.wait(10)
        try:
            request_stop()
            raise ControllerStop("SIGTERM")
        finally:
            close_pool(pool)

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", interrupted)
    began = time.monotonic()
    try:
        with pytest.raises(ControllerStop):
            run_from_config(config)
        assert time.monotonic() - began < 20
        assert seen["host"].gateway.state(seen["lid"]) == LeaseState.KILLED
    finally:
        release.set()


def test_stopped_controller_exits_without_joining_hung_threads(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "hung.py"
    script.write_text(
        "import threading\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from multivac_rsi.run_config import _exit_abandoning_workers\n"
        "pool = ThreadPoolExecutor(max_workers=1)\n"
        "pool.submit(threading.Event().wait)\n"
        "print('cleaned up')\n"
        "_exit_abandoning_workers(130)\n", encoding="utf-8")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert done.returncode == 130 and done.stdout.strip() == "cleaned up"


def test_stopped_driver_proxy_does_not_wait_for_a_stalled_client():
    import socket
    import time
    from types import SimpleNamespace
    from multivac_rsi.driver_proxy import DriverStreamProxy

    driver = SimpleNamespace(request_budget_owner=object(), spec=SimpleNamespace(timeout_s=60))
    proxy = DriverStreamProxy(driver).start()
    host, port = proxy.server.server_address[:2]
    client = socket.create_connection((host, port))
    try:
        # A partial request keeps its handler thread blocked on the socket.
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n")
        time.sleep(0.5)
        request_stop()
        began = time.monotonic()
        proxy.close()
        assert time.monotonic() - began < 10
    finally:
        client.close()


def test_an_operator_stop_is_recorded_as_one_with_who_and_when(tmp_path, monkeypatch):
    """The two runs stopped from the consoles on 11-12 ended with stop null and
    a ControllerStop with no stage, and both consoles listed one as active."""
    import json
    from multivac_rsi.run_facts import read_facts
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)

    def interrupted(host, spec):
        request = config.run_dir / "control/stop_request.json"
        request.write_text(json.dumps({"reason": "operator_stop", "by": "someone",
                                       "via": "web console", "at": 1762398420.0}),
                           encoding="utf-8")
        raise ControllerStop("SIGTERM")

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", interrupted)
    with pytest.raises(ControllerStop):
        run_from_config(config)
    result = json.loads((config.run_dir / "control/monitor_result.json").read_text(encoding="utf-8"))
    assert result["stop"] == "operator_stop" and result["ok"] is False
    assert result["stop_request"]["by"] == "someone" and result["stop_request"]["via"] == "web console"
    rows = [json.loads(line) for line in
            (config.run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    stopped = [row for row in rows if row.get("event") == "controller_stop"]
    assert stopped and stopped[-1]["stop"] == "operator_stop" and stopped[-1]["stopped_by"] == "someone"
    facts = read_facts(config.run_dir)
    assert facts.state == "stopped" and facts.stop == "operator_stop"


def test_a_signal_nobody_recorded_is_still_named(tmp_path, monkeypatch):
    import json
    path, _raw = setup_config(tmp_path)
    config = RunConfig.load(path)
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process",
                        lambda host, spec: (_ for _ in ()).throw(ControllerStop("SIGTERM")))
    with pytest.raises(ControllerStop):
        run_from_config(config)
    result = json.loads((config.run_dir / "control/monitor_result.json").read_text(encoding="utf-8"))
    assert result["stop"] == "controller_signal"
