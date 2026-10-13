"""Operator stop signals release leases instead of draining or leaking them."""
import os
import signal

import pytest
from rsiplat.budget import LedgerKind
from rsiplat.compute.gateway import abort_active_leases
from rsiplat.compute.lease import LeaseSpec, LeaseState, Role
from rsiplat.run_config import ControllerStop, RunConfig, _install_stop_signals, run_from_config
from test_run_config import setup_config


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
        with pytest.raises(ControllerStop, match="SIGTERM"):
            os.kill(os.getpid(), signal.SIGTERM)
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

    monkeypatch.setattr("rsiplat.run_config.run_agent_process", interrupted)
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
