"""Core platform tests for OS process identity PAL (_os_process) and run_takeover."""
from __future__ import annotations

import os

from multivac_rsi import _os_process, run_takeover


def test_os_process_current_platform_ownership_roundtrip(tmp_path):
    """Ownership claim/beat/verdict/release works natively on supported OSes."""
    assert _os_process.boot_id()
    assert _os_process.pid_namespace()
    assert _os_process.process_start_ticks()

    run_dir = tmp_path / "run"
    record = run_takeover.claim_ownership(run_dir)
    assert record["boot_id"] == run_takeover.boot_id()
    assert record["pid_namespace"] == run_takeover.pid_namespace()
    assert record["pid_start_ticks"] == run_takeover.process_start_ticks()

    verdict = run_takeover.owner_verdict(run_dir)
    assert verdict["owned"] is True
    assert verdict["reason"] == "process_alive"
    assert verdict["pid_comparable"] is True

    hb = run_takeover.start_heartbeat(run_dir, interval_s=0.05)
    try:
        assert run_takeover.beat_state(run_dir) == "alive"
    finally:
        hb.stop()
    assert run_takeover.release_ownership(run_dir) is True
    assert run_takeover.owner_verdict(run_dir)["owned"] is False


def test_os_process_darwin_dispatch_uses_sysctl_and_kinfo(monkeypatch):
    """Darwin dispatch returns host namespace, sysctl boot UUID, and kinfo start timestamp."""
    monkeypatch.setattr(_os_process, "_darwin_boot_id", lambda: "450c93c8-33d6-4fb4-8be3-fbc50b5be6b2")
    monkeypatch.setattr(_os_process, "_darwin_kinfo", lambda pid: (1796907448, 776781, 2) if pid == 4242 else None)

    assert _os_process.boot_id(platform="darwin") == "450c93c8-33d6-4fb4-8be3-fbc50b5be6b2"
    assert _os_process.pid_namespace(platform="darwin") == "darwin:host"
    assert _os_process.process_start_ticks(4242, platform="darwin") == "1796907448.776781"
    assert _os_process.process_start_ticks(999999, platform="darwin") is None
    assert _os_process.process_condition(4242, platform="darwin") == {"state": "R", "wchan": None}


def test_os_process_darwin_filters_zombie_state(monkeypatch):
    """Darwin SZOMB (status=5) is treated as exited (None start ticks), matching Linux Z/X/x."""
    monkeypatch.setattr(_os_process, "_darwin_kinfo", lambda pid: (1796907448, 123, 5))
    assert _os_process.process_start_ticks(1234, platform="darwin") is None
    assert _os_process.process_condition(1234, platform="darwin") == {"state": "Z", "wchan": None}


def test_os_process_unsupported_platform_returns_none():
    assert _os_process.boot_id(platform="plan9") is None
    assert _os_process.pid_namespace(platform="plan9") is None
    assert _os_process.process_start_ticks(os.getpid(), platform="plan9") is None
    assert _os_process.process_condition(os.getpid(), platform="plan9") == {"state": None, "wchan": None}
