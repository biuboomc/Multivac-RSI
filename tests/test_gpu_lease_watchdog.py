"""The GPU lease watchdog's decision rule, and the measurements behind it."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

WATCHDOG = Path(__file__).resolve().parents[1] / "scripts/gpu_lease_watchdog.py"

# Measured on this cluster, 2026-11-02, one H200 under charged group's public
# pool: the same card idle and then running a bf16 matmul loop.
IDLE_H200 = (123.07, 0.0, 0.0)        # power W, utilisation %, memory MiB
LOADED_H200 = (494.21, 100.0, 1227.0)
OPERATOR_FLOOR_W = 40.0


def _module():
    spec = importlib.util.spec_from_file_location("gpu_lease_watchdog", WATCHDOG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def watchdog_module():
    return _module()


def test_power_alone_cannot_separate_an_idle_h200_from_a_working_one():
    """Why utilisation, not power, is the wedge signal.

    The operator's rule is that a GPU job must draw more than 40 W. An idle H200
    on this cluster draws three times that, so a watchdog built on the rule's own
    threshold would have passed the card that was held doing nothing for 4h24m.
    """
    assert IDLE_H200[0] > OPERATOR_FLOOR_W
    assert IDLE_H200[1] == 0 and LOADED_H200[1] > 0


def _journal(path: Path, entries) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")


def _spec_record(lease: str, gpu: int, role: str) -> dict:
    return {"type": "run", "record": {"effective_arguments": {
        "lease_id": lease, "spec": {"gpu": gpu, "role": role, "cpu": 8}}}}


def _data(handle: str, lease: str, role: str, released: bool) -> dict:
    return {"type": "resource", "handle": handle,
            "data": {"lease_id": lease, "role": role, "released": released}}


def test_only_unreleased_leases_that_requested_a_device_are_candidates(tmp_path, watchdog_module):
    run = tmp_path / "run"
    _journal(run / "compute_device.jsonl", [
        _spec_record("lease-gpu", 1, "train"),
        _spec_record("lease-cpu", 0, "agent"),
        _spec_record("lease-done", 1, "heval"),
        _data("job-gpu", "lease-gpu", "train", False),
        _data("job-cpu", "lease-cpu", "agent", False),      # 0 GPU: nothing to release
        _data("job-done", "lease-done", "heval", False),
        _data("job-done", "lease-done", "heval", True),     # later record wins
    ])
    holders = watchdog_module.gpu_handles(run)
    assert set(holders) == {"job-gpu"}
    assert holders["job-gpu"]["gpu"] == 1 and holders["job-gpu"]["role"] == "train"


def test_heartbeat_takes_the_newest_file_including_a_child_run(tmp_path, watchdog_module):
    run = tmp_path / "run"
    (run / "children/l001/run").mkdir(parents=True)
    (run / "ledger.jsonl").write_text("{}\n", encoding="utf-8")
    import os
    os.utime(run / "ledger.jsonl", (1_000_000, 1_000_000))
    child = run / "children/l001/run/monitor_trajectory.jsonl"
    child.write_text("{}\n", encoding="utf-8")
    os.utime(child, (2_000_000, 2_000_000))
    assert watchdog_module.heartbeat(run) == 2_000_000
    assert watchdog_module.heartbeat(tmp_path / "absent") == 0.0


def _watchdog(module, tmp_path, run_name, **overrides):
    fields = {"run": [run_name], "match": [], "window_s": 600, "sample_s": 60,
              "identity": str(tmp_path / "id"), "state_dir": str(tmp_path / "state"),
              "once": True, "dry_run": False}
    args = SimpleNamespace(**{**fields, **overrides})
    site = {"runs_root": str(tmp_path), "rjob_ssh_cluster_user": "user",
            "rjob_ssh_namespace": "namespace", "rjob_ssh_gateway": "gateway.example",
            "controller_profile": "/dev/null"}
    return module.Watchdog(args, site)


def _one_gpu_run(tmp_path, name="arm-a", heartbeat_age_s=10_000):
    run = tmp_path / name
    _journal(run / "compute_device.jsonl", [
        _spec_record("lease-gpu", 1, "train"),
        _data("job-gpu", "lease-gpu", "train", False),
    ])
    import os
    stamp = time.time() - heartbeat_age_s
    os.utime(run / "compute_device.jsonl", (stamp, stamp))
    return run


def test_a_running_idle_device_with_a_stale_run_is_released(tmp_path, watchdog_module, monkeypatch):
    _one_gpu_run(tmp_path)
    deleted = []
    monkeypatch.setattr(watchdog_module, "job_state",
                        lambda name, profile, **kw: ("Running", f"{name}-rep", "RUNNING"))
    monkeypatch.setattr(watchdog_module, "device_sample",
                        lambda replica, site, identity, **kw: IDLE_H200)
    monkeypatch.setattr(watchdog_module.subprocess, "run",
                        lambda argv, **kw: deleted.append(argv)
                        or SimpleNamespace(returncode=0, stdout="deleted", stderr=""))
    watchdog = _watchdog(watchdog_module, tmp_path, "arm-a", window_s=0)
    watchdog.cycle()
    events = [json.loads(line) for line in
              (tmp_path / "state/watchdog.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == ["wedged", "deleted"]
    assert events[0]["job"] == "job-gpu" and events[0]["utilisation_pct"] == 0
    assert events[0]["power_w"] == IDLE_H200[0]  # recorded for the operator's rule
    assert deleted and deleted[0][-2:] == ["delete", "job-gpu"]


def test_a_busy_device_is_left_alone_however_quiet_the_run_is(tmp_path, watchdog_module,
                                                              monkeypatch):
    _one_gpu_run(tmp_path)
    monkeypatch.setattr(watchdog_module, "job_state",
                        lambda name, profile, **kw: ("Running", f"{name}-rep", "RUNNING"))
    monkeypatch.setattr(watchdog_module, "device_sample",
                        lambda replica, site, identity, **kw: LOADED_H200)
    monkeypatch.setattr(watchdog_module.subprocess, "run",
                        lambda argv, **kw: pytest.fail(f"must not run {argv}"))
    watchdog = _watchdog(watchdog_module, tmp_path, "arm-a", window_s=0)
    watchdog.cycle()
    assert watchdog.quiet_since == {}
    assert not (tmp_path / "state/watchdog.jsonl").exists()


def test_a_run_that_is_still_writing_is_left_alone_however_idle_the_device_is(
        tmp_path, watchdog_module, monkeypatch):
    """The four-hour score step: no ledger write for hours, but the run keeps moving."""
    _one_gpu_run(tmp_path, heartbeat_age_s=5)
    monkeypatch.setattr(watchdog_module, "job_state",
                        lambda name, profile, **kw: ("Running", f"{name}-rep", "RUNNING"))
    monkeypatch.setattr(watchdog_module, "device_sample",
                        lambda replica, site, identity, **kw: IDLE_H200)
    monkeypatch.setattr(watchdog_module.subprocess, "run",
                        lambda argv, **kw: pytest.fail(f"must not run {argv}"))
    watchdog = _watchdog(watchdog_module, tmp_path, "arm-a", window_s=600)
    watchdog.cycle()
    assert watchdog.quiet_since == {}


def test_a_probe_that_cannot_answer_counts_as_no_evidence_of_work(tmp_path, watchdog_module,
                                                                  monkeypatch):
    """The pod that answers keepalives but can no longer run a trivial command."""
    _one_gpu_run(tmp_path)
    monkeypatch.setattr(watchdog_module, "job_state",
                        lambda name, profile, **kw: ("Running", f"{name}-rep", "RUNNING"))
    monkeypatch.setattr(watchdog_module, "device_sample",
                        lambda replica, site, identity, **kw: None)
    watchdog = _watchdog(watchdog_module, tmp_path, "arm-a", window_s=600, dry_run=True)
    watchdog.cycle()
    assert set(watchdog.quiet_since) == {"job-gpu"}
    events = [json.loads(line) for line in
              (tmp_path / "state/watchdog.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "watching" and events[-1]["probe"] == "unanswered"


def test_a_lease_whose_replica_is_not_running_is_not_this_watchdogs_business(
        tmp_path, watchdog_module, monkeypatch):
    _one_gpu_run(tmp_path)
    monkeypatch.setattr(watchdog_module, "job_state",
                        lambda name, profile, **kw: ("Stopped", f"{name}-rep", "STOPPED"))
    monkeypatch.setattr(watchdog_module, "device_sample",
                        lambda replica, site, identity, **kw: pytest.fail("must not probe"))
    monkeypatch.setattr(watchdog_module.subprocess, "run",
                        lambda argv, **kw: pytest.fail(f"must not run {argv}"))
    watchdog = _watchdog(watchdog_module, tmp_path, "arm-a", window_s=0)
    watchdog.cycle()
    assert watchdog.quiet_since == {}


def test_only_matched_runs_are_reachable(tmp_path, watchdog_module):
    _one_gpu_run(tmp_path, name="arm-a")
    _one_gpu_run(tmp_path, name="someone-elses-run")
    watchdog = _watchdog(watchdog_module, tmp_path, "arm-a")
    assert [path.name for path in watchdog.targets()] == ["arm-a"]
    watchdog.args.run = []
    watchdog.args.match = ["arm-*"]
    assert [path.name for path in watchdog.targets()] == ["arm-a"]
