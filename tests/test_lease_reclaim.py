"""multivac-rsi-reclaim-leases: what a killed controller left held, listed, and released where possible.

Audit 2026-11-23 (2.18): a controller killed hard never runs its release path,
and nothing read the held-lease records it left (``reclaim_open_leases`` had
no caller). The command lists them by default, releases only with
``--release``, only the records of that run, never while the run's controller
owns it, and reports a release only where the backend confirms one.
"""
import json

import pytest

import multivac_rsi.run_takeover as run_takeover
from multivac_rsi.compute.held_leases import HeldLeases, held_dir
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.lease_reclaim import held_report, main, release
from fakes import FakeGpuBackend
from test_controller_takeover import ColdStartBackend, _gpu_host


def _killed(tmp_path, backend):
    """A run whose controller held one ready lease and died: no close, no release."""
    host = _gpu_host(tmp_path, backend)
    compute = host.agent_context().compute
    lease = compute.request(LeaseSpec(role=Role.TRAIN, image="x", timeout_s=600, gpu=1))
    assert compute.wait(lease, timeout_s=5) == LeaseState.READY
    return host.run_dir, str(lease), str(host.gateway._live[lease].handle)


def test_the_default_only_lists(tmp_path, capsys):
    run_dir, lease, handle = _killed(tmp_path, FakeGpuBackend())
    assert main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert lease in out and "handle=" + handle in out and "-> listed" in out and "gpu=1" in out
    assert lease in [entry["lease_id"] for entry in HeldLeases(held_dir(run_dir)).entries()]
    report = held_report(run_dir)
    assert report["leases"][0]["this_run"] is True and report["owned"] is False


def test_release_releases_what_the_backend_confirms_and_only_once(tmp_path):
    run_dir, lease, _ = _killed(tmp_path, ColdStartBackend())
    successor = ColdStartBackend()
    result = release(run_dir, successor)
    assert result["released"] == [lease] and result["not_released"] == []
    assert not HeldLeases(held_dir(run_dir)).entries()
    assert release(run_dir, successor)["released"] == []


def test_a_backend_that_cannot_stop_a_foreign_unit_releases_nothing_and_says_so(tmp_path):
    run_dir, lease, handle = _killed(tmp_path, FakeGpuBackend())
    result = release(run_dir, FakeGpuBackend())
    assert result["released"] == []
    (item,) = result["not_released"]
    assert item["lease_id"] == lease and item["reason"] == "backend_cannot_reclaim_foreign_units"
    assert item["handle"] == handle
    assert HeldLeases(held_dir(run_dir)).entries(), "a lease nobody stopped stays on the books"


def test_a_record_of_another_run_is_never_touched(tmp_path):
    run_dir, lease, _ = _killed(tmp_path, ColdStartBackend())
    HeldLeases(held_dir(run_dir)).record({"lease_id": "foreign", "handle": "fake-foreign", "run_id": "another-run",
                                          "backend": "fake-gpu"})
    destroyed = []
    successor = ColdStartBackend()
    original = successor.destroy
    successor.destroy = lambda handle: destroyed.append(handle) or original(handle)
    result = release(run_dir, successor)
    assert result["released"] == [lease]
    assert {"lease_id": "foreign", "reason": "belongs_to_another_run", "run_id": "another-run",
            "handle": "fake-foreign"} in result["not_released"]
    assert "fake-foreign" not in destroyed
    assert [entry["lease_id"] for entry in HeldLeases(held_dir(run_dir)).entries()] == ["foreign"]


def test_nothing_is_released_while_the_runs_controller_owns_it(tmp_path, monkeypatch):
    run_dir, lease, _ = _killed(tmp_path, ColdStartBackend())
    monkeypatch.setattr(run_takeover, "owner_verdict", lambda run_dir, **kw: {"owned": True, "reason": "alive"})
    result = release(run_dir, ColdStartBackend())
    assert result["released"] == [] and "still owns" in result["not_released"][0]["reason"]
    assert HeldLeases(held_dir(run_dir)).entries()


def test_the_command_builds_the_runs_backend_and_exits_nonzero_for_what_it_could_not_release(tmp_path, capsys):
    run_dir, lease, _ = _killed(tmp_path, FakeGpuBackend())
    (run_dir / "control").mkdir(exist_ok=True)
    (run_dir / "control" / "run_config.json").write_text(json.dumps(
        {"compute": {"backend": "local", "options": {"root": str(tmp_path / "units")}}}))
    assert main([str(run_dir), "--release"]) == 1
    out = capsys.readouterr().out
    assert lease in out and "NOT released: backend_cannot_reclaim_foreign_units" in out


def test_a_run_whose_backend_cannot_be_built_releases_nothing(tmp_path, capsys):
    run_dir, lease, _ = _killed(tmp_path, FakeGpuBackend())
    assert main([str(run_dir), "--release", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    (item,) = result["not_released"]
    assert item["lease_id"] == lease and "could not be built" in item["reason"]
    assert HeldLeases(held_dir(run_dir)).entries()


def test_an_empty_run_directory_has_nothing_to_do(tmp_path, capsys):
    assert main([str(tmp_path), "--release"]) == 0
    assert "0 held lease(s)" in capsys.readouterr().out
