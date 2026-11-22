"""Authority persistence and the real gateway's control-file access boundary."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess

import pytest

from conftest import make_task
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Role
from multivac_rsi.host import Host
from multivac_rsi.budget import LedgerKind
from multivac_rsi.run_intent import from_mapping


def _intent(task):
    return from_mapping({
        "run_id": task.run_id, "task_id": task.task_id,
        "ownership": "agent_owned", "candidate_kind": "code",
        "evaluation": {"adapter": "external", "suite": "public", "evaluator_runtime": {"dataset_path": "/private/items"}},
        "stop": {"mode": "attempts", "min_attempts": 1, "max_attempts": 5},
    })


def test_host_persists_full_authority_outside_workspace(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        path = host.run_dir / "control" / "authority.json"
        assert path.is_file()
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["configuration"]["task_spec"]["budget"]["wall_s"] == 600
        assert document["sha256"] == host.authority.fingerprint
        assert not (host.workspace / "authority.json").exists()
    finally:
        host.close()


@pytest.mark.parametrize("change", ["budget", "role", "goal", "evaluation"])
def test_resume_rejects_changed_authority_without_overwriting_state(tmp_path, change):
    task = make_task(strict=False, train_gpu=0, extra={"evaluation_rule": {"split": "heldout"}})
    run = tmp_path / "run"
    backend = LocalProcessBackend(tmp_path / "units")
    first = Host.create(task, backend, run)
    first.close()
    original = (run / "task_spec.json").read_bytes()
    if change == "budget":
        changed = dataclasses.replace(task, budget=dataclasses.replace(task.budget, wall_s=9999))
    elif change == "role":
        roles = dict(task.roles)
        roles[Role.TRAIN] = dataclasses.replace(roles[Role.TRAIN], max_gpu=1)
        changed = dataclasses.replace(task, roles=roles)
    elif change == "goal":
        changed = dataclasses.replace(task, goal="different research")
    else:
        changed = dataclasses.replace(task, extra={"evaluation_rule": {"split": "train"}})
    with pytest.raises(ValueError, match="authority"):
        Host.create(changed, backend, run, resume=True)
    assert (run / "task_spec.json").read_bytes() == original


def test_identical_authority_can_resume_and_exports_are_detached(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    backend = LocalProcessBackend(tmp_path / "units")
    first = Host.create(task, backend, tmp_path / "run")
    try:
        fingerprint = first.authority.fingerprint
        exported = first.authority.to_dict()
        exported["task_spec"]["budget"]["wall_s"] = 9999
        assert first.authority.to_dict()["task_spec"]["budget"]["wall_s"] == 600
    finally:
        first.close()
    second = Host.create(task, backend, tmp_path / "run", resume=True)
    try:
        assert second.authority.fingerprint == fingerprint
        assert second.resumed
    finally:
        second.close()


def test_host_binds_full_intent_and_resume_cannot_replace_evaluator(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    backend = LocalProcessBackend(tmp_path / "units")
    intent = _intent(task)
    first = Host.create(task, backend, tmp_path / "run", run_intent=intent)
    try:
        frozen = first.authority.to_dict()["run_intent"]
        assert frozen["evaluation"]["evaluator_runtime"]["dataset_path"] == "/private/items"
        projected = first.agent_context().task.extra["run_intent"]
        assert "evaluator_runtime" not in projected["evaluation"]
        assert projected["iteration_stop"]["max_attempts"] == 5
    finally:
        first.close()
    modified = intent.to_dict()
    modified["evaluation"]["evaluator_runtime"]["dataset_path"] = "/different/private"
    with pytest.raises(ValueError, match="authority"):
        Host.create(task, backend, tmp_path / "run", run_intent=from_mapping(modified), resume=True)


def test_resume_requires_existing_authority(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    run = tmp_path / "legacy-run"
    run.mkdir()
    task.save(run / "task_spec.json")
    with pytest.raises(ValueError, match="authority"):
        Host.create(task, LocalProcessBackend(tmp_path / "units"), run, resume=True)
    assert not (run / "control" / "authority.json").exists()


def test_resume_rejects_missing_budget_ledger_instead_of_resetting_it(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    backend = LocalProcessBackend(tmp_path / "units")
    host = Host.create(task, backend, tmp_path / "run")
    host.close()
    ledger = tmp_path / "run" / "ledger.jsonl"
    ledger.unlink()
    with pytest.raises(ValueError, match="ledger"):
        Host.create(task, backend, tmp_path / "run", resume=True)
    assert not ledger.exists()


def test_authority_fingerprint_is_linked_to_control_ledger(tmp_path):
    host = Host.create(make_task(strict=False, train_gpu=0), LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        events = [event for event in host.ledger.of_kind(LedgerKind.NOTE) if event.ref == "run.authority"]
        assert len(events) == 1
        assert events[0].data == {"sha256": host.authority.fingerprint, "run_id": "r-1", "task_id": "t-test", "resumed": False}
    finally:
        host.close()


def test_new_host_must_not_reset_existing_run(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    backend = LocalProcessBackend(tmp_path / "units")
    first = Host.create(task, backend, tmp_path / "run")
    first.close()
    with pytest.raises(ValueError, match="authority"):
        Host.create(task, backend, tmp_path / "run")


@pytest.mark.parametrize("damage", ["corrupt", "digest", "missing"])
def test_resume_rejects_damaged_authority(tmp_path, damage):
    task = make_task(strict=False, train_gpu=0)
    backend = LocalProcessBackend(tmp_path / "units")
    first = Host.create(task, backend, tmp_path / "run")
    first.close()
    path = tmp_path / "run" / "control" / "authority.json"
    assert path.is_file()
    if damage == "corrupt":
        path.write_text("not json", encoding="utf-8")
    elif damage == "digest":
        data = json.loads(path.read_text(encoding="utf-8"))
        data["configuration"]["task_spec"]["goal"] = "tampered"
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path.unlink()
    with pytest.raises(ValueError, match="authority"):
        Host.create(task, backend, tmp_path / "run", resume=True)


@pytest.mark.parametrize("relative", ["task_spec.json", "ledger.jsonl", "control/authority.json"])
def test_agent_transfer_cannot_read_or_overwrite_control_files(tmp_path, relative):
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        agent = host.agent_context().compute
        lease = agent.request(LeaseSpec(role=Role.TRAIN, image="local", timeout_s=30))
        path = host.run_dir / relative
        with pytest.raises(LeaseRejected) as denied:
            agent.put(lease, path, "/job/stolen")
        assert denied.value.code == "authz"
        with pytest.raises(LeaseRejected):
            agent.sandbox_host_path(path, op="get-out")
        # Host fixed-protocol execution retains its own access.
        assert host.host_compute().sandbox_host_path(path) == path.resolve()
    finally:
        host.close()


def test_wider_root_does_not_make_control_files_or_their_parent_readable(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        host.gateway.add_path_sandbox_root(tmp_path)
        agent = host.agent_context().compute
        for path in (tmp_path, host.run_dir, host.run_dir / "control"):
            with pytest.raises(LeaseRejected):
                agent.sandbox_host_path(path, op="put")
        public = host.workspace / "solver.py"
        public.write_text("print(42)", encoding="utf-8")
        lease = agent.request(LeaseSpec(role=Role.TRAIN, image="local", timeout_s=30))
        agent.put(lease, public, "/job/solver.py")
        result = agent.exec(lease, ["python", "job/solver.py"], timeout_s=10)
        assert result.exit_code == 0
        assert result.stdout.strip() == "42"
    finally:
        host.close()


def test_directory_transfer_rejects_links_to_outside_workspace(tmp_path):
    task = make_task(strict=False, train_gpu=0)
    host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
    try:
        outside = tmp_path / "private"
        outside.mkdir()
        (outside / "sealed.txt").write_text("private evidence", encoding="utf-8")
        public = host.workspace / "public"
        public.mkdir()
        link = public / "escape"
        if os.name == "nt":
            # Directory junctions do not require Windows symlink privileges.
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True, capture_output=True)
        else:
            link.symlink_to(outside, target_is_directory=True)
        agent = host.agent_context().compute
        lease = agent.request(LeaseSpec(role=Role.TRAIN, image="local", timeout_s=30))
        with pytest.raises(LeaseRejected) as denied:
            agent.put(lease, public, "/job/public")
        assert denied.value.code == "authz"
    finally:
        host.close()


def test_downloaded_links_are_rejected_before_host_artifact_materialization(tmp_path, monkeypatch):
    backend = LocalProcessBackend(tmp_path / "units")
    host = Host.create(make_task(strict=False, train_gpu=0), backend, tmp_path / "run")
    try:
        def copy_out(handle, source, destination):
            link = __import__("pathlib").Path(destination) / "evil"
            target = host.run_dir / "control"
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
            else:
                link.symlink_to(target, target_is_directory=True)
        monkeypatch.setattr(backend, "copy_out", copy_out)
        agent = host.agent_context().compute
        lease = agent.request(LeaseSpec(role=Role.TRAIN, image="local", timeout_s=30))
        with pytest.raises(LeaseRejected):
            agent.get(lease, "/job/evil")
        assert list(host.artifacts.root.iterdir()) == []
    finally:
        host.close()
