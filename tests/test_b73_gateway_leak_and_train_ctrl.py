"""Regression tests for Batch 73: Gateway scratch leak, ephemeral telemetry pull, and training lifecycle controls."""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import agent_cli, live_pull, trace_retention, weight_sets
from multivac_rsi.compute.backend import BackendError, BackendState
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Requester, Role
from multivac_rsi.host import Host
from multivac_rsi.live_pull import LivePull
from multivac_rsi.runner.live_stream import RECEIPT_NAME, STREAM_DIR_REL, LiveStream
from multivac_rsi.runner.native_checkpoint import (
    STREAM_ARCHIVE_REL as CP_STREAM_ARCHIVE_REL,
    STREAM_RECEIPT_REL as CP_STREAM_RECEIPT_REL,
    checkpoint_snapshot_writer,
)
from multivac_rsi.runner.trace_evidence import (
    AgentEvidenceSpec,
    STREAM_ARCHIVE_REL,
    STREAM_RECEIPT_REL,
)
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
from multivac_rsi.storage import StorageGuard
from multivac_rsi.task_actions import TaskActionError
from multivac_rsi.training import TrainingRecipePolicy
from multivac_rsi.training_action import TrainingAction
from test_configured_training import prepared  # noqa: F401
from test_live_stream import SPEC as LIVE_SPEC, Worker as MinimalLiveWorker, source_harness, write_rows
from test_native_checkpoint import fixture as checkpoint_fixture
from test_native_trace_evidence import exported as export_trace_fixture
from test_weight_set_budget import (
    Journal,
    _adapter,
    _base,
    _broker,
    _guard,
    _lineage,
    _link_into,
    _open_deploy_lease,
    _training_job,
)


def _host(tmp_path: Path, backend=None) -> Host:
    task = TaskSpec(
        task_id="b73-test",
        run_id="b73-run",
        goal="test gateway and training lifecycle",
        domain="test",
        feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=600, gpu_s=10_000, llm_tokens=100_000, lease_count=50, max_concurrent_leases=4),
        roles=dev_open_role_table(train_gpu=0),
        isolation_label="dev-open",
    )
    return Host.create(task, backend or LocalProcessBackend(tmp_path / "units"), tmp_path / "run")


def _copy_out_device_rows(run_dir: Path) -> list[dict]:
    journal_path = run_dir / "compute_device.jsonl"
    if not journal_path.is_file():
        return []
    rows = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [
        row for row in rows
        if ((row.get("record") or {}).get("request") or {}).get("capability_id") == "compute.copy_out"
    ]


def _artifact_dirs(run_dir: Path) -> list[Path]:
    root = run_dir / "artifacts"
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.name.startswith("art-"))


# ---------------------------------------------------------------------------
# 1. ComputeGateway.get() temp cleanup on errors and 0o555 trees
# ---------------------------------------------------------------------------


def test_gateway_get_cleans_scratch_on_backend_error_missing_symlink_and_0555(tmp_path, monkeypatch):
    host = _host(tmp_path)
    try:
        gw = host.gateway
        compute = host.host_compute()
        lid = compute.request(LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, gpu=0))
        compute.wait(lid)
        monkeypatch.setattr(gw, "_tracked_execution_running", lambda _live: True)

        # (a) BackendError leaves 0 scratch/tmp* dirs
        def fail_backend(h, src, dst):
            (Path(dst) / "partial").write_text("x", encoding="utf-8")
            raise BackendError("transient copy_out cut")

        monkeypatch.setattr(gw.backend, "copy_out", fail_backend)
        with pytest.raises(BackendError):
            gw.get(lid, "/missing/file")
        assert list(gw._scratch.iterdir()) == []

        # (b) FileNotFoundError (empty copy_out) leaves 0 scratch/tmp* dirs
        monkeypatch.setattr(gw.backend, "copy_out", lambda h, src, dst: None)
        with pytest.raises(FileNotFoundError):
            gw.get(lid, "/empty/file")
        assert list(gw._scratch.iterdir()) == []

        # (c) Symlink inside 0o555 subdir triggers LeaseRejected and still cleans 0o555 tree without following link
        outside = tmp_path / "outside_0555"
        outside.mkdir()
        secret_file = outside / "keep.txt"
        secret_file.write_text("do-not-touch", encoding="utf-8")
        outside.chmod(0o555)
        try:
            def copy_symlink_in_0555(h, src, dst):
                sub = Path(dst) / "bundle" / "locked"
                sub.mkdir(parents=True)
                (sub / "link").symlink_to(outside)
                sub.chmod(0o555)
                (Path(dst) / "bundle").chmod(0o555)

            monkeypatch.setattr(gw.backend, "copy_out", copy_symlink_in_0555)
            with pytest.raises(LeaseRejected):
                gw.get(lid, "/bundle")
            assert list(gw._scratch.iterdir()) == []
            assert secret_file.read_text(encoding="utf-8") == "do-not-touch"
        finally:
            outside.chmod(0o755)
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 2. ComputeGateway.copy_out_ephemeral()
# ---------------------------------------------------------------------------


def test_gateway_copy_out_ephemeral_zero_bloat_and_safe_cleanup(tmp_path, monkeypatch):
    host = _host(tmp_path)
    try:
        gw = host.gateway
        compute = host.host_compute()
        lid = compute.request(LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, gpu=0))
        compute.wait(lid)
        unit_dir = gw.backend.backend.workdir(gw._live_of(lid).handle)
        (unit_dir / "b73").mkdir(parents=True, exist_ok=True)
        (unit_dir / "b73/note.txt").write_text("hello-b73", encoding="utf-8")

        before_arts = _artifact_dirs(host.run_dir)
        dest = tmp_path / "ephemeral_dest"
        moved = gw.copy_out_ephemeral(lid, "/b73/note.txt", dest)
        assert moved == dest / "note.txt"
        assert moved.read_text(encoding="utf-8") == "hello-b73"
        assert list(gw._scratch.iterdir()) == []
        assert _artifact_dirs(host.run_dir) == before_arts
        assert _copy_out_device_rows(host.run_dir) == []

        # record_device=True DOES write a compute.copy_out row while still minting 0 artifacts
        dest2 = tmp_path / "ephemeral_dest_recorded"
        moved2 = gw.copy_out_ephemeral(lid, "/b73/note.txt", dest2, record_device=True)
        assert moved2.read_text(encoding="utf-8") == "hello-b73"
        assert _artifact_dirs(host.run_dir) == before_arts
        assert len(_copy_out_device_rows(host.run_dir)) >= 1

        # Symlink refusal cleans scratch/tmp* and does not leak into dest
        def copy_link(h, src, dst):
            (Path(dst) / "badlink").symlink_to(tmp_path)

        monkeypatch.setattr(gw.backend.backend, "copy_out", copy_link)
        dest3 = tmp_path / "ephemeral_dest_link"
        with pytest.raises(LeaseRejected):
            gw.copy_out_ephemeral(lid, "/tmp/b73/badlink", dest3)
        assert list(gw._scratch.iterdir()) == []
        assert not (dest3 / "badlink").exists()

        # Symlink dest_dir MUST be refused before mkdir/move
        real_dir = tmp_path / "real_dest_target"
        real_dir.mkdir()
        sym_dest = tmp_path / "symlink_dest"
        sym_dest.symlink_to(real_dir)
        with pytest.raises(LeaseRejected, match="symlink"):
            gw.copy_out_ephemeral(lid, "/b73/note.txt", sym_dest)
        assert list(gw._scratch.iterdir()) == []
        assert not (real_dir / "note.txt").exists()
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 3. LivePull uses copy_out_ephemeral with 0 bloat + falls back to .get()
# ---------------------------------------------------------------------------


def test_live_pull_ephemeral_zero_bloat_and_minimal_mock_fallback(tmp_path):
    host = _host(tmp_path)
    try:
        gw = host.gateway
        compute = host.host_compute()
        lid = compute.request(LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, gpu=0))
        compute.wait(lid)
        unit_dir = gw.backend.backend.workdir(gw._live_of(lid).handle)
        work = unit_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        stream = LiveStream(source_harness(work), session_id="s-live", workdir=work, spec=LIVE_SPEC, engine="pi")
        write_rows(work, [{"n": 1}, {"n": 2}])
        stream.tick()

        before_arts = _artifact_dirs(host.run_dir)
        pull = LivePull(
            compute,
            lid,
            workdir="/work",
            destination=tmp_path / "live_dest",
            engine="pi",
            session_id="s-live",
        )
        assert pull.pull() == 1
        assert _artifact_dirs(host.run_dir) == before_arts
        assert _copy_out_device_rows(host.run_dir) == []
        assert list(gw._scratch.iterdir()) == []

        # Minimal mock that only implements .get()
        work2 = tmp_path / "work2"
        host2 = tmp_path / "host2"
        work2.mkdir()
        host2.mkdir()
        stream2 = LiveStream(source_harness(work2), session_id="s-mock", workdir=work2, spec=LIVE_SPEC, engine="pi")
        write_rows(work2, [{"n": 10}])
        stream2.tick()
        minimal = MinimalLiveWorker(work2, host2)
        pull2 = LivePull(
            minimal,
            "lease-m",
            workdir=str(work2),
            destination=host2 / "native_trace",
            engine="pi",
            session_id="s-mock",
            resolver=lambda ref: ref,
        )
        assert pull2.pull() == 1
        assert minimal.gets == [RECEIPT_NAME, "1.jsonl.gz"]
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 4. trace_retention SHA-256 pre-download dedup & ephemeral pulls
# ---------------------------------------------------------------------------


def test_trace_retention_sha_dedup_and_ephemeral_pulls(tmp_path, monkeypatch):
    # (a) Native trace snapshot dedup + ephemeral calls
    work = tmp_path / "work_trace"
    work.mkdir()
    archive, _ = export_trace_fixture(work)
    receipt = json.loads((work / ".rsi/session_evidence_receipt.json").read_text(encoding="utf-8"))
    shutil.copyfile(archive, work / STREAM_ARCHIVE_REL)
    (work / STREAM_RECEIPT_REL).write_text(json.dumps(receipt), encoding="utf-8")

    calls: list[str] = []

    class EphemeralStub:
        def copy_out_ephemeral(self, lease, remote_path, dest_dir):
            src = Path(remote_path)
            calls.append(src.name)
            if not src.exists():
                raise FileNotFoundError(remote_path)
            dst = Path(dest_dir) / src.name
            shutil.copy2(src, dst)
            return dst

    dest = tmp_path / "trace_dest"
    spec = AgentEvidenceSpec(native_trace="optional", trace_content="sanitized")
    r1 = trace_retention.pull_native_trace_snapshot(
        EphemeralStub(), "lease-1", workdir=str(work), destination=dest, engine="dsh", session_id="one", spec=spec
    )
    assert r1 is not None and calls == ["session_evidence_stream_receipt.json", "session_evidence_stream.tar.gz"]

    # Second pull with identical archive_sha256 MUST skip downloading the tarball
    calls.clear()
    r2 = trace_retention.pull_native_trace_snapshot(
        EphemeralStub(), "lease-1", workdir=str(work), destination=dest, engine="dsh", session_id="one", spec=spec
    )
    assert r2 == r1
    assert calls == ["session_evidence_stream_receipt.json"]

    # Changed archive_sha256 downloads the new archive
    from multivac_rsi.runner.trace_evidence import TraceSource, export_native_trace
    from multivac_rsi.runner.harness import HarnessCapabilities
    sdk2 = SimpleNamespace(
        capabilities=lambda: HarnessCapabilities("dsh", True, native_trace_export=True),
        trace_sources=lambda session: (TraceSource(work, "events.jsonl", "sdk.jsonl", kind="sdk_events"),),
    )
    with (work / "events.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "sdk_event", "session_id": "one", "data": {"type": "turn/end"}}) + "\n")
    (work / STREAM_ARCHIVE_REL).unlink()
    new_receipt = export_native_trace(sdk2, session_id="one", destination=work / STREAM_ARCHIVE_REL, spec=spec)
    (work / STREAM_RECEIPT_REL).write_text(json.dumps(new_receipt), encoding="utf-8")
    assert new_receipt["archive_sha256"] != r1["archive_sha256"]
    calls.clear()
    r3 = trace_retention.pull_native_trace_snapshot(
        EphemeralStub(), "lease-1", workdir=str(work), destination=dest, engine="dsh", session_id="one", spec=spec
    )
    assert r3 is not None and r3["archive_sha256"] == new_receipt["archive_sha256"]
    assert calls == ["session_evidence_stream_receipt.json", "session_evidence_stream.tar.gz"]

    # (b) Checkpoint snapshot dedup + PolicyGateway zero bloat
    host = _host(tmp_path / "cp_host")
    try:
        gw = host.gateway
        compute = host.host_compute()
        lid = compute.request(LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, gpu=0))
        compute.wait(lid)
        unit_dir = gw.backend.backend.workdir(gw._live_of(lid).handle)
        cp_work = unit_dir / "work"
        cp_work.mkdir(parents=True, exist_ok=True)
        harness, _ = checkpoint_fixture(cp_work, monkeypatch)
        cp_spec = AgentEvidenceSpec(native_trace="disabled", native_checkpoint="required", max_bytes=65536, stream_interval_s=1)
        now = [100.0]
        write_cp = checkpoint_snapshot_writer(harness, session_id="one", workdir=cp_work, spec=cp_spec, clock=lambda: now[0])
        assert write_cp(1) is True

        before_arts = _artifact_dirs(host.run_dir)
        cp_dest = tmp_path / "cp_dest"
        cp_r1 = trace_retention.pull_native_checkpoint_snapshot(
            compute, lid, workdir="/work", destination=cp_dest, engine="dsh", session_id="one", spec=cp_spec
        )
        assert cp_r1 is not None and cp_r1["is_prefix_of_session"] is True
        assert _artifact_dirs(host.run_dir) == before_arts
        assert _copy_out_device_rows(host.run_dir) == []

        # Second checkpoint pull with identical SHA skips downloading CP_ARCHIVE
        orig_ephemeral = gw.copy_out_ephemeral
        gw_calls: list[str] = []

        def tracked_ephemeral(lid_arg, src_arg, dest_arg, requester=Requester.HOST, *, record_device=False):
            gw_calls.append(Path(src_arg).name)
            return orig_ephemeral(lid_arg, src_arg, dest_arg, requester=requester, record_device=record_device)

        monkeypatch.setattr(gw, "copy_out_ephemeral", tracked_ephemeral)
        cp_r2 = trace_retention.pull_native_checkpoint_snapshot(
            compute, lid, workdir="/work", destination=cp_dest, engine="dsh", session_id="one", spec=cp_spec
        )
        assert cp_r2 == cp_r1
        assert gw_calls == [Path(CP_STREAM_RECEIPT_REL).name]
        assert Path(CP_STREAM_ARCHIVE_REL).name not in gw_calls
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 5. train.cancel (queued, provisioning, executing/terminal refusal, CLI)
# ---------------------------------------------------------------------------


def _make_training_action(host, adapter, refs, *, max_parallel=1):
    data = host.workspace / "data"
    data.mkdir(exist_ok=True)
    if not (data / "round1").exists():
        shutil.copytree(host.artifacts.resolve(refs["data"]), data / "round1")
    policy = TrainingRecipePolicy(
        {"stage": "sft", "dataset": "train", "finetuning_type": "full", "learning_rate": 1e-5},
        ("/learning_rate",),
    )
    action = TrainingAction(
        adapter=adapter,
        service=host.agent_context().train,
        artifacts=host.artifacts,
        model=refs["model"],
        policy=policy,
        workroot=host.workspace,
        run_dir=host.run_dir / "control/training",
        journal=host.trajectory_journal(),
        fixed_inputs={"fixture": refs["fixture"]},
        max_parallel=max_parallel,
        startup_authority={"run": host.authority.fingerprint, "fixture": "b73-train"},
    )
    host.bind_training_action(action)
    (host.workspace / "req.json").write_text(
        json.dumps({"data_path": "data/round1", "changes": {"/learning_rate": 2e-5}}),
        encoding="utf-8",
    )
    return action


def test_train_cancel_queued_provisioning_executing_terminal_and_cli(prepared, tmp_path, monkeypatch):
    host, adapter, refs, _ = prepared
    action = _make_training_action(host, adapter, refs, max_parallel=1)

    # (a) Completed job cannot be cancelled
    action.submit({"path": "req.json", "request_id": "done-job"})
    assert action.call("wait", {"job_id": "done-job", "timeout_s": 60})["state"] == "completed"
    with pytest.raises(TaskActionError, match="completed"):
        action.call("cancel", {"job_id": "done-job"})

    # (b) Provisioning job blocked in wait(READY) can be cancelled with 0 lease leaks;
    #     queued job behind it can also be cancelled cleanly
    entered_wait = threading.Event()
    orig_status = host.backend.status

    def pending_backend_status(handle):
        entered_wait.set()
        return BackendState.PENDING

    monkeypatch.setattr(host.backend, "status", pending_backend_status)

    action.submit({"path": "req.json", "request_id": "prov-job"})
    assert entered_wait.wait(10)

    # Queue another job behind prov-job
    (host.workspace / "req2.json").write_text(
        json.dumps({"data_path": "data/round1", "changes": {"/learning_rate": 3e-5}}),
        encoding="utf-8",
    )
    action.submit({"path": "req2.json", "request_id": "queued-job"})
    assert action.call("status", {"job_id": "queued-job"})["state"] == "queued"

    # Cancel queued job first
    q_res = action.call("cancel", {"job_id": "queued-job"})
    assert q_res["cancelled"] is True
    assert q_res["state"] == "failed"
    assert q_res["failure"]["cancelled"] is True

    # Already-failed job cannot be cancelled again
    with pytest.raises(TaskActionError, match="terminal"):
        action.call("cancel", {"job_id": "queued-job"})

    # Cancel provisioning job -> releases its lease with 0 leaks
    p_res = action.call("cancel", {"job_id": "prov-job"})
    assert p_res["cancelled"] is True
    assert p_res["state"] == "failed"
    assert p_res["failure"]["cancelled"] is True
    assert host.gateway.active_leases() == []

    # (c) Executing job refuses cancel (phase flips to executing in _CancellableCompute)
    monkeypatch.setattr(host.backend, "status", orig_status)

    exec_entered = threading.Event()
    exec_release = threading.Event()
    orig_backend_exec = host.backend.exec

    def blocking_backend_exec(h, argv, env, timeout_s, **kwargs):
        exec_entered.set()
        assert exec_release.wait(10)
        return orig_backend_exec(h, argv, env, timeout_s, **kwargs)

    monkeypatch.setattr(host.backend, "exec", blocking_backend_exec)
    (host.workspace / "req3.json").write_text(
        json.dumps({"data_path": "data/round1", "changes": {"/learning_rate": 4e-5}}),
        encoding="utf-8",
    )
    action.submit({"path": "req3.json", "request_id": "exec-job"})
    assert exec_entered.wait(10)
    with pytest.raises(TaskActionError, match="already executing"):
        action.call("cancel", {"job_id": "exec-job"})
    exec_release.set()
    assert action.call("wait", {"job_id": "exec-job", "timeout_s": 60})["state"] == "completed"

    # (c2) Refused cancel on an executing job does NOT poison cancel_requested
    assert not action._jobs["exec-job"].get("cancel_requested")
    assert action.call("status", {"job_id": "exec-job"})["state"] == "completed"

    # (c3) Cancelling mid-request_ready() wait interrupts provisioning and releases lease with 0 leaks
    rr_entered = threading.Event()

    def pending_for_rr(handle):
        rr_entered.set()
        return BackendState.PENDING

    monkeypatch.setattr(host.backend, "status", pending_for_rr)
    def rr_train(self_adapter, plan, *, service, artifacts, parent=None):
        lid = service._compute.request_ready(plan.lease, timeout_s=60)
        try:
            service._compute.exec(lid, ["true"], timeout_s=10)
        finally:
            service._compute.release(lid)
        raise AssertionError("request_ready should have been interrupted")

    monkeypatch.setattr(type(action.adapter), "train", rr_train)
    (host.workspace / "req4.json").write_text(
        json.dumps({"data_path": "data/round1", "changes": {"/learning_rate": 5e-5}}),
        encoding="utf-8",
    )
    action.submit({"path": "req4.json", "request_id": "rr-prov-job"})
    assert rr_entered.wait(10)
    rr_res = action.call("cancel", {"job_id": "rr-prov-job"})
    assert rr_res["cancelled"] is True
    assert rr_res["state"] == "failed"
    assert rr_res["failure"]["cancelled"] is True
    assert host.gateway.active_leases() == []
    monkeypatch.undo()
    monkeypatch.setattr(host.backend, "status", orig_status)

    # (d) CLI routing for train cancel
    sent = []
    monkeypatch.setattr(agent_cli, "_call", lambda op, payload, timeout_s=30: sent.append((op, payload)) or {"ok": True})
    assert agent_cli.main(["train", "cancel", "job-xyz"]) == 0
    assert sent == [("train.cancel", {"job_id": "job-xyz"})]


# ---------------------------------------------------------------------------
# 6. train.abandon (frees slot, refuses protected sets, CLI routing)
# ---------------------------------------------------------------------------


def test_train_abandon_frees_slot_refuses_protected_and_cli(prepared, tmp_path, monkeypatch):
    host, adapter, refs, _ = prepared
    action = _make_training_action(host, adapter, refs, max_parallel=1)

    # Run job-1 to completion; adopt base weight dir inside run_dir so census sees base + job-1
    action.submit({"path": "req.json", "request_id": "job-1"})
    assert action.call("wait", {"job_id": "job-1", "timeout_s": 60})["state"] == "completed"
    cand1 = action.candidate_for_job("job-1").artifacts[0]
    cand1_dir = host.artifacts.resolve(cand1)
    assert (cand1_dir / "model.safetensors").is_file()

    # prepared already holds base model.safetensors (set #1) + job-1 output (set #2) -> count == 2
    assert weight_sets.census(host.run_dir).count == 2

    guard = StorageGuard(host.run_dir, {"min_free_bytes": 0, "warn_free_bytes": None, "max_run_bytes": None},
                         journal=host.trajectory_journal(), weight_sets=2)
    # Ceiling is 2, count is 2 (base + job-1) -> train.submit would be refused!
    with pytest.raises(TaskActionError, match="weight retention budget reached"):
        guard.check("train.submit")

    # Snapshot state.json bytes before abandon; abandon must leave sealed state.json bit-for-bit untouched
    state_path = action.root / "job-1/state.json"
    state_before = state_path.read_bytes()

    # Also create a hard-linked broker alias heval/candidate_artifacts/art-bbbbbbbbbbbb/output
    broker_alias = host.run_dir / "heval/candidate_artifacts/art-bbbbbbbbbbbb/output"
    _link_into(cand1_dir, broker_alias)

    # Abandon job-1 -> frees slot, logs eviction (both art IDs), writes abandoned.json, leaves state.json untouched
    ab = action.call("abandon", {"job_id": "job-1"})
    assert ab["abandoned"] is True
    assert ab["weight_sets_remaining"] == 1
    assert not cand1_dir.exists()
    assert not broker_alias.exists()
    assert state_path.read_bytes() == state_before
    abandoned_json = json.loads((action.root / "job-1/abandoned.json").read_text(encoding="utf-8"))
    assert abandoned_json["abandoned"] is True and isinstance(abandoned_json["abandoned_at"], float)
    assert {cand1.id, "art-bbbbbbbbbbbb"} <= set(abandoned_json["artifacts"])
    evictions = [json.loads(line) for line in (host.run_dir / "control/weight_evictions.jsonl").read_text(encoding="utf-8").splitlines()]
    ev_row = next(row for row in evictions if row.get("job_id") == "job-1")
    assert {cand1.id, "art-bbbbbbbbbbbb"} <= set(ev_row["artifacts"])

    # Abandoning again refuses cleanly
    with pytest.raises(TaskActionError, match="already abandoned"):
        action.call("abandon", {"job_id": "job-1"})

    # Symlinked abandoned.json / abandoned.tmp must be refused
    (action.root / "job-1/abandoned.json").unlink()
    (action.root / "job-1/abandoned.json").symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(TaskActionError, match="symbolic link"):
        action.call("abandon", {"job_id": "job-1"})
    (action.root / "job-1/abandoned.json").unlink()
    (action.root / "job-1/abandoned.json").write_text(json.dumps(abandoned_json) + "\n", encoding="utf-8")

    # Now train.submit passes StorageGuard!
    guard.check("train.submit")

    # Refusal checks for every protected status on job-2
    (host.workspace / "req2.json").write_text(
        json.dumps({"data_path": "data/round1", "changes": {"/learning_rate": 3e-5}}),
        encoding="utf-8",
    )
    action.submit({"path": "req2.json", "request_id": "job-2"})
    assert action.call("wait", {"job_id": "job-2", "timeout_s": 60})["state"] == "completed"
    cand2 = action.candidate_for_job("job-2").artifacts[0]
    cand2_dir = host.artifacts.resolve(cand2)
    assert (cand2_dir / "model.safetensors").is_file()

    # Link cand2 to eval-2 in training_handoffs so broker records apply
    handoff_dir = host.run_dir / "control/training_handoffs/eval-2"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    (handoff_dir / "manifest.json").write_text(
        json.dumps({"manifest": {"inputs": {"candidate": {"id": cand2.id}}}}),
        encoding="utf-8",
    )

    # (1) unsettled_evaluation -> refused
    _broker(host.run_dir, candidate_evaluations={"eval-2": {"candidate_sha256": cand2.sha256}})
    with pytest.raises(TaskActionError, match="unsettled_evaluation"):
        action.call("abandon", {"job_id": "job-2"})

    # (2) best -> refused
    _broker(host.run_dir, scores={"eval-2": 0.9})
    with pytest.raises(TaskActionError, match="best"):
        action.call("abandon", {"job_id": "job-2"})

    # (3) selected -> refused
    _broker(host.run_dir, selected_attempt_id="eval-2", scores={"eval-2": 0.1, "eval-other": 0.9})
    with pytest.raises(TaskActionError, match="selected"):
        action.call("abandon", {"job_id": "job-2"})

    # (4) designated (target_attempt_id) -> refused
    _broker(host.run_dir, target_attempt_id="eval-2", scores={"eval-2": 0.1, "eval-other": 0.9})
    with pytest.raises(TaskActionError, match="selected"):
        action.call("abandon", {"job_id": "job-2"})

    # (5) reference -> refused
    _broker(host.run_dir, references={"ref-1": {"attempt_id": "eval-2"}})
    with pytest.raises(TaskActionError, match="reference"):
        action.call("abandon", {"job_id": "job-2"})

    # (6) loaded_by_lease -> refused
    _broker(host.run_dir, scores={"eval-2": 0.1, "eval-other": 0.9},
            candidate_evaluations={"eval-2": {"candidate_sha256": cand2.sha256}})
    _lineage(host.run_dir, adapter_sha=cand2.sha256)
    _open_deploy_lease(host.run_dir)
    with pytest.raises(TaskActionError, match="loaded_by_lease"):
        action.call("abandon", {"job_id": "job-2"})

    # CLI routing for train abandon
    sent = []
    monkeypatch.setattr(agent_cli, "_call", lambda op, payload, timeout_s=30: sent.append((op, payload)) or {"ok": True})
    assert agent_cli.main(["train", "abandon", "job-2"]) == 0
    assert sent == [("train.abandon", {"job_id": "job-2"})]

    # TrainingAction(..., restore_terminal=True) succeeds cleanly after abandon and preserves abandoned state
    shutil.rmtree(handoff_dir)
    host.close()
    resumed_host = Host.create(host.task, host.backend, host.run_dir, resume=True)
    try:
        restored_action = TrainingAction(
            adapter=adapter,
            service=resumed_host.agent_context().train,
            artifacts=resumed_host.artifacts,
            model=refs["model"],
            policy=action.policy,
            workroot=resumed_host.workspace,
            run_dir=resumed_host.run_dir / "control/training",
            journal=resumed_host.trajectory_journal(),
            fixed_inputs={"fixture": refs["fixture"]},
            restore_terminal=True,
            ledger=resumed_host.ledger,
            startup_authority={"run": host.authority.fingerprint, "fixture": "b73-train"},
        )
        assert restored_action.call("status", {"job_id": "job-1"})["abandoned"] is True
        with pytest.raises(TaskActionError, match="already abandoned"):
            restored_action.call("abandon", {"job_id": "job-1"})
        restored_action.close()
    finally:
        resumed_host.close()


# ---------------------------------------------------------------------------
# 7. weight_sets.census() osw05acc-20261201b deadlock fix
# ---------------------------------------------------------------------------


def test_weight_sets_clears_terminal_infra_failures_and_preserves_active_and_pinned(tmp_path):
    run = tmp_path / "run"
    # 1. Base model (base_snapshot + training_input)
    _base(run / "artifacts/art-0000000000ba/models--Qwen--Base")
    # 2. Best candidate from round-5 (eval-5)
    _adapter(run / "artifacts/art-000000000005/output")
    _link_into(run / "artifacts/art-000000000005/output", run / "heval/frozen_candidates/eval-5/output")
    # 3. Round-6 candidate with terminal non-retryable infra failure in eval-6
    _adapter(run / "artifacts/art-000000000006/output")
    _link_into(run / "artifacts/art-000000000006/output", run / "heval/frozen_candidates/eval-6/output")

    _training_job(run, "round-5", state="completed", inputs=("art-0000000000ba",), outputs=("art-000000000005",))
    _training_job(run, "round-6", state="completed", inputs=("art-0000000000ba",), outputs=("art-000000000006",))

    # Write failed backend_state.json for eval-6
    eval6_dir = run / "heval/eval-6"
    eval6_dir.mkdir(parents=True)
    (eval6_dir / "backend_state.json").write_text(
        json.dumps({
            "state": "failed",
            "ended_at": 1733200000.0,
            "failure": {"kind": "infrastructure", "retryable": False, "message": "placement timeout"},
        }),
        encoding="utf-8",
    )
    _broker(
        run,
        scores={"eval-5": 0.72},
        target_attempt_id="eval-5",
        candidate_evaluations={
            "eval-6": {
                "candidate_sha256": "a" * 64,
                "handle": {"id": "eval-6", "backend": "eval-backend", "run_dir": str(eval6_dir)},
            }
        },
    )

    census = weight_sets.census(run)
    assert census.count == 3
    by_art = {weight_sets._artifact_ids(s.paths): s for s in census.sets}
    assert "base_snapshot" in by_art[("art-0000000000ba",)].protected
    assert "best" in by_art[("art-000000000005",)].protected
    assert "selected" in by_art[("art-000000000005",)].protected
    round6 = by_art[("art-000000000006",)]
    assert round6.protected == ()
    assert [s.paths[0] for s in census.evictable] == list(round6.paths[:1])

    # StorageGuard at max_concurrent_weight_sets=3 automatically evicts round-6 and admits train.submit!
    journal = Journal()
    _guard(run, journal, limit=3).check("train.submit")
    assert weight_sets.census(run).count == 2
    assert any(r["event"] == "weight_set_evicted" for r in journal.rows)

    # Actively running (non-terminal) candidate_evaluations entry MUST still keep unsettled_evaluation
    _adapter(run / "artifacts/art-000000000007/output")
    _link_into(run / "artifacts/art-000000000007/output", run / "heval/frozen_candidates/eval-7/output")
    _training_job(run, "round-7", state="completed", inputs=("art-0000000000ba",), outputs=("art-000000000007",))
    eval7_dir = run / "heval/eval-7"
    eval7_dir.mkdir(parents=True)
    (eval7_dir / "backend_state.json").write_text(json.dumps({"state": "running", "ended_at": None}), encoding="utf-8")
    _broker(
        run,
        scores={"eval-5": 0.72},
        target_attempt_id="eval-5",
        candidate_evaluations={
            "eval-7": {"handle": {"id": "eval-7", "backend": "eval-backend", "run_dir": str(eval7_dir)}}
        },
    )
    c_active = weight_sets.census(run)
    round7 = next(s for s in c_active.sets if "art-000000000007" in weight_sets._artifact_ids(s.paths))
    assert "unsettled_evaluation" in round7.protected
    assert round7 not in c_active.evictable

    # Out-of-tree handle.run_dir outside heval/ MUST be ignored by _read_backend_state
    outside_eval = tmp_path / "outside_eval"
    outside_eval.mkdir()
    (outside_eval / "backend_state.json").write_text(
        json.dumps({"state": "failed", "ended_at": 1733200000.0, "failure": {"kind": "infrastructure", "retryable": False}}),
        encoding="utf-8",
    )
    _broker(
        run,
        scores={"eval-5": 0.72},
        target_attempt_id="eval-5",
        candidate_evaluations={
            "eval-7": {"handle": {"id": "eval-7", "backend": "eval-backend", "run_dir": str(outside_eval)}}
        },
    )
    c_outside = weight_sets.census(run)
    round7_out = next(s for s in c_outside.sets if "art-000000000007" in weight_sets._artifact_ids(s.paths))
    assert "unsettled_evaluation" in round7_out.protected

    # Abandoned output hard-linked with a heval/candidate_artifacts/art-* alias is still treated as abandoned
    _adapter(run / "artifacts/art-000000000008/output")
    _link_into(run / "artifacts/art-000000000008/output", run / "heval/candidate_artifacts/art-0000000000c8/output")
    _training_job(run, "round-8", state="completed", inputs=("art-0000000000ba",), outputs=("art-000000000008",))
    (run / "control/training/round-8/abandoned.json").write_text(
        json.dumps({"abandoned": True, "abandoned_at": 1733200001.0}), encoding="utf-8"
    )
    c_abandoned = weight_sets.census(run)
    round8 = next(s for s in c_abandoned.sets if "art-000000000008" in weight_sets._artifact_ids(s.paths))
    assert round8.protected == ()
    assert round8 in c_abandoned.evictable
