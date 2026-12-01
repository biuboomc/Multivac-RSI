"""Fail-closed stop and close guards for queued TrainingAction jobs."""
import json
import shutil
import threading

import pytest

from multivac_rsi import controller_stop
from multivac_rsi.host import Host
from multivac_rsi.task_actions import TaskActionError
from multivac_rsi.training import TrainingRecipePolicy
from multivac_rsi.training_action import TrainingAction
from test_configured_training import prepared


@pytest.fixture(autouse=True)
def _clear_controller_stop():
    controller_stop._STOP.clear()
    try:
        yield
    finally:
        controller_stop._STOP.clear()


def _make_training_env(prepared, *, max_parallel=1):
    host, adapter, refs, _ = prepared
    data = host.workspace / "data"
    data.mkdir(exist_ok=True)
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
        startup_authority={"run": host.authority.fingerprint, "fixture": "training-protocol"},
    )
    host.bind_training_action(action)

    def write_request(name="request.json", lr=2e-5):
        body = {"data_path": "data/round1", "changes": {"/learning_rate": lr}}
        (host.workspace / name).write_text(json.dumps(body), encoding="utf-8")

    return host, action, write_request


def test_controller_stop_skips_queued_jobs_before_close(prepared):
    host, action, write_request = _make_training_env(prepared, max_parallel=1)
    original = action.adapter
    first_started = threading.Event()
    release_first = threading.Event()
    train_calls = []

    class BlockingAdapter:
        def capabilities(self):
            return original.capabilities()

        def prepare(self, **kwargs):
            return original.prepare(**kwargs)

        def train(self, plan, **kwargs):
            train_calls.append(plan.sha256)
            if len(train_calls) == 1:
                first_started.set()
                assert release_first.wait(60)
                raise RuntimeError("lease aborted")
            return original.train(plan, **kwargs)

    action.adapter = BlockingAdapter()
    try:
        write_request("req1.json", lr=2e-5)
        write_request("req2.json", lr=3e-5)
        write_request("req3.json", lr=4e-5)

        action.submit({"path": "req1.json", "request_id": "train-1"})
        assert first_started.wait(30)
        action.submit({"path": "req2.json", "request_id": "train-2"})
        action.submit({"path": "req3.json", "request_id": "train-3"})

        assert action.call("status", {"job_id": "train-2"})["state"] == "queued"
        assert action.call("status", {"job_id": "train-3"})["state"] == "queued"

        controller_stop.request_stop()
        release_first.set()

        r1 = action.call("wait", {"job_id": "train-1", "timeout_s": 60})
        r2 = action.call("wait", {"job_id": "train-2", "timeout_s": 60})
        r3 = action.call("wait", {"job_id": "train-3", "timeout_s": 60})

        assert r1["state"] == "failed"
        assert r2["state"] == "failed"
        assert r3["state"] == "failed"
        assert len(train_calls) == 1
        assert len(host.gateway._live) == 0

        for jid, res in (("train-2", r2), ("train-3", r3)):
            assert res.get("terminal_sha256")
            assert res["failure"]["code"] == "training_failed"
            assert res["failure"].get("cancelled") is True
            assert (action.root / jid / "terminal.json").is_file()
            assert (action.root / jid / "state.json").is_file()

        events = host.trajectory_journal().path.read_text(encoding="utf-8")
        finished = [json.loads(line) for line in events.splitlines() if '"training_finished"' in line]
        assert {row["job_id"] for row in finished} == {"train-1", "train-2", "train-3"}
    finally:
        release_first.set()
        controller_stop._STOP.clear()
        action.close()


def test_close_cancels_queued_jobs_without_controller_stop(prepared):
    host, action, write_request = _make_training_env(prepared, max_parallel=1)
    original = action.adapter
    first_started = threading.Event()
    release_first = threading.Event()
    train_calls = []

    class BlockingAdapter:
        def capabilities(self):
            return original.capabilities()

        def prepare(self, **kwargs):
            return original.prepare(**kwargs)

        def train(self, plan, **kwargs):
            train_calls.append(plan.sha256)
            if len(train_calls) == 1:
                first_started.set()
                assert release_first.wait(60)
            return original.train(plan, **kwargs)

    action.adapter = BlockingAdapter()
    close_errors = []
    close_thread = threading.Thread(target=lambda: _run_close(action, close_errors))

    def _run_close(act, errs):
        try:
            act.close()
        except Exception as exc:  # pragma: no cover
            errs.append(exc)

    try:
        write_request("req1.json", lr=2e-5)
        write_request("req2.json", lr=3e-5)
        write_request("req3.json", lr=4e-5)

        action.submit({"path": "req1.json", "request_id": "train-1"})
        assert first_started.wait(30)
        action.submit({"path": "req2.json", "request_id": "train-2"})
        action.submit({"path": "req3.json", "request_id": "train-3"})

        assert not controller_stop.stop_requested()
        close_thread.start()

        # Wait for close() to mark queued jobs cancelled before unblocking train-1.
        deadline_event = threading.Event()
        for _ in range(200):
            s2 = action.call("status", {"job_id": "train-2"})["state"]
            s3 = action.call("status", {"job_id": "train-3"})["state"]
            if s2 == "failed" and s3 == "failed":
                break
            deadline_event.wait(0.02)

        release_first.set()
        close_thread.join(timeout=60)
        assert not close_thread.is_alive()
        assert not close_errors

        r1 = action.call("wait", {"job_id": "train-1", "timeout_s": 60})
        r2 = action.call("wait", {"job_id": "train-2", "timeout_s": 60})
        r3 = action.call("wait", {"job_id": "train-3", "timeout_s": 60})

        assert r1["state"] == "completed"
        assert r2["state"] == "failed" and r2.get("terminal_sha256")
        assert r3["state"] == "failed" and r3.get("terminal_sha256")
        assert len(train_calls) == 1
        assert len(host.gateway._live) == 1
        assert r2["failure"].get("cancelled") is True
        assert r3["failure"].get("cancelled") is True
    finally:
        release_first.set()
        if close_thread.is_alive():
            close_thread.join(timeout=5)
        action.close()


def test_submit_after_controller_stop_refused_fail_closed(prepared):
    host, action, write_request = _make_training_env(prepared, max_parallel=1)
    write_request("req1.json", lr=2e-5)
    try:
        controller_stop.request_stop()
        with pytest.raises(TaskActionError):
            action.submit({"path": "req1.json", "request_id": "after-stop"})
        assert "after-stop" not in action._jobs
        assert not (action.root / "after-stop").exists()
        assert len(host.gateway._live) == 0
        events = host.trajectory_journal().path.read_text(encoding="utf-8")
        assert "training_submitted" not in events
    finally:
        controller_stop._STOP.clear()
        action.close()


def test_close_is_idempotent_and_normal_queued_jobs_execute(prepared):
    host, action, write_request = _make_training_env(prepared, max_parallel=1)
    try:
        write_request("req1.json", lr=2e-5)
        write_request("req2.json", lr=3e-5)

        action.submit({"path": "req1.json", "request_id": "train-1"})
        action.submit({"path": "req2.json", "request_id": "train-2"})

        r1 = action.call("wait", {"job_id": "train-1", "timeout_s": 60})
        r2 = action.call("wait", {"job_id": "train-2", "timeout_s": 60})
        assert r1["state"] == "completed"
        assert r2["state"] == "completed"
        assert len(host.gateway._live) == 2

        action.close()
        action.close()
        with pytest.raises(TaskActionError):
            action.submit({"path": "req1.json", "request_id": "after-close"})
        assert action.call("status", {"job_id": "train-1"})["state"] == "completed"
        assert action.call("status", {"job_id": "train-2"})["state"] == "completed"
    finally:
        action.close()


@pytest.mark.parametrize("mode", ["close", "controller_stop"])
def test_recovery_and_evidence_integrity_after_aborting_queued_jobs(prepared, mode):
    host, action, write_request = _make_training_env(prepared, max_parallel=1)
    original = action.adapter
    first_started = threading.Event()
    release_first = threading.Event()
    train_calls = []

    class BlockingAdapter:
        def capabilities(self):
            return original.capabilities()

        def prepare(self, **kwargs):
            return original.prepare(**kwargs)

        def train(self, plan, **kwargs):
            train_calls.append(plan.sha256)
            if len(train_calls) == 1:
                first_started.set()
                assert release_first.wait(60)
            return original.train(plan, **kwargs)

    action.adapter = BlockingAdapter()
    try:
        write_request("req1.json", lr=2e-5)
        write_request("req2.json", lr=3e-5)
        write_request("req3.json", lr=4e-5)

        action.submit({"path": "req1.json", "request_id": "train-1"})
        assert first_started.wait(30)
        action.submit({"path": "req2.json", "request_id": "train-2"})
        action.submit({"path": "req3.json", "request_id": "train-3"})

        if mode == "controller_stop":
            controller_stop.request_stop()
            release_first.set()
            assert action.call("wait", {"job_id": "train-1", "timeout_s": 60})["state"] == "completed"
            assert action.call("wait", {"job_id": "train-2", "timeout_s": 60})["state"] == "failed"
            assert action.call("wait", {"job_id": "train-3", "timeout_s": 60})["state"] == "failed"
            controller_stop._STOP.clear()
            action.close()
        else:
            close_done = threading.Event()

            def _do_close():
                try:
                    action.close()
                finally:
                    close_done.set()

            t = threading.Thread(target=_do_close)
            t.start()
            wait_ev = threading.Event()
            for _ in range(200):
                if (action.call("status", {"job_id": "train-2"})["state"] == "failed"
                        and action.call("status", {"job_id": "train-3"})["state"] == "failed"):
                    break
                wait_ev.wait(0.02)
            release_first.set()
            assert close_done.wait(60)
            t.join(timeout=5)

        assert len(train_calls) == 1
        action.adapter = original

        snapshots = action.evidence.terminal_snapshots(
            artifacts=host.artifacts,
            ledger=host.ledger,
            given_up=TrainingAction.released_outputs(action.evidence.root),
        )
        validated = TrainingAction.validate_retained_snapshots(
            snapshots,
            adapter=action.adapter,
            adapters=action.adapters,
            policy=action.policy,
            policies=action.policies or None,
            allow_model_evolution=action.allow_model_evolution,
        )
        assert set(validated) == {"train-1", "train-2", "train-3"}

        jobs, active = TrainingAction.prepare_running_restore(
            evidence=action.evidence,
            adapter=action.adapter,
            adapters=action.adapters,
            policy=action.policy,
            policies=action.policies or None,
            model=action.model,
            artifacts=host.artifacts,
            fixed_inputs=action.fixed_inputs,
            data_roots=action.data_roots,
            allow_model_evolution=action.allow_model_evolution,
            ledger=host.ledger,
            retention_journal=host.gateway.retention_journal,
        )
        assert set(jobs) == {"train-1", "train-2", "train-3"}
        assert active == []

        host.close()
        resumed = Host.create(host.task, host.backend, host.run_dir, resume=True)
        try:
            restored = TrainingAction(
                adapter=action.adapter,
                service=resumed.agent_context().train,
                artifacts=resumed.artifacts,
                model=action.model,
                policy=action.policy,
                workroot=resumed.workspace,
                run_dir=action.root,
                journal=resumed.trajectory_journal(),
                fixed_inputs=action.fixed_inputs,
                restore_terminal=True,
                ledger=resumed.ledger,
                startup_authority={"run": resumed.authority.fingerprint, "fixture": "training-protocol"},
            )
            assert restored.call("status", {"job_id": "train-1"})["state"] == "completed"
            assert restored.call("status", {"job_id": "train-2"})["state"] == "failed"
            assert restored.call("status", {"job_id": "train-3"})["state"] == "failed"
            assert not resumed.gateway._live
            restored.close()
        finally:
            resumed.close()
    finally:
        release_first.set()
        controller_stop._STOP.clear()
        action.close()


def test_normal_close_drains_pending_restored_running_and_projects_cancelled_future(prepared):
    from concurrent.futures import Future
    from types import SimpleNamespace

    host, action, write_request = _make_training_env(prepared, max_parallel=1)
    first_started = threading.Event()
    release_first = threading.Event()
    collected = []
    released = []

    class FakeCollectAdapter:
        def capabilities(self):
            return original_adapter.capabilities()

        def prepare(self, **kwargs):
            return original_adapter.prepare(**kwargs)

        def train(self, plan, **kwargs):
            first_started.set()
            assert release_first.wait(60)
            return original_adapter.train(plan, **kwargs)

        def collect(self, plan, *, service, artifacts, parent, lease, request_id):
            collected.append((request_id, lease))
            return original_adapter.train(plan, service=service, artifacts=artifacts, parent=parent)

    original_adapter = action.adapter
    action.adapter = FakeCollectAdapter()
    try:
        # 1. _project() / status / wait must never raise CancelledError on a cancelled running future.
        cancelled_fut = Future()
        assert cancelled_fut.cancel()
        fake_entry = {
            "id": "restored-cancelled",
            "state": "running",
            "plan": SimpleNamespace(sha256="p" * 64, adapter=original_adapter.capabilities().name, lease=SimpleNamespace(image="img")),
            "manifest_sha256": "m" * 64,
            "data_filter": None,
            "usage": None,
            "resource_receipts": [],
            "compute_bindings": [],
            "future": cancelled_fut,
        }
        projected = TrainingAction._project(SimpleNamespace(), fake_entry)
        assert projected["state"] == "running"

        # 2. Normal close() drains a pending restored collect() future (and releases its lease)
        #    while still cancelling unstarted queued jobs.
        write_request("req1.json", lr=2e-5)
        write_request("req2.json", lr=3e-5)
        write_request("req3.json", lr=4e-5)

        action.submit({"path": "req1.json", "request_id": "train-1"})
        assert first_started.wait(30)

        # Submit a queued new job AND a pending restored running collect() job behind train-1.
        action.submit({"path": "req2.json", "request_id": "train-2"})
        restored_plan = action._jobs["train-1"]["plan"]
        service, capture = action.service.with_receipt_capture()
        real_release = capture.compute.release

        def track_release(lid):
            released.append(lid)
            if lid != "lease-restored-2":
                real_release(lid)

        capture.compute.release = track_release
        restored_manifest = action.evidence.commit(
            "restored-2",
            action._jobs["train-1"]["binding"],
            {"request": {"data_path": "data/round1", "changes": {"/learning_rate": 4e-5}},
             "plan": restored_plan.to_dict(), "parent": None},
            {"plan." + name: ref for name, ref in restored_plan.input_refs().items()},
        )
        restored_entry = {
            **action._jobs["train-1"],
            "id": "restored-2",
            "state": "running",
            "manifest_sha256": restored_manifest,
            "terminal_sha256": None,
            "candidate": None,
            "plan": restored_plan,
        }
        (action.root / "restored-2").mkdir(exist_ok=True)
        with action._lock:
            action._jobs["restored-2"] = restored_entry
            restored_entry["future"] = action._pool.submit(
                action._run, restored_entry, (service, capture, "lease-restored-2", "restored-2")
            )

        close_done = threading.Event()
        close_errors = []

        def _do_close():
            try:
                action.close()
            except Exception as exc:  # pragma: no cover
                close_errors.append(exc)
            finally:
                close_done.set()

        t_close = threading.Thread(target=_do_close)
        t_close.start()
        wait_ev = threading.Event()
        for _ in range(200):
            if action.call("status", {"job_id": "train-2"})["state"] == "failed":
                break
            wait_ev.wait(0.02)
        release_first.set()
        assert close_done.wait(60)
        t_close.join(timeout=10)
        assert not close_errors

        assert action.call("status", {"job_id": "train-1"})["state"] == "completed"
        assert action.call("status", {"job_id": "train-2"})["state"] == "failed"
        assert action.call("status", {"job_id": "train-2"})["failure"].get("cancelled") is True
        assert collected == [("restored-2", "lease-restored-2")]
        assert "lease-restored-2" in released
        assert action.call("status", {"job_id": "restored-2"})["state"] == "completed"
        _ = real_release
    finally:
        release_first.set()
        action.adapter = original_adapter
        action.close()
