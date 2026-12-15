"""Tests for transient retry hardening in the rjob runtime adapter and readiness probes."""
from __future__ import annotations

from types import SimpleNamespace
import urllib.error

import pytest

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi import host as host_module
from multivac_rsi.host import Host
from multivac_rsi_evals_harness_support import served_weights as sw_module
from multivac_rsi_runtime_rjob import rjob_rlaunch as rjob_module
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend, _is_transient_submit_error
from rjob_site import rjob_site
from test_rjob_rlaunch import CmdResult, FakeTransport, _req


QUOTA_TIMEOUT_STDERR = (
    '12-15 13:09:41 [ERROR] Error!!! Submit rjob wcw-l3-gem-ctr-20261215-130939-f58780: '
    'admission webhook "sys-k8s-controller.kubebrain.svc.rjob" denied the request: '
    '无法校验公共 GPU 资源池特权模式：查询配额组 ailab-safeshared/safeshared_gpu 失败：'
    'Get "https://quota-manager-webserver.kubebrain.svc:6443/api/v1alpha1/quotagroups/'
    'ailab:ailab-safeshared:safeshared_gpu": context deadline exceeded (Forbidden)\n'
)


def test_rjob_submit_retries_transient_quota_manager_timeout(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(rjob_module.time, "sleep", sleeps.append)

    attempts = {"submit": 0}

    def fake_run(argv, *, timeout_s=None, env=None):
        joined = " ".join(argv)
        if "submit" in joined:
            attempts["submit"] += 1
            if attempts["submit"] < 3:
                return CmdResult(1, "", QUOTA_TIMEOUT_STDERR, False)
            return CmdResult(0, "created rjob_name: wcw-job-12345\n", "", False)
        return CmdResult(0, "rjob wcw-job-12345: Running\n", "", False)

    transport = FakeTransport()
    transport.run = fake_run  # type: ignore[method-assign]
    backend = RjobRlaunchBackend(**rjob_site(transport=transport))

    out, _ = backend._run_rjob(["submit", "--name=wcw-job", "--gpu=0"], timeout_s=60)
    assert "created rjob_name: wcw-job-12345" in out
    assert attempts["submit"] == 3
    assert sleeps == [5.0, 15.0]


def test_rjob_submit_does_not_retry_permanent_error_or_already_created(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(rjob_module.time, "sleep", sleeps.append)

    assert _is_transient_submit_error(QUOTA_TIMEOUT_STDERR) is True
    assert _is_transient_submit_error("created rjob_name: x-1\ncontext deadline exceeded") is False
    assert _is_transient_submit_error("invalid argument: --gpu=-1") is False

    calls = {"submit": 0}

    def fake_run(argv, *, timeout_s=None, env=None):
        calls["submit"] += 1
        return CmdResult(1, "", "Error: invalid image reference", False)

    transport = FakeTransport()
    transport.run = fake_run  # type: ignore[method-assign]
    backend = RjobRlaunchBackend(**rjob_site(transport=transport))

    with pytest.raises(BackendError, match="invalid image reference"):
        backend._run_rjob(["submit", "--name=wcw-job", "--gpu=0"], timeout_s=60)
    assert calls["submit"] == 1
    assert sleeps == []


def test_rjob_submit_exhausts_transient_retries(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(rjob_module.time, "sleep", sleeps.append)

    calls = {"submit": 0}

    def fake_run(argv, *, timeout_s=None, env=None):
        calls["submit"] += 1
        return CmdResult(1, "", QUOTA_TIMEOUT_STDERR, False)

    transport = FakeTransport()
    transport.run = fake_run  # type: ignore[method-assign]
    backend = RjobRlaunchBackend(**rjob_site(transport=transport))

    with pytest.raises(BackendError, match="context deadline exceeded"):
        backend._run_rjob(["submit", "--name=wcw-job", "--gpu=0"], timeout_s=60)
    assert calls["submit"] == 4
    assert sleeps == [5.0, 15.0, 30.0]


def test_serve_process_alive_retries_transient_timeout_and_transport_exit(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(host_module.time, "sleep", sleeps.append)

    responses = iter([
        ExecResult(124, "", "timeout", 30.0, timed_out=True),
        ExecResult(255, "", "ssh disconnect", 1.0, timed_out=False),
        ExecResult(0, '{"alive": true}', "", 0.1, timed_out=False),
    ])
    compute = SimpleNamespace(connect_exec=lambda lid, argv, timeout_s: next(responses))
    host = SimpleNamespace(host_compute=lambda: compute)

    assert Host.serve_process_alive(host, "lease-test", port=8001) is True
    assert sleeps == [2.0, 5.0]


def test_serve_process_alive_non_transient_exit_fails_immediately(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(host_module.time, "sleep", sleeps.append)

    calls = []

    def exec_once(lid, argv, timeout_s):
        calls.append(argv)
        return ExecResult(23, "", "pid file missing", 0.1, timed_out=False)

    compute = SimpleNamespace(connect_exec=exec_once)
    host = SimpleNamespace(host_compute=lambda: compute)

    with pytest.raises(RuntimeError, match="model service process-state observation failed"):
        Host.serve_process_alive(host, "lease-test", port=8001)
    assert len(calls) == 1
    assert sleeps == []


def test_served_target_tolerates_transient_observation_error_and_stops_on_false(tmp_path, monkeypatch):
    import io
    import json
    from test_served_weights_shared import CONTEXT, Host as FakeServeHost, OtherSettings, _full_checkpoint

    monkeypatch.setattr(sw_module.time, "sleep", lambda _: None)
    payload = {"data": [{"id": "other-target", "max_model_len": CONTEXT}]}
    settings = OtherSettings(
        image="registry.example/vllm@sha256:" + "b" * 64,
        context=CONTEXT,
        served_model="other-target",
    )
    weights = _full_checkpoint(tmp_path / "base")

    # 1. Transient observation failure must NOT abort startup readiness.
    open_calls = {"n": 0}
    alive_calls = {"n": 0}

    class _FlakyOpener:
        def open(self, request, timeout=None):
            if request.get_header("Authorization") is None:
                raise urllib.error.HTTPError(request.full_url, 401, "no", None, None)
            open_calls["n"] += 1
            if open_calls["n"] == 1:
                raise urllib.error.URLError("still booting")
            return io.BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(sw_module.urllib.request, "build_opener", lambda *a, **k: _FlakyOpener())

    host = FakeServeHost()

    def flaky_alive(lease, *, port):
        alive_calls["n"] += 1
        raise RuntimeError("model service process-state observation failed")

    host.serve_process_alive = flaky_alive  # type: ignore[method-assign]
    with sw_module.served_target(host, settings, weights) as (url, facts):
        assert url == "http://10.0.0.9:8000/v1"
        assert facts["lease_id"] == "lease-9"
    assert alive_calls["n"] == 1
    assert open_calls["n"] == 2
    assert host.compute.released == ["lease-9"]

    # 2. Verified process exit (alive is False) must still fail fast.
    class _AlwaysRefusedOpener:
        def open(self, request, timeout=None):
            raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(sw_module.urllib.request, "build_opener", lambda *a, **k: _AlwaysRefusedOpener())
    host2 = FakeServeHost()
    host2.serve_process_alive = lambda lease, *, port: False  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="exited during startup"):
        with sw_module.served_target(host2, settings, weights):
            pass
    assert host2.compute.released == ["lease-9"]
