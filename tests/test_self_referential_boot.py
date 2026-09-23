"""Step-2: self-referential boot is Host startup main path (not a side smoke)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsiplat.host import Host, SelfReferentialBootResult
from rsiplat.spec import BudgetSpec

from conftest import make_task
from fakes import FakeGpuBackend


def _host(tmp_path):
    budget = BudgetSpec(
        wall_s=600,
        gpu_s=10_000,
        llm_tokens=100_000,
        lease_count=100,
        max_concurrent_leases=8,
        max_gpu_per_lease=1,
        max_concurrent_gpus=4,
    )
    task = make_task(strict=True, train_gpu=1, budget=budget)
    backend = FakeGpuBackend(max_gpu=8)
    return Host.create(
        task,
        backend,
        tmp_path / "run",
        secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"},
    )


def _ok_urlopen(url, timeout=5):  # noqa: ANN001
    class _R:
        def read(self, n=-1):
            return b'{"data":[]}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    return _R()


def test_run_self_referential_boot_full_sequence(tmp_path):
    """Host.run_self_referential_boot: copy→deploy→serve→mark→attach."""
    src = tmp_path / "model_src"
    src.mkdir()
    (src / "config.json").write_text('{"ok": true}\n', encoding="utf-8")
    mount = tmp_path / "mount_space"
    harness_wd = tmp_path / "harness_home"
    host = _host(tmp_path)
    host.set_rsi_id("rsi-self-boot-test")
    calls: list[list[str]] = []

    def _exec(argv):
        calls.append(list(map(str, argv)))
        return None

    try:
        result = host.run_self_referential_boot(
            "gen1",
            mount_root=mount,
            model_source=src,
            image="registry.example/rsi:boot",
            exec_runner=_exec,
            urlopen=_ok_urlopen,
            health_attempts=1,
            require_health=True,
            worker_health=False,
            harness_workdir=harness_wd,
            start_harness=True,
        )
        assert isinstance(result, SelfReferentialBootResult)
        assert result.ok
        assert result.generation_id == "gen1"
        assert result.rsi_id == "rsi-self-boot-test"
        assert result.harness_attached is True
        assert Path(result.weight_dir).is_dir()
        assert (Path(result.weight_dir) / "config.json").is_file()
        assert "self" in Path(result.weight_dir).parts
        assert result.live_weight_dir == result.weight_dir
        assert result.health_via == "control_plane"
        assert calls, "launch_vllm_serve should invoke exec_runner"
        rsi = harness_wd / ".rsi"
        assert (rsi / "harness_attached").read_text(encoding="utf-8").strip() == "true"
        assert (rsi / "harness_generation").read_text(encoding="utf-8").strip() == "gen1"
        rec = host.generations.get("gen1")
        assert rec is not None
        assert rec.served is True
        assert rec.harness_attached is True
        assert rec.deploy_lease_id is not None
    finally:
        host.close()


def test_start_self_referential_entry_calls_boot(tmp_path, monkeypatch):
    """Startup entry Host.start_self_referential goes through run_self_referential_boot."""
    seen: dict[str, object] = {}
    real = Host.run_self_referential_boot

    def _wrap(self, generation_id, **kw):
        seen["generation_id"] = generation_id
        seen["called"] = True
        return real(self, generation_id, **kw)

    monkeypatch.setattr(Host, "run_self_referential_boot", _wrap)

    src = tmp_path / "model_src"
    src.mkdir()
    (src / "w.bin").write_text("x", encoding="utf-8")

    def _exec(argv):
        return None

    budget = BudgetSpec(
        wall_s=600,
        gpu_s=10_000,
        llm_tokens=100_000,
        lease_count=100,
        max_concurrent_leases=8,
        max_gpu_per_lease=1,
        max_concurrent_gpus=4,
    )
    task = make_task(strict=True, train_gpu=1, budget=budget)
    host, result = Host.start_self_referential(
        task,
        FakeGpuBackend(max_gpu=8),
        tmp_path / "run",
        generation_id="gen1",
        rsi_id="rsi-entry",
        secrets={"AGENT_LLM_KEY": "sk-agent", "JUDGE_LLM_KEY": "sk-judge"},
        mount_root=tmp_path / "mount_space",
        model_source=src,
        image="registry.example/rsi:boot",
        exec_runner=_exec,
        urlopen=_ok_urlopen,
        worker_health=False,
        harness_workdir=tmp_path / "harness",
    )
    try:
        assert seen.get("called") is True
        assert seen.get("generation_id") == "gen1"
        assert result.ok
        assert result.rsi_id == "rsi-entry"
        assert host.rsi_id == "rsi-entry"
    finally:
        host.close()


def test_boot_rejects_gpu_ne_one(tmp_path):
    host = _host(tmp_path)
    try:
        with pytest.raises(ValueError, match="gpu=1"):
            host.run_self_referential_boot(
                "gen1",
                gpu=2,
                skip_copy=True,
                weight_dir=tmp_path / "w",
                image="registry.example/rsi:boot",
                require_health=False,
                start_harness=False,
            )
    finally:
        host.close()


def _fail_urlopen(url, timeout=5):  # noqa: ANN001
    raise OSError("control_plane unreachable")


def test_worker_health_accepts_exit_code_zero(tmp_path, monkeypatch):
    """Regression: exit_code=0 must pass health (not `rc or 1`, which turns 0 into 1)."""
    from rsiplat.compute.lease import ExecResult

    src = tmp_path / "model_src"
    src.mkdir()
    (src / "config.json").write_text('{"ok": true}\n', encoding="utf-8")
    host = _host(tmp_path)
    hc = host.host_compute()

    def _connect_exec(lid, argv, timeout_s=60):  # noqa: ANN001
        # Simulate successful worker python+urllib probe.
        return ExecResult(exit_code=0, stdout="ok", stderr="", duration_s=0.01)

    monkeypatch.setattr(hc, "connect_exec", _connect_exec)
    monkeypatch.setattr(host, "host_compute", lambda: hc)

    try:
        result = host.run_self_referential_boot(
            "gen1",
            mount_root=tmp_path / "mount_space",
            model_source=src,
            image="registry.example/rsi:boot",
            exec_runner=lambda argv: None,
            urlopen=_fail_urlopen,
            health_attempts=1,
            require_health=True,
            worker_health=True,
            harness_workdir=tmp_path / "harness_home",
            start_harness=True,
        )
        assert result.ok
        assert result.health_via == "worker_python"
        assert (tmp_path / "harness_home" / ".rsi" / "harness_attached").read_text(
            encoding="utf-8"
        ).strip() == "true"
    finally:
        host.close()


def test_worker_health_exit_code_none_falls_back_to_returncode(tmp_path, monkeypatch):
    """If exit_code is None, honor returncode=0 (same None-guard family as `rc or 1`)."""
    src = tmp_path / "model_src"
    src.mkdir()
    (src / "w.bin").write_text("x", encoding="utf-8")
    host = _host(tmp_path)
    hc = host.host_compute()

    class _Er:
        exit_code = None
        returncode = 0

    monkeypatch.setattr(hc, "connect_exec", lambda lid, argv, timeout_s=60: _Er())
    monkeypatch.setattr(host, "host_compute", lambda: hc)

    try:
        result = host.run_self_referential_boot(
            "gen1",
            mount_root=tmp_path / "mount_space",
            model_source=src,
            image="registry.example/rsi:boot",
            exec_runner=lambda argv: None,
            urlopen=_fail_urlopen,
            health_attempts=1,
            require_health=True,
            worker_health=True,
            harness_workdir=tmp_path / "harness_home",
            start_harness=False,
        )
        assert result.ok
        assert result.health_via == "worker_python"
    finally:
        host.close()
