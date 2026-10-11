"""CPU agent worker: one gpu=0 lease, container-owned turns. No InnerLoop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fakes import TEST_RUNNER_IMAGE, TEST_RUNNER_DIGEST

from rsiplat.agent_cpu import (
    _mentions_host_home,
    agent_cpu_argv,
    agent_cpu_lease_spec,
    container_gate_endpoint,
    ensure_workspace_agents_for_codex_sandbox,
    ensure_workspace_git_for_codex_sandbox,
    run_agent_cpu_worker,
    stage_agent_files,
)
from rsiplat.agent_gate import AGENT_GATE_ENV
from rsiplat.compute.backend import BackendState
from rsiplat.compute.lease import ExecResult, Role
from rsiplat.runner.harness import HarnessMessage, HarnessTurnResult
from rsiplat.runner.main import main
from rsiplat.runner.own_loop import next_prompt_from_turn, run_owned_session


def test_host_home_filter_accepts_mixed_path_separators(tmp_path: Path):
    home = tmp_path / "home"
    assert _mentions_host_home(f"export PYTHONPATH={home}\\ws", home)


class _Turns:
    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.prompts: list[str] = []

    def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
        self.prompts.append(prompt)
        rsi = self.workdir / ".rsi"
        rsi.mkdir(parents=True, exist_ok=True)
        if prompt == "first":
            (rsi / "agent_next.json").write_text(
                json.dumps({"prompt": "second"}),
                encoding="utf-8",
            )
        elif prompt == "second":
            (rsi / "agent_next.json").write_text(
                json.dumps({"stop": True, "prompt": "should-not-run"}),
                encoding="utf-8",
            )
        return HarnessTurnResult(
            messages=(HarnessMessage(role="assistant", content=prompt, meta={}),),
            status="ok",
        )


def test_owned_session_follows_only_agent_next(tmp_path: Path):
    harness = _Turns(tmp_path)
    report = run_owned_session(harness, prompt="first", workdir=tmp_path)
    assert report == {"stop": "agent", "turns": 2}
    assert harness.prompts == ["first", "second"]
    assert not (tmp_path / ".rsi" / "agent_next.json").exists()


def test_owned_session_stops_when_turn_fails(tmp_path: Path):
    class _Bad:
        def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
            return HarnessTurnResult(messages=(), status="error", error="nope")

    report = run_owned_session(_Bad(), prompt="x", workdir=tmp_path, max_turns=5)
    assert report["stop"] == "turn_error"
    assert report["turns"] == 1


def test_meta_next_prompt_and_cap(tmp_path: Path):
    class _Meta:
        def __init__(self) -> None:
            self.n = 0

        def run_turn(self, prompt: str, *, session_id: str | None = None) -> HarnessTurnResult:
            self.n += 1
            return HarnessTurnResult(
                messages=(
                    HarnessMessage(
                        role="assistant",
                        content="go",
                        meta={"next_prompt": f"n{self.n}"},
                    ),
                ),
                status="ok",
            )

    report = run_owned_session(_Meta(), prompt="start", workdir=tmp_path, max_turns=3)
    assert report == {"stop": "max_turns", "turns": 3}


def test_missing_decision_does_not_invent_a_turn(tmp_path: Path):
    result = HarnessTurnResult(
        messages=(HarnessMessage(role="assistant", content="echo RSI_NEXT: more"),),
        status="ok",
    )
    assert next_prompt_from_turn(result, tmp_path) is None


def test_own_loop_cli_one_stub_turn(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(
        "rsiplat.runner.main.PLATFORM_MOUNT_ROOT",
        tmp_path / "mount-absent",
    )
    rc = main(
        [
            "--own-loop",
            "--harness",
            "stub",
            "--workdir",
            str(tmp_path),
            "--prompt",
            "ping",
            "--session-id",
            "s",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    # live_env marker may precede the final report JSON
    report_line = [ln for ln in out.splitlines() if ln.strip().startswith("{")][-1]
    body = json.loads(report_line)
    assert body["ok"] is True
    assert body["stop"] == "agent"
    assert body["turns"] == 1


def test_agent_cpu_worker_is_one_gpu0_lease(gpu_host, tmp_path: Path):
    spec = agent_cpu_lease_spec(timeout_s=60)
    assert spec.role is Role.WORKER
    assert spec.gpu == 0
    assert spec.image == TEST_RUNNER_IMAGE
    src = Path(agent_cpu_lease_spec.__code__.co_filename).read_text(encoding="utf-8")
    assert "InnerLoop" not in src
    assert "rjob submit" not in src

    res = run_agent_cpu_worker(gpu_host.host_compute(), prompt="improve the task metric", timeout_s=60)
    assert isinstance(res, ExecResult)
    assert res.exit_code == 0
    provisioned = gpu_host.backend.provisioned
    assert provisioned[-1].spec.role is Role.WORKER
    assert provisioned[-1].spec.gpu == 0
    assert provisioned[-1].spec.image == TEST_RUNNER_IMAGE
    assert provisioned[-1].requester.value == "host"
    assert "--harness stub" in res.stdout
    assert "--own-loop" not in res.stdout
    assert "rsiplat.runner.main" in res.stdout
    assert "rjob" not in res.stdout
    assert all(u.state is BackendState.GONE for u in gpu_host.backend.units.values())
    argv = agent_cpu_argv(prompt="improve the task metric")
    assert "--own-loop" not in argv
    assert argv[3] == "--harness"


def test_agent_cpu_worker_refuses_missing_compute():
    with pytest.raises(RuntimeError, match="compute"):
        run_agent_cpu_worker(None, prompt="x")


def test_container_gate_endpoint_is_dialable_tcp():
    assert container_gate_endpoint("tcp://10.1.2.3:9400") == "tcp://10.1.2.3:9400"
    assert (
        container_gate_endpoint("tcp://0.0.0.0:9", advertise_host="10.9.8.7")
        == "tcp://10.9.8.7:9"
    )
    with pytest.raises(ValueError, match="tcp://"):
        container_gate_endpoint("/tmp/agent.gate.sock")
    with pytest.raises(ValueError, match="advertise_host"):
        container_gate_endpoint("tcp://127.0.0.1:9")
    with pytest.raises(ValueError, match="path"):
        container_gate_endpoint("tcp://10.0.0.1:9", advertise_host="/home/agent")


def test_cpu_worker_injects_tcp_gate_not_host_home(gpu_host, tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("RSI_WORKDIR", str(home / "rsi-agent-run" / "workspace"))
    sock = gpu_host.start_agent_gate(home / "agent.gate.sock")
    assert str(sock).startswith(str(home))
    before = len(gpu_host.backend.provisioned)
    res = run_agent_cpu_worker(
        gpu_host.host_compute(),
        prompt="improve the task metric",
        harness="codex",
        timeout_s=60,
        gate_endpoint="tcp://127.0.0.1:9400",
        gate_token="sekrit-token",
        advertise_host="10.1.2.3",
        max_turns=2,
        host_home=home,
    )
    assert res.exit_code == 0
    provisioned = gpu_host.backend.provisioned
    assert len(provisioned) == before + 1
    spec = provisioned[-1].spec
    assert spec.role is Role.WORKER
    assert spec.gpu == 0
    assert spec.image == TEST_RUNNER_IMAGE
    policy_env = provisioned[-1].policy.env
    assert policy_env[AGENT_GATE_ENV] == "tcp://10.1.2.3:9400"
    assert "sekrit-token" not in "".join(policy_env.values())
    assert all(not str(getattr(m, "src", "")).startswith(str(home)) for m in provisioned[-1].policy.mounts)
    lines = res.stdout.splitlines()
    argv_line = next(ln for ln in lines if "rsiplat.runner.main" in ln or "--harness" in ln)
    env_blob = res.stdout
    assert "--own-loop" not in argv_line
    assert "--harness codex" in argv_line
    assert "--workdir /workspace" in argv_line
    assert "--max-turns" not in argv_line
    assert "sekrit-token" not in argv_line
    assert str(home) not in argv_line
    assert f"{AGENT_GATE_ENV}=tcp://10.1.2.3:9400" in env_blob
    assert "RSI_AGENT_GATE_TOKEN=sekrit-token" in env_blob
    assert str(sock) not in res.stdout
    assert str(home) not in res.stdout
    assert "HOME=" not in res.stdout
    assert "RSI_WORKDIR=" not in res.stdout
    logs = [line for unit in gpu_host.backend.units.values() for line in unit.logs]
    assert len(logs) == 1
    assert gpu_host.gateway._extra_policy_env[AGENT_GATE_ENV] == str(sock)
    assert all(u.state is BackendState.GONE for u in gpu_host.backend.units.values())


def test_cpu_worker_refuses_home_and_unix_gate_before_lease(gpu_host, tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    compute = gpu_host.host_compute()
    before = len(gpu_host.backend.provisioned)

    with pytest.raises(ValueError, match="tcp://"):
        run_agent_cpu_worker(
            compute,
            prompt="x",
            gate_endpoint=str(home / "agent.gate.sock"),
            gate_token="t",
            host_home=home,
        )
    assert len(gpu_host.backend.provisioned) == before

    gpu_host.gateway.set_extra_policy_env(RSI_WORKDIR=str(home / "ws"))
    with pytest.raises(ValueError, match="home"):
        run_agent_cpu_worker(
            compute,
            prompt="x",
            gate_endpoint="tcp://10.1.2.3:9400",
            gate_token="t",
            host_home=home,
        )
    assert len(gpu_host.backend.provisioned) == before
    gpu_host.gateway.clear_extra_policy_env("RSI_WORKDIR")

    with pytest.raises(ValueError, match="home"):
        run_agent_cpu_worker(
            compute,
            prompt="x",
            workdir=str(home / "ws"),
            gate_endpoint="tcp://10.1.2.3:9",
            gate_token="t",
            host_home=home,
        )
    assert len(gpu_host.backend.provisioned) == before

    with pytest.raises(ValueError, match="home"):
        run_agent_cpu_worker(
            compute,
            prompt="x",
            env={"HOME": str(home)},
            gate_endpoint="tcp://10.1.2.3:9",
            gate_token="t",
            host_home=home,
        )
    assert len(gpu_host.backend.provisioned) == before

    with pytest.raises(ValueError, match="token"):
        run_agent_cpu_worker(
            compute,
            prompt="x",
            gate_endpoint="tcp://10.1.2.3:9",
            gate_token="  ",
            host_home=home,
        )
    assert len(gpu_host.backend.provisioned) == before

    sock = gpu_host.start_agent_gate(home / "agent.gate.sock")
    with pytest.raises(ValueError, match="tcp://"):
        run_agent_cpu_worker(compute, prompt="x", host_home=home)
    assert len(gpu_host.backend.provisioned) == before
    assert gpu_host.gateway._extra_policy_env[AGENT_GATE_ENV] == str(sock)


def test_stage_copies_task_file_and_skips_home_and_symlink(gpu_host, tmp_path: Path):
    home = tmp_path / "home"
    stage = home / "ws"
    (stage / "docs" / "skill").mkdir(parents=True)
    (stage / "AGENTS.md").write_bytes(b"improve the task metric\n")
    (stage / "docs" / "skill" / "rsiplat-eval.md").write_bytes(b"eval skill\n")
    (stage / "eval_profiles").mkdir()
    (stage / "eval_profiles" / "secret.json").write_text('{"answer": "Keanu Reeves"}\n', encoding="utf-8")
    outside = tmp_path / "weights"
    outside.write_text("weights", encoding="utf-8")
    (stage / "artifacts").mkdir()
    (stage / "artifacts" / "gen0").symlink_to(outside)
    (stage / ".codex" / "plugins").mkdir(parents=True)
    (stage / ".codex" / "plugins" / "secret.yaml").write_text("do-not-copy\n", encoding="utf-8")
    (stage / ".agents").mkdir()
    (stage / ".agents" / "history.json").write_text("do-not-copy-agents\n", encoding="utf-8")
    (stage / ".git").mkdir()
    (stage / ".git" / "config").write_text(
        "[core]\n\trepositoryformatversion = 0\n# host-secret-git\n",
        encoding="utf-8",
    )
    (stage / ".rsi" / "bin").mkdir(parents=True)
    (stage / ".rsi" / "bin" / "rsiplat").write_text(
        f"#!/bin/bash\nexport PYTHONPATH={home}/ws\n", encoding="utf-8"
    )

    res = run_agent_cpu_worker(
        gpu_host.host_compute(),
        prompt="Read AGENTS.md",
        timeout_s=60,
        gate_endpoint="tcp://10.1.2.3:9400",
        gate_token="sekrit-token",
        host_home=home,
        stage_dir=stage,
    )
    assert res.exit_code == 0
    files = {}
    for unit in gpu_host.backend.units.values():
        files.update(unit.files)
    assert files["/workspace/AGENTS.md"] == b"improve the task metric\n"
    assert files["/workspace/docs/skill/rsiplat-eval.md"] == b"eval skill\n"
    assert not any("Keanu Reeves" in str(raw) for raw in files.values())
    assert not any("eval_profiles" in key for key in files)
    assert not any(".codex" in key for key in files)
    assert not any("history.json" in key for key in files)
    assert not any(b"do-not-copy" in raw for raw in files.values())
    assert not any(b"do-not-copy-agents" in raw for raw in files.values())
    assert not any(str(home).encode() in raw for raw in files.values())
    assert str(home) not in res.stdout
    # feeddce-r1: placeholder .git exists; host .git history never staged
    assert files["/workspace/.git/HEAD"] == b"ref: refs/heads/rsi-agent\n"
    assert "/workspace/.git/config" not in files
    assert not any(b"host-secret-git" in raw for raw in files.values())


def test_ensure_workspace_git_placeholder_put(gpu_host, tmp_path: Path):
    """Direct put path used before harness exec (Codex bwrap needs .git)."""
    home = tmp_path / "home"
    home.mkdir()
    compute = gpu_host.host_compute()
    with compute.lease(agent_cpu_lease_spec(timeout_s=60), wait_timeout_s=30.0) as lid:
        dest = ensure_workspace_git_for_codex_sandbox(
            compute, lid, "/workspace", host_home=home
        )
        assert dest == "/workspace/.git/HEAD"
    files = {}
    for unit in gpu_host.backend.units.values():
        files.update(unit.files)
    assert files["/workspace/.git/HEAD"] == b"ref: refs/heads/rsi-agent\n"


def test_ensure_workspace_agents_placeholder_put(gpu_host, tmp_path: Path):
    """Direct put path used before harness exec (Codex bwrap needs .agents)."""
    home = tmp_path / "home"
    home.mkdir()
    compute = gpu_host.host_compute()
    with compute.lease(agent_cpu_lease_spec(timeout_s=60), wait_timeout_s=30.0) as lid:
        dest = ensure_workspace_agents_for_codex_sandbox(
            compute, lid, "/workspace", host_home=home
        )
        assert dest == "/workspace/.agents/.rsi-keep"
    files = {}
    for unit in gpu_host.backend.units.values():
        files.update(unit.files)
    assert files["/workspace/.agents/.rsi-keep"] == b"Codex workspace sandbox marker\n"


def test_run_agent_cpu_seeds_git_without_stage_dir(gpu_host, tmp_path: Path):
    """Even with no stage_dir, worker gets .git before exec (feeddce-r1)."""
    home = tmp_path / "home"
    home.mkdir()
    res = run_agent_cpu_worker(
        gpu_host.host_compute(),
        prompt="explore",
        timeout_s=60,
        gate_endpoint="tcp://10.1.2.3:9400",
        gate_token="sekrit-token",
        host_home=home,
    )
    assert res.exit_code == 0
    files = {}
    for unit in gpu_host.backend.units.values():
        files.update(unit.files)
    assert files["/workspace/.git/HEAD"] == b"ref: refs/heads/rsi-agent\n"


def test_stage_agent_files_still_skips_host_git(gpu_host, tmp_path: Path):
    """stage_agent_files must not copy host .git; ensure_* adds placeholder separately."""
    home = tmp_path / "home"
    stage = home / "ws"
    stage.mkdir(parents=True)
    (stage / "README.md").write_bytes(b"ok\n")
    (stage / ".git").mkdir()
    (stage / ".git" / "HEAD").write_text("ref: refs/heads/host-main\n", encoding="utf-8")
    compute = gpu_host.host_compute()
    with compute.lease(agent_cpu_lease_spec(timeout_s=60), wait_timeout_s=30.0) as lid:
        n = stage_agent_files(compute, lid, stage, "/workspace", host_home=home)
        assert n == 1
        ensure_workspace_git_for_codex_sandbox(
            compute, lid, "/workspace", host_home=home
        )
    files = {}
    for unit in gpu_host.backend.units.values():
        files.update(unit.files)
    assert files["/workspace/README.md"] == b"ok\n"
    assert files["/workspace/.git/HEAD"] == b"ref: refs/heads/rsi-agent\n"
    assert b"host-main" not in files["/workspace/.git/HEAD"]


@pytest.fixture(autouse=True)
def configured_test_runner_image(monkeypatch):
    monkeypatch.setenv("RSI_AGENT_RUNNER_IMAGE", TEST_RUNNER_IMAGE)


def test_missing_runner_image_refused_before_resource_allocation(gpu_host, monkeypatch):
    monkeypatch.delenv("RSI_AGENT_RUNNER_IMAGE", raising=False)
    before = len(gpu_host.backend.provisioned)
    with pytest.raises(ValueError, match="image is required"):
        run_agent_cpu_worker(gpu_host.host_compute(), prompt="work")
    assert len(gpu_host.backend.provisioned) == before


def test_explicit_runner_image_overrides_operator_environment():
    from rsiplat.agent_cpu import resolve_agent_runner_image
    explicit = "other.example/runtime@sha256:" + "d" * 64
    assert resolve_agent_runner_image(explicit) == explicit
