"""ENV_NAIL tip: TIMEOUT/HINT reach worker env; H1/H2/H3 regressions."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from fakes import TEST_RUNNER_IMAGE, TEST_RUNNER_DIGEST

from multivac_rsi.agent_cpu import (
    WORKER_POLICY_NAIL_KEYS,
    _live_env_from_stdout,
    _live_env_nail_error,
    _pull_worker_live_env,
    assert_image_digest_pinned,
    resolve_agent_runner_image,
    run_agent_cpu_worker,
)
from multivac_rsi.agent_gate import AGENT_GATE_ENV
from multivac_rsi.compute.gateway import PolicyGateway
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.runner.cli_glue import CliHarnessGlue
from multivac_rsi.runner.engines import CodexHarness
from multivac_rsi_runtime_rjob import rjob_style_exec_export
from multivac_rsi.agent_runner_gate import (
    assert_committed_wheel_tip_semantics,
    wheel_contains_dump_helper,
)
from multivac_rsi.runner.main import (
    AGENT_COMMAND,
    IMAGE_PREDATES_RENAME,
    LOCAL_PROCESS,
    PLACEMENT_ENV,
    missing_agent_command,
    assert_image_carries_the_agent_command,
    assert_pack1_nails_effective,
    assert_timeout_nail_matches_glue,
    dump_worker_live_env,
    live_env_stdout_line,
    main,
)


def test_merge_env_nails_and_rsi_key_survive_openai_drop():
    """OPENAI_* reserved-dropped; RSI nails + RSI_LLM_API_KEY survive."""
    policy = {"MULTIVAC_RSI_ROLE": "worker", AGENT_GATE_ENV: "tcp://10.0.0.1:9"}
    agent = {
        "RSI_TURN_TIMEOUT_S": "0",
        "RSI_CODEX_COMPUTE_HINT": "0",
        "RSI_LLM_API_KEY": "sk-live",
        "OPENAI_API_KEY": "sk-should-drop",
        "OPENAI_MODEL": "should-drop",
        "MY_OK": "1",
    }
    merged = PolicyGateway._merge_env(policy, agent)
    assert merged["RSI_TURN_TIMEOUT_S"] == "0"
    assert merged["RSI_CODEX_COMPUTE_HINT"] == "0"
    assert merged["RSI_LLM_API_KEY"] == "sk-live"
    assert merged["MY_OK"] == "1"
    assert "OPENAI_API_KEY" not in merged
    assert "OPENAI_MODEL" not in merged
    assert merged[AGENT_GATE_ENV] == "tcp://10.0.0.1:9"


def test_turn_timeout_zero_is_none_and_hint_zero_skips_four_step(monkeypatch):
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")
    assert CliHarnessGlue().turn_timeout_s() is None
    monkeypatch.setenv("RSI_AGENT_GATE", "tcp://10.0.0.1:9")
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")
    out = CodexHarness()._augment_prompt("base only")
    assert out == "base only"
    assert "FIRST tool actions" not in out


def test_normalize_invoke_limit_zero_is_unbounded_not_one():
    """H1: explicit 0 must not become max(1,0)=1."""
    assert CliHarnessGlue._normalize_invoke_limit(0, fallback=600) is None
    assert CliHarnessGlue._normalize_invoke_limit(-1, fallback=600) is None
    assert CliHarnessGlue._normalize_invoke_limit(None, fallback=None) is None
    assert CliHarnessGlue._normalize_invoke_limit(None, fallback=600) == 600
    assert CliHarnessGlue._normalize_invoke_limit(30, fallback=600) == 30


def test_agent_cpu_promotes_nails_into_policy_env(gpu_host, tmp_path: Path):
    """H2: TIMEOUT/HINT land in lease policy.env via set_extra_policy_env."""
    assert "RSI_TURN_TIMEOUT_S" in WORKER_POLICY_NAIL_KEYS
    home = tmp_path / "home"
    home.mkdir()
    before = len(gpu_host.backend.provisioned)
    res = run_agent_cpu_worker(
        gpu_host.host_compute(),
        harness="dsh", prompt="nail probe",
        timeout_s=120,
        gate_endpoint="tcp://127.0.0.1:9400",
        gate_token="tok",
        advertise_host="10.0.0.2",
        host_home=home,
        env={
            "RSI_TURN_TIMEOUT_S": "0",
            "RSI_CODEX_COMPUTE_HINT": "0",
            "RSI_LLM_API_KEY": "sk-test",
            "OPENAI_API_KEY": "sk-openai-drop",
        },
    )
    assert res.exit_code == 0
    assert len(gpu_host.backend.provisioned) == before + 1
    policy_env = gpu_host.backend.provisioned[-1].policy.env
    assert policy_env["RSI_TURN_TIMEOUT_S"] == "0"
    assert policy_env["RSI_CODEX_COMPUTE_HINT"] == "0"
    assert policy_env[AGENT_GATE_ENV] == "tcp://10.0.0.2:9400"
    # Exec merge also carries nails (and drops OPENAI_*).
    assert "RSI_TURN_TIMEOUT_S=0" in res.stdout
    assert "RSI_CODEX_COMPUTE_HINT=0" in res.stdout
    assert "RSI_LLM_API_KEY=sk-test" in res.stdout
    assert "OPENAI_API_KEY=" not in res.stdout
    # Nails cleared from gateway after worker returns.
    extra = gpu_host.gateway._extra_policy_env
    assert "RSI_TURN_TIMEOUT_S" not in extra
    assert "RSI_CODEX_COMPUTE_HINT" not in extra


def test_gateway_exec_keeps_long_timeout_after_ready(gpu_host):
    """H3: healthy lease with timeout_s=3600 does not crush to 1 after READY."""
    compute = gpu_host.host_compute()
    lid = compute.request(
        LeaseSpec(role=Role.WORKER, image="img", timeout_s=3600, gpu=0)
    )
    compute.wait(lid, "READY", timeout_s=5)
    live = gpu_host.gateway._live[lid]
    # Simulate ~40s READY wait already elapsed — still plenty of wall.
    live.ready_deadline = time.monotonic() + 3560.0
    compute.exec(lid, ["echo", "ok"], timeout_s=3600)
    assert gpu_host.backend.last_exec_timeout_s is not None
    assert gpu_host.backend.last_exec_timeout_s >= 3500
    assert gpu_host.backend.last_exec_timeout_s != 1
    compute.release(lid)


def test_gateway_exec_refuses_subsecond_remaining(gpu_host):
    """H3: remaining < 1s → clear failure, not a 1s invent."""
    compute = gpu_host.host_compute()
    lid = compute.request(
        LeaseSpec(role=Role.WORKER, image="img", timeout_s=60, gpu=0)
    )
    compute.wait(lid, "READY", timeout_s=5)
    live = gpu_host.gateway._live[lid]
    live.ready_deadline = time.monotonic() + 0.4
    with pytest.raises(RuntimeError, match="refuse 1s crush|wall exhausted"):
        compute.exec(lid, ["echo", "nope"], timeout_s=3600)
    compute.release(lid)


def test_dump_worker_live_env_and_fail_closed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")
    monkeypatch.setenv("RSI_AGENT_GATE", "tcp://10.0.0.1:9")
    monkeypatch.setenv("RSI_CODEX_MODEL", "gpt-test")
    monkeypatch.setenv("RSI_LLM_API_KEY", "sk-secret-never-dump")
    path, payload = dump_worker_live_env(tmp_path)
    assert path == tmp_path / ".rsi" / "worker_live_env.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    assert payload["RSI_TURN_TIMEOUT_S"] == "0"
    assert live_env_stdout_line(payload).startswith("WORKER_LIVE_ENV_JSON=")
    assert body["RSI_TURN_TIMEOUT_S"] == "0"
    assert body["RSI_CODEX_COMPUTE_HINT"] == "0"
    assert body["RSI_AGENT_GATE_present"] is True
    assert body["model_id"] == "gpt-test"
    assert body["api_key_set"] is True
    assert body["resolved_turn_timeout_s"] is None
    assert "sk-secret" not in path.read_text(encoding="utf-8")
    assert "multivac_rsi_file" in body and body["multivac_rsi_file"]
    assert "sys_path_0" in body
    # Fail-closed passes when glue agrees with nail.
    assert_timeout_nail_matches_glue()


def test_fail_closed_stale_glue(monkeypatch):
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")

    class _Stale:
        def turn_timeout_s(self):
            return 1  # pre-tip / max(1,0) footgun

    monkeypatch.setattr(
        "multivac_rsi.runner.cli_glue.CliHarnessGlue",
        lambda: _Stale(),
    )
    with pytest.raises(RuntimeError, match="fail-closed|stale"):
        assert_timeout_nail_matches_glue()


def test_main_writes_live_env_before_harness(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")
    monkeypatch.setattr(
        "multivac_rsi.runner.main.PLATFORM_MOUNT_ROOT",
        tmp_path / "mount-absent",
    )
    rc = main(
        [
            "--harness",
            "double",
            "--workdir",
            str(tmp_path),
            "--prompt",
            "ping",
            "--session-id",
            "s",
        ]
    )
    assert rc == 0
    live = tmp_path / ".rsi" / "worker_live_env.json"
    assert live.is_file()
    body = json.loads(live.read_text(encoding="utf-8"))
    assert body["RSI_TURN_TIMEOUT_S"] == "0"
    assert body["resolved_turn_timeout_s"] is None
    captured = capsys.readouterr()
    assert "WORKER_LIVE_ENV_JSON=" in captured.out
    assert '"RSI_TURN_TIMEOUT_S": "0"' in captured.out or '"RSI_TURN_TIMEOUT_S":"0"' in captured.out.replace(" ", "")


def test_pack1_fail_closed_hint_missing_under_gate(monkeypatch):
    """TIMEOUT=0 + GATE but HINT unset → fail (four-step default)."""
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")
    monkeypatch.setenv("RSI_AGENT_GATE", "tcp://10.0.0.1:9")
    monkeypatch.delenv("RSI_CODEX_COMPUTE_HINT", raising=False)
    with pytest.raises(RuntimeError, match="COMPUTE_HINT|four-step|fail-closed"):
        assert_pack1_nails_effective()


def test_pack1_fail_closed_stale_augment(monkeypatch):
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")
    monkeypatch.setenv("RSI_AGENT_GATE", "tcp://10.0.0.1:9")
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")

    class _StaleCodex:
        def _augment_prompt(self, prompt: str) -> str:
            return prompt + "\n[multivac-rsi-compute] FIRST tool actions: lease"

    monkeypatch.setattr(
        "multivac_rsi.runner.engines.CodexHarness",
        lambda: _StaleCodex(),
    )
    with pytest.raises(RuntimeError, match="four-step|stale engines|fail-closed"):
        assert_pack1_nails_effective()


def test_merge_and_rjob_export_carry_nails_and_gate():
    """Nails + GATE survive policy merge and rjob-style export string."""
    from multivac_rsi.agent_cpu import agent_cpu_container_env
    from multivac_rsi.compute.gateway import PolicyGateway

    gate_env = agent_cpu_container_env(
        gate_endpoint="tcp://0.0.0.0:9400",
        gate_token="tok",
        advertise_host="10.0.0.2",
        host_home=Path("/tmp/rsi-fake-home-no-match"),
    )
    policy = {
        AGENT_GATE_ENV: gate_env[AGENT_GATE_ENV],
        "RSI_TURN_TIMEOUT_S": "0",
        "RSI_CODEX_COMPUTE_HINT": "0",
    }
    agent = {
        "RSI_TURN_TIMEOUT_S": "0",
        "RSI_CODEX_COMPUTE_HINT": "0",
        "RSI_LLM_API_KEY": "sk-live",
        "OPENAI_API_KEY": "sk-drop",
        "MY_OK": "1",
    }
    # Simulate set_extra_policy_env snapshot then exec merge.
    merged = PolicyGateway._merge_env(policy, agent)
    assert merged["RSI_TURN_TIMEOUT_S"] == "0"
    assert merged["RSI_CODEX_COMPUTE_HINT"] == "0"
    assert merged[AGENT_GATE_ENV] == "tcp://10.0.0.2:9400"
    assert "OPENAI_API_KEY" not in merged
    export = rjob_style_exec_export(merged)
    assert "RSI_TURN_TIMEOUT_S=0" in export
    assert "RSI_CODEX_COMPUTE_HINT=0" in export
    assert "RSI_AGENT_GATE=" in export
    assert "10.0.0.2" in export


def test_agent_cpu_pulls_live_env_before_release(gpu_host, tmp_path: Path):
    """Host copy_out of worker_live_env happens inside lease (before RELEASE)."""
    evid = tmp_path / "evid"
    home = tmp_path / "home"
    home.mkdir()
    res = run_agent_cpu_worker(
        gpu_host.host_compute(),
        harness="dsh", prompt="nail pull",
        timeout_s=120,
        gate_endpoint="tcp://127.0.0.1:9400",
        gate_token="tok",
        advertise_host="10.0.0.2",
        host_home=home,
        evidence_dir=evid,
        env={
            "RSI_TURN_TIMEOUT_S": "0",
            "RSI_CODEX_COMPUTE_HINT": "0",
            "RSI_LLM_API_KEY": "sk-test",
        },
    )
    assert res.exit_code == 0
    assert "WORKER_LIVE_ENV_JSON=" in res.stdout
    live = evid / "worker_live_env.json"
    assert live.is_file(), "evidence_dir must receive live_env before RELEASE"
    body = json.loads(live.read_text(encoding="utf-8"))
    assert body["RSI_TURN_TIMEOUT_S"] == "0"
    assert body["RSI_CODEX_COMPUTE_HINT"] == "0"
    assert body["resolved_turn_timeout_s"] is None


def test_committed_wheel_tip_gate_and_dump_marker():
    """Pre-launch wheel hard gate (no docker): tip TIMEOUT/HINT/dump semantics."""
    assert wheel_contains_dump_helper()
    whl = assert_committed_wheel_tip_semantics()
    assert whl.name.startswith("multivac_rsi-")

def test_assert_image_digest_pinned_rejects_floating_tag():
    """Pure :root_v2 (no @sha256:) must fail-closed before lease."""
    with pytest.raises(ValueError, match="@sha256"):
        assert_image_digest_pinned(
            "registry.example/project-gpu/"
            "multivac-rsi-agent-runner:root_v2"
        )
    with pytest.raises(ValueError, match="required"):
        assert_image_digest_pinned("")


def test_assert_image_digest_pinned_accepts_digest():
    pinned = assert_image_digest_pinned(TEST_RUNNER_IMAGE)
    assert pinned == TEST_RUNNER_IMAGE
    assert "@sha256:" in pinned
    assert pinned.endswith(TEST_RUNNER_DIGEST)
    tag_digest = "registry.example/agent:release@" + TEST_RUNNER_DIGEST
    assert assert_image_digest_pinned(tag_digest) == tag_digest


def test_resolve_agent_runner_image_env_override_must_pin(monkeypatch):
    monkeypatch.setenv(
        "RSI_AGENT_RUNNER_IMAGE",
        "registry.example/multivac-rsi-agent-runner:root_v2",
    )
    with pytest.raises(ValueError, match="@sha256"):
        resolve_agent_runner_image(None)
    monkeypatch.setenv(
        "RSI_AGENT_RUNNER_IMAGE",
        "registry.example/rsiplat-agent-runner@sha256:deadbeef",
    )
    assert resolve_agent_runner_image(None).endswith("@sha256:deadbeef")


def test_agent_cpu_lease_refuses_unpinned_image_before_lease(gpu_host, tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    before = len(gpu_host.backend.provisioned)
    with pytest.raises(ValueError, match="@sha256"):
        run_agent_cpu_worker(
            gpu_host.host_compute(),
            harness="dsh", prompt="no pin",
            timeout_s=60,
            image="registry.example/project-gpu/"
            "multivac-rsi-agent-runner:root_v2",
            host_home=home,
            env={"RSI_TURN_TIMEOUT_S": "0", "RSI_CODEX_COMPUTE_HINT": "0"},
        )
    assert len(gpu_host.backend.provisioned) == before


def test_live_env_pull_failure_dumps_exec_stdout(gpu_host, tmp_path: Path):
    """7a38b08-r1: when compute.get live_env fails, exec stdout still lands under evidence_dir."""
    evid = tmp_path / "evid"
    home = tmp_path / "home"
    home.mkdir()
    gpu_host.backend.omit_live_env = True
    with pytest.raises(RuntimeError, match="worker_live_env|ENV_NAIL"):
        run_agent_cpu_worker(
            gpu_host.host_compute(),
            harness="dsh", prompt="miss live_env",
            timeout_s=120,
            gate_endpoint="tcp://127.0.0.1:9400",
            gate_token="tok",
            advertise_host="10.0.0.2",
            host_home=home,
            evidence_dir=evid,
            require_live_env=True,
            env={
                "RSI_TURN_TIMEOUT_S": "0",
                "RSI_CODEX_COMPUTE_HINT": "0",
                "RSI_LLM_API_KEY": "sk-test",
            },
        )
    out = evid / "exec_stdout.txt"
    assert out.is_file(), "evidence_dir must receive exec_stdout.txt on live_env miss"
    body = out.read_text(encoding="utf-8")
    assert "WORKER_LIVE_ENV_JSON=" in body or "multivac_rsi.runner.main" in body
    assert (evid / "exec_stderr.txt").is_file()
    # Fake still echoes WORKER_LIVE_ENV_JSON= on stdout even when file omitted
    line = evid / "worker_live_env_stdout_line.txt"
    if "WORKER_LIVE_ENV_JSON=" in body:
        assert line.is_file()
        assert line.read_text(encoding="utf-8").startswith("WORKER_LIVE_ENV_JSON=")



@pytest.fixture(autouse=True)
def configured_test_runner_image(monkeypatch):
    monkeypatch.setenv("RSI_AGENT_RUNNER_IMAGE", TEST_RUNNER_IMAGE)


def test_timed_out_session_reports_timeout_instead_of_live_env_breach(gpu_host, tmp_path: Path, monkeypatch):
    """A runner killed at the exec limit never dumps live env; report, do not crash."""
    from multivac_rsi.compute.lease import ExecResult
    home = tmp_path / "home"
    home.mkdir()
    backend = gpu_host.backend
    backend.omit_live_env = True
    original = backend.exec
    seen = {}

    def killed_at_limit(handle, argv, env, timeout_s):
        result = original(handle, argv, env, timeout_s)
        if "multivac_rsi.runner.main" in " ".join(argv):
            seen["deadline"] = float(env["RSI_SESSION_DEADLINE_AT"])
            return ExecResult(result.exit_code or 124, result.stdout, result.stderr, result.duration_s, timed_out=True)
        return result

    monkeypatch.setattr(backend, "exec", killed_at_limit)
    began = time.time()
    res = run_agent_cpu_worker(
        gpu_host.host_compute(), harness="dsh", prompt="killed at limit", timeout_s=1200,
        gate_endpoint="tcp://127.0.0.1:9400", gate_token="tok", advertise_host="10.0.0.2",
        host_home=home, evidence_dir=tmp_path / "evid", require_live_env=True,
        env={"RSI_TURN_TIMEOUT_S": "0", "RSI_CODEX_COMPUTE_HINT": "0", "RSI_LLM_API_KEY": "sk-test"},
    )
    assert res.timed_out
    # The runner was told to stop between turns at the session's limit; the
    # exec limit is that plus the grace (2026-11-23: no longer taken from it).
    assert began + 1200 - 5 <= seen["deadline"] <= time.time() + 1200


def test_configured_session_grace_sets_the_runner_deadline(gpu_host, tmp_path: Path, monkeypatch):
    from multivac_rsi.agent_process import AgentProcessSpec
    home = tmp_path / "home"
    home.mkdir()
    backend = gpu_host.backend
    original = backend.exec
    seen = {}

    def capture(handle, argv, env, timeout_s):
        if "multivac_rsi.runner.main" in " ".join(argv):
            seen["deadline"] = float(env["RSI_SESSION_DEADLINE_AT"])
        return original(handle, argv, env, timeout_s)

    monkeypatch.setattr(backend, "exec", capture)
    began = time.time()
    run_agent_cpu_worker(
        gpu_host.host_compute(), harness="dsh", prompt="grace", timeout_s=1200, session_grace_s=300,
        gate_endpoint="tcp://127.0.0.1:9400", gate_token="tok", advertise_host="10.0.0.2",
        host_home=home, evidence_dir=tmp_path / "evid",
        env={"RSI_TURN_TIMEOUT_S": "0", "RSI_CODEX_COMPUTE_HINT": "0", "RSI_LLM_API_KEY": "sk-test"},
    )
    # The grace is added to the session's limit, never taken from it.
    assert began + 1200 - 5 <= seen["deadline"] <= time.time() + 1200
    driver = {"kind": "openai_compatible", "base_url": "http://x/v1", "model": "m", "api_key_env": "K"}
    assert AgentProcessSpec.from_mapping({"harness": "dsh", "driver": driver, "timeout_s": 1200,
                                          "session_grace_s": 300}).session_grace_s == 300
    assert AgentProcessSpec.from_mapping({"harness": "dsh", "driver": driver, "timeout_s": 1200,
                                          "session_grace_s": 1200}).session_grace_s == 1200
    for bad in (0, -5, 1.5):
        with pytest.raises(ValueError, match="session_grace_s"):
            AgentProcessSpec.from_mapping({"harness": "dsh", "driver": driver, "timeout_s": 1200,
                                           "session_grace_s": bad})


class _DroppedTransport:
    """A worker whose file pull fails, the way a closed ssh connection leaves it."""

    def get(self, lid, src):
        raise FileNotFoundError(src)

    def exec(self, *args, **kwargs):
        raise AssertionError("the diagnostic exec is not reached once stdout proved the nails")


def test_a_dropped_transport_proves_its_env_from_the_stdout_line(tmp_path: Path):
    """A session that printed its live env is no policy breach when the pull fails.

    ``ac001-val-ai4ai-double-20261105a`` died this way: ssh closed by the remote
    host after the session ended, the pull raised, and the run took its child
    down -- while the same payload sat in stdout and matched every nail.
    """
    nails = {"RSI_TURN_TIMEOUT_S": "1983600", "RSI_CODEX_COMPUTE_HINT": "0"}
    printed = {"RSI_TURN_TIMEOUT_S": "1983600", "RSI_CODEX_COMPUTE_HINT": "0",
               "api_key_set": True, "resolved_turn_timeout_s": 1983600}
    assert _live_env_from_stdout("noise\n" + live_env_stdout_line(printed) + "\ntail")[1] == printed
    evidence = tmp_path / "agent_process"
    dest = _pull_worker_live_env(_DroppedTransport(), "lease-1", workdir="/job/workspace",
                                 evidence_dir=evidence, nails_required=True,
                                 merged_env=nails, timeout_s=60, stdout_live_env=printed)
    assert dest == evidence / "worker_live_env.json"
    assert json.loads(dest.read_text(encoding="utf-8")) == printed
    source = json.loads((evidence / "worker_live_env_source.json").read_text(encoding="utf-8"))
    assert source["source"] == "exec_stdout" and source["pull_error_type"] == "FileNotFoundError"


def test_the_stdout_line_is_held_to_the_same_nails_as_the_pulled_file(tmp_path: Path):
    """Reading the line is a second source for one check, not a second check."""
    nails = {"RSI_TURN_TIMEOUT_S": "1983600", "RSI_CODEX_COMPUTE_HINT": "0"}
    stale = {"RSI_TURN_TIMEOUT_S": "600", "RSI_CODEX_COMPUTE_HINT": "0"}
    with pytest.raises(RuntimeError, match="ENV_NAIL"):
        _pull_worker_live_env(_DroppedTransport(), "lease-1", workdir="/job/workspace",
                              evidence_dir=tmp_path / "agent_process", nails_required=True,
                              merged_env=nails, timeout_s=60, stdout_live_env=stale)
    assert not (tmp_path / "agent_process" / "worker_live_env.json").exists()


# ---- the image must carry the Agent's command -------------------------------
# The runner is staged by the Host and starts in any image; the command the
# Agent types comes from the wheel installed in the image. An image built before
# the package was renamed has no such command.

def _image_path(tmp_path: Path, monkeypatch, *, has_command: bool) -> Path:
    """PATH as an image offers it: one directory, with or without the Agent's command."""
    directory = tmp_path / "image-bin"
    directory.mkdir()
    command = directory / AGENT_COMMAND
    if has_command:
        command.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        command.chmod(0o755)
    monkeypatch.setenv("PATH", str(directory))
    return command


class _ReachedTheSession(BaseException):
    """Raised by the first thing main() does after its startup checks."""


def _run_main_until_the_session(tmp_path: Path, monkeypatch) -> int:
    def reached(*_arguments, **_named):
        raise _ReachedTheSession()
    monkeypatch.setattr("multivac_rsi.gate_relay.worker_tool_gate_transport", reached)
    monkeypatch.setattr("multivac_rsi.runner.main.PLATFORM_MOUNT_ROOT", tmp_path / "mount-absent")
    workdir = tmp_path / "ws"
    workdir.mkdir()
    return main(["--harness", "double", "--workdir", str(workdir), "--prompt", "ping", "--session-id", "s"])


def test_an_image_built_before_the_rename_is_refused_before_the_first_turn(tmp_path: Path, monkeypatch, capsys):
    _image_path(tmp_path, monkeypatch, has_command=False)
    monkeypatch.delenv(PLACEMENT_ENV, raising=False)   # no placement named: an image
    monkeypatch.setenv(AGENT_GATE_ENV, "tcp://10.0.0.2:9400")
    with pytest.raises(RuntimeError, match="predates the rename"):
        assert_image_carries_the_agent_command()
    # main() returns its startup exit: the session is never reached.
    status = _run_main_until_the_session(tmp_path, monkeypatch)
    assert status != 0
    error = capsys.readouterr().err
    assert "predates the rename" in error and "Rebuild the agent-runner image" in error
    assert "docker/agent-runner/wheels/multivac_rsi-" in error
    body = json.loads((tmp_path / "ws/.rsi/worker_live_env.json").read_text(encoding="utf-8"))
    assert body["agent_command"] == "" and body["RSI_AGENT_GATE_present"] is True


def test_without_that_check_the_same_old_image_would_start_a_session(tmp_path: Path, monkeypatch):
    """The mutation control: remove the check and the old image is not refused.

    If this ever stops reaching the session, the test above is no longer
    measuring the check -- something else is refusing the image first.
    """
    _image_path(tmp_path, monkeypatch, has_command=False)
    monkeypatch.setenv(AGENT_GATE_ENV, "tcp://10.0.0.2:9400")
    monkeypatch.setattr("multivac_rsi.runner.main.assert_image_carries_the_agent_command", lambda: None)
    with pytest.raises(_ReachedTheSession):
        _run_main_until_the_session(tmp_path, monkeypatch)


def test_an_image_with_the_agent_command_starts_and_reports_where_it_is(tmp_path: Path, monkeypatch):
    command = _image_path(tmp_path, monkeypatch, has_command=True)
    monkeypatch.setenv(AGENT_GATE_ENV, "tcp://10.0.0.2:9400")
    assert_image_carries_the_agent_command()
    with pytest.raises(_ReachedTheSession):
        _run_main_until_the_session(tmp_path, monkeypatch)
    body = json.loads((tmp_path / "ws/.rsi/worker_live_env.json").read_text(encoding="utf-8"))
    assert body["agent_command"] == str(command)
    # A session with no gate has no command to call, so an image without one is not judged.
    monkeypatch.delenv(AGENT_GATE_ENV)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))
    assert_image_carries_the_agent_command()


def test_the_host_reads_a_missing_agent_command_as_an_image_from_before_the_rename():
    old_image = {"agent_command": "", "RSI_AGENT_GATE_present": True}
    complaint = _live_env_nail_error(old_image, {}, "source=exec stdout")
    assert "predates the rename" in complaint and "Rebuild the agent-runner image" in complaint
    assert complaint.endswith("source=exec stdout")
    assert _live_env_nail_error({"agent_command": "/usr/local/bin/" + AGENT_COMMAND,
                                 "RSI_AGENT_GATE_present": True}, {}, "s") is None
    assert _live_env_nail_error({"agent_command": "", "RSI_AGENT_GATE_present": False}, {}, "s") is None
    # A payload that does not report the field at all (the inline probe's) is not judged by it.
    assert _live_env_nail_error({"RSI_AGENT_GATE_present": True}, {}, "s") is None


def test_a_local_process_without_the_command_is_told_about_its_path_not_an_image(tmp_path: Path, monkeypatch, capsys):
    """agent.transport local_process has no image: the refusal names agent.env.PATH, never a rebuild."""
    _image_path(tmp_path, monkeypatch, has_command=False)
    monkeypatch.setenv(AGENT_GATE_ENV, "tcp://10.0.0.2:9400")
    monkeypatch.setenv(PLACEMENT_ENV, LOCAL_PROCESS)
    with pytest.raises(RuntimeError, match="runs as a local process"):
        assert_image_carries_the_agent_command()
    status = _run_main_until_the_session(tmp_path, monkeypatch)
    assert status != 0
    said = capsys.readouterr()
    text = said.out + said.err
    assert "agent.env.PATH" in text and "not on this local session's PATH" in text
    assert "predates the rename" not in text and "Rebuild the agent-runner image" not in text
    # The placement only chooses the words: with the command on PATH the same session starts.
    (tmp_path / "with").mkdir()
    _image_path(tmp_path / "with", monkeypatch, has_command=True)
    assert_image_carries_the_agent_command()


def test_the_two_placements_get_different_remedies_and_an_unnamed_one_is_an_image():
    image, image_stop = missing_agent_command({})
    local, local_stop = missing_agent_command({PLACEMENT_ENV: LOCAL_PROCESS})
    assert image == IMAGE_PREDATES_RENAME and "rebuild" in image_stop
    assert "agent.env.PATH" in local and "agent.env.PATH" in local_stop
    assert "Rebuild" not in local and "rebuild" not in local_stop
    # Anything other than the one value the Host sets is read as an image, the placement every other launcher uses.
    assert missing_agent_command({PLACEMENT_ENV: "compute_worker"})[0] == IMAGE_PREDATES_RENAME


def test_a_run_configuration_cannot_name_the_placement_itself(tmp_path: Path):
    """The Host sets the placement; agent.env setting it would let a config choose which remedy is printed."""
    import multivac_rsi.run_config as run_config
    source = Path(__file__).resolve().parents[1] / "examples/run_configs/library_arc_cpu.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    config.setdefault("agent", {}).setdefault("env", {})[PLACEMENT_ENV] = LOCAL_PROCESS
    path = tmp_path / "placement.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="supplied by the configured transport"):
        run_config.RunConfig.load(path)
