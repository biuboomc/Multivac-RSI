"""Pre-launch hard gate: tip agent-runner wheel/image must nail TIMEOUT/HINT.

Inspecting only ``LABEL rsi.tip_sha`` is insufficient — a rebuild that stamps
the label while reusing a cached ``pip install`` layer leaves a stale wheel
(TIMEOUT=0 → max(1,0)=1s + no HINT skip). Host must verify wheel semantics
before requesting a WORKER lease.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

# Repo-relative default for committed offline wheel (agent-runner image source).
_DEFAULT_WHEELS_DIR = Path(__file__).resolve().parents[2] / "docker" / "agent-runner" / "wheels"

_PROBE_SNIPPET = r"""
import json, os, sys
os.environ["RSI_TURN_TIMEOUT_S"] = "0"
os.environ["RSI_AGENT_GATE"] = "tcp://10.0.0.1:9"
os.environ["RSI_CODEX_COMPUTE_HINT"] = "0"
from multivac_rsi.runner.cli_glue import CliHarnessGlue
from multivac_rsi.runner.engines import CodexHarness
from multivac_rsi.runner import main as runner_main
resolved = CliHarnessGlue().turn_timeout_s()
out = CodexHarness()._augment_prompt("base only")
payload = {
    "resolved_turn_timeout_s": resolved,
    "has_dump_worker_live_env": hasattr(runner_main, "dump_worker_live_env"),
    "has_assert_timeout_nail": hasattr(runner_main, "assert_timeout_nail_matches_glue"),
    "agent_owned_mode": hasattr(runner_main, "select_loop_mode") and runner_main.select_loop_mode({"run_intent":{"ownership":"agent_owned"}}) == "agent_owned",
    "augment_has_four_step": ("FIRST tool actions" in out) or ("[multivac-rsi-compute]" in out),
    "augment": out,
    "multivac_rsi_file": getattr(__import__("multivac_rsi"), "__file__", ""),
}
print(json.dumps(payload, ensure_ascii=False))
"""


class AgentRunnerImageGateError(RuntimeError):
    """Committed wheel or runtime image failed tip TIMEOUT/HINT semantics."""


def locate_committed_wheel(wheels_dir: Path | None = None) -> Path:
    root = Path(wheels_dir) if wheels_dir is not None else _DEFAULT_WHEELS_DIR
    wheels = sorted(root.glob("multivac_rsi-*.whl"))
    if not wheels:
        raise AgentRunnerImageGateError(f"no multivac_rsi-*.whl under {root}")
    if len(wheels) > 1:
        raise AgentRunnerImageGateError(
            f"expected one multivac_rsi wheel under {root}, found {[w.name for w in wheels]}"
        )
    return wheels[0]


def _assert_probe_payload(payload: dict[str, Any], *, source: str) -> None:
    if payload.get("resolved_turn_timeout_s") is not None:
        raise AgentRunnerImageGateError(
            f"{source}: RSI_TURN_TIMEOUT_S=0 must yield turn_timeout_s() is None, "
            f"got {payload.get('resolved_turn_timeout_s')!r} (stale max(1,0)=1 wheel)"
        )
    if not payload.get("has_dump_worker_live_env"):
        raise AgentRunnerImageGateError(
            f"{source}: missing dump_worker_live_env (pre-ENV_NAIL runner.main)"
        )
    if payload.get("augment_has_four_step"):
        raise AgentRunnerImageGateError(
            f"{source}: HINT=0 still injects env-lease four-step "
            f"(stale CodexHarness._augment_prompt)"
        )


def assert_source_tip_semantics(source_root: Path, *, python: str | None = None) -> dict[str, Any]:
    """Verify the actual source snapshot selected for worker staging."""
    source = (Path(source_root) / "src").resolve()
    expected = source / "multivac_rsi/__init__.py"
    if not expected.is_file():
        raise AgentRunnerImageGateError("configured source snapshot lacks src/multivac_rsi")
    env = {key:value for key,value in os.environ.items() if key not in {"PYTHONPATH","PYTHONHOME"}}
    env.update(PYTHONPATH=str(source),PYTHONNOUSERSITE="1")
    with tempfile.TemporaryDirectory(prefix="rsi-source-gate-") as temporary:
        probe = subprocess.run([python or sys.executable,"-c",_PROBE_SNIPPET],env=env,cwd=temporary,
                               capture_output=True,text=True,check=False,timeout=30)
    if probe.returncode != 0:
        raise AgentRunnerImageGateError("configured source semantics probe failed: " + (probe.stderr or "")[-1000:])
    payload = json.loads(probe.stdout.strip().splitlines()[-1])
    if Path(payload["multivac_rsi_file"]).resolve() != expected or payload.get("agent_owned_mode") is not True:
        raise AgentRunnerImageGateError("source probe did not select the configured Agent-owned runtime")
    _assert_probe_payload(payload,source="configured source")
    return payload


def assert_committed_wheel_tip_semantics(
    wheels_dir: Path | None = None,
    *,
    python: str | None = None,
) -> Path:
    """Import the current wheel in an isolated interpreter and verify semantics.

    Safe without Docker. Call from launch ``--check`` and unit tests.
    Returns the wheel path that passed.
    """
    wheel = locate_committed_wheel(wheels_dir)
    py = python or sys.executable
    with tempfile.TemporaryDirectory(prefix="rsi-wheel-gate-") as tmp:
        target = Path(tmp) / "site"
        target.mkdir()
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        env["PYTHONPATH"] = str(target)
        env["PYTHONNOUSERSITE"] = "1"
        probe = subprocess.run(
            [py, "-I", "-c", "import sys; sys.path.insert(0, " + repr(str(wheel.resolve())) + ");\n" + _PROBE_SNIPPET],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(tmp),
            check=False,
        )
        if probe.returncode != 0:
            raise AgentRunnerImageGateError(
                f"wheel probe failed for {wheel.name}: {probe.stderr or probe.stdout}"
            )
        line = (probe.stdout or "").strip().splitlines()[-1]
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as e:
            raise AgentRunnerImageGateError(
                f"wheel probe non-JSON stdout: {probe.stdout!r}"
            ) from e
        if not payload.get("multivac_rsi_file", "").startswith(str(wheel.resolve())):
            raise AgentRunnerImageGateError("wheel probe imported a different runtime")
        _assert_probe_payload(payload, source=f"committed wheel {wheel.name}")
    return wheel


#: After a probe's timeout kills its process group, how long its pipes are waited for.
PROBE_KILL_WAIT_S = 10.0


def probe_image_tip_semantics(
    image: str,
    *,
    docker_bin: str = "docker",
    timeout_s: int = 120,
) -> dict[str, Any]:
    """``docker run --rm IMAGE`` probe: tip TIMEOUT/HINT/dump helpers.

    Host real-run preflight. Raises ``AgentRunnerImageGateError`` on failure.
    Does not push or modify the image.
    """
    img = (image or "").strip()
    if not img:
        raise AgentRunnerImageGateError("image is required for tip semantics probe")
    # Run probe inside the image so site-packages multivac_rsi is the one the replica uses.
    argv = [
        docker_bin,
        "run",
        "--rm",
        "--network",
        "none",
        "-e",
        "RSI_DISABLE_PROXY=1",
        img,
        "python",
        "-c",
        _PROBE_SNIPPET,
    ]
    # Image ENTRYPOINT is entrypoint.sh → rsi-agent-runner; override to raw python.
    argv = [
        docker_bin,
        "run",
        "--rm",
        "--network",
        "none",
        "--entrypoint",
        "python",
        "-e",
        "RSI_DISABLE_PROXY=1",
        img,
        "-c",
        _PROBE_SNIPPET,
    ]
    # Its own process group and no stdin; on a timeout the whole group is
    # killed and its pipes waited for at most PROBE_KILL_WAIT_S, where
    # subprocess.run killed only the docker client and then waited unbounded.
    try:
        child = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True,
        )
    except FileNotFoundError as e:
        raise AgentRunnerImageGateError(
            f"docker binary {docker_bin!r} not found; cannot probe image {img}"
        ) from e
    try:
        stdout, stderr = child.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except OSError:
            child.kill()
        try:
            child.communicate(timeout=PROBE_KILL_WAIT_S)
            left = ""
        except subprocess.TimeoutExpired:
            left = f"; its processes did not exit within {PROBE_KILL_WAIT_S:.0f} s of the kill"
        raise AgentRunnerImageGateError(
            f"docker tip probe timed out after {timeout_s}s for {img}{left}"
        ) from e
    proc = subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)
    if proc.returncode != 0:
        raise AgentRunnerImageGateError(
            f"docker tip probe failed for {img} (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout or '')[-2000:]}"
        )
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise AgentRunnerImageGateError(
            f"docker tip probe produced no stdout for {img}; stderr="
            f"{(proc.stderr or '')[-1000:]!r}"
        )
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as e:
        raise AgentRunnerImageGateError(
            f"docker tip probe non-JSON for {img}: {proc.stdout!r}"
        ) from e
    _assert_probe_payload(payload, source=f"image {img}")
    return payload


def assert_image_tip_semantics(image: str, **kwargs: Any) -> dict[str, Any]:
    """Alias for :func:`probe_image_tip_semantics` (Host preflight name)."""
    return probe_image_tip_semantics(image, **kwargs)


def rjob_style_exec_export(env: dict[str, str]) -> str:
    """Mirror ``RjobRlaunchBackend.exec`` export prefix (testable without SSH)."""
    import shlex

    return " ".join(
        f"{shlex.quote(str(k))}={shlex.quote(str(v))}" for k, v in env.items()
    )


def wheel_contains_dump_helper(wheel: Path | None = None) -> bool:
    """Fast zip membership check (no install) for docs/CI smoke."""
    whl = wheel or locate_committed_wheel()
    with zipfile.ZipFile(whl) as zf:
        try:
            data = zf.read("multivac_rsi/runner/main.py").decode("utf-8")
        except KeyError:
            return False
    return "def dump_worker_live_env" in data and "WORKER_LIVE_ENV_JSON" in data


__all__ = [
    "AgentRunnerImageGateError",
    "assert_committed_wheel_tip_semantics",
    "assert_image_tip_semantics",
    "locate_committed_wheel",
    "probe_image_tip_semantics",
    "rjob_style_exec_export",
    "wheel_contains_dump_helper",
]
