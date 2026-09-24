"""Contract: prebuilt agent-runner wheel carries tip timeout/hint behavior.

Asserts against the wheel under docker/agent-runner/wheels/ — not PYTHONPATH=src —
so a stale committed wheel fails CI even when source is tip-current.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHEELS_DIR = ROOT / "docker" / "agent-runner" / "wheels"
SRC_DIR = (ROOT / "src").resolve()

PROBE = r"""
import os
import sys
from pathlib import Path

target = Path(sys.argv[1]).resolve()
src_dir = Path(sys.argv[2]).resolve()

filtered = []
for p in sys.path:
    if not p:
        continue  # drop cwd ''
    try:
        rp = Path(p).resolve()
    except OSError:
        filtered.append(p)
        continue
    if rp == target:
        continue
    if rp == src_dir or src_dir in rp.parents:
        continue
    filtered.append(p)
sys.path[:] = [str(target)] + filtered

import rsiplat
rsiplat_file = Path(rsiplat.__file__).resolve()
assert str(rsiplat_file).startswith(str(target)), (
    f"rsiplat loaded from unexpected path: {rsiplat_file} (target={target})"
)
assert src_dir not in rsiplat_file.parents, rsiplat_file

from rsiplat.runner.cli_glue import CliHarnessGlue
from rsiplat.runner.engines import CodexHarness

os.environ["RSI_TURN_TIMEOUT_S"] = "0"
assert CliHarnessGlue().turn_timeout_s() is None, "TURN_TIMEOUT=0 must yield None"

os.environ["RSI_AGENT_GATE"] = "1"
os.environ["RSI_CODEX_COMPUTE_HINT"] = "0"
h = CodexHarness()
out0 = h._augment_prompt("base prompt only")
assert out0 == "base prompt only", out0
assert "FIRST tool actions" not in out0
assert "rsiplat lease request" not in out0

os.environ["RSI_CODEX_COMPUTE_HINT"] = "1"
out1 = h._augment_prompt("base prompt only")
assert "FIRST tool actions" in out1, out1
assert "rsiplat lease request" in out1, out1

# ENV_NAIL: explicit 0 must not become 1s; live dump helpers present
assert CliHarnessGlue._normalize_invoke_limit(0, fallback=600) is None
from rsiplat.runner import main as runner_main
assert hasattr(runner_main, "dump_worker_live_env")
assert hasattr(runner_main, "assert_timeout_nail_matches_glue")
assert hasattr(runner_main, "assert_pack1_nails_effective")
assert hasattr(runner_main, "live_env_stdout_line")
assert "WORKER_LIVE_ENV_JSON" in open(runner_main.__file__).read()
print("wheel-contract-ok")
"""


def _locate_wheel() -> Path:
    wheels = sorted(WHEELS_DIR.glob("rsiplat-*.whl"))
    assert wheels, f"no rsiplat-*.whl under {WHEELS_DIR}"
    assert len(wheels) == 1, f"expected one rsiplat wheel, found: {[w.name for w in wheels]}"
    return wheels[0]


def test_agent_runner_wheel_timeout_and_compute_hint(tmp_path: Path) -> None:
    wheel = _locate_wheel()
    target = tmp_path / "site"
    target.mkdir()
    install = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-cache-dir",
            "--target",
            str(target),
            str(wheel),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert install.returncode == 0, install.stdout + "\n" + install.stderr

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PYTHONHOME"}
    }
    env["PYTHONPATH"] = ""
    probe = subprocess.run(
        [sys.executable, "-c", PROBE, str(target), str(SRC_DIR)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        check=False,
    )
    assert probe.returncode == 0, probe.stdout + "\n" + probe.stderr
    assert "wheel-contract-ok" in probe.stdout


def test_agent_runner_wheel_filename_present() -> None:
    wheel = _locate_wheel()
    assert wheel.name.startswith("rsiplat-")
    assert wheel.stat().st_size > 50_000
