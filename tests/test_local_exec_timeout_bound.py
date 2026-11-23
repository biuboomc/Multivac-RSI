"""A local exec's timeout is a bound, and it ends what the command started.

notes/local-exec-timeout-unbounded-1123.md: ``subprocess.run(timeout=)`` killed
only the direct child -- a grandchild kept running past the "timed out"
result -- and then waited for that child without a bound, so a 60 s exec took
112 s (test_fixed_recipe_train_produces_weights_candidate, 0.055 s normally).
"""
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from multivac_rsi.compute.backend import Handle
from multivac_rsi.compute.backends.local import LocalProcessBackend, _Unit


@pytest.fixture
def unit(tmp_path):
    backend = LocalProcessBackend(tmp_path / "units")
    handle = Handle("local-timeout")
    (tmp_path / "units" / handle).mkdir(parents=True)
    backend._units[handle] = _Unit(dir=tmp_path / "units" / handle, created=time.monotonic())
    return backend, handle, tmp_path


def _alive(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
    except OSError:
        return False
    return state != "Z"


def _gone_within(pid, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="reads /proc")
def test_a_timeout_ends_the_commands_children_too(unit):
    backend, handle, tmp_path = unit
    record = tmp_path / "grandchild.pid"
    program = ("import subprocess,sys,time;"
               "child=subprocess.Popen(['sleep','60']);"
               f"open({str(record)!r},'w').write(str(child.pid));"
               "time.sleep(60)")
    started = time.monotonic()
    result = backend.exec(handle, [sys.executable, "-c", program], {}, 2)
    assert result.timed_out and result.exit_code == -9 and time.monotonic() - started < 15
    pid = int(record.read_text())
    try:
        assert _gone_within(pid, 5), "the command's child outlived the timeout"
    finally:
        if _alive(pid):
            os.kill(pid, signal.SIGKILL)


def test_a_command_the_kill_cannot_reach_is_left_and_said_not_waited_for(unit, monkeypatch):
    """Stands in for a process in uninterruptible sleep: the kill is made to reach nothing."""
    backend, handle, tmp_path = unit
    monkeypatch.setattr(LocalProcessBackend, "KILL_WAIT_S", 0.5, raising=False)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: None)
    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)
    record = tmp_path / "self.pid"
    program = f"import os,time;open({str(record)!r},'w').write(str(os.getpid()));time.sleep(30)"
    done = []
    worker = threading.Thread(target=lambda: done.append(
        backend.exec(handle, [sys.executable, "-c", program], {}, 1)), daemon=True)
    worker.start()
    worker.join(8)
    try:
        assert done, "the exec waited for a process its kill did not reach"
        result = done[0]
        assert result.timed_out and result.duration_s < 5
        assert "did not exit within" in result.stderr
    finally:
        if record.is_file():
            try:
                os.kill(int(record.read_text()), signal.SIGKILL)
            except OSError:
                pass


def test_a_command_gets_no_stdin(unit):
    backend, handle, _ = unit
    result = backend.exec(handle, [sys.executable, "-c", "import sys;print(repr(sys.stdin.read()))"], {}, 20)
    assert not result.timed_out and result.stdout.strip() == "''"


def test_an_ordinary_command_is_unchanged(unit):
    backend, handle, _ = unit
    result = backend.exec(handle, [sys.executable, "-c", "import sys;print('out');print('err',file=sys.stderr);sys.exit(3)"],
                          {}, 20)
    assert (result.exit_code, result.stdout, result.stderr, result.timed_out) == (3, "out\n", "err\n", False)


def test_a_missing_program_is_127(unit):
    backend, handle, _ = unit
    assert backend.exec(handle, ["/nonexistent/program"], {}, 5).exit_code == 127
