"""When the controller goes without unwinding, what goes with it.

No Harbor here: this is the job runner's own lifetime, and it has to be tested
wherever the suite runs. The subprocess test is the one that matters -- the bug
it covers was invisible to every in-process assertion, because the exception
that swallowed the kill was raised only off the main thread.
"""
import os
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace
import time

import pytest

from multivac_rsi_evals_harbor.harbor_runtime import job_runner


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_the_group_is_killed_from_a_thread_which_is_where_the_watchdog_calls_from(monkeypatch):
    """This is where the watchdog calls from, and where a mishandled signal call hid the kill."""
    killed, exited = [], []
    monkeypatch.setattr(job_runner, "group_members", lambda *a, **k: [5151])
    monkeypatch.setattr(job_runner.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(job_runner.os, "_exit", lambda code: exited.append(code))
    thread = threading.Thread(target=job_runner.end_this_process_group,
                              kwargs={"member_grace_s": 0})
    thread.start()
    thread.join(10)
    assert killed == [(5151, signal.SIGTERM), (5151, signal.SIGKILL)] and exited == [143]


def test_the_stop_gives_the_job_a_bounded_chance_to_come_down_by_itself(monkeypatch):
    """Harbor deletes the environments it made when its coroutine is cancelled, if it can."""
    scheduled, killed, exited = [], [], []
    monkeypatch.setattr(job_runner, "group_members", lambda *a, **k: [5252])
    monkeypatch.setattr(job_runner.os, "kill", lambda pid, sig: killed.append(sig))
    monkeypatch.setattr(job_runner.os, "_exit", lambda code: exited.append(code))

    class Loop:
        def call_soon_threadsafe(self, call):
            scheduled.append(call)

    class Task:
        cancelled = False

        def cancel(self):
            Task.cancelled = True

    done = threading.Event()
    done.set()
    monkeypatch.setitem(job_runner._RUNNING, "loop", Loop())
    monkeypatch.setitem(job_runner._RUNNING, "task", Task())
    monkeypatch.setitem(job_runner._RUNNING, "done", done)
    thread = threading.Thread(target=job_runner.end_this_process_group,
                              kwargs={"grace_s": 5, "member_grace_s": 0})
    thread.start()
    thread.join(10)
    assert len(scheduled) == 1 and killed == [signal.SIGTERM, signal.SIGKILL] and exited == [143]
    scheduled[0]()
    assert Task.cancelled


def test_a_watchdog_is_started_when_the_controller_is_still_there(monkeypatch):
    """The ordinary case: a daemon thread, and no stop.

    The thread is a stub on purpose. A real one would outlive this test, and
    this test runner is itself reparented when the shell that launched it
    exits -- at which point a live watchdog would kill the whole run.
    """
    from types import SimpleNamespace
    ended, started = [], []

    class Thread:
        def __init__(self, target=None, name=None, daemon=None):
            started.append((name, daemon))

        def start(self):
            pass

    monkeypatch.setattr(job_runner, "end_this_process_group", lambda **kwargs: ended.append(kwargs))
    monkeypatch.setattr(job_runner.signal, "signal", lambda *args: None)
    monkeypatch.setattr(job_runner, "threading", SimpleNamespace(Thread=Thread))
    job_runner.die_with_the_controller(parent_pid=os.getppid(), interval_s=3600)
    assert ended == [] and started == [("parent-watchdog", True)]


def test_a_controller_already_gone_is_noticed_on_the_first_comparison(monkeypatch):
    """With the pid given, not read from getppid, a reparented runner does not watch init forever."""
    ended = []
    monkeypatch.setattr(job_runner, "end_this_process_group", lambda **kwargs: ended.append(kwargs))
    monkeypatch.setattr(job_runner.signal, "signal", lambda *args: None)
    reaped = subprocess.Popen(["true"])
    reaped.wait(timeout=10)
    thread = job_runner.die_with_the_controller(parent_pid=reaped.pid, interval_s=60)
    assert ended == [{"grace_s": 0.0}]
    # And no watchdog was left behind. It would have ticked after this test put
    # the real function back, and killed the whole test run's process group.
    assert thread is None


RUNNER = """
import os, subprocess, sys, time
from multivac_rsi_evals_harbor.harbor_runtime.job_runner import die_with_the_controller
child = subprocess.Popen(["sleep", "120"])
open(sys.argv[2], "w").write("%d %d" % (os.getpid(), child.pid))
die_with_the_controller(parent_pid=int(sys.argv[1]), interval_s=0.2, grace_s=0)
time.sleep(90)
"""

PARENT = """
import os, subprocess, sys, time
subprocess.Popen([sys.executable, sys.argv[1], str(os.getpid()), sys.argv[2]], start_new_session=True)
time.sleep(2)
os._exit(0)
"""


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="POSIX process groups")
def test_the_runner_and_its_children_go_when_the_controller_exits_without_unwinding(tmp_path):
    """The case this exists for: the controller os._exit()s, so nothing unwinds anywhere."""
    runner, parent, pids = tmp_path / "runner.py", tmp_path / "parent.py", tmp_path / "pids.txt"
    runner.write_text(RUNNER)
    parent.write_text(PARENT)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    subprocess.run([sys.executable, str(parent), str(runner), str(pids)], check=True, timeout=120, env=env)
    for _ in range(100):
        if pids.is_file() and len(pids.read_text().split()) == 2:
            break
        time.sleep(0.1)
    runner_pid, child_pid = (int(part) for part in pids.read_text().split())
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and (_alive(runner_pid) or _alive(child_pid)):
        time.sleep(0.2)
    # Before the fix the runner went and `sleep 120` -- what a trial would be --
    # stayed, which is precisely what the watchdog is for.
    assert not _alive(runner_pid), "the runner outlived its controller"
    assert not _alive(child_pid), "the runner's child outlived its controller"


def test_group_members_sees_the_children_and_never_this_process(tmp_path):
    """The kill signals members by pid, so this process must not be among them."""
    child = subprocess.Popen(["sleep", "30"])
    try:
        for _ in range(100):
            members = job_runner.group_members()
            if child.pid in members:
                break
            time.sleep(0.05)
        assert child.pid in members
        assert os.getpid() not in members
    finally:
        child.kill()
        child.wait(timeout=10)


def test_the_group_kill_is_two_stage_and_signals_members_not_itself(monkeypatch):
    """A single SIGTERM left anything that ignores it running."""
    signalled, slept, exited = [], [], []
    monkeypatch.setattr(job_runner, "group_members", lambda *a, **k: [4242, 4343])
    monkeypatch.setattr(job_runner.os, "kill", lambda pid, sig: signalled.append((pid, sig)))
    monkeypatch.setattr(job_runner.os, "_exit", lambda code: exited.append(code))
    job_runner.end_this_process_group(member_grace_s=7, sleep=slept.append)
    assert signalled == [(4242, signal.SIGTERM), (4343, signal.SIGTERM),
                         (4242, signal.SIGKILL), (4343, signal.SIGKILL)]
    assert slept == [7] and exited == [143]
    assert all(pid != os.getpid() for pid, _ in signalled)


def test_a_sigterm_lets_the_job_come_down_before_the_group_is_ended(monkeypatch):
    """The controller's own kill now waits, so the job can delete its environments."""
    graces = []
    started = threading.Event()

    class Thread:
        def __init__(self, target=None, args=(), name=None, daemon=None):
            self.target, self.args, self.name = target, args, name

        def start(self):
            graces.append(self.args)
            started.set()

    handlers = {}
    monkeypatch.setattr(job_runner.signal, "signal", lambda number, handler: handlers.setdefault(number, handler))
    monkeypatch.setattr(job_runner, "threading", SimpleNamespace(Thread=Thread))
    monkeypatch.setattr(job_runner, "controller_gone", lambda pid: False)
    job_runner.die_with_the_controller(parent_pid=os.getpid(), interval_s=3600, grace_s=42)
    # The watchdog's own thread was the first; the handler is what we want.
    handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert (42,) in graces


def test_the_controller_is_recognised_by_existing_not_by_being_the_parent():
    """A python reached through a wrapper that does not exec is not the controller's child."""
    assert not job_runner.controller_gone(os.getpid())
    assert not job_runner.controller_gone(os.getppid())
    reaped = subprocess.Popen(["true"])
    reaped.wait(timeout=10)
    assert job_runner.controller_gone(reaped.pid)
