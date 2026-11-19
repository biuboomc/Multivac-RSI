"""A task's own timeout bounds its setup, not only the steps after it.

Measured on 2026-11-19 by the 0-card overhead probe: the third task of the
practice split ran 1600 s and ended at ``task_setup_failed``, with
``task_timeout_s`` set to 900. The deadline was only read inside the step loop,
so everything between attaching to the VM and the first screenshot -- upstream
setup that downloads a file, opens an application or waits on a guest service
-- was bounded only by the Host's exec timeout, ``vm_ready_timeout_s +
task_timeout_s + 600``. Thirty such tasks in one arm is most of a day spent on
nothing, and the receipt would have called every one of them an agent error.
"""
import importlib
import signal
import time

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


loop = _module("unit_loop")


def test_a_call_that_runs_past_the_deadline_is_interrupted():
    started = time.monotonic()
    with pytest.raises(loop._SetupTimeout):
        with loop._bounded(1):
            time.sleep(30)
    assert time.monotonic() - started < 10, "the alarm did not fire"


def test_a_call_that_finishes_in_time_is_left_alone():
    with loop._bounded(30):
        value = sum(range(100))
    assert value == 4950


def test_the_alarm_and_the_previous_handler_are_put_back():
    """A bound that leaked its alarm would fire in the middle of a later step."""
    def mine(signum, frame):
        raise AssertionError("not called")

    previous = signal.signal(signal.SIGALRM, mine)
    try:
        with loop._bounded(30):
            pass
        assert signal.getsignal(signal.SIGALRM) is mine
        # Nothing pending: sleeping past the bound we asked for is quiet.
        time.sleep(0.2)
    finally:
        signal.signal(signal.SIGALRM, previous)


def test_a_deadline_already_passed_still_bounds_rather_than_disabling_the_alarm():
    """``signal.alarm(0)`` cancels; a non-positive remaining must not do that."""
    with pytest.raises(loop._SetupTimeout):
        with loop._bounded(-5):
            time.sleep(30)


def test_the_setup_timeout_is_its_own_error_category():
    """A setup that ran out of time is a different fact from one that raised."""
    import inspect

    source = inspect.getsource(loop.run)
    assert 'task_setup_timeout_s' in source
    assert 'raise LoopError("task_setup_timeout")' in source
    assert 'raise LoopError("task_setup_failed")' in source


def test_the_setup_gets_its_own_bound_and_not_the_whole_tasks():
    """An hour for fifty steps is not an hour for a setup that cannot finish.

    Measured: with no egress a task whose setup downloads a file hangs for
    whatever bound it is given. Under the task bound that is now 3600 s per
    unreachable task; under its own it is 300 s.
    """
    import inspect

    from examples.task_packages.osworld_harness.adapters import runner as runner_module

    source = inspect.getsource(loop.run)
    assert "min(deadline - time.monotonic()," in source
    settings = runner_module.RunnerSettings(
        vm_image="registry.example/vm@sha256:" + "b" * 64,
        env_image="registry.example/env@sha256:" + "c" * 64,
        path_to_vm="/data/vms/Ubuntu.qcow2")
    assert settings.task_setup_timeout_s == 300
    with pytest.raises(ValueError, match="cannot exceed task_timeout_s"):
        runner_module.RunnerSettings(
            vm_image="registry.example/vm@sha256:" + "b" * 64,
            env_image="registry.example/env@sha256:" + "c" * 64,
            path_to_vm="/data/vms/Ubuntu.qcow2",
            task_timeout_s=120, task_setup_timeout_s=300)
