"""Plan B: a round runs its tasks over several task units of the same shape.

One OSWorld task holds a nested VM and a loop container beside it, and the
container device's CPU and memory bounds are per unit, so running four tasks at
once is four units -- not one larger one. The user's sizing: 8 CPU and 16 GiB
per unit, at most four at a time, formal runs at four and smoke runs and tests
at one.

What these tests hold is the part that can go wrong quietly: the order of the
results, which is the task set's and not the order they finished; that every
lease is released even when a later one cannot be had; that a share which fails
fails the round rather than producing an aggregate over the tasks that
happened to finish; and that a transport which cannot serve more than one unit
says so before anything is leased.
"""
import importlib
import threading

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


evaluation = _module("evaluation")
runner_module = _module("runner")

TCP = {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits"}
SHARED = {**TCP, "delivery": "shared_file"}


class FakeTask:
    """What ``task_record_dirname`` reads to name a task's directory."""

    def __init__(self, task_id, category="os"):
        self.task_id, self.category = task_id, category


def result_for(task):
    return runner_module.TaskResult(category=task.category, task_id=task.task_id, score=1.0,
                                    scored=True, steps=1, elapsed_s=0.1)


class SlowRunner:
    """Finishes its share after a delay, so completion order is not task order."""

    def __init__(self, delay=0.0, raises=None, drop=0):
        self.delay, self.raises, self.drop = delay, raises, drop
        self.shares = []
        self.timings = [{"task_s": 1.0}]
        self.records_written = 1
        self.records_failed = 0
        self.trajectories_written = 2
        self.trajectories_failed = 0
        self.trajectory_steps = 7

    def evaluate(self, harness, tasks, endpoint, *, record_dir=None, **extra):
        self.shares.append(list(tasks))
        if self.delay:
            threading.Event().wait(self.delay)
        if self.raises is not None:
            raise self.raises
        tasks = list(tasks)
        return [result_for(task) for task in tasks[self.drop:]]


# ------------------------------------------------------------------- the degree
def test_the_default_is_one_unit_at_a_time():
    assert evaluation.concurrency_option(None, transport=TCP) == 1


def test_a_configuration_can_ask_for_four():
    assert evaluation.concurrency_option(4, transport=TCP) == 4


@pytest.mark.parametrize("value", [0, -1, "4", 1.5, True])
def test_a_degree_that_is_not_a_count_is_refused(value):
    with pytest.raises(ValueError, match="concurrency must be a positive integer"):
        evaluation.concurrency_option(value, transport=TCP)


def test_a_shared_file_endpoint_runs_one_unit_at_a_time():
    """The bridge is one lease's own mount, so a second unit has nothing to read."""
    assert evaluation.concurrency_option(1, transport=SHARED) == 1
    with pytest.raises(ValueError, match="one task unit at a time"):
        evaluation.concurrency_option(2, transport=SHARED)


# -------------------------------------------------------------------- the leases
def test_every_lease_is_released_when_a_later_one_cannot_be_had(monkeypatch):
    """Three asked for, the third refused: the first two must not be left held."""
    import contextlib

    held, released = [], []

    @contextlib.contextmanager
    def one(container_host, unit, *, label="osworld"):
        if len(held) == 2:
            raise RuntimeError("no capacity")
        held.append(label)
        try:
            yield ("compute", label, "boxes")
        finally:
            released.append(label)

    monkeypatch.setattr(evaluation, "container_lease", one)
    with pytest.raises(RuntimeError, match="no capacity"):
        with evaluation.container_leases(object(), {"image": "i"}, count=3):
            raise AssertionError("the body should not run")
    assert len(held) == 2 and sorted(released) == sorted(held)


def test_the_leases_arrive_as_a_list_of_units(monkeypatch):
    import contextlib

    @contextlib.contextmanager
    def one(container_host, unit, *, label="osworld"):
        yield ("compute", label, "boxes")

    monkeypatch.setattr(evaluation, "container_lease", one)
    with evaluation.container_leases(object(), {"image": "i"}, count=4, label="round") as leases:
        assert [lease for _, lease, _ in leases] == ["round-1", "round-2", "round-3", "round-4"]


@pytest.mark.parametrize("count", [0, -1, "2"])
def test_a_round_leases_at_least_one_unit(count):
    with pytest.raises(ValueError, match="concurrency must be a positive integer"):
        with evaluation.container_leases(object(), {"image": "i"}, count=count):
            pass


# ------------------------------------------------------------------ the dispatch
def test_the_results_come_back_in_the_task_sets_order_not_the_finishing_order():
    """The aggregate is over positions, so an order that drifts is a wrong score."""
    tasks = [FakeTask("t%d" % index) for index in range(6)]
    # The first runner is slow, so the second finishes first.
    runners = [SlowRunner(delay=0.3), SlowRunner()]
    results = evaluation.evaluate_in_parallel(runners, "harness", tasks, "endpoint")
    assert [item.task_id for item in results] == [task.task_id for task in tasks]
    # Round robin: every task once, and the shares are disjoint.
    assert [task.task_id for task in runners[0].shares[0]] == ["t0", "t2", "t4"]
    assert [task.task_id for task in runners[1].shares[0]] == ["t1", "t3", "t5"]


def test_one_runner_is_asked_exactly_as_it_was_before():
    tasks = [FakeTask("t%d" % index) for index in range(3)]
    one = SlowRunner()
    results = evaluation.evaluate_in_parallel([one], "harness", tasks, "endpoint")
    assert len(one.shares) == 1 and one.shares[0] == tasks
    assert [item.task_id for item in results] == ["t0", "t1", "t2"]


def test_a_share_that_fails_fails_the_round():
    """A round missing some of its tasks is not the measurement the protocol names."""
    tasks = [FakeTask("t%d" % index) for index in range(4)]
    runners = [SlowRunner(), SlowRunner(raises=RuntimeError("unit died"))]
    with pytest.raises(RuntimeError, match="unit died"):
        evaluation.evaluate_in_parallel(runners, "harness", tasks, "endpoint")


def test_a_share_that_returns_too_few_results_is_refused():
    """A runner that silently dropped a task would shrink the denominator."""
    tasks = [FakeTask("t%d" % index) for index in range(4)]
    runners = [SlowRunner(), SlowRunner(drop=1)]
    with pytest.raises(runner_module.OsWorldRunnerError, match="osworld_round_incomplete"):
        evaluation.evaluate_in_parallel(runners, "harness", tasks, "endpoint")


def test_a_trajectory_root_is_passed_only_when_there_is_one():
    """An evaluator that exports nothing calls evaluate as it always did."""
    seen = {}

    class Strict:
        timings = ()

        def evaluate(self, harness, tasks, endpoint, *, record_dir=None):
            seen["called"] = True
            return [result_for(task) for task in tasks]

    tasks = [FakeTask("t0")]
    evaluation.evaluate_in_parallel([Strict()], "harness", tasks, "endpoint")
    assert seen["called"]


# ------------------------------------------------------------------- the counters
def test_a_rounds_counters_are_the_sum_of_its_units():
    merged = evaluation.MergedRunner([SlowRunner(), SlowRunner(), SlowRunner()])
    assert merged.records_written == 3
    assert merged.trajectories_written == 6
    assert merged.trajectory_steps == 21
    assert merged.records_failed == 0 and merged.trajectories_failed == 0
    assert merged.timings == [{"task_s": 1.0}] * 3


def test_a_runner_without_the_counters_is_read_as_zero():
    class Bare:
        pass

    merged = evaluation.MergedRunner([Bare()])
    assert merged.records_written == 0 and merged.timings == []
