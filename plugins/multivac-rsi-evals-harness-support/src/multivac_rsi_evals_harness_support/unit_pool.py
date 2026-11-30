"""Shared container/VM unit lease pool and parallel sharded evaluation runner.

Provides scheduler-agnostic, benchmark-agnostic helpers for validating container
device leases, binding a Host-budgeted container host, acquiring/releasing a
pool of nested-container unit leases with rollback on partial failure, and
executing strided-sharded task batches across those units.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import math
from pathlib import PurePosixPath
from typing import Callable, Mapping, Sequence

CONTAINER_UNIT_KEYS = frozenset({"image", "cpu", "mem_gb", "wall_s", "ready_timeout_s", "max_leases"})
DEFAULT_UNIT_CONFIG: dict[str, object] = {
    "cpu": 4,
    "mem_gb": 16,
    "wall_s": 6 * 3600,
    "ready_timeout_s": 3600,
    "max_leases": 64,
}
DEFAULT_LEASE_WALL_MARGIN_S = 3600


def _validate_positive_number(value: object, *, label: str) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{label} must be positive")
    return value


def resolve_ready_timeout(
    container_compute: Mapping[str, object] | None,
    container_unit: Mapping[str, object] | None,
    *,
    defaults: Mapping[str, object] | None = None,
    subject: str = "evaluation",
) -> tuple[int | float, str]:
    """Resolve ``ready_timeout_s`` and its source across the 4-tier precedence."""
    if isinstance(container_unit, Mapping) and "ready_timeout_s" in container_unit:
        return (
            _validate_positive_number(
                container_unit["ready_timeout_s"],
                label=f"{subject} container_unit.ready_timeout_s",
            ),
            "container_unit",
        )
    options = container_compute.get("options") if isinstance(container_compute, Mapping) else None
    if isinstance(options, Mapping) and "ready_timeout_s" in options:
        return (
            _validate_positive_number(
                options["ready_timeout_s"],
                label=f"{subject} container_compute.options.ready_timeout_s",
            ),
            "container_compute.options",
        )
    if isinstance(defaults, Mapping) and "ready_timeout_s" in defaults:
        return (
            _validate_positive_number(
                defaults["ready_timeout_s"],
                label=f"{subject} container_unit.ready_timeout_s",
            ),
            "defaults",
        )
    return DEFAULT_UNIT_CONFIG["ready_timeout_s"], "unit_pool.default"


def container_unit_metadata(
    unit: Mapping[str, object],
    *,
    ready_timeout_source: str,
) -> dict[str, object]:
    """Return a secret-free summary of effective ``container_unit`` settings."""
    return {
        "ready_timeout_s": unit["ready_timeout_s"],
        "ready_timeout_source": str(ready_timeout_source),
        "wall_s": unit["wall_s"],
        "cpu": unit["cpu"],
        "mem_gb": unit["mem_gb"],
        "max_leases": unit["max_leases"],
    }


def container_device_config(
    container_compute,
    container_unit,
    *,
    subject: str = "evaluation",
    defaults: Mapping[str, object] | None = None,
    min_cpu: float | None = None,
    min_mem_gb: float | None = None,
    mem_fit_error: str | None = None,
    extra_host_data_dirs: Sequence[str] = (),
) -> tuple[dict[str, object], dict[str, object]]:
    """Validate a container device declaration ``{backend, options}`` and lease shape."""
    if (
        not isinstance(container_compute, Mapping)
        or not isinstance(container_compute.get("backend"), str)
        or not isinstance(container_compute.get("options", {}), Mapping)
    ):
        raise ValueError(f"{subject} container_compute must name the container device: {{backend, options}}")
    unit = dict(container_unit or {})
    if set(unit) - CONTAINER_UNIT_KEYS or not isinstance(unit.get("image"), str):
        raise ValueError(
            f"{subject} container_unit takes image, cpu, mem_gb, wall_s, ready_timeout_s, max_leases"
        )
    ready_timeout_s, _ = resolve_ready_timeout(
        container_compute, unit, defaults=defaults, subject=subject,
    )
    merged = {
        **DEFAULT_UNIT_CONFIG,
        **(dict(defaults) if defaults is not None else {}),
        **unit,
        "ready_timeout_s": ready_timeout_s,
    }
    for name in ("cpu", "mem_gb", "wall_s", "ready_timeout_s", "max_leases"):
        _validate_positive_number(merged[name], label=f"{subject} container_unit.{name}")
    if (min_cpu is not None and merged["cpu"] < min_cpu) or (
        min_mem_gb is not None and merged["mem_gb"] < min_mem_gb
    ):
        raise ValueError(mem_fit_error or f"{subject} task containers must fit inside container_unit")
    options = dict(container_compute.get("options", {}))
    if extra_host_data_dirs:
        data_dirs = list(options.get("host_data_dirs", ()))
        for entry in extra_host_data_dirs:
            posix = PurePosixPath(entry)
            if not any(posix.is_relative_to(existing) for existing in data_dirs):
                data_dirs.append(str(entry))
        options["host_data_dirs"] = data_dirs
    return {"backend": container_compute["backend"], "options": options}, merged


def create_container_backend(
    resolver,
    container_compute: Mapping[str, object],
    *,
    required_devices: Sequence[str] = ("container",),
    subject: str = "evaluation",
    where_suffix: str = "",
):
    """Create a compute backend through the resolver and verify its required devices."""
    from multivac_rsi.compute.devices import require_devices
    from multivac_rsi.compute.resolver import ComputeBackendResolver

    backend = (resolver or ComputeBackendResolver()).create(container_compute)
    caps = backend.capabilities()
    where = f"{subject} container_compute backend {caps.name!r}{where_suffix}"
    require_devices(tuple(required_devices), getattr(caps, "devices", frozenset()), where=where)
    return backend


def bind_container_host(
    context,
    backend,
    unit: Mapping[str, object],
    *,
    required_devices: Sequence[str] = ("container",),
    concurrency: int = 1,
    subdir: str = "container_host",
):
    """Create an evaluator Host on the container backend charged to the run's accounting."""
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.host import Host

    at_once = max(1, int(concurrency))
    task = context.package.task_spec
    roles = dict(task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER], devices=tuple(required_devices))
    task = replace(
        task,
        roles=roles,
        budget=replace(
            task.budget,
            lease_count=max(int(unit["max_leases"]), at_once),
            max_concurrent_leases=max(at_once, task.budget.max_concurrent_leases),
        ),
    )
    return Host.create(task, backend, context.host.run_dir / subdir, accounting_host=context.host)


@contextmanager
def container_lease(
    container_host,
    unit: Mapping[str, object],
    *,
    label: str = "unit",
    subject: str = "evaluation",
):
    """One lease on the container device and its nested-container handle, released on exit."""
    from multivac_rsi.compute.containers import LeaseContainers
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.compute.readiness import wait_compute_ready

    if container_host is None:
        raise RuntimeError(f"{subject} scorer has no container device bound")
    compute = container_host.host_compute()
    lease = compute.request(
        LeaseSpec(
            Role.WORKER,
            str(unit["image"]),
            int(unit["wall_s"]),
            cpu=unit["cpu"],
            mem_gb=unit["mem_gb"],
            label=label + "-containers",
        )
    )
    try:
        wait_compute_ready(compute, lease, unit["ready_timeout_s"])
        boxes = LeaseContainers.on_lease(compute, lease, label=label)
        try:
            yield compute, lease, boxes
        finally:
            boxes.close()
    finally:
        compute.release(lease)


@contextmanager
def container_leases(
    container_host,
    unit: Mapping[str, object],
    *,
    count: int,
    label: str = "unit",
    subject: str = "evaluation",
    lease_fn=None,
):
    """Acquire ``count`` container leases with ``ExitStack`` rollback on partial failure."""
    if type(count) is not int or count < 1:
        raise ValueError(f"{subject} concurrency must be a positive integer")
    acquire = container_lease if lease_fn is None else lease_fn
    with ExitStack() as stack:
        yield [
            stack.enter_context(
                acquire(container_host, unit, label=f"{label}-{index + 1}")
                if lease_fn is not None
                else container_lease(container_host, unit, label=f"{label}-{index + 1}", subject=subject)
            )
            for index in range(count)
        ]


class MergedRunner:
    """Aggregate counters and timings across multiple parallel unit runners."""

    _COUNTERS = (
        "records_written",
        "records_failed",
        "trajectories_written",
        "trajectories_failed",
        "trajectory_steps",
    )

    def __init__(self, runners):
        self.timings = [item for runner in runners for item in getattr(runner, "timings", ())]
        for name in self._COUNTERS:
            setattr(self, name, sum(int(getattr(runner, name, 0)) for runner in runners))


def evaluate_in_parallel(
    units,
    tasks,
    run_share: Callable[[object, list], Sequence],
    *,
    task_key: Callable[[object], object],
    subject: str = "evaluation",
    incomplete_error: Callable[[list], BaseException] | None = None,
):
    """Run strided task shards ``tasks[index::len(units)]`` across units in a thread pool."""
    units, tasks = list(units), list(tasks)
    if not units:
        raise ValueError(f"{subject} round has no task unit to run on")
    if len(units) == 1 or len(tasks) <= 1:
        return run_share(units[0], tasks)
    shares = [tasks[index :: len(units)] for index in range(len(units))]
    done: dict[object, object] = {}
    with ThreadPoolExecutor(max_workers=len(units)) as pool:
        busy = [
            (share, pool.submit(run_share, unit, share))
            for unit, share in zip(units, shares)
            if share
        ]
        for share, future in busy:
            for task, result in zip(share, future.result()):
                done[task_key(task)] = result
    missing = [task_key(task) for task in tasks if task_key(task) not in done]
    if missing:
        if incomplete_error is not None:
            raise incomplete_error(missing)
        raise ValueError(
            f"{subject} round is incomplete: no result for " + ", ".join(sorted(str(m) for m in missing))
        )
    return [done[task_key(task)] for task in tasks]


def concurrency_option(
    value: object,
    *,
    transport: Mapping[str, object] | None = None,
    forbid_shared_file: bool = False,
    max_concurrent_units: int | None = None,
    max_unit_cpu: int | float | None = None,
    max_unit_mem_gb: int | float | None = None,
    subject: str = "evaluation",
) -> int:
    """Validate requested unit concurrency against transport and unit limits."""
    if value is None:
        return 1
    if type(value) is not int or value < 1:
        raise ValueError(
            f"{subject} concurrency must be a positive integer: how many task units a round runs at once, 1 for one at a time"
        )
    if forbid_shared_file and transport is not None and dict(transport).get("delivery") == "shared_file":
        if value > 1:
            raise ValueError(
                f"an {subject} round with a shared-file endpoint runs one task unit at a time: the bridge is one lease's own mount"
            )
    if max_concurrent_units is not None and value > max_concurrent_units:
        if max_unit_cpu is not None and max_unit_mem_gb is not None:
            raise ValueError(
                f"{subject} concurrency is at most {max_concurrent_units} task units at once "
                f"({max_unit_cpu} CPU and {max_unit_mem_gb} GiB each, about {max_concurrent_units * max_unit_cpu} CPU in all)"
            )
        raise ValueError(f"{subject} concurrency is at most {max_concurrent_units} task units at once")
    return value


def lease_wall_requirement(
    tasks: Sequence,
    *,
    task_cost_fn: Callable[[object], int | float],
    setup_s: int = 0,
    concurrency: int = 1,
) -> tuple[int, int]:
    """Worst-case strided share wall time (plus ``setup_s``) and task count on that unit."""
    cost = [task_cost_fn(task) for task in tasks]
    shares = [cost[index::concurrency] for index in range(concurrency)]
    worst = max(range(len(shares)), key=lambda index: sum(shares[index]))
    return int(sum(shares[worst]) + setup_s), len(shares[worst])


def assert_lease_wall_fits(
    tasks: Sequence,
    *,
    task_cost_fn: Callable[[object], int | float],
    setup_s: int = 0,
    unit: Mapping[str, object],
    concurrency: int,
    margin_s: int = DEFAULT_LEASE_WALL_MARGIN_S,
    subject: str = "evaluation",
    detail_message: Callable[[int, int, int, int, int, int], str] | None = None,
) -> tuple[int, int]:
    """Refuse at launch a task profile whose worst-case share plus margin exceeds ``unit["wall_s"]``."""
    required, count = lease_wall_requirement(
        tasks, task_cost_fn=task_cost_fn, setup_s=setup_s, concurrency=concurrency
    )
    wall = int(unit["wall_s"])
    if required + margin_s > wall:
        if detail_message is not None:
            raise ValueError(detail_message(wall, count, len(tasks), concurrency, required, margin_s))
        raise ValueError(
            f"{subject} container_unit.wall_s {wall} s cannot hold worst-case share: "
            f"{count} of {len(tasks)} tasks on {concurrency} unit(s) need {required} s plus {margin_s} s margin"
        )
    return required, count


def assert_round_fits_its_units(
    unit: Mapping[str, object],
    concurrency: int,
    *,
    max_unit_cpu: int | float,
    max_unit_mem_gb: int | float,
    max_concurrent_units: int,
    subject: str = "evaluation",
) -> None:
    """Refuse a unit or concurrency value exceeding per-unit or round ceilings."""
    if unit["cpu"] > max_unit_cpu or unit["mem_gb"] > max_unit_mem_gb:
        raise ValueError(
            f"{subject} container_unit is at most {max_unit_cpu} CPU and {max_unit_mem_gb} GiB; "
            f"this one asks for {unit['cpu']} CPU and {unit['mem_gb']} GiB"
        )
    if concurrency > max_concurrent_units:
        raise ValueError(f"{subject} round is at most {max_concurrent_units} task units at once")


__all__ = [
    "CONTAINER_UNIT_KEYS",
    "DEFAULT_LEASE_WALL_MARGIN_S",
    "DEFAULT_UNIT_CONFIG",
    "MergedRunner",
    "assert_lease_wall_fits",
    "assert_round_fits_its_units",
    "bind_container_host",
    "concurrency_option",
    "container_device_config",
    "container_lease",
    "container_leases",
    "container_unit_metadata",
    "create_container_backend",
    "evaluate_in_parallel",
    "lease_wall_requirement",
    "resolve_ready_timeout",
]
