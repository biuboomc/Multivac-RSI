from __future__ import annotations

from rsiplat.recursive_runtime import (
    ComputeAdapterWorkerSpawner,
    RecursiveLevelSpec,
    RecursiveRunConfig,
    RecursiveWorkerCoordinator,
    load_recursive_config,
)


class _Adapter:
    def __init__(self):
        self.requests = []
        self.waits = []
        self.releases = []

    def provision(self, request):
        self.requests.append(dict(request))
        return f"h-{request['worker_id']}"

    def wait(self, handle, state, timeout_s):
        self.waits.append((handle, state, timeout_s))
        return state

    def release(self, handle):
        self.releases.append(handle)
        return {"handle": handle, "released": True}


def test_compute_adapter_worker_spawner_keeps_scheduler_details_out_of_recursive_runtime():
    adapter = _Adapter()
    spawner = ComputeAdapterWorkerSpawner(adapter, defaults={"cpu": 2, "mem_gb": 8})
    worker = spawner(RecursiveLevelSpec(
        level=1,
        worker_id="rsi-l1",
        image="custom:worker",
        resources={"gpu": 1, "timeout_s": 42},
    ))

    assert adapter.requests == [{
        "cpu": 2,
        "mem_gb": 8,
        "gpu": 1,
        "timeout_s": 42,
        "role": "worker",
        "level": 1,
        "worker_id": "rsi-l1",
        "harness": "codex",
        "image": "custom:worker",
    }]
    assert adapter.waits == [("h-rsi-l1", "READY", 42.0)]
    worker.stop()
    worker.stop()
    assert adapter.releases == ["h-rsi-l1"]


def test_recursive_config_preserves_per_level_resources():
    config = load_recursive_config({
        "schema_version": "rsiplat.recursive_run.v1",
        "config_id": "r",
        "levels": [{"level": 0, "worker_id": "root", "resources": {"cpu": 4}}],
    })
    assert config.levels[0].resources == {"cpu": 4}
    assert config.to_dict()["levels"][0]["resources"] == {"cpu": 4}


def test_recursive_coordinator_rolls_back_partial_launches():
    config = RecursiveRunConfig(
        config_id="r",
        levels=(
            RecursiveLevelSpec(level=0, worker_id="root"),
            RecursiveLevelSpec(level=1, worker_id="child"),
        ),
    )
    stopped = []

    class Worker:
        def __init__(self, level):
            self.level = level

        def stop(self):
            stopped.append(self.level)

    def spawn(spec):
        if spec.level == 1:
            raise RuntimeError("scheduler unavailable")
        return Worker(spec.level)

    coordinator = RecursiveWorkerCoordinator(config, spawn=spawn)
    try:
        coordinator.start()
    except RuntimeError as exc:
        assert str(exc) == "scheduler unavailable"
    else:
        raise AssertionError("partial launch should fail")
    assert stopped == [0]


def test_compute_adapter_worker_spawner_resume_preserves_level_identity():
    adapter = _Adapter()
    spawner = ComputeAdapterWorkerSpawner(adapter, defaults={"cpu": 2})
    worker = spawner.resume(
        RecursiveLevelSpec(level=1, worker_id="rsi-l1", resources={"gpu": 1}),
        state="scheduler-handle-1",
    )
    assert adapter.requests == [{
        "cpu": 2,
        "gpu": 1,
        "role": "worker",
        "level": 1,
        "worker_id": "rsi-l1",
        "harness": "codex",
        "resume": True,
        "resume_handle": "scheduler-handle-1",
    }]
    worker.stop()


def test_recursive_coordinator_resume_requires_explicit_spawner_support():
    config = RecursiveRunConfig(
        config_id="r",
        levels=(RecursiveLevelSpec(level=0, worker_id="root"),),
    )
    coordinator = RecursiveWorkerCoordinator(config, spawn=lambda _spec: object())
    try:
        coordinator.resume({0: "old-handle"})
    except RuntimeError as exc:
        assert "resume" in str(exc).lower()
    else:
        raise AssertionError("resume must not silently create a fresh worker")


def test_recursive_coordinator_resumes_levels_bottom_up_with_parent_safe_state():
    config = RecursiveRunConfig(
        config_id="r",
        levels=(
            RecursiveLevelSpec(level=0, worker_id="root"),
            RecursiveLevelSpec(level=1, worker_id="child"),
        ),
    )
    calls = []

    class Spawner:
        def __call__(self, spec):
            calls.append(("start", spec.level))
            return object()

        def resume(self, spec, state):
            calls.append(("resume", spec.level, state))
            return object()

    coordinator = RecursiveWorkerCoordinator(config, spawn=Spawner())
    coordinator.resume({0: "root-handle", 1: "child-handle"})
    assert calls == [("resume", 0, "root-handle"), ("resume", 1, "child-handle")]
