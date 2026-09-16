from __future__ import annotations

from rsiplat.initialization import InitializationResult
from rsiplat.image import DockerRuntime, ImageBuildRequest
from rsiplat.kernel import ThreeBlockKernel
from rsiplat.loop import InnerLoop
from rsiplat.targets import TargetDescriptor, TargetMode, TargetScope


def test_target_scope_open_and_fixed():
    targets = (
        TargetDescriptor("code", kind="algorithm"),
        TargetDescriptor("weights", kind="model", available=False),
    )
    assert [t.id for t in TargetScope(TargetMode.OPEN).visible(targets)] == ["code"]
    assert [t.id for t in TargetScope(TargetMode.FIXED, ("code",)).visible(targets)] == ["code"]


def test_three_block_kernel_passes_opaque_agent_owned_values(host):
    agent_context = host.agent_context()
    seen = []

    class Execute:
        def execute(self, ctx, plan):
            seen.append(("execute", plan))
            return {"run": plan}

    class Test:
        def test_observe(self, ctx, execution):
            seen.append(("test", execution))
            return {"ok": True, "execution": execution}

    class Improve:
        def reflect_improve(self, ctx, observation):
            seen.append(("improve", observation))
            return {"next": observation}

    result = ThreeBlockKernel(Execute(), Test(), Improve()).run_once(agent_context, {"step": 1})
    assert result.improvement["next"]["ok"] is True
    assert [x[0] for x in seen] == ["execute", "test", "improve"]


def test_host_can_bootstrap_agent_work_container(host):
    class Init:
        def initialize(self, ctx, work):
            assert work.ready
            res = work.exec(["python", "-c", "print('bootstrap-ok')"])
            assert res.ok and "bootstrap-ok" in res.stdout
            return InitializationResult(ready=True, state={"built": ["test"]})

    result = host.initialize_agent(
        Init(), targets=(TargetDescriptor("code", "algorithm"),), features=("image.build",)
    )
    assert result.ready
    assert host.agent_context().work is not None
    assert host.agent_context().compatibility is not None
    assert host.agent_context().compatibility.targets[0].id == "code"
    assert "image.build" in host.agent_context().compatibility.features


def test_inner_loop_runs_initializer_before_steps(host):
    events = []

    class Init:
        def initialize(self, ctx, work):
            events.append("init")
            return InitializationResult(ready=True)

    class Improver:
        def step(self, ctx, i):
            events.append("step")
            return False

    report = InnerLoop(host, Improver(), max_steps=1, initializer=Init()).run()
    assert report.stop_reason == "improver"
    assert events == ["init", "step"]


def test_docker_runtime_is_optional_and_never_mounts_host_paths():
    calls = []

    class Work:
        def exec(self, argv, **kw):
            calls.append((argv, kw))
            if argv[:3] == ["docker", "image", "inspect"]:
                return type("R", (), {"ok": True, "stdout": "repo@sha256:abc\n", "stderr": "", "exit_code": 0})()
            return type("R", (), {"ok": True, "stdout": "", "stderr": "", "exit_code": 0})()

    image = DockerRuntime(Work()).build(ImageBuildRequest(push=False))
    assert image.digest == "repo@sha256:abc"
    DockerRuntime(Work()).run(image, ["python", "-V"])
    assert all("-v" not in argv and "--volume" not in argv for argv, _ in calls)
    assert any("--network=none" in argv for argv, _ in calls)
