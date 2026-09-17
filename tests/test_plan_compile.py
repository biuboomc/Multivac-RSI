"""Phase 6 Iteration 8: logical cycle → physical ExecutionPlan compilation."""

from __future__ import annotations

from pathlib import Path

import pytest

from rsiplat.compute.backend import NetworkMode
from rsiplat.compute.backends.docker import DockerSiblingBackend
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.backends.stubs import (
    ApptainerSlurmBackend,
    KubernetesBackend,
    RjobRlaunchBackend,
)
from rsiplat.host import Host
from rsiplat.loop import InnerLoop
from rsiplat.plan_compile import (
    ExecutionMedium,
    LogicalCycleIntent,
    MediumUnsupportedError,
    PlanStepKind,
    backend_supports,
    compile_cycle_plan,
    normalize_medium,
)
from rsiplat.runner import HarnessExecutor, KernelCycleImprover

from conftest import make_task


def _local(tmp_path: Path) -> LocalProcessBackend:
    return LocalProcessBackend(tmp_path / "units")


def test_normalize_medium_aliases():
    assert normalize_medium("docker") == ExecutionMedium.DOCKER.value
    assert normalize_medium("rjob") == ExecutionMedium.RJOB.value
    assert normalize_medium("local") == ExecutionMedium.LOCAL.value
    with pytest.raises(MediumUnsupportedError):
        normalize_medium("quantum-cluster")


def test_stub_backends_refuse_lifecycle():
    """Stubs advertise Capabilities but honestly cannot provision/exec."""
    for stub in (RjobRlaunchBackend(), ApptainerSlurmBackend(), KubernetesBackend()):
        assert stub.capabilities().name
        assert backend_supports(stub, "capabilities") is True
        assert backend_supports(stub, "lifecycle") is False
        assert stub.supports("provision") is False


def test_local_and_docker_support_lifecycle(tmp_path: Path):
    local = _local(tmp_path)
    assert local.supports("lifecycle") is True
    # detect=False avoids probing the host docker binary in unit tests.
    docker = DockerSiblingBackend(detect=False, docker_bin=["docker"])
    assert docker.supports("lifecycle") is True


def test_local_plan_compiles(tmp_path: Path):
    plan = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="local"),
        [_local(tmp_path)],
    )
    assert plan.backend_id == "local-process"
    assert plan.medium == ExecutionMedium.LOCAL.value
    assert plan.kinds() == [
        "open_work",
        "execute_harness",
        "observe_checks",
        "reflect_improve",
        "persist_cycle",
    ]
    # Same-medium fusion markers on consecutive compute steps.
    assert plan.steps[0].fused_with_previous is False
    assert plan.steps[1].fused_with_previous is True
    assert plan.steps[2].fused_with_previous is True
    # Persist is host workplace, not the lease backend.
    assert plan.steps[-1].kind == PlanStepKind.PERSIST_CYCLE
    assert plan.steps[-1].medium == ExecutionMedium.HOST.value
    assert plan.steps[-1].artifact_ref == "workplace://.rsi/cycles.jsonl"
    assert all(s.backend_id == "local-process" for s in plan.steps if s.kind != PlanStepKind.PERSIST_CYCLE)


def test_docker_plan_when_docker_sibling(tmp_path: Path):
    docker = DockerSiblingBackend(detect=False, docker_bin=["docker"])
    plan = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="docker", image="rsiplat-agent-runner:full"),
        [docker],
    )
    assert plan.backend_id == "docker-sibling"
    assert plan.medium == ExecutionMedium.DOCKER.value
    assert "open_work" in plan.kinds()
    assert plan.steps[0].meta.get("image") == "rsiplat-agent-runner:full"


def test_refuse_rjob_when_stub_cannot(tmp_path: Path):
    with pytest.raises(MediumUnsupportedError) as ei:
        compile_cycle_plan(
            LogicalCycleIntent(preferred_medium="rjob"),
            [RjobRlaunchBackend(), _local(tmp_path)],
        )
    err = ei.value
    assert err.requested == ExecutionMedium.RJOB.value
    assert "lifecycle" in err.reason
    # Must not have silently chosen local.
    assert "local-process" not in str(err).split("unsupported:")[0]


def test_no_silent_downgrade_docker_to_local(tmp_path: Path):
    """Preferred docker with only local available → refuse, not swap."""
    with pytest.raises(MediumUnsupportedError) as ei:
        compile_cycle_plan(
            LogicalCycleIntent(preferred_medium="docker"),
            [_local(tmp_path)],
        )
    assert ei.value.requested == ExecutionMedium.DOCKER.value
    assert "not among available" in ei.value.reason


def test_opt_in_fallback_allows_substitution(tmp_path: Path):
    plan = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="rjob"),
        [RjobRlaunchBackend(), _local(tmp_path)],
        allow_fallback=True,
    )
    assert plan.backend_id == "local-process"


def test_network_requirement_refused(tmp_path: Path):
    """Local only offers OPEN; NONE must refuse clearly."""
    with pytest.raises(MediumUnsupportedError) as ei:
        compile_cycle_plan(
            LogicalCycleIntent(preferred_medium="local", network=NetworkMode.NONE),
            [_local(tmp_path)],
        )
    assert "network" in " ".join(ei.value.details)


def test_cross_medium_observe_inserts_transfer(tmp_path: Path):
    local = _local(tmp_path)
    docker = DockerSiblingBackend(detect=False, docker_bin=["docker"])
    plan = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="local", observe_medium="docker"),
        [local, docker],
    )
    kinds = plan.kinds()
    assert "transfer" in kinds
    transfer = next(s for s in plan.steps if s.kind == PlanStepKind.TRANSFER)
    assert transfer.artifact_ref == "artifact://cycle/last_execution"
    assert transfer.medium == ExecutionMedium.DOCKER.value


def test_human_confirm_step(tmp_path: Path):
    plan = compile_cycle_plan(
        LogicalCycleIntent(preferred_medium="local", human_confirm=True),
        [_local(tmp_path)],
    )
    assert plan.steps[0].kind == PlanStepKind.HUMAN_CONFIRM
    assert plan.steps[0].medium == ExecutionMedium.HUMAN.value


def test_host_compile_helper_then_innerloop(tmp_path: Path):
    """Thin Host helper: compile then run existing InnerLoop (no kernel rewrite)."""
    host = Host.create(make_task(strict=False, train_gpu=0), _local(tmp_path), tmp_path / "run")
    plan = host.compile_cycle_plan(LogicalCycleIntent(preferred_medium="local"))
    assert plan.backend_id == host.backend.capabilities().name

    improver = KernelCycleImprover(executor=HarnessExecutor("stub"))
    rep = InnerLoop(host, improver, max_steps=1).run()
    assert rep.steps == 1 and rep.errors == 0
    assert improver.last is not None
    assert improver.last.execution.status == "ok"
    # Compile + existing kernel path must not request HEVAL.
    assert improver.last.observation.meta.get("heval_requested", False) is False
    assert improver.last.improvement.meta.get("heval_requested", False) is False
    improver.stop()
    host.close()


def test_refuse_slurm_and_k8s_stubs(tmp_path: Path):
    for medium, stub in (
        ("slurm", ApptainerSlurmBackend()),
        ("k8s", KubernetesBackend()),
    ):
        with pytest.raises(MediumUnsupportedError) as ei:
            compile_cycle_plan(LogicalCycleIntent(preferred_medium=medium), [stub, _local(tmp_path)])
        assert "lifecycle" in ei.value.reason
