"""Agent work-container abstraction.

The platform supplies a work container through the compatibility layer.  It
does not decide what the agent stores in it or which workflow it builds.  The
class below is a small adapter over the existing ``ComputeClient`` so the
same agent bootstrap code can run on a local process, a container scheduler,
or a remote execution API.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import ExecResult, LeaseId, LeaseReceipt, LeaseSpec, LeaseState, Role


@dataclass(frozen=True)
class WorkContainerSpec:
    """Minimal resource request for the agent's supplied work environment."""

    # WORKER has no implicit host/archive mounts in the strict policy table;
    # it is the safest default for an agent-owned work environment.
    role: Role = Role.WORKER
    # LocalProcessBackend ignores the image string; DockerSiblingBackend uses it
    # (prefer RSI_RUNNER_IMAGE / multivac-rsi-agent-runner:full on a real Docker host).
    image: str = "multivac-rsi-agent-runner:dev"
    timeout_s: int = 3600
    cpu: float = 1.0
    mem_gb: int = 4
    disk_gb: int = 10
    gpu: int = 0
    label: str = "agent-work"


class WorkContainer:
    """A managed work unit; credentials and backend handles remain hidden."""

    def __init__(self, compute: ComputeClient, spec: WorkContainerSpec):
        self._compute = compute
        self.spec = spec
        self._lease: LeaseId | None = None
        self._receipt: LeaseReceipt | None = None

    @property
    def lease_id(self) -> LeaseId | None:
        """Opaque lease id, exposed only for diagnostics and never a backend handle."""

        return self._lease

    @property
    def ready(self) -> bool:
        return self._lease is not None and self._compute.state(self._lease) in {
            LeaseState.READY,
            LeaseState.RUNNING,
        }

    def start(self) -> "WorkContainer":
        if self._lease is not None:
            return self
        self._lease = self._compute.request(
            LeaseSpec(
                role=self.spec.role,
                image=self.spec.image,
                timeout_s=self.spec.timeout_s,
                cpu=self.spec.cpu,
                mem_gb=self.spec.mem_gb,
                disk_gb=self.spec.disk_gb,
                gpu=self.spec.gpu,
                label=self.spec.label,
            )
        )
        state = self._compute.wait(self._lease, "READY", self.spec.timeout_s)
        if state not in (LeaseState.READY, LeaseState.RUNNING):
            raise RuntimeError(f"agent work container did not become READY: {state.value}")
        return self

    def exec(self, argv: list[str], *, timeout_s: int | None = None,
             env: Mapping[str, str] | None = None) -> ExecResult:
        if self._lease is None:
            raise RuntimeError("work container is not started")
        return self._compute.exec(self._lease, argv, timeout_s or self.spec.timeout_s, env)

    def put(self, src: ArtifactRef | str | Path, dst: str) -> None:
        if self._lease is None:
            raise RuntimeError("work container is not started")
        self._compute.put(self._lease, src, dst)

    def get(self, src: str) -> ArtifactRef:
        if self._lease is None:
            raise RuntimeError("work container is not started")
        return self._compute.get(self._lease, src)

    def logs(self, since: float | None = None) -> Iterator[str]:
        if self._lease is None:
            return iter(())
        return self._compute.logs(self._lease, since)

    def close(self) -> LeaseReceipt | None:
        if self._lease is None:
            return self._receipt
        self._receipt = self._compute.release(self._lease)
        self._lease = None
        return self._receipt

    def __enter__(self) -> "WorkContainer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()


@contextmanager
def managed_work_container(compute: ComputeClient, spec: WorkContainerSpec) -> Iterator[WorkContainer]:
    container = WorkContainer(compute, spec)
    try:
        yield container.start()
    finally:
        container.close()


__all__ = ["WorkContainer", "WorkContainerSpec", "managed_work_container"]
