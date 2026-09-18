"""Backend adapters (the compatibility layer's concrete side).

``LocalProcessBackend``, ``DockerSiblingBackend``, the PJLab mocks
(``MockRjobBackend``, ``MockOpenSandboxBackend``), and the real
``RjobRlaunchBackend`` (``rjob_rlaunch``) are functional.

Scheduler stubs in ``stubs`` keep ``supports("lifecycle") is False`` so plan
compilation can refuse them without silent downgrade. Register the stub under
``rjob-stub`` when you need that refusal behavior explicitly.

Register new adapters with ``register("name", factory)`` or the
``rsiplat.backends`` entry-point group.
"""

from __future__ import annotations

from typing import Callable

from rsiplat.compute.backend import ComputeBackend
from rsiplat.compute.backends.docker import DockerSiblingBackend
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.backends.mock_pjlab import MockOpenSandboxBackend, MockRjobBackend
from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rsiplat.compute.backends.stubs import (
    ApptainerSlurmBackend,
    HarborSandboxBackend,
    KubernetesBackend,
    RjobRlaunchBackend as RjobRlaunchBackendStub,
    TrainingApiBackend,
)

_REGISTRY: dict[str, Callable[..., ComputeBackend]] = {
    "local": LocalProcessBackend,
    "docker": DockerSiblingBackend,
    "apptainer-slurm": ApptainerSlurmBackend,
    "rjob": RjobRlaunchBackend,
    "rjob-stub": RjobRlaunchBackendStub,
    "mock-rjob": MockRjobBackend,
    "mock-sandbox": MockOpenSandboxBackend,
    "k8s": KubernetesBackend,
    "harbor": HarborSandboxBackend,
    "training-api": TrainingApiBackend,
}


def register(name: str, factory: Callable[..., ComputeBackend]) -> None:
    _REGISTRY[name] = factory


def get_backend(name: str, **kw) -> ComputeBackend:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown backend {name!r}; known: {sorted(_REGISTRY)}") from None
    return factory(**kw)


def available() -> list[str]:
    return sorted(_REGISTRY)


__all__ = [
    "DockerSiblingBackend",
    "LocalProcessBackend",
    "MockOpenSandboxBackend",
    "MockRjobBackend",
    "RjobRlaunchBackend",
    "RjobRlaunchBackendStub",
    "available",
    "get_backend",
    "register",
]
