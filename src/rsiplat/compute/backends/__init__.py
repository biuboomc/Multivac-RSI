"""Backend adapters (the compatibility layer's concrete side).

Only ``LocalProcessBackend`` is functional. The others are typed stubs that
document what each scheduler must map onto the ``ComputeBackend`` protocol;
they raise ``NotImplementedError`` with the intended mapping so a future
adapter author starts from a checklist, not a blank file.

Register new adapters with ``register("name", factory)`` or the
``rsiplat.backends`` entry-point group.
"""

from __future__ import annotations

from typing import Callable

from rsiplat.compute.backend import ComputeBackend
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.backends.stubs import (
    ApptainerSlurmBackend,
    DockerSiblingBackend,
    HarborSandboxBackend,
    KubernetesBackend,
    RjobRlaunchBackend,
    TrainingApiBackend,
)

_REGISTRY: dict[str, Callable[..., ComputeBackend]] = {
    "local": LocalProcessBackend,
    "docker": DockerSiblingBackend,
    "apptainer-slurm": ApptainerSlurmBackend,
    "rjob": RjobRlaunchBackend,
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


__all__ = ["LocalProcessBackend", "available", "get_backend", "register"]
