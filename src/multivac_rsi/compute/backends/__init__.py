"""Backend adapters (the compatibility layer's concrete side).

``LocalProcessBackend``, ``DockerSiblingBackend``, the PJLab mocks
(``MockRjobBackend``, ``MockOpenSandboxBackend``), and the real
``RjobRlaunchBackend`` (``rjob_rlaunch``) are functional. Only implemented
backends are registered; other schedulers are added as real adapters.

Register new adapters with ``register("name", factory)`` or the
``multivac_rsi.backends`` entry-point group.
"""

from __future__ import annotations

from typing import Callable

from multivac_rsi.compute.backend import ComputeBackend
from multivac_rsi.compute.backends.docker import DockerSiblingBackend
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.backends.mock_pjlab import MockOpenSandboxBackend, MockRjobBackend
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend

_REGISTRY: dict[str, Callable[..., ComputeBackend]] = {
    "local": LocalProcessBackend,
    "docker": DockerSiblingBackend,
    "rjob": RjobRlaunchBackend,
    "mock-rjob": MockRjobBackend,
    "mock-sandbox": MockOpenSandboxBackend,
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
    "available",
    "get_backend",
    "register",
]
