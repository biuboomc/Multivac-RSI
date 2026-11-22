"""Test-only backends that declare capabilities but cannot run work.

Plan compilation must refuse such a backend for cycle compute instead of
silently falling back to another medium. These doubles exercise that refusal;
they are not registered platform backends.
"""
from __future__ import annotations

from multivac_rsi.compute.backend import Capabilities, NetworkMode


class DeclaredOnlyBackend:
    def __init__(self, capabilities: Capabilities):
        self._capabilities = capabilities

    def capabilities(self) -> Capabilities:
        return self._capabilities

    def supports(self, feature: str) -> bool:
        return feature in ("capabilities", "declare")


def declared_only(name: str) -> DeclaredOnlyBackend:
    return DeclaredOnlyBackend(Capabilities(
        name=name, max_gpu_per_lease=8, gpu_types=frozenset(),
        network_modes=frozenset({NetworkMode.NONE, NetworkMode.WHITELIST, NetworkMode.OPEN}),
        read_only_mounts=True, read_write_mounts=True, env_injection=True, sessions=True, exclusive=True,
        measures_gpu_time=True, measures_gpu_idle=False, may_queue=True, may_preempt=True, supports_pools=True))
