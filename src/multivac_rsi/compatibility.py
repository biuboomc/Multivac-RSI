"""Minimal compatibility-layer protocol.

The RSI core is deliberately small.  A compatibility layer advertises the
resources/targets it can expose and supplies a work container; domain-specific
tools and workflows are built by the agent during initialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Protocol

from multivac_rsi.compute.backend import Capabilities
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.targets import TargetCatalog, TargetDescriptor, TargetMode, TargetScope
from multivac_rsi.workcontainer import WorkContainer, WorkContainerSpec


@dataclass(frozen=True)
class CompatibilityView:
    backend: Capabilities
    targets: tuple[TargetDescriptor, ...] = ()
    features: frozenset[str] = frozenset()
    resources: Mapping[str, object] = field(default_factory=dict)


class CompatibilityLayer(Protocol):
    """What a concrete reality/compute adapter must provide."""

    def describe(self, scope: TargetScope | None = None) -> CompatibilityView: ...

    def open_work_container(self, spec: WorkContainerSpec | None = None) -> WorkContainer: ...


class ComputeCompatibilityLayer:
    """Reference adapter backed by the existing gateway and ComputeClient."""

    def __init__(self, compute: ComputeClient, backend: Capabilities,
                 targets: Iterable[TargetDescriptor] = (),
                 resources: Mapping[str, object] | None = None,
                 features: Iterable[str] = ()):
        self._compute = compute
        self._backend = backend
        self._catalog = TargetCatalog(targets)
        self._resources = dict(resources or {})
        self._features = frozenset(features)

    def describe(self, scope: TargetScope | None = None) -> CompatibilityView:
        scope = scope or TargetScope(TargetMode.OPEN)
        return CompatibilityView(
            backend=self._backend,
            targets=self._catalog.describe(scope),
            features=self._features,
            resources=dict(self._resources),
        )

    def open_work_container(self, spec: WorkContainerSpec | None = None) -> WorkContainer:
        return WorkContainer(self._compute, spec or WorkContainerSpec())


__all__ = ["CompatibilityLayer", "CompatibilityView", "ComputeCompatibilityLayer"]
