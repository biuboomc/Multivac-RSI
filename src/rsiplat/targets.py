"""Agent-visible improvement-target discovery.

The core does not prescribe what an RSI must improve.  Compatibility adapters
register the objects they can expose; a human may leave the catalog open or
filter it to a fixed allow-list.

``TargetDescriptor`` carries only the capability fields a cycle needs:

* ``observable`` — can the agent inspect / observe the target?
* ``mutable`` — can the agent modify it this cycle?
* ``available`` — adapter-level presence flag (registered but currently offline)
* ``requires`` — resource keys that must be present for the target to be viable
* ``operations`` — supported operations (free-form strings from the adapter)

Kinds (``kind``) are free-form adapter labels, **not** a hardcoded enum.
Code, weights, harness, prompt, data, tests, scheduling, and the RSI process
itself all register through the compatibility layer the same way.

``FIXED`` mode is only an allow-list filter over the same ``OPEN`` catalog.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Iterable, Mapping


class TargetMode(str, enum.Enum):
    OPEN = "open"
    FIXED = "fixed"


def _resource_keys(available_resources: Iterable[str] | Mapping[str, object] | None) -> frozenset[str]:
    """Normalize a resource map or key list into a frozenset of key names."""
    if available_resources is None:
        return frozenset()
    if isinstance(available_resources, Mapping):
        return frozenset(str(k) for k in available_resources.keys())
    return frozenset(str(k) for k in available_resources)


@dataclass(frozen=True)
class TargetDescriptor:
    """Capability description of one improvement target.

    Additive and backward-compatible: callers that only pass ``id`` / ``kind``
    still construct a viable, observable, mutable target with no requirements.
    """

    id: str
    kind: str = ""
    available: bool = True
    observable: bool = True
    mutable: bool = True
    operations: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    meta: Mapping[str, object] = field(default_factory=dict)

    def resources_satisfied(
        self,
        available_resources: Iterable[str] | Mapping[str, object] | None = None,
    ) -> bool:
        """Return True when every ``requires`` key is present (or requires is empty).

        When ``available_resources`` is ``None``, an empty requirement set is
        treated as satisfied; a non-empty ``requires`` is **not** satisfied
        (unknown resource availability must not silently green-light a target).
        """
        if not self.requires:
            return True
        if available_resources is None:
            return False
        present = _resource_keys(available_resources)
        return all(str(r) in present for r in self.requires)

    def is_viable(
        self,
        *,
        available_resources: Iterable[str] | Mapping[str, object] | None = None,
        require_observable: bool = False,
        require_mutable: bool = True,
        require_operations: Iterable[str] | None = None,
    ) -> bool:
        """Whether this target is usable for a cycle under the given constraints.

        Defaults prefer mutable targets (the loop improves something).  Set
        ``require_observable=True`` when the cycle must also be able to inspect
        the target.  ``require_operations`` demands every listed op is in
        ``operations`` (empty / None means no op filter).
        """
        if not self.available:
            return False
        if require_observable and not self.observable:
            return False
        if require_mutable and not self.mutable:
            return False
        if not self.resources_satisfied(available_resources):
            return False
        if require_operations:
            have = set(self.operations)
            if not all(op in have for op in require_operations):
                return False
        return True


@dataclass(frozen=True)
class TargetScope:
    """Human filter over an OPEN catalog.

    ``OPEN`` keeps available targets.  ``FIXED`` intersects with ``fixed_ids``.
    Capability / resource viability is applied separately via
    :func:`select_viable_targets`.
    """

    mode: TargetMode = TargetMode.OPEN
    fixed_ids: tuple[str, ...] = ()

    def visible(self, targets: Iterable[TargetDescriptor]) -> tuple[TargetDescriptor, ...]:
        items = tuple(targets)
        if self.mode == TargetMode.OPEN:
            return tuple(t for t in items if t.available)
        allowed = set(self.fixed_ids)
        return tuple(t for t in items if t.available and t.id in allowed)


def select_viable_targets(
    targets: Iterable[TargetDescriptor],
    *,
    scope: TargetScope | None = None,
    available_resources: Iterable[str] | Mapping[str, object] | None = None,
    require_observable: bool = False,
    require_mutable: bool = True,
    require_operations: Iterable[str] | None = None,
) -> tuple[TargetDescriptor, ...]:
    """Filter catalog → optional scope → capability/resource viability.

    Typical cycle selection::

        viable = select_viable_targets(
            catalog.describe(),
            scope=TargetScope(TargetMode.FIXED, ("code", "harness")),
            available_resources=compat.resources,
        )
    """
    items = tuple(targets)
    if scope is not None:
        items = scope.visible(items)
    else:
        items = tuple(t for t in items if t.available)
    return tuple(
        t
        for t in items
        if t.is_viable(
            available_resources=available_resources,
            require_observable=require_observable,
            require_mutable=require_mutable,
            require_operations=require_operations,
        )
    )


def pick_selected_target(
    targets: Iterable[TargetDescriptor],
    *,
    scope: TargetScope | None = None,
    available_resources: Iterable[str] | Mapping[str, object] | None = None,
) -> TargetDescriptor | None:
    """Deterministic first viable mutable target, or ``None``.

    Used by planners to stamp ``ImprovementPlan.meta["selected_target"]``
    without an LLM / HEVAL call.
    """
    viable = select_viable_targets(
        targets,
        scope=scope,
        available_resources=available_resources,
        require_mutable=True,
    )
    return viable[0] if viable else None


class TargetCatalog:
    """Small registry owned by a compatibility layer or an agent bootstrap."""

    def __init__(self, targets: Iterable[TargetDescriptor] = ()):
        self._targets: dict[str, TargetDescriptor] = {t.id: t for t in targets}

    def register(self, target: TargetDescriptor) -> None:
        self._targets[target.id] = target

    def describe(self, scope: TargetScope | None = None) -> tuple[TargetDescriptor, ...]:
        values = tuple(self._targets.values())
        return scope.visible(values) if scope else values

    def viable(
        self,
        scope: TargetScope | None = None,
        *,
        available_resources: Iterable[str] | Mapping[str, object] | None = None,
        require_observable: bool = False,
        require_mutable: bool = True,
        require_operations: Iterable[str] | None = None,
    ) -> tuple[TargetDescriptor, ...]:
        """Convenience: ``select_viable_targets`` over this catalog."""
        return select_viable_targets(
            self.describe(),
            scope=scope,
            available_resources=available_resources,
            require_observable=require_observable,
            require_mutable=require_mutable,
            require_operations=require_operations,
        )


__all__ = [
    "TargetCatalog",
    "TargetDescriptor",
    "TargetMode",
    "TargetScope",
    "pick_selected_target",
    "select_viable_targets",
]
