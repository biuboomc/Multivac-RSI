"""Agent-visible improvement-target discovery.

The core does not prescribe what an RSI must improve.  Compatibility adapters
register the objects they can expose; a human may leave the catalog open or
filter it to a fixed allow-list.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Iterable, Mapping


class TargetMode(str, enum.Enum):
    OPEN = "open"
    FIXED = "fixed"


@dataclass(frozen=True)
class TargetDescriptor:
    id: str
    kind: str = ""
    available: bool = True
    operations: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    meta: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TargetScope:
    mode: TargetMode = TargetMode.OPEN
    fixed_ids: tuple[str, ...] = ()

    def visible(self, targets: Iterable[TargetDescriptor]) -> tuple[TargetDescriptor, ...]:
        items = tuple(targets)
        if self.mode == TargetMode.OPEN:
            return tuple(t for t in items if t.available)
        allowed = set(self.fixed_ids)
        return tuple(t for t in items if t.available and t.id in allowed)


class TargetCatalog:
    """Small registry owned by a compatibility layer or an agent bootstrap."""

    def __init__(self, targets: Iterable[TargetDescriptor] = ()):
        self._targets: dict[str, TargetDescriptor] = {t.id: t for t in targets}

    def register(self, target: TargetDescriptor) -> None:
        self._targets[target.id] = target

    def describe(self, scope: TargetScope | None = None) -> tuple[TargetDescriptor, ...]:
        values = tuple(self._targets.values())
        return scope.visible(values) if scope else values


__all__ = ["TargetCatalog", "TargetDescriptor", "TargetMode", "TargetScope"]
