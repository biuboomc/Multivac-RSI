"""Detach and freeze JSON configuration without losing export compatibility."""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Mapping


def freeze_json(value: object) -> object:
    """Return a deep immutable snapshot; reject values JSON cannot represent."""
    def snapshot(item: object, active: set[int]) -> object:
        if item is None or isinstance(item, (str, bool, int)):
            return item
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("JSON configuration requires finite numbers")
            return item
        if isinstance(item, (Mapping, list, tuple)):
            identity = id(item)
            if identity in active:
                raise ValueError("JSON configuration must not contain cycles")
            active.add(identity)
            try:
                if isinstance(item, Mapping):
                    if any(not isinstance(key, str) for key in item):
                        raise ValueError("JSON configuration keys must be strings")
                    return MappingProxyType({key: snapshot(child, active) for key, child in item.items()})
                return tuple(snapshot(child, active) for child in item)
            finally:
                active.remove(identity)
        raise ValueError(f"unsupported JSON configuration value: {type(item).__name__}")

    return snapshot(value, set())


def thaw_json(value: object) -> object:
    """Export an independent JSON value from an immutable snapshot."""
    if isinstance(value, Mapping):
        return {key: thaw_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json(child) for child in value]
    return value
