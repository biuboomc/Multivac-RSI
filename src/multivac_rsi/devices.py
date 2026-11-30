"""Canonical public devices surface for ``multivac_rsi``.

Re-exports the device specification registry, host/unit capability checks, and
run-scoped ``scoped_device_specs`` context manager over ``multivac_rsi.compute.devices``.
"""
from __future__ import annotations

from multivac_rsi.compute.devices import (
    BUILTIN_DEVICE_SPECS,
    ENTRY_POINT_GROUP,
    KNOWN_DEVICES,
    DeviceRequirementError,
    DeviceSpec,
    detect_host_devices,
    get_device_spec,
    known_device_specs,
    kvm_available,
    register_device_spec,
    require_devices,
    scoped_device_specs,
    unregister_device_spec,
    validate_devices,
)

__all__ = [
    "BUILTIN_DEVICE_SPECS",
    "DeviceRequirementError",
    "DeviceSpec",
    "ENTRY_POINT_GROUP",
    "KNOWN_DEVICES",
    "detect_host_devices",
    "get_device_spec",
    "known_device_specs",
    "kvm_available",
    "register_device_spec",
    "require_devices",
    "scoped_device_specs",
    "unregister_device_spec",
    "validate_devices",
]
