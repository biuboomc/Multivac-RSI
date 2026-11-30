"""Named devices a compute unit can offer, and how a requirement is matched.

A device here is a capability of the *unit* a backend starts (or of the Host
itself), not of the scheduler: ``kvm`` means a unit can run a hardware-
accelerated virtual machine; ``container`` means a unit carries a container
daemon that the ``compute.container.*`` device capabilities drive; ``egl``
means a unit can render off-screen on its GPU through EGL.

* A backend declares what it offers in ``Capabilities.devices``.  Backends
  running on this machine (``local``, ``docker``) detect local host devices; a
  remote scheduler's backend declares it from its configuration, because only
  the deployment knows what its pools expose.
* A task role requires devices with ``RolePolicySpec.devices``.  The gateway
  refuses a role whose devices its backend does not offer when it is built --
  before any lease, model call or container exists -- and refuses each lease
  the same way through ``Capabilities.unsupported``.
* A Host-side evaluator that needs a device on the control host itself checks
  it with :func:`require_devices` against :func:`detect_host_devices`.
* Additional device specifications can be registered programmatically via
  :func:`register_device_spec` or discovered dynamically from the
  ``multivac_rsi.devices`` entry-point group.
"""
from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

ENTRY_POINT_GROUP = "multivac_rsi.devices"
_MAX_DEVICE_NAME_LEN = 64
_DEVICE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*(?:[.:/][a-z0-9][a-z0-9_-]*)*$")


@dataclass(frozen=True)
class DeviceSpec:
    """Specification for a named device capability a unit or host can offer.

    Host detection via :func:`detect_host_devices` is fail-closed:

    * The built-in ``kvm`` spec uses :func:`kvm_available`.
    * If only ``host_device_node`` is set, the device node must exist as a
      read-write character or block device.
    * If only ``detector`` is set, ``detector()`` must return truthy without
      raising.
    * If both ``host_device_node`` and ``detector`` are set, both checks must
      pass.
    * If neither is set (e.g. a remote/RPC-only device), local host detection
      reports the device as absent.
    """

    name: str
    description: str
    category: str = "generic"
    host_device_node: str | None = None
    detector: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or len(self.name) > _MAX_DEVICE_NAME_LEN:
            raise ValueError(f"invalid device name {self.name!r}")
        if not _DEVICE_NAME_RE.fullmatch(self.name):
            raise ValueError(f"invalid device name {self.name!r}")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("device description must be a non-empty string")
        object.__setattr__(self, "description", self.description.strip())
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("device category must be a non-empty string")
        object.__setattr__(self, "category", self.category.strip())
        if self.host_device_node is not None:
            if not isinstance(self.host_device_node, str):
                raise ValueError("host_device_node must be a string")
            if (
                not self.host_device_node.startswith("/dev/")
                or self.host_device_node == "/dev/"
                or ".." in Path(self.host_device_node).parts
                or "\x00" in self.host_device_node
                or any(ch.isspace() for ch in self.host_device_node)
            ):
                raise ValueError(
                    f"invalid host_device_node {self.host_device_node!r}: must start with '/dev/' without '..'"
                )
        if self.detector is not None and not callable(self.detector):
            raise TypeError("device detector must be callable")


BUILTIN_DEVICE_SPECS: MappingProxyType[str, DeviceSpec] = MappingProxyType({
    "kvm": DeviceSpec(
        name="kvm",
        description="hardware virtualization (/dev/kvm) usable inside the unit",
        category="virtualization",
        host_device_node="/dev/kvm",
    ),
    "container": DeviceSpec(
        name="container",
        description="a container daemon inside the unit, driven by compute.container.* capabilities",
        category="container",
    ),
    "egl": DeviceSpec(
        name="egl",
        description="a GPU usable for headless OpenGL through EGL inside the unit (off-screen rendering)",
        category="graphics",
    ),
})

_REGISTERED_SPECS: dict[str, DeviceSpec] = {}
_SCOPED_DEVICE_SPECS: ContextVar[Mapping[str, DeviceSpec] | None] = ContextVar("_SCOPED_DEVICE_SPECS", default=None)


def register_device_spec(spec: DeviceSpec, *, replace: bool = False) -> DeviceSpec:
    """Register a non-builtin :class:`DeviceSpec` for the current process."""
    if not isinstance(spec, DeviceSpec):
        raise TypeError("spec must be a DeviceSpec")
    if spec.name in BUILTIN_DEVICE_SPECS:
        raise ValueError(f"cannot override built-in device {spec.name!r}")
    if spec.name in _REGISTERED_SPECS and not replace:
        raise ValueError(f"device {spec.name!r} is already registered")
    _REGISTERED_SPECS[spec.name] = spec
    return spec


def unregister_device_spec(name: str) -> None:
    """Remove a programmatically registered :class:`DeviceSpec`."""
    if name in BUILTIN_DEVICE_SPECS:
        raise ValueError(f"cannot unregister built-in device {name!r}")
    if name not in _REGISTERED_SPECS:
        raise KeyError(f"unknown registered device {name!r}")
    del _REGISTERED_SPECS[name]


def _discovered_device_entry_points() -> dict[str, Any]:
    """Read and validate ``multivac_rsi.devices`` entry-point metadata without loading."""
    from multivac_rsi.plugin_reference import installed

    discovered: dict[str, Any] = {}
    for entry in sorted(installed(ENTRY_POINT_GROUP), key=lambda item: str(getattr(item, "name", ""))):
        raw_name = getattr(entry, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{ENTRY_POINT_GROUP} registers a device with no name")
        name = raw_name.strip()
        if name in BUILTIN_DEVICE_SPECS:
            raise ValueError(f"{ENTRY_POINT_GROUP} registers {name!r}, which shadows a built-in device")
        if name in discovered:
            raise ValueError(f"{ENTRY_POINT_GROUP} registers device {name!r} twice")
        if name in _REGISTERED_SPECS:
            raise ValueError(f"{ENTRY_POINT_GROUP} registers {name!r}, which collides with a registered device")
        discovered[name] = entry
    return discovered


def _load_device_entry(name: str, entry: Any) -> DeviceSpec:
    """Load and validate one ``multivac_rsi.devices`` entry point."""
    loaded = entry.load()
    if isinstance(loaded, DeviceSpec):
        spec = loaded
    elif callable(loaded):
        spec = loaded()
        if not isinstance(spec, DeviceSpec):
            raise TypeError(
                f"{ENTRY_POINT_GROUP}:{name} factory must return a DeviceSpec, got {type(spec).__name__}"
            )
    else:
        raise TypeError(
            f"{ENTRY_POINT_GROUP}:{name} must load a DeviceSpec or zero-arg factory, got {type(loaded).__name__}"
        )
    if spec.name != name:
        raise ValueError(f"{ENTRY_POINT_GROUP}:{name} loaded DeviceSpec with mismatched name {spec.name!r}")
    return spec


def load_device_spec_entry(name: str, entry: Any) -> DeviceSpec:
    """Load and validate one device specification entry without mutating global state."""
    spec = _load_device_entry(name, entry)
    if spec.name in BUILTIN_DEVICE_SPECS:
        raise ValueError(f"cannot override built-in device {spec.name!r}")
    return spec


@contextmanager
def scoped_device_specs(
    specs: Iterable[DeviceSpec] | Mapping[str, DeviceSpec],
) -> Iterator[MappingProxyType[str, DeviceSpec]]:
    """Temporarily expose run-scoped :class:`DeviceSpec` values via a ContextVar.

    Validates each spec, refuses built-in shadowing, refuses duplicates within
    ``specs``, merges over any outer scope (refusing conflicting duplicate
    names), and resets cleanly in ``finally`` without mutating ``_REGISTERED_SPECS``.
    """
    if isinstance(specs, Mapping):
        items: list[DeviceSpec] = []
        for key, spec in specs.items():
            if not isinstance(spec, DeviceSpec):
                raise TypeError("scoped device specs must be DeviceSpec instances")
            if key != spec.name:
                raise ValueError(f"scoped device key {key!r} does not match DeviceSpec.name {spec.name!r}")
            items.append(spec)
    else:
        items = list(specs)
        for spec in items:
            if not isinstance(spec, DeviceSpec):
                raise TypeError("scoped device specs must be DeviceSpec instances")

    local: dict[str, DeviceSpec] = {}
    for spec in items:
        if spec.name in BUILTIN_DEVICE_SPECS:
            raise ValueError(f"cannot override built-in device {spec.name!r}")
        if spec.name in local:
            raise ValueError(f"duplicate scoped device {spec.name!r}")
        local[spec.name] = spec

    outer = _SCOPED_DEVICE_SPECS.get() or {}
    merged = dict(outer)
    for name, spec in local.items():
        if name in merged and merged[name] != spec:
            raise ValueError(f"scoped device {name!r} conflicts with outer scoped device")
        merged[name] = spec

    frozen = MappingProxyType(merged)
    token = _SCOPED_DEVICE_SPECS.set(frozen)
    try:
        yield frozen
    finally:
        _SCOPED_DEVICE_SPECS.reset(token)


def _discovered_device_specs() -> dict[str, DeviceSpec]:
    """Dynamically load and validate device specs from ``multivac_rsi.devices``."""
    return {name: _load_device_entry(name, entry) for name, entry in _discovered_device_entry_points().items()}


def known_device_specs() -> MappingProxyType[str, DeviceSpec]:
    """Return a read-only snapshot of all built-in, registered, discovered, and scoped device specs."""
    merged = dict(BUILTIN_DEVICE_SPECS)
    merged.update(_REGISTERED_SPECS)
    merged.update(_discovered_device_specs())
    scoped = _SCOPED_DEVICE_SPECS.get()
    if scoped:
        for name, spec in scoped.items():
            if name in BUILTIN_DEVICE_SPECS:
                raise ValueError(f"cannot override built-in device {name!r}")
            if name in merged and merged[name] != spec:
                raise ValueError(f"scoped device {name!r} collides with existing device {name!r}")
            merged[name] = spec
    return MappingProxyType(merged)


def get_device_spec(name: str) -> DeviceSpec:
    """Return the :class:`DeviceSpec` for ``name`` or raise ``KeyError``."""
    scoped = _SCOPED_DEVICE_SPECS.get()
    if name in BUILTIN_DEVICE_SPECS:
        return BUILTIN_DEVICE_SPECS[name]
    if name in _REGISTERED_SPECS:
        spec = _REGISTERED_SPECS[name]
        if scoped and name in scoped and scoped[name] != spec:
            raise ValueError(f"scoped device {name!r} collides with existing device {name!r}")
        return spec
    entries = _discovered_device_entry_points()
    entry = entries.get(name)
    if entry is not None:
        spec = _load_device_entry(name, entry)
        if scoped and name in scoped and scoped[name] != spec:
            raise ValueError(f"scoped device {name!r} collides with existing device {name!r}")
        return spec
    if scoped and name in scoped:
        return scoped[name]
    known = sorted(set(BUILTIN_DEVICE_SPECS) | set(_REGISTERED_SPECS) | set(entries) | set(scoped or ()))
    known_list = ", ".join(known)
    raise KeyError(f"unknown device {name!r}; known: {known_list}")


class _KnownDevicesView(Mapping[str, str]):
    """Read-only live mapping of known device names to descriptions."""

    def _descriptions(self) -> dict[str, str]:
        return {name: spec.description for name, spec in known_device_specs().items()}

    def __getitem__(self, name: str) -> str:
        return get_device_spec(name).description

    def __iter__(self) -> Iterator[str]:
        return iter(self._descriptions())

    def __len__(self) -> int:
        return len(self._descriptions())

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        scoped = _SCOPED_DEVICE_SPECS.get()
        if name in BUILTIN_DEVICE_SPECS or name in _REGISTERED_SPECS or (scoped is not None and name in scoped):
            return True
        return name in _discovered_device_entry_points()

    def keys(self):
        return self._descriptions().keys()

    def values(self):
        return self._descriptions().values()

    def items(self):
        return self._descriptions().items()

    def __repr__(self) -> str:
        return repr(self._descriptions())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return self._descriptions() == dict(other)
        return NotImplemented


#: Live read-only vocabulary of known device names to descriptions.
KNOWN_DEVICES: Mapping[str, str] = _KnownDevicesView()


class DeviceRequirementError(ValueError):
    """A required device is not offered where the work would run."""


def validate_devices(values: Iterable[str]) -> tuple[str, ...]:
    """A sorted, duplicate-free tuple of known device names."""
    if isinstance(values, str):
        raise ValueError("devices must be a list of device names, not one string")
    names = tuple(values)
    specs = known_device_specs()
    unknown = sorted({name if isinstance(name, str) else repr(name)
                      for name in names if not isinstance(name, str) or name not in specs})
    if unknown:
        raise ValueError("unknown device " + ", ".join(unknown) + "; known: " + ", ".join(sorted(specs)))
    if len(set(names)) != len(names):
        raise ValueError("devices must not repeat a name")
    return tuple(sorted(names))


def kvm_available(path: str = "/dev/kvm") -> bool:
    """``path`` is a character device this process may open read-write."""
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return False
    return stat.S_ISCHR(mode) and os.access(path, os.R_OK | os.W_OK)


def _host_device_node_available(path: str) -> bool:
    """``path`` is a character or block device this process may open read-write."""
    try:
        mode = os.stat(path).st_mode
    except (OSError, ValueError):
        return False
    return (stat.S_ISCHR(mode) or stat.S_ISBLK(mode)) and os.access(path, os.R_OK | os.W_OK)


def _run_detector(detector: Callable[[], bool]) -> bool:
    """Run a device detector callable, failing closed to ``False`` on error."""
    try:
        return bool(detector())
    except Exception:
        return False


def detect_host_devices(*, kvm_path: str = "/dev/kvm") -> frozenset[str]:
    """Devices this machine offers to a process (or sibling container) it starts."""
    detected: set[str] = set()
    for spec in known_device_specs().values():
        if spec.name == "kvm":
            if kvm_available(kvm_path):
                detected.add("kvm")
            continue
        if spec.host_device_node is None and spec.detector is None:
            continue
        if spec.host_device_node is not None and not _host_device_node_available(spec.host_device_node):
            continue
        if spec.detector is not None and not _run_detector(spec.detector):
            continue
        detected.add(spec.name)
    return frozenset(detected)


def require_devices(required: Iterable[str], offered: Iterable[str], *, where: str) -> None:
    """Refuse, naming each missing device and where it was looked for."""
    specs = known_device_specs()
    missing = sorted(set(validate_devices(required)) - set(offered))
    if missing:
        raise DeviceRequirementError(
            f"{where} does not offer device {', '.join(missing)} "
            f"({'; '.join(specs[name].description for name in missing)}); offered: {sorted(offered) or 'none'}")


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
    "load_device_spec_entry",
    "register_device_spec",
    "require_devices",
    "scoped_device_specs",
    "unregister_device_spec",
    "validate_devices",
]
