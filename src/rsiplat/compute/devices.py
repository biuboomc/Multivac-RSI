"""Named devices a compute unit can offer, and how a requirement is matched.

A device here is a capability of the *unit* a backend starts (or of the Host
itself), not of the scheduler: ``kvm`` means a unit can run a hardware-
accelerated virtual machine; ``container`` means a unit carries a container
daemon that the ``compute.container.*`` device capabilities drive; ``egl``
means a unit can render off-screen on its GPU through EGL (``rjob-gpu-render``).

* A backend declares what it offers in ``Capabilities.devices``.  Backends
  running on this machine (``local``, ``docker``) detect ``/dev/kvm``; a
  remote scheduler's backend declares it from its configuration, because only
  the deployment knows what its pools expose.
* A task role requires devices with ``RolePolicySpec.devices``.  The gateway
  refuses a role whose devices its backend does not offer when it is built --
  before any lease, model call or container exists -- and refuses each lease
  the same way through ``Capabilities.unsupported``.
* A Host-side evaluator that needs a device on the control host itself checks
  it with :func:`require_devices` against :func:`detect_host_devices`.
"""
from __future__ import annotations

import os
import stat
from typing import Iterable

#: The vocabulary.  A new name is a platform change, so a typo is an error.
KNOWN_DEVICES = {
    "kvm": "hardware virtualization (/dev/kvm) usable inside the unit",
    "container": "a container daemon inside the unit, driven by compute.container.* capabilities",
    "egl": "a GPU usable for headless OpenGL through EGL inside the unit (off-screen rendering)",
}


class DeviceRequirementError(ValueError):
    """A required device is not offered where the work would run."""


def validate_devices(values: Iterable[str]) -> tuple[str, ...]:
    """A sorted, duplicate-free tuple of known device names."""
    if isinstance(values, str):
        raise ValueError("devices must be a list of device names, not one string")
    names = tuple(values)
    unknown = sorted({name if isinstance(name, str) else repr(name)
                      for name in names if not isinstance(name, str) or name not in KNOWN_DEVICES})
    if unknown:
        raise ValueError("unknown device " + ", ".join(unknown) + "; known: " + ", ".join(sorted(KNOWN_DEVICES)))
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


def detect_host_devices(*, kvm_path: str = "/dev/kvm") -> frozenset[str]:
    """Devices this machine offers to a process (or sibling container) it starts."""
    return frozenset({"kvm"} if kvm_available(kvm_path) else ())


def require_devices(required: Iterable[str], offered: Iterable[str], *, where: str) -> None:
    """Refuse, naming each missing device and where it was looked for."""
    missing = sorted(set(validate_devices(required)) - set(offered))
    if missing:
        raise DeviceRequirementError(
            f"{where} does not offer device {', '.join(missing)} "
            f"({'; '.join(KNOWN_DEVICES[name] for name in missing)}); offered: {sorted(offered) or 'none'}")


__all__ = ["KNOWN_DEVICES", "DeviceRequirementError", "detect_host_devices", "kvm_available",
           "require_devices", "validate_devices"]
