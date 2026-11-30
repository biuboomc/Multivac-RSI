"""Canonical public runtime surface for ``multivac_rsi``.

Provides canonical ``runtime`` naming over the internal ``multivac_rsi.compute``
implementation layer while keeping ``multivac_rsi.compute.*`` 100% compatible.
"""
from __future__ import annotations

import importlib

from multivac_rsi.compute.backend import (
    Capabilities,
    ComputeBackend as RuntimeBackend,
    DirectSshBackend,
    NetworkMode,
    Policy,
    ResolvedLease,
)
from multivac_rsi.compute.backends import (
    CANONICAL_ENTRY_POINT_GROUP as ENTRY_POINT_GROUP,
    DockerSiblingBackend,
    ENTRY_POINT_GROUP as LEGACY_ENTRY_POINT_GROUP,
    LocalProcessBackend,
    available_runtimes,
    builtin_runtimes,
    get_runtime,
    register_runtime,
)
from multivac_rsi.compute.deployment_hooks import (
    BackendDeploymentHook,
    CANONICAL_ENTRY_POINT_GROUP as DEPLOYMENT_ENTRY_POINT_GROUP,
    ENTRY_POINT_GROUP as LEGACY_DEPLOYMENT_ENTRY_POINT_GROUP,
    deployment_hook_for,
    deployment_hooks,
)
from multivac_rsi.compute.lease import (
    ExecResult,
    LeaseId,
    LeaseSpec,
    LeaseState,
    Requester,
    Role,
)

_LAZY = {
    "RuntimeClient": ("multivac_rsi.compute.client", "ComputeClient"),
    "RuntimeGateway": ("multivac_rsi.compute.gateway", "PolicyGateway"),
    "RuntimeBackendResolver": ("multivac_rsi.compute.resolver", "ComputeBackendResolver"),
}


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(name)
    mod_name, attr_name = target
    return getattr(importlib.import_module(mod_name), attr_name)


__all__ = [
    "BackendDeploymentHook",
    "Capabilities",
    "DEPLOYMENT_ENTRY_POINT_GROUP",
    "DirectSshBackend",
    "DockerSiblingBackend",
    "ENTRY_POINT_GROUP",
    "ExecResult",
    "LEGACY_DEPLOYMENT_ENTRY_POINT_GROUP",
    "LEGACY_ENTRY_POINT_GROUP",
    "LeaseId",
    "LeaseSpec",
    "LeaseState",
    "LocalProcessBackend",
    "NetworkMode",
    "Policy",
    "Requester",
    "ResolvedLease",
    "Role",
    "RuntimeBackend",
    "RuntimeBackendResolver",
    "RuntimeClient",
    "RuntimeGateway",
    "available_runtimes",
    "builtin_runtimes",
    "deployment_hook_for",
    "deployment_hooks",
    "get_runtime",
    "register_runtime",
]
