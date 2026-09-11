"""Compute layer.

Agent-visible:   ``ComputeClient``, ``LeaseSpec``, ``LeaseState``, ``ExecResult``,
                 ``Session`` (mediated interactive worker session).
Host-side:       ``PolicyGateway`` (role -> policy resolution, capability gating,
                 ledger), ``SecretStore``.
Compat layer:    ``ComputeBackend`` protocol + ``Capabilities`` declaration.
                 Concrete adapters live in ``rsiplat.compute.backends``.

Only leaf modules (``lease``, ``backend``) are imported eagerly; ``client``,
``gateway`` and ``session`` are resolved lazily to keep ``rsiplat.spec`` and
``rsiplat.budget`` free of import cycles.
"""

from __future__ import annotations

import importlib

from rsiplat.compute.backend import (
    BackendError,
    BackendState,
    Capabilities,
    ComputeBackend,
    DestroyReport,
    Handle,
    Mount,
    NetworkMode,
    Policy,
    ResolvedLease,
    SessionChannel,
)
from rsiplat.compute.lease import (
    AGENT_REQUESTABLE_ROLES,
    ExecResult,
    LeaseId,
    LeaseReceipt,
    LeaseRejected,
    LeaseSpec,
    LeaseState,
    Requester,
    Role,
    Usage,
)

_LAZY = {
    "ComputeClient": "rsiplat.compute.client",
    "PolicyGateway": "rsiplat.compute.gateway",
    "SecretStore": "rsiplat.compute.gateway",
    "Session": "rsiplat.compute.session",
    "CommandDenied": "rsiplat.compute.session",
}


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(name)
    return getattr(importlib.import_module(mod), name)


__all__ = [
    "AGENT_REQUESTABLE_ROLES",
    "BackendError",
    "BackendState",
    "Capabilities",
    "CommandDenied",
    "ComputeBackend",
    "ComputeClient",
    "DestroyReport",
    "ExecResult",
    "Handle",
    "LeaseId",
    "LeaseReceipt",
    "LeaseRejected",
    "LeaseSpec",
    "LeaseState",
    "Mount",
    "NetworkMode",
    "Policy",
    "PolicyGateway",
    "Requester",
    "ResolvedLease",
    "Role",
    "SecretStore",
    "Session",
    "SessionChannel",
    "Usage",
]
