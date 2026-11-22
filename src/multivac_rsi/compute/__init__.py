"""Compute layer.

Agent-visible:   ``ComputeClient``, ``LeaseSpec``, ``LeaseState``, ``ExecResult``,
                 ``Session`` (mediated interactive worker session).
Host-side:       ``PolicyGateway`` (role -> policy resolution, capability gating,
                 ledger), ``SecretStore``.
Compat layer:    ``ComputeBackend`` protocol + ``Capabilities`` declaration.
                 Concrete adapters live in ``multivac_rsi.compute.backends``.

Only leaf modules (``lease``, ``backend``) are imported eagerly; ``client``,
``gateway`` and ``session`` are resolved lazily to keep ``multivac_rsi.spec`` and
``multivac_rsi.budget`` free of import cycles.
"""

from __future__ import annotations

import importlib

from multivac_rsi.compute.backend import (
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
from multivac_rsi.compute.lease import (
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
    "ComputeClient": "multivac_rsi.compute.client",
    "PolicyGateway": "multivac_rsi.compute.gateway",
    "SecretStore": "multivac_rsi.compute.gateway",
    "Session": "multivac_rsi.compute.session",
    "CommandDenied": "multivac_rsi.compute.session",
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
