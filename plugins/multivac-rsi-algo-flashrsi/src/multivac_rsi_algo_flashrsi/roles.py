"""FlashRSI five-part role taxonomy mapping."""
from __future__ import annotations

from typing import Mapping

from multivac_rsi.improvement_object import ImprovementObjectError, PartRole

#: FlashRSI's five part roles, in their order.
FLASHRSI_PART_ROLES: tuple[str, ...] = ("prompt", "skill", "tool", "runtime", "config")

#: Each platform PartRole mapped onto one of FlashRSI's five coarse buckets.
FLASHRSI_ROLES: Mapping[PartRole, str] = {
    PartRole.WEIGHTS: "runtime",
    PartRole.HARNESS: "runtime",
    PartRole.TRAIN_SCRIPT: "runtime",
    PartRole.DATA: "config",
    PartRole.SOLVER: "tool",
    PartRole.SOLUTION: "config",
    PartRole.PROMPT: "prompt",
    PartRole.SKILL: "skill",
    PartRole.CONFIG: "config",
}


def flashrsi_role(role: PartRole | str) -> str:
    """Return the FlashRSI role that *role* maps onto."""
    wanted = PartRole(role)
    try:
        return FLASHRSI_ROLES[wanted]
    except KeyError:
        raise ImprovementObjectError(
            f"{wanted.value!r} has no FlashRSI role; decide which of "
            f"{FLASHRSI_PART_ROLES} it maps to before registering an algorithm "
            "that declares its scope by role"
        ) from None


__all__ = ["FLASHRSI_PART_ROLES", "FLASHRSI_ROLES", "flashrsi_role"]
