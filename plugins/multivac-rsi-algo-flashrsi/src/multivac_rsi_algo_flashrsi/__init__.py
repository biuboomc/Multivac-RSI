"""External algorithm library plugin and upstream bridge for RUC-NLPIR/FlashRSI."""
from __future__ import annotations

from multivac_rsi_algo_flashrsi.library import FlashRSIUpstreamLibrary, make_flashrsi_library
from multivac_rsi_algo_flashrsi.roles import FLASHRSI_PART_ROLES, FLASHRSI_ROLES, flashrsi_role

__all__ = [
    "FLASHRSI_PART_ROLES",
    "FLASHRSI_ROLES",
    "FlashRSIUpstreamLibrary",
    "flashrsi_role",
    "make_flashrsi_library",
]
