"""Compatibility name for :mod:`multivac_rsi.observation`.

Image observations moved into the observation module package
(``src/multivac_rsi/observation/``, documented in ``docs/OBSERVATION.md``). This
name keeps every import written against the old single module working; new
code imports from :mod:`multivac_rsi.observation`.
"""
from __future__ import annotations

from multivac_rsi.observation import (DELIVERIES, INDEX_PATH, INDEX_SCHEMA, MAX_IMAGE_BYTES, MAX_IMAGES,  # noqa: F401
                                 MAX_KEEP_LAST, MEDIA_TYPES, SCHEMA, ObservationError, ObservationHistory,
                                 apply_run_overrides, index_observations, load_declaration,
                                 load_package_declaration, sealed_digests, sniff_image, sniff_image_bytes)

__all__ = ["DELIVERIES", "INDEX_PATH", "INDEX_SCHEMA", "MAX_IMAGE_BYTES", "MAX_IMAGES", "MAX_KEEP_LAST",
           "MEDIA_TYPES", "SCHEMA", "ObservationError", "ObservationHistory", "apply_run_overrides",
           "index_observations", "load_declaration", "load_package_declaration", "sealed_digests", "sniff_image",
           "sniff_image_bytes"]
