"""Observation: who sees what, when, and in what form.

The module's objects (``docs/OBSERVATION.md`` is the long form):

=================  ============================================  =====================
Object             What it is                                    Here
=================  ============================================  =====================
Source             a raw observable: modality, origin, which     :mod:`.sources`
                   roles may ever read it
Channel            what one role perceives: sources, a           :mod:`.channels`
                   transform, a delivery and a budget
Transform          sources' items in, a channel's items out      :mod:`.transforms`
                   (``identity``; ``agent_script`` when derived)
Delivery           how a channel reaches its role                :mod:`.delivery`
                   (``workspace_file``, ``step_request``,
                   ``session_inline``)
capability matrix  engine x model x modality, and the launch     :mod:`.capabilities`
                   preflight
sealing            material no role may hold, by content         :mod:`.sealing`
plan               a run's ``observation:`` section resolved     :mod:`.plan`
                   against the package, with its digest
derived channel    a channel the Agent defines at run time: a    :mod:`.derived`
                   script over visible sources, run in an
                   offline lease, versioned with the plan
=================  ============================================  =====================

The two roles, ``outer_agent`` and ``inner_model``, are in :mod:`.roles`.

Standard library only: this runs on the controller. Nothing here names a task;
a task's channels are in its package's ``observations.json``.
"""
from __future__ import annotations

from multivac_rsi.observation.capabilities import (EngineCapability, ModelCapability, RoleBinding, check_binding,
                                              evaluated_session_binding, merge_driver_models, outer_agent_binding,
                                              parse_driver_models, preflight)
from multivac_rsi.observation.channels import (CHANNEL_MODALITIES, MAX_AUDIO_BYTES, MAX_BYTES_BY_MODALITY, MAX_IMAGE_BYTES,
                                          MAX_IMAGES, MAX_ITEMS, MAX_KEEP_LAST, MAX_TEXT_BYTES, MAX_VIDEO_BYTES, SCHEMA,
                                          Channel, apply_run_overrides, load_declaration, load_package_declaration)
from multivac_rsi.observation.delivery import (DELIVERIES, DELIVERY_KINDS, INDEX_PATH, INDEX_SCHEMA, SESSION_INLINE,
                                          STEP_REQUEST, TOOL_RESULT, WORKSPACE_FILE, Delivery, ObservationHistory,
                                          index_observations, refuse_sealed_stage, session_files)
from multivac_rsi.observation.errors import CapabilityRefusal, ObservationError
from multivac_rsi.observation.plan import (RECEIPT_FILE, RECORD_PATH, ObservationPlan, digest_of, parse_run_section,
                                      receipt_record, resolve_plan, run_record)
from multivac_rsi.observation.roles import INNER_MODEL, OUTER_AGENT, ROLES
from multivac_rsi.observation.sealing import sealed_digests
from multivac_rsi.observation.sources import (AUDIO_MEDIA_TYPES, EXTENSIONS_BY_MEDIA_TYPE, MEDIA_TYPES,
                                         MEDIA_TYPES_BY_MODALITY, MODALITIES, STREAM_ONLY_MEDIA_TYPES,
                                         TEXT_MEDIA_TYPES, VIDEO_MEDIA_TYPES, Source, sniff_audio, sniff_audio_bytes,
                                         sniff_image, sniff_image_bytes, sniff_video, sniff_video_bytes)
from multivac_rsi.observation.transforms import IDENTITY, Transform, registered_transforms

__all__ = [
    "AUDIO_MEDIA_TYPES", "CHANNEL_MODALITIES", "CapabilityRefusal", "Channel", "DELIVERIES", "DELIVERY_KINDS",
    "Delivery", "EXTENSIONS_BY_MEDIA_TYPE", "EngineCapability", "IDENTITY", "INDEX_PATH", "INDEX_SCHEMA",
    "INNER_MODEL", "MAX_AUDIO_BYTES", "MAX_BYTES_BY_MODALITY", "MAX_IMAGES", "MAX_IMAGE_BYTES", "MAX_ITEMS",
    "MAX_KEEP_LAST", "MAX_TEXT_BYTES", "MAX_VIDEO_BYTES", "MEDIA_TYPES", "MEDIA_TYPES_BY_MODALITY", "MODALITIES",
    "ModelCapability", "OUTER_AGENT", "ObservationError", "ObservationHistory", "ObservationPlan", "RECEIPT_FILE",
    "RECORD_PATH", "ROLES", "RoleBinding", "SCHEMA", "SESSION_INLINE", "STEP_REQUEST", "STREAM_ONLY_MEDIA_TYPES",
    "Source", "TEXT_MEDIA_TYPES", "TOOL_RESULT", "Transform", "VIDEO_MEDIA_TYPES", "WORKSPACE_FILE",
    "apply_run_overrides", "check_binding", "digest_of", "evaluated_session_binding", "index_observations",
    "refuse_sealed_stage", "session_files", "load_declaration", "load_package_declaration", "merge_driver_models",
    "outer_agent_binding", "parse_driver_models", "parse_run_section", "preflight", "receipt_record",
    "registered_transforms", "resolve_plan", "run_record", "sealed_digests", "sniff_audio", "sniff_audio_bytes",
    "sniff_image", "sniff_image_bytes", "sniff_video", "sniff_video_bytes",
]
