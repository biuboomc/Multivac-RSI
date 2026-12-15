"""Observation source discovery and Host-controlled artifact publishing for Logical Devices.

Enforces RFC §5 invariants:
- Binding a device can discover ``observation_sources``, but **discovery never auto-publishes**.
- Explicit observation bindings validate audience, modality, delivery, and split isolation.
- Derived observation audiences cannot exceed the intersection of input audiences.
- Artifact publication checks ownership, path confinement (no symlinks/escapes),
  content-digest sealing (via :mod:`multivac_rsi.observation.sealing`), media/type
  constraints, byte size limits, and target audience before publishing.
- Artifact reads re-verify authorization on every read (uniform ``not_available`` on denial).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Iterable, Mapping, Sequence
import uuid

from multivac_rsi.logical_devices.contracts import (
    AUDIENCES,
    DeviceAccessError,
    DeviceConfigError,
    sanitize_public_mapping,
)
from multivac_rsi.logical_devices.registry import BoundDeviceSet
from multivac_rsi.observation.sealing import sha256_file
from multivac_rsi.observation.sources import MODALITIES

DELIVERY_MODES = frozenset({"workspace_file", "step_request", "session_inline"})


def discover_observation_sources(bound_set: BoundDeviceSet) -> list[dict[str, Any]]:
    """Return discovered observation source metadata across bound devices.

    Pure read-only discovery: NEVER auto-publishes or modifies any ObservationPlan.
    """
    discovered: list[dict[str, Any]] = []
    for bound in bound_set.devices.values():
        for grant in bound.grants:
            for src_id in grant.observation_sources:
                discovered.append({
                    "device_id": bound.device_id,
                    "capability_id": grant.capability_id,
                    "source_id": src_id,
                    "split": grant.split,
                    "audience": grant.audience,
                    "published": False,
                })
    discovered.sort(key=lambda x: (x["device_id"], x["capability_id"], x["source_id"], x["audience"]))
    return discovered


def derive_audience(input_audiences: Sequence[Iterable[str]]) -> frozenset[str]:
    """Compute the maximum permitted audience for a derived observation (RFC §5.3).

    Derived readers can never exceed the intersection of all input audiences.
    """
    if not input_audiences:
        return frozenset()
    acc: set[str] | None = None
    for group in input_audiences:
        cur = {str(a) for a in group} & set(AUDIENCES)
        acc = cur if acc is None else (acc & cur)
    return frozenset(acc or ())


@dataclass(frozen=True)
class ObservationBindingRule:
    """Explicit Host-approved rule binding a device source to an observation delivery."""

    source_id: str
    device_id: str
    capability_id: str
    modality: str
    delivery: str
    allowed_audiences: frozenset[str]
    allowed_splits: frozenset[str]
    allowed_extensions: frozenset[str] = frozenset()
    max_bytes: int = 16 * 1024 * 1024  # 16 MiB default

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES:
            raise DeviceConfigError(f"unsupported observation modality: {self.modality!r}", code="invalid_observation")
        if self.delivery not in DELIVERY_MODES:
            raise DeviceConfigError(f"unsupported observation delivery: {self.delivery!r}", code="invalid_observation")
        if not self.allowed_audiences or not (self.allowed_audiences <= AUDIENCES):
            raise DeviceConfigError("observation binding requires valid allowed_audiences", code="invalid_observation")
        if not self.allowed_splits:
            raise DeviceConfigError("observation binding requires non-empty allowed_splits", code="invalid_observation")
        if self.max_bytes <= 0:
            raise DeviceConfigError("observation max_bytes must be positive", code="invalid_observation")
        # RFC §5.1: step_request / session_inline belong to inner_model, never auto-exported to outer_agent workspace
        if self.delivery in {"step_request", "session_inline"} and "outer_agent" in self.allowed_audiences:
            raise DeviceConfigError(
                f"delivery {self.delivery!r} cannot be granted to outer_agent",
                code="invalid_observation",
            )


@dataclass(frozen=True)
class PublishedArtifact:
    """Host-verified artifact reference published after explicit policy checks."""

    artifact_ref: str
    platform_run_id: str
    operation_id: str
    device_id: str
    capability_id: str
    source_id: str
    split: str
    modality: str
    delivery: str
    allowed_audiences: frozenset[str]
    sha256: str
    size_bytes: int
    rel_name: str
    _host_path: Path = field(repr=False)

    def public_summary(self) -> dict[str, Any]:
        return {
            "artifact_ref": self.artifact_ref,
            "operation_id": self.operation_id,
            "device_id": self.device_id,
            "source_id": self.source_id,
            "modality": self.modality,
            "delivery": self.delivery,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "name": self.rel_name,
        }


class ArtifactPublisher:
    """Host gate for validating, publishing, and re-verifying reads of device artifacts."""

    def __init__(
        self,
        *,
        allowed_roots: Sequence[str | Path],
        rules: Sequence[ObservationBindingRule] = (),
        sealed_digests: Iterable[str] = (),
        platform_run_id: str = "",
    ) -> None:
        self._roots = tuple(Path(r).resolve() for r in allowed_roots)
        self._rules: dict[tuple[str, str, str], ObservationBindingRule] = {}
        for r in rules:
            key = (r.device_id, r.capability_id, r.source_id)
            if key in self._rules:
                raise DeviceConfigError(f"duplicate observation binding rule for {key!r}", code="duplicate_observation")
            self._rules[key] = r
        self._sealed = frozenset(str(d) for d in sealed_digests if d)
        self._platform_run_id = str(platform_run_id or "")
        self._lock = threading.RLock()
        self._published: dict[str, PublishedArtifact] = {}

    def _within_allowed_roots(self, candidate: Path) -> Path:
        if candidate.is_symlink():
            raise DeviceAccessError("device artifact must not be a symbolic link", code="publication_rejected")
        if not candidate.exists() or not candidate.is_file():
            raise DeviceAccessError("device artifact path does not exist or is not a file", code="publication_rejected")
        resolved = candidate.resolve()
        for root in self._roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        raise DeviceAccessError("device artifact path is outside approved publication roots", code="publication_rejected")

    def publish(
        self,
        *,
        operation_id: str,
        device_id: str,
        capability_id: str,
        source_id: str,
        split: str,
        audience: str,
        file_path: str | Path,
        rel_name: str | None = None,
    ) -> PublishedArtifact:
        """Validate ownership, confinement, sealing, type, size, and audience before publishing."""
        rule = self._rules.get((device_id, capability_id, source_id))
        if rule is None:
            raise DeviceAccessError(
                f"observation source {source_id!r} on {device_id!r}/{capability_id!r} is not explicitly bound for publication",
                code="publication_rejected",
            )
        if audience not in rule.allowed_audiences:
            raise DeviceAccessError(
                f"audience {audience!r} is not permitted to publish/receive source {source_id!r}",
                code="publication_rejected",
            )
        if split not in rule.allowed_splits:
            raise DeviceAccessError(
                f"split {split!r} is not permitted for source {source_id!r}",
                code="publication_rejected",
            )
        resolved = self._within_allowed_roots(Path(file_path))
        if rule.allowed_extensions and resolved.suffix.lower() not in rule.allowed_extensions:
            raise DeviceAccessError(
                f"artifact extension {resolved.suffix!r} is not permitted for source {source_id!r}",
                code="publication_rejected",
            )
        size = resolved.stat().st_size
        if size > rule.max_bytes:
            raise DeviceAccessError(
                f"artifact size {size} exceeds limit {rule.max_bytes} for source {source_id!r}",
                code="publication_rejected",
            )
        digest = sha256_file(resolved)
        if digest in self._sealed:
            raise DeviceAccessError(
                "artifact matches sealed/held-out material and cannot be published",
                code="publication_rejected",
            )
        ref = f"art-{uuid.uuid4().hex[:12]}"
        item = PublishedArtifact(
            artifact_ref=ref,
            platform_run_id=self._platform_run_id,
            operation_id=operation_id,
            device_id=device_id,
            capability_id=capability_id,
            source_id=source_id,
            split=split,
            modality=rule.modality,
            delivery=rule.delivery,
            allowed_audiences=rule.allowed_audiences,
            sha256=digest,
            size_bytes=size,
            rel_name=str(rel_name or resolved.name),
            _host_path=resolved,
        )
        with self._lock:
            self._published[ref] = item
        return item

    def read_artifact(
        self,
        artifact_ref: str,
        *,
        audience: str,
        platform_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Re-verify authorization on every artifact read (RFC §5.4).

        Never leaks whether an unauthorized or cross-run artifact exists.
        """
        expected_run = self._platform_run_id if platform_run_id is None else str(platform_run_id)
        with self._lock:
            item = self._published.get(artifact_ref)
        if (
            item is None
            or item.platform_run_id != expected_run
            or audience not in item.allowed_audiences
        ):
            raise DeviceAccessError("artifact is not available", code="not_available")
        # Re-check sealing & confinement at read time too (defense-in-depth)
        resolved = self._within_allowed_roots(item._host_path)
        if sha256_file(resolved) in self._sealed:
            raise DeviceAccessError("artifact is not available", code="not_available")
        return sanitize_public_mapping(item.public_summary())

    def list_artifacts(self, *, audience: str, platform_run_id: str | None = None) -> list[dict[str, Any]]:
        expected_run = self._platform_run_id if platform_run_id is None else str(platform_run_id)
        with self._lock:
            items = [
                it.public_summary()
                for it in self._published.values()
                if it.platform_run_id == expected_run and audience in it.allowed_audiences
            ]
        items.sort(key=lambda x: x["artifact_ref"])
        return items
