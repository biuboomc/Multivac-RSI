"""Platform-owned generation records for RSI handover.

"Already served", harness attachment, and ``serve_url`` are written only by
the platform. Models cannot self-report served status. Host orchestration
(see ``multivac_rsi.host`` / ``multivac_rsi.serve``) copies weights, launches a model service on
the deploy worker, health-checks, then records ``serve_url`` and marks served.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from multivac_rsi.compute.lease import LeaseId

# Production mount destination (harness / self weights live under this when present).
PLATFORM_MOUNT_ROOT = Path("/workspace/mount_space")
SELF_WEIGHTS_DIRNAME = "self"


@dataclass
class GenerationRecord:
    """One generation of an RSI (platform ledger; agent never mutates this)."""

    generation_id: str
    created_at: float = field(default_factory=time.monotonic)
    served: bool = False
    """Marked served *by the platform* only — never model self-report."""
    harness_attached: bool = False
    """True when the harness is attached to this generation (platform write)."""
    deploy_lease_id: LeaseId | None = None
    weight_dir: str | None = None
    """Absolute path of this generation's weight directory under ``self/``."""
    serve_url: str | None = None
    """OpenAI-compatible base URL once platform health-checked the serve."""


class GenerationRegistry:
    """Tracks which generations exist, which is served, and harness attachment."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._gens: dict[str, GenerationRecord] = {}
        self._order: list[str] = []
        self._harness_generation: str | None = None
        self._live_weight_dir: Path | None = None
        self._rsi_id: str | None = None

    def register(self, generation_id: str | None = None) -> GenerationRecord:
        gid = (generation_id or "").strip() or f"gen-{uuid.uuid4().hex[:12]}"
        with self._lock:
            if gid in self._gens:
                return self._gens[gid]
            rec = GenerationRecord(generation_id=gid)
            self._gens[gid] = rec
            self._order.append(gid)
            return rec

    def get(self, generation_id: str) -> GenerationRecord | None:
        with self._lock:
            return self._gens.get(generation_id)

    def list_ids(self) -> list[str]:
        with self._lock:
            return list(self._order)

    def mark_served(self, generation_id: str) -> GenerationRecord:
        """Platform-only: mark a generation as already served."""
        with self._lock:
            rec = self._require(generation_id)
            rec.served = True
            return rec

    def attach_harness(self, generation_id: str) -> GenerationRecord:
        """Platform-only: attach the harness to ``generation_id``."""
        with self._lock:
            rec = self._require(generation_id)
            # Clear prior attachment flags.
            for other in self._gens.values():
                other.harness_attached = False
            rec.harness_attached = True
            self._harness_generation = generation_id
            return rec

    def bind_deploy_lease(self, generation_id: str, lease_id: LeaseId) -> GenerationRecord:
        with self._lock:
            rec = self._require(generation_id)
            rec.deploy_lease_id = lease_id
            return rec

    def set_serve_url(self, generation_id: str, serve_url: str | None) -> GenerationRecord:
        """Platform-only: record the health-checked serve endpoint for this generation."""
        with self._lock:
            rec = self._require(generation_id)
            rec.serve_url = str(serve_url) if serve_url else None
            return rec

    def set_weight_dir(self, generation_id: str, weight_dir: str | Path | None) -> GenerationRecord:
        """Platform-only: record the absolute weight directory for this generation."""
        with self._lock:
            rec = self._require(generation_id)
            rec.weight_dir = str(weight_dir) if weight_dir is not None else None
            return rec

    @property
    def harness_generation(self) -> str | None:
        with self._lock:
            return self._harness_generation

    def is_served(self, generation_id: str) -> bool:
        with self._lock:
            rec = self._gens.get(generation_id)
            return bool(rec and rec.served)

    def can_handover_stop(
        self,
        *,
        next_generation: str,
        initiator: str | None = None,
    ) -> tuple[bool, str]:
        """Handover stop allowed iff initiator is next gen or platform, and next is served+attached."""
        with self._lock:
            who = (initiator or "").strip()
            if who not in (next_generation, "platform"):
                return False, (
                    f"handover_stop initiator must be next generation {next_generation!r} "
                    f"or 'platform' (got {initiator!r})"
                )
            rec = self._gens.get(next_generation)
            if rec is None:
                return False, f"unknown next generation {next_generation!r}"
            if not rec.served:
                return False, (
                    f"next generation {next_generation!r} not marked served by the platform"
                )
            if self._harness_generation != next_generation or not rec.harness_attached:
                return False, (
                    f"harness not attached to next generation {next_generation!r} "
                    f"(attached={self._harness_generation!r})"
                )
            return True, "ok"

    def allocate_weight_dir(
        self,
        generation_id: str,
        *,
        mount_root: Path | str | None = None,
    ) -> Path:
        """Create a *new* child under ``<mount>/self/``; never overwrite the live dir.

        Production mount root is ``/workspace/mount_space``. Callers may inject a
        temp root in tests. Serving is Host-orchestrated separately (``multivac_rsi.serve``).
        """
        root = Path(mount_root) if mount_root is not None else PLATFORM_MOUNT_ROOT
        self_root = root / SELF_WEIGHTS_DIRNAME
        self_root.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rec = self._require(generation_id)
            base = self_root / generation_id
            dest = base
            if dest.exists() or (
                self._live_weight_dir is not None
                and dest.resolve() == self._live_weight_dir.resolve()
            ):
                dest = self_root / f"{generation_id}-{uuid.uuid4().hex[:8]}"
            if self._live_weight_dir is not None and dest.resolve() == self._live_weight_dir.resolve():
                raise RuntimeError("refusing to overwrite the live weight directory")
            dest.mkdir(parents=True, exist_ok=False)
            rec.weight_dir = str(dest)
            return dest

    def set_live_weight_dir(self, path: Path | str | None) -> None:
        with self._lock:
            self._live_weight_dir = Path(path) if path is not None else None

    @property
    def live_weight_dir(self) -> Path | None:
        with self._lock:
            return self._live_weight_dir


    def set_rsi_id(self, rsi_id: str | None) -> None:
        with self._lock:
            self._rsi_id = (str(rsi_id).strip() or None) if rsi_id is not None else None

    @property
    def rsi_id(self) -> str | None:
        with self._lock:
            return self._rsi_id

    def snapshot(self) -> dict[str, object]:
        """Agent-visible projection: which gens exist / served / harness target.

        Does not expose secrets. ``served`` reflects platform writes only.
        """
        with self._lock:
            return {
                "generations": [
                    {
                        "generation_id": gid,
                        "served": self._gens[gid].served,
                        "harness_attached": self._gens[gid].harness_attached,
                        "deploy_lease_id": (
                            str(self._gens[gid].deploy_lease_id)
                            if self._gens[gid].deploy_lease_id
                            else None
                        ),
                        "weight_dir": self._gens[gid].weight_dir,
                        "serve_url": self._gens[gid].serve_url,
                    }
                    for gid in self._order
                ],
                "harness_generation": self._harness_generation,
                "live_weight_dir": str(self._live_weight_dir) if self._live_weight_dir else None,
                "rsi_id": self._rsi_id,
            }

    def _require(self, generation_id: str) -> GenerationRecord:
        rec = self._gens.get(generation_id)
        if rec is None:
            raise KeyError(f"unknown generation {generation_id!r}")
        return rec


__all__ = [
    "PLATFORM_MOUNT_ROOT",
    "SELF_WEIGHTS_DIRNAME",
    "GenerationRecord",
    "GenerationRegistry",
]
