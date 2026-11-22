"""Unified candidate representation ([9]) and artifact references.

A candidate is *whatever the improver produces*: a code patch, a set of
weights, a prompt/scaffold, a data recipe, or a mix. The archive, verifier,
hidden eval, judge and lineage graph all speak this one schema so that
"what is being improved" is an experimental variable, not a code fork.

Only ``ArtifactRef`` objects cross the execution boundary. The agent never
handles host paths.
"""

from __future__ import annotations

import enum
import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping
from pathlib import Path
from multivac_rsi.config_snapshot import freeze_json


class CandidateKind(str, enum.Enum):
    CODE = "code"            # patch / repository snapshot
    WEIGHTS = "weights"      # checkpoint produced by TRAIN
    PROMPT = "prompt"        # prompt / scaffold / config text
    DATA = "data"            # training data or recipe
    COMPOSITE = "composite"  # several of the above


@dataclass(frozen=True)
class ArtifactRef:
    """Content-addressed handle to bytes stored by the host ArtifactStore."""

    id: str
    sha256: str
    size_bytes: int
    name: str = ""             # original basename, informational
    is_dir: bool = False

    def short(self) -> str:
        return f"{self.name or self.id}@{self.sha256[:10]}"


@dataclass(frozen=True)
class CandidateArtifactBinding:
    """Trusted service grants a candidate source; never accepted as raw Agent JSON."""
    artifact: ArtifactRef
    provenance: Mapping[str,object]
    source_path: Path

    def __post_init__(self):
        if not isinstance(self.artifact,ArtifactRef) or not isinstance(self.provenance,Mapping):
            raise TypeError('candidate source requires a typed reference and provenance')
        if not isinstance(self.source_path,Path) or not self.source_path.is_absolute():
            raise TypeError('trusted candidate source must provide its materialized absolute path')
        object.__setattr__(self,'provenance',freeze_json(self.provenance))


def new_candidate_id() -> str:
    return "cand-" + uuid.uuid4().hex[:12]


@dataclass(frozen=True)
class Candidate:
    id: str
    kind: CandidateKind
    artifacts: tuple[ArtifactRef, ...]
    parent_ids: tuple[str, ...] = ()
    base_ref: str | None = None          # e.g. base model / commit this candidate derives from
    description: str = ""                # agent's own description of the change
    meta: Mapping[str, Any] = field(default_factory=dict)   # agent-supplied, logged verbatim
    created_at: float = field(default_factory=time.time)

    @staticmethod
    def new(kind: CandidateKind, artifacts: list[ArtifactRef] | tuple[ArtifactRef, ...], *,
            parent_ids: tuple[str, ...] = (), base_ref: str | None = None,
            description: str = "", meta: Mapping[str, Any] | None = None) -> "Candidate":
        if not artifacts:
            raise ValueError("a candidate needs at least one artifact")
        return Candidate(
            id=new_candidate_id(), kind=kind, artifacts=tuple(artifacts), parent_ids=tuple(parent_ids),
            base_ref=base_ref, description=description, meta=dict(meta or {}),
        )

    def content_hash(self) -> str:
        """Hash of artifact hashes; used by the contamination gate and lineage dedup."""
        h = hashlib.sha256()
        for a in sorted(self.artifacts, key=lambda a: a.sha256):
            h.update(a.sha256.encode())
        h.update(self.kind.value.encode())
        return h.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Candidate":
        return cls(
            id=d["id"], kind=CandidateKind(d["kind"]),
            artifacts=tuple(ArtifactRef(**a) for a in d["artifacts"]),
            parent_ids=tuple(d.get("parent_ids", ())), base_ref=d.get("base_ref"),
            description=d.get("description", ""), meta=dict(d.get("meta", {})),
            created_at=d.get("created_at", time.time()),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
