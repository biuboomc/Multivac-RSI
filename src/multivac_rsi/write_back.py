"""Writing the product of the loop back to the real thing.

A round ends with a version of an improvement object sitting in a run
directory. Nothing in the platform ever put that version back where the real
thing lives -- the harness a person actually starts, the weights a service
actually serves, the skill file a harness actually loads. Until something does,
every lap's product stays inside the run that made it and the loop has improved
a copy.

This is that step. It has two modes, because two kinds of object cannot be
treated alike:

``copy``
    The declared parts are copied to the destination and re-digested there, and
    the record says **verified**: the bytes at the destination were compared
    against the bytes of the version. Text-sized parts take this mode -- a
    skill, a prompt, a config, a solver program.

``reference``
    Nothing is copied. A pointer naming the version, where it already lives and
    its per-part digests is written at the destination. Tens of GB of weights
    are not copied into a second place to prove they arrived, and whether the
    serving system ever reads that pointer is not observable from here.

The second mode is the honest half of this module. Some write-backs cannot be
confirmed by the platform and the interface has to exist for them regardless;
what it must not do is report them as confirmed. So every record carries
:attr:`WriteBackRecord.verified` together with
:attr:`WriteBackRecord.verification`, a sentence saying what was or was not
compared, and a reference write-back always says it was not.

A copy is staged beside the destination, verified there, and only then moved
into place. The obvious order -- copy, then check -- leaves the destination
holding unverified bytes when the check fails, and the destination is the
harness somebody ships. A refused write-back has to leave the real thing
exactly as it was, so a failure that happens before the move changes nothing,
and a part that is replaced is replaced whole rather than merged: a stale file
from an older write-back surviving beside a new skill is a harness nobody
declared.

Identity rules come from ``multivac_rsi.improvement_object`` unchanged: a version is
a reference plus a per-part digest manifest, declared parts are the only things
opened, and a file sitting beside a declared part is never touched. Write-back
adds no new way to identify an object, which is why it can verify by rescanning
with the declaration that produced the version in the first place.
"""

from __future__ import annotations

import enum
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from multivac_rsi.improvement_object import (
    LARGE_PART_BYTES,
    ObjectKind,
    ObjectVersion,
    changed_parts,
)

SCHEMA_VERSION = "multivac_rsi.write_back.v1"

#: The file a reference write-back leaves at the destination.
POINTER_FILE = "multivac-rsi-write-back.json"

#: Where a copy is verified before it is moved into the destination. A sibling
#: of the destination, so it is on the same filesystem and outside anything the
#: declaration might scan.
STAGING_SUFFIX = ".multivac-rsi-write-back"

#: A part this large or larger is not copied. The digest rules already refuse
#: to read such a part whole, so copying one would be the only place in the
#: platform that moves 14 GB to prove a point.
MAX_COPY_BYTES = LARGE_PART_BYTES


class WriteBackError(ValueError):
    """A destination, mode or part that the write-back cannot honestly perform."""


class WriteBackMode(str, enum.Enum):
    """How the product reaches the real thing."""

    COPY = "copy"
    REFERENCE = "reference"

    @property
    def can_be_verified(self) -> bool:
        """Only a copy can be: there are bytes at the destination to compare."""
        return self is WriteBackMode.COPY


#: The mode a kind takes when the target does not say. These are defaults and
#: not rules: a small ``weights`` object may be copied, and a large harness
#: part may have to be referenced.
DEFAULT_MODES: Mapping[ObjectKind, WriteBackMode] = {
    ObjectKind.HARNESS: WriteBackMode.COPY,
    ObjectKind.OPERATOR: WriteBackMode.COPY,
    ObjectKind.DATA: WriteBackMode.REFERENCE,
    ObjectKind.WEIGHTS: WriteBackMode.REFERENCE,
    ObjectKind.LOOP: WriteBackMode.REFERENCE,
}

#: Why a reference write-back is never reported as confirmed.
REFERENCE_UNVERIFIED = (
    "nothing was copied, so there are no bytes at the destination to compare; "
    "whether the system that serves this object reads the pointer is not "
    "observable from the platform")


@dataclass(frozen=True)
class WriteBackTarget:
    """Where one object's product goes, and how.

    *parts* names a subset of the declaration. Empty means every declared part,
    and a subset is the ordinary case rather than a shortcut: the product of a
    lap is often one part -- the skill the agent rewrote -- of an object that
    also declares a runtime nobody touched.
    """

    object_id: str
    destination: str
    mode: WriteBackMode | None = None
    parts: tuple[str, ...] = ()
    declared_by: str = "platform"
    note: str = ""

    def __post_init__(self) -> None:
        if not str(self.object_id).strip():
            raise WriteBackError("a write-back target names the object it writes back")
        if not str(self.destination).strip():
            raise WriteBackError(
                f"{self.object_id!r} has no destination; a write-back with nowhere "
                "to go is the gap it is meant to close")
        object.__setattr__(self, "parts", tuple(str(p) for p in self.parts))
        if self.mode is not None:
            object.__setattr__(self, "mode", WriteBackMode(self.mode))

    def mode_for(self, kind: ObjectKind) -> WriteBackMode:
        if self.mode is not None:
            return self.mode
        return DEFAULT_MODES.get(ObjectKind(kind), WriteBackMode.REFERENCE)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"object_id": self.object_id, "destination": self.destination}
        if self.mode is not None:
            out["mode"] = self.mode.value
        if self.parts:
            out["parts"] = list(self.parts)
        if self.declared_by != "platform":
            out["declared_by"] = self.declared_by
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WriteBackTarget":
        known = {"object_id", "destination", "mode", "parts", "declared_by", "note"}
        unknown = set(raw) - known
        if unknown:
            raise WriteBackError("write-back target states what nothing reads: "
                                 + ", ".join(sorted(unknown)))
        return cls(object_id=str(raw.get("object_id") or ""),
                   destination=str(raw.get("destination") or ""),
                   mode=(WriteBackMode(str(raw["mode"])) if raw.get("mode") else None),
                   parts=tuple(raw.get("parts") or ()),
                   declared_by=str(raw.get("declared_by") or "platform"),
                   note=str(raw.get("note") or ""))


@dataclass(frozen=True)
class WriteBackRecord:
    """What a write-back did, and what was or was not confirmed about it."""

    object_id: str
    version_id: str
    kind: ObjectKind
    mode: WriteBackMode
    destination: str
    parts: tuple[str, ...]
    verified: bool
    verification: str
    bytes_written: int = 0
    pointer: str | None = None
    at: float = 0.0
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", ObjectKind(self.kind))
        object.__setattr__(self, "mode", WriteBackMode(self.mode))
        object.__setattr__(self, "parts", tuple(str(p) for p in self.parts))
        if self.verified and not self.mode.can_be_verified:
            raise WriteBackError(
                f"a {self.mode.value} write-back cannot be verified; "
                + REFERENCE_UNVERIFIED)
        if not str(self.verification).strip():
            raise WriteBackError(
                "a write-back record says what was compared, or it is a claim "
                "with no basis")

    @property
    def confirmed(self) -> bool:
        """True only when bytes at the destination were compared and matched."""
        return bool(self.verified)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "object_id": self.object_id,
                "version_id": self.version_id, "kind": self.kind.value,
                "mode": self.mode.value, "destination": self.destination,
                "parts": list(self.parts), "verified": bool(self.verified),
                "verification": self.verification,
                "bytes_written": int(self.bytes_written), "pointer": self.pointer,
                "at": float(self.at), "note": self.note}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WriteBackRecord":
        return cls(object_id=str(raw["object_id"]), version_id=str(raw["version_id"]),
                   kind=ObjectKind(str(raw["kind"])), mode=WriteBackMode(str(raw["mode"])),
                   destination=str(raw["destination"]), parts=tuple(raw.get("parts") or ()),
                   verified=bool(raw.get("verified")),
                   verification=str(raw.get("verification") or ""),
                   bytes_written=int(raw.get("bytes_written") or 0),
                   pointer=(str(raw["pointer"]) if raw.get("pointer") else None),
                   at=float(raw.get("at") or 0.0), note=str(raw.get("note") or ""))


def pointer_document(version: ObjectVersion, target: WriteBackTarget,
                     parts: Iterable[str]) -> dict[str, Any]:
    """What a reference write-back leaves behind: where to look, and for what."""
    located = version.locate()
    names = list(parts)
    return {"schema_version": SCHEMA_VERSION, "object_id": version.object_id,
            "version_id": version.version_id, "kind": version.manifest.kind.value,
            "manifest_digest": version.manifest_digest,
            "produced_by": version.produced_by, "sequence": int(version.sequence),
            "root": version.manifest.root,
            "parts": {name: {"location": located[name],
                             "digest": version.manifest.digests().get(name, "")}
                      for name in names if name in located},
            "note": target.note,
            "verification": REFERENCE_UNVERIFIED}


def _selected(version: ObjectVersion, target: WriteBackTarget) -> tuple[str, ...]:
    declared = [p.name for p in version.manifest.parts]
    if not target.parts:
        chosen = tuple(declared)
    else:
        unknown = [name for name in target.parts if name not in declared]
        if unknown:
            raise WriteBackError(
                f"{version.object_id!r} declares no part " + ", ".join(sorted(unknown))
                + "; it declares " + ", ".join(declared))
        chosen = tuple(name for name in declared if name in set(target.parts))
    absent = [p.name for p in version.manifest.parts
              if p.name in set(chosen) and not p.present]
    if absent:
        raise WriteBackError(
            "these parts are not present in the version being written back: "
            + ", ".join(sorted(absent)) + "; there is nothing to put anywhere")
    return chosen


def write_back(version: ObjectVersion, target: WriteBackTarget, *,
               now: Any = time.time) -> WriteBackRecord:
    """Put *version* where the real thing lives, and say what was confirmed.

    The destination is created if it does not exist. Writing a version back on
    top of its own root is refused: it would change nothing and the record
    would nonetheless read as a successful write-back, which is the one failure
    mode worth refusing outright.
    """
    if target.object_id != version.object_id:
        raise WriteBackError(
            f"target names {target.object_id!r} and the version is of "
            f"{version.object_id!r}")
    destination = Path(target.destination)
    source_root = Path(version.manifest.root)
    if destination.resolve() == source_root.resolve():
        raise WriteBackError(
            f"the destination is the version's own root ({source_root}); writing it "
            "back onto itself changes nothing and would still read as done")
    kind = version.manifest.kind
    mode = target.mode_for(kind)
    names = _selected(version, target)
    sizes = {p.name: int(p.size_bytes) for p in version.manifest.parts}
    located = version.locate()
    destination.mkdir(parents=True, exist_ok=True)

    if mode is WriteBackMode.REFERENCE:
        pointer = destination / POINTER_FILE
        pointer.write_text(
            json.dumps(pointer_document(version, target, names), indent=2,
                       ensure_ascii=False) + "\n", encoding="utf-8")
        return WriteBackRecord(
            object_id=version.object_id, version_id=version.version_id, kind=kind,
            mode=mode, destination=str(destination), parts=names, verified=False,
            verification=REFERENCE_UNVERIFIED, bytes_written=0, pointer=str(pointer),
            at=float(now()), note=target.note)

    oversized = [name for name in names if sizes.get(name, 0) >= MAX_COPY_BYTES]
    if oversized:
        raise WriteBackError(
            "these parts are at least " + str(MAX_COPY_BYTES) + " bytes and are not "
            "copied: " + ", ".join(sorted(oversized))
            + f"; write them back with mode {WriteBackMode.REFERENCE.value!r}, which "
            "points at where they already live")

    staging = destination.parent / (destination.name + STAGING_SUFFIX)
    shutil.rmtree(staging, ignore_errors=True)
    written = 0
    try:
        for name in names:
            part = version.declaration.part(name)
            source = Path(located[name])
            staged = staging / part.location
            staged.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, staged)
            else:
                shutil.copy2(source, staged)
            written += sizes.get(name, 0)

        staged_scan = version.declaration.scan(staging, missing_ok=True)
        differing = tuple(name for name in changed_parts(version.manifest, staged_scan)
                          if name in set(names))
        if differing:
            raise WriteBackError(
                "the bytes read for this version are no longer the bytes it records, "
                "for: " + ", ".join(sorted(differing)) + "; a version is a reference "
                "plus a digest manifest, so a location that has been overwritten "
                "since cannot be written back. The destination was not touched")

        for name in names:
            part = version.declaration.part(name)
            landing = destination / part.location
            landing.parent.mkdir(parents=True, exist_ok=True)
            if landing.is_dir() and not landing.is_symlink():
                shutil.rmtree(landing)
            elif landing.exists() or landing.is_symlink():
                landing.unlink()
            shutil.move(str(staging / part.location), str(landing))
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    rescanned = version.declaration.scan(destination, missing_ok=True)
    differing = tuple(name for name in changed_parts(version.manifest, rescanned)
                      if name in set(names))
    if differing:
        raise WriteBackError(
            "the bytes at the destination are not the bytes of the version for: "
            + ", ".join(sorted(differing)) + "; they were verified in staging before "
            "the move, so the destination is now in a state this call cannot "
            "describe and has to be looked at")
    return WriteBackRecord(
        object_id=version.object_id, version_id=version.version_id, kind=kind,
        mode=mode, destination=str(destination), parts=names, verified=True,
        verification=("the declared parts were re-digested at the destination with the "
                      "declaration that produced the version, and every digest matched"),
        bytes_written=written, pointer=None, at=float(now()), note=target.note)


class WriteBackLog:
    """Append-only record of what this run wrote back, and what was confirmed.

    Append-only for the reason the version ledger is: a log that a later lap can
    rewrite answers nothing about an earlier one. It lives beside the run rather
    than at the destination, because the destination may be a machine the
    platform can only write to once.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: WriteBackRecord) -> WriteBackRecord:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def records(self) -> tuple[WriteBackRecord, ...]:
        if not self.path.is_file():
            return ()
        out: list[WriteBackRecord] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                out.append(WriteBackRecord.from_dict(json.loads(line)))
            except (ValueError, KeyError):
                continue
        return tuple(out)

    def unconfirmed(self) -> tuple[WriteBackRecord, ...]:
        """The write-backs nobody can show arrived. Reading this is the point."""
        return tuple(r for r in self.records() if not r.confirmed)


def load_targets(raw: Any, *, declared_by: str) -> tuple[WriteBackTarget, ...]:
    """Parse configured write-back targets, stamping the declarer from the caller.

    *declared_by* is an argument and never a key in the document, for the reason
    ``multivac_rsi.improvement_object.load_declarations`` gives: a file that names
    its own author can claim to be the platform.
    """
    if raw in (None, (), []):
        return ()
    if isinstance(raw, Mapping):
        rows = [{"object_id": key, **(value if isinstance(value, Mapping)
                                      else {"destination": str(value)})}
                for key, value in raw.items()]
    elif isinstance(raw, (list, tuple)):
        rows = [dict(item) for item in raw]
    else:
        raise WriteBackError("write-back targets are a list or an object keyed by object_id")
    out: list[WriteBackTarget] = []
    for row in rows:
        row.pop("declared_by", None)
        target = WriteBackTarget.from_dict(row)
        out.append(WriteBackTarget(object_id=target.object_id,
                                   destination=target.destination, mode=target.mode,
                                   parts=target.parts, declared_by=str(declared_by),
                                   note=target.note))
    names = [t.object_id for t in out]
    if len(set(names)) != len(names):
        raise WriteBackError("two write-back targets name the same object")
    return tuple(out)


__all__ = [
    "DEFAULT_MODES",
    "MAX_COPY_BYTES",
    "POINTER_FILE",
    "STAGING_SUFFIX",
    "REFERENCE_UNVERIFIED",
    "SCHEMA_VERSION",
    "WriteBackError",
    "WriteBackLog",
    "WriteBackMode",
    "WriteBackRecord",
    "WriteBackTarget",
    "load_targets",
    "pointer_document",
    "write_back",
]
