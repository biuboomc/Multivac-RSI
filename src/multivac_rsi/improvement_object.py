"""Declaration, version control and traceability of the improvement object.

An *improvement object* is whatever a round changes. It states three things
about itself, and each one answers a question the platform could not answer
before:

* **Declaration** -- what kind of thing it is (:class:`ObjectKind`), which
  parts compose it, and which of those parts may be changed. ``loop`` is a
  kind, because layering is one three-block cycle whose improvement object is
  the cycle below it; without that kind, layering has nothing to declare.
* **Version control** -- every change yields an identifiable version
  (:class:`ObjectVersion`); the order and the derivation between versions are
  recorded (sequence plus ``parent``); any version can be retrieved.
* **Traceability** -- from a version you reach the step that produced it
  (``produced_by``) and the results it later obtained
  (:meth:`VersionLedger.results`).

Four implementation rules, each with its reason:

**Identity is not a whole-tree byte hash.** Weights are tens of GB, and a real
weights directory on shared storage holds three 14 GB ``*.safetensors.corrupt``
shards beside the good ones -- hashing the tree makes that directory unusable.
So a version of a large object is *a reference to where it already lives plus a
per-part digest manifest*, never a copy, and :meth:`ObjectDeclaration.scan`
reads only the parts the declaration names. A file sitting next to a declared
part is not part of the object and is never opened.

**Per-part digests are bounded.** :class:`DigestMode` offers ``bytes`` (full
sha256, for text-sized parts), ``sampled`` (size plus head and tail windows --
a fixed number of bytes however large the part is) and ``stat`` (size and
mtime, no read at all). A part larger than :data:`LARGE_PART_BYTES` gets
``sampled`` unless it says otherwise, so scanning a 14 GB shard costs two
reads, not 14 GB.

**Roles are ours, derived from what submissions actually say**
(:class:`PartRole`). This platform's subject is self-improvement, so the one
distinction it may never lose is *the model's own weights* versus *the harness
around it* versus *the script that trains it*. An earlier version of this
module adopted FlashRSI's five roles -- ``prompt``, ``skill``, ``tool``,
``runtime``, ``config`` -- and folded our vocabulary into them, which put
``weights``, ``harness`` and ``train_script`` into one bucket called
``runtime``. "The weights changed" and "the harness changed" then became the
same recorded fact, and the repository's own tests show the damage: a solver
was declared ``PartRole.TOOL`` in one test and ``PartRole.RUNTIME`` in another,
because neither name was for it.

The nine values below come from the ``changed_surface`` strings real runs
submitted -- 3283 of them across the 121 run directories under this
deployment's run root, 201 distinct -- together with the vocabulary the
platform already advertises to every agent in
:meth:`multivac_rsi.monitor.Monitor.audit_evidence` and in
``multivac_rsi.runner.native_gate_tools``, which is ``prompt | train_script |
skills | data | weights``. Measured, with the count of occurrences and of
distinct strings that name each:

* ``SOLVER`` (2168 / 144) -- the program the candidate runs to do the task
  itself, with no model in it: ``solver/search/p006.py``, ``solver/solve.py``,
  ``solver/main.py``, ``labs.c``. The largest category by a factor of two and
  the one the borrowed five could not name at all.
* ``DATA`` (979 / 19) -- ``training_data`` alone is 903 occurrences in 17
  runs, the single most frequent value ever submitted, and the borrowed map
  had no entry for it, so :func:`role_of` returned ``None`` for it.
* ``CONFIG`` (373 / 44) -- settings a part reads without its code changing:
  ``solver/search/config.json``, ``policy.json``, a seed, a radius, a budget.
* ``SOLUTION`` (366 / 45) -- a stored answer the candidate serves instead of
  recomputing: ``solver/certificates/p008.json``, ``answers.json``. It is an
  improvement of a different sort from a method change, and recording it as
  ``config`` or ``data`` loses that.
* ``TRAIN_SCRIPT`` (127 / 44) -- ``train.py``, ``run.sh``, a loss, a schedule,
  a batch size.
* ``WEIGHTS`` (121 / 37) -- merged weights, low-rank deltas, a checkpoint.
* ``PROMPT`` (45 / 20) -- instruction text and templates handed to a model.
* ``HARNESS`` (43 / 17) -- the scaffolding that runs the model rather than the
  model: the bare token ``harness``, and the ``/opt/harness`` programs.
* ``SKILL`` (0 in run records) -- kept on different evidence: ``skills`` is in
  the vocabulary the Monitor advertises, and ``multivac_rsi/runner/skills_data``
  ships real skill files into an agent harness, so it is a part that can be
  changed even though no run has changed one yet. Recorded here so a reader
  does not mistake it for a measured category.

Two of FlashRSI's five are deliberately absent. ``runtime`` is the bucket this
change exists to break up. ``tool`` had one occurrence in 3283
(``solver/tools/reduce.py``) and there it was part of a solver, so it is
:attr:`PartRole.SOLVER`; nothing in this deployment has ever changed an agent
tool as such.

Interoperating with FlashRSI's algorithm is a *mapping*, not a vocabulary:
:func:`flashrsi_role` takes one of our roles to one of their five. It is
many-to-one on purpose -- three of ours land on their ``runtime`` -- so the
loss happens at the boundary where their scheme is coarser, and not inside our
own records. There is no inverse, because reading their ``runtime`` back would
have to guess which of weights, harness and train_script it meant, which is
the mistake this module no longer makes.

These are part roles and have nothing to do with ``multivac_rsi.spec.Role``, which
is an execution sandbox role.

**A candidate always executes whole.** :func:`execution_scope` returns every
part of the declaration whatever changed, because a partial execution makes two
scores incomparable.

No new trigger point is needed: the round boundary already commits, so
:meth:`VersionLedger.add` is called at that existing moment.

A version record also carries the declaration that produced it
(``declaration``), which is what lets an old run be replayed. ``launch_inputs``
is new, so runs that predate it cannot be replayed from the run directory; a
version is self-describing instead.
"""

from __future__ import annotations

import enum
import hashlib
import json
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from multivac_rsi import legacy_identifiers

SCHEMA_VERSION = "multivac_rsi.improvement_object.v1"

#: A part at least this large is digested by sampling rather than read whole.
LARGE_PART_BYTES = 64 * 1024 * 1024

#: Bytes read from the head and from the tail by the ``sampled`` digest.
SAMPLE_WINDOW_BYTES = 1024 * 1024


class ImprovementObjectError(ValueError):
    """An invalid declaration, manifest or version reference."""


class ObjectKind(str, enum.Enum):
    """What sort of thing a round changes.

    ``LOOP`` is not a convenience: a layer is a whole three-block cycle whose
    improvement object is the cycle below it, so without this kind layering
    cannot be declared and has to become a special mechanism instead.

    ``DECISION`` is the case where that rule was not applied, and it became
    exactly such a special mechanism: the layer coordinator wrote ``act["decision"]``
    into ``control/layer/activations.jsonl`` and candidate selection wrote
    ``heval/candidate_selection.json``, which holds the chosen attempt and no
    grounds. :class:`VersionResult` cannot stand in -- it says "v3 scored
    1.19" and cannot say "v3 was chosen over v2 and v4, on these grounds".
    A decision is per-event data, not a content-addressed artifact: the
    selection rule can be unchanged across rounds while every round's
    decision differs, so it is not an ``OPERATOR`` version either. It has its
    own typed record, :class:`Decision`, with grounds that cannot be omitted.
    """

    HARNESS = "harness"
    DATA = "data"
    WEIGHTS = "weights"
    OPERATOR = "operator"
    LOOP = "loop"
    DECISION = "decision"


class PartRole(str, enum.Enum):
    """Our part roles. Derived in the module docstring, which says why these.

    ``WEIGHTS``, ``HARNESS`` and ``TRAIN_SCRIPT`` are three values and not one,
    because a platform whose subject is self-improvement cannot have "the
    weights changed" and "the harness changed" be the same recorded fact.

    Not :class:`multivac_rsi.spec.Role`, which is an execution sandbox role, and not
    FlashRSI's five -- :func:`flashrsi_role` maps these onto those.
    """

    WEIGHTS = "weights"
    HARNESS = "harness"
    TRAIN_SCRIPT = "train_script"
    DATA = "data"
    SOLVER = "solver"
    SOLUTION = "solution"
    PROMPT = "prompt"
    SKILL = "skill"
    CONFIG = "config"


class DigestMode(str, enum.Enum):
    """How much of a part is read to digest it."""

    BYTES = "bytes"
    SAMPLED = "sampled"
    STAT = "stat"


#: The loose ``changed_surface`` strings the Monitor has always accepted,
#: mapped onto our roles. Every key is a token a submission in this deployment
#: actually used, or one the Monitor advertises; nothing here is invented.
#:
#: This covers the *tokens*. It does not cover the other 93% of real
#: submissions, which are paths (``solver/search/p006.py``) or whole sentences
#: ("run.sh, train.py: preference-target construction ..."): :func:`role_of`
#: returns ``None`` for those, as it always has. Guessing a role out of a path
#: would be a classifier pretending to be a lookup, so this stays a lookup and
#: the gap stays visible.
CHANGED_SURFACE_ROLES: Mapping[str, PartRole] = {
    "weights": PartRole.WEIGHTS,
    "harness": PartRole.HARNESS,
    "train_script": PartRole.TRAIN_SCRIPT,
    "data": PartRole.DATA,
    "training_data": PartRole.DATA,
    "dataset": PartRole.DATA,
    "solver": PartRole.SOLVER,
    "certificate": PartRole.SOLUTION,
    "certificates": PartRole.SOLUTION,
    "answers": PartRole.SOLUTION,
    "solution": PartRole.SOLUTION,
    "prompt": PartRole.PROMPT,
    "prompts": PartRole.PROMPT,
    "skill": PartRole.SKILL,
    "skills": PartRole.SKILL,
    "config": PartRole.CONFIG,
}


def role_of(surface: str) -> PartRole | None:
    """The role a free-form ``changed_surface`` names, or None."""
    return CHANGED_SURFACE_ROLES.get(str(surface or "").strip().lower())


#: FlashRSI's five part roles, in their order. Ours are not these; this is the
#: far side of the boundary and the only place their names belong.
FLASHRSI_PART_ROLES: tuple[str, ...] = ("prompt", "skill", "tool", "runtime", "config")

#: Each of our roles taken to one of FlashRSI's five, for registering their
#: algorithm's observe/edit scope. Many-to-one where their scheme is coarser:
#: ``weights``, ``harness`` and ``train_script`` all become their ``runtime``,
#: and that is the point -- the loss is here, at the boundary, and not in our
#: own records. There is no inverse; see the module docstring.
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


#: The role names this module used while it carried FlashRSI's five, and what
#: each one turned out to mean in the records that used it. ``tool`` resolves:
#: every use of it in this deployment -- ``examples/algorithm_packages/`` and
#: the run records -- was a solver. ``runtime`` does not resolve, and that is
#: the whole finding: ``shards`` in a weights object, ``runtime.json`` in a
#: harness object and the epfl6 ``solver`` were all stored under it.
RETIRED_PART_ROLES: Mapping[str, str] = {
    "tool": "solver",
    "runtime": "weights, harness, train_script, solver or config",
}


def _part_role(raw: Any) -> PartRole:
    """A role off a stored record, refusing a retired name by name."""
    text = str(raw)
    if text in RETIRED_PART_ROLES:
        raise ImprovementObjectError(
            f"part role {text!r} was retired with FlashRSI's five: a record that "
            f"uses it predates this taxonomy and meant one of "
            f"{RETIRED_PART_ROLES[text]}. Say which in the record rather than "
            "letting this module pick, which is the conflation the roles now avoid")
    return PartRole(text)


def flashrsi_role(role: PartRole | str) -> str:
    """The FlashRSI role one of ours maps to, for talking to their algorithm.

    Lossy by construction and only in this direction. Raises rather than
    guessing if a role is added here without deciding where it lands over
    there, because a silent default would put a new kind of change into their
    ``config`` bucket unnoticed.
    """
    wanted = PartRole(role)
    try:
        return FLASHRSI_ROLES[wanted]
    except KeyError:
        raise ImprovementObjectError(
            f"{wanted.value!r} has no FlashRSI role; decide which of "
            f"{FLASHRSI_PART_ROLES} it maps to before registering an algorithm "
            "that declares its scope by role") from None


#: The reserved part name a closed root's scan carries, holding the *paths* --
#: never the bytes -- that no declared part covers. A declaration may not use
#: it, or it could shadow the one entry that cannot be declared mutable.
UNDECLARED_PART = "(undeclared)"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _digest_json(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _digest_file(path: Path, mode: DigestMode) -> tuple[str, int]:
    """Digest one file under *mode*. Never reads more than two sample windows
    unless the mode is ``bytes``."""
    stat = path.stat()
    size = int(stat.st_size)
    if mode is DigestMode.STAT:
        return _digest_json({"size": size, "mtime_ns": int(stat.st_mtime_ns)}), size
    hasher = hashlib.sha256()
    hasher.update(str(size).encode())
    with path.open("rb") as stream:
        if mode is DigestMode.BYTES:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
            return hasher.hexdigest(), size
        hasher.update(b"\0head\0")
        hasher.update(stream.read(SAMPLE_WINDOW_BYTES))
        if size > SAMPLE_WINDOW_BYTES:
            stream.seek(max(size - SAMPLE_WINDOW_BYTES, SAMPLE_WINDOW_BYTES))
            hasher.update(b"\0tail\0")
            hasher.update(stream.read(SAMPLE_WINDOW_BYTES))
    return hasher.hexdigest(), size


def _choose_mode(size: int) -> DigestMode:
    return DigestMode.BYTES if size < LARGE_PART_BYTES else DigestMode.SAMPLED


@dataclass(frozen=True)
class ObjectPart:
    """One declared part: a name, a role, where it lives, and whether it may change.

    ``location`` is a reference, resolved against a root when the object is
    scanned. It is never a copy of the bytes, and a part may be a directory, in
    which case the files *directly reachable under it* are digested as that one
    part -- still only that subtree, never the whole object root.
    """

    name: str
    role: PartRole
    location: str
    mutable: bool = False
    digest_mode: DigestMode | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ImprovementObjectError("a part needs a name")
        if self.name.strip() == UNDECLARED_PART:
            raise ImprovementObjectError(
                f"{UNDECLARED_PART!r} is the reserved name for what no part declares; a "
                "declared part under that name would shadow it, and it is the one entry "
                "that may never be mutable")
        if not isinstance(self.location, str) or not self.location.strip():
            raise ImprovementObjectError(f"part {self.name!r} needs a location")
        if os.path.isabs(self.location) or ".." in Path(self.location).parts:
            raise ImprovementObjectError(
                f"part {self.name!r} location must be root-relative without '..'")
        object.__setattr__(self, "role", PartRole(self.role))
        if self.digest_mode is not None:
            object.__setattr__(self, "digest_mode", DigestMode(self.digest_mode))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "role": self.role.value,
                               "location": self.location, "mutable": bool(self.mutable)}
        if self.digest_mode is not None:
            out["digest_mode"] = self.digest_mode.value
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ObjectPart":
        return cls(name=str(raw["name"]), role=_part_role(raw["role"]),
                   location=str(raw["location"]), mutable=bool(raw.get("mutable", False)),
                   digest_mode=(DigestMode(str(raw["digest_mode"]))
                                if raw.get("digest_mode") else None))


@dataclass(frozen=True)
class PartDigest:
    """A scanned part: its reference and its digest, with no bytes carried."""

    name: str
    role: PartRole
    location: str
    digest: str
    digest_mode: DigestMode
    size_bytes: int
    mutable: bool
    present: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "role": self.role.value, "location": self.location,
                "digest": self.digest, "digest_mode": self.digest_mode.value,
                "size_bytes": int(self.size_bytes), "mutable": bool(self.mutable),
                "present": bool(self.present)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PartDigest":
        return cls(name=str(raw["name"]), role=_part_role(raw["role"]),
                   location=str(raw["location"]), digest=str(raw["digest"]),
                   digest_mode=DigestMode(str(raw["digest_mode"])),
                   size_bytes=int(raw["size_bytes"]), mutable=bool(raw["mutable"]),
                   present=bool(raw.get("present", True)))


@dataclass(frozen=True)
class VersionManifest:
    """The per-part digest manifest. Its digest is the object's identity."""

    object_id: str
    kind: ObjectKind
    root: str
    parts: tuple[PartDigest, ...]

    @property
    def manifest_digest(self) -> str:
        return _digest_json({"object_id": self.object_id, "kind": self.kind.value,
                             "parts": [p.to_dict() for p in self.parts]})

    @property
    def total_bytes(self) -> int:
        return sum(int(p.size_bytes) for p in self.parts)

    def part(self, name: str) -> PartDigest:
        for item in self.parts:
            if item.name == name:
                return item
        raise ImprovementObjectError(f"unknown part {name!r}")

    def digests(self) -> dict[str, str]:
        return {p.name: p.digest for p in self.parts}

    def to_dict(self) -> dict[str, Any]:
        return {"object_id": self.object_id, "kind": self.kind.value, "root": self.root,
                "manifest_digest": self.manifest_digest,
                "total_bytes": self.total_bytes,
                "parts": [p.to_dict() for p in self.parts]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "VersionManifest":
        return cls(object_id=str(raw["object_id"]), kind=ObjectKind(str(raw["kind"])),
                   root=str(raw.get("root") or ""),
                   parts=tuple(PartDigest.from_dict(p) for p in raw.get("parts", ())))


@dataclass(frozen=True)
class ObjectDeclaration:
    """What an improvement object says about itself before anything changes it."""

    object_id: str
    kind: ObjectKind
    parts: tuple[ObjectPart, ...]
    declared_by: str = "platform"
    inner_object_id: str | None = None
    note: str = ""
    #: Whether every path under this object's root belongs to a declared part.
    #: ``True`` makes a file written where nothing was declared a change (see
    #: :meth:`undeclared_paths`); ``False`` -- the default, and the only thing
    #: possible for an object rooted at a working directory that legitimately
    #: holds scratch files -- leaves such a file invisible, which is exactly the
    #: blind spot a closed root exists to close.
    closed_root: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id.strip():
            raise ImprovementObjectError("an improvement object needs an object_id")
        object.__setattr__(self, "kind", ObjectKind(self.kind))
        object.__setattr__(self, "parts", tuple(self.parts))
        if not self.parts:
            raise ImprovementObjectError(
                f"{self.object_id!r} declares no parts; an object with no parts has "
                "nothing to version")
        names = [p.name for p in self.parts]
        if len(set(names)) != len(names):
            raise ImprovementObjectError(f"{self.object_id!r} declares a part name twice")
        if self.kind is ObjectKind.LOOP and not (self.inner_object_id or "").strip():
            raise ImprovementObjectError(
                "a loop object names the object of the cycle below it "
                "(inner_object_id); that reference is what makes layering a "
                "declaration rather than a mechanism")
        if self.kind is not ObjectKind.LOOP and self.inner_object_id:
            raise ImprovementObjectError("only a loop object has an inner_object_id")

    # ---- declaration queries
    @property
    def roles(self) -> tuple[PartRole, ...]:
        return tuple(dict.fromkeys(p.role for p in self.parts))

    @property
    def mutable_roles(self) -> tuple[PartRole, ...]:
        return tuple(dict.fromkeys(p.role for p in self.parts if p.mutable))

    def mutable_parts(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.parts if p.mutable)

    def part(self, name: str) -> ObjectPart:
        for item in self.parts:
            if item.name == name:
                return item
        raise ImprovementObjectError(f"{self.object_id!r} declares no part {name!r}")

    def parts_in_role(self, role: PartRole | str) -> tuple[ObjectPart, ...]:
        wanted = PartRole(role)
        return tuple(p for p in self.parts if p.role is wanted)

    def narrowed_to(self, *, mutable_parts: Iterable[str]) -> "ObjectDeclaration":
        """A copy whose mutable set is the intersection with *mutable_parts*.

        Narrowing only. A declarer below the one that wrote this declaration can
        reach this, which is why there is no widening counterpart: see
        ``multivac_rsi.declarations`` for who may declare what.
        """
        keep = {str(x) for x in mutable_parts}
        return ObjectDeclaration(
            object_id=self.object_id, kind=self.kind, declared_by=self.declared_by,
            inner_object_id=self.inner_object_id, note=self.note,
            closed_root=self.closed_root,
            parts=tuple(ObjectPart(name=p.name, role=p.role, location=p.location,
                                   mutable=bool(p.mutable and p.name in keep),
                                   digest_mode=p.digest_mode)
                        for p in self.parts))

    # ---- scanning
    def undeclared_paths(self, root: str | Path, *,
                         limit: int | None = None) -> tuple[str, ...]:
        """Relative paths under *root* that no declared part covers.

        Path names only. Nothing here is opened, so identity stays "the declared
        parts" rather than a whole-tree hash, which is the reason :meth:`scan`
        does not read them. What this adds is that their *existence* stops being
        invisible: :func:`undeclared_changes` compares two manifests, a manifest
        holds exactly the declared parts, and so a file written where nothing was
        declared could not be seen by the one check whose whole job is to see it.
        The path-level tree diff was therefore being done outside the platform,
        by whoever needed it.
        """
        base = Path(root)
        covered = [base / part.location for part in self.parts]
        out: list[str] = []
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            if any(path == target or target in path.parents for target in covered):
                continue
            out.append(path.relative_to(base).as_posix())
            if limit is not None and len(out) >= int(limit):
                break
        return tuple(out)

    def scan(self, root: str | Path, *, missing_ok: bool = False) -> VersionManifest:
        """Digest the declared parts under *root*.

        Only declared locations are opened. An undeclared file beside a declared
        part -- a corrupt shard, a stray checkpoint -- is never read, which is
        the whole reason identity is not a whole-tree hash.

        A ``closed_root`` declaration additionally carries one
        :data:`UNDECLARED_PART` entry whose digest is over the *path names* that
        no part covers. Still nothing undeclared is opened; what changes is that
        adding or removing such a path is now a change rather than nothing.
        """
        base = Path(root)
        scanned: list[PartDigest] = []
        for part in self.parts:
            target = base / part.location
            if not target.exists():
                if not missing_ok:
                    raise ImprovementObjectError(
                        f"part {part.name!r} of {self.object_id!r} is not at "
                        f"{part.location!r} under the given root")
                scanned.append(PartDigest(
                    name=part.name, role=part.role, location=part.location,
                    digest="", digest_mode=part.digest_mode or DigestMode.STAT,
                    size_bytes=0, mutable=part.mutable, present=False))
                continue
            if target.is_dir():
                rows: list[tuple[str, str, int]] = []
                total = 0
                for child in sorted(p for p in target.rglob("*") if p.is_file()):
                    mode = part.digest_mode or _choose_mode(child.stat().st_size)
                    digest, size = _digest_file(child, mode)
                    rows.append((child.relative_to(target).as_posix(), digest, size))
                    total += size
                scanned.append(PartDigest(
                    name=part.name, role=part.role, location=part.location,
                    digest=_digest_json(rows),
                    digest_mode=part.digest_mode or DigestMode.BYTES,
                    size_bytes=total, mutable=part.mutable))
                continue
            mode = part.digest_mode or _choose_mode(target.stat().st_size)
            digest, size = _digest_file(target, mode)
            scanned.append(PartDigest(
                name=part.name, role=part.role, location=part.location, digest=digest,
                digest_mode=mode, size_bytes=size, mutable=part.mutable))
        if self.closed_root:
            # Names, not bytes. It is never mutable, so undeclared_changes
            # always reports it rather than letting a declaration allow it.
            scanned.append(PartDigest(
                name=UNDECLARED_PART, role=PartRole.CONFIG, location=".",
                digest=_digest_json(list(self.undeclared_paths(base))),
                digest_mode=DigestMode.STAT, size_bytes=0, mutable=False))
        return VersionManifest(object_id=self.object_id, kind=self.kind,
                               root=str(base), parts=tuple(scanned))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "object_id": self.object_id,
                               "kind": self.kind.value, "declared_by": self.declared_by,
                               "parts": [p.to_dict() for p in self.parts]}
        if self.closed_root:
            out["closed_root"] = True
        if self.inner_object_id:
            out["inner_object_id"] = self.inner_object_id
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ObjectDeclaration":
        known = {"schema_version", "object_id", "kind", "declared_by", "parts",
                 "inner_object_id", "note", "closed_root"}
        unknown = set(raw) - known
        if unknown:
            raise ImprovementObjectError(
                "declaration states what nothing reads: " + ", ".join(sorted(unknown)))
        version = raw.get("schema_version")
        if version is not None and legacy_identifiers.current(str(version)) != SCHEMA_VERSION:
            raise ImprovementObjectError(
                f"unsupported improvement-object schema_version: {version!r}")
        return cls(object_id=str(raw["object_id"]), kind=ObjectKind(str(raw["kind"])),
                   parts=tuple(ObjectPart.from_dict(p) for p in raw.get("parts", ())),
                   declared_by=str(raw.get("declared_by") or "platform"),
                   inner_object_id=(str(raw["inner_object_id"])
                                    if raw.get("inner_object_id") else None),
                   note=str(raw.get("note") or ""),
                   closed_root=bool(raw.get("closed_root", False)))

    @classmethod
    def load(cls, path: str | Path) -> "ObjectDeclaration":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ImprovementObjectError("an improvement-object declaration is a JSON object")
        return cls.from_dict(raw)


def changed_parts(before: VersionManifest, after: VersionManifest) -> tuple[str, ...]:
    """Part names whose digest differs between two manifests of the same object."""
    if before.object_id != after.object_id:
        raise ImprovementObjectError("two manifests of different objects are not comparable")
    old, new = before.digests(), after.digests()
    names = sorted(set(old) | set(new))
    return tuple(n for n in names if old.get(n) != new.get(n))


def undeclared_changes(declaration: ObjectDeclaration, before: VersionManifest,
                       after: VersionManifest) -> tuple[str, ...]:
    """Parts that changed although the declaration does not allow changing them.

    This is the pre-evaluation check the declaration exists for: a candidate
    that moved a part outside its declared mutable surface is not the candidate
    it claims to be.

    It iterates :func:`changed_parts`, which iterates the parts the two
    manifests hold -- the *declared* ones. On its own that misses the case it
    exists for: a file written at a path no part declares appears in neither
    manifest and is invisible. :data:`UNDECLARED_PART` is how that path becomes
    visible, and a ``closed_root`` declaration is what asks for it; an object
    rooted at a working directory cannot close its root, so for that one the
    blind spot remains and is the declaration's own statement about its surface.
    """
    allowed = set(declaration.mutable_parts())
    return tuple(name for name in changed_parts(before, after) if name not in allowed)


def load_declarations(raw: Any, *, declared_by: str) -> tuple[ObjectDeclaration, ...]:
    """Parse a list of object declarations, stamping the declarer from the caller.

    *declared_by* is an argument and never a key in the document being loaded,
    for the reason :func:`multivac_rsi.monitor.load_review_rules` gives: a file that
    names its own author can claim to be the platform. So a ``declared_by``
    inside a row is refused rather than quietly overwritten.
    :meth:`ObjectDeclaration.from_dict` still reads the key, because a version
    record in the ledger carries the declarer that was stamped when it was
    written.
    """
    if raw is None:
        return ()
    rows = raw.get("objects") if isinstance(raw, Mapping) else raw
    if not isinstance(rows, (list, tuple)):
        raise ImprovementObjectError(
            "improvement objects are a list of declarations, or an object with an "
            "'objects' list")
    out: list[ObjectDeclaration] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ImprovementObjectError(
                f"improvement object [{index}] must be an object")
        if "declared_by" in row:
            raise ImprovementObjectError(
                f"improvement object [{index}] names its own declarer; the declarer is "
                "stamped by whoever loaded the file")
        out.append(replace(ObjectDeclaration.from_dict(row), declared_by=str(declared_by)))
    ids = [item.object_id for item in out]
    if len(set(ids)) != len(ids):
        raise ImprovementObjectError("two improvement objects share an object_id")
    return tuple(out)


def execution_scope(declaration: ObjectDeclaration,
                    changed: Sequence[str] = ()) -> tuple[str, ...]:
    """Every part of the object, whatever changed.

    A candidate always executes whole. Running only the changed parts would be
    cheaper and would make the resulting score incomparable with every other
    score in the run, so *changed* is accepted and deliberately ignored except
    to refuse a name the declaration does not know.
    """
    for name in changed:
        declaration.part(str(name))
    return tuple(p.name for p in declaration.parts)


@dataclass(frozen=True)
class ObjectVersion:
    """One identifiable version of one improvement object."""

    version_id: str
    object_id: str
    sequence: int
    manifest: VersionManifest
    declaration: ObjectDeclaration
    produced_by: str
    parent: str | None = None
    author: str = ""
    note: str = ""
    at: float = 0.0
    reverts: str | None = None

    @property
    def manifest_digest(self) -> str:
        return self.manifest.manifest_digest

    def locate(self) -> dict[str, str]:
        """Where each part of this version lives. No bytes are read or copied."""
        root = Path(self.manifest.root)
        return {p.name: str(root / p.location) for p in self.manifest.parts}

    def verify(self, root: str | Path | None = None) -> tuple[str, ...]:
        """Re-scan and return the parts whose digest no longer matches.

        Retrieval of a tens-of-GB object is locating it and confirming it is
        still the recorded bytes, not copying it somewhere else.
        """
        current = self.declaration.scan(root if root is not None else self.manifest.root,
                                        missing_ok=True)
        return changed_parts(self.manifest, current)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "version_id": self.version_id,
            "object_id": self.object_id, "sequence": int(self.sequence),
            "manifest": self.manifest.to_dict(), "declaration": self.declaration.to_dict(),
            "produced_by": self.produced_by, "parent": self.parent,
            "author": self.author, "note": self.note, "at": float(self.at)}
        if self.reverts is not None:
            out["reverts"] = self.reverts
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ObjectVersion":
        return cls(version_id=str(raw["version_id"]), object_id=str(raw["object_id"]),
                   sequence=int(raw["sequence"]),
                   manifest=VersionManifest.from_dict(raw["manifest"]),
                   declaration=ObjectDeclaration.from_dict(raw["declaration"]),
                   produced_by=str(raw["produced_by"]),
                   parent=(str(raw["parent"]) if raw.get("parent") else None),
                   author=str(raw.get("author") or ""), note=str(raw.get("note") or ""),
                   at=float(raw.get("at") or 0.0),
                   reverts=(str(raw["reverts"]) if raw.get("reverts") else None))


class DecisionOutcome(str, enum.Enum):
    """What came of a choice.

    ``SELECTED`` and ``DECLINED`` are both decisions and both carry grounds:
    choosing to change nothing, having looked, is a decision. ``NO_DECISION``
    is the absence of one -- the step never answered -- and carries a reason
    instead of grounds, because there were none.
    """

    SELECTED = "selected"
    DECLINED = "declined"
    NO_DECISION = "no_decision"


@dataclass(frozen=True)
class Decision:
    """A choice a step made, and what it made it on.

    ``epfl6-layered-20261102b`` is why grounds are required rather than
    encouraged. Its layer worker image had no ``claude`` binary, so all three
    activations closed as ``{"kind": "pass", "note": "no decision within 40
    turns", "auto": true}`` -- byte for byte what a layer that had read the
    round and deliberately declined would write. The run looked like three
    rounds of layering, contained none, and was reported as the mechanism
    working. "No grounds, because the engine never ran" cannot be written as
    a decision here: a :class:`DecisionOutcome.SELECTED` or ``DECLINED``
    record without grounds is refused at construction, and the absence of a
    decision is its own outcome with its own reason.

    *considered* is the candidate set, *selected* the member chosen,
    *grounds* why, and *from_versions* the versions the decision was made
    from. ``detail`` is for extras only; it is never where grounds live,
    because untyped free-form is why nothing can require them today.
    """

    decision_id: str
    object_id: str
    step: str
    outcome: DecisionOutcome
    considered: tuple[str, ...] = ()
    selected: str | None = None
    grounds: str = ""
    reason: str = ""
    from_versions: tuple[str, ...] = ()
    author: str = ""
    at: float = 0.0
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.decision_id).strip() or not str(self.object_id).strip():
            raise ImprovementObjectError("a decision names itself and the object it is about")
        if not str(self.step).strip():
            raise ImprovementObjectError(
                "a decision names the step that made it; one nobody can attribute "
                "is worth less than none")
        outcome = DecisionOutcome(self.outcome)
        object.__setattr__(self, "outcome", outcome)
        object.__setattr__(self, "considered", tuple(str(item) for item in self.considered))
        object.__setattr__(self, "from_versions", tuple(str(item) for item in self.from_versions))
        if outcome is DecisionOutcome.NO_DECISION:
            if self.selected is not None:
                raise ImprovementObjectError("a no-decision selected nothing")
            if str(self.grounds).strip():
                raise ImprovementObjectError(
                    "a no-decision has no grounds -- that is what makes it one; "
                    "say why there was no decision in reason")
            if not str(self.reason).strip():
                raise ImprovementObjectError("a no-decision records why no decision was made")
            return
        if not str(self.grounds).strip():
            raise ImprovementObjectError(
                "a decision records the grounds it was made on; without them it "
                "cannot be told apart from no decision at all")
        if outcome is DecisionOutcome.DECLINED:
            if self.selected is not None:
                raise ImprovementObjectError("a declined decision selected no member of the set")
            return
        if not str(self.selected or "").strip():
            raise ImprovementObjectError("a selected decision names the member it selected")
        if self.selected not in self.considered:
            raise ImprovementObjectError(
                f"the selected member {self.selected!r} is not in the candidate set it was chosen from")

    def is_decision(self) -> bool:
        """Whether a choice was actually made. ``False`` for a stall."""
        return self.outcome is not DecisionOutcome.NO_DECISION

    def to_dict(self) -> dict[str, Any]:
        return {"decision_id": self.decision_id, "object_id": self.object_id,
                "kind": ObjectKind.DECISION.value, "step": self.step,
                "outcome": self.outcome.value, "considered": list(self.considered),
                "selected": self.selected, "grounds": self.grounds, "reason": self.reason,
                "from_versions": list(self.from_versions), "author": self.author,
                "at": float(self.at), "detail": dict(self.detail)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Decision":
        return cls(decision_id=str(raw["decision_id"]), object_id=str(raw["object_id"]),
                   step=str(raw.get("step") or ""), outcome=DecisionOutcome(raw["outcome"]),
                   considered=tuple(str(item) for item in (raw.get("considered") or ())),
                   selected=(str(raw["selected"]) if raw.get("selected") else None),
                   grounds=str(raw.get("grounds") or ""), reason=str(raw.get("reason") or ""),
                   from_versions=tuple(str(item) for item in (raw.get("from_versions") or ())),
                   author=str(raw.get("author") or ""), at=float(raw.get("at") or 0.0),
                   detail=dict(raw.get("detail") or {}))


@dataclass(frozen=True)
class VersionResult:
    """A result a version later obtained. Written after the version, by its step."""

    version_id: str
    metric: str
    value: float
    profile_id: str = ""
    step: str = ""
    billed: bool = True
    at: float = 0.0
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"version_id": self.version_id, "metric": self.metric,
                "value": float(self.value), "profile_id": self.profile_id,
                "step": self.step, "billed": bool(self.billed), "at": float(self.at),
                "detail": dict(self.detail)}


def _now() -> float:
    import time
    return time.time()


class VersionLedger:
    """Append-only versions and results for the objects of one run.

    Three logs under *root*: ``versions.jsonl`` (order and derivation),
    ``results.jsonl`` (what each version later obtained) and
    ``decisions.jsonl`` (which choices were made, on what grounds, and which
    activations produced no choice at all). Append-only because a ledger a
    later round can rewrite answers no question about an earlier one.

    Decisions live here rather than in a side file so that one read answers
    "was a decision actually made?". ``control/layer/activations.jsonl``
    recorded a stall and a deliberate pass identically, and nothing that read
    it could tell them apart.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.versions_log = self.root / "versions.jsonl"
        self.results_log = self.root / "results.jsonl"
        self.decisions_log = self.root / "decisions.jsonl"
        self._lock = threading.RLock()

    # ---- reading
    def _rows(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                out.append(row)
        return out

    def versions(self, object_id: str | None = None) -> list[ObjectVersion]:
        with self._lock:
            rows = [ObjectVersion.from_dict(r) for r in self._rows(self.versions_log)]
        if object_id is None:
            return rows
        return [v for v in rows if v.object_id == object_id]

    def get(self, version_id: str) -> ObjectVersion:
        with self._lock:
            for version in self.versions():
                if version.version_id == version_id:
                    return version
        raise ImprovementObjectError(f"unknown version {version_id!r}")

    def latest(self, object_id: str) -> ObjectVersion | None:
        rows = self.versions(object_id)
        return rows[-1] if rows else None

    def lineage(self, version_id: str) -> list[ObjectVersion]:
        """Root-first derivation chain ending at *version_id*."""
        by_id = {v.version_id: v for v in self.versions()}
        if version_id not in by_id:
            raise ImprovementObjectError(f"unknown version {version_id!r}")
        chain: list[ObjectVersion] = []
        seen: set[str] = set()
        cursor: str | None = version_id
        while cursor is not None:
            if cursor in seen:
                raise ImprovementObjectError(f"version lineage loops at {cursor!r}")
            seen.add(cursor)
            node = by_id[cursor]
            chain.append(node)
            cursor = node.parent
        chain.reverse()
        return chain

    def children(self, version_id: str) -> list[ObjectVersion]:
        return [v for v in self.versions() if v.parent == version_id]

    def results(self, version_id: str, *, billed_only: bool = False) -> list[VersionResult]:
        out: list[VersionResult] = []
        with self._lock:
            rows = self._rows(self.results_log)
        for row in rows:
            if str(row.get("version_id")) != version_id:
                continue
            if billed_only and not bool(row.get("billed", True)):
                continue
            out.append(VersionResult(
                version_id=str(row["version_id"]), metric=str(row.get("metric") or ""),
                value=float(row.get("value") or 0.0),
                profile_id=str(row.get("profile_id") or ""), step=str(row.get("step") or ""),
                billed=bool(row.get("billed", True)), at=float(row.get("at") or 0.0),
                detail=dict(row.get("detail") or {})))
        return out

    def decisions(self, object_id: str | None = None, *, made_only: bool = False) -> list[Decision]:
        """Every decision record, oldest first; ``made_only`` drops the stalls."""
        out: list[Decision] = []
        with self._lock:
            rows = self._rows(self.decisions_log)
        for row in rows:
            try:
                decision = Decision.from_dict(row)
            except (ImprovementObjectError, KeyError, ValueError):
                continue
            if object_id is not None and decision.object_id != object_id:
                continue
            if made_only and not decision.is_decision():
                continue
            out.append(decision)
        return out

    def trace(self, version_id: str) -> dict[str, Any]:
        """The traceability answer: which step made it, and what it then obtained."""
        version = self.get(version_id)
        return {"version_id": version.version_id, "object_id": version.object_id,
                "kind": version.manifest.kind.value, "produced_by": version.produced_by,
                "parent": version.parent, "sequence": version.sequence,
                "manifest_digest": version.manifest_digest,
                "lineage": [v.version_id for v in self.lineage(version_id)],
                "results": [r.to_dict() for r in self.results(version_id)],
                "decisions": [d.to_dict() for d in self.decisions()
                              if version_id in d.from_versions or d.selected == version_id]}

    # ---- writing
    def add(self, declaration: ObjectDeclaration, manifest: VersionManifest, *,
            produced_by: str, author: str = "", note: str = "",
            parent: str | None = None, reverts: str | None = None) -> ObjectVersion:
        """Record one version.

        *produced_by* is the step that made it and must be given: a version
        nobody can attribute to a step is exactly the traceability hole this
        feature exists to close. The round boundary already commits, so that
        existing moment is where this is called from.
        """
        if declaration.object_id != manifest.object_id:
            raise ImprovementObjectError("the declaration and the manifest name different objects")
        if declaration.kind is not manifest.kind:
            raise ImprovementObjectError("the declaration and the manifest disagree on the kind")
        if not isinstance(produced_by, str) or not produced_by.strip():
            raise ImprovementObjectError(
                "a version names the step that produced it; without it the version "
                "cannot be traced back and the record is worth less than none")
        with self._lock:
            existing = self.versions()
            same = [v for v in existing if v.object_id == declaration.object_id]
            if parent is None and same:
                parent = same[-1].version_id
            if parent is not None and not any(v.version_id == parent for v in existing):
                raise ImprovementObjectError(f"unknown parent version {parent!r}")
            if reverts is not None and not any(v.version_id == reverts for v in existing):
                raise ImprovementObjectError(f"unknown reverted version {reverts!r}")
            sequence = len(same)
            version = ObjectVersion(
                version_id=f"{declaration.object_id}@v{sequence:04d}",
                object_id=declaration.object_id, sequence=sequence, manifest=manifest,
                declaration=declaration, produced_by=produced_by.strip(), parent=parent,
                author=author, note=str(note)[:4000], at=_now(), reverts=reverts)
            self.root.mkdir(parents=True, exist_ok=True)
            with self.versions_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(version.to_dict(), ensure_ascii=False) + "\n")
        return version

    def record_result(self, version_id: str, *, metric: str, value: float,
                      profile_id: str = "", step: str = "", billed: bool = True,
                      detail: Mapping[str, Any] | None = None) -> VersionResult:
        """Bind a result to the version that obtained it."""
        self.get(version_id)
        result = VersionResult(version_id=version_id, metric=str(metric), value=float(value),
                               profile_id=str(profile_id), step=str(step), billed=bool(billed),
                               at=_now(), detail=dict(detail or {}))
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.results_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        return result

    def record_decision(self, decision: Decision) -> Decision:
        """Append one decision, made or not made.

        It takes a built :class:`Decision` so that the record is validated
        before anything is written: a choice with no grounds never reaches the
        log at all.
        """
        if not isinstance(decision, Decision):
            raise ImprovementObjectError("record_decision takes a Decision")
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.decisions_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")
        return decision

    def commit_boundary(self, declaration: ObjectDeclaration, root: str | Path, *,
                        produced_by: str, author: str = "", note: str = "",
                        missing_ok: bool = False, parent: str | None = None,
                        reverts: str | None = None) -> ObjectVersion:
        """Scan and record in one call, for use at the round boundary."""
        return self.add(declaration, declaration.scan(root, missing_ok=missing_ok),
                        produced_by=produced_by, author=author, note=note,
                        parent=parent, reverts=reverts)


__all__ = [
    "CHANGED_SURFACE_ROLES",
    "FLASHRSI_PART_ROLES",
    "RETIRED_PART_ROLES",
    "FLASHRSI_ROLES",
    "UNDECLARED_PART",
    "Decision",
    "DecisionOutcome",
    "DigestMode",
    "ImprovementObjectError",
    "LARGE_PART_BYTES",
    "ObjectDeclaration",
    "ObjectKind",
    "ObjectPart",
    "ObjectVersion",
    "PartDigest",
    "PartRole",
    "SAMPLE_WINDOW_BYTES",
    "SCHEMA_VERSION",
    "VersionLedger",
    "VersionManifest",
    "VersionResult",
    "changed_parts",
    "execution_scope",
    "flashrsi_role",
    "load_declarations",
    "role_of",
    "undeclared_changes",
]
