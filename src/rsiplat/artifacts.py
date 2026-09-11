"""Host-side content-addressed artifact store ([8]).

Agents receive ``ArtifactRef``s; only the host resolves them to paths. Every
byte string that crosses the execution boundary (in either direction) goes
through here, so provenance is one lookup away.
"""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path

from rsiplat.candidate import ArtifactRef


def _hash_path(p: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    if p.is_dir():
        for f in sorted(x for x in p.rglob("*") if x.is_file()):
            rel = f.relative_to(p).as_posix().encode()
            h.update(len(rel).to_bytes(4, "big") + rel)
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
                    size += len(chunk)
    else:
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
                size += len(chunk)
    return h.hexdigest(), size


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, Path] = {}

    def add_path(self, src: str | Path, name: str | None = None) -> ArtifactRef:
        src = Path(src)
        if not src.exists():
            raise FileNotFoundError(src)
        sha, size = _hash_path(src)
        art_id = "art-" + uuid.uuid4().hex[:12]
        dst_dir = self.root / art_id
        dst_dir.mkdir(parents=True)
        dst = dst_dir / (name or src.name)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        ref = ArtifactRef(id=art_id, sha256=sha, size_bytes=size, name=name or src.name, is_dir=src.is_dir())
        self._index[art_id] = dst
        return ref

    def add_bytes(self, data: bytes, name: str) -> ArtifactRef:
        art_id = "art-" + uuid.uuid4().hex[:12]
        dst_dir = self.root / art_id
        dst_dir.mkdir(parents=True)
        dst = dst_dir / name
        dst.write_bytes(data)
        ref = ArtifactRef(id=art_id, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), name=name)
        self._index[art_id] = dst
        return ref

    def add_text(self, text: str, name: str) -> ArtifactRef:
        return self.add_bytes(text.encode("utf-8"), name)

    def resolve(self, ref: ArtifactRef) -> Path:
        """Host-only. Verifies the hash on every access so a tampered store is detected."""
        p = self._index.get(ref.id)
        if p is None:
            cand = list((self.root / ref.id).iterdir()) if (self.root / ref.id).exists() else []
            if len(cand) != 1:
                raise KeyError(f"unknown artifact {ref.id}")
            p = cand[0]
            self._index[ref.id] = p
        sha, _ = _hash_path(p)
        if sha != ref.sha256:
            raise ValueError(f"artifact {ref.id} hash mismatch: expected {ref.sha256[:10]}, got {sha[:10]}")
        return p

    def read_text(self, ref: ArtifactRef) -> str:
        return self.resolve(ref).read_text(encoding="utf-8")
