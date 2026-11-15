"""Sealing: material a role must never hold, recognised by content.

A run names the material the Agent must never hold before evaluation
(held-out instances). A staged file whose bytes equal a sealed file is refused
whatever its name or channel: the same spectrum copied under a dev name is
still the held-out spectrum. Sealing is not a visibility choice and no run or
Agent setting relaxes it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from rsiplat.observation.errors import ObservationError


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sealed_digests(paths: Iterable) -> frozenset:
    """Content digests of every regular file under the sealed paths."""
    found = set()
    for item in paths:
        item = Path(item)
        if item.is_symlink():
            raise ObservationError("sealed material must not be a link: " + item.name)
        files = [item] if item.is_file() else sorted(p for p in item.rglob("*") if p.is_file()) if item.is_dir() else None
        if files is None:
            raise ObservationError("sealed material is missing: " + item.name)
        found.update(sha256_file(path) for path in files)
    return frozenset(found)


def refuse_sealed(files, sealed, *, holder="the Agent stage") -> None:
    """Raise when any ``(path, rel)`` in ``files`` has the bytes of sealed material."""
    if not sealed:
        return
    for path, rel in files:
        if not path.is_symlink() and path.is_file() and sha256_file(path) in sealed:
            raise ObservationError(holder + " holds sealed material: " + rel)
