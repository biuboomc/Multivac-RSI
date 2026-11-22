"""Persist / restore iterable harness surfaces via ArtifactStore."""

from __future__ import annotations

from pathlib import Path

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.candidate import ArtifactRef, Candidate, CandidateKind, new_candidate_id
from multivac_rsi.runner.workspace import HarnessSurface, ensure_all_surfaces


def snapshot_surface(store: ArtifactStore, workdir: Path | str, engine: str) -> ArtifactRef:
    surf = HarnessSurface(Path(workdir), engine)
    surf.ensure()
    blob = surf.snapshot_tar_bytes()
    return store.add_bytes(blob, name=f"harness-{engine}.tar.gz")


def restore_surface(store: ArtifactStore, ref: ArtifactRef, workdir: Path | str, engine: str) -> None:
    path = store.resolve(ref)
    blob = path.read_bytes()
    HarnessSurface(Path(workdir), engine).restore_tar_bytes(blob)


def snapshot_all_surfaces(store: ArtifactStore, workdir: Path | str,
                          engines: tuple[str, ...] | None = None) -> Candidate:
    """Bundle all engine surfaces into one COMPOSITE candidate for Archive.submit.

    ``engines`` defaults to every registered engine, read when the snapshot is
    taken: as an argument default it was read once at import instead.
    """
    if engines is None:
        from multivac_rsi.harness_engine import harness_engine_names

        engines = harness_engine_names()
    ensure_all_surfaces(Path(workdir), engines)
    refs: list[ArtifactRef] = []
    for eng in engines:
        refs.append(snapshot_surface(store, workdir, eng))
    return Candidate(
        id=new_candidate_id(),
        kind=CandidateKind.COMPOSITE,
        artifacts=tuple(refs),
        description="harness behavior surfaces snapshot",
        meta={"kind": "harness_surfaces", "engines": list(engines)},
    )


__all__ = ["snapshot_surface", "restore_surface", "snapshot_all_surfaces"]
