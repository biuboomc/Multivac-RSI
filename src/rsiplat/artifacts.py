"""Host-side content-addressed artifact store ([8]).

Agents receive ``ArtifactRef``s; only the host resolves them to paths. Every
byte string that crosses the execution boundary (in either direction) goes
through here, so provenance is one lookup away.
"""

from __future__ import annotations

import hashlib
import os
import stat
from itertools import chain
import shutil
import uuid
from pathlib import Path

from rsiplat.candidate import ArtifactRef


class ArtifactSizeLimit(ValueError):
    """The detached copy reached its configured content-byte limit."""


class _CopyBudget:
    def __init__(self,limit):self.remaining=limit

    def copy(self,source,output):
        while True:
            chunk=source.read(min(1<<20,self.remaining+1))
            if not chunk:return
            if len(chunk)>self.remaining:raise ArtifactSizeLimit('artifact exceeds configured copy byte limit')
            output.write(chunk);self.remaining-=len(chunk)


def _discard_snapshot(directory):
    root=directory.resolve()
    def writable_remove(function,path,error):
        target=Path(path).resolve()
        if target!=root and root not in target.parents:raise ValueError('artifact cleanup path escaped its temporary directory')
        os.chmod(path,stat.S_IRUSR|stat.S_IWUSR|stat.S_IXUSR)
        function(path)
    shutil.rmtree(directory,onerror=writable_remove)


def _reject_links(p: Path) -> None:
    for item in chain((p,),p.rglob("*")):
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode) or getattr(item,"is_junction",lambda:False)() or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError("artifact cannot contain links or special files")


def _copy_fd(source_fd: int, destination: Path, budget=None) -> None:
    mode = os.fstat(source_fd).st_mode
    if stat.S_ISDIR(mode):
        destination.mkdir()
        for name in sorted(os.listdir(source_fd)):
            entry = os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=source_fd)
            try:
                _copy_fd(entry,destination/name,budget)
            finally:
                os.close(entry)
        os.chmod(destination,stat.S_IMODE(mode) & 0o777)
    elif stat.S_ISREG(mode):
        with os.fdopen(os.dup(source_fd),"rb") as source, destination.open("wb") as output:
            if budget is None:shutil.copyfileobj(source,output,1<<20)
            else:budget.copy(source,output)
        os.chmod(destination,stat.S_IMODE(mode) & 0o777)
    else:
        raise ValueError("artifact cannot contain links or special files")


def _copy_scoped(source: Path, destination: Path, root: Path, budget=None) -> None:
    relative = source.relative_to(root)
    if '..' in relative.parts:
        raise ValueError("artifact source escapes its scope")
    descriptor = os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        for part in relative.parts:
            next_fd = os.open(part,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_fd
        _copy_fd(descriptor,destination,budget)
    except OSError as error:
        raise ValueError("artifact source changed or contains an unsafe path") from error
    finally:
        os.close(descriptor)


def _copy_bounded_path(source,destination,budget):
    """Portable bounded copy; POSIX scoped callers use descriptor traversal."""
    mode=source.lstat().st_mode
    if source.is_symlink() or getattr(source,'is_junction',lambda:False)():
        raise ValueError('artifact cannot contain links')
    if stat.S_ISDIR(mode):
        destination.mkdir()
        for child in sorted(source.iterdir()):_copy_bounded_path(child,destination/child.name,budget)
    elif stat.S_ISREG(mode):
        flags=os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0)|getattr(os,'O_BINARY',0)
        descriptor=os.open(source,flags)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):raise ValueError('artifact source changed to an unsafe type')
            with os.fdopen(os.dup(descriptor),'rb') as stream,destination.open('wb') as output:
                budget.copy(stream,output)
        finally:os.close(descriptor)
    else:raise ValueError('artifact cannot contain special files')
    os.chmod(destination,stat.S_IMODE(mode)&0o777)


def _hash_path(p: Path) -> tuple[str, int]:
    _reject_links(p)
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


def path_identity(path: str | Path) -> dict:
    """Read a source identity using the same link checks and digest as snapshots."""
    source=Path(path)
    sha,size=_hash_path(source)
    return {'sha256':sha,'size_bytes':size,'is_dir':source.is_dir()}


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, Path] = {}

    def add_path(self, src: str | Path, name: str | None = None, *, source_root: Path | None = None,
                 max_bytes: int | None = None) -> ArtifactRef:
        src = Path(src)
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes<0):
            raise ValueError('artifact max_bytes must be a nonnegative integer or null')
        budget=_CopyBudget(max_bytes) if max_bytes is not None else None
        label = Path(name or src.name)
        if label.is_absolute() or '..' in label.parts or label.name in {'','.','..'}:
            raise ValueError("artifact name must stay inside its storage directory")
        if not src.exists():
            raise FileNotFoundError(src)
        _reject_links(src)
        art_id = "art-" + uuid.uuid4().hex[:12]
        dst_dir = self.root / art_id
        dst_dir.mkdir(parents=True)
        dst = dst_dir / label
        dst.parent.mkdir(parents=True,exist_ok=True)
        try:
            if source_root is not None and os.name == 'posix':
                if budget is None:_copy_scoped(src,dst,Path(source_root).resolve())
                else:_copy_scoped(src,dst,Path(source_root).resolve(),budget)
            elif budget is not None:
                _copy_bounded_path(src,dst,budget)
            elif src.is_dir():
                shutil.copytree(src,dst,symlinks=True)
            else:
                shutil.copy2(src,dst,follow_symlinks=False)
            # Hash the detached snapshot, never re-open the Agent's live tree.
            sha, size = _hash_path(dst)
        except Exception:
            if dst_dir.resolve().parent!=self.root.resolve():
                raise ValueError('artifact temporary cleanup target changed outside its store')
            _discard_snapshot(dst_dir)
            raise
        ref = ArtifactRef(id=art_id, sha256=sha, size_bytes=size, name=name or src.name, is_dir=dst.is_dir())
        self._index[art_id] = dst
        return ref

    def add_bytes(self, data: bytes, name: str) -> ArtifactRef:
        label = Path(name)
        if label.is_absolute() or '..' in label.parts or label.name in {'','.','..'}:
            raise ValueError("artifact name must stay inside its storage directory")
        art_id = "art-" + uuid.uuid4().hex[:12]
        dst_dir = self.root / art_id
        dst_dir.mkdir(parents=True)
        dst = dst_dir / label
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(data)
        ref = ArtifactRef(id=art_id, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), name=name)
        self._index[art_id] = dst
        return ref

    def add_text(self, text: str, name: str) -> ArtifactRef:
        return self.add_bytes(text.encode("utf-8"), name)

    def resolve(self, ref: ArtifactRef) -> Path:
        """Host-only. Verifies the hash on every access so a tampered store is detected."""
        if type(ref.size_bytes) is not int or ref.size_bytes<0 or type(ref.is_dir) is not bool:
            raise ValueError('artifact metadata is invalid')
        if not ref.id or ref.id in {'.','..'} or '/' in ref.id or '\\' in ref.id or Path(ref.id).is_absolute():
            raise ValueError("artifact id must be a single identifier")
        p = self._index.get(ref.id)
        if p is None:
            if ref.name:
                label=Path(ref.name)
                if label.is_absolute() or '..' in label.parts or label.name in {'','.','..'}:
                    raise ValueError('artifact name must stay inside its storage directory')
                p=self.root/ref.id/label
                if not p.exists():raise KeyError(f'unknown artifact {ref.id}')
            else:
                cand = list((self.root / ref.id).iterdir()) if (self.root / ref.id).exists() else []
                if len(cand) != 1:raise KeyError(f"unknown artifact {ref.id}")
                p = cand[0]
            self._index[ref.id] = p
        if not p.resolve().is_relative_to(self.root.resolve()):raise ValueError('artifact escaped its store')
        current=p
        while current!=self.root:
            if current.is_symlink() or getattr(current,'is_junction',lambda:False)():raise ValueError('artifact path contains links')
            if current.parent==current:raise ValueError('artifact path escaped its root')
            current=current.parent
        _reject_links(p)
        sha, size = _hash_path(p)
        if sha != ref.sha256:
            raise ValueError(f"artifact {ref.id} hash mismatch: expected {ref.sha256[:10]}, got {sha[:10]}")
        if size!=ref.size_bytes or p.is_dir()!=ref.is_dir:raise ValueError('artifact size or type differs')
        return p

    def read_text(self, ref: ArtifactRef) -> str:
        return self.resolve(ref).read_text(encoding="utf-8")
