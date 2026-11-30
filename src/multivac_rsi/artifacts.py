"""Host-side content-addressed artifact store ([8]).

Agents receive ``ArtifactRef``s; only the host resolves them to paths. Every
byte string that crosses the execution boundary (in either direction) goes
through here, so provenance is one lookup away.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import hashlib
import json
import os
import stat
import time
from itertools import chain
import shutil
import uuid
from pathlib import Path

from multivac_rsi.candidate import ArtifactRef


#: Build droppings a candidate snapshot leaves out: what an interpreter or a
#: build writes beside the program as a side effect of *running* it, never
#: what the program is. An Agent that ran its solver once before submitting
#: shipped ``solver/__pycache__/*.pyc`` inside a scored candidate (tasr26 run
#: 20261115c, ``att-7133dad5c8``): bytes nobody wrote, in the candidate's
#: digest, so two submissions of the same source could differ by a cache
#: file and one candidate's identity depended on which Python had run it.
#: This is the declared rule, matched on each path component by
#: :func:`fnmatch.fnmatch`; it applies to every snapshot the evaluation
#: Broker freezes from a workspace (candidates and references), and what it
#: dropped is recorded on the frozen candidate (``snapshot_dropped``).
CANDIDATE_SNAPSHOT_EXCLUDES = ("__pycache__", "*.pyc", "*.pyo")


def snapshot_droppings(root: Path, patterns=CANDIDATE_SNAPSHOT_EXCLUDES) -> list[str]:
    """The paths under ``root`` that ``patterns`` excludes, outermost first, sorted.

    A directory that matches stands for everything below it, so its children
    are not listed again. ``root`` itself is never excluded.
    """
    from fnmatch import fnmatch
    root = Path(root)
    if not patterns or not root.is_dir() or root.is_symlink():
        return []
    found: list[str] = []

    def walk(directory: Path) -> None:
        for child in sorted(directory.iterdir()):
            if any(fnmatch(child.name, pattern) for pattern in patterns):
                found.append(child.relative_to(root).as_posix())
            elif child.is_dir() and not child.is_symlink():
                walk(child)
    walk(root)
    return found


def _prune_snapshot(root: Path, patterns) -> list[str]:
    """Remove the excluded paths from a store-owned snapshot; returns what went."""
    dropped = snapshot_droppings(root, patterns)
    for relative in dropped:
        target = root / relative
        parent = target.parent
        os.chmod(parent, stat.S_IMODE(parent.lstat().st_mode) | stat.S_IWUSR | stat.S_IXUSR)
        if target.is_dir() and not target.is_symlink():
            def writable_remove(function, path, error):
                os.chmod(os.path.dirname(path), stat.S_IRWXU)
                function(path)
            for directory in [target, *(p for p in target.rglob("*") if p.is_dir() and not p.is_symlink())]:
                os.chmod(directory, stat.S_IMODE(directory.lstat().st_mode) | stat.S_IRWXU)
            shutil.rmtree(target, onerror=writable_remove)
        else:
            target.unlink()
    return dropped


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


def remove_tree(directory) -> None:
    """Remove a tree the platform owns, even one copied from a read-only asset.

    Widening is bounded by the tree being removed: a cleanup path that resolved
    outside it is an error, not something to chmod.
    """
    _discard_snapshot(Path(directory))


def _discard_snapshot(directory):
    root=directory.resolve()
    def writable_remove(function,path,error):
        target=Path(path).resolve()
        if target!=root and root not in target.parents:raise ValueError('artifact cleanup path escaped its temporary directory')
        # Removing an entry needs write permission on the directory that holds
        # it, so widening only the entry itself leaves a read-only parent
        # refusing the retry -- and a snapshot copied from a read-only asset
        # arrives with every directory read-only.
        parent=target.parent
        if parent==root or root in parent.parents:
            os.chmod(parent,stat.S_IMODE(parent.stat().st_mode)|stat.S_IRWXU)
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


def _hash_path(p: Path, skip=None) -> tuple[str, int]:
    _reject_links(p)
    h = hashlib.sha256()
    size = 0
    if p.is_dir():
        for f in sorted(x for x in p.rglob("*") if x.is_file() and not (skip and skip(x.relative_to(p)))):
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


def path_identity(path: str | Path, skip=None) -> dict:
    """Read a source identity using the same link checks and digest as snapshots.

    ``skip`` is a predicate on each file's path relative to ``path``; the files it
    accepts are left out of the digest and out of the size. A caller that passes one
    must leave the same files out of every copy it compares against the result.
    The link check still covers the whole tree, and a caller that passes nothing
    gets exactly the digest it got before this parameter existed.
    """
    source=Path(path)
    sha,size=_hash_path(source,skip)
    return {'sha256':sha,'size_bytes':size,'is_dir':source.is_dir()}


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():shutil.rmtree(path)
    else:path.unlink()


def _link_tree(source: Path, destination: Path) -> None:
    if source.is_dir():
        destination.mkdir()
        for child in sorted(source.iterdir()):_link_tree(child,destination/child.name)
    else:
        os.link(source,destination)


def _allow_rename(path: Path) -> int | None:
    """Make a directory renamable; returns the mode it had, or None if untouched.

    ``rename(2)`` updates the moved directory's own ``..`` entry, so it needs
    write permission on *that directory*, not only on its parents.
    ``shutil.copytree`` copies the source's modes, so a snapshot of a read-only
    asset is a read-only directory -- and every base-model tree is read-only.
    Moving one into the object store therefore failed with ``EACCES``, which
    ``ObjectStore.adopt`` turns into ``None`` and sharing gives up on without a
    word: two 51.77 GiB copies of one 27B base sat in accept05-osworld-1125h,
    103.54 GiB that no reclamation tool could see. The path passed here is
    always the platform's own detached snapshot, never the asset it came from.
    """
    if path.is_symlink() or not path.is_dir():
        return None
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & stat.S_IWUSR:
        return None
    try:
        os.chmod(path, mode | stat.S_IRWXU)
    except OSError:
        return None
    return mode


def link_or_copy_tree(source: str | Path, destination: str | Path) -> Path:
    """Hard-link a sealed tree into a new destination, copying when links are unavailable."""
    source,destination=Path(source),Path(destination)
    _reject_links(source)
    destination.parent.mkdir(parents=True,exist_ok=True)
    try:
        _link_tree(source,destination)
    except OSError as error:
        if error.errno==errno.EEXIST:raise
        if destination.exists():_remove_path(destination)
        if source.is_dir():shutil.copytree(source,destination)
        else:shutil.copy2(source,destination)
    return destination


SEALED_MARKER = ".sealed"


def is_sealed_artifact(path: str | Path) -> bool:
    """Return True when ``path`` sits in a host-sealed artifact directory."""
    target = Path(path)
    marker = target.parent / SEALED_MARKER
    return target.exists() and not target.is_symlink() and marker.is_file() and not marker.is_symlink()


def _is_sealed_readonly_tree(path: Path) -> bool:
    """Return True when ``path`` has a host seal marker and every regular file is read-only."""
    target = Path(path)
    if not is_sealed_artifact(target):
        return False
    for item in chain((target,), target.rglob("*") if target.is_dir() else ()):
        st = item.lstat()
        mode = st.st_mode
        if stat.S_ISLNK(mode) or getattr(item, "is_junction", lambda: False)():
            return False
        if stat.S_ISREG(mode):
            if (stat.S_IMODE(mode) & 0o222) != 0:
                return False
        elif not stat.S_ISDIR(mode):
            return False
    return True


def _seal_snapshot(path: Path) -> None:
    """Seal files read-only (& 0o555) while keeping dirs owner-rwx and preserving group/other r-x."""
    for item in chain((path,), path.rglob("*")):
        if item.is_symlink():
            continue
        if item.is_file():
            os.chmod(item, stat.S_IMODE(item.stat().st_mode) & 0o555)
        elif item.is_dir():
            os.chmod(item, (stat.S_IMODE(item.stat().st_mode) & 0o555) | stat.S_IRWXU)


def _check_scoped_no_links(src: Path, source_root: Path) -> None:
    """Verify strict ``source_root`` containment and zero symlinks/junctions."""
    source_root = Path(source_root)
    root_res = source_root.resolve()
    if src.is_relative_to(source_root):
        base = source_root
    elif src.is_relative_to(root_res):
        base = root_res
    else:
        raise ValueError("artifact source escapes its scope")
    rel = src.relative_to(base)
    if ".." in rel.parts:
        raise ValueError("artifact source escapes its scope")
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink() or getattr(cur, "is_junction", lambda: False)():
            raise ValueError("artifact cannot contain links or special files")
    if src.is_symlink() or getattr(src, "is_junction", lambda: False)():
        raise ValueError("artifact cannot contain links or special files")
    if not src.resolve().is_relative_to(root_res):
        raise ValueError("artifact source escapes its scope")
    _reject_links(src)


#: One line per snapshot that stayed private, in the store it could not reach:
#: :meth:`ObjectStore.record_refusal`.
SHARE_REFUSAL_RECORD = "share_refusals.jsonl"


class ObjectStore:
    """Host-only content-addressed payloads shared by hard links across runs.

    A payload is stored once per sha256 under ``objects/<sha256>/payload`` and
    its files are made read-only. Run stores hold hard links, so frozen inputs
    such as base models no longer cost a full copy per run. ``ArtifactStore``
    still re-hashes on every resolve, so a modified payload is detected. Never
    expose this root to an Agent: same-uid processes could restore write bits.
    Directories stay owner-writable so operators can remove unused payloads.
    ``multivac_rsi.storage gc`` moves payloads no run links any more to ``trash/``.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "objects").mkdir(parents=True, exist_ok=True)
        (self.root / "staging").mkdir(exist_ok=True)

    @contextmanager
    def lock(self, *, exclusive: bool = False):
        """Store-wide advisory lock: linking a payload holds it shared, collection exclusively."""
        with open(self.root / ".lock", "a") as handle:
            try:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            except (ImportError, OSError):
                pass  # without flock, callers still survive a payload that vanished
            yield

    def lookup(self, sha256: str) -> Path | None:
        if not isinstance(sha256,str) or len(sha256)!=64 or any(c not in '0123456789abcdef' for c in sha256):
            raise ValueError('object identity must be a sha256 digest')
        entry = self.root / "objects" / sha256
        if entry.is_symlink() or not (entry / "complete").is_file():
            return None
        return entry / "payload"

    def record_refusal(self, private: Path, sha256: str, reason: str,
                       error: BaseException | None = None) -> None:
        """Append one line saying a snapshot stayed private, and why.

        Sharing is an optimization, so every failure that reaches here is
        silent by design: the caller keeps its own copy and the run goes on.
        The silence is what it cost. accept05-osworld-1125h and
        pkasmoke07-20261126za each hold two copies of one 27B base (103.54 GiB
        and 104 GB; the second a study that produced nothing at all), not one
        of the store's 26,877 payloads is a model, and neither run's
        trajectory journal contains the word ``adopt``. The only way anyone
        found out was counting inodes after the run was over. This row is the
        other half of that evidence, in the one place every run that tried has
        in common -- and ``storage status`` reports how many there are beside
        the object count whose emptiness is the first half.

        Best-effort on purpose: a store that cannot even be appended to must
        not fail the training submit that was only trying to save space.
        """
        row = {"schema_version": "multivac_rsi.share_refusal.v1", "at": time.time(),
               "reason": reason, "sha256": sha256, "path": str(private)}
        if error is not None:
            row["errno"] = errno.errorcode.get(getattr(error, "errno", None) or 0, "")
            row["error"] = type(error).__name__
        try:
            with (self.root / SHARE_REFUSAL_RECORD).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        except OSError:
            pass

    def adopt(self, private: Path, sha256: str) -> Path | None:
        """Move an already hashed private copy in; None keeps the caller's copy."""
        existing = self.lookup(sha256)
        if existing is not None:
            return existing
        staging = self.root / "staging" / uuid.uuid4().hex
        staging.mkdir()
        restore = _allow_rename(private)
        try:
            os.rename(private, staging / "payload")
        except OSError as error:
            self.record_refusal(private, sha256, "adopt_rename", error)
            if restore is not None:
                try:
                    os.chmod(private, restore)
                except OSError:
                    pass
            staging.rmdir()
            return None
        payload = staging / "payload"
        for item in chain((payload,), payload.rglob("*")):
            if item.is_file():os.chmod(item, stat.S_IMODE(item.stat().st_mode) & 0o555)
            # "Directories stay owner-writable so operators can remove unused
            # payloads" (this class's docstring) -- which a read-only asset's
            # own modes would otherwise deny, now that such a tree can get here.
            elif item.is_dir():os.chmod(item, stat.S_IMODE(item.stat().st_mode) | stat.S_IRWXU)
        (staging / "complete").write_text(sha256 + "\n", encoding="utf-8")
        try:
            os.rename(staging, self.root / "objects" / sha256)
        except OSError:
            existing = self.lookup(sha256)
            if existing is None:raise
            _discard_snapshot(staging)
            return existing
        return self.root / "objects" / sha256 / "payload"


def _discard_partial(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():_discard_snapshot(path)
    elif path.exists() or path.is_symlink():path.unlink()


def _share_snapshot(store: ObjectStore, snapshot: Path, sha256: str) -> bool:
    """Replace a private snapshot with links to its shared payload when possible.

    The private copy is replaced only by a complete linked copy, so a payload
    collected meanwhile leaves the snapshot as it was. Returns True only when
    ``snapshot`` was linked to the sealed store payload.
    """
    with store.lock():
        payload = store.lookup(sha256)
        if payload is None:
            payload = store.adopt(snapshot, sha256)
            if payload is None:
                return False  # adopt recorded why; this caller keeps its own copy.
            if not snapshot.exists():
                # The snapshot itself became the payload; link it back.
                link_or_copy_tree(payload, snapshot)
                return True
        linked = snapshot.with_name(snapshot.name + ".link-" + uuid.uuid4().hex)
        try:
            link_or_copy_tree(payload, linked)
        except OSError as error:
            store.record_refusal(snapshot, sha256, "link_payload", error)
            _discard_partial(linked)
            return False
    if not snapshot.is_dir():
        os.replace(linked, snapshot)
        return True
    aside = snapshot.with_name(snapshot.name + ".old-" + uuid.uuid4().hex)
    _allow_rename(snapshot)
    os.rename(snapshot, aside)
    os.rename(linked, snapshot)
    _discard_snapshot(aside)
    return True


def share_private_copy(path: str | Path) -> str:
    """Host-owned detached copy -> links into the configured object store; returns its sha256."""
    path = Path(path)
    sha, _ = _hash_path(path)
    if _OBJECT_STORE is not None:
        _share_snapshot(_OBJECT_STORE, path, sha)
    return sha


_OBJECT_STORE: ObjectStore | None = None


@contextmanager
def object_store_scope(root: str | Path | None):
    """Configure the shared object store for stores created during one run process."""
    global _OBJECT_STORE
    previous = _OBJECT_STORE
    _OBJECT_STORE = ObjectStore(root) if root is not None else None
    try:
        yield _OBJECT_STORE
    finally:
        _OBJECT_STORE = previous


def current_object_store() -> ObjectStore | None:
    return _OBJECT_STORE


class ArtifactStore:
    def __init__(self, root: str | Path, *, object_store: ObjectStore | None | str = "configured"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, Path] = {}
        self.object_store = _OBJECT_STORE if object_store == "configured" else object_store

    def _share(self, snapshot: Path, sha256: str) -> bool:
        if self.object_store is not None:
            return _share_snapshot(self.object_store, snapshot, sha256)
        return False

    def is_sealed(self, path: str | Path) -> bool:
        """Return True when ``path`` is a host-sealed snapshot."""
        return is_sealed_artifact(path)

    def add_path(self, src: str | Path, name: str | None = None, *, source_root: Path | None = None,
                 max_bytes: int | None = None, exclude: tuple[str, ...] = (),
                 share: bool = True, seal: bool = False, move: bool = False,
                 link_sealed: bool = False) -> ArtifactRef:
        """Snapshot ``src``; ``exclude`` names paths the snapshot leaves out.

        Exclusion happens on the detached copy before it is hashed, so the
        recorded digest is the digest of what is stored -- the Agent's tree is
        never modified. See :data:`CANDIDATE_SNAPSHOT_EXCLUDES`.
        """
        src = Path(src)
        exclude = tuple(exclude or ())
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes<0):
            raise ValueError('artifact max_bytes must be a nonnegative integer or null')
        budget=_CopyBudget(max_bytes) if max_bytes is not None else None
        label = Path(name or src.name)
        if label.is_absolute() or '..' in label.parts or label.name in {'','.','..'}:
            raise ValueError("artifact name must stay inside its storage directory")
        if seal and label.parts[0] == SEALED_MARKER:
            raise ValueError("artifact name cannot be the reserved seal marker")
        if not src.exists():
            raise FileNotFoundError(src)
        _reject_links(src)
        art_id = "art-" + uuid.uuid4().hex[:12]
        dst_dir = self.root / art_id
        dst_dir.mkdir(parents=True)
        dst = dst_dir / label
        dst.parent.mkdir(parents=True,exist_ok=True)
        if share and self.object_store is not None and source_root is None and budget is None and not exclude:
            # Host-configured source: identify it in place and reuse a sealed payload.
            sha, size = _hash_path(src)
            with self.object_store.lock():
                payload = self.object_store.lookup(sha)
                if payload is not None:
                    try:
                        link_or_copy_tree(payload, dst)
                    except OSError:
                        # Collected after the lookup: keep a private copy instead.
                        _discard_partial(dst)
                        payload = None
            if payload is not None:
                if seal:
                    (dst_dir / SEALED_MARKER).write_text(sha + "\n", encoding="utf-8")
                ref = ArtifactRef(id=art_id, sha256=sha, size_bytes=size, name=name or src.name, is_dir=dst.is_dir())
                self._index[art_id] = dst
                return ref
        try:
            moved = False
            if move and source_root is None and budget is None and not exclude:
                restore = _allow_rename(src)
                try:
                    os.rename(src, dst)
                    moved = True
                except OSError:
                    if restore is not None:
                        try:
                            os.chmod(src, restore)
                        except OSError:
                            pass
            if not moved:
                if source_root is not None and os.name == 'posix':
                    if (
                        link_sealed
                        and budget is None
                        and not exclude
                        and not share
                        and seal
                        and _is_sealed_readonly_tree(src)
                    ):
                        _check_scoped_no_links(src, Path(source_root))
                        link_or_copy_tree(src, dst)
                    elif budget is None:
                        _copy_scoped(src,dst,Path(source_root).resolve())
                    else:
                        _copy_scoped(src,dst,Path(source_root).resolve(),budget)
                elif budget is not None:
                    _copy_bounded_path(src,dst,budget)
                elif src.is_dir():
                    shutil.copytree(src,dst,symlinks=True)
                else:
                    shutil.copy2(src,dst,follow_symlinks=False)
            if exclude and dst.is_dir():
                _prune_snapshot(dst, exclude)
            # Hash the detached snapshot, never re-open the Agent's live tree.
            sha, size = _hash_path(dst)
            shared_ok = self._share(dst, sha) if share else False
            if seal:
                if not shared_ok:
                    _seal_snapshot(dst)
                (dst_dir / SEALED_MARKER).write_text(sha + "\n", encoding="utf-8")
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
                cand = [c for c in (self.root / ref.id).iterdir() if c.name != SEALED_MARKER] if (self.root / ref.id).exists() else []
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
