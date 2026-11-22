"""Trusted standalone worker initializer; never executes archive contents."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile


def _package_member(name):
    """A file inside ``src/<package>/``: the platform's own package or a plugin's.

    The Host stages ``multivac_rsi`` plus the top-level packages a plugin's worker
    imports (``multivac_rsi.plugin_trees``), all under ``src/`` and all covered by
    the one digest checked above. Anything else -- a file directly in ``src/``,
    a directory that is not a Python package name -- is not a runtime member.
    """
    parts = name.parts
    return len(parts) >= 3 and parts[0] == 'src' and parts[1].isidentifier() and parts[1].isascii()


def install(archive, digest, destination, writable_roots, private_roots):
    source = Path(archive)
    target = Path(destination)
    if (destination != '/opt/multivac-rsi-runtime-' + digest[:16]
            or archive != '/tmp/multivac-rsi-runtime-' + digest[:16] + '.tar.gz'
            or len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest)):
        raise ValueError('invalid protected runtime identity')
    physical = target.resolve()
    if any(physical == Path(root).resolve() or physical.is_relative_to(Path(root).resolve())
           for root in (*writable_roots, *private_roots)):
        raise ValueError('runtime destination is not outside mutable/private roots')
    if target.exists() or target.is_symlink():
        raise ValueError('runtime destination already exists')
    if not hasattr(os, 'O_NOFOLLOW'):
        raise ValueError('protected initializer requires no-follow-open support')
    descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, 'rb') as stream:
        status = os.fstat(stream.fileno())
        if not stat.S_ISREG(status.st_mode) or status.st_size > 64 * 1024 * 1024 or status.st_nlink != 1:
            raise ValueError('invalid protected program archive')
        payload = stream.read(64 * 1024 * 1024 + 1)
    if len(payload) > 64 * 1024 * 1024 or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('protected program archive digest differs')
    # Hash and decode the same immutable bytes; writable upload paths cannot
    # change what is extracted after validation.
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive_file:
        members = archive_file.getmembers()
        if not members or len(members) > 10000 or len({item.name for item in members}) != len(members):
            raise ValueError('invalid protected runtime members')
        total = 0
        for item in members:
            name = PurePosixPath(item.name)
            if (not item.isfile() or not _package_member(name) or name.is_absolute()
                    or '..' in name.parts or name.as_posix() != item.name
                    or any(char in item.name for char in ('\\', '\x00', '\n', '\r'))):
                raise ValueError('unsafe protected runtime member')
            total += item.size
            if total > 64 * 1024 * 1024:
                raise ValueError('protected runtime expands beyond limit')
        target.mkdir(mode=0o755)
        for item in members:
            path = target / item.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive_file.extractfile(item).read())
            path.chmod(0o444)
    source.unlink()


if __name__ == '__main__':
    try:
        install(sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), json.loads(sys.argv[5]))
    except Exception as error:
        print('Protected runtime installation refused: ' + str(error), file=sys.stderr)
        sys.exit(125)
