"""One rule for where a unix socket may live, for every socket the Host opens.

AF_UNIX paths are bounded (108 bytes on Linux, and the bind fails with
``OSError: AF_UNIX path too long`` naming only the socket). A run directory is
long enough that the bound is reachable by ordinary means: with this site's
runs root, ``<run_dir>/agent.gate.sock`` is 93 bytes, so a run id about fifteen
characters longer than today's convention makes the Agent gate unbindable
before its first turn.

:mod:`multivac_rsi.child_runs` already protected its own control socket this way.
This module is that rule, moved to one place so the Host's other sockets get it
too, and so there is one candidate list rather than two that can drift.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

#: The longest socket path this module will hand out. Under the kernel's 108 so
#: a caller may still append a little, and the same number child_runs used.
LIMIT = 100


def fits(path) -> bool:
    """Whether ``path`` is short enough to bind as a unix socket."""
    return len(str(path)) <= LIMIT


def short_dirs() -> list[str]:
    """Directories short enough to hold a socket, most private first."""
    candidates = [os.environ.get("XDG_RUNTIME_DIR", ""), "/tmp", "/var/tmp",
                  "/run/user/%d" % os.getuid()]
    return [c for c in candidates if c and os.path.isdir(c)]


def private_folder(prefix: str, name: str, *, error=OSError) -> Path:
    """A private directory for a socket called ``name``, short enough to bind.

    ``TMPDIR`` is tried first, because that is where a caller asked for its
    temporary files; if a socket under it would be too long, the short
    directories are tried in turn. Any candidate may still refuse -- ``/tmp``
    is a small tmpfs on some hosts and runs out of inodes long before it runs
    out of bytes -- so a refusal moves on to the next rather than ending the
    run, and the error names every one that refused.
    """
    folder = Path(tempfile.mkdtemp(prefix=prefix))
    if fits(folder / name):
        folder.chmod(0o700)
        return folder
    folder.rmdir()
    refused = []
    for base in short_dirs():
        try:
            folder = Path(tempfile.mkdtemp(prefix=prefix, dir=base))
        except OSError as exc:
            refused.append("%s: %s" % (base, exc))
            continue
        if not fits(folder / name):
            folder.rmdir()
            refused.append("%s: a socket path under it would exceed %d bytes" % (base, LIMIT))
            continue
        folder.chmod(0o700)
        return folder
    raise error("no directory can hold %s: %s" % (name, "; ".join(
        refused or ["no candidate directory exists"])))


__all__ = ["LIMIT", "fits", "short_dirs", "private_folder"]
