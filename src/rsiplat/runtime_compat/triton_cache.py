"""Triton file cache using same-directory atomic publication.

Landlock ABI 1 refuses cross-directory rename even within writable roots. This
optional cache manager retains atomic replace without granting more filesystem
rights. Import it only in an environment with Triton installed.
"""
import os
from pathlib import Path
import tempfile

from triton.runtime.cache import FileCacheManager


class SameDirectoryFileCacheManager(FileCacheManager):
    def put(self, data, filename, binary=True):
        if not self.cache_dir:
            raise RuntimeError("Triton cache directory is unavailable")
        if not isinstance(filename, str) or Path(filename).name != filename or filename in {".", ".."}:
            raise ValueError("cache filename must be an ordinary basename")
        # Match Triton's API: IR modules and metadata are rendered as text;
        # the upstream implementation infers binary mode from the payload.
        binary = isinstance(data, bytes)
        if not binary:
            data = str(data)
        destination = Path(self._make_path(filename))
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb" if binary else "w", dir=destination.parent,
                prefix=".rsi-triton-", delete=False, **({} if binary else {"encoding":"utf-8"})) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            os.replace(temporary, destination)
            return str(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
