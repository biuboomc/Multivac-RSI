"""Same-directory atomic Triton publication for Landlock ABI1 deployments.

Selected through Triton's own cache-manager interface. No access grants,
compiler options, compiled bytes, model weights or inference limits are changed.
Requires the separately installed Triton dependency in the selected environment.
"""
import os
from pathlib import Path
import tempfile

from triton.runtime.cache import FileCacheManager


def publish(cache_dir,data,filename):
    root=Path(cache_dir).resolve()
    relative=Path(filename)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('cache filename must remain in its cache directory')
    destination=root/relative
    parent=destination.parent.resolve()
    if parent!=root and not parent.is_relative_to(root):raise ValueError('cache path escapes through symlink')
    if not parent.is_dir():raise ValueError('cache destination directory is absent')
    descriptor,temporary=tempfile.mkstemp(prefix='.multivac-rsi-tmp-',dir=parent)
    try:
        binary=isinstance(data,bytes)
        with os.fdopen(descriptor,'wb' if binary else 'w') as stream:
            stream.write(data if binary else str(data))
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,destination)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    return str(destination)


class SameDirectoryFileCacheManager(FileCacheManager):
    def put(self,data,filename,binary=True):
        if not self.cache_dir or self.lock_path is None:raise RuntimeError('Triton cache is not writable')
        # Preserve Triton3.6's data-derived binary behavior; the binary argument
        # is retained for the public call signature, not silently reinterpreted.
        return publish(self.cache_dir,data,filename)
