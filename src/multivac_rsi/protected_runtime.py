"""Deterministic trusted program bundles, installed only by the Host."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import io
import re
from pathlib import Path, PurePosixPath
import tarfile
from typing import Mapping

from multivac_rsi.compute.backend import BackendError


@dataclass(frozen=True)
class ProtectedRuntimeBundle:
    payload: bytes
    sha256: str

    @property
    def root(self) -> str:
        return '/opt/multivac-rsi-runtime-' + self.sha256[:16]

    def stage(self, compute, lease, *, directory: Path) -> str:
        installer = getattr(compute, 'install_platform_runtime', None)
        if not callable(installer):
            raise BackendError('Compute does not support protected runtime installation')
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / (self.sha256 + '.tar.gz')
        if archive.exists():
            if archive.read_bytes() != self.payload:
                raise BackendError('protected runtime archive differs from frozen bundle')
        else:
            archive.write_bytes(self.payload)
        remote = '/tmp/multivac-rsi-runtime-' + self.sha256[:16] + '.tar.gz'
        compute.put(lease, archive, remote)
        result = installer(lease, remote, self.sha256, self.root)
        if result is None or result.exit_code != 0:
            raise BackendError('Compute could not install the required protected runtime')
        return self.root


def build_protected_runtime(files: Mapping[str, bytes]) -> ProtectedRuntimeBundle:
    if not files:
        raise ValueError('protected runtime requires program files')
    if any(not isinstance(name, str) for name in files):
        raise ValueError('protected runtime file path must be a string')
    output = io.BytesIO()
    total = 0
    with gzip.GzipFile(fileobj=output, mode='wb', filename='', mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode='w|') as archive:
            for name, payload in sorted(files.items()):
                path = PurePosixPath(name)
                # Scoped to one top-level package under src/: multivac_rsi's own, or
                # the plugin package whose worker program this is.
                if (not isinstance(name, str) or not re.fullmatch(r'src/[A-Za-z_][A-Za-z0-9_]*/.+', name)
                        or path.is_absolute() or '..' in path.parts or path.as_posix() != name
                        or any(value in name for value in ('\\', '\x00', '\n', '\r'))):
                    raise ValueError('protected runtime file path must be scoped and canonical')
                if not isinstance(payload, bytes):
                    raise ValueError('protected runtime content must be bytes')
                total += len(payload)
                if total > 64 * 1024 * 1024:
                    raise ValueError('protected program runtime exceeds size limit')
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = len(payload), 0o444, 0
                archive.addfile(info, io.BytesIO(payload))
    payload = output.getvalue()
    return ProtectedRuntimeBundle(payload, hashlib.sha256(payload).hexdigest())
