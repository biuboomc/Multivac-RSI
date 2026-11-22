"""User-installed CPU execution plugin, reusing the reference process backend.

No container, network, mount, filesystem isolation or live reconnect is claimed.
Replace this adapter with a native scheduler implementation for your environment.
"""
from dataclasses import replace
from pathlib import Path

from multivac_rsi.compute.backends.local import LocalProcessBackend


class UserProcessBackend(LocalProcessBackend):
    def capabilities(self):
        return replace(super().capabilities(), name='user-process',
            notes='User-selected CPU interpreter and scratch root; dev-open only, no isolation or live reconnect')


def backend_factory(*, root, python):
    if not isinstance(root, str) or not root.strip():
        raise ValueError('user-process requires an explicit scratch root')
    if not isinstance(python, str) or not python.strip():
        raise ValueError('user-process requires an explicit Python executable')
    executable = Path(python).expanduser().resolve(strict=True)
    if not executable.is_file():
        raise ValueError('user-process interpreter is not a file')
    return UserProcessBackend(root=Path(root).expanduser().resolve(), python=str(executable))
