"""Best-effort, public progress projection across Host/worker UID boundaries.

Authoritative attempts and budgets remain in the control plane and Gate.
"""
import json
import os
from pathlib import Path
import tempfile
import uuid

PROGRESS_NAME = '.rsi_iteration_status.json'


def _atomic_json(directory, name, payload):
    directory = Path(directory)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)+'\n'
    if os.name == 'posix':
        parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        temporary = '.rsi-progress-'+uuid.uuid4().hex
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                stream.write(text);stream.flush();os.fsync(stream.fileno());os.fchmod(stream.fileno(), 0o644)
            os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            try:
                try: os.unlink(temporary, dir_fd=parent)
                except FileNotFoundError: pass
            finally:
                os.close(parent)
    else:
        # Windows is a dev-open reference environment; reject known directory
        # symlinks, without claiming a POSIX dir-fd boundary there.
        if directory.is_symlink(): raise OSError('progress directory is a symlink')
        fd, temporary = tempfile.mkstemp(prefix='.rsi-progress-', dir=directory)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                stream.write(text);stream.flush();os.fsync(stream.fileno())
            os.replace(temporary, directory/name)
        finally:
            try: os.unlink(temporary)
            except FileNotFoundError: pass


def publish_progress(root, payload):
    """Publish only the current progress format; Gate remains authoritative."""
    root = Path(root)
    result = {'canonical': False, 'error_types': []}
    try:
        _atomic_json(root, PROGRESS_NAME, payload)
        result['canonical'] = True
    except OSError as error:
        result['error_types'].append(type(error).__name__)
    return result
