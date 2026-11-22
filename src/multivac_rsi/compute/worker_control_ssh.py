"""Host-held SSH transport to an existing private worker control socket."""
import json
from pathlib import Path

from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.worker_control import WorkerControlClient


class SshWorkerControlClient(WorkerControlClient):
    """SSH only carries control frames; command lifetime belongs to the worker.

Pass a trusted raw channel, never an Agent-visible confined channel. The backend
must protect the remote socket from research processes independently. This
client neither allocates resources nor installs/starts a supervisor.
"""

    def __init__(self, channel, path, *, python, resource, authority_sha256,
                 timeout_s=30, max_frame_bytes=33554432):
        super().__init__(path, resource=resource, authority_sha256=authority_sha256,
            timeout_s=timeout_s, max_frame_bytes=max_frame_bytes)
        if not callable(getattr(channel, 'run', None)):
            raise TypeError('worker control SSH requires a trusted channel')
        if not isinstance(python, str) or not python.startswith('/') or '\0' in python:
            raise ValueError('worker control SSH requires a configured absolute interpreter')
        # Preserve the remote POSIX spelling on a Windows control host.
        if not isinstance(path, (str, Path)):
            raise ValueError('worker control SSH requires an absolute remote socket path')
        remote_path = str(path)
        if not remote_path.startswith('/') or '\0' in remote_path or '\\' in remote_path:
            raise ValueError('worker control SSH requires an absolute remote socket path')
        self.path = remote_path
        self.channel = channel
        self.python = python
        self._source = Path(__file__).with_name('worker_control_proxy.py').read_text(encoding='utf-8')

    def _exchange(self, document):
        body = json.dumps(document, separators=(',', ':'), allow_nan=False)
        if len(body.encode()) > self.max_frame_bytes:
            raise ValueError('worker control request exceeds configured bound')
        result = self.channel.run([self.python, '-I', '-S', '-c', self._source,
            str(self.path), str(self.timeout_s), str(self.max_frame_bytes)],
            timeout_s=self.timeout_s + 5, stdin_text=body)
        if not result.ok or len(result.stdout.encode()) > self.max_frame_bytes:
            raise BackendObservationError('worker control SSH observation unresolved')
        return json.loads(result.stdout)
