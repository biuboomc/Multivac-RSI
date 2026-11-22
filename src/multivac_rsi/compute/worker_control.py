"""Private worker control transport; deployment owns the security boundary.

The Unix socket must live in a worker-private directory outside research mounts.
Permission checks here do not isolate an Agent sharing the worker's Unix uid.
No server is implicitly started by a client, including after connection loss.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import socket
import socketserver
import stat
import struct

from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation, ExecutionRequest
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.compute.worker_supervisor import WorkerExecutionSupervisor


SCHEMA = 'multivac_rsi.worker_control.v1'


def _read_exact(stream, length):
    chunks = bytearray()
    while len(chunks) < length:
        chunk = stream.recv(length - len(chunks))
        if not chunk:
            raise BackendObservationError('worker control response unavailable; original identity retained')
        chunks.extend(chunk)
    return bytes(chunks)


def _receive(stream, limit):
    length = struct.unpack('!I', _read_exact(stream, 4))[0]
    if not 0 < length <= limit:
        raise ValueError('worker control frame exceeds configured limit')
    return json.loads(_read_exact(stream, length))


def _send(stream, document, limit):
    payload = json.dumps(document, separators=(',', ':'), allow_nan=False).encode()
    if len(payload) > limit:
        raise ValueError('worker control frame exceeds configured limit')
    stream.sendall(struct.pack('!I', len(payload)) + payload)


def _private_parent(path):
    parent = path.parent
    info = parent.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise ValueError('worker control directory must be private and owned by worker uid')


class WorkerControlServer(getattr(socketserver, 'ThreadingUnixStreamServer', socketserver.BaseServer)):
    """Explicit worker-owned server; controller lifetime never owns commands."""

    daemon_threads = True

    def __init__(self, path, supervisor, *, resource, max_frame_bytes=33554432,
                 connection_timeout_s=30):
        if not hasattr(socketserver, 'ThreadingUnixStreamServer'):
            raise ValueError('worker control server requires Unix sockets on the worker')
        if not isinstance(supervisor, WorkerExecutionSupervisor):
            raise TypeError('worker control requires original supervisor')
        if not isinstance(resource, str) or not resource:
            raise ValueError('worker control requires frozen resource identity')
        if type(max_frame_bytes) is not int or not 1 <= max_frame_bytes <= 2**32 - 1:
            raise ValueError('worker control frame bound is invalid')
        if type(connection_timeout_s) is not int or connection_timeout_s < 1:
            raise ValueError('worker control connection timeout is invalid')
        self.path = Path(path)
        _private_parent(self.path)
        # Refuse a stale socket rather than replacing another worker endpoint.
        if self.path.exists() or self.path.is_symlink():
            raise ValueError('worker control endpoint already exists')
        self.supervisor = supervisor
        self.resource = resource
        self.max_frame_bytes = max_frame_bytes
        self.connection_timeout_s = connection_timeout_s
        self.control_uid = os.geteuid()
        super().__init__(str(self.path), _Handler)
        os.chmod(self.path, 0o600)
        self._socket_identity = self.path.stat().st_ino

    def dispatch(self, document):
        if (not isinstance(document, dict)
                or set(document) != {'schema', 'authority', 'resource', 'method', 'payload'}
                or document['schema'] != SCHEMA
                or document['authority'] != self.supervisor.admission.authority_sha256
                or document['resource'] != self.resource):
            raise ValueError('worker control binding differs')
        payload = document['payload']
        method = document['method']
        if method == 'begin':
            if not isinstance(payload, dict) or set(payload) != {'request_id', 'argv', 'env', 'timeout_s'}:
                raise ValueError('worker execution request fields differ')
            return asdict(self.supervisor.begin(self.resource, ExecutionRequest(**payload)))
        if method == 'lookup':
            if not isinstance(payload, dict) or set(payload) != {'request_id'}:
                raise ValueError('worker lookup fields differ')
            handle = self.supervisor.lookup(self.resource, payload['request_id'])
            return None if handle is None else asdict(handle)
        if method in {'observe', 'cancel'}:
            if not isinstance(payload, dict) or set(payload) != {'id', 'request_sha256'}:
                raise ValueError('worker execution handle fields differ')
            return asdict(getattr(self.supervisor, method)(self.resource, ExecutionHandle(**payload)))
        raise ValueError('worker control method is unsupported')

    def server_close(self):
        super().server_close()
        # Never remove an endpoint that has replaced this server's inode.
        try:
            if self.path.lstat().st_ino == getattr(self, '_socket_identity', None):
                self.path.unlink()
        except FileNotFoundError:
            pass


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(self.server.connection_timeout_s)
        try:
            # Kernel peer credentials are immutable for this connection. A
            # research uid is rejected even if it can reach the socket path.
            _, uid, _ = struct.unpack('3i', self.request.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i')))
            if uid != self.server.control_uid:
                raise ValueError('worker control peer is outside the control uid')
            document = _receive(self.request, self.server.max_frame_bytes)
            result = self.server.dispatch(document)
            response = {'schema': SCHEMA, 'ok': True, 'result': result}
        except Exception:
            # Do not echo malformed request bodies, argv, env or exception text.
            response = {'schema': SCHEMA, 'ok': False}
        try:
            _send(self.request, response, self.server.max_frame_bytes)
        except (OSError, ValueError):
            pass  # Lost acknowledgement is not permission to redispatch.


class WorkerControlClient:
    """Reconnect to the existing worker; never starts a worker or retries begin."""

    def __init__(self, path, *, resource, authority_sha256, timeout_s=30,
                 max_frame_bytes=33554432):
        if not isinstance(resource, str) or not resource:
            raise ValueError('worker control requires frozen resource identity')
        if not isinstance(authority_sha256, str) or not re.fullmatch('[a-f0-9]{64}', authority_sha256):
            raise ValueError('worker control authority must be sha256')
        if type(timeout_s) is not int or timeout_s < 1:
            raise ValueError('worker control connection timeout is invalid')
        if type(max_frame_bytes) is not int or not 1 <= max_frame_bytes <= 2**32 - 1:
            raise ValueError('worker control frame bound is invalid')
        self.path = Path(path)
        self.resource = resource
        self.authority = authority_sha256
        self.timeout_s = timeout_s
        self.max_frame_bytes = max_frame_bytes

    def _call(self, method, payload):
        try:
            response = self._exchange({'schema': SCHEMA, 'authority': self.authority,
                'resource': self.resource, 'method': method, 'payload': payload})
            if (not isinstance(response, dict) or response.get('schema') != SCHEMA
                    or response.get('ok') is not True or set(response) != {'schema', 'ok', 'result'}):
                raise ValueError('worker control operation not observed')
            return response['result']
        except Exception:
            raise BackendObservationError('worker control operation unresolved; retain original identity') from None

    def _exchange(self, document):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(self.timeout_s)
            stream.connect(str(self.path))
            _send(stream, document, self.max_frame_bytes)
            return _receive(stream, self.max_frame_bytes)

    def begin(self, request):
        if not isinstance(request, ExecutionRequest):
            raise TypeError('worker control requires a typed execution request')
        payload = {'request_id': request.request_id, 'argv': list(request.argv),
            'env': dict(request.env), 'timeout_s': request.timeout_s}
        result = self._call('begin', payload)
        try:
            handle = ExecutionHandle(**result)
        except Exception:
            raise BackendObservationError('worker control original handle unavailable') from None
        if handle.request_sha256 != request.sha256:
            raise BackendObservationError('worker control original request binding differs')
        return handle

    def lookup(self, request_id):
        result = self._call('lookup', {'request_id': request_id})
        try:
            return None if result is None else ExecutionHandle(**result)
        except Exception:
            raise BackendObservationError('worker control original lookup unavailable') from None

    def _observation(self, method, handle):
        result = self._call(method, asdict(handle))
        try:
            original = ExecutionHandle(**result['handle'])
            command = None if result['result'] is None else ExecResult(**result['result'])
            observation = ExecutionObservation(original, result['state'], command)
            if original != handle:
                raise ValueError('original handle differs')
            return observation
        except Exception:
            raise BackendObservationError('worker control original observation binding differs') from None

    def observe(self, handle):
        return self._observation('observe', handle)

    def cancel(self, handle):
        return self._observation('cancel', handle)
