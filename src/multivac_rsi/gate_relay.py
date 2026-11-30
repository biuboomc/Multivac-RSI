"""Worker-local IPC bridge to a fixed authenticated Agent Gate.

Tool runtimes commonly scrub inherited credential-shaped environment names.
Only the Unix endpoint enters the tool environment; the relay keeps the
Agent token in memory and forwards the existing protocol without decisions.

It also says who called (Q8 A). The relay listens on two sockets: the
Agent's ``agent.sock``, whose path is the tools' ``RSI_AGENT_GATE``, and
``runner.sock``, whose path is handed in-process to the runner's own
gate reads (:func:`runner_endpoint_for`, ``runner.gate_wait.RunnerGate``).
It strips ``requester``, ``runner_token`` and ``_runner_probe`` from every
request on both, then stamps ``requester: runner`` on a ``runner.sock``
connection whose peer (SO_PEERCRED) is this process -- the runner. The
barrier is that peer check: the 0700 directory does not stop a same-uid
tool, and keeping the path out of the environment is a convenience, not a
secret. ``agent.sock`` is never stamped, so an in-process call through it
(``runner.loop_exec``) stays the Agent's. The gate honours the stamp only
on its token-authenticated connection, which only this relay holds.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import socket
import struct
import tempfile
import threading

from multivac_rsi.agent_gate import AGENT_GATE_ENV, AGENT_GATE_TOKEN_ENV, parse_gate_endpoint

MAX_REQUEST_BYTES = 16 << 20

#: Fields only the relay may set; stripped from every request it forwards.
CALLER_FIELDS = ("requester", "runner_token", "_runner_probe")
RUNNER = "runner"

_RUNNER_ENDPOINTS: dict[str, str] = {}
_RUNNER_ENDPOINTS_LOCK = threading.Lock()


def runner_endpoint_for(agent_endpoint: str | None) -> str | None:
    """The runner socket of the live relay whose Agent socket is ``agent_endpoint``, if any."""
    if not agent_endpoint:
        return None
    with _RUNNER_ENDPOINTS_LOCK:
        return _RUNNER_ENDPOINTS.get(str(agent_endpoint).strip())


def peer_pid(connection) -> int | None:
    """The connected peer's pid (SO_PEERCRED), or None where the platform cannot say."""
    option = getattr(socket, "SO_PEERCRED", None)
    if option is None:
        return None
    try:
        pid, _uid, _gid = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, option, struct.calcsize("3i")))
    except (OSError, struct.error):
        return None
    return pid


class WorkerGateRelay:
    def __init__(self, upstream: str, token: str):
        endpoint = parse_gate_endpoint(upstream)
        if endpoint[0] != "tcp" or not token.strip():
            raise ValueError("worker relay requires a TCP upstream and scoped Agent token")
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("worker relay requires Unix socket support")
        self._upstream = (endpoint[1], endpoint[2])
        self._token = token
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._connections = set()
        self._threads = set()
        self._temporary = None
        self._server = None
        self._runner_server = None
        self._accept_thread = None
        self._runner_accept_thread = None
        self.path = None
        self.runner_path = None
        #: Connections to ``runner.sock`` from another pid: forwarded unstamped.
        self.foreign_runner_peers = 0
        #: Requests stamped ``requester: runner``.
        self.runner_calls = 0

    def start(self) -> Path:
        if self._stop.is_set():
            raise RuntimeError("closed worker Gate relay cannot be restarted")
        if self._server is not None:
            return self.path
        self._temporary = tempfile.TemporaryDirectory(prefix="rsi-gate-")
        self.path = Path(self._temporary.name) / "agent.sock"
        self.runner_path = Path(self._temporary.name) / "runner.sock"
        try:
            os.chmod(self._temporary.name, 0o700)
            self._server = self._listen(self.path)
            self._runner_server = self._listen(self.runner_path)
            self._accept_thread = threading.Thread(target=self._accept, args=(self._server, False),
                                                   daemon=True, name="multivac-rsi-worker-gate")
            self._accept_thread.start()
            self._runner_accept_thread = threading.Thread(target=self._accept, args=(self._runner_server, True),
                                                          daemon=True, name="multivac-rsi-worker-gate-runner")
            self._runner_accept_thread.start()
            with _RUNNER_ENDPOINTS_LOCK:
                _RUNNER_ENDPOINTS[str(self.path)] = str(self.runner_path)
            return self.path
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _listen(path):
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(path))
            os.chmod(path, 0o600)
            server.listen(32)
            server.settimeout(0.25)
        except BaseException:
            server.close()
            raise
        return server

    def _accept(self, server, runner_socket):
        while not self._stop.is_set():
            try:
                client, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            thread = threading.Thread(target=self._forward, args=(client, runner_socket), daemon=True)
            with self._lock:
                if self._stop.is_set():
                    client.close()
                    return
                self._connections.add(client)
                self._threads.add(thread)
                thread.start()

    def _forward(self, client, runner_socket=False):
        upstream = None
        sent = False
        try:
            client.settimeout(120)
            buffered = bytearray()
            while b"\n" not in buffered:
                chunk = client.recv(65536)
                if not chunk:
                    return
                buffered.extend(chunk)
                if len(buffered) > MAX_REQUEST_BYTES:
                    raise ValueError("invalid request")
            first, _, remainder = buffered.partition(b"\n")
            request = json.loads(first)
            if not isinstance(request, dict):
                raise ValueError("invalid request")
            # The local caller cannot replace the bound Agent identity, nor
            # say who it is: only the peer check below says that.
            for field in CALLER_FIELDS:
                request.pop(field, None)
            if runner_socket:
                if peer_pid(client) == os.getpid():
                    request["requester"] = RUNNER
                    with self._lock:
                        self.runner_calls += 1
                else:
                    with self._lock:
                        self.foreign_runner_peers += 1
            request["gate_token"] = self._token
            upstream = socket.create_connection(self._upstream, timeout=30)
            with self._lock:
                if self._stop.is_set():
                    return
                self._connections.add(upstream)
            upstream.sendall(json.dumps(request, ensure_ascii=False).encode() + b"\n" + remainder)
            sent = True
            client.settimeout(None)
            upstream.settimeout(None)
            # Preserve both one-shot JSON calls and interactive Gate sessions.
            readable = {client, upstream}
            while readable and not self._stop.is_set():
                ready, _, _ = select.select(list(readable), [], [], 0.25)
                for source in ready:
                    target = upstream if source is client else client
                    chunk = source.recv(65536)
                    if chunk:
                        target.sendall(chunk)
                    else:
                        readable.remove(source)
                        target.shutdown(socket.SHUT_WR)
        except (OSError, ValueError, TypeError):
            if not sent and not self._stop.is_set():
                try:
                    client.sendall(b'{"ok":false,"error":{"type":"GateTransportError","message":"worker Gate relay could not forward request"}}\n')
                except OSError:
                    pass
        finally:
            for connection in (client, upstream):
                if connection is not None:
                    with self._lock:
                        self._connections.discard(connection)
                    connection.close()
            with self._lock:
                self._threads.discard(threading.current_thread())

    def close(self):
        self._stop.set()
        if self.path is not None:
            with _RUNNER_ENDPOINTS_LOCK:
                _RUNNER_ENDPOINTS.pop(str(self.path), None)
        for server in (self._server, self._runner_server):
            if server is not None:
                server.close()
        with self._lock:
            connections, threads = list(self._connections), list(self._threads)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        for accept in (self._accept_thread, self._runner_accept_thread):
            if accept is not None:
                accept.join(timeout=2)
        for thread in threads:
            thread.join(timeout=2)
        self._token = ""
        self._server = None
        self._runner_server = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None


@contextmanager
def worker_tool_gate_transport(mode: str):
    if mode == "direct":
        yield
        return
    if mode != "unix_relay":
        raise ValueError("unknown worker tool Gate transport")
    previous_endpoint = os.environ.get(AGENT_GATE_ENV)
    previous_token = os.environ.get(AGENT_GATE_TOKEN_ENV)
    relay = WorkerGateRelay(previous_endpoint or "", previous_token or "")
    try:
        os.environ[AGENT_GATE_ENV] = str(relay.start())
        os.environ.pop(AGENT_GATE_TOKEN_ENV, None)
        yield
    finally:
        relay.close()
        for key, value in ((AGENT_GATE_ENV, previous_endpoint), (AGENT_GATE_TOKEN_ENV, previous_token)):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
