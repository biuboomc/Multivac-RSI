"""Worker-local IPC bridge to a fixed authenticated Agent Gate.

Tool runtimes commonly scrub inherited credential-shaped environment names.
Only the Unix endpoint enters the tool environment; the relay keeps the
Agent token in memory and forwards the existing protocol without decisions.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import socket
import tempfile
import threading

from multivac_rsi.agent_gate import AGENT_GATE_ENV, AGENT_GATE_TOKEN_ENV, parse_gate_endpoint

MAX_REQUEST_BYTES = 16 << 20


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
        self._accept_thread = None
        self.path = None

    def start(self) -> Path:
        if self._stop.is_set():
            raise RuntimeError("closed worker Gate relay cannot be restarted")
        if self._server is not None:
            return self.path
        self._temporary = tempfile.TemporaryDirectory(prefix="rsi-gate-")
        self.path = Path(self._temporary.name) / "agent.sock"
        try:
            os.chmod(self._temporary.name, 0o700)
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._server = server
            server.bind(str(self.path))
            os.chmod(self.path, 0o600)
            server.listen(32)
            server.settimeout(0.25)
            self._accept_thread = threading.Thread(target=self._accept, daemon=True, name="multivac-rsi-worker-gate")
            self._accept_thread.start()
            return self.path
        except BaseException:
            self.close()
            raise

    def _accept(self):
        while not self._stop.is_set():
            try:
                client, _ = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            thread = threading.Thread(target=self._forward, args=(client,), daemon=True)
            with self._lock:
                if self._stop.is_set():
                    client.close()
                    return
                self._connections.add(client)
                self._threads.add(thread)
                thread.start()

    def _forward(self, client):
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
            # The local caller cannot replace the bound Agent identity.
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
        if self._server is not None:
            self._server.close()
        with self._lock:
            connections, threads = list(self._connections), list(self._threads)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2)
        for thread in threads:
            thread.join(timeout=2)
        self._token = ""
        self._server = None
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
