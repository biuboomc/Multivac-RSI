"""Shared-file delivery for the Host's budgeted model proxy (``delivery: shared_file``).

Some consumers of the budgeted driver proxy (``driver_proxy.DriverStreamProxy``)
cannot open a TCP connection to the Host: a container inside a VM runtime
(Podman on macOS), or a nested container on a compute unit whose network does
not route to the control host. They can still see a directory the Host also
sees. This module carries the same scoped requests over that directory:

* :class:`SharedFileDriverBridge` runs on the Host, next to the proxy's model
  client; it treats the directory as an untrusted peer and forwards only
  bounded requests that carry the proxy's own scoped credential;
* :data:`TARGET_RELAY_SOURCE` is a stdlib-only loopback HTTP relay a consumer
  runs on its side (``python3 -c TARGET_RELAY_SOURCE CONFIG PORT``), so the
  consumer keeps speaking ordinary OpenAI-compatible HTTP to ``127.0.0.1``.

It is not a credential handoff: the consumer sees only the short-lived scoped
token the TCP proxy would have given it; the upstream key stays in the Host.
A run selects it with ``driver_transport.delivery = "shared_file"``
(:func:`rsiplat.driver_transport.budgeted_endpoint`).
"""
from __future__ import annotations

import base64
from contextlib import suppress
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event, Thread
from typing import Callable
from uuid import uuid4

from rsiplat.budget import TokenBudgetRejected, TokenUsageUnresolved
from rsiplat.driver_requests import DriverRequestAlreadySent, DriverUsageUnavailable
from rsiplat.driver_service import DriverServiceUnavailable


_REQUEST_ID = re.compile(r"[0-9a-f]{32}\Z")
_MAX_ENVELOPE_BYTES = 32 << 20
_MAX_RESPONSE_BYTES = 64 << 20
#: What one bridge directory may hold at once, whoever wrote it (requests,
#: claims, unread responses and anything else), and how many requests the Host
#: serves at once. The directory sits on shared storage with no quota of its
#: own, so the Host counts it every poll and stops at the first breach.
_MAX_BRIDGE_FILES = 64
_MAX_BRIDGE_BYTES = 256 << 20
_MAX_IN_FLIGHT = 8
_SUBDIRECTORIES = ("requests", "claims", "responses")


class BridgeLimitExceeded(RuntimeError):
    """The consumer side filled the bridge directory past its limits; the bridge stopped serving."""


def _json_object(raw: bytes) -> dict[str, object]:
    def pairs(items):
        value = {}
        for key, child in items:
            if key in value:
                raise ValueError("duplicate bridge envelope field")
            value[key] = child
        return value

    decoded = json.loads(raw, object_pairs_hook=pairs)
    if not isinstance(decoded, dict):
        raise ValueError("bridge envelope must be an object")
    return decoded


def _request_shape(request: dict[str, object]) -> dict[str, object]:
    """Diagnostic structure only; never retain prompt, tool, or token values."""
    messages = request.get("messages")
    message_keys: set[str] = set()
    if isinstance(messages, list):
        for message in messages[:32]:
            if isinstance(message, dict):
                message_keys.update(key for key in message if isinstance(key, str))
    return {
        "top_level_keys": sorted(key for key in request if isinstance(key, str))[:64],
        "message_keys": sorted(message_keys)[:32],
        "message_count": len(messages) if isinstance(messages, list) else None,
        "stream": request.get("stream") if type(request.get("stream")) is bool else None,
        "output_limit_fields": sorted(key for key in ("max_tokens", "max_completion_tokens", "max_output_tokens")
                                      if key in request),
    }


# A consumer-side loopback relay for the bridge. It carries the scoped proxy
# credential only in its mode-0600 configuration file, never in an argv. The
# bridge directory itself is untrusted transport, so Host-side validation in
# SharedFileDriverBridge remains authoritative.
TARGET_RELAY_SOURCE = r'''
import base64
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import time
from uuid import uuid4

config_path, port = sys.argv[1], int(sys.argv[2])
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
root = Path(config["root"])
requests, responses = root / "requests", root / "responses"
api_key, operation, scope = config["api_key"], config["operation"], config["scope_id"]
deadline_s, max_body = float(config["timeout_s"]), int(config["max_body_bytes"])

def hand_to_host(descriptor):
    # The Host bridge reads this file as the user that created the bridge
    # directory. A relay running as root in a container (OSWorld's loop
    # container, WildClawBench's task container) created it root-owned 0600,
    # and every request failed Host-side with PermissionError. Give the file to
    # the directory's owner; keep 0600, it carries the scoped token. Only if
    # that is refused (a root-squashing mount) fall back to world-readable.
    owner = requests.stat()
    if os.fstat(descriptor).st_uid == owner.st_uid:
        return
    try:
        os.fchown(descriptor, owner.st_uid, owner.st_gid)
    except OSError:
        os.fchmod(descriptor, 0o644)

def write_request(request_id, value):
    temporary = requests / ("." + request_id + "." + uuid4().hex + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600)
    try:
        hand_to_host(descriptor)
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, requests / (request_id + ".json"))

def error_body(code):
    return json.dumps({"error": {"type": "platform_driver_error", "code": code,
                                   "message": code + " scope=" + scope}}, separators=(",", ":")).encode("utf-8")

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass
    def reply(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True
    def do_GET(self):
        if self.path == "/health":
            self.reply(200, b"ok", "text/plain")
        else:
            self.reply(404, error_body("unsupported_operation"))
    def do_POST(self):
        if self.path != operation:
            self.reply(404, error_body("unsupported_operation")); return
        supplied = self.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied.encode(), ("Bearer " + api_key).encode()):
            self.reply(401, error_body("unauthorized")); return
        if self.headers.get("Transfer-Encoding") is not None:
            self.reply(400, error_body("unsupported_request_encoding")); return
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            self.reply(400, error_body("invalid_request_length")); return
        length = int(lengths[0])
        if not 0 < length <= max_body:
            self.reply(413, error_body("request_body_limit")); return
        payload = self.rfile.read(length)
        if len(payload) != length:
            self.reply(400, error_body("truncated_request")); return
        request_id = uuid4().hex
        try:
            write_request(request_id, {"authorization": supplied, "path": self.path,
                                       "body_b64": base64.b64encode(payload).decode("ascii")})
        except Exception:
            self.reply(502, error_body("bridge_write_failed")); return
        response_path = responses / (request_id + ".json")
        end = time.monotonic() + deadline_s
        while time.monotonic() < end:
            try:
                raw = response_path.read_bytes()
                response_path.unlink()
                reply = json.loads(raw)
                status = reply.get("status")
                encoded = reply.get("body_b64")
                content_type = reply.get("content_type", "application/json")
                if type(status) is not int or not isinstance(encoded, str) or not isinstance(content_type, str):
                    raise ValueError("invalid bridge response")
                body = base64.b64decode(encoded.encode("ascii"), validate=True)
                if not body and status >= 400:
                    body = error_body(reply.get("code") if isinstance(reply.get("code"), str) else "driver_upstream_failed")
                self.reply(status, body, content_type)
                return
            except FileNotFoundError:
                time.sleep(0.02)
            except Exception:
                self.reply(502, error_body("bridge_response_invalid")); return
        self.reply(504, error_body("bridge_response_timeout"))

ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


def relay_config(*, root: str, api_key: str, operation: str, scope_id: str, timeout_s: float,
                 max_body_bytes: int = 16 << 20) -> dict[str, object]:
    """The consumer relay's configuration; write it mode 0600, it holds the scoped token."""
    return {"root": root, "api_key": api_key, "operation": "/v1" + operation, "scope_id": scope_id,
            "timeout_s": timeout_s, "max_body_bytes": max_body_bytes}


class SharedFileDriverBridge:
    """Serve bounded proxy requests without making a Host TCP port reachable.

    The mounted directory is attacker-writable, so it is treated exactly like
    an untrusted network peer: names, file types, sizes, token, operation and
    request bytes are checked before forwarding anything upstream.

    The directory has no quota of its own. Every poll the bridge counts it
    first: more than ``max_files`` entries, more than ``max_bytes`` in all, a
    request file larger than an envelope may be, or any directory below the
    three it made is a breach. The bridge then stops serving for good, records
    the breach in :attr:`limit_breach` and calls ``on_limit`` once; whoever
    runs the consumer decides what the breach costs it. At most
    ``max_in_flight`` requests are served at once; the rest wait unclaimed.

    ``private`` makes the directories ``0700``: only the bridge's own uid (the
    Host's) may enter them, so a consumer that runs its relay as that uid and
    its untrusted process as another keeps that process out of the directory
    altogether. The default stays ``0777`` for consumers that cannot.
    """

    def __init__(self, driver, *, api_key: str, scope_id: str, root_parent: str | Path,
                 max_body_bytes: int = 16 << 20, poll_s: float = 0.02,
                 on_failure: Callable[..., None] | None = None,
                 on_rejection: Callable[..., None] | None = None,
                 on_limit: Callable[..., None] | None = None,
                 max_files: int = _MAX_BRIDGE_FILES, max_bytes: int = _MAX_BRIDGE_BYTES,
                 max_in_flight: int = _MAX_IN_FLIGHT, private: bool = False):
        if not api_key or not scope_id:
            raise ValueError("shared driver bridge requires a scoped credential and scope")
        if type(max_body_bytes) is not int or not 1 <= max_body_bytes <= _MAX_ENVELOPE_BYTES:
            raise ValueError("shared driver bridge body limit is invalid")
        if not isinstance(poll_s, (int, float)) or poll_s <= 0:
            raise ValueError("shared driver bridge poll interval is invalid")
        for name, value, low in (("files", max_files, 1), ("bytes", max_bytes, _MAX_ENVELOPE_BYTES),
                                 ("in-flight", max_in_flight, 1)):
            if type(value) is not int or value < low:
                raise ValueError("shared driver bridge %s limit is invalid" % name)
        if type(private) is not bool:
            raise ValueError("shared driver bridge private flag must be a boolean")
        parent = Path(root_parent)
        if not parent.is_absolute() or parent.is_symlink() or not parent.is_dir():
            raise ValueError("shared driver bridge root parent must be an existing absolute directory")
        self.driver = driver
        self.api_key, self.scope_id = api_key, scope_id
        self.max_body_bytes, self.poll_s = max_body_bytes, float(poll_s)
        self.on_failure, self.on_rejection, self.on_limit = on_failure, on_rejection, on_limit
        self.max_files, self.max_bytes, self.max_in_flight = max_files, max_bytes, max_in_flight
        self.limit_breach: dict[str, object] | None = None
        mode = 0o700 if private else 0o777
        self.root = Path(tempfile.mkdtemp(prefix="rsiplat-driver-", dir=parent))
        self.requests = self.root / "requests"
        self.claims = self.root / "claims"
        self.responses = self.root / "responses"
        for directory in (self.requests, self.claims, self.responses):
            directory.mkdir(mode=mode)
            directory.chmod(mode)
        self.root.chmod(mode)
        self._closed = Event()
        self._thread: Thread | None = None
        self._workers: set[Thread] = set()

    @property
    def operation_path(self) -> str:
        return "/v1" + self.driver.spec.operation

    def start(self):
        if self._thread is not None:
            return self
        self._thread = Thread(target=self._serve, name="rsiplat-shared-driver-bridge", daemon=True)
        self._thread.start()
        return self

    def _safe_file(self, path: Path, *, limit: int) -> bytes:
        stat_result = path.lstat()
        if not path.is_file() or path.is_symlink() or stat_result.st_size < 1 or stat_result.st_size > limit:
            raise ValueError("invalid shared bridge file")
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(path, flags)
        try:
            chunks, size = [], 0
            while True:
                chunk = os.read(descriptor, min(1 << 20, limit - size + 1))
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
                if size > limit:
                    raise ValueError("shared bridge file exceeds limit")
            return b"".join(chunks)
        finally:
            os.close(descriptor)

    def _write_response(self, request_id: str, value: dict[str, object]) -> None:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(encoded) > _MAX_RESPONSE_BYTES:
            encoded = b'{"status":502,"code":"driver_upstream_failed","body_b64":""}'
        temporary = self.responses / ("." + request_id + "." + uuid4().hex + ".tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(temporary, flags, 0o644)
        try:
            view = memoryview(encoded)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, self.responses / (request_id + ".json"))

    def _error(self, status: int, code: str) -> dict[str, object]:
        return {"status": status, "code": code, "body_b64": ""}

    def _handle(self, request_id: str, claimed: Path) -> None:
        shape = None
        try:
            envelope = _json_object(self._safe_file(claimed, limit=_MAX_ENVELOPE_BYTES))
            if set(envelope) != {"authorization", "path", "body_b64"}:
                raise ValueError("unsupported bridge envelope")
            authorization, path, encoded = envelope["authorization"], envelope["path"], envelope["body_b64"]
            expected = "Bearer " + self.api_key
            if not isinstance(authorization, str) or not hmac.compare_digest(authorization.encode(), expected.encode()):
                result = self._error(401, "unauthorized")
            elif path != self.operation_path or not isinstance(encoded, str):
                result = self._error(404, "unsupported_operation")
            else:
                payload = base64.b64decode(encoded.encode("ascii"), validate=True)
                if not 0 < len(payload) <= self.max_body_bytes:
                    result = self._error(413, "request_body_limit")
                else:
                    request = _json_object(payload)
                    shape = _request_shape(request)
                    if request.get("stream") is True:
                        stream = self.driver.stream_request(payload, reject_unresolved=True)
                        try:
                            chunks, size = [], 0
                            for chunk in stream:
                                if not isinstance(chunk, bytes):
                                    raise ValueError("driver stream emitted non-bytes")
                                size += len(chunk)
                                if size > _MAX_RESPONSE_BYTES:
                                    raise ValueError("driver stream exceeds response limit")
                                chunks.append(chunk)
                            body, content_type = b"".join(chunks), "text/event-stream"
                        finally:
                            with suppress(Exception):
                                stream.close()
                    else:
                        response = self.driver.forward_request(payload)
                        body = json.dumps(dict(response), ensure_ascii=False, separators=(",", ":"),
                                          allow_nan=False).encode("utf-8")
                        content_type = "application/json"
                    result = {"status": 200, "content_type": content_type,
                              "body_b64": base64.b64encode(body).decode("ascii")}
        except TokenBudgetRejected:
            result = self._error(402, "budget_exhausted")
        except TokenUsageUnresolved:
            result = self._error(400, "usage_unresolved")
        except DriverServiceUnavailable:
            result = self._error(409, "driver_service_unavailable")
        except DriverRequestAlreadySent:
            result = self._error(409, "request_already_sent")
        except (ValueError, DriverUsageUnavailable) as failure:
            if self.on_rejection is not None:
                with suppress(Exception):
                    # ``reason`` is this platform's own message about the
                    # request (as the TCP proxy journals it), never provider text.
                    self.on_rejection(error_type=type(failure).__name__, request_shape=shape,
                                      reason=str(failure)[:200] or None)
            result = self._error(400, "driver_request_or_usage_invalid")
        except Exception as failure:
            if self.on_failure is not None:
                from rsiplat.agent_driver import upstream_error_facts

                with suppress(Exception):
                    self.on_failure(error_type=type(failure).__name__,
                                    http_status=(getattr(failure, "code", None)
                                                 if type(getattr(failure, "code", None)) is int else None),
                                    response_started=False, **upstream_error_facts(failure))
            result = self._error(502, "driver_upstream_failed")
        finally:
            with suppress(FileNotFoundError):
                claimed.unlink()
        with suppress(Exception):
            self._write_response(request_id, result)

    def _census(self) -> dict[str, object] | None:
        """The first breach of the directory's limits, or None; stops counting at the first one."""
        files = size = 0
        for directory in (self.root, self.requests, self.claims, self.responses):
            with os.scandir(directory) as entries:
                for entry in entries:
                    if directory == self.root and entry.name in _SUBDIRECTORIES:
                        continue
                    where = directory.name if directory != self.root else "."
                    if entry.is_dir(follow_symlinks=False):
                        return {"reason": "unexpected_directory", "where": where}
                    files += 1
                    entry_size = entry.stat(follow_symlinks=False).st_size
                    size += entry_size
                    if directory == self.requests and entry_size > _MAX_ENVELOPE_BYTES:
                        return {"reason": "request_file_limit", "bytes": entry_size, "limit": _MAX_ENVELOPE_BYTES}
                    if files > self.max_files:
                        return {"reason": "file_count_limit", "files": files, "limit": self.max_files}
                    if size > self.max_bytes:
                        return {"reason": "byte_limit", "bytes": size, "limit": self.max_bytes}
        return None

    def _breach(self, breach: dict[str, object]) -> None:
        self.limit_breach = breach
        if self.on_limit is not None:
            with suppress(Exception):
                self.on_limit(**breach)

    def _serve(self) -> None:
        while not self._closed.is_set():
            try:
                breach = self._census()
                if breach is not None:
                    self._breach(breach)
                    break
                entries = tuple(self.requests.iterdir())
            except OSError:
                break
            self._workers = {worker for worker in self._workers if worker.is_alive()}
            for path in entries:
                if len(self._workers) >= self.max_in_flight:
                    break
                request_id = path.stem
                if path.suffix != ".json" or not _REQUEST_ID.fullmatch(request_id):
                    continue
                try:
                    size = path.lstat().st_size
                except OSError:
                    continue
                if size > _MAX_ENVELOPE_BYTES:
                    # It may have arrived after the census; an oversized request is a breach either way.
                    breach = {"reason": "request_file_limit", "bytes": size, "limit": _MAX_ENVELOPE_BYTES}
                    break
                claimed = self.claims / path.name
                try:
                    os.replace(path, claimed)
                except OSError:
                    continue
                worker = Thread(target=self._handle, args=(request_id, claimed), daemon=True)
                self._workers.add(worker)
                worker.start()
            if breach is not None:
                self._breach(breach)
                break
            self._workers = {worker for worker in self._workers if worker.is_alive()}
            self._closed.wait(self.poll_s)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        for worker in tuple(self._workers):
            worker.join(timeout=1)
        # ``root`` is a randomly-created, exact child of the operator-selected
        # parent. It may contain a scoped token, so remove it once the target
        # container and Host bridge are no longer live.
        with suppress(OSError):
            shutil.rmtree(self.root)

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()
