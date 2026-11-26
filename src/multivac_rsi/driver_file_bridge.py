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
(:func:`multivac_rsi.driver_transport.budgeted_endpoint`).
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
import stat as stat_module
import tempfile
from threading import Event, Thread
import time
from typing import Callable
from uuid import uuid4

from multivac_rsi.budget import TokenBudgetRejected, TokenUsageUnresolved
from multivac_rsi.driver_requests import DriverUsageUnavailable
from multivac_rsi.driver_service import DriverServiceBusy, DriverServiceUnavailable


_REQUEST_ID = re.compile(r"[0-9a-f]{32}\Z")
_MAX_ENVELOPE_BYTES = 32 << 20
_MAX_RESPONSE_BYTES = 64 << 20
#: What a bridge directory may hold at once in the consumer's own files
#: (requests, claims, and anything else it wrote), how many requests the Host
#: serves at once, and how long an unread response stays. A bridge directory
#: sits on shared storage with no quota of its own, so a bridge that is given
#: these counts its directory every poll and stops at the first breach.
#:
#: They are opt-in: :func:`multivac_rsi.driver_transport.budgeted_endpoint` passes
#: them only when a run asks for them (``bridge_limits``), so the consumers
#: that had no limits -- OSWorld's loop container, WildClawBench's task
#: container -- keep serving exactly as before.
BRIDGE_LIMIT_DEFAULTS: dict[str, object] = {"max_files": 64, "max_bytes": 256 << 20, "max_in_flight": 8,
                                            "response_ttl_s": 600.0}
_SUBDIRECTORIES = ("requests", "claims", "responses")
#: Written by the Host when it stops serving, read by the consumer's relay.
STOP_MARKER = "stopped.json"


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


def _stream_usage_edit(driver, payload: bytes, request: dict[str, object]):
    """Ask a streamed chat request for the terminal usage this bridge meters.

    A streamed OpenAI-compatible chat reply carries ``usage`` only when the
    request asked for it with ``stream_options.include_usage``, and an
    evaluated harness does not ask: OpenClaw's rounds were all refused
    ``driver stream has no complete terminal usage receipt`` from
    ``driver_streams.finish()``. The server side cannot stand in for it --
    vLLM 0.32.0's ``--enable-force-include-usage`` returns ``(True, True)`` and
    so also turns on *continuous* usage, putting a different cumulative receipt
    on every chunk, which the metering then refuses as ``conflicting streaming
    usage receipts``. Measured on WildClaw #15-#18 (2026-11-23/24): six units
    each way. Only the request field yields the single trailing receipt, and
    only the forwarder can set it.

    Narrow by intent: ``chat_completions`` only (``stream_options`` is a chat
    field; Messages and Responses streams carry their own usage), ``stream``
    exactly ``True``, and ``include_usage`` is the only key touched.
    ``continuous_usage_stats`` is never added, and never removed either -- a
    consumer that asked for continuous usage chose its receipts, and the
    metering's existing rule answers for that. ``stream_options: null`` counts
    as not having asked and is filled in like an absent field: the key is
    optional, and JSON ``null`` is how a serializer writes "none of these"
    rather than a shape someone meant to send. Any *other* non-object -- a
    string, a number, a list -- is left exactly as it is, for the request-bound
    validator upstream to refuse, rather than repaired here.

    Returns the bytes to forward and at most one record, so a request
    contributes at most one journal row. A request that already asks is
    returned as the *same bytes object* and reports nothing: it was not edited,
    and a row for it would make the count unreadable.
    """
    if getattr(getattr(driver, 'spec', None), 'api_protocol', None) != 'chat_completions':
        return payload, None
    if request.get('stream') is not True:
        return payload, None
    options = request.get('stream_options')
    if options is not None and not isinstance(options, dict):
        # Not our shape to repair: the configured request-bound validator
        # refuses it, and naming it here would answer for that guard.
        return payload, None
    # ``None`` here is both an absent key and an explicit ``null``; the
    # docstring says why the two are treated alike.
    had = options is not None
    if had and options.get('include_usage') is True:
        return payload, None
    edited = {**request, 'stream_options': {**(options or {}), 'include_usage': True}}
    record = {'added': not (had and 'include_usage' in options),
              'rewritten': bool(had and 'include_usage' in options),
              'had_stream_options': had,
              'continuous_present': bool(had and 'continuous_usage_stats' in options)}
    try:
        forwarded = json.dumps(edited, ensure_ascii=False, separators=(",", ":"),
                               allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        # ``NaN``/``Infinity`` parse and will not re-serialize strictly. Such a
        # request is refused either way, so stand down and let the dedicated
        # guard name the cause -- and say in the row that nothing was added,
        # because a row claiming an edit that is not on the wire is worse than
        # no row.
        return payload, {**record, 'added': False, 'rewritten': False,
                         'reason': 'payload_not_serializable'}
    # Only now does the parsed request match what is sent, so the shape a
    # rejection reports is the shape that went upstream.
    request.update(edited)
    return forwarded, record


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
import socket
import sys
import threading
import time
from uuid import uuid4

config_path, port = sys.argv[1], int(sys.argv[2])
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
root = Path(config["root"])
requests, responses = root / "requests", root / "responses"
stop_marker = root / "stopped.json"
api_key, operation, scope = config["api_key"], config["operation"], config["scope_id"]
deadline_s, max_body = float(config["timeout_s"]), int(config["max_body_bytes"])
# Limits, and all three are optional: a configuration without them is the relay
# every consumer had before they existed. They matter where the relay shares a
# pids limit with an untrusted process: it runs as another uid, a nested
# container counts every uid's tasks against one limit, and one thread per
# connection means a process that opens connections and sends nothing (or
# drips a byte at a time) could hold a thread each until the task deadline and
# leave nothing for the trusted side.
#
#  * max_connections: how many connections are served at once; the rest are
#    refused with 503 rather than queued behind a thread;
#  * read_deadline_s: a wall-clock deadline for one whole request, headers
#    included. A socket timeout alone is not a deadline -- one byte resets it --
#    so a timer shuts the reading end at the deadline, whatever is arriving;
#  * watch_stop: read the Host bridge's stop marker and answer 503 at once
#    instead of waiting out timeout_s.
max_connections = config.get("max_connections")
read_deadline_s = config.get("read_deadline_s")
watch_stop = bool(config.get("watch_stop"))
max_connections = None if max_connections is None else int(max_connections)
read_deadline_s = None if read_deadline_s is None else float(read_deadline_s)
slots = None if max_connections is None else threading.BoundedSemaphore(max_connections)
refusals = [0, 0.0]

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
    timeout = read_deadline_s  # a per-recv backstop; the timer below is the deadline
    def log_message(self, *args):
        pass
    def setup(self):
        BaseHTTPRequestHandler.setup(self)
        self.watchdog = None
        if read_deadline_s is not None:
            # One byte resets a socket timeout, so a client dripping a byte a
            # second would hold this thread for as long as it liked. This timer
            # shuts the reading end at the deadline instead; a read in progress
            # then ends, the request is short, and the handler answers 400.
            self.watchdog = threading.Timer(read_deadline_s, self.stop_reading)
            self.watchdog.daemon = True
            self.watchdog.start()
    def stop_reading(self):
        try:
            self.connection.shutdown(socket.SHUT_RD)
        except OSError:
            pass
    def disarm(self):
        """Once the request is in, waiting for the Host's answer is not a read deadline."""
        if self.watchdog is not None:
            self.watchdog.cancel()
            self.watchdog = None
    def finish(self):
        self.disarm()
        BaseHTTPRequestHandler.finish(self)
    def read_body(self, length):
        try:
            return self.rfile.read(length)
        except OSError:  # the deadline shut the reading end, or the peer went away
            return b""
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
        payload = self.read_body(length)
        if len(payload) != length:
            self.reply(400, error_body("truncated_request")); return
        self.disarm()
        if watch_stop and stop_marker.exists():
            # The Host bridge stopped serving (a limit breach, or a directory it
            # could not read). Saying so at once beats a request that sits in
            # the directory until the deadline and then times out.
            self.reply(503, error_body("bridge_stopped")); return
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
                if watch_stop and stop_marker.exists():
                    self.reply(503, error_body("bridge_stopped")); return
                time.sleep(0.02)
            except Exception:
                self.reply(502, error_body("bridge_response_invalid")); return
        self.reply(504, error_body("bridge_response_timeout"))

def refuse(connection):
    """Say 503 before closing: a connection dropped in silence is indistinguishable from a crash."""
    body = error_body("relay_busy")
    head = ("HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
            "Content-Length: " + str(len(body)) + "\r\nRetry-After: 1\r\nConnection: close\r\n\r\n")
    try:
        connection.sendall(head.encode("ascii") + body)
    except OSError:
        pass
    refusals[0] += 1
    now = time.monotonic()
    if now - refusals[1] > 5:
        refusals[1] = now
        print("relay refused %d connection(s) over its limit of %d" % (refusals[0], max_connections),
              file=sys.stderr, flush=True)

class Relay(ThreadingHTTPServer):
    daemon_threads = True
    def process_request(self, request, client_address):
        """Refuse the connection rather than start a thread we have no slot for."""
        if slots is not None and not slots.acquire(blocking=False):
            refuse(request)
            self.shutdown_request(request)
            return
        try:
            ThreadingHTTPServer.process_request(self, request, client_address)
        except BaseException:
            if slots is not None:
                slots.release()
            raise
    def process_request_thread(self, request, client_address):
        try:
            ThreadingHTTPServer.process_request_thread(self, request, client_address)
        finally:
            if slots is not None:
                slots.release()

Relay(("127.0.0.1", port), Handler).serve_forever()
'''


#: What a relay serving an untrusted process is given (``relay_config(limits=True)``):
#: how many connections it serves at once, the wall-clock deadline for one whole
#: request, and whether it reads the Host bridge's stop marker. Off by default,
#: so a configuration without them is the relay every consumer had before.
RELAY_LIMIT_DEFAULTS: dict[str, object] = {"max_connections": 32, "read_deadline_s": 30.0, "watch_stop": True}


def relay_config(*, root: str, api_key: str, operation: str, scope_id: str, timeout_s: float,
                 max_body_bytes: int = 16 << 20, limits=None) -> dict[str, object]:
    """The consumer relay's configuration; write it mode 0600, it holds the scoped token.

    ``limits`` is off by default: the relay then serves every connection that
    arrives, with no deadline and no stop marker, exactly as it did before the
    limits existed. A consumer whose untrusted process shares a ``pids_limit``
    with the relay passes ``True`` (or a mapping of overrides from
    :data:`RELAY_LIMIT_DEFAULTS`), because one thread per connection is
    otherwise a way to exhaust that limit.
    """
    caps: dict[str, object] = {}
    if limits:
        caps = dict(RELAY_LIMIT_DEFAULTS)
        if limits is not True:
            if not isinstance(limits, dict):
                raise ValueError("relay limits must be a boolean or a mapping")
            unknown = sorted(set(limits) - set(caps))
            if unknown:
                raise ValueError("unknown relay limit: " + ", ".join(unknown))
            caps.update(limits)
    return {"root": root, "api_key": api_key, "operation": "/v1" + operation, "scope_id": scope_id,
            "timeout_s": timeout_s, "max_body_bytes": max_body_bytes, **caps}


class SharedFileDriverBridge:
    """Serve bounded proxy requests without making a Host TCP port reachable.

    The mounted directory is attacker-writable, so it is treated exactly like
    an untrusted network peer: names, file types, sizes, token, operation and
    request bytes are checked before forwarding anything upstream.

    The directory has no quota of its own, so a run may give the bridge
    limits; with none (the default) it counts nothing and serves whatever
    arrives, as every consumer did before the limits existed. Given
    ``max_files`` or ``max_bytes``, every poll it counts the consumer's own
    files first -- the requests, the claims, and anything else written beside
    them; the responses are the Host's own and are swept by age instead. More
    files than ``max_files``, more than ``max_bytes`` in all, a request file
    larger than an envelope may be, or any directory below the three it made is
    a breach: the bridge stops serving for good, writes ``stopped.json`` so the
    consumer's relay answers at once instead of waiting, records the breach in
    :attr:`limit_breach` and :attr:`stopped`, and calls ``on_limit`` once.
    ``fault`` tells the caller whose breach it was: ``consumer`` for a limit,
    ``bridge`` for a directory the Host itself could not read -- which it also
    records, rather than stopping silently as it once did. Nothing claimed goes
    upstream after a stop, so a breach stops the billing too. With
    ``max_in_flight``, at most that many requests are served at once and the
    rest wait unclaimed; with ``response_ttl_s``, a response nobody read for
    that long is removed, since a relay that timed out or was killed never
    comes back for it.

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
                 on_request_edit: Callable[..., None] | None = None,
                 max_files: int | None = None, max_bytes: int | None = None,
                 max_in_flight: int | None = None, response_ttl_s: float | None = None,
                 private: bool = False):
        if not api_key or not scope_id:
            raise ValueError("shared driver bridge requires a scoped credential and scope")
        if type(max_body_bytes) is not int or not 1 <= max_body_bytes <= _MAX_ENVELOPE_BYTES:
            raise ValueError("shared driver bridge body limit is invalid")
        if not isinstance(poll_s, (int, float)) or poll_s <= 0:
            raise ValueError("shared driver bridge poll interval is invalid")
        for name, value, low in (("files", max_files, 1), ("bytes", max_bytes, _MAX_ENVELOPE_BYTES),
                                 ("in-flight", max_in_flight, 1)):
            if value is not None and (type(value) is not int or value < low):
                raise ValueError("shared driver bridge %s limit is invalid" % name)
        if response_ttl_s is not None and (not isinstance(response_ttl_s, (int, float))
                                           or isinstance(response_ttl_s, bool) or response_ttl_s <= 0):
            raise ValueError("shared driver bridge response lifetime is invalid")
        if type(private) is not bool:
            raise ValueError("shared driver bridge private flag must be a boolean")
        parent = Path(root_parent)
        if not parent.is_absolute() or parent.is_symlink() or not parent.is_dir():
            raise ValueError("shared driver bridge root parent must be an existing absolute directory")
        self.driver = driver
        self.api_key, self.scope_id = api_key, scope_id
        self.max_body_bytes, self.poll_s = max_body_bytes, float(poll_s)
        self.on_failure, self.on_rejection, self.on_limit = on_failure, on_rejection, on_limit
        self.on_request_edit = on_request_edit
        self.max_files, self.max_bytes, self.max_in_flight = max_files, max_bytes, max_in_flight
        self.response_ttl_s = None if response_ttl_s is None else float(response_ttl_s)
        #: The consumer's breach, for the caller that scores it; ``None`` if the
        #: bridge stopped for a reason that is not the consumer's doing.
        self.limit_breach: dict[str, object] | None = None
        #: Why serving stopped, whosever fault it was; ``None`` while serving.
        self.stopped: dict[str, object] | None = None
        mode = 0o700 if private else 0o777
        self.root = Path(tempfile.mkdtemp(prefix="multivac-rsi-driver-", dir=parent))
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
        self._thread = Thread(target=self._serve, name="multivac-rsi-shared-driver-bridge", daemon=True)
        self._thread.start()
        return self

    def _safe_file(self, path: Path, *, limit: int) -> bytes:
        """Read a regular file of at most ``limit`` bytes, and never block on opening it.

        A consumer that can write the directory can put a named pipe where a
        request belongs. Opening one blocks until a writer appears, and with an
        in-flight limit a handful of them would hold every slot for the rest of
        the session, so the open is non-blocking and the descriptor itself --
        not a name that may have been replaced since -- decides what was read.
        """
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(path, flags)
        except OSError as failure:
            # A symlink (ELOOP, from O_NOFOLLOW), a device with no reader, a
            # file that went away: an invalid request file, and a rejection --
            # not an upstream failure. Letting it reach the generic handler let
            # whoever can write the directory forge upstream-failure records.
            raise ValueError("unopenable shared bridge file (%s)" % type(failure).__name__) from None
        try:
            opened = os.fstat(descriptor)
            if not stat_module.S_ISREG(opened.st_mode) or opened.st_size < 1 or opened.st_size > limit:
                raise ValueError("invalid shared bridge file")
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
            # This key set is closed, and no key in it is a request identity.
            # So every call below reaches ``BudgetedDriverRequests`` without
            # one and is given a fresh one, and the duplicate-dispatch refusal
            # has no cause on this path -- which is why there is no
            # ``DriverRequestAlreadySent`` branch further down. The TCP proxy
            # is the path that does have a cause for it: it derives a logical
            # identity from a configured header
            # (``driver_proxy.py``, ``tests/test_driver_logical_identity.py``).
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
                elif self.stopped is not None:
                    # Claimed before the bridge stopped, read after. Nothing goes
                    # upstream once it has stopped, so a breach bounds what the
                    # consumer can spend as well as what it is served.
                    result = self._error(409, "bridge_stopped")
                else:
                    request = _json_object(payload)
                    # Before the shape is read and before anything is sent, so
                    # the bytes the driver bounds, meters and keys its ledger
                    # ``ref`` on are the same bytes -- there is no unedited
                    # second copy anywhere below this line.
                    payload, usage_edit = _stream_usage_edit(self.driver, payload, request)
                    shape = _request_shape(request)
                    if usage_edit is not None and self.on_request_edit is not None:
                        try:
                            self.on_request_edit(**usage_edit)
                        except Exception:  # noqa: BLE001 - a journal never fails a request
                            pass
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
        except DriverServiceBusy:
            # The refusal the TCP proxy answers 429 to. It comes from the same
            # guard as ``DriverServiceUnavailable`` just below, which this
            # bridge has always answered -- so the guard is in play here, and
            # until this branch existed the Host's own "every slot is taken"
            # left as 502 ``driver_upstream_failed``: the provider's fault by
            # the look of it, with the one condition that says to raise
            # ``max_concurrent_requests`` hidden inside it.
            #
            # There is no ``Retry-After`` here. The envelope carries a status
            # and a code and has no headers of its own, so when to come back is
            # the consumer's own policy; the proxy, which has headers, sends
            # the hint.
            result = self._error(429, "driver_service_busy")
        except DriverServiceUnavailable:
            result = self._error(409, "driver_service_unavailable")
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
                from multivac_rsi.agent_driver import upstream_error_facts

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

    @property
    def _counting(self) -> bool:
        return self.max_files is not None or self.max_bytes is not None

    def _census(self) -> dict[str, object] | None:
        """The first breach of the directory's limits, or None; stops counting at the first one.

        Only the consumer's own files count against it: its requests, its
        claims, and anything else it wrote beside them. The responses are the
        Host's own bytes -- :meth:`_sweep` removes the ones nobody read -- so
        counting them would charge the consumer for the Host's writes.

        Files come and go while this runs: the relay renames a request in, a
        worker claims one, the relay unlinks a response it has just read. An
        entry that is already gone never counted for anything, so it is
        skipped. Before this, its ``FileNotFoundError`` reached the serve loop,
        which stopped the bridge with no breach, no call and no journal line,
        and every later request timed out.
        """
        files = size = 0
        for directory in (self.root, self.requests, self.claims, self.responses):
            counted = directory is not self.responses
            where = directory.name if directory is not self.root else "."
            try:
                entries = list(os.scandir(directory))
            except FileNotFoundError:
                continue
            for entry in entries:
                if directory is self.root and entry.name in _SUBDIRECTORIES + (STOP_MARKER,):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        return {"reason": "unexpected_directory", "fault": "consumer", "where": where}
                    if not counted:
                        continue
                    entry_size = entry.stat(follow_symlinks=False).st_size
                except FileNotFoundError:
                    continue
                if directory is self.requests and entry_size > _MAX_ENVELOPE_BYTES:
                    return {"reason": "request_file_limit", "fault": "consumer", "bytes": entry_size,
                            "limit": _MAX_ENVELOPE_BYTES}
                files += 1
                size += entry_size
                if self.max_files is not None and files > self.max_files:
                    return {"reason": "file_count_limit", "fault": "consumer", "files": files,
                            "limit": self.max_files}
                if self.max_bytes is not None and size > self.max_bytes:
                    return {"reason": "byte_limit", "fault": "consumer", "bytes": size, "limit": self.max_bytes}
        return None

    def _sweep(self, ttl_s: float | None = None) -> None:
        """Responses nobody read: a relay that timed out, was killed, or never came back.

        They are the Host's own bytes, so they are not the consumer's breach --
        but the directory is on shared storage with no quota, so they do not
        stay there for the length of a run either. Once the bridge has stopped,
        nobody will read any of them (the relay answers 503 from the marker),
        so the drain uses a zero lifetime.
        """
        ttl_s = self.response_ttl_s if ttl_s is None else ttl_s
        cutoff = time.time() - ttl_s
        with suppress(OSError):
            with os.scandir(self.responses) as entries:
                for entry in entries:
                    with suppress(OSError):
                        if entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < cutoff:
                            os.unlink(entry.path)

    def _mark_stopped(self, breach: dict[str, object]) -> None:
        """Tell the consumer's relay, so it answers 503 instead of waiting out its deadline."""
        encoded = json.dumps({key: value for key, value in breach.items() if key in ("reason", "fault")},
                             separators=(",", ":")).encode("utf-8")
        temporary = self.root / ("." + STOP_MARKER + "." + uuid4().hex + ".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
        try:
            os.write(descriptor, encoded)
        finally:
            os.close(descriptor)
        os.replace(temporary, self.root / STOP_MARKER)

    def _breach(self, breach: dict[str, object]) -> None:
        """Record why serving stopped, show the consumer, then tell the caller once."""
        self.stopped = breach
        if breach.get("fault") == "consumer":
            self.limit_breach = breach
        with suppress(OSError):
            self._mark_stopped(breach)
        if self.on_limit is not None:
            with suppress(Exception):
                self.on_limit(**breach)

    def _serve(self) -> None:
        while not self._closed.is_set():
            breach = None
            try:
                if self._counting:
                    breach = self._census()
                if breach is None and self.response_ttl_s is not None:
                    self._sweep()
                entries = () if breach is not None else tuple(self.requests.iterdir())
            except OSError as failure:
                if self._closed.is_set():
                    return  # the directory went with close(); that is not a stop worth recording
                # Not the consumer's breach, and not a silent stop either: an
                # unreadable bridge directory used to end this loop with no
                # record at all, and every later request then timed out.
                self._breach({"reason": "bridge_unreadable", "fault": "bridge", "error": type(failure).__name__})
                return self._drain()
            self._workers = {worker for worker in self._workers if worker.is_alive()}
            fresh = []
            for path in entries:
                if self.max_in_flight is not None and len(self._workers) + len(fresh) >= self.max_in_flight:
                    break
                request_id = path.stem
                if path.suffix != ".json" or not _REQUEST_ID.fullmatch(request_id):
                    continue
                if self._counting:
                    try:
                        size = path.lstat().st_size
                    except OSError:
                        continue
                    if size > _MAX_ENVELOPE_BYTES:
                        # It may have arrived after the census; an oversized request is a breach either way.
                        breach = {"reason": "request_file_limit", "fault": "consumer", "bytes": size,
                                  "limit": _MAX_ENVELOPE_BYTES}
                        break
                claimed = self.claims / path.name
                try:
                    os.replace(path, claimed)
                except OSError:
                    continue
                fresh.append((request_id, claimed))
            # The breach is recorded before any of this round's requests start,
            # so nothing claimed in the same round as a breach reaches upstream.
            if breach is not None:
                self._breach(breach)
            for request_id, claimed in fresh:
                worker = Thread(target=self._handle, args=(request_id, claimed), daemon=True)
                self._workers.add(worker)
                worker.start()
            if breach is not None:
                return self._drain()
            self._workers = {worker for worker in self._workers if worker.is_alive()}
            self._closed.wait(self.poll_s)

    def _drain(self) -> None:
        """After a stop: serve nothing, and keep the directory from growing until close().

        The consumer's relay reads ``stopped.json`` and answers 503, so no
        response written from here on will ever be read -- including the ones
        in-flight workers are still writing.
        """
        while not self._closed.is_set():
            self._sweep(0)
            self._closed.wait(max(self.poll_s, 0.05))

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
