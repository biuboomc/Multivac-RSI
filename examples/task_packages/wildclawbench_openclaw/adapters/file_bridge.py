"""Host-owned model transport over an explicitly mounted shared directory.

This is a narrow fallback for local VM runtimes where a task container cannot
reach a Host TCP listener (notably some Podman-on-macOS arrangements).  It is
not a credential handoff: the target sees only the same short-lived scoped
token it would receive from :class:`DriverStreamProxy`; the upstream provider
key remains in the Host process.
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


class SharedFileDriverBridge:
    """Serve bounded proxy requests without making a Host TCP port reachable.

    The mounted directory is attacker-writable, so it is treated exactly like
    an untrusted network peer: names, file types, sizes, token, operation and
    request bytes are checked before forwarding anything upstream.
    """

    def __init__(self, driver, *, api_key: str, scope_id: str, root_parent: str | Path,
                 max_body_bytes: int = 16 << 20, poll_s: float = 0.02,
                 on_failure: Callable[..., None] | None = None,
                 on_rejection: Callable[..., None] | None = None):
        if not api_key or not scope_id:
            raise ValueError("shared driver bridge requires a scoped credential and scope")
        if type(max_body_bytes) is not int or not 1 <= max_body_bytes <= _MAX_ENVELOPE_BYTES:
            raise ValueError("shared driver bridge body limit is invalid")
        if not isinstance(poll_s, (int, float)) or poll_s <= 0:
            raise ValueError("shared driver bridge poll interval is invalid")
        parent = Path(root_parent)
        if not parent.is_absolute() or parent.is_symlink() or not parent.is_dir():
            raise ValueError("shared driver bridge root parent must be an existing absolute directory")
        self.driver = driver
        self.api_key, self.scope_id = api_key, scope_id
        self.max_body_bytes, self.poll_s = max_body_bytes, float(poll_s)
        self.on_failure, self.on_rejection = on_failure, on_rejection
        self.root = Path(tempfile.mkdtemp(prefix="rsiplat-wildclaw-driver-", dir=parent))
        self.requests = self.root / "requests"
        self.claims = self.root / "claims"
        self.responses = self.root / "responses"
        for directory in (self.requests, self.claims, self.responses):
            directory.mkdir(mode=0o777)
            directory.chmod(0o777)
        self.root.chmod(0o777)
        self._closed = Event()
        self._thread: Thread | None = None
        self._workers: set[Thread] = set()

    @property
    def operation_path(self) -> str:
        return "/v1" + self.driver.spec.operation

    def start(self):
        if self._thread is not None:
            return self
        self._thread = Thread(target=self._serve, name="wildclaw-shared-driver-bridge", daemon=True)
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
                    self.on_rejection(error_type=type(failure).__name__, request_shape=shape)
            result = self._error(400, "driver_request_or_usage_invalid")
        except Exception as failure:
            if self.on_failure is not None:
                with suppress(Exception):
                    self.on_failure(error_type=type(failure).__name__,
                                    http_status=(getattr(failure, "code", None)
                                                 if type(getattr(failure, "code", None)) is int else None),
                                    response_started=False)
            result = self._error(502, "driver_upstream_failed")
        finally:
            with suppress(FileNotFoundError):
                claimed.unlink()
        with suppress(Exception):
            self._write_response(request_id, result)

    def _serve(self) -> None:
        while not self._closed.is_set():
            try:
                entries = tuple(self.requests.iterdir())
            except OSError:
                break
            for path in entries:
                request_id = path.stem
                if path.suffix != ".json" or not _REQUEST_ID.fullmatch(request_id):
                    continue
                claimed = self.claims / path.name
                try:
                    os.replace(path, claimed)
                except OSError:
                    continue
                worker = Thread(target=self._handle, args=(request_id, claimed), daemon=True)
                self._workers.add(worker)
                worker.start()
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
