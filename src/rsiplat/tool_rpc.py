"""Host-mediated tools for disconnected POSIX workers over a shared queue.

The caller provisions a queue-only worker mount and a Host-private audit path.
No credentials or evaluator answers belong in the queue. This transport does
not itself provision network namespaces, mounts, or provider token accounting.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid


_ID = re.compile(r"[0-9a-f]{32}\.json\Z")
_LIMIT = 1024 * 1024


class ToolRpcError(RuntimeError):
    pass


class ToolRpcObservationTimeout(TimeoutError):
    def __init__(self, request_id: str):
        self.request_id = request_id
        super().__init__(f"tool RPC {request_id} observation timed out; observe this ID without resubmitting")


class _Directory:
    def __init__(self, path: Path):
        if os.name != "posix":
            raise RuntimeError("file tool RPC requires POSIX directory descriptors")
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    @classmethod
    def child(cls, parent, name, mode):
        try:
            os.mkdir(name, mode, dir_fd=parent.fd)
        except FileExistsError:
            pass
        result = cls.__new__(cls)
        result.fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent.fd)
        os.fchmod(result.fd, mode)
        return result

    def read(self, name: str):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _LIMIT:
                raise ValueError("invalid RPC file")
            with os.fdopen(os.dup(fd), "rb") as stream:
                blob = stream.read(_LIMIT + 1)
            if len(blob) > _LIMIT:
                raise ValueError("RPC file exceeds limit")
            return json.loads(blob)
        finally:
            os.close(fd)

    def write(self, name: str, value, *, private=False, exclusive=False):
        blob = json.dumps(value, ensure_ascii=False).encode()
        if len(blob) > _LIMIT:
            raise ValueError("RPC file exceeds limit")
        temporary = f".{uuid.uuid4().hex}.tmp"
        mode = 0o600 if private else 0o666
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     mode, dir_fd=self.fd)
        try:
            os.fchmod(fd, mode)
            with os.fdopen(fd, "wb") as stream:
                stream.write(blob)
                stream.flush()
                os.fsync(stream.fileno())
            if exclusive:
                os.link(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd,
                        follow_symlinks=False)
                os.unlink(temporary, dir_fd=self.fd)
            else:
                os.replace(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=self.fd)
            except FileNotFoundError:
                pass

    def names(self):
        return (name for name in os.listdir(self.fd) if _ID.fullmatch(name))

    def close(self):
        os.close(self.fd)


class FileToolRpcClient:
    def __init__(self, queue: Path, *, poll_s=0.05):
        if poll_s <= 0:
            raise ValueError("poll interval must be positive")
        self.requests = _Directory(Path(queue) / "requests")
        try:
            self.responses = _Directory(Path(queue) / "responses")
        except Exception:
            self.requests.close()
            raise
        self.poll_s = poll_s

    def submit(self, method: str, params: dict) -> str:
        if not isinstance(method, str) or not isinstance(params, dict):
            raise ValueError("invalid tool RPC call")
        name = uuid.uuid4().hex + ".json"
        self.requests.write(name, {"version": 1, "id": name[:-5], "method": method, "params": params})
        return name[:-5]

    def observe(self, request_id: str, *, timeout_s: float = 7200):
        if not isinstance(request_id, str) or not _ID.fullmatch(request_id + ".json") or timeout_s <= 0:
            raise ValueError("invalid tool RPC observation")
        name = request_id + ".json"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                result = self.responses.read(name)
            except FileNotFoundError:
                time.sleep(min(self.poll_s, max(0, deadline - time.monotonic())))
                continue
            if result.get("version") != 1 or result.get("id") != name[:-5]:
                raise ToolRpcError("RPC response identity mismatch")
            if result.get("ok") is not True:
                raise ToolRpcError(str(result.get("error", "tool failed")))
            return result["result"]
        # A timeout does not cancel the Host call or authorize a retry.
        raise ToolRpcObservationTimeout(request_id)

    def call(self, method: str, params: dict, *, timeout_s: float = 7200):
        if timeout_s <= 0:
            raise ValueError("observation timeout must be positive")
        return self.observe(self.submit(method, params), timeout_s=timeout_s)

    def close(self):
        self.requests.close()
        self.responses.close()


class FileToolRpcHost:
    def __init__(self, queue: Path, audit: Path, handlers: dict, *, max_calls: int,
                 max_concurrent: int = 4):
        queue, audit = Path(queue), Path(audit)
        if max_calls < 1 or max_concurrent < 1:
            raise ValueError("RPC limits must be positive")
        if audit.resolve().is_relative_to(queue.resolve()):
            raise ValueError("RPC audit must be Host-private, outside the shared queue")
        queue.mkdir(parents=True, exist_ok=True)
        audit.mkdir(parents=True, mode=0o700, exist_ok=True)
        shared, private = _Directory(queue), _Directory(audit)
        opened = []
        try:
            os.fchmod(private.fd, 0o700)
            self.requests = _Directory.child(shared, "requests", 0o777)
            opened.append(self.requests)
            self.responses = _Directory.child(shared, "responses", 0o777)
            opened.append(self.responses)
            self.audit_requests = _Directory.child(private, "requests", 0o700)
            opened.append(self.audit_requests)
            self.audit_responses = _Directory.child(private, "responses", 0o700)
            opened.append(self.audit_responses)
        except Exception:
            for directory in opened:
                directory.close()
            raise
        finally:
            shared.close()
            private.close()
        self.handlers = dict(handlers)
        self.max_calls, self.max_concurrent = max_calls, max_concurrent
        self.seen = set(self.audit_requests.names())
        self.pending = {}
        self.pool = ThreadPoolExecutor(max_workers=max_concurrent)
        for name in self.seen:
            try:
                result = self.audit_responses.read(name)
            except FileNotFoundError:
                result = self._response(name, error="Host call interrupted; no automatic retry")
                self.audit_responses.write(name, result, private=True, exclusive=True)
            self.responses.write(name, result)

    @staticmethod
    def _response(name, *, result=None, error=None):
        value = {"version": 1, "id": name[:-5], "ok": error is None}
        value["error" if error is not None else "result"] = error if error is not None else result
        return value

    def _finish(self, name, result):
        # Persist a private receipt before publishing the worker-visible result.
        self.audit_responses.write(name, result, private=True, exclusive=True)
        self.responses.write(name, result)

    def _flush(self):
        for name, future in list(self.pending.items()):
            if not future.done():
                continue
            try:
                response = self._response(name, result=future.result())
                # Check serializability/size before writing either receipt.
                if len(json.dumps(response, ensure_ascii=False).encode()) > _LIMIT:
                    raise ValueError("oversized result")
            except Exception:
                # Provider exception text can contain credentials; do not export it.
                response = self._response(name, error="Host tool failed")
            self._finish(name, response)
            del self.pending[name]

    def poll(self):
        self._flush()
        for name in self.requests.names():
            if name in self.seen:
                continue
            if len(self.seen) >= self.max_calls:
                self.audit_requests.write(name, {"id": name[:-5], "budget_rejected": True},
                                          private=True, exclusive=True)
                self.seen.add(name)
                self._finish(name, self._response(name, error="Host tool call budget exhausted"))
                continue
            if len(self.pending) >= self.max_concurrent:
                break
            try:
                request = self.requests.read(name)
                if (not isinstance(request, dict) or request.get("version") != 1
                        or request.get("id") != name[:-5]
                        or set(request) != {"version", "id", "method", "params"}
                        or not isinstance(request["method"], str)
                        or request["method"] not in self.handlers
                        or not isinstance(request["params"], dict)):
                    raise ValueError("invalid request")
            except (OSError, ValueError, TypeError):
                request = {"version": 1, "id": name[:-5], "rejected": True}
                self.audit_requests.write(name, request, private=True, exclusive=True)
                self.seen.add(name)
                self._finish(name, self._response(name, error="RPC request rejected"))
                continue
            self.audit_requests.write(name, request, private=True, exclusive=True)
            self.seen.add(name)
            self.pending[name] = self.pool.submit(self.handlers[request["method"]], request["params"])

    def serve(self, stop: threading.Event, *, poll_s=0.05):
        if poll_s <= 0:
            raise ValueError("poll interval must be positive")
        while not stop.is_set():
            self.poll()
            stop.wait(poll_s)

    def close(self):
        self.pool.shutdown(wait=True)
        self._flush()
        for directory in (self.requests, self.responses, self.audit_requests, self.audit_responses):
            directory.close()
