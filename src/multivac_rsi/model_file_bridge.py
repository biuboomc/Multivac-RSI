"""Shared-file controlled model handle bridge for sandboxed ``atomic`` operations.

Runs on the Host beside ``call["model"]`` (the run's metered model handle) and
serves bounded text-completion requests over a shared directory without ever
exposing raw API keys, upstream URLs, or Host network ports to the sandbox.
"""
from __future__ import annotations

from contextlib import suppress
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import tempfile
from threading import Event, Lock, Thread
import time
from typing import Any, Callable
from uuid import uuid4

from multivac_rsi.budget import TokenBudgetRejected
from multivac_rsi.driver_file_bridge import (
    BRIDGE_LIMIT_DEFAULTS,
    STOP_MARKER,
    SharedFileDriverBridge,
    _MAX_ENVELOPE_BYTES,
    _MAX_RESPONSE_BYTES,
    _REQUEST_ID,
    _json_object,
)
from multivac_rsi.op_definitions import MAX_TOKENS_CAP

_DEFAULT_MAX_REQUEST_BYTES = 4 << 20

#: Stdlib-only helper staged read-only at ``/job/handles/multivac_handles.py``.
SANDBOX_HANDLES_SOURCE = r'''"""Sandboxed controlled capability handles for multivac atomic operations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from uuid import uuid4


class ModelHandleError(RuntimeError):
    """Raised when a sandboxed model handle request is refused or fails."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def _load_bridge_config(config_path: str | Path | None = None) -> dict:
    target = config_path or os.environ.get("MULTIVAC_HANDLES_CONFIG")
    path = Path(target) if target else Path(__file__).with_name("model_bridge.json")
    if not path.is_file():
        raise ModelHandleError(
            "no live shared_file model bridge is configured in this sandbox; "
            "use phase_return model_requests when running mountless",
            code="bridge_unavailable",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ModelHandleError(f"cannot read model bridge config: {error}", code="bridge_invalid") from None
    if not isinstance(data, dict) or not data.get("root") or not data.get("token"):
        raise ModelHandleError("invalid model bridge config", code="bridge_invalid")
    return data


def model_complete(
    prompt: str,
    *,
    system: str | None = None,
    max_tokens: int = 4096,
    timeout_s: float = 120.0,
    config_path: str | Path | None = None,
) -> str:
    """Invoke the Host's budgeted model handle through the shared-file bridge."""
    if not isinstance(prompt, str):
        raise ModelHandleError("prompt must be a string", code="invalid_request")
    if system is not None and not isinstance(system, str):
        raise ModelHandleError("system must be a string or None", code="invalid_request")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ModelHandleError("max_tokens must be a positive integer", code="invalid_request")

    cfg = _load_bridge_config(config_path)
    cap = cfg.get("max_tokens_cap")
    if type(cap) is int and max_tokens > cap:
        raise ModelHandleError(f"max_tokens ({max_tokens}) exceeds cap ({cap})", code="invalid_request")

    root = Path(cfg["root"])
    stop_marker = root / "stopped.json"
    if stop_marker.exists():
        raise ModelHandleError("bridge_stopped: model bridge has stopped", code="bridge_stopped")

    request_id = uuid4().hex
    payload = json.dumps(
        {
            "token": cfg["token"],
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    req_dir = root / "requests"
    resp_dir = root / "responses"
    tmp_path = req_dir / f".{request_id}.{os.getpid()}.tmp"
    req_path = req_dir / f"{request_id}.json"
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
            try:
                dir_stat = req_dir.stat()
                if dir_stat.st_uid != os.geteuid():
                    try:
                        os.fchown(fd, dir_stat.st_uid, dir_stat.st_gid)
                    except OSError:
                        os.fchmod(fd, 0o644)
            except OSError:
                pass
        finally:
            os.close(fd)
        os.replace(tmp_path, req_path)
    except OSError as error:
        raise ModelHandleError(f"failed to submit model request: {error}", code="bridge_write_failed") from None

    resp_path = resp_dir / f"{request_id}.json"
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    while time.monotonic() < deadline:
        try:
            raw = resp_path.read_bytes()
        except FileNotFoundError:
            if stop_marker.exists():
                raise ModelHandleError("bridge_stopped: model bridge has stopped", code="bridge_stopped")
            time.sleep(0.02)
            continue
        try:
            resp_path.unlink()
        except OSError:
            pass
        try:
            reply = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ModelHandleError("invalid response from model bridge", code="bridge_response_invalid") from None
        if not isinstance(reply, dict):
            raise ModelHandleError("invalid response envelope from model bridge", code="bridge_response_invalid")
        if reply.get("ok") is True:
            return str(reply.get("text") or "")
        code = str(reply.get("code") or "model_error")
        err = str(reply.get("error") or "model call failed")
        raise ModelHandleError(f"{code}: {err}", code=code)

    raise ModelHandleError("timed out waiting for model bridge response", code="timeout")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sandboxed multivac capability handles CLI")
    sub = parser.add_subparsers(dest="handle", required=True)
    m = sub.add_parser("model", help="Call the controlled model handle")
    group = m.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt-file", help="Path to UTF-8 prompt file")
    group.add_argument("--prompt", help="Inline prompt string")
    m.add_argument("--system-file", help="Optional UTF-8 system prompt file")
    m.add_argument("--max-tokens", type=int, default=4096)
    m.add_argument("--timeout-s", type=float, default=120.0)
    m.add_argument("--config", help="Optional path to model_bridge.json")
    args = parser.parse_args(argv)

    if args.handle == "model":
        try:
            prompt = (
                Path(args.prompt_file).read_text(encoding="utf-8")
                if args.prompt_file is not None
                else args.prompt
            )
            system = (
                Path(args.system_file).read_text(encoding="utf-8")
                if args.system_file is not None
                else None
            )
            text = model_complete(
                prompt,
                system=system,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                config_path=args.config,
            )
        except ModelHandleError as error:
            print(str(error), file=sys.stderr)
            return 1
        sys.stdout.write(text)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
'''


class SharedFileModelBridge:
    """Serve bounded ``model.complete(...)`` calls over an untrusted shared directory."""

    def __init__(
        self,
        model: Any,
        *,
        root_parent: str | Path,
        max_calls: int,
        token: str | None = None,
        max_tokens_cap: int = MAX_TOKENS_CAP,
        max_request_bytes: int = _DEFAULT_MAX_REQUEST_BYTES,
        poll_s: float = 0.02,
        on_limit: Callable[..., None] | None = None,
        max_files: int | None = None,
        max_bytes: int | None = None,
        max_in_flight: int | None = None,
        response_ttl_s: float | None = None,
        private: bool = False,
    ) -> None:
        if model is None or not model or not hasattr(model, "complete"):
            raise ValueError("shared model bridge requires a configured model handle")
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError("shared model bridge max_calls must be a non-negative integer")
        if type(max_tokens_cap) is not int or not (1 <= max_tokens_cap <= MAX_TOKENS_CAP):
            raise ValueError(f"shared model bridge max_tokens_cap must be 1..{MAX_TOKENS_CAP}")
        if type(max_request_bytes) is not int or not (1 <= max_request_bytes <= _MAX_ENVELOPE_BYTES):
            raise ValueError("shared model bridge max_request_bytes is invalid")
        if isinstance(poll_s, bool) or not isinstance(poll_s, (int, float)) or poll_s <= 0:
            raise ValueError("shared model bridge poll interval is invalid")
        for name, value, low in (
            ("files", max_files, 1),
            ("bytes", max_bytes, _MAX_ENVELOPE_BYTES),
            ("in-flight", max_in_flight, 1),
        ):
            if value is not None and (type(value) is not int or value < low):
                raise ValueError(f"shared model bridge {name} limit is invalid")
        if response_ttl_s is not None and (
            isinstance(response_ttl_s, bool)
            or not isinstance(response_ttl_s, (int, float))
            or response_ttl_s <= 0
        ):
            raise ValueError("shared model bridge response lifetime is invalid")
        if type(private) is not bool:
            raise ValueError("shared model bridge private flag must be a boolean")

        parent = Path(root_parent)
        if not parent.is_absolute() or parent.is_symlink() or not parent.is_dir():
            raise ValueError("shared model bridge root parent must be an existing absolute directory")

        resolved_token = secrets.token_urlsafe(32) if token is None else token
        if not isinstance(resolved_token, str) or not resolved_token:
            raise ValueError("shared model bridge token must be a non-empty string")

        self.model = model
        self.token = resolved_token
        self.max_calls = max_calls
        self.max_tokens_cap = max_tokens_cap
        self.max_request_bytes = max_request_bytes
        self.poll_s = float(poll_s)
        self.on_limit = on_limit
        self.max_files = max_files
        self.max_bytes = max_bytes
        self.max_in_flight = max_in_flight
        self.response_ttl_s = None if response_ttl_s is None else float(response_ttl_s)
        self.limit_breach: dict[str, object] | None = None
        self.stopped: dict[str, object] | None = None

        root_mode = 0o700 if private else 0o755
        io_mode = 0o700 if private else 0o777
        self.root = Path(tempfile.mkdtemp(prefix="multivac-rsi-model-", dir=parent))
        self.requests = self.root / "requests"
        self.claims = self.root / "claims"
        self.responses = self.root / "responses"
        for directory, dir_mode in (
            (self.requests, io_mode),
            (self.claims, 0o700),
            (self.responses, io_mode),
        ):
            directory.mkdir(mode=dir_mode)
            directory.chmod(dir_mode)
        self.root.chmod(root_mode)

        self._call_lock = Lock()
        self._calls = 0
        self._closed = Event()
        self._thread: Thread | None = None
        self._workers: set[Thread] = set()

    @property
    def calls_used(self) -> int:
        with self._call_lock:
            return self._calls

    def reserve_external_calls(self, count: int) -> bool:
        """Atomically reserve *count* Host-mediated calls against ``max_calls``."""
        if type(count) is not int or count < 0:
            return False
        with self._call_lock:
            if self._calls + count > self.max_calls:
                return False
            self._calls += count
            return True

    def start(self) -> "SharedFileModelBridge":
        if self._thread is not None:
            return self
        self._thread = Thread(target=self._serve, name="multivac-rsi-shared-model-bridge", daemon=True)
        self._thread.start()
        return self

    def _safe_file(self, path: Path, *, limit: int) -> bytes:
        return SharedFileDriverBridge._safe_file(self, path, limit=limit)

    def _has_symlink_dir(self) -> bool:
        return (
            self.claims.is_symlink()
            or self.responses.is_symlink()
            or self.requests.is_symlink()
        )

    def _write_response(self, request_id: str, value: dict[str, object]) -> None:
        if self._has_symlink_dir():
            self._breach({"reason": "bridge_symlink_tamper", "fault": "consumer"})
            raise OSError("bridge directory replaced with symlink")
        encoded = json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if len(encoded) > _MAX_RESPONSE_BYTES:
            encoded = b'{"ok":false,"code":"response_too_large","error":"response exceeds bridge limit"}'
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
        if self._has_symlink_dir():
            with suppress(OSError):
                temporary.unlink()
            self._breach({"reason": "bridge_symlink_tamper", "fault": "consumer"})
            raise OSError("bridge directory replaced with symlink")
        os.replace(temporary, self.responses / (request_id + ".json"))

    def _error(self, code: str, error: str) -> dict[str, object]:
        return {"ok": False, "code": code, "error": error}

    def _handle(self, request_id: str, claimed: Path) -> None:
        try:
            envelope = _json_object(self._safe_file(claimed, limit=self.max_request_bytes))
            if set(envelope) != {"token", "prompt", "system", "max_tokens"}:
                raise ValueError("unsupported model bridge envelope")
            token = envelope["token"]
            prompt = envelope["prompt"]
            system = envelope["system"]
            max_tokens = envelope["max_tokens"]
            if not isinstance(token, str) or not hmac.compare_digest(
                token.encode("utf-8"), self.token.encode("utf-8")
            ):
                result = self._error("unauthorized", "invalid model bridge token")
            elif not isinstance(prompt, str):
                result = self._error("invalid_request", "prompt must be a string")
            elif system is not None and not isinstance(system, str):
                result = self._error("invalid_request", "system must be a string or null")
            elif type(max_tokens) is not int or not (1 <= max_tokens <= self.max_tokens_cap):
                result = self._error(
                    "invalid_request", f"max_tokens must be an integer in 1..{self.max_tokens_cap}"
                )
            else:
                reserved = False
                with self._call_lock:
                    if self.stopped is not None:
                        result = self._error("bridge_stopped", "model bridge has stopped")
                    elif self._calls >= self.max_calls:
                        result = self._error(
                            "model_call_limit", f"max_model_calls ({self.max_calls}) reached"
                        )
                    else:
                        self._calls += 1
                        reserved = True
                if reserved:
                    try:
                        text = self.model.complete(prompt, system=system, max_tokens=max_tokens)
                        result = {"ok": True, "text": "" if text is None else str(text)}
                    except TokenBudgetRejected:
                        result = self._error("budget_exhausted", "run token budget exhausted")
                    except Exception as failure:  # noqa: BLE001 - sanitize without leaking upstream secrets
                        result = self._error(
                            "model_call_failed", f"model call failed ({type(failure).__name__})"
                        )
        except ValueError as failure:
            result = self._error("invalid_request", str(failure)[:200] or "invalid request")
        except Exception as failure:  # noqa: BLE001 - sanitize without leaking upstream secrets
            result = self._error("model_call_failed", f"model call failed ({type(failure).__name__})")
        finally:
            with suppress(FileNotFoundError):
                claimed.unlink()
        with suppress(Exception):
            self._write_response(request_id, result)

    @property
    def _counting(self) -> bool:
        return self.max_files is not None or self.max_bytes is not None

    def _census(self) -> dict[str, object] | None:
        return SharedFileDriverBridge._census(self)

    def _sweep(self, ttl_s: float | None = None) -> None:
        if self.responses.is_symlink():
            return
        SharedFileDriverBridge._sweep(self, ttl_s)

    def _mark_stopped(self, breach: dict[str, object]) -> None:
        SharedFileDriverBridge._mark_stopped(self, breach)

    def _breach(self, breach: dict[str, object]) -> None:
        SharedFileDriverBridge._breach(self, breach)

    def _drain(self) -> None:
        SharedFileDriverBridge._drain(self)

    def _serve(self) -> None:
        while not self._closed.is_set():
            breach = None
            try:
                if self._has_symlink_dir():
                    breach = {"reason": "bridge_symlink_tamper", "fault": "consumer"}
                if breach is None and self._counting:
                    breach = self._census()
                if breach is None and self.response_ttl_s is not None:
                    self._sweep()
                entries = () if breach is not None else tuple(self.requests.iterdir())
            except OSError as failure:
                if self._closed.is_set():
                    return
                self._breach(
                    {"reason": "bridge_unreadable", "fault": "bridge", "error": type(failure).__name__}
                )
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
                    if size > self.max_request_bytes:
                        breach = {
                            "reason": "request_file_limit",
                            "fault": "consumer",
                            "bytes": size,
                            "limit": self.max_request_bytes,
                        }
                        break
                if self._has_symlink_dir():
                    breach = {"reason": "bridge_symlink_tamper", "fault": "consumer"}
                    break
                claimed = self.claims / path.name
                try:
                    os.replace(path, claimed)
                except OSError:
                    continue
                fresh.append((request_id, claimed))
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

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        if self.stopped is None:
            self.stopped = {"reason": "bridge_closed", "fault": "host"}
        with suppress(OSError):
            self._mark_stopped(self.stopped)
        if self._thread is not None:
            self._thread.join(timeout=2)
        for worker in tuple(self._workers):
            worker.join(timeout=2)
        with suppress(OSError):
            shutil.rmtree(self.root)

    def __enter__(self) -> "SharedFileModelBridge":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.close()


__all__ = [
    "BRIDGE_LIMIT_DEFAULTS",
    "MAX_TOKENS_CAP",
    "SANDBOX_HANDLES_SOURCE",
    "STOP_MARKER",
    "SharedFileModelBridge",
]
