"""Host-mediated AAR judge requests over a private evaluator mount.

The evaluator worker gets no provider credential or outbound network. It writes
one fixed-schema prompt request into its own evaluator mount; Host resolves the
configured model identity, calls a selected judge, and returns bool or None.
None is reserved for a completed judge decision that an item is unjudgeable.
Transport failures must fail evaluation rather than silently shrink its sample.

The owning TaskSetup must supply an evaluator-only mount inaccessible to Agent,
pin the model map, and charge usage. This component does not claim those bindings.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import uuid
from typing import Callable, Mapping


SCHEMA = "multivac_rsi.aar_judge_rpc.v1"
_IDENTIFIER = re.compile(r"[a-f0-9]{32}")


class AarJudgeProtocolError(RuntimeError):
    pass


def _atomic_json(path: Path, body: Mapping[str, object], *, mode: int = 0o600) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as output:
        os.chmod(temporary, mode)
        json.dump(body, output, ensure_ascii=False, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


class AarJudgeMailbox:
    """The same mailbox root is selected by Host, never by research Agent."""

    def __init__(self, root: str | Path, *, worker: bool = False):
        self.root = Path(root)
        self.requests = self.root / "requests"
        self.replies = self.root / "replies"
        self.claims = self.root / "claims"
        modes = ((self.root, 0o711), (self.requests, 0o1733),
                 (self.replies, 0o711), (self.claims, 0o700))
        for directory, mode in modes:
            if directory.is_symlink():
                raise AarJudgeProtocolError("AAR judge mailbox directory cannot be a symlink")
            if not worker:
                directory.mkdir(mode=mode, parents=True, exist_ok=True)
            if not directory.is_dir():
                raise AarJudgeProtocolError("AAR judge mailbox directory is invalid")
            if not worker:
                os.chmod(directory, mode)


class WorkerJudgeClient:
    """Callable supplied to the pinned upstream benchmark in evaluator worker."""

    def __init__(self, mailbox: AarJudgeMailbox, *, timeout_s=7200, poll_s=.1,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if timeout_s <= 0 or poll_s <= 0:
            raise ValueError("AAR judge wait limits must be positive")
        self.mailbox, self.timeout_s, self.poll_s = mailbox, timeout_s, poll_s
        self.clock, self.sleep = clock, sleep

    def call(self, original_model: str, prompt: str) -> bool | None:
        if not isinstance(original_model, str) or not original_model.strip():
            raise AarJudgeProtocolError("AAR judge identity is missing")
        if not isinstance(prompt, str) or not prompt.strip():
            raise AarJudgeProtocolError("AAR judge prompt is empty")
        identifier = uuid.uuid4().hex
        request = self.mailbox.requests / (identifier + ".json")
        reply = self.mailbox.replies / (identifier + ".json")
        # The worker runs as root while the Host service owns the GPFS mount
        # as account. A root-owned 0600 request is unreadable to Host.
        # The isolated evaluator mount permits a distinct GPFS worker UID.
        # Requests and replies are readable across that UID boundary; the
        # enclosing run stays private to Host and IDs are random.
        _atomic_json(request, {"schema_version": SCHEMA, "id": identifier,
                               "original_model": original_model, "prompt": prompt}, mode=0o644)
        deadline = self.clock() + self.timeout_s
        while not reply.is_file():
            if self.clock() >= deadline:
                raise AarJudgeProtocolError("AAR judge service timed out")
            self.sleep(min(self.poll_s, max(0.0, deadline - self.clock())))
        raw = json.loads(reply.read_text(encoding="utf-8"))
        if raw.get("schema_version") != SCHEMA or raw.get("id") != identifier:
            raise AarJudgeProtocolError("AAR judge reply identity differs")
        if raw.get("status") == "rejected":
            raise AarJudgeProtocolError("AAR judge request violated selected policy")
        if raw.get("status") == "failed":
            raise AarJudgeProtocolError("AAR judge provider failed")
        if raw.get("status") != "completed" or type(raw.get("verdict")) not in {bool, type(None)}:
            raise AarJudgeProtocolError("AAR judge reply is malformed")
        return raw["verdict"]

    def for_model(self, original_model: str):
        return lambda prompt: self.call(original_model, prompt)


class HostJudgeService:
    """Drain selected requests and keep provider credentials in Host process."""

    def __init__(self, mailbox: AarJudgeMailbox, *, model_map: Mapping[str, str],
                 judge: Callable[[str, str], bool | None], max_requests: int,
                 max_prompt_chars=20000, concurrency: int = 1):
        if not callable(judge) or not model_map or any(not key or not value for key, value in model_map.items()):
            raise ValueError("AAR judge requires a configured provider and model mapping")
        if type(max_prompt_chars) is not int or max_prompt_chars < 1:
            raise ValueError("AAR judge prompt limit must be positive")
        if type(max_requests) is not int or max_requests < 1:
            raise ValueError("AAR judge request budget must be positive")
        if type(concurrency) is not int or not 1 <= concurrency <= 64:
            raise ValueError("AAR judge concurrency must be an integer from 1 to 64")
        self._owner_file = (mailbox.root / "host.lock").open("a+b")
        os.chmod(mailbox.root / "host.lock", 0o600)
        try:
            import fcntl
            fcntl.flock(self._owner_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            # The real evaluator is Linux. Windows fixture tests still exercise
            # the transport contract, without claiming a process lock.
            pass
        except BlockingIOError as error:
            self._owner_file.close()
            raise AarJudgeProtocolError("AAR judge mailbox already has a Host owner") from error
        self.mailbox, self.model_map = mailbox, dict(model_map)
        self.judge, self.max_prompt_chars, self.max_requests = judge, max_prompt_chars, max_requests
        self._drain_lock = threading.RLock()
        self._count_lock = threading.Lock()
        self.completed = self.skipped = self.rejected = self.failed = 0
        self._restored_orphans = set()
        # Claims whose provider call is still running in this Host; any other
        # claim without a reply belongs to a Host that died mid-call.
        self._inflight: set[str] = set()
        self._call_failure: BaseException | None = None
        self._concurrency = concurrency
        self._pool = ThreadPoolExecutor(concurrency, thread_name_prefix="aar-judge") if concurrency > 1 else None
        try:
            self._restore_usage()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._pool is not None:
            # Host-only; the evaluator worker imports this module without it.
            from multivac_rsi.controller_stop import close_pool
            close_pool(self._pool)
        self._owner_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def _restore_usage(self) -> None:
        """Rebuild the request budget from durable replies after Host restart."""
        replied = set()
        for path in self.mailbox.replies.glob("*.json"):
            if not _IDENTIFIER.fullmatch(path.stem) or path.is_symlink():
                raise AarJudgeProtocolError("AAR judge reply path is unsafe")
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("schema_version") != SCHEMA or raw.get("id") != path.stem:
                raise AarJudgeProtocolError("AAR judge stored reply identity differs")
            replied.add(path.stem)
            status = raw.get("status")
            if status == "completed" and type(raw.get("verdict")) in {bool, type(None)}:
                self.completed += 1
                self.skipped += raw["verdict"] is None
            elif status == "failed":
                self.failed += 1
            elif status == "rejected":
                self.rejected += 1
            else:
                raise AarJudgeProtocolError("AAR judge stored reply is malformed")
        for path in self.mailbox.claims.glob("*.claim"):
            if not _IDENTIFIER.fullmatch(path.stem) or path.is_symlink():
                raise AarJudgeProtocolError("AAR judge claim path is unsafe")
            if path.stem not in replied:
                self._restored_orphans.add(path.stem)
                self.failed += 1

    def drain_once(self) -> int:
        with self._drain_lock:
            return self._drain_once()

    def _drain_once(self) -> int:
        if self._call_failure is not None:
            raise AarJudgeProtocolError("AAR judge reply could not be recorded") from self._call_failure
        handled = 0
        for path in sorted(self.mailbox.requests.glob("*.json")):
            identifier = path.stem
            if not _IDENTIFIER.fullmatch(identifier) or path.is_symlink():
                raise AarJudgeProtocolError("AAR judge request path is unsafe")
            reply = self.mailbox.replies / path.name
            with self._count_lock:
                running = identifier in self._inflight
                saturated = self._pool is not None and len(self._inflight) >= self._concurrency
            if reply.exists() or running:
                continue
            claim = self.mailbox.claims / (identifier + ".claim")
            if claim.exists():
                # A previous Host might have sent this request before it died.
                # Never replay an uncertain provider call or charge it twice.
                _atomic_json(reply, {"schema_version": SCHEMA, "id": identifier,
                                     "status": "failed"}, mode=0o644)
                if identifier not in self._restored_orphans:
                    self.failed += 1
                handled += 1
                continue
            if path.stat().st_size > (self.max_prompt_chars * 4 + 1024):
                raise AarJudgeProtocolError("AAR judge request is oversized")
            raw = json.loads(path.read_text(encoding="utf-8"))
            if (set(raw) != {"schema_version", "id", "original_model", "prompt"}
                or raw["schema_version"] != SCHEMA or raw["id"] != identifier):
                raise AarJudgeProtocolError("AAR judge request schema or identity differs")
            model, prompt = raw["original_model"], raw["prompt"]
            with self._count_lock:
                spent = self.completed + self.failed + self.rejected + len(self._inflight)
            if (not isinstance(model, str) or model not in self.model_map
                or not isinstance(prompt, str) or len(prompt) > self.max_prompt_chars
                or spent >= self.max_requests):
                _atomic_json(reply, {"schema_version": SCHEMA, "id": identifier, "status": "rejected"}, mode=0o644)
                with self._count_lock:
                    self.rejected += 1
            elif saturated:
                break
            else:
                # The exclusive durable claim precedes any provider side effect.
                # A restarted Host treats a claim without a reply as failure.
                try:
                    with claim.open("x", encoding="ascii") as marker:
                        os.chmod(claim, 0o600)
                        marker.write(identifier + "\n")
                        marker.flush()
                        os.fsync(marker.fileno())
                except FileExistsError:
                    continue
                if self._pool is None:
                    self._answer(identifier, reply, model, prompt)
                else:
                    with self._count_lock:
                        self._inflight.add(identifier)
                    self._pool.submit(self._answer_async, identifier, reply, model, prompt)
            handled += 1
        return handled

    def _answer_async(self, identifier, reply, model, prompt) -> None:
        try:
            self._answer(identifier, reply, model, prompt)
        except BaseException as error:
            # Leave the claim without a reply so it is never replayed, and
            # stop draining: the owner sees the failure on its next check.
            self._call_failure = error
        finally:
            with self._count_lock:
                self._inflight.discard(identifier)

    def _answer(self, identifier, reply, model, prompt) -> None:
        try:
            verdict = self.judge(self.model_map[model], prompt)
            if type(verdict) not in {bool, type(None)}:
                raise TypeError("configured judge returned no typed verdict")
        except Exception:
            _atomic_json(reply, {"schema_version": SCHEMA, "id": identifier,
                                 "status": "failed"}, mode=0o644)
            with self._count_lock:
                self.failed += 1
        else:
            _atomic_json(reply, {"schema_version": SCHEMA, "id": identifier,
                                 "status": "completed", "verdict": verdict,
                                 "original_model": model,
                                 "applied_model": self.model_map[model],
                                 "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}, mode=0o644)
            with self._count_lock:
                self.completed += 1
                self.skipped += verdict is None

    def private_usage(self) -> dict[str, int]:
        with self._count_lock:
            return {"completed": self.completed, "skipped": self.skipped,
                    "failed": self.failed, "rejected": self.rejected}

    def wait_idle(self, timeout_s: float = 60.0) -> bool:
        """Wait for in-flight calls; True when none remain."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._count_lock:
                if not self._inflight:
                    return True
            time.sleep(0.01)
        return False


class HostJudgePump:
    """Drain an evaluator-only mailbox while a native worker runs elsewhere.

    The owner must stop the worker before closing this pump. A service failure
    remains observable to the owner instead of being hidden in a daemon thread.
    """

    def __init__(self, service: HostJudgeService, *, interval_s: float = 0.05):
        if not 0 < interval_s <= 5:
            raise ValueError("AAR judge polling interval must be in (0, 5]")
        self.service = service
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failure: BaseException | None = None

    def start(self) -> "HostJudgePump":
        if self._thread is not None:
            raise RuntimeError("AAR judge pump is already started")

        def loop() -> None:
            try:
                while not self._stop.is_set():
                    if self.service.drain_once() == 0:
                        self._stop.wait(self.interval_s)
            except BaseException as error:
                self._failure = error
                self._stop.set()

        self._thread = threading.Thread(target=loop, name="aar-host-judge", daemon=True)
        self._thread.start()
        return self

    def check(self) -> None:
        if self._failure is not None:
            raise AarJudgeProtocolError("AAR Host judge service stopped") from self._failure

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise AarJudgeProtocolError("AAR Host judge service did not stop")
        self.service.close()
        self.check()

    def __enter__(self) -> "HostJudgePump":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.close()
