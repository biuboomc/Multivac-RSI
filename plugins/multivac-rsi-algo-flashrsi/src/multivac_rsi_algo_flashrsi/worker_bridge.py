"""PlatformWorkerAgent bridging FlashRSI worker.ask/edit to metered call['model']."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import importlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

from multivac_rsi.algorithm_library import AlgorithmLibraryError
from multivac_rsi_algo_flashrsi.snapshot_bridge import apply_file_edits

EDIT_TAG = "FLASHRSI_FILE_EDITS"
_EDIT_BLOCK_RE = re.compile(
    rf"<{EDIT_TAG}>\s*(.*?)\s*</{EDIT_TAG}>",
    re.DOTALL,
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_genuine_usage(reply_meta: Any) -> dict[str, Any]:
    """Extract only genuine provider/reply token counts; never fabricate."""
    if not isinstance(reply_meta, Mapping):
        return {}
    usage: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
        val = reply_meta.get(key)
        if type(val) is int and val >= 0:
            usage[key] = val
    if "total_tokens" not in usage and "prompt_tokens" in usage and "completion_tokens" in usage:
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return usage


def _merge_usage(acc: dict[str, int], step_usage: Mapping[str, Any]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
        val = step_usage.get(key)
        if type(val) is int and val >= 0:
            acc[key] = acc.get(key, 0) + val


def _collect_working_dir_context(
    working_dir: Path,
    *,
    max_chars: int,
    readable_predicate: Callable[[str], bool] | None = None,
) -> str:
    """Render bounded, symlink-safe file listing of working_dir for edit prompts."""
    chunks: list[str] = []
    used = 0
    for root, dirs, names in os.walk(working_dir, followlinks=False):
        rel_root = Path(root).relative_to(working_dir)
        dirs[:] = sorted(
            d for d in dirs
            if d != "__pycache__" and not (rel_root == Path(".") and d.startswith("history-"))
        )
        for name in sorted(names):
            candidate = Path(root) / name
            try:
                st = candidate.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = candidate.relative_to(working_dir).as_posix()
            if readable_predicate is not None and not readable_predicate(rel):
                continue
            try:
                text = candidate.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = f"<binary {st.st_size} bytes>"
            block = f"=== {rel} ===\n{text}\n"
            if used + len(block) > max_chars:
                remaining = max(0, max_chars - used)
                if remaining > 0:
                    chunks.append(block[:remaining] + "\n...[truncated]")
                return "\n".join(chunks)
            chunks.append(block)
            used += len(block)
    return "\n".join(chunks)


def _parse_edit_payload(reply_text: str) -> tuple[dict[str, Any], str]:
    """Parse <FLASHRSI_FILE_EDITS> JSON payload and preserve surrounding response/tags."""
    text = reply_text.strip()
    match = _EDIT_BLOCK_RE.search(reply_text)
    remainder = ""
    if match:
        raw_json = match.group(1).strip()
        remainder = (reply_text[: match.start()] + reply_text[match.end() :]).strip()
    else:
        fenced_matches = list(_FENCED_JSON_RE.finditer(text))
        if fenced_matches:
            last_exc: json.JSONDecodeError | None = None
            non_dict_seen = False
            for fenced in fenced_matches:
                candidate_raw = fenced.group(1).strip()
                try:
                    candidate = json.loads(candidate_raw)
                except json.JSONDecodeError as exc:
                    last_exc = exc
                    continue
                if isinstance(candidate, dict):
                    remainder = (text[: fenced.start()] + text[fenced.end() :]).strip()
                    return candidate, remainder
                non_dict_seen = True
            if last_exc is not None:
                raise AlgorithmLibraryError(
                    f"worker.edit reply did not contain valid JSON: {last_exc}"
                ) from last_exc
            if non_dict_seen:
                raise AlgorithmLibraryError("worker.edit JSON payload must be a JSON object")
        raw_json = text
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise AlgorithmLibraryError(f"worker.edit reply did not contain valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AlgorithmLibraryError("worker.edit JSON payload must be a JSON object")
    return parsed, remainder



def _snapshot_working_dir(working_dir: Path) -> dict[str, tuple[str, int]]:
    """Hash all regular non-symlink files in working_dir for post-edit verification."""
    import hashlib

    snap: dict[str, tuple[str, int]] = {}
    for root, dirs, names in os.walk(working_dir, followlinks=False):
        rel_root = Path(root).relative_to(working_dir)
        dirs[:] = sorted(
            d for d in dirs
            if d not in {"__pycache__", ".git"}
            and not (rel_root == Path(".") and d.startswith("history-"))
        )
        for name in sorted(names):
            candidate = Path(root) / name
            try:
                st = candidate.lstat()
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            rel = candidate.relative_to(working_dir).as_posix()
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            snap[rel] = (digest, int(st.st_size))
    return snap


def _verify_post_edit_changes(
    working_dir: Path,
    before: Mapping[str, tuple[str, int]],
    *,
    writable_predicate: Callable[[str], bool] | None,
    max_edited_files: int,
    max_edit_bytes: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Audit workspace mutations performed by a coding_agent_executor against path/size caps."""
    import hashlib

    after: dict[str, tuple[str, int]] = {}
    for root, dirs, names in os.walk(working_dir, followlinks=False):
        rel_root = Path(root).relative_to(working_dir)
        dirs[:] = sorted(
            d for d in dirs
            if d not in {"__pycache__", ".git"}
            and not (rel_root == Path(".") and d.startswith("history-"))
        )
        for name in sorted(names):
            candidate = Path(root) / name
            st = candidate.lstat()
            rel = candidate.relative_to(working_dir).as_posix()
            if stat.S_ISLNK(st.st_mode):
                raise AlgorithmLibraryError(
                    f"coding_agent_executor created forbidden symlink: {rel!r}"
                )
            if not stat.S_ISREG(st.st_mode):
                continue
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            after[rel] = (digest, int(st.st_size))

    written: list[str] = []
    written_bytes = 0
    for rel, (digest, size) in sorted(after.items()):
        prev = before.get(rel)
        if prev is None or prev[0] != digest:
            if writable_predicate is not None and not writable_predicate(rel):
                raise AlgorithmLibraryError(
                    f"coding_agent_executor modified non-writable path: {rel!r}"
                )
            written.append(rel)
            written_bytes += size

    deleted: list[str] = []
    for rel in sorted(before):
        if rel not in after:
            if writable_predicate is not None and not writable_predicate(rel):
                raise AlgorithmLibraryError(
                    f"coding_agent_executor deleted non-writable path: {rel!r}"
                )
            deleted.append(rel)

    total_touched = len(written) + len(deleted)
    if total_touched > max_edited_files:
        raise AlgorithmLibraryError(
            f"coding_agent_executor touched {total_touched} files, exceeding max_edited_files={max_edited_files}"
        )
    if written_bytes > max_edit_bytes:
        raise AlgorithmLibraryError(
            f"coding_agent_executor wrote {written_bytes} bytes, exceeding max_edit_bytes={max_edit_bytes}"
        )
    return tuple(written), tuple(deleted)


def make_platform_worker_agent(
    *,
    model: Any,
    algo_name: str,
    max_model_calls: int,
    max_edit_turns: int,
    max_edited_files: int,
    max_edit_bytes: int,
    max_tokens: int,
    max_context_chars: int,
    edit_handler: Callable[..., Any] | None = None,
    coding_agent_executor: Callable[..., Mapping[str, Any]] | None = None,
    writable_predicate: Callable[[str], bool] | None = None,
    readable_predicate: Callable[[str], bool] | None = None,
    worker_config: Mapping[str, Any] | None = None,
):
    """Dynamically construct a PlatformWorkerAgent subclassing flashrsi.core.Agent."""
    agent_mod = importlib.import_module("flashrsi.core.agent")
    traj_mod = importlib.import_module("flashrsi.core.trajectory")
    Agent = agent_mod.Agent
    Trajectory = traj_mod.Trajectory

    if isinstance(max_model_calls, bool) or not isinstance(max_model_calls, int) or max_model_calls < 0:
        raise AlgorithmLibraryError("max_model_calls must be a non-negative integer")
    if isinstance(max_edit_turns, bool) or not isinstance(max_edit_turns, int) or max_edit_turns < 1:
        raise AlgorithmLibraryError("max_edit_turns must be a positive integer")
    if edit_handler is not None and not callable(edit_handler):
        raise AlgorithmLibraryError("edit_handler must be callable when provided")
    if coding_agent_executor is not None and not callable(coding_agent_executor):
        raise AlgorithmLibraryError("coding_agent_executor must be callable when provided")

    session_slug = f"flashrsi-{algo_name}".replace("/", "-")

    class PlatformWorkerAgent(Agent):
        name = "platform-worker"
        description = "Platform metered LLM worker bridge."

        def __init__(self) -> None:
            cfg = dict(worker_config or {})
            cfg["type"] = "agent"
            super().__init__(cfg)
            self.model_calls = 0

        def _next_model_handle(self, session_name: str | None = None):
            if self.model_calls >= max_model_calls:
                raise AlgorithmLibraryError(
                    f"worker model calls reached max_model_calls={max_model_calls}"
                )
            self.model_calls += 1
            session_fn = getattr(model, "session", None)
            if callable(session_fn):
                return session_fn(session_name or session_slug)
            return model

        async def _run(self, prompt: str, working_dir: Path | None = None):
            system_prompt = self.config.get("_worker_system_prompt")
            if working_dir is None:
                handle = self._next_model_handle()
                reply_text = handle.complete(
                    prompt,
                    system=system_prompt,
                    max_tokens=max_tokens,
                )
                last_fn = getattr(handle, "last_reply", None)
                usage = _extract_genuine_usage(last_fn() if callable(last_fn) else None)
                return Trajectory(
                    status="finished",
                    output=str(reply_text),
                    usage=usage,
                )

            wdir = Path(working_dir)
            if wdir.is_symlink() or not wdir.is_dir():
                raise AlgorithmLibraryError("working_dir must be a real directory, not a symlink")

            total_usage: dict[str, int] = {}
            if coding_agent_executor is not None:
                if self.model_calls >= max_model_calls:
                    raise AlgorithmLibraryError(
                        f"worker model calls reached max_model_calls={max_model_calls}"
                    )
                before = _snapshot_working_dir(wdir)
                raw_exec = coding_agent_executor(
                    working_dir=wdir,
                    prompt=prompt,
                    system=system_prompt,
                    algo_name=algo_name,
                    max_turns=max_edit_turns,
                    max_tokens=max_tokens,
                    writable_predicate=writable_predicate,
                    readable_predicate=readable_predicate,
                )
                exec_map = dict(raw_exec) if isinstance(raw_exec, Mapping) else {"output": str(raw_exec or "")}
                calls_used = exec_map.get("model_calls", 1)
                if isinstance(calls_used, bool) or not isinstance(calls_used, int) or calls_used < 1:
                    calls_used = 1
                self.model_calls += calls_used
                _verify_post_edit_changes(
                    wdir,
                    before,
                    writable_predicate=writable_predicate,
                    max_edited_files=max_edited_files,
                    max_edit_bytes=max_edit_bytes,
                )
                _merge_usage(total_usage, _extract_genuine_usage(exec_map.get("usage")))
                return Trajectory(
                    status=str(exec_map.get("status") or "finished"),
                    output=str(exec_map.get("output") or exec_map.get("response") or ""),
                    usage=total_usage,
                )

            if edit_handler is not None:
                bounded_model = _BoundedModelProxy(self, total_usage)
                raw_result = edit_handler(working_dir=wdir, prompt=prompt, model=bounded_model)
                if isinstance(raw_result, Mapping):
                    payload, remainder = dict(raw_result), ""
                else:
                    payload, remainder = _parse_edit_payload(str(raw_result))
                writes = {} if payload.get("writes") is None else payload.get("writes")
                deletes = [] if payload.get("deletes") is None else payload.get("deletes")
                apply_file_edits(
                    wdir,
                    writes=writes,
                    deletes=deletes,
                    max_edited_files=max_edited_files,
                    max_edit_bytes=max_edit_bytes,
                    writable_predicate=writable_predicate,
                )
                response_text = str(payload.get("response") or remainder or "")
                return Trajectory(status="finished", output=response_text, usage=total_usage)

            files_context = _collect_working_dir_context(wdir, max_chars=max_context_chars, readable_predicate=readable_predicate)
            edit_system = (
                (str(system_prompt) + "\n\n" if system_prompt else "")
                + f"You are editing files in a working directory. Reply with <{EDIT_TAG}>"
                + '{"writes": {"rel/path": "full file text"}, "deletes": [], "response": "<any requested tags or summary>"}'
                + f"</{EDIT_TAG}>. Put any tags requested by the prompt (such as <MANIFEST>, <NAME>, <DESIGN>, <EDITS>) "
                + "inside 'response' or outside the edit JSON tag."
            )
            current_prompt = (
                f"{prompt}\n\n"
                f"--- Current working directory files ---\n{files_context}\n"
            )
            last_error: Exception | None = None
            collected_responses: list[str] = []
            for turn in range(max_edit_turns):
                handle = self._next_model_handle()
                reply_text = str(
                    handle.complete(
                        current_prompt,
                        system=edit_system,
                        max_tokens=max_tokens,
                    )
                )
                last_fn = getattr(handle, "last_reply", None)
                _merge_usage(total_usage, _extract_genuine_usage(last_fn() if callable(last_fn) else None))
                try:
                    payload, remainder = _parse_edit_payload(reply_text)
                except AlgorithmLibraryError as exc:
                    last_error = exc
                    if turn + 1 < max_edit_turns:
                        current_prompt = (
                            f"Your previous reply could not be parsed as <{EDIT_TAG}> JSON ({exc}). "
                            f"Reply with valid JSON inside <{EDIT_TAG}>...</{EDIT_TAG}>."
                        )
                        continue
                    raise
                writes = payload.get("writes")
                deletes = payload.get("deletes")
                if writes is None:
                    writes = {}
                if deletes is None:
                    deletes = []
                apply_file_edits(
                    wdir,
                    writes=writes,
                    deletes=deletes,
                    max_edited_files=max_edited_files,
                    max_edit_bytes=max_edit_bytes,
                    writable_predicate=writable_predicate,
                )
                resp = str(payload.get("response") or remainder or "").strip()
                if resp:
                    collected_responses.append(resp)
                if not payload.get("continue_editing"):
                    return Trajectory(
                        status="finished",
                        output="\n".join(collected_responses),
                        usage=total_usage,
                    )
                files_context = _collect_working_dir_context(wdir, max_chars=max_context_chars, readable_predicate=readable_predicate)
                current_prompt = (
                    f"{prompt}\n\nContinue editing if needed, or set continue_editing=false.\n"
                    f"--- Current working directory files ---\n{files_context}\n"
                )
            if last_error is not None:
                raise last_error
            return Trajectory(
                status="finished",
                output="\n".join(collected_responses),
                usage=total_usage,
            )

    class _BoundedModelProxy:
        """Metered proxy ensuring programmatic edit_handler calls go through _next_model_handle()."""

        def __init__(
            self,
            worker_agent: PlatformWorkerAgent,
            total_usage: dict[str, int],
            *,
            session_name: str | None = None,
        ) -> None:
            self._worker = worker_agent
            self._total_usage = total_usage
            self._session_name = session_name
            self._last_handle: Any = None

        def session(self, name: str) -> "_BoundedModelProxy":
            return _BoundedModelProxy(
                self._worker,
                self._total_usage,
                session_name=name,
            )

        def complete(self, *args: Any, **kwargs: Any) -> Any:
            handle = self._worker._next_model_handle(self._session_name)
            self._last_handle = handle
            if "max_tokens" not in kwargs:
                kwargs["max_tokens"] = max_tokens
            reply = handle.complete(*args, **kwargs)
            last_fn = getattr(handle, "last_reply", None)
            _merge_usage(
                self._total_usage,
                _extract_genuine_usage(last_fn() if callable(last_fn) else None),
            )
            return reply

        def last_reply(self) -> Any:
            if self._last_handle is None:
                return None
            last_fn = getattr(self._last_handle, "last_reply", None)
            return last_fn() if callable(last_fn) else None

    return PlatformWorkerAgent()
