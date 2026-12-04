"""Reading and staging one part of an improvement object, for an algorithm.

Both adapted algorithms change a part and hand the result to ``evaluate``, and
both have to deal with the same thing: **a part is often a directory, and the
candidate the evaluator runs is that whole directory.**  EPFL's solver part is
``solver/``, and the checker invokes ``sh {solver}/run.sh`` -- so an operation
that wrote one text file as its candidate would stage something the evaluator
cannot run, and would learn that only from a failed evaluation.

So the shape is: the operation rewrites **one file inside the part**, named by
configuration (``options.file``), and stages a copy of the **whole part** as
the candidate.  Naming the file in configuration rather than inferring it is
deliberate -- a part with several files has no obvious entry point, and an
operation that picked one by guessing would silently evolve the wrong thing.
"""

from __future__ import annotations

import hashlib
import os
import ntpath
import re
import shutil
import stat
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

#: How much of the target file's text the model is shown.  A window, and every
#: caller reports whether it was one, so a truncated read is never silent.
TEXT_WINDOW = 12_000


class PartEditRefused(RuntimeError):
    """The part or the target inside it is not something to work on.

    ``recoverable`` says this refusal is about what *this operation* was given
    -- its ``options``, the target they name, the reply a model returned -- so a
    later lap can ask differently and the run goes on
    (``multivac_rsi.loop_runner.LAP_RECOVERABLE``). The default is False, for the
    refusals that say the run cannot edit parts at all: no improvement object
    declared, no mutable part in it, no bound root. Those end the run, because
    no lap can answer them.

    acc14o-1124a (2026-11-24 23:52:54Z) ended with three of its thirty
    submissions on the first kind -- "set options.file to one of design.py,
    run.sh" -- which is a complete repair instruction for the layer that wrote
    the operation.
    """

    def __init__(self, message: str, *, recoverable: bool = False) -> None:
        super().__init__(message)
        self.lap_recoverable = bool(recoverable)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_CODE_FENCE_SUFFIXES = frozenset({
    ".py", ".sh", ".bash", ".js", ".ts", ".mjs", ".cjs",
    ".json", ".yaml", ".yml", ".toml",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".go", ".java", ".rb", ".sql", ".r",
})
_FENCE_OPEN_RE = re.compile(r"^[ \t]*```[^\n`]*\r?\n?$")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]*```[ \t]*\r?\n?$")
_PY_FENCED_BLOCK_RE = re.compile(
    r"^[ \t]*```(?:python|py)?[ \t]*\r?\n([\s\S]*?\r?\n)[ \t]*```[ \t]*(?:\r?\n|$)",
    re.MULTILINE,
)


def strip_markdown_code_fence(text: str, *, target: str = "") -> str:
    """Unwrap surrounding markdown code fences for code-file targets only.

    Non-code targets (such as ``.md`` or ``.txt``) are returned unchanged so
    documentation and prompt files with fenced examples are never modified.
    """
    if not isinstance(text, str) or not text.strip():
        return text
    suffix = Path(target.strip()).suffix.lower() if target and target.strip() else ""
    if suffix not in _CODE_FENCE_SUFFIXES:
        return text

    lines = text.splitlines(keepends=True)
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    end = len(lines) - 1
    while end > start and not lines[end].strip():
        end -= 1

    if end > start and _FENCE_OPEN_RE.match(lines[start]) and _FENCE_CLOSE_RE.match(lines[end]):
        inner_lines = lines[start + 1 : end]
        inner = "".join(inner_lines)
        if suffix == ".py":
            try:
                compile(inner, target or "<candidate>", "exec")
                return inner
            except SyntaxError:
                pass
        has_intermediate_split = False
        for idx, ln in enumerate(inner_lines):
            if _FENCE_CLOSE_RE.match(ln):
                if any(later.strip() and not _FENCE_CLOSE_RE.match(later) for later in inner_lines[idx + 1 :]):
                    has_intermediate_split = True
                    break
        if not has_intermediate_split:
            return inner

    if suffix == ".py":
        try:
            compile(text, target or "<candidate>", "exec")
            return text
        except SyntaxError:
            pass
        valid_blocks: list[str] = []
        for match in _PY_FENCED_BLOCK_RE.finditer(text):
            body = match.group(1)
            try:
                compile(body, target or "<candidate>", "exec")
                valid_blocks.append(body)
            except SyntaxError:
                continue
        if len(valid_blocks) == 1:
            return valid_blocks[0]
        first_open = None
        last_close = None
        for idx in range(start, end + 1):
            if first_open is None and re.match(r"^[ \t]*```(?:python|py)?[ \t]*\r?\n?$", lines[idx]):
                first_open = idx
            if _FENCE_CLOSE_RE.match(lines[idx]):
                last_close = idx
        if first_open is not None and last_close is not None and last_close > first_open:
            candidate = "".join(lines[first_open + 1 : last_close])
            try:
                compile(candidate, target or "<candidate>", "exec")
                return candidate
            except SyntaxError:
                pass

    return text


#: Where an operation remembers what it has already staged, inside the run's
#: own ``state`` handle. Laps share it, which is the point: the monitor's
#: anti-cheat rule compares a submission against **every earlier submission of
#: the run**, so a within-lap check cannot see what it refuses.
STAGED_DIGESTS = "staged_digests"
_STATE_LOCK = threading.RLock()


def state_lock() -> threading.RLock:
    """Shared lock protecting RMW updates to ``services['state']``."""
    return _STATE_LOCK


def already_staged(call: Mapping[str, Any]) -> tuple[str, ...]:
    """The digests this run has already staged, in staging order.

    Comparable by construction: every entry was computed by :func:`digest` over
    the same replacement text, so a match here means the bytes are the same
    bytes. A part's recorded digest in the version ledger is computed over the
    **whole part** by ``declaration.scan``, so comparing a file's digest with
    it can never match -- which is how a ``novelty`` operation came to report a
    candidate novel while the monitor refused it as *identical payload
    resubmitted*.
    """
    state = call.get("state")
    if not isinstance(state, dict):
        return ()
    with _STATE_LOCK:
        return tuple(state.get(STAGED_DIGESTS) or ())


def remember_staged(call: Mapping[str, Any], mark: str) -> bool:
    """Record a staged digest. True when this run had not staged it before.

    It appends **always**, repeats included, because the list is "what this run
    staged, in order" -- which is what the monitor sees when it refuses an
    identical payload resubmitted. Skipping the append would make a repeat
    indistinguishable from a first staging to anything reading the list later,
    which is exactly how ``novelty`` missed one.
    """
    state = call.get("state")
    if not isinstance(state, dict):
        return True
    with _STATE_LOCK:
        seen = list(state.get(STAGED_DIGESTS) or ())
        fresh = mark not in seen
        seen.append(mark)
        state[STAGED_DIGESTS] = seen
        return fresh


def commit_staged_version(call: Mapping[str, Any], declaration, root: str | Path, *,
                          author: str = "", note: str = "",
                          parent: str | None = None):
    """Commit a staged version to ``call['ledger']`` with explicit parent."""
    ledger = call.get("ledger")
    if ledger is None:
        return None
    if parent is None:
        base_versions = call.get("base_versions")
        if isinstance(base_versions, Mapping):
            parent = base_versions.get(declaration.object_id)
        if parent is None:
            latest = ledger.latest(declaration.object_id)
            parent = latest.version_id if latest is not None else None
    return ledger.commit_boundary(
        declaration, root, produced_by=str(call.get("step") or ""),
        author=author, note=note, parent=parent)


def last_reply(model) -> dict | None:
    """The counts and stop reason of ``model``'s last call, or None if it keeps none.

    :class:`multivac_rsi.agent._MeteredLLM` keeps them per handle; a test double or
    a model handle without the method simply has none, and
    :func:`require_text` then says the cause is unknown rather than guessing.
    """
    read = getattr(model, "last_reply", None)
    if not callable(read):
        return None
    try:
        facts = read()
    except Exception:  # noqa: BLE001 - a diagnostic never replaces the refusal
        return None
    return dict(facts) if isinstance(facts, Mapping) else None


def require_text(answer: str, what: str, *, reply: Mapping[str, Any] | None = None) -> str:
    """An answer with nothing in it, refused with the cause the reply reported.

    ``OpenAICompatibleDriver.complete`` returns the response's text, and an
    empty string is a string, so a model that answered **nothing** reaches the
    caller as ``""``. Staging that answer produces an empty file, which scores
    ``infeasible_score`` on any task -- a result that reads as "the model wrote
    a bad program" when the model wrote no program. So it is refused here.

    What the refusal *says* comes from ``reply`` -- the last call's counts and
    stop reason (:func:`last_reply`, :mod:`multivac_rsi.driver_reply`). This used to
    say "Declare loop.driver.reasoning_allowance" unconditionally, which on
    tasr26 was a misdiagnosis: the allowance was declared (16384), and the
    reply was ``finish_reason=length`` with all 24384 completion tokens
    reported as reasoning. The allowance hint is now given only when that is
    what the reply reported; any other cause is named as itself.
    """
    if (answer or "").strip():
        return answer
    from multivac_rsi.driver_reply import empty_reply_cause
    raise PartEditRefused(
        "the model returned no text for " + what + ", so there is nothing to "
        "stage: " + empty_reply_cause(reply), recoverable=True)


#: How many instance rows an operation puts in front of a model. A suite can
#: have more instances than a prompt should carry, and a silent cut is what the
#: trajectory journal already does wrong, so the renderer says what it left out.
PER_TASK_SHOWN = 24


def per_task_lines(rows, *, metric: str = "") -> list[str]:
    """Instance rows as absolute figures, or [] when there are none.

    Each row is the instance's **own** measured value beside the record it is
    measured against -- ``measured_value`` and ``record_value``, the two names
    ``eval_broker.PER_TASK_ROW_FIELDS`` carries. Deliberately not a ratio or a
    gap: a relative score reads as a ceiling once it reaches zero, which is
    where several open-problem runs stopped, and an operation trading one
    instance off against another needs the figures, not the ratios.

    This is what ``feedback: per_task`` was for. The broker has been attaching
    the rows to each candidate since the level's granularity made them
    available, and every operation was dropping them.
    """
    if not isinstance(rows, Mapping) or not rows:
        return []
    out = ["", "--- each instance's own figure"
           + (" (%s)" % metric if metric else "") + " ---"]
    for name in sorted(rows)[:PER_TASK_SHOWN]:
        row = rows[name]
        if not isinstance(row, Mapping):
            continue
        parts = []
        if row.get("measured_value") is not None:
            parts.append("measured %s" % row["measured_value"])
        if row.get("record_value") is not None:
            parts.append("record %s" % row["record_value"])
        if row.get("feasible") is not None:
            parts.append("feasible" if row["feasible"] else "INFEASIBLE")
        if row.get("note"):
            parts.append(str(row["note"])[:60])
        out.append("%s: %s" % (name, ", ".join(parts) if parts else "no figure"))
    if len(rows) > PER_TASK_SHOWN:
        out.append("... and %d more instances not shown"
                   % (len(rows) - PER_TASK_SHOWN))
    return out


def ask_for_text(model, lines, *, max_tokens: int, what: str):
    """Ask a model for file text, and ask once more if it answers nothing.

    An empty answer is not a refusal and not an opinion.  On a reasoning model
    it is an exhausted output allowance: the whole ask went to hidden
    reasoning and the visible reply is the empty string.  The same request
    often answers on a second ask, so one empty reply should not end a run --
    which is what it did on epfl6, where round 1 produced 3262 bytes and round
    2 killed the run outright.

    The retry does not add information; it removes it, down to the one
    instruction that matters, because the previous ask is what the model spent
    its allowance thinking about.

    Returns the answer, which may still be empty, and how many calls it took.
    The refusal stays with :func:`require_text` at the call site, so each
    caller decides whether an empty answer loses one variant or the lap; the
    caller passes :func:`last_reply` so the refusal names what happened.

    The retry is not a cure for an output limit the ask needs more than: on
    tasr26 the shortened retry also spent all 24384 tokens on reasoning.
    """
    answer = model.complete("\n".join(lines), max_tokens=max_tokens)
    if (answer or "").strip():
        return answer, 1
    retry = list(lines) + [
        "", "--- your previous reply was empty ---",
        "Do not reason about this any further. Return only the complete text "
        "of " + what + ", beginning with its very first character."]
    return model.complete("\n".join(retry), max_tokens=max_tokens), 2


def declaration_of(call: Mapping[str, Any]):
    found = call.get("declaration")
    if found is None:
        raise PartEditRefused(
            "this run declared no improvement object, so there is no part to "
            "read or change; declare one in the run's improvement objects")
    return found


def mutable_part(declaration, *, flashrsi_role_wanted: str | None = None):
    """The part to work on: the mutable one, or the one of the wanted role."""
    mutable = [part for part in declaration.parts if part.mutable]
    if not mutable:
        raise PartEditRefused(
            f"{declaration.object_id!r} declares no mutable part, so there is "
            "nothing an operation is allowed to change")
    if flashrsi_role_wanted is None:
        return mutable[0]
    from multivac_rsi.improvement_object import flashrsi_role
    for part in mutable:
        if flashrsi_role(part.role) == flashrsi_role_wanted:
            return part
    # Our own role name for the part is not a guess either: it is what the run
    # declared, and what every lap record shows the layer above ("part":
    # "solver"). Taken only when it names exactly one mutable part.
    ours = [part for part in mutable
            if getattr(part.role, "value", part.role) == flashrsi_role_wanted]
    if len(ours) == 1:
        return ours[0]
    raise PartEditRefused(
        f"no mutable part of {declaration.object_id!r} maps onto FlashRSI's "
        f"{flashrsi_role_wanted!r}; the mutable parts map onto "
        + ", ".join(sorted({flashrsi_role(part.role) for part in mutable})),
        recoverable=True)


def part_path(call: Mapping[str, Any], declaration, part) -> Path:
    roots = call.get("object_roots") or {}
    root = roots.get(declaration.object_id)
    if root is None:
        raise PartEditRefused(
            f"the run bound no root for {declaration.object_id!r}, so its parts "
            "cannot be read")
    return Path(root) / part.location


def target_inside(call: Mapping[str, Any], source: Path) -> str:
    """The file within the part that an operation rewrites.

    Required when the part is a directory.  For a part that is itself a file,
    the part *is* the target and configuration need not repeat it.
    """
    named = str((call.get("options") or {}).get("file") or "").strip()
    if source.is_dir():
        if not named:
            files = sorted(child.name for child in source.iterdir() if child.is_file())
            raise PartEditRefused(
                "this part is a directory, so an operation has to be told which "
                "file inside it to rewrite; set options.file to one of "
                + (", ".join(files) if files else "its files"), recoverable=True)
        if ".." in Path(named).parts or Path(named).is_absolute():
            raise PartEditRefused("options.file stays inside the part",
                                  recoverable=True)
        return named
    if named and named != source.name:
        raise PartEditRefused(
            f"this part is the single file {source.name!r}, so options.file "
            f"{named!r} names something it does not contain", recoverable=True)
    return ""


def full_target_text(call: Mapping[str, Any], source: Path, target: str) -> str:
    """The target's whole text, for staging rather than for a prompt.

    :func:`read_target` cuts at :data:`TEXT_WINDOW` because a prompt has to fit
    an output allowance. Text that will be *written back* must not be cut:
    staging a windowed read of a long target writes a program with its tail
    removed and then measures it as if it were the parent.
    """
    path = source / target if target else source
    if not path.is_file():
        raise PartEditRefused(
            f"{path.name!r} is not a file in this part, so there is nothing to read",
            recoverable=True)
    return path.read_text(encoding="utf-8", errors="replace")


def read_target(call: Mapping[str, Any], source: Path, target: str) -> tuple[str, bool]:
    """The target's current text, and whether the read was cut short."""
    text = full_target_text(call, source, target)
    return (text[:TEXT_WINDOW], True) if len(text) > TEXT_WINDOW else (text, False)


def _staged_workspace_name(call: Mapping[str, Any], name: str) -> str:
    step_branches = re.findall(r"(?:^|/)branch/(\d+)(?=/|$)", str(call.get("step") or ""))
    if step_branches:
        return f"branch-{'-'.join(step_branches)}/{name}"
    branch = call.get("branch")
    if branch is not None and not isinstance(branch, bool):
        return f"branch-{int(branch)}/{name}"
    return name


def stage_candidate(call: Mapping[str, Any], source: Path, target: str,
                    text: str, name: str) -> str:
    """Copy the whole part into the workspace and write *text* into its target.

    The whole part, because that is what the evaluator runs.  Returns the
    workspace-relative name to hand to ``evaluate``.
    """
    workspace = Path(call["workspace"])
    name = _staged_workspace_name(call, name)
    staged = workspace / name
    staged.parent.mkdir(parents=True, exist_ok=True)
    if staged.exists():
        shutil.rmtree(staged) if staged.is_dir() else staged.unlink()
    if source.is_dir():
        shutil.copytree(source, staged)
        written = staged / target
        mode = written.stat().st_mode if written.exists() else None
        written.write_text(text, encoding="utf-8")
        if mode is not None:
            written.chmod(mode & 0o7777)
    else:
        staged.write_text(text, encoding="utf-8")
        if source.exists():
            staged.chmod(source.stat().st_mode & 0o7777)
    return name


def validate_relative_part_path(rel: Any, *, source_is_dir: bool = True) -> str:
    """Validate and normalize a relative path inside a mutable part."""
    if not isinstance(rel, str):
        raise PartEditRefused("part file path must be a string", recoverable=True)
    if not rel or not rel.strip() or rel != rel.strip():
        raise PartEditRefused("part file path cannot be empty or have leading/trailing whitespace",
                              recoverable=True)
    if any(ch in rel for ch in ("\x00", "\r", "\n", "\\")):
        raise PartEditRefused(f"part file path {rel!r} contains forbidden characters", recoverable=True)
    if rel.startswith("/") or ntpath.splitdrive(rel)[0] or re.match(r"^[A-Za-z]:", rel):
        raise PartEditRefused(f"part file path {rel!r} must stay relative inside the part",
                              recoverable=True)
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PartEditRefused(f"part file path {rel!r} contains invalid path components", recoverable=True)
    if not source_is_dir and len(parts) > 1:
        raise PartEditRefused(f"single-file part cannot address nested path {rel!r}", recoverable=True)
    return "/".join(parts)


def tree_digest(root: Path) -> str:
    """Deterministic SHA-256 digest of a staged file or directory tree."""
    if root.is_symlink() or (root.exists() and stat.S_ISLNK(root.lstat().st_mode)):
        raise PartEditRefused(f"cannot compute tree digest for symlink {root.name!r}", recoverable=True)
    if root.is_file():
        return hashlib.sha256(b"F\x00" + root.read_bytes()).hexdigest()
    if not root.is_dir():
        raise PartEditRefused(f"staged candidate {root.name!r} does not exist", recoverable=True)
    entries: list[tuple[str, Path]] = []
    for item in root.rglob("*"):
        if item.is_symlink() or stat.S_ISLNK(item.lstat().st_mode):
            raise PartEditRefused(f"staged tree contains forbidden symlink {item.name!r}", recoverable=True)
        if item.is_file():
            entries.append((item.relative_to(root).as_posix(), item))
    hasher = hashlib.sha256()
    for rel_path, item in sorted(entries, key=lambda pair: pair[0]):
        hasher.update(rel_path.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(item.read_bytes())
        hasher.update(b"\x00")
    return hasher.hexdigest()


def _verify_no_symlinks_along(staged: Path, rel: str, staged_res: Path) -> Path:
    cur = staged
    for comp in rel.split("/"):
        cur = cur / comp
        if cur.is_symlink():
            raise PartEditRefused(f"part path {rel!r} traverses a symlink", recoverable=True)
        try:
            st = cur.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        if stat.S_ISLNK(st.st_mode):
            raise PartEditRefused(f"part path {rel!r} traverses a symlink", recoverable=True)
    target = staged / rel
    target_res = target.resolve()
    if not target_res.is_relative_to(staged_res) or target_res == staged_res:
        raise PartEditRefused(f"part path {rel!r} escapes the staged part boundary", recoverable=True)
    return target


def validate_candidate_edits(
    source: Path | None,
    *,
    files: Mapping[str, str] | None = None,
    deletes: Sequence[str] | None = None,
    max_files: int | None = None,
    max_bytes: int | None = None,
    logical_name: str | None = None,
) -> tuple[dict[str, str], list[str], int, str]:
    """Validate candidate file edits and deletes before staging or spending quota."""
    if source is not None:
        if source.is_symlink() or (source.exists() and stat.S_ISLNK(source.lstat().st_mode)):
            raise PartEditRefused("part source cannot be a symlink", recoverable=True)
        if not source.exists():
            raise PartEditRefused(f"part source {source.name!r} does not exist", recoverable=True)
        source_is_dir = source.is_dir()
        raw_name = source.name
    else:
        source_is_dir = True
        raw_name = ""

    if files is None:
        norm_files: dict[str, str] = {}
    else:
        if not isinstance(files, Mapping):
            raise PartEditRefused("candidate_files must be a mapping of {relative_path: text}",
                                  recoverable=True)
        norm_files = {}
        for raw_key, body in files.items():
            rel = validate_relative_part_path(raw_key, source_is_dir=source_is_dir)
            if not isinstance(body, str):
                raise PartEditRefused(f"candidate file {rel!r} must hold string text", recoverable=True)
            norm_files[rel] = body

    if deletes is None:
        norm_deletes: list[str] = []
    else:
        if isinstance(deletes, (str, bytes)) or not isinstance(deletes, Sequence):
            raise PartEditRefused("candidate_deletes must be a list of relative paths", recoverable=True)
        seen_del: set[str] = set()
        norm_deletes = []
        for raw_del in deletes:
            rel = validate_relative_part_path(raw_del, source_is_dir=source_is_dir)
            if rel not in seen_del:
                seen_del.add(rel)
                norm_deletes.append(rel)

    overlap = sorted(set(norm_files) & set(norm_deletes))
    if overlap:
        raise PartEditRefused(
            f"overlap between candidate files and deletes: {', '.join(overlap)}", recoverable=True
        )

    parent_dirs: set[str] = set()
    for rel in norm_files:
        parts = rel.split("/")
        for idx in range(1, len(parts)):
            parent_dirs.add("/".join(parts[:idx]))
    for rel in sorted(norm_files):
        if rel in parent_dirs:
            raise PartEditRefused(
                f"path collision between file and directory at {rel!r}", recoverable=True
            )

    total_ops = len(norm_files) + len(norm_deletes)
    if max_files is not None and total_ops > max_files:
        raise PartEditRefused(
            f"candidate modifies {total_ops} files, exceeding max_output_files ({max_files})",
            recoverable=True,
        )
    total_bytes = sum(len(body.encode("utf-8")) for body in norm_files.values())
    if max_bytes is not None and total_bytes > max_bytes:
        raise PartEditRefused(
            f"candidate writes {total_bytes} UTF-8 bytes, exceeding max_output_bytes ({max_bytes})",
            recoverable=True,
        )

    expected_name = raw_name
    if not source_is_dir:
        expected_name = (
            validate_relative_part_path(logical_name, source_is_dir=False)
            if logical_name is not None
            else raw_name
        )
        if norm_deletes:
            raise PartEditRefused("cannot delete files from a single-file part", recoverable=True)
        bad_names = [k for k in norm_files if k != expected_name]
        if bad_names:
            raise PartEditRefused(
                f"this part is the single file {expected_name!r}, not {bad_names[0]!r}", recoverable=True
            )

    return norm_files, norm_deletes, total_bytes, expected_name


def stage_candidate_files(
    call: Mapping[str, Any],
    source: Path,
    *,
    files: Mapping[str, str] | None = None,
    deletes: Sequence[str] | None = None,
    name: str,
    max_files: int | None = None,
    max_bytes: int | None = None,
    logical_name: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Stage multi-file edits and deletes confined strictly inside a mutable part."""
    norm_files, norm_deletes, total_bytes, expected_name = validate_candidate_edits(
        source,
        files=files,
        deletes=deletes,
        max_files=max_files,
        max_bytes=max_bytes,
        logical_name=logical_name,
    )
    source_is_dir = source.is_dir()

    workspace = Path(call["workspace"])
    ws_res = workspace.resolve()
    staged_name = _staged_workspace_name(call, name)
    staged = workspace / staged_name
    staged.parent.mkdir(parents=True, exist_ok=True)
    if not staged.parent.resolve().is_relative_to(ws_res):
        raise PartEditRefused("staged candidate path escapes workspace", recoverable=True)
    if staged.exists() or staged.is_symlink():
        shutil.rmtree(staged) if staged.is_dir() and not staged.is_symlink() else staged.unlink()

    try:
        if source.is_symlink():
            raise PartEditRefused("part source root cannot be a symlink", recoverable=True)
        if source_is_dir:
            source_res = source.resolve()
            for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
                base_dir = Path(dirpath)
                for entry_name in (*dirnames, *filenames):
                    entry_path = base_dir / entry_name
                    if entry_path.is_symlink():
                        raise PartEditRefused(
                            f"mutable part contains forbidden symlink {entry_path.relative_to(source).as_posix()!r}",
                            recoverable=True,
                        )
            for rel in (*norm_deletes, *norm_files):
                _verify_no_symlinks_along(source, rel, source_res)
            shutil.copytree(source, staged, symlinks=False)
            staged_res = staged.resolve()
            for rel in sorted(norm_deletes):
                target = _verify_no_symlinks_along(staged, rel, staged_res)
                if not target.exists():
                    raise PartEditRefused(f"cannot delete non-existent path {rel!r}", recoverable=True)
                if target.is_dir():
                    raise PartEditRefused(
                        f"cannot delete directory {rel!r}; list individual files instead",
                        recoverable=True,
                    )
                target.unlink()
            for rel, body in sorted(norm_files.items()):
                target = _verify_no_symlinks_along(staged, rel, staged_res)
                if target.exists() and target.is_dir():
                    raise PartEditRefused(f"cannot overwrite directory {rel!r} with a file", recoverable=True)
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                except (FileExistsError, NotADirectoryError):
                    raise PartEditRefused(
                        f"cannot create parent directory for {rel!r}: collides with an existing file",
                        recoverable=True,
                    ) from None
                _verify_no_symlinks_along(staged, rel, staged_res)
                mode = target.stat().st_mode if target.exists() else None
                target.write_text(body, encoding="utf-8")
                if mode is not None:
                    target.chmod(mode & 0o7777)
            remaining = [p for p in staged.rglob("*") if not p.is_symlink() and p.is_file()]
            if not remaining:
                raise PartEditRefused("cannot delete all files in the part", recoverable=True)
        else:
            if expected_name in norm_files:
                staged.write_text(norm_files[expected_name], encoding="utf-8")
            else:
                shutil.copyfile(source, staged)
            if source.exists():
                staged.chmod(source.stat().st_mode & 0o7777)
        mark = tree_digest(staged)
    except Exception:
        if staged.exists() or staged.is_symlink():
            shutil.rmtree(staged, ignore_errors=True) if staged.is_dir() and not staged.is_symlink() else staged.unlink(missing_ok=True)
        raise

    return staged, {
        "path": staged_name,
        "digest": mark,
        "staged_files": sorted(norm_files),
        "deleted_files": sorted(norm_deletes),
        "files_written": len(norm_files),
        "bytes_written": total_bytes,
    }


__all__ = ["PartEditRefused", "STAGED_DIGESTS", "TEXT_WINDOW", "already_staged",
           "commit_staged_version", "declaration_of", "digest", "full_target_text",
           "last_reply", "mutable_part", "part_path", "read_target", "remember_staged",
           "require_text", "stage_candidate", "stage_candidate_files", "state_lock",
           "strip_markdown_code_fence",
           "target_inside", "tree_digest", "validate_candidate_edits", "validate_relative_part_path"]
