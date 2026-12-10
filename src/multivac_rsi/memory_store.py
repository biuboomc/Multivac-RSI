"""Minimal host-managed persistent MemoryStore (#9, Pure-Core, stdlib sqlite3 only).

Design boundaries:
- Physically isolated from workspace/ and scratch/ (lives under <run_dir>/memory/store.db),
  survives worker rebuilds, and is never rolled back when candidate code rolls back.
- Three scopes aligned with concurrent branch_path: ('run', run_id), ('layer', layer_id),
  ('branch', branch_path). Supports Copy-on-Write branch fork inheritance.
- Atomic CRUD + optimistic version lock + first-class supersede + evidence-checked promote +
  bounded read byte cap + audit log.
- Zero embeddings, zero vector/graph DBs, zero hardcoded summarization prompts in Pure-Core.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

VALID_SCOPES = frozenset({"run", "layer", "branch"})
DEFAULT_MAX_READ_BYTES = 16384
MAX_HARD_READ_BYTES = 65536
DEFAULT_CORE_BLOCK_BYTES = 4096


class MemoryError(ValueError):
    def __init__(self, message: str, code: str = "invalid"):
        super().__init__(message)
        self.code = code


def _validate_scope(scope_type: str, scope_id: str) -> tuple[str, str]:
    st = str(scope_type or "").strip().lower()
    if st not in VALID_SCOPES:
        raise MemoryError(f"scope_type must be one of {sorted(VALID_SCOPES)}, got {scope_type!r}", "invalid")
    sid = str(scope_id if scope_id is not None else "").strip()
    if st != "branch" and not sid:
        raise MemoryError(f"scope_id is required for scope_type={st!r}", "invalid")
    if len(sid) > 256 or ".." in sid or "\0" in sid:
        raise MemoryError("invalid scope_id", "invalid")
    return st, sid


def _normalize_refs(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        items: Sequence[Any] = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        raise MemoryError("evidence_refs must be a list of strings", "invalid")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _clamp_bytes(raw: Any, default: int = DEFAULT_MAX_READ_BYTES) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 64:
        raise MemoryError("max_bytes must be an integer >= 64", "invalid")
    return min(raw, MAX_HARD_READ_BYTES)


def _truncate_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    cut = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return cut, True


class MemoryStore:
    """Thread-safe SQLite persistent memory store hosted outside workspace/ and scratch/."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        evidence_checker: Callable[[str], bool] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._evidence_checker = evidence_checker
        self._lock = threading.RLock()
        self._init_db()

    def set_evidence_checker(self, checker: Callable[[str], bool] | None) -> None:
        self._evidence_checker = checker

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        # Use DELETE journal mode (not WAL) so store.db works reliably on
        # GPFS/NFS/network filesystems where WAL shared-memory locks fail with disk I/O error.
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_entries (
                    id TEXT PRIMARY KEY,
                    scope_type TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'note',
                    title TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    version INTEGER NOT NULL DEFAULT 1,
                    evidence_refs TEXT NOT NULL DEFAULT '[]',
                    superseded_by TEXT,
                    superseded_reason TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    invalid_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_mem_scope_status
                    ON memory_entries(scope_type, scope_id, status, pinned, updated_at);
                CREATE TABLE IF NOT EXISTS memory_audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    actor TEXT NOT NULL,
                    op TEXT NOT NULL,
                    entry_id TEXT NOT NULL,
                    scope_type TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '{}'
                );
                """
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row, *, include_content: bool = True, max_bytes: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": row["id"],
            "scope_type": row["scope_type"],
            "scope_id": row["scope_id"],
            "kind": row["kind"],
            "title": row["title"],
            "pinned": bool(row["pinned"]),
            "status": row["status"],
            "version": int(row["version"]),
            "evidence_refs": json.loads(row["evidence_refs"] or "[]"),
            "superseded_by": row["superseded_by"],
            "superseded_reason": row["superseded_reason"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "invalid_at": row["invalid_at"],
        }
        if include_content:
            content = str(row["content"] or "")
            if max_bytes is not None:
                content, truncated = _truncate_utf8(content, max_bytes)
                out["truncated"] = truncated
            out["content"] = content
        return out

    def _audit(self, conn: sqlite3.Connection, *, actor: str, op: str, entry_id: str,
               scope_type: str, scope_id: str, detail: Mapping[str, Any] | None = None) -> None:
        conn.execute(
            "INSERT INTO memory_audit(ts, actor, op, entry_id, scope_type, scope_id, detail) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (time.time(), str(actor or "agent"), op, entry_id, scope_type, scope_id,
             json.dumps(dict(detail or {}), ensure_ascii=False)),
        )

    def upsert(
        self,
        *,
        scope_type: str,
        scope_id: str,
        content: str,
        entry_id: str | None = None,
        kind: str = "note",
        title: str = "",
        pinned: bool = False,
        evidence_refs: Sequence[str] | str | None = None,
        expected_version: int | None = None,
        actor: str = "agent",
    ) -> dict[str, Any]:
        st, sid = _validate_scope(scope_type, scope_id)
        if not isinstance(content, str) or not content.strip():
            raise MemoryError("memory content must be a non-empty string", "invalid")
        refs = _normalize_refs(evidence_refs)
        eid = (str(entry_id).strip() if entry_id else f"mem-{uuid.uuid4().hex[:10]}")
        now = time.time()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM memory_entries WHERE id = ?", (eid,)).fetchone()
            if existing is None:
                if expected_version is not None and expected_version != 0:
                    raise MemoryError(f"version conflict: entry {eid!r} does not exist (expected_version={expected_version})", "conflict")
                conn.execute(
                    """
                    INSERT INTO memory_entries
                    (id, scope_type, scope_id, kind, title, content, pinned, status, version, evidence_refs, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?)
                    """,
                    (eid, st, sid, str(kind or "note").strip(), str(title or "").strip()[:200],
                     content, 1 if pinned else 0, json.dumps(list(refs)), now, now),
                )
                self._audit(conn, actor=actor, op="create", entry_id=eid, scope_type=st, scope_id=sid,
                            detail={"kind": kind, "evidence_refs": list(refs), "version": 1})
            else:
                if existing["scope_type"] != st or existing["scope_id"] != sid:
                    raise MemoryError(
                        f"entry {eid!r} belongs to scope ({existing['scope_type']}, {existing['scope_id']!r}); "
                        "use mem.promote to copy across scopes",
                        "policy",
                    )
                cur_ver = int(existing["version"])
                if expected_version is not None and int(expected_version) != cur_ver:
                    raise MemoryError(
                        f"version conflict on {eid!r}: expected {expected_version}, actual {cur_ver}",
                        "conflict",
                    )
                new_ver = cur_ver + 1
                conn.execute(
                    """
                    UPDATE memory_entries
                    SET kind = ?, title = ?, content = ?, pinned = ?, version = ?, evidence_refs = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (str(kind or existing["kind"]).strip(),
                     str(title if title != "" else existing["title"]).strip()[:200],
                     content, 1 if pinned else 0, new_ver, json.dumps(list(refs)), now, eid),
                )
                self._audit(conn, actor=actor, op="update", entry_id=eid, scope_type=st, scope_id=sid,
                            detail={"kind": kind, "evidence_refs": list(refs), "version": new_ver})
            row = conn.execute("SELECT * FROM memory_entries WHERE id = ?", (eid,)).fetchone()
            return self._row_to_dict(row)

    def read(self, entry_id: str, *, max_bytes: int | None = None) -> dict[str, Any]:
        eid = str(entry_id or "").strip()
        if not eid:
            raise MemoryError("entry_id is required", "invalid")
        cap = _clamp_bytes(max_bytes)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM memory_entries WHERE id = ?", (eid,)).fetchone()
            if row is None:
                raise MemoryError(f"memory entry not found: {eid!r}", "not_found")
            return self._row_to_dict(row, include_content=True, max_bytes=cap)

    def list(
        self,
        *,
        scope_type: str | None = None,
        scope_id: str | None = None,
        kind: str | None = None,
        include_superseded: bool = False,
        pinned_only: bool = False,
        limit: int = 50,
        max_bytes: int | None = None,
    ) -> dict[str, Any]:
        cap = _clamp_bytes(max_bytes)
        clauses: list[str] = []
        params: list[Any] = []
        if scope_type is not None:
            st, sid = _validate_scope(scope_type, scope_id or "")
            clauses.append("scope_type = ? AND scope_id = ?")
            params.extend([st, sid])
        if kind:
            clauses.append("kind = ?")
            params.append(str(kind).strip())
        if not include_superseded:
            clauses.append("status = 'active'")
        if pinned_only:
            clauses.append("pinned = 1")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = max(1, min(int(limit or 50), 200))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM memory_entries {where} ORDER BY pinned DESC, updated_at DESC LIMIT ?",
                (*params, lim),
            ).fetchall()
        entries: list[dict[str, Any]] = []
        used = 0
        truncated = False
        for row in rows:
            item = self._row_to_dict(row, include_content=False)
            preview, _ = _truncate_utf8(str(row["content"] or ""), 240)
            item["preview"] = preview
            size = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
            if entries and used + size > cap:
                truncated = True
                break
            entries.append(item)
            used += size
        return {"entries": entries, "count": len(entries), "truncated": truncated, "max_bytes": cap}

    def supersede(
        self,
        old_id: str,
        *,
        new_id: str | None = None,
        reason: str = "",
        actor: str = "agent",
    ) -> dict[str, Any]:
        oid = str(old_id or "").strip()
        if not oid:
            raise MemoryError("old_id is required", "invalid")
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM memory_entries WHERE id = ?", (oid,)).fetchone()
            if row is None:
                raise MemoryError(f"memory entry not found: {oid!r}", "not_found")
            nid = str(new_id).strip() if new_id else None
            if nid:
                target = conn.execute("SELECT id FROM memory_entries WHERE id = ?", (nid,)).fetchone()
                if target is None:
                    raise MemoryError(f"replacement entry not found: {nid!r}", "not_found")
            conn.execute(
                """
                UPDATE memory_entries
                SET status = 'superseded', superseded_by = ?, superseded_reason = ?, invalid_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (nid, str(reason or "").strip()[:500], now, now, oid),
            )
            self._audit(conn, actor=actor, op="supersede", entry_id=oid,
                        scope_type=row["scope_type"], scope_id=row["scope_id"],
                        detail={"new_id": nid, "reason": str(reason or "").strip()[:200]})
            updated = conn.execute("SELECT * FROM memory_entries WHERE id = ?", (oid,)).fetchone()
            return self._row_to_dict(updated, include_content=False)

    def promote(
        self,
        entry_id: str,
        *,
        to_scope_type: str,
        to_scope_id: str,
        evidence_refs: Sequence[str] | str | None = None,
        actor: str = "agent",
    ) -> dict[str, Any]:
        """Promote an entry into a broader scope, enforcing verified evidence_refs against Candidate Archive."""
        st, sid = _validate_scope(to_scope_type, to_scope_id)
        eid = str(entry_id or "").strip()
        if not eid:
            raise MemoryError("entry_id is required", "invalid")
        with self._lock, self._connect() as conn:
            src = conn.execute("SELECT * FROM memory_entries WHERE id = ?", (eid,)).fetchone()
            if src is None:
                raise MemoryError(f"memory entry not found: {eid!r}", "not_found")
            merged_refs = _normalize_refs(
                list(json.loads(src["evidence_refs"] or "[]")) + list(_normalize_refs(evidence_refs))
            )
            if not merged_refs:
                raise MemoryError(
                    "promoting a memory entry to a shared scope requires at least one evidence_ref (attempt_id)",
                    "policy",
                )
            if self._evidence_checker is not None:
                missing = [ref for ref in merged_refs if not self._evidence_checker(ref)]
                if missing:
                    raise MemoryError(
                        "evidence_ref(s) not found in Candidate Archive: " + ", ".join(missing),
                        "policy",
                    )
            promoted_id = f"mem-{uuid.uuid4().hex[:10]}"
            now = time.time()
            conn.execute(
                """
                INSERT INTO memory_entries
                (id, scope_type, scope_id, kind, title, content, pinned, status, version, evidence_refs, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?)
                """,
                (promoted_id, st, sid, src["kind"], src["title"], src["content"], src["pinned"],
                 json.dumps(list(merged_refs)), now, now),
            )
            self._audit(conn, actor=actor, op="promote", entry_id=promoted_id,
                        scope_type=st, scope_id=sid,
                        detail={"source_id": eid, "evidence_refs": list(merged_refs)})
            row = conn.execute("SELECT * FROM memory_entries WHERE id = ?", (promoted_id,)).fetchone()
            return self._row_to_dict(row)

    def fork_branch(self, src_branch: str, dst_branch: str, *, actor: str = "platform") -> int:
        """Copy active branch-local memory entries from src_branch to dst_branch on concurrent branch fork."""
        _, src = _validate_scope("branch", src_branch)
        _, dst = _validate_scope("branch", dst_branch)
        now = time.time()
        copied = 0
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_entries WHERE scope_type = 'branch' AND scope_id = ? AND status = 'active'",
                (src,),
            ).fetchall()
            for row in rows:
                new_id = f"mem-{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO memory_entries
                    (id, scope_type, scope_id, kind, title, content, pinned, status, version, evidence_refs, created_at, updated_at)
                    VALUES (?, 'branch', ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?)
                    """,
                    (new_id, dst, row["kind"], row["title"], row["content"], row["pinned"],
                     row["evidence_refs"], now, now),
                )
                copied += 1
            if copied:
                self._audit(conn, actor=actor, op="fork_branch", entry_id=dst,
                            scope_type="branch", scope_id=dst, detail={"from": src, "copied": copied})
        return copied

    def render_core_block(
        self,
        *,
        scopes: Sequence[tuple[str, str]],
        max_bytes: int = DEFAULT_CORE_BLOCK_BYTES,
    ) -> str:
        """Render a compact, byte-capped core memory index for deterministic re-injection across restarts/compaction."""
        cap = _clamp_bytes(max_bytes, default=DEFAULT_CORE_BLOCK_BYTES)
        lines: list[str] = ["[persistent memory index]"]
        used = len(lines[0].encode("utf-8"))
        added = 0
        with self._lock, self._connect() as conn:
            for raw_st, raw_sid in scopes:
                st, sid = _validate_scope(raw_st, raw_sid)
                rows = conn.execute(
                    """
                    SELECT id, kind, title, content, pinned, version, evidence_refs
                    FROM memory_entries
                    WHERE scope_type = ? AND scope_id = ? AND status = 'active'
                    ORDER BY pinned DESC, updated_at DESC
                    LIMIT 30
                    """,
                    (st, sid),
                ).fetchall()
                for row in rows:
                    label = row["title"] or str(row["content"]).splitlines()[0][:80]
                    refs = json.loads(row["evidence_refs"] or "[]")
                    ref_tag = f" refs={','.join(refs[:3])}" if refs else ""
                    pin_tag = "*" if row["pinned"] else "-"
                    line = f"{pin_tag} [{st}:{sid or 'main'}] {row['id']} (v{row['version']} {row['kind']}{ref_tag}): {label}"
                    b = len(line.encode("utf-8")) + 1
                    if used + b > cap:
                        return "\n".join(lines)
                    lines.append(line)
                    used += b
                    added += 1
        return "\n".join(lines) if added else ""

    def audit_log(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, ts, actor, op, entry_id, scope_type, scope_id, detail FROM memory_audit ORDER BY seq DESC LIMIT ?",
                (max(1, min(int(limit or 100), 1000)),),
            ).fetchall()
        return [
            {
                "seq": int(r["seq"]),
                "ts": r["ts"],
                "actor": r["actor"],
                "op": r["op"],
                "entry_id": r["entry_id"],
                "scope_type": r["scope_type"],
                "scope_id": r["scope_id"],
                "detail": json.loads(r["detail"] or "{}"),
            }
            for r in rows
        ]


class MemoryAction:
    """Thin AgentGate adapter for mem.* operations."""

    from multivac_rsi import gate_ops as _gate_ops
    OPERATIONS = _gate_ops.MEM

    def __init__(
        self,
        store: MemoryStore,
        *,
        run_id: str = "run",
        default_branch: str = "",
        default_layer: str = "L0",
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.default_branch = default_branch
        self.default_layer = default_layer

    def _resolve_scope(self, payload: Mapping[str, Any]) -> tuple[str, str]:
        st = str(payload.get("scope_type") or "branch").strip().lower()
        if "scope_id" in payload and payload.get("scope_id") is not None:
            sid = str(payload.get("scope_id"))
        elif st == "run":
            sid = self.run_id
        elif st == "layer":
            sid = self.default_layer
        else:
            sid = self.default_branch
        return _validate_scope(st, sid)

    def call(self, op: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if op == "list":
            st = payload.get("scope_type")
            sid = payload.get("scope_id")
            if st is not None:
                st, sid = self._resolve_scope(payload)
            return self.store.list(
                scope_type=st,
                scope_id=sid,
                kind=payload.get("kind"),
                include_superseded=bool(payload.get("include_superseded", False)),
                pinned_only=bool(payload.get("pinned_only", False)),
                limit=int(payload.get("limit") or 50),
                max_bytes=payload.get("max_bytes"),
            )
        if op == "read":
            return self.store.read(str(payload.get("id") or ""), max_bytes=payload.get("max_bytes"))
        if op == "upsert":
            st, sid = self._resolve_scope(payload)
            return self.store.upsert(
                scope_type=st,
                scope_id=sid,
                entry_id=payload.get("id"),
                content=str(payload.get("content") or ""),
                kind=str(payload.get("kind") or "note"),
                title=str(payload.get("title") or ""),
                pinned=bool(payload.get("pinned", False)),
                evidence_refs=payload.get("evidence_refs"),
                expected_version=payload.get("expected_version"),
                actor=str(payload.get("actor") or "agent"),
            )
        if op == "supersede":
            return self.store.supersede(
                str(payload.get("id") or payload.get("old_id") or ""),
                new_id=payload.get("new_id"),
                reason=str(payload.get("reason") or ""),
                actor=str(payload.get("actor") or "agent"),
            )
        if op == "promote":
            to_st = str(payload.get("to_scope_type") or "run").strip().lower()
            to_sid = payload.get("to_scope_id")
            if to_sid is None:
                to_sid = self.run_id if to_st == "run" else (self.default_layer if to_st == "layer" else self.default_branch)
            return self.store.promote(
                str(payload.get("id") or ""),
                to_scope_type=to_st,
                to_scope_id=str(to_sid),
                evidence_refs=payload.get("evidence_refs"),
                actor=str(payload.get("actor") or "agent"),
            )
        if op == "core":
            scopes = [
                ("run", self.run_id),
                ("layer", self.default_layer),
                ("branch", str(payload.get("branch_path") if payload.get("branch_path") is not None else self.default_branch)),
            ]
            block = self.store.render_core_block(
                scopes=scopes,
                max_bytes=int(payload.get("max_bytes") or DEFAULT_CORE_BLOCK_BYTES),
            )
            return {"core_block": block}
        raise MemoryError(f"unknown memory op: {op!r}", "invalid")


__all__ = [
    "DEFAULT_CORE_BLOCK_BYTES",
    "DEFAULT_MAX_READ_BYTES",
    "MemoryAction",
    "MemoryError",
    "MemoryStore",
    "VALID_SCOPES",
]
