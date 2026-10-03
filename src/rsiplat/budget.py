"""Budget accounting ([20]) and the run ledger ([21]).

Rules encoded here:

* Only ``held_s`` of a lease is charged (READY -> terminal). Queue and
  provisioning time are recorded but not charged.
* Infra failures (backend errors, preemption) are recorded with
  ``charged=False``; the agent is not penalised for them.
* Rejected requests are ledgered so that "agent asked for HEVAL" is a
  visible audit fact even though nothing ran.
* The agent sees ``BudgetView`` (``remaining()`` only); the host owns
  ``Budget``.
"""

from __future__ import annotations

import enum
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from rsiplat.compute.lease import LeaseReceipt
from rsiplat.spec import BudgetSpec


class LedgerKind(str, enum.Enum):
    LEASE = "lease"
    LLM = "llm"
    PROVIDER_ERROR = "provider_error"
    REJECTED = "rejected"
    INFRA_FAILURE = "infra_failure"
    SESSION_CMD = "session_cmd"
    SUBMIT = "submit"
    VERIFY = "verify"
    ROLLBACK = "rollback"
    NOTE = "note"


@dataclass(frozen=True)
class LedgerEntry:
    ts: float
    kind: LedgerKind
    ref: str = ""
    wall_s: float = 0.0
    gpu_s: float = 0.0
    tokens: int = 0
    charged: bool = True
    note: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        d["kind"] = self.kind.value
        return json.dumps(d, ensure_ascii=False, sort_keys=True)


class Ledger:
    """Append-only, thread-safe. Optionally mirrored to a JSONL file."""

    def __init__(self, path: str | Path | None = None, *, load_existing: bool = False):
        self._entries: list[LedgerEntry] = []
        self._lock = threading.Lock()
        self._path = Path(path) if path else None
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if load_existing and self._path.is_file():
                self._load_existing()

    def _load_existing(self) -> None:
        """Restore valid entries from an earlier controller process."""
        assert self._path is not None
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                raw = json.loads(line)
                kind = LedgerKind(str(raw["kind"]))
                entry = LedgerEntry(
                    ts=float(raw["ts"]),
                    kind=kind,
                    ref=str(raw.get("ref", "")),
                    wall_s=float(raw.get("wall_s", 0.0)),
                    gpu_s=float(raw.get("gpu_s", 0.0)),
                    tokens=int(raw.get("tokens", 0)),
                    charged=bool(raw.get("charged", True)),
                    note=str(raw.get("note", "")),
                    data=dict(raw.get("data") or {}),
                )
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                continue
            self._entries.append(entry)

    def append(self, entry: LedgerEntry) -> None:
        with self._lock:
            self._entries.append(entry)
            if self._path:
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(entry.to_json() + "\n")

    def record(self, kind: LedgerKind, ref: str = "", **kw: Any) -> LedgerEntry:
        e = LedgerEntry(ts=time.time(), kind=kind, ref=ref, **kw)
        self.append(e)
        return e

    def __iter__(self) -> Iterator[LedgerEntry]:
        with self._lock:
            return iter(list(self._entries))

    def __len__(self) -> int:
        return len(self._entries)

    def of_kind(self, kind: LedgerKind) -> list[LedgerEntry]:
        return [e for e in self if e.kind == kind]


@dataclass(frozen=True)
class Remaining:
    wall_s: float
    gpu_s: float
    llm_tokens: int
    leases: int

    @property
    def exhausted(self) -> bool:
        return self.wall_s <= 0 or self.gpu_s < 0 or self.llm_tokens < 0 or self.leases <= 0


class Budget:
    def __init__(
        self,
        spec: BudgetSpec,
        ledger: Ledger,
        clock=time.monotonic,
        *,
        wall_clock=time.time,
        started_at_wall: float | None = None,
        record_start: bool = True,
    ):
        self.spec = spec
        self.ledger = ledger
        self._clock = clock
        self._wall_clock = wall_clock
        self._start = clock()
        self._resumed = started_at_wall is not None
        self._started_at_wall = started_at_wall
        self._gpu_s = 0.0
        self._tokens = 0
        self._leases = 0
        self._lock = threading.Lock()
        if self._started_at_wall is None:
            self._started_at_wall = float(wall_clock())
        if record_start:
            self.ledger.record(
                LedgerKind.NOTE,
                ref="budget.start",
                charged=False,
                data={"started_at_wall": self._started_at_wall},
            )

    @classmethod
    def resume(
        cls,
        spec: BudgetSpec,
        ledger: Ledger,
        clock=time.monotonic,
        *,
        wall_clock=time.time,
    ) -> "Budget":
        """Restore cumulative accounting from a persisted ledger."""
        starts = [
            float(e.data["started_at_wall"])
            for e in ledger
            if e.kind == LedgerKind.NOTE
            and e.ref == "budget.start"
            and isinstance(e.data, dict)
            and e.data.get("started_at_wall") is not None
        ]
        if not starts:
            starts = [e.ts for e in ledger]
        budget = cls(
            spec,
            ledger,
            clock,
            wall_clock=wall_clock,
            started_at_wall=min(starts) if starts else float(wall_clock()),
            record_start=False,
        )
        with budget._lock:
            for entry in ledger:
                if entry.kind in {LedgerKind.LEASE, LedgerKind.INFRA_FAILURE}:
                    budget._leases += 1
                    if entry.charged:
                        budget._gpu_s += float(entry.gpu_s)
                elif entry.kind == LedgerKind.LLM:
                    budget._tokens += int(entry.tokens)
        return budget

    # ---- charging (host side) ----------------------------------------------
    def charge_lease(self, r: LeaseReceipt) -> None:
        gpu_s = r.held_s * r.gpu_count
        charged = not r.infra_failure
        with self._lock:
            self._leases += 1
            if charged:
                self._gpu_s += gpu_s
        self.ledger.record(
            LedgerKind.INFRA_FAILURE if r.infra_failure else LedgerKind.LEASE,
            ref=str(r.lease), wall_s=r.held_s, gpu_s=gpu_s, charged=charged,
            note=f"role={r.role.value} state={r.final_state.value}",
            data={"queued_s": r.queued_s, "provisioning_s": r.provisioning_s,
                  "usage": asdict(r.usage)},
        )

    def charge_tokens(self, n: int, ref: str = "") -> None:
        with self._lock:
            self._tokens += n
        self.ledger.record(LedgerKind.LLM, ref=ref, tokens=n)

    def note_rejected(self, ref: str, reason: str, code: str) -> None:
        self.ledger.record(LedgerKind.REJECTED, ref=ref, charged=False, note=reason, data={"code": code})

    # ---- querying -----------------------------------------------------------
    def elapsed_s(self) -> float:
        if self._resumed and self._started_at_wall is not None:
            return max(0.0, float(self._wall_clock()) - self._started_at_wall)
        return self._clock() - self._start

    def remaining(self) -> Remaining:
        with self._lock:
            return Remaining(
                wall_s=self.spec.wall_s - self.elapsed_s(),
                gpu_s=self.spec.gpu_s - self._gpu_s,
                llm_tokens=self.spec.llm_tokens - self._tokens,
                leases=self.spec.lease_count - self._leases,
            )

    def view(self) -> "BudgetView":
        return BudgetView(self)


class BudgetView:
    """Agent-visible. Read-only."""

    def __init__(self, budget: Budget):
        self._b = budget

    def remaining(self) -> Remaining:
        return self._b.remaining()
