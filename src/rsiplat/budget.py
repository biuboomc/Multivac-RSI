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
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from rsiplat.compute.lease import LeaseReceipt
from rsiplat.spec import BudgetSpec


class LedgerIntegrityError(RuntimeError):
    """Accounting cannot safely continue from damaged or conflicting evidence."""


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

    def __post_init__(self):
        if not isinstance(self.kind, LedgerKind):
            raise ValueError('invalid ledger kind')
        if any(type(value) not in (int,float) or not math.isfinite(value) or value<0
               for value in (self.ts,self.wall_s,self.gpu_s)):
            raise ValueError('ledger time and GPU usage must be finite and nonnegative')
        if type(self.tokens) is not int or self.tokens<0 or type(self.charged) is not bool:
            raise ValueError('invalid ledger token usage or charged flag')
        if not isinstance(self.ref,str) or not isinstance(self.note,str) or not isinstance(self.data,dict):
            raise ValueError('invalid ledger metadata')
        if 'charge_id' in self.data and (not isinstance(self.data['charge_id'],str)
                or not self.data['charge_id'] or len(self.data['charge_id'])>200):
            raise ValueError('charge_id must be a bounded nonempty string')
        if self.kind==LedgerKind.NOTE and self.ref=='budget.start':
            started=self.data.get('started_at_wall')
            if type(started) not in (int,float) or not math.isfinite(started) or started<0:
                raise ValueError('budget.start requires a finite wall-clock timestamp')

    def to_json(self) -> str:
        d = asdict(self)
        d["kind"] = self.kind.value
        return json.dumps(d, ensure_ascii=False, sort_keys=True, allow_nan=False)


class Ledger:
    """Append-only, thread-safe. Optionally mirrored to a JSONL file."""

    def __init__(self, path: str | Path | None = None, *, load_existing: bool = False):
        self._entries: list[LedgerEntry] = []
        self._lock = threading.Lock()
        self._path = Path(path) if path else None
        self._write_failed = False
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if load_existing and self._path.is_file():
                self._load_existing()

    def _load_existing(self) -> None:
        """Restore every committed entry; never silently discard spent usage."""
        assert self._path is not None
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except (OSError,UnicodeError) as error:
            raise LedgerIntegrityError('cannot read persisted budget ledger') from error
        def pairs(items):
            result={}
            for key,value in items:
                if key in result:raise ValueError('duplicate ledger JSON key')
                result[key]=value
            return result
        for number,line in enumerate(lines,1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line,object_pairs_hook=pairs)
                kind = LedgerKind(str(raw["kind"]))
                entry = LedgerEntry(
                    ts=raw["ts"],
                    kind=kind,
                    ref=raw.get("ref", ""),
                    wall_s=raw.get("wall_s", 0.0),
                    gpu_s=raw.get("gpu_s", 0.0),
                    tokens=raw.get("tokens", 0),
                    charged=raw.get("charged", True),
                    note=raw.get("note", ""),
                    data=raw.get("data", {}),
                )
                entry.to_json()  # Also reject nonfinite nested metadata.
            except (TypeError, ValueError, KeyError) as error:
                raise LedgerIntegrityError(f'invalid persisted budget entry at line {number}') from error
            self._entries.append(entry)

    def append(self, entry: LedgerEntry) -> None:
        with self._lock:
            if self._write_failed:
                raise LedgerIntegrityError('ledger write outcome is uncertain; recovery required')
            serialized=entry.to_json()
            if self._path:
                try:
                    with self._path.open("a", encoding="utf-8") as f:
                        f.write(serialized + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                except OSError:
                    self._write_failed=True
                    raise
            self._entries.append(entry)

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
        self._charges = {}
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
                if budget._is_infra_diagnostic(entry):
                    continue
                if budget._already_charged(entry):
                    continue
                if entry.kind in {LedgerKind.LEASE, LedgerKind.INFRA_FAILURE}:
                    budget._leases += 1
                    if entry.charged:
                        budget._gpu_s += float(entry.gpu_s)
                elif entry.kind == LedgerKind.LLM:
                    if entry.charged:
                        budget._tokens += entry.tokens
                budget._remember_charge(entry)
        return budget

    @staticmethod
    def _is_infra_diagnostic(entry: LedgerEntry) -> bool:
        """Legacy gateways append a zero-cost diagnostic after the receipt.

        Only the exact uncharged, metadata-free shape is diagnostic; a receipt
        with usage metadata or any cost must retain normal identity checking.
        """
        return (
            entry.kind == LedgerKind.INFRA_FAILURE
            and not entry.charged
            and not entry.data
            and entry.wall_s == 0
            and entry.gpu_s == 0
            and entry.tokens == 0
        )

    @staticmethod
    def _charge_key(entry):
        if Budget._is_infra_diagnostic(entry):
            return None
        if entry.kind in {LedgerKind.LEASE,LedgerKind.INFRA_FAILURE} and entry.ref:
            return ('lease',entry.ref)
        if entry.kind==LedgerKind.LLM and entry.data.get('charge_id'):
            return ('llm',entry.data['charge_id'])
        return None

    def _already_charged(self,entry):
        key=self._charge_key(entry)
        old=self._charges.get(key) if key else None
        if old is None:
            return False
        current=asdict(entry);current.pop('ts')
        if old!=current:
            raise LedgerIntegrityError('charge identity conflicts with persisted receipt')
        return True

    def _remember_charge(self,entry):
        key=self._charge_key(entry)
        if key:
            receipt=asdict(entry);receipt.pop('ts')
            self._charges[key]=receipt

    # ---- charging (host side) ----------------------------------------------
    def charge_lease(self, r: LeaseReceipt) -> None:
        gpu_s = r.held_s * r.gpu_count
        charged = not r.infra_failure
        entry=LedgerEntry(
            ts=time.time(),kind=LedgerKind.INFRA_FAILURE if r.infra_failure else LedgerKind.LEASE,
            ref=str(r.lease), wall_s=r.held_s, gpu_s=gpu_s, charged=charged,
            note=f"role={r.role.value} state={r.final_state.value}",
            data={"queued_s": r.queued_s, "provisioning_s": r.provisioning_s,
                  "usage": asdict(r.usage)},
        )
        with self._lock:
            if self._already_charged(entry):return
            self.ledger.append(entry)
            self._leases += 1
            if charged:self._gpu_s += gpu_s
            self._remember_charge(entry)

    def charge_tokens(self, n: int, ref: str = "", *, charge_id: str | None = None) -> None:
        """A stable logical charge_id deduplicates a replayed receipt, not ref."""
        entry=LedgerEntry(ts=time.time(),kind=LedgerKind.LLM,ref=ref,tokens=n,
            data={} if charge_id is None else {'charge_id':charge_id})
        with self._lock:
            if self._already_charged(entry):return
            self.ledger.append(entry)
            self._tokens += n
            self._remember_charge(entry)

    def note_rejected(self, ref: str, reason: str, code: str) -> None:
        self.ledger.record(LedgerKind.REJECTED, ref=ref, charged=False, note=reason, data={"code": code})

    # ---- querying -----------------------------------------------------------
    @property
    def started_at_wall(self) -> float:
        """Persisted run origin; worker restarts must not choose a new origin."""
        return float(self._started_at_wall)

    @property
    def deadline_at_wall(self) -> float:
        return self.started_at_wall+self.spec.wall_s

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
