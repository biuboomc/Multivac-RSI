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

import contextlib
import enum
import hashlib
import json
import math
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping

from multivac_rsi.compute.lease import LeaseReceipt
from multivac_rsi.spec import BudgetSpec


class LedgerIntegrityError(RuntimeError):
    """Accounting cannot safely continue from damaged or conflicting evidence."""


class TokenBudgetRejected(RuntimeError):
    code = 'budget_exhausted'


class TokenBoundExceeded(RuntimeError):
    """Actual usage was retained, but the transport violated its admitted bound."""


class TokenUsageUnresolved(RuntimeError):
    """A proxy must not turn uncertain usage into another upstream request."""


@dataclass(frozen=True)
class TokenRequest:
    """max_tokens bounds total input plus output, not the generation allowance.

    ``purpose`` names the consumer the request was made for (``agent``,
    ``harness_evaluation``, ...; None on rows written before 11-16 or by a
    consumer that names none). ``settlement`` says how a settled request's
    tokens were measured when they are not the provider's terminal receipt:
    one of :data:`TOKEN_SETTLEMENTS`.
    """
    request_id: str
    max_tokens: int
    ref: str
    state: str = 'reserved'
    actual_tokens: int | None = None
    purpose: str | None = None
    settlement: str | None = None
    #: The caller's own connection, on the admitting row only (see
    #: :meth:`Budget.reserve_tokens`). Provenance, never identity: a resend of
    #: the same logical request arrives on another connection and is still the
    #: same request.
    client: str | None = None


#: How a request the client left mid-stream is settled when the provider's
#: terminal receipt never arrived: ``partial_stream`` with the counters the
#: stream had reported (Messages streams count input up front), ``bound`` with
#: the request's whole reserved bound (streams that count nothing before
#: their end).
TOKEN_SETTLEMENTS = ('partial_stream', 'bound')
#: A request purpose: a short lower-case name.
_PURPOSE = re.compile(r'[a-z][a-z0-9_]{0,63}')
#: A client connection tag: short, opaque and from the proxy, never a name a
#: request body could choose. It is written to a durable ledger, so the shape
#: is checked here rather than trusted.
_CLIENT = re.compile(r'[a-z0-9]{4,32}')


def check_purpose(purpose):
    """``purpose`` itself, or ValueError: a short lower-case name, or None."""
    if purpose is not None and (not isinstance(purpose, str) or not _PURPOSE.fullmatch(purpose)):
        raise ValueError('a token request purpose is a short lower-case name')
    return purpose


class LedgerKind(str, enum.Enum):
    LEASE = "lease"
    LLM = "llm"
    LLM_REQUEST = "llm_request"
    PROVIDER_ERROR = "provider_error"
    REJECTED = "rejected"
    INFRA_FAILURE = "infra_failure"
    SESSION_CMD = "session_cmd"
    SUBMIT = "submit"
    VERIFY = "verify"
    ROLLBACK = "rollback"
    NOTE = "note"
    CHILD_RUN = "child_run"  # a finished child run's own charged usage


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
        if self.kind==LedgerKind.NOTE and self.ref=='budget.resume':
            resumed=self.data.get('resumed_at_wall')
            paused=self.data.get('paused_wall_s')
            if type(resumed) not in (int,float) or not math.isfinite(resumed) or resumed<0:
                raise ValueError('budget.resume requires a finite nonnegative resumed_at_wall')
            if type(paused) not in (int,float) or not math.isfinite(paused) or paused<0:
                raise ValueError('budget.resume requires a finite nonnegative paused_wall_s')
            if 'extend_wall_s' in self.data and self.data['extend_wall_s'] is not None:
                ext_wall=self.data['extend_wall_s']
                if type(ext_wall) not in (int,float) or not math.isfinite(ext_wall) or ext_wall<0:
                    raise ValueError('budget.resume extend_wall_s must be a finite nonnegative number')
            if 'extend_attempts' in self.data and self.data['extend_attempts'] is not None:
                ext_att=self.data['extend_attempts']
                if type(ext_att) is not int or ext_att<0:
                    raise ValueError('budget.resume extend_attempts must be a nonnegative integer')
            if 'resume_episode_id' in self.data and self.data['resume_episode_id'] is not None:
                ep=self.data['resume_episode_id']
                if not isinstance(ep,str) or not ep or len(ep)>200:
                    raise ValueError('budget.resume resume_episode_id must be a bounded nonempty string')

    def to_json(self) -> str:
        d = asdict(self)
        d["kind"] = self.kind.value
        return json.dumps(d, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _cut_back(fd: int, start: int, line: bytes) -> bool:
    """Truncate ``fd`` to ``start`` when what lies past it is a torn beginning of ``line``; True when the file is as before.

    Only a torn line is taken back. A line that reached the file whole stays,
    and the outcome is uncertain as before: its fsync failing does not make
    the spend it records unreal, and a resumed run must still see it (a
    driver request it records is never sent again).
    """
    try:
        size = os.fstat(fd).st_size
        written = size - start
        if written == 0:
            return True
        if written < 0 or written >= len(line) or os.pread(fd, written, start) != line[:written]:
            return False
        os.ftruncate(fd, start)
        os.fsync(fd)
        return True
    except OSError:
        return False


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

    @property
    def path(self) -> Path | None:
        return self._path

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
                self._append_line((serialized + "\n").encode("utf-8"))
            self._entries.append(entry)

    def _append_line(self, line: bytes) -> None:
        """Append one whole line to the ledger file, or leave the file as it was.

        One write on an append-only descriptor, then fsync. When the write
        stops part-way -- a full volume, or a stop signal raising
        ``ControllerStop`` in the middle of it -- the torn part of this line
        is cut off again, so the ledger keeps no line that
        :meth:`_load_existing` would refuse on resume, and later appends go
        on. When the line reached the file whole (only its fsync failed), or
        the cut cannot be made, the outcome is uncertain and every later
        append is refused, as before.
        """
        assert self._path is not None
        # Read as well as append: taking a torn line back reads what reached the file.
        fd = os.open(self._path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o666)
        try:
            start = os.fstat(fd).st_size
            try:
                view = memoryview(line)
                while view:
                    view = view[os.write(fd, view):]
                os.fsync(fd)
            except BaseException:
                if not _cut_back(fd, start, line):
                    self._write_failed = True
                raise
        finally:
            os.close(fd)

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
    llm_tokens: int | None  # None: no cumulative token cap configured
    leases: int

    @property
    def exhausted(self) -> bool:
        return (self.wall_s <= 0 or self.gpu_s < 0 or self.leases <= 0
                or (self.llm_tokens is not None and self.llm_tokens < 0))


def _resume_note_values(entry: LedgerEntry) -> tuple[float, float, int, float, str | None]:
    """Extract and validate (paused_wall_s, extend_wall_s, extend_attempts, resumed_at_wall, episode_id)."""
    data = entry.data if isinstance(entry.data, dict) else {}
    resumed = data.get("resumed_at_wall")
    paused = data.get("paused_wall_s")
    if type(resumed) not in (int, float) or not math.isfinite(resumed) or resumed < 0:
        raise LedgerIntegrityError("invalid budget.resume resumed_at_wall")
    if type(paused) not in (int, float) or not math.isfinite(paused) or paused < 0:
        raise LedgerIntegrityError("invalid budget.resume paused_wall_s")
    ext_wall_raw = data.get("extend_wall_s")
    if ext_wall_raw is None:
        ext_wall = 0.0
    elif type(ext_wall_raw) in (int, float) and math.isfinite(ext_wall_raw) and ext_wall_raw >= 0:
        ext_wall = float(ext_wall_raw)
    else:
        raise LedgerIntegrityError("invalid budget.resume extend_wall_s")
    ext_att_raw = data.get("extend_attempts")
    if ext_att_raw is None:
        ext_att = 0
    elif type(ext_att_raw) is int and ext_att_raw >= 0:
        ext_att = int(ext_att_raw)
    else:
        raise LedgerIntegrityError("invalid budget.resume extend_attempts")
    ep = data.get("resume_episode_id")
    if ep is not None and (not isinstance(ep, str) or not ep or len(ep) > 200):
        raise LedgerIntegrityError("invalid budget.resume resume_episode_id")
    return float(paused), ext_wall, ext_att, float(resumed), ep


def resume_adjustments_from_ledger(ledger: Ledger | str | Path) -> dict[str, Any]:
    """Sum validated downtime pauses and audited extensions from ``budget.resume`` notes.

    Duplicate entries carrying the same ``resume_episode_id`` with identical
    values are ignored (idempotent); conflicting values raise
    :class:`LedgerIntegrityError`.
    """
    if not isinstance(ledger, Ledger):
        path = Path(ledger)
        if not path.is_file():
            return {"paused_wall_s": 0.0, "extend_wall_s": 0.0, "extend_attempts": 0, "resume_episodes": {}}
        ledger = Ledger(path, load_existing=True)
    paused_total = 0.0
    extend_wall_total = 0.0
    extend_attempts_total = 0
    episodes: dict[str, tuple[float, float, int, float]] = {}
    for entry in ledger:
        if entry.kind != LedgerKind.NOTE or entry.ref != "budget.resume":
            continue
        paused, ext_wall, ext_att, resumed_at, ep = _resume_note_values(entry)
        sig = (paused, ext_wall, ext_att, resumed_at)
        if ep is not None:
            prior = episodes.get(ep)
            if prior is not None:
                if prior != sig:
                    raise LedgerIntegrityError("conflicting budget.resume entry for resume_episode_id")
                continue
            episodes[ep] = sig
        paused_total += paused
        extend_wall_total += ext_wall
        extend_attempts_total += ext_att
    return {
        "paused_wall_s": paused_total,
        "extend_wall_s": extend_wall_total,
        "extend_attempts": extend_attempts_total,
        "resume_episodes": episodes,
    }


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
        self._paused_wall_s = 0.0
        self._extended_wall_s = 0.0
        self._extended_attempts = 0
        self._resume_episodes: dict[str, tuple[float, float, int, float]] = {}
        self._lock = threading.Lock()
        #: The thread that holds each identical-request-bytes slot. Its own
        #: lock: ``_lock`` is held while a reservation commits, never while one
        #: waits for another request to settle.
        self._driver_refs: dict[str, int] = {}
        self._driver_ref_slots = threading.Condition()
        self._charges = {}
        self._token_requests: dict[str, TokenRequest] = {}
        self._token_request_events: dict[tuple[str, str], dict] = {}
        self._token_bound_failed = False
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
                if entry.kind == LedgerKind.NOTE and entry.ref == "budget.resume":
                    budget._apply_resume_note(entry)
                    continue
                if entry.kind == LedgerKind.LLM_REQUEST or (
                        entry.kind == LedgerKind.LLM and 'request_budget' in entry.data):
                    budget._apply_token_request_event(entry)
                    continue
                if entry.kind == LedgerKind.LLM and entry.data.get('charge_id') in budget._token_requests:
                    raise LedgerIntegrityError('reserved request lacks typed settlement')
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
                elif entry.kind == LedgerKind.CHILD_RUN and entry.charged:
                    budget._gpu_s += float(entry.gpu_s)
                    budget._tokens += entry.tokens
                budget._remember_charge(entry)
        return budget

    def _apply_resume_note(self, entry: LedgerEntry) -> bool:
        """Apply a validated ``budget.resume`` note. Caller holds ``_lock``."""
        paused, ext_wall, ext_att, resumed_at, ep = _resume_note_values(entry)
        sig = (paused, ext_wall, ext_att, resumed_at)
        if ep is not None:
            prior = self._resume_episodes.get(ep)
            if prior is not None:
                if prior != sig:
                    raise LedgerIntegrityError("conflicting budget.resume entry for resume_episode_id")
                return False
            self._resume_episodes[ep] = sig
        self._paused_wall_s += paused
        self._extended_wall_s += ext_wall
        self._extended_attempts += ext_att
        return True

    def record_resume(
        self,
        *,
        paused_wall_s: float,
        resumed_at_wall: float | None = None,
        extend_wall_s: float | None = None,
        extend_attempts: int | None = None,
        resume_episode_id: str | None = None,
        note: str = "",
    ) -> LedgerEntry:
        """Record downtime pause and optional audited wall/attempt extensions.

        Idempotent when the same ``resume_episode_id`` is replayed with
        matching values.
        """
        resumed = float(self._wall_clock()) if resumed_at_wall is None else float(resumed_at_wall)
        if type(paused_wall_s) not in (int, float) or not math.isfinite(paused_wall_s) or paused_wall_s < 0:
            raise ValueError("paused_wall_s must be a finite nonnegative number")
        data: dict[str, Any] = {
            "resumed_at_wall": resumed,
            "paused_wall_s": float(paused_wall_s),
        }
        if extend_wall_s is not None:
            if type(extend_wall_s) not in (int, float) or not math.isfinite(extend_wall_s) or extend_wall_s < 0:
                raise ValueError("extend_wall_s must be a finite nonnegative number")
            data["extend_wall_s"] = float(extend_wall_s)
        if extend_attempts is not None:
            if type(extend_attempts) is not int or extend_attempts < 0:
                raise ValueError("extend_attempts must be a nonnegative integer")
            data["extend_attempts"] = int(extend_attempts)
        if resume_episode_id is not None:
            data["resume_episode_id"] = resume_episode_id
        entry = LedgerEntry(
            ts=resumed,
            kind=LedgerKind.NOTE,
            ref="budget.resume",
            charged=False,
            note=note,
            data=data,
        )
        with self._lock:
            paused, ext_wall, ext_att, resumed_at, ep = _resume_note_values(entry)
            sig = (paused, ext_wall, ext_att, resumed_at)
            if ep is not None and ep in self._resume_episodes:
                if self._resume_episodes[ep] != sig:
                    raise LedgerIntegrityError("conflicting budget.resume entry for resume_episode_id")
                return entry
            self.ledger.append(entry)
            self._apply_resume_note(entry)
        return entry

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
        if entry.kind==LedgerKind.CHILD_RUN and entry.ref:
            return ('child',entry.ref)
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

    def charge_child(self, ref: str, *, gpu_s: float, tokens: int, wall_s: float, data=None) -> None:
        """Charge a finished child run's own usage (its ledger) to this run, once per child."""
        if not ref or gpu_s < 0 or tokens < 0 or wall_s < 0:
            raise ValueError("child usage needs a child id and non-negative amounts")
        entry = LedgerEntry(ts=time.time(), kind=LedgerKind.CHILD_RUN, ref=ref, wall_s=wall_s, gpu_s=gpu_s,
                            tokens=int(tokens), data=dict(data or {}))
        with self._lock:
            if self._already_charged(entry):
                return
            self.ledger.append(entry)
            self._gpu_s += gpu_s
            self._tokens += int(tokens)
            self._remember_charge(entry)

    def inherit(self, charges, *, offset_s: float, origin: dict) -> None:
        """Continue another run's accounting from a run node (``multivac_rsi.run_nodes``).

        The node's charged usage is charged here once, under ``inherited:``
        identities, and the run's start moves ``offset_s`` earlier: the phase
        the node recorded counts against this run's wall budget as it did in
        the run it came from. A later resume reads both back from the ledger.
        """
        if type(offset_s) not in (int, float) or not math.isfinite(offset_s) or offset_s < 0:
            raise ValueError('inherited wall time must be a finite nonnegative number')
        def inherited(identity):
            identity = 'inherited:' + identity
            return identity if len(identity) <= 200 else 'inherited:' + hashlib.sha256(identity.encode()).hexdigest()
        entries = []
        for raw in charges:
            kind = LedgerKind(raw['kind'])
            if kind not in {LedgerKind.LEASE, LedgerKind.INFRA_FAILURE, LedgerKind.LLM, LedgerKind.CHILD_RUN}:
                raise ValueError('a run node carries only charged usage')
            data = dict(raw.get('data') or {})
            if kind == LedgerKind.LLM:
                # A settled token request becomes a plain charge of its measured tokens.
                data = {'charge_id': inherited(data.get('charge_id') or raw.get('ref') or str(len(entries)))}
            data['inherited_from'] = dict(origin)
            entries.append(LedgerEntry(ts=time.time(), kind=kind, ref=inherited(raw['ref']) if raw.get('ref') else '',
                                       wall_s=raw.get('wall_s', 0.0), gpu_s=raw.get('gpu_s', 0.0),
                                       tokens=raw.get('tokens', 0), charged=raw.get('charged', True),
                                       note=raw.get('note', ''), data=data))
        with self._lock:
            for entry in entries:
                if self._already_charged(entry):
                    continue
                self.ledger.append(entry)
                if entry.kind in {LedgerKind.LEASE, LedgerKind.INFRA_FAILURE}:
                    self._leases += 1
                    if entry.charged:
                        self._gpu_s += float(entry.gpu_s)
                elif entry.charged:
                    self._tokens += entry.tokens
                    if entry.kind == LedgerKind.CHILD_RUN:
                        self._gpu_s += float(entry.gpu_s)
                self._remember_charge(entry)
            self._start -= offset_s
            self._started_at_wall -= offset_s
            self.ledger.record(LedgerKind.NOTE, ref='budget.start', charged=False,
                               data={'started_at_wall': self._started_at_wall, 'inherited_s': offset_s,
                                     'inherited_from': dict(origin)})

    def charge_tokens(self, n: int, ref: str = "", *, charge_id: str | None = None,
                      reply: Mapping[str, Any] | None = None,
                      tokens_from: str | None = None) -> None:
        """A stable logical charge_id deduplicates a replayed receipt, not ref.

        ``reply`` is the reply's counts and stop reason
        (:func:`multivac_rsi.driver_reply.checked_facts`; never text) and
        ``tokens_from`` says whether ``n`` is the provider's own usage or an
        estimate, so a row can be read without knowing which path wrote it.
        """
        from multivac_rsi.driver_reply import checked_facts
        data: dict[str, Any] = {} if charge_id is None else {'charge_id': charge_id}
        facts = checked_facts(reply)
        if facts:
            data['reply'] = facts
        if tokens_from:
            data['tokens_from'] = str(tokens_from)
        entry=LedgerEntry(ts=time.time(),kind=LedgerKind.LLM,ref=ref,tokens=n,data=data)
        with self._lock:
            if charge_id in self._token_requests:
                raise LedgerIntegrityError('reserved requests require explicit settlement')
            if self._already_charged(entry):return
            self.ledger.append(entry)
            self._tokens += n
            self._remember_charge(entry)

    # Request admission is Host-only. State advances only after a durable append;
    # uncertain dispatch retains the full bound instead of becoming zero usage.
    def _check_token_request_event(self, entry):
        data = entry.data
        state = data.get('state')
        if not isinstance(state, str):
            raise LedgerIntegrityError('invalid token-request ledger state')
        settled = state in {'settled', 'overrun'}
        keys = {'request_budget', 'request_id', 'state', 'max_tokens'} | ({'charge_id'} if settled else set())
        purpose = data.get('purpose')
        if 'purpose' in data:
            try:
                check_purpose(purpose)
            except ValueError:
                raise LedgerIntegrityError('invalid token-request purpose') from None
            if purpose is None:
                raise LedgerIntegrityError('invalid token-request purpose')
            keys = keys | {'purpose'}
        if 'client' in data:
            # Only the admitting row carries it, and only in the checked shape.
            if state != 'reserved' or not isinstance(data['client'], str) \
                    or not _CLIENT.fullmatch(data['client']):
                raise LedgerIntegrityError('invalid token-request client tag')
            keys = keys | {'client'}
        if settled and 'settlement' in data:
            if data['settlement'] not in TOKEN_SETTLEMENTS:
                raise LedgerIntegrityError('invalid token-request settlement')
            keys = keys | {'settlement'}
        # A settled row may carry the reply's counts and stop reason; only a
        # settled one, and only in the checked shape.
        if settled and 'reply' in data:
            from multivac_rsi.driver_reply import checked_facts
            reply = data['reply']
            if not isinstance(reply, dict) or not reply or checked_facts(reply) != reply:
                raise LedgerIntegrityError('invalid token-request reply facts')
            keys = keys | {'reply'}
        identity = data.get('request_id')
        bound = data.get('max_tokens')
        if (set(data) != keys or data.get('request_budget') != 'v1' or not isinstance(identity, str) or not identity
                or len(identity) > 200 or any(ord(c) < 32 for c in identity)
                or type(bound) is not int or bound < 1
                or state not in {'reserved', 'dispatched', 'uncertain', 'released', 'settled', 'overrun'}
                or entry.kind != (LedgerKind.LLM if settled else LedgerKind.LLM_REQUEST)
                or entry.charged is not settled or entry.wall_s != 0 or entry.gpu_s != 0 or entry.note
                or (not settled and entry.tokens != 0)
                or (settled and data.get('charge_id') != identity)):
            raise LedgerIntegrityError('invalid token-request ledger event')
        signature = asdict(entry); signature.pop('ts')
        # The tag names the connection this request was admitted from, not the
        # request. A logical request resent over a *different* connection is
        # the same request -- that is what the identity header exists for -- so
        # the tag cannot take part in deciding whether this event has been seen
        # before. While it did, the duplicate-dispatch refusal
        # (409 ``request_already_sent``) came back as an integrity failure,
        # which the proxy can only report as 502.
        if 'client' in signature['data']:
            signature['data'] = {k: v for k, v in signature['data'].items() if k != 'client'}
        old_event = self._token_request_events.get((identity, state))
        if old_event is not None:
            if old_event != signature:
                raise LedgerIntegrityError('token-request event identity conflicts')
            return None
        old = self._token_requests.get(identity)
        if state == 'reserved':
            if old is not None or ('llm', identity) in self._charges:
                raise LedgerIntegrityError('token-request identity was already used')
            new = TokenRequest(identity, bound, entry.ref, purpose=purpose, client=data.get('client'))
        else:
            if old is None or (old.max_tokens, old.ref, old.purpose) != (bound, entry.ref, purpose):
                raise LedgerIntegrityError('token-request binding is missing or changed')
            allowed = {'dispatched': {'reserved'}, 'released': {'reserved'},
                'uncertain': {'dispatched'}, 'settled': {'dispatched', 'uncertain'},
                'overrun': {'dispatched', 'uncertain'}}
            if old.state not in allowed[state]:
                raise LedgerIntegrityError('invalid token-request state transition')
            if settled and (entry.tokens > bound) != (state == 'overrun'):
                raise LedgerIntegrityError('token settlement disagrees with admitted bound')
            new = replace(old, state=state, actual_tokens=entry.tokens if settled else None,
                          settlement=data.get('settlement') if settled else None)
        return new, signature

    def _apply_token_request_event(self, entry):
        checked = self._check_token_request_event(entry)
        if checked is None:
            return
        request, signature = checked
        self._token_requests[request.request_id] = request
        self._token_request_events[(request.request_id, request.state)] = signature
        if request.state in {'settled', 'overrun'}:
            self._tokens += entry.tokens
            self._remember_charge(entry)
            if request.state == 'overrun' and self.spec.llm_tokens is not None:
                self._token_bound_failed = True

    def _commit_token_request_event(self, request, state, tokens=0, reply=None, settlement=None):
        settled = state in {'settled', 'overrun'}
        data = {'request_budget': 'v1', 'request_id': request.request_id, 'max_tokens': request.max_tokens, 'state': state}
        if request.purpose is not None:
            data['purpose'] = request.purpose
        if state == 'reserved' and request.client is not None:
            # Only here: the later state changes are about the same request, so
            # repeating it would be three more copies of one fact, and
            # ``_check_token_request_event`` refuses it on any other row.
            data['client'] = request.client
        if settled:
            data['charge_id'] = request.request_id
            if settlement is not None:
                data['settlement'] = settlement
            if reply:
                from multivac_rsi.driver_reply import checked_facts
                facts = checked_facts(reply)
                if facts:
                    data['reply'] = facts
        entry = LedgerEntry(ts=time.time(), kind=LedgerKind.LLM if settled else LedgerKind.LLM_REQUEST,
            ref=request.ref, tokens=tokens, charged=settled, data=data)
        if self._check_token_request_event(entry) is not None:
            self.ledger.append(entry)
            self._apply_token_request_event(entry)
        return self._token_requests[request.request_id]

    def _held_tokens(self):
        return sum(r.max_tokens for r in self._token_requests.values()
            if r.state in {'reserved', 'dispatched', 'uncertain'})

    def _validate_token_admission_spec(self):
        cap = self.spec.llm_tokens
        if ((cap is not None and (type(cap) is not int or cap < 0))
                or type(self.spec.wall_s) not in (int, float)
                or not math.isfinite(self.spec.wall_s) or self.spec.wall_s < 0):
            raise LedgerIntegrityError('invalid configured driver token budget or deadline')

    @contextlib.contextmanager
    def driver_ref_gate(self, ref: str):
        """Hold the only in-flight slot for these request bytes.

        :meth:`reserve_tokens` refuses a reservation whose ``ref`` another
        reserved or dispatched request already holds, when a cumulative token
        cap is set (``TokenUsageUnresolved``): that is what keeps a client's
        own resend, which arrives as the same bytes under a new identity, from
        being admitted and billed twice. Requests to one bound service used to
        take turns, so two could never meet that clause; more than one at a
        time can, and identical bytes from *another* thread wait here instead
        of being refused. Different bytes never wait for each other, and the
        thread that already holds these bytes' slot does not wait at all: its
        own second send is the resend the clause is there to refuse.

        The wait is as unbounded as the queue the service's lock used to be. A
        holder that never settles therefore holds these bytes rather than
        failing them fast, which is worth a bound the caller's own request
        timeout could give -- it is not reachable from here.
        """
        if not isinstance(ref, str) or not ref:
            raise ValueError('a driver request ref is required')
        mine = threading.get_ident()
        with self._driver_ref_slots:
            # A thread cannot wait for itself, and it must not: one caller
            # sending these bytes again while its own first request is
            # unsettled is the resend this ledger refuses
            # (``test_inflight_equal_payload_does_not_admit_another_send``),
            # and a refusal is what it has to get -- not a wait for a request
            # only it could finish.
            while self._driver_refs.get(ref, mine) != mine:
                self._driver_ref_slots.wait()
            held = ref in self._driver_refs
            if not held:
                self._driver_refs[ref] = mine
        try:
            yield
        finally:
            if not held:
                with self._driver_ref_slots:
                    self._driver_refs.pop(ref, None)
                    self._driver_ref_slots.notify_all()

    def reserve_tokens(self, request_id: str, max_tokens: int, *, ref: str = 'driver',
                       reject_unresolved: bool = False, purpose: str | None = None,
                       client: str | None = None) -> TokenRequest:
        """Admit a transport-enforced total-request bound without sending.

        ``purpose`` names the consumer (``agent``, ``harness_evaluation``...);
        every row of the request carries it and :meth:`token_accounting` sums
        settled tokens by it.

        ``client`` names the caller's own connection, on this row only. It is
        what makes "which requests were in flight for the same sender" and
        "how many senders were there" answerable afterwards: a run whose
        requests never overlap cannot otherwise be told from one sender queued
        behind itself. The row that says where a request came from is the one
        that admits it; the later state changes are about the same request.
        """
        check_purpose(purpose)
        if client is not None and (not isinstance(client, str) or not _CLIENT.fullmatch(client)):
            raise ValueError('a driver request client tag is a short token or absent')
        request = TokenRequest(request_id, max_tokens, ref, purpose=purpose, client=client)
        data = {'request_budget': 'v1', 'request_id': request_id, 'max_tokens': max_tokens, 'state': 'reserved'}
        if purpose is not None:
            data['purpose'] = purpose
        if client is not None:
            data['client'] = client
        entry = LedgerEntry(ts=time.time(), kind=LedgerKind.LLM_REQUEST, ref=ref, charged=False, data=data)
        with self._lock:
            self._validate_token_admission_spec()
            if type(reject_unresolved) is not bool:
                raise ValueError('unresolved-usage policy must be explicit boolean')
            # Unknown or in-flight usage can only overrun a cumulative cap.
            # Without one every request keeps its full bound in the ledger, and
            # a client resend after its own timeout is admitted as a new request.
            if reject_unresolved and self.spec.llm_tokens is not None and any(
                    other.state == 'uncertain' or (other.request_id != request_id and other.ref == ref
                        and other.state in {'reserved','dispatched'}) for other in self._token_requests.values()):
                raise TokenUsageUnresolved('driver usage is unresolved; no automatic replay admitted')
            checked = self._check_token_request_event(entry)
            if checked is None:
                return self._token_requests[request_id]
            if (self._token_bound_failed or self._elapsed_s_unlocked() >= self.spec.wall_s + self._extended_wall_s
                    or (self.spec.llm_tokens is not None
                        and max_tokens > self.spec.llm_tokens-self._tokens-self._held_tokens())):
                raise TokenBudgetRejected('driver request cannot fit the remaining token budget')
            return self._commit_token_request_event(request, 'reserved')

    def dispatch_token_request(self, request_id: str) -> bool:
        """Only True admits an upstream call; replay never admits a second send."""
        with self._lock:
            self._validate_token_admission_spec()
            request = self._token_requests[request_id]
            if request.state != 'reserved':
                return False
            if (self._elapsed_s_unlocked() >= self.spec.wall_s + self._extended_wall_s or self._token_bound_failed
                    or (self.spec.llm_tokens is not None
                        and self._tokens+self._held_tokens() > self.spec.llm_tokens)):
                raise TokenBudgetRejected('driver request deadline or transport bound exhausted')
            self._commit_token_request_event(request, 'dispatched')
            return True

    def release_token_request(self, request_id: str) -> TokenRequest:
        """Release only a request proven never dispatched."""
        with self._lock:
            return self._commit_token_request_event(self._token_requests[request_id], 'released')

    def mark_token_request_uncertain(self, request_id: str) -> TokenRequest:
        with self._lock:
            request = self._token_requests[request_id]
            if request.state in {'settled', 'overrun'}:
                return request
            return self._commit_token_request_event(request, 'uncertain')

    def settle_token_request(self, request_id: str, actual_tokens: int, *,
                             reply: Mapping[str, Any] | None = None,
                             settlement: str | None = None) -> TokenRequest:
        """Settle on measured usage; ``reply`` is the reply's counts, never text.

        ``settlement`` (one of :data:`TOKEN_SETTLEMENTS`) marks tokens that are
        not the provider's terminal receipt -- a stream its client left.
        """
        if type(actual_tokens) is not int or actual_tokens < 0:
            raise ValueError('actual token usage must be a nonnegative integer')
        if settlement is not None and settlement not in TOKEN_SETTLEMENTS:
            raise ValueError('unknown token settlement: ' + str(settlement))
        with self._lock:
            request = self._token_requests[request_id]
            state = 'overrun' if actual_tokens > request.max_tokens else 'settled'
            saved = self._commit_token_request_event(request, state, actual_tokens, reply, settlement)
            if saved.state == 'overrun' and self.spec.llm_tokens is not None:
                raise TokenBoundExceeded('measured usage retained; driver transport exceeded its reserved bound')
            return saved

    def token_request(self, request_id: str) -> TokenRequest:
        with self._lock:
            return self._token_requests[request_id]

    def token_accounting(self) -> dict:
        """Charged tokens by request purpose, with how many were settled partially.

        ``by_purpose`` sums settled requests that named a purpose;
        ``unattributed`` is the rest of ``total`` (requests that named none,
        plain receipts, child runs and inherited charges).
        """
        with self._lock:
            by_purpose: dict[str, int] = {}
            partial = 0
            for request in self._token_requests.values():
                if request.state not in {'settled', 'overrun'}:
                    continue
                if request.settlement is not None:
                    partial += 1
                if request.purpose is not None:
                    by_purpose[request.purpose] = by_purpose.get(request.purpose, 0) + int(request.actual_tokens or 0)
            attributed = sum(by_purpose.values())
            return {'total': self._tokens, 'by_purpose': dict(sorted(by_purpose.items())),
                    'unattributed': self._tokens - attributed, 'partial_settlements': partial}

    def note_rejected(self, ref: str, reason: str, code: str) -> None:
        self.ledger.record(LedgerKind.REJECTED, ref=ref, charged=False, note=reason, data={"code": code})

    # ---- querying -----------------------------------------------------------
    @property
    def started_at_wall(self) -> float:
        """Persisted run origin; worker restarts must not choose a new origin."""
        return float(self._started_at_wall)

    @property
    def paused_wall_s(self) -> float:
        with self._lock:
            return float(self._paused_wall_s)

    @property
    def extended_wall_s(self) -> float:
        with self._lock:
            return float(self._extended_wall_s)

    @property
    def extended_attempts(self) -> int:
        with self._lock:
            return int(self._extended_attempts)

    @property
    def effective_wall_s(self) -> float:
        with self._lock:
            return float(self.spec.wall_s) + float(self._extended_wall_s)

    @property
    def deadline_at_wall(self) -> float:
        with self._lock:
            return float(self._started_at_wall) + float(self.spec.wall_s) + self._extended_wall_s + self._paused_wall_s

    def _elapsed_wall_s_unlocked(self) -> float:
        return max(0.0, float(self._wall_clock()) - float(self._started_at_wall) - self._paused_wall_s)

    def elapsed_wall_s(self) -> float:
        """Active wall-clock seconds elapsed since start, excluding paused downtime."""
        with self._lock:
            return self._elapsed_wall_s_unlocked()

    def _elapsed_s_unlocked(self) -> float:
        if self._resumed and self._started_at_wall is not None:
            return self._elapsed_wall_s_unlocked()
        return max(0.0, (self._clock() - self._start) - self._paused_wall_s)

    def elapsed_s(self) -> float:
        with self._lock:
            return self._elapsed_s_unlocked()

    def remaining(self) -> Remaining:
        with self._lock:
            return Remaining(
                wall_s=(float(self.spec.wall_s) + self._extended_wall_s) - self._elapsed_s_unlocked(),
                gpu_s=self.spec.gpu_s - self._gpu_s,
                llm_tokens=(None if self.spec.llm_tokens is None
                            else self.spec.llm_tokens - self._tokens - self._held_tokens()),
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
