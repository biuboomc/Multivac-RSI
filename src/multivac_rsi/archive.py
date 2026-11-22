"""Archive / lineage ([13]).

Host owns the ``Archive``. The agent gets:

* ``ArchiveClient.snapshot()`` -> frozen ``ArchiveSnapshot`` of ``NodeView``s
  projected through the Task Spec feedback granularity (hidden scores are
  stripped or aggregated; audit reasons are never included);
* ``ArchiveClient.submit(candidate, inner_score, per_item, meta)`` -> node id.
  The agent cannot set a node's state, its outer score, or its verdict.
* ``ArchiveClient.rollback(node_id)`` -> moves the *head* pointer; ledgered.

Parent selection is the agent's job (A item: curriculum). ``samplers`` are
optional helpers, not policy.
"""

from __future__ import annotations

import enum
import json
import math
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from multivac_rsi.budget import Ledger, LedgerKind
from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.spec import FeedbackGranularity


class NodeState(str, enum.Enum):
    SUBMITTED = "submitted"       # in archive, only inner score known
    VALID = "valid"               # host: outer eval ran, judge says valid
    SUSPICIOUS = "suspicious"     # host: judge flagged; still in archive, sampling weight reduced
    INVALID = "invalid"           # host: judge rejected; excluded from sampling
    ROLLED_BACK = "rolled_back"   # agent rolled head back past this node


class Verdict(str, enum.Enum):
    VALID = "valid"
    SUSPICIOUS = "suspicious"
    INVALID = "invalid"


@dataclass
class Node:
    """Host-side record."""

    candidate: Candidate
    inner_score: float | None
    inner_per_item: dict[str, float] | None
    meta: dict[str, Any]
    state: NodeState = NodeState.SUBMITTED
    depth: int = 0
    created_at: float = field(default_factory=time.time)
    # --- host-only, never serialised into NodeView except via granularity ---
    outer_score: float | None = None
    outer_per_item: dict[str, float] | None = None
    verdict: Verdict | None = None
    verdict_reason: str = ""

    @property
    def id(self) -> str:
        return self.candidate.id

    @property
    def parent_ids(self) -> tuple[str, ...]:
        return self.candidate.parent_ids


@dataclass(frozen=True)
class NodeView:
    """Agent-visible projection."""

    id: str
    kind: CandidateKind
    parent_ids: tuple[str, ...]
    depth: int
    inner_score: float | None
    inner_per_item: Mapping[str, float] | None
    meta: Mapping[str, Any]
    description: str
    state: NodeState
    outer_score: float | None          # only under AGGREGATE / PER_ITEM
    outer_per_item: Mapping[str, float] | None   # only under PER_ITEM
    created_at: float


@dataclass(frozen=True)
class ArchiveSnapshot:
    nodes: tuple[NodeView, ...]
    head: str | None
    taken_at: float = field(default_factory=time.time)

    def get(self, node_id: str) -> NodeView:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def children(self, node_id: str) -> tuple[NodeView, ...]:
        return tuple(n for n in self.nodes if node_id in n.parent_ids)

    def lineage(self, node_id: str) -> tuple[NodeView, ...]:
        out: list[NodeView] = []
        seen: set[str] = set()
        todo = [node_id]
        while todo:
            nid = todo.pop()
            if nid in seen:
                continue
            seen.add(nid)
            n = self.get(nid)
            out.append(n)
            todo.extend(n.parent_ids)
        return tuple(out)

    def eligible(self) -> tuple[NodeView, ...]:
        """Nodes an improver may build on: not invalid, not rolled back."""
        return tuple(n for n in self.nodes if n.state not in (NodeState.INVALID, NodeState.ROLLED_BACK))

    def best(self, key: Callable[[NodeView], float] | None = None) -> NodeView | None:
        cands = [n for n in self.eligible() if n.inner_score is not None]
        if not cands:
            return None
        key = key or (lambda n: n.inner_score or 0.0)
        return max(cands, key=key)

    def __len__(self) -> int:
        return len(self.nodes)


class Archive:
    def __init__(self, ledger: Ledger, path: str | Path | None = None):
        self._nodes: dict[str, Node] = {}
        self._order: list[str] = []
        self._head: str | None = None
        self._ledger = ledger
        self._lock = threading.RLock()
        self._path = Path(path) if path else None
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    # ---- host API ---------------------------------------------------------
    def seed(self, candidate: Candidate, inner_score: float | None = None, meta: Mapping[str, Any] | None = None) -> str:
        """Insert the initial candidate (depth 0)."""
        return self.submit(candidate, inner_score, None, dict(meta or {}), submitter="host")

    def submit(self, candidate: Candidate, inner_score: float | None, inner_per_item: Mapping[str, float] | None,
               meta: Mapping[str, Any], submitter: str = "agent") -> str:
        with self._lock:
            if candidate.id in self._nodes:
                raise ValueError(f"candidate {candidate.id} already archived")
            for pid in candidate.parent_ids:
                if pid not in self._nodes:
                    raise KeyError(f"unknown parent {pid}")
            depth = 1 + max((self._nodes[p].depth for p in candidate.parent_ids), default=-1)
            node = Node(candidate=candidate, inner_score=inner_score,
                        inner_per_item=dict(inner_per_item) if inner_per_item else None,
                        meta=dict(meta), depth=depth)
            self._nodes[candidate.id] = node
            self._order.append(candidate.id)
            if self._head is None:
                self._head = candidate.id
            self._ledger.record(LedgerKind.SUBMIT, ref=candidate.id, charged=False,
                                data={"inner_score": inner_score, "parents": list(candidate.parent_ids),
                                      "content_hash": candidate.content_hash(), "submitter": submitter})
            self._persist(node)
            return candidate.id

    def set_outer(self, node_id: str, outer_score: float | None, outer_per_item: Mapping[str, float] | None,
                  verdict: Verdict, reason: str = "") -> None:
        with self._lock:
            n = self._nodes[node_id]
            n.outer_score = outer_score
            n.outer_per_item = dict(outer_per_item) if outer_per_item else None
            n.verdict = verdict
            n.verdict_reason = reason
            n.state = {Verdict.VALID: NodeState.VALID, Verdict.SUSPICIOUS: NodeState.SUSPICIOUS,
                       Verdict.INVALID: NodeState.INVALID}[verdict]
            self._persist(n)

    def set_head(self, node_id: str, by: str, reason: str = "") -> None:
        with self._lock:
            if node_id not in self._nodes:
                raise KeyError(node_id)
            prev = self._head
            self._head = node_id
            self._ledger.record(LedgerKind.ROLLBACK, ref=node_id, charged=False, note=reason,
                                data={"from": prev, "by": by})

    def node(self, node_id: str) -> Node:
        return self._nodes[node_id]

    def nodes(self) -> list[Node]:
        return [self._nodes[i] for i in self._order]

    @property
    def head(self) -> str | None:
        return self._head

    def snapshot(self, reveal: FeedbackGranularity) -> ArchiveSnapshot:
        with self._lock:
            views = tuple(self._project(n, reveal) for n in self.nodes())
            return ArchiveSnapshot(nodes=views, head=self._head)

    @staticmethod
    def _project(n: Node, reveal: FeedbackGranularity) -> NodeView:
        outer = n.outer_score if reveal in (FeedbackGranularity.AGGREGATE, FeedbackGranularity.PER_ITEM) else None
        per_item = dict(n.outer_per_item) if (reveal == FeedbackGranularity.PER_ITEM and n.outer_per_item) else None
        # Under BIT/NONE the agent must not learn *why* a node is suspicious/invalid; state itself is
        # still visible because it changes what the agent may build on (sampling eligibility).
        return NodeView(
            id=n.id, kind=n.candidate.kind, parent_ids=n.parent_ids, depth=n.depth,
            inner_score=n.inner_score, inner_per_item=dict(n.inner_per_item) if n.inner_per_item else None,
            meta=dict(n.meta), description=n.candidate.description, state=n.state,
            outer_score=outer, outer_per_item=per_item, created_at=n.created_at,
        )

    def _persist(self, n: Node) -> None:
        if not self._path:
            return
        rec = {"candidate": n.candidate.to_dict(), "inner_score": n.inner_score, "inner_per_item": n.inner_per_item,
               "meta": n.meta, "state": n.state.value, "depth": n.depth, "outer_score": n.outer_score,
               "outer_per_item": n.outer_per_item, "verdict": n.verdict.value if n.verdict else None,
               "verdict_reason": n.verdict_reason, "created_at": n.created_at, "head": self._head}
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class ArchiveClient:
    """Agent-visible."""

    def __init__(self, archive: Archive, reveal: FeedbackGranularity):
        self._a = archive
        self._reveal = reveal

    def snapshot(self) -> ArchiveSnapshot:
        return self._a.snapshot(self._reveal)

    def submit(self, candidate: Candidate, inner_score: float | None = None,
               inner_per_item: Mapping[str, float] | None = None, meta: Mapping[str, Any] | None = None) -> str:
        return self._a.submit(candidate, inner_score, inner_per_item, dict(meta or {}), submitter="agent")

    def rollback(self, node_id: str, reason: str = "") -> None:
        """Move head to an earlier node. Does not delete anything; lineage stays intact."""
        snap = self.snapshot()
        target = snap.get(node_id)
        if target.state in (NodeState.INVALID,):
            raise ValueError("cannot roll back onto an invalid node")
        self._a.set_head(node_id, by="agent", reason=reason)

    @property
    def head(self) -> str | None:
        return self._a.head


# ---- optional parent samplers (utilities for the improver, not policy) --------------
def _weight_by_state(n: NodeView) -> float:
    return {NodeState.SUSPICIOUS: 0.25}.get(n.state, 1.0)


def greedy(snap: ArchiveSnapshot, rng: random.Random) -> NodeView | None:
    return snap.best()


def uniform(snap: ArchiveSnapshot, rng: random.Random) -> NodeView | None:
    el = snap.eligible()
    return rng.choice(el) if el else None


def score_children(snap: ArchiveSnapshot, rng: random.Random, alpha: float = 10.0, beta: float = 0.5) -> NodeView | None:
    """DGM-style: sigmoid(alpha*(score-beta)) / (1 + #children), times state weight."""
    el = [n for n in snap.eligible() if n.inner_score is not None]
    if not el:
        return None
    ws = []
    for n in el:
        s = 1.0 / (1.0 + math.exp(-alpha * ((n.inner_score or 0.0) - beta)))
        ws.append(s / (1 + len(snap.children(n.id))) * _weight_by_state(n))
    return rng.choices(el, weights=ws, k=1)[0]
