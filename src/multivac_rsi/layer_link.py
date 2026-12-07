"""The device layer of a layer stack: the link between a run and the one above it.

A stack has exactly one Agent per layer. L0 is the base task run (for example
GPQA): its Agent works in rounds, and a round is one evaluation of a candidate
it submitted. That evaluation is the only one in the stack. Each layer above
(L1, L2, ...) is a run whose Agent improves the harness (``AGENTS.md`` and
``skills/*.md``) of the layer directly below it.

**The layering algorithm is not here.** It is one registered algorithm object,
``multivac_rsi.loop_operations.layer``, selected in ``multivac_rsi.loop_operations`` like
any other loop operation, and it declares a layer stack as what
``multivac_rsi.loop_structure`` already says a layer is: one ``newloop`` operation
whose nested cycle is the layer below. What stays in this module is the part
that is not an algorithm and could not move with it:

* :class:`LayerLink` and :class:`BaseLayerAction` -- the **wire protocol**
  between a run and the run above it. A boundary is held and released across
  two operating-system processes, over the child-control socket
  (``multivac_rsi.child_runs``: ``layer_release``, ``layer_apply_harness``), because
  a layer stack is one run per layer. The recursion in the declaration is
  therefore recursion *across processes*, and this is where it crosses.
* :class:`AgentProfile` -- installing harness files into the workspace the
  Agent's engine actually reads, found through ``rsi_mount.json``. Which files
  an engine reads is a property of the bound lease, not of the algorithm.
* :class:`LayerAction` -- the ``multivac-rsi layer ...`` operation table of the
  Agent Gate (``multivac_rsi.agent_gate``). Every decision in it is delegated to the
  algorithm object's coordinator; what it keeps of its own are the read-only
  views of lower runs and the ssh grants, which are child-run and **lease**
  concerns and are recorded in the host's ledger.

Every harness a layer gives its lower layer is a version (``v000`` is the
initial one), so a layer can revert. With ``propagate_up`` a change that a
layer Lk makes to the layer harness of L(k-1) also becomes the harness of Lk
and of every layer above it: all layers from L1 up run the same kind of
harness. The base task harness of L0 is never propagated.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import threading
import time
from typing import Any, Callable, Mapping

from multivac_rsi import gate_ops
from multivac_rsi.child_runs import ChildRunError, scrub

LAYER_SCHEMA = "multivac_rsi.layer.v1"
#: Operations that start the base task's next round; refused while a finished
#: round waits for the layers above.
ROUND_START_OPS = frozenset({"eval.submit_attempt", "train.submit", "train.evaluate"})
#: What a run walks in its rounds, as the layer above it sees it. A layer
#: cannot read this off its own declaration -- ``layer.declare`` gives the base
#: cycle ``all_free`` whether an Agent session or the platform's loop runner
#: walks those rounds -- and it decides which decision the layer is offered at
#: an activation, so the run that knows is the one that says it
#: (:meth:`LayerLink.declare_cycle`).
CYCLE_KINDS = ("agent_session", "configured_loop")
#: How much of one refusal's text travels up to the layer above, and how many
#: refusals a boundary carries. Both are bounds on something a plugin wrote, and
#: the text is what the layer needs in full: the three refusals that ended the
#: two-layer runs of 2026-11-24 were 60 to 130 characters and each named its own
#: fix. Eight is more laps than a boundary spans; the oldest are dropped, which
#: is said in the row count rather than silently.
REFUSAL_CHARS = 2000
REFUSALS_HELD = 8

#: How much of a new ``AGENTS.md`` travels in a boundary notice.
NOTICE_HARNESS_CHARS = 16000
#: A driver other than the owner that has not heartbeaten for this long loses
#: the lease back to the owner (``LayerLink.driver_ttl_s``). Heartbeats come
#: from the driver's service thread, never from its Agent, so a long
#: activation does not let the lease lapse.
DRIVER_TTL_S = 120.0
_POLL_CAP_S = 50.0


#: How much of the lower Agent's own words an idle boundary carries upward.
IDLE_REASON_CHARS = 2000
#: The gate reply's after-send hook (``multivac_rsi.agent_gate.AFTER_SEND``),
#: named here so this module does not import the gate.
AFTER_SEND = "_after_send"
#: How long the gate holds an Agent's ``eval.status`` (idle design rev 6.1):
#: under the eval CLI's 120 s default timeout, with a margin.
IDLE_LONG_POLL_S = 90.0
#: How often the base link's clock looks at the idle count.
IDLE_CLOCK_S = 15.0
#: The platform's own answer when no layer above acted on an idle report.
PLATFORM_CONTINUE = ("No layer above changed anything or sent you a message for this report, so this is the "
                     "platform's: the run does not end because you stopped. Make a new attempt now with an "
                     "approach different from the ones you have measured, and submit it.")

class LayerError(ChildRunError):
    """A safe public error for layer operations."""

    def __init__(self, message: str, code: str = "layer"):
        super().__init__(message, code)


def _now() -> float:
    return time.time()


# ----------------------------------------------------------- harness files
def harness_files(path) -> list[str]:
    from multivac_rsi.self_iteration import validate_harness
    return validate_harness(path)


class AgentProfile:
    """The harness files this run's Agent reads (its harness profile).

    Only the files of the installed layer harness are replaced; the engine's own
    state and the platform's seeded skills beside them are left alone.
    """

    def __init__(self, host, engine: str, initial: Path | None):
        self.host, self.engine = host, engine
        self.files = harness_files(initial) if initial is not None else []
        self.version: str | None = None
        self._lock = threading.Lock()

    def root(self) -> Path:
        mount = self.host.run_dir / "rsi_mount.json"
        if not mount.is_file():
            raise LayerError("the Agent workspace is not bound yet", "not_ready")
        return Path(json.loads(mount.read_text(encoding="utf-8"))["agent_root"])

    def install(self, source: Path, version: str) -> list[str]:
        from multivac_rsi.self_iteration import install_harness
        files = harness_files(source)
        with self._lock:
            profile = self.root() / "harness" / self.engine / "profile"
            for stale in set(self.files) - set(files):
                target = profile / stale
                if target.is_file() and not target.is_symlink():
                    target.unlink()
            install_harness(source, self.root(), self.engine)
            self.files, self.version = files, version
        return files


# ------------------------------------------------------------ base scores
def round_scores(run_dir: Path) -> list[dict]:
    """The base task's completed rounds: each evaluated submission and its score.

    Read here rather than with the algorithm because this is what
    :meth:`LayerLink.status` puts on the wire: the rounds a run reports to the
    run above it are part of the link's payload, and the algorithm consumes
    them as ``lower_rounds``.
    """
    trajectory = Path(run_dir) / "monitor_trajectory.jsonl"
    rows: list[dict] = []
    if not trajectory.is_file():
        return rows
    for line in trajectory.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event") == "submit" and event.get("ok"):
            score = event.get("aggregate")
            rows.append({"round": len(rows) + 1, "attempt_id": event.get("attempt_id"), "at": event.get("ts"),
                         "score": score if isinstance(score, (int, float)) and not isinstance(score, bool) else None,
                         "changed_surface": event.get("changed_surface"),
                         "rationale": scrub(str(event.get("rationale") or ""))[:600]})
    return rows


# ------------------------------------------------------------ lower side
class LayerLink:
    """A layer run's end of the link to the layer above it.

    The run holds at a round boundary until the layer above releases it; while
    it holds, the layer above may install a new harness for this run's Agent.
    ``status()`` is what the layer above polls.
    """

    def __init__(self, host, profile: AgentProfile, *, index: int | None = None,
                 cycle: str = "agent_session"):
        self.host, self.profile = host, profile
        self.index = index
        self.declare_cycle(cycle)
        self.boundary: dict | None = None
        #: Every boundary this run opens gets the next number, a finished round's
        #: and an idle one's alike (``multivac_rsi.idle_boundary``). ``round``
        #: keeps meaning attempts finished, so an idle boundary carries the
        #: round already released, and only ``seq`` tells it from that round.
        self.boundary_seq = 0
        self.released_seq = 0
        #: Operation refusals this run's round loop has recorded since the last
        #: release: what the layer above has to read to fix what it wrote.
        self.refusals: list[dict] = []
        self.released_round = 0
        self.rounds_source: Callable[[], list] = lambda: round_scores(host.run_dir)
        #: The base run's "rounds since the designated best" (idle design rev 6
        #: §4), set by its :class:`BaseLayerAction`; None elsewhere.
        self.since_best_source: Callable[[], Mapping | None] | None = None
        self.best_candidate_weights_source: Callable[[], Mapping | None] | None = None
        self.active_evaluations_source: Callable[[], int] | None = None
        #: Called with the released boundary when an idle boundary is released
        #: from above, so the base action can keep its message until a reply
        #: has carried it.
        self.on_idle_release: Callable[[Mapping], None] | None = None
        self.propagations: list[dict] = []
        self.finished: dict | None = None
        self._pending_harness: dict | None = None
        self._pending_loop: dict | None = None
        #: The run's structure version chain (``loop_patch.StructureChain``),
        #: the package root a committed structure resolves against, and the
        #: plugin allow-list -- attached by ``loop_host`` when the run walks a
        #: configured loop. Without them a loop handed down is still checked
        #: for shape, but no base version can be compared and nothing is
        #: resolved.
        self.structure_chain = None
        #: What a structure installed here must satisfy beyond the loop's own
        #: checks, set by the host that attaches its chain. A configured loop
        #: attaches none; a layer attaches its own rule, because a layer's cycle
        #: is fixed by the run configuration apart from two option sets.
        self._structure_check = None
        #: Whether what walks this run's structure is a layer, which has a stack
        #: for the ``layer`` operation to act on. Said by the host that attaches
        #: the chain, because ``check_committed``'s refusal of that operation is
        #: about a configured loop and nothing here can tell the two apart.
        self._stacked = False
        self._write_gap = None
        #: The last projection the layer above sent of itself (``see_upper``).
        #: None until one arrives, which is what makes "not yet" and "there is
        #: no layer above" two different answers.
        self.upper_view = None
        #: The one proposal this run has written for the layer above it
        #: (``configure_upper``), until that layer takes it. One at a time: a
        #: second is the author changing its mind, not a queue.
        self._proposal = None
        self.package_root = None
        self.allowed = None
        #: The run's op-definition store (``op_definitions.OpDefStore``); with
        #: none, ``define_op`` is refused as unsupported.
        self.opdefs = None
        self._define = None
        #: The run's derived observation channels (``observation.derived``),
        #: attached by the task setup when its Agent observes declared
        #: channels; a ``define_channel`` patch from above is installed there.
        self.observation = None
        self._pending_observation: dict | None = None
        self._cond = threading.Condition()
        #: The driver lease (``child_runs`` "Owner and driver"): the owner's
        #: token, set by its claim at the first boundary, and who drives now.
        #: Tokens never leave this object; ``status`` shows the holder only.
        self.owner: dict | None = None
        self.driver: dict | None = None
        #: How long a driver other than the owner keeps the lease without a
        #: heartbeat before it falls back to the owner.
        self.driver_ttl_s = DRIVER_TTL_S

    # -- the driver lease
    def _held(self, what: str) -> None:
        if self.boundary is None or self.boundary["state"] != "held":
            raise LayerError(f"{what} only while this layer holds at a boundary", "policy")

    def _expire(self) -> None:
        """Called under the lock: a silent driver gives the lease back to the owner."""
        driver, owner = self.driver, self.owner
        if driver is None or owner is None or driver["token"] == owner["token"]:
            return
        if time.monotonic() - driver["beat"] <= self.driver_ttl_s:
            return
        self.driver = {**owner, "beat": time.monotonic(), "since_round": (self.boundary or {}).get("round")}
        self.host.trajectory_journal().append(
            "driver_transferred", child_id=owner.get("child_id"), round=(self.boundary or {}).get("round"),
            to=owner["holder"], reason="expired", **{"from": driver["holder"]})

    def claim(self, token: str, holder: str, *, child_id: str | None = None) -> dict:
        """The owner opens the lease. Only while held, and only once."""
        if len(token) < 16:
            raise LayerError("a driver token is at least 16 characters", "invalid")
        with self._cond:
            self._held("a driver lease is claimed")
            self._expire()
            if self.owner is not None:
                if self.driver is not None and self.driver["token"] == token:
                    return {"driver": self.driver["holder"], "claimed": False}
                raise LayerError("this run already has a driver; the lease moves only by handoff from it",
                                 "driver_held")
            round_ = self.boundary["round"]
            self.owner = {"token": token, "holder": holder, "child_id": child_id}
            self.driver = {**self.owner, "beat": time.monotonic(), "since_round": round_}
        self.host.trajectory_journal().append("driver_claimed", child_id=child_id, holder=holder, round=round_)
        return {"driver": holder, "claimed": True}

    def handoff(self, from_token: str, to_token: str, to: str, *, child_id: str | None = None) -> dict:
        """The driver gives the lease to another holder. Only while held."""
        if len(to_token) < 16 or not to:
            raise LayerError("a handoff names the new holder and its token", "invalid")
        with self._cond:
            self._held("the driver lease is handed over")
            self._expire()
            if self.driver is None or from_token != self.driver["token"]:
                raise LayerError("only the current driver hands the lease over", "not_driver")
            before, round_ = self.driver["holder"], self.boundary["round"]
            self.driver = {"token": to_token, "holder": to, "child_id": child_id,
                           "beat": time.monotonic(), "since_round": round_}
        self.host.trajectory_journal().append("driver_transferred", child_id=child_id, to=to, round=round_,
                                              reason="handoff", **{"from": before})
        return {"driver": to, "from": before, "round": round_}

    def reclaim(self, token: str, *, child_id: str | None = None) -> dict:
        """The owner takes the lease back from the driver it lent it to. Only while held.

        What removing a layer does (``multivac_rsi.stack_host``): the layer that
        drove this run goes away, and the run that started this one drives it
        again without waiting for the lent lease to expire.
        """
        with self._cond:
            self._held("the driver lease is taken back")
            if self.owner is None or token != self.owner["token"]:
                raise LayerError("only the owner takes the driver lease back", "not_owner")
            before, round_ = self.driver["holder"], self.boundary["round"]
            lent = self.driver["token"] != self.owner["token"]
            self.driver = {**self.owner, "beat": time.monotonic(), "since_round": round_}
        if lent:
            self.host.trajectory_journal().append("driver_transferred", child_id=child_id,
                                                  to=self.owner["holder"], round=round_, reason="reclaimed",
                                                  **{"from": before})
        return {"driver": self.owner["holder"], "from": before, "round": round_}

    def heartbeat(self, token: str) -> dict:
        with self._cond:
            self._expire()
            if self.driver is None or token != self.driver["token"]:
                return {"driver": False, "holder": (self.driver or {}).get("holder")}
            self.driver["beat"] = time.monotonic()
            return {"driver": True, "holder": self.driver["holder"]}

    def check_driver(self, token, op: str) -> None:
        """Refuse ``op`` unless it carries the current driver's token.

        A run nobody has claimed is driven tokenless, as every run was before
        there were drivers, so a parent from an older release still releases
        its child.
        """
        with self._cond:
            self._expire()
            if self.owner is None:
                return
            if not isinstance(token, str) or token != self.driver["token"]:
                raise LayerError(f"{op} needs the current driver's token; {self.driver['holder']} "
                                 "drives this run now", "not_driver")

    def reattach(self, *, reset_driver: bool = True, released_round: int | None = None,
                 sync_rounds: bool = False) -> dict:
        """Re-attach this link after a parent or child resume.

        Clears stale driver-lease state when ``reset_driver=True`` so a newly
        resumed parent controller can claim the driver lease cleanly over its
        fresh ``ChildControlServer`` socket, and optionally synchronises
        ``released_round`` with completed rounds on disk.
        """
        with self._cond:
            if reset_driver:
                self.owner = None
                self.driver = None
            if released_round is not None:
                self.released_round = max(self.released_round, int(released_round))
            elif sync_rounds:
                existing_rounds = self.rounds_source()
                if existing_rounds:
                    highest = max((int(r.get("round") or 0) for r in existing_rounds if isinstance(r, Mapping)),
                                  default=0)
                    self.released_round = max(self.released_round, highest)
        try:
            self.host.trajectory_journal().append(
                "layer_link_reattached",
                index=self.index,
                released_round=self.released_round,
                reset_driver=bool(reset_driver),
            )
        except Exception:  # noqa: BLE001 - best-effort journal note on reattach
            pass
        return self.status()

    def attach_structure(self, chain, *, package_root=None, allowed=None, opdefs=None,
                         check=None, stacked: bool = False) -> None:
        """Say which structure this run walks, so patches have a base to meet.

        ``check(base, result, ops)`` is what this run's structure must satisfy
        beyond the loop's own checks, raising a
        :class:`~multivac_rsi.loop_patch.LoopPatchError`. A configured loop passes
        none and keeps the freedom it had. A layer passes
        :func:`~multivac_rsi.loop_operations.stack.check_layer_structure`: its cycle is
        fixed by the run configuration apart from two option sets, and until
        this existed nothing held a structure handed down to a layer to that.
        """
        from multivac_rsi.op_definitions import definer
        with self._cond:
            self.structure_chain = chain
            self._structure_check = check
            self._stacked = bool(stacked)
            self.package_root = package_root
            self.allowed = allowed
            self.opdefs = opdefs
            self._define = definer(opdefs) if opdefs is not None else None

    def set_write_gap(self, gap: int | None) -> None:
        """How many of this run's boundaries follow one write from above.

        A layer's own ``upper_write_gap``, told to the link by the layer in
        :meth:`~multivac_rsi.loop_operations.layer.LayerCoordinator.open_structure_chain`,
        so that a write which could otherwise only be refused at the boundary
        that applied it is refused here instead -- in the reply the layer above
        is reading. None leaves the link with no bound, which is what a
        configured loop has: nothing is layered over it.
        """
        with self._cond:
            self._write_gap = None if gap is None else int(gap)

    def hold_proposal(self, proposal: Mapping) -> None:
        """Keep the run's proposal for the layer above until that layer takes it."""
        with self._cond:
            self._proposal = dict(proposal or {})

    def take_proposal(self) -> dict | None:
        """The pending proposal, taken: the layer above reads each one once.

        Consumed on read because the answer travels back as a receipt either
        way; a proposal left in place would be offered again at the next
        boundary and recorded twice.
        """
        with self._cond:
            held, self._proposal = self._proposal, None
            return held

    def offer_upper_view(self, view: Mapping) -> dict:
        """The layer above hands down a projection of itself.

        Stored as it arrives rather than held for the release, because this is
        a read the Agent performs during its round and no boundary is involved
        in answering it. The projection is built in the upper process
        (``multivac_rsi.loop_operations.layer.upper_projection``), which is where the
        data is and where the whitelist is applied.
        """
        with self._cond:
            self.upper_view = dict(view or {})
            for answer in self.upper_view.get("proposal_answers") or ():
                # The second half of the receipt pair, written where the
                # proposal was written. One id ties the two.
                if isinstance(answer, Mapping) and answer.get("id"):
                    self.host.trajectory_journal().append(
                        "proposal_answered", id=answer.get("id"),
                        accepted=bool(answer.get("accepted")), code=answer.get("code") or "",
                        reason=str(answer.get("reason") or "")[:600],
                        answered_by=answer.get("answered_by"), round=answer.get("round"))
            self.host.trajectory_journal().append(
                "layer_upper_view_received", round=(self.boundary or {}).get("round"),
                fields=sorted(self.upper_view),
                withheld=len(self.upper_view.get("withheld_option_keys") or ()))
            return {"received": True, "fields": sorted(self.upper_view)}

    def attach_observation(self, derived) -> None:
        """Say where this run's derived observation channels live."""
        with self._cond:
            self.observation = derived

    def declare_cycle(self, cycle: str) -> None:
        """Say what this run walks in its rounds (:data:`CYCLE_KINDS`).

        The default is ``agent_session``, which is what every lower run was
        before a layer was put over a configured loop;
        ``multivac_rsi.loop_host.run_configured_loop`` says otherwise as it starts
        walking the declared structure, which is the one place that knows
        without being told.
        """
        if cycle not in CYCLE_KINDS:
            raise ValueError("a run's cycle is one of " + ", ".join(CYCLE_KINDS))
        self.cycle = cycle

    # -- what the run below records for the layer above
    def note_refusal(self, *, round_: int, step: str, operation: str,
                     error_type: str, text: str) -> None:
        """An operation refused the inputs it was given, and the layer wrote them.

        Called by ``multivac_rsi.loop_host``'s round loop when a lap ends in a
        recoverable refusal (``loop_runner.LAP_RECOVERABLE``). The text is
        scrubbed and bounded here rather than at the call site, so every refusal
        that crosses this boundary crosses it the same way.
        """
        with self._cond:
            self.refusals.append({
                "round": int(round_), "step": str(step), "operation": str(operation),
                "error_type": str(error_type),
                "text": scrub(str(text or ""))[:REFUSAL_CHARS]})
            if len(self.refusals) > REFUSALS_HELD:
                del self.refusals[:-REFUSALS_HELD]

    # -- status for the layer above
    def status(self) -> dict:
        with self._cond:
            out = {"schema_version": LAYER_SCHEMA, "index": self.index, "cycle": self.cycle,
                   "boundary": dict(self.boundary) if self.boundary else None,
                   "released_round": self.released_round, "rounds": self.rounds_source(),
                   "propagations": list(self.propagations), "harness_version": self.profile.version,
                   # Every refusal since the last release. A layer that reads
                   # this at the boundary is being handed the fix: each of the
                   # three that ended the 2026-11-24 two-layer runs named the
                   # option to set and the values it could take.
                   "refusals": [dict(row) for row in self.refusals],
                   "finished": self.finished}
            if self.driver is not None:
                self._expire()
                out["driver"] = {"holder": self.driver["holder"], "since_round": self.driver.get("since_round"),
                                 "owner": (self.owner or {}).get("holder")}
            structure = self._structure_view()
        if structure is not None:
            out["structure"] = structure
        if self.since_best_source is not None:
            try:
                since = self.since_best_source()
            except Exception:  # noqa: BLE001 - a fact the view can do without
                since = None
            if since:
                out["since_best"] = dict(since)
        if self.best_candidate_weights_source is not None:
            try:
                weights = self.best_candidate_weights_source()
            except Exception:  # noqa: BLE001 - a fact the view can do without
                weights = None
            if weights:
                out["best_candidate_weights"] = dict(weights)
        if self.active_evaluations_source is not None:
            try:
                out["active_evaluations"] = int(self.active_evaluations_source())
            except Exception:  # noqa: BLE001 - fail closed on unknown state
                pass
        if self.observation is not None:
            # What a define_channel patch from above is written against.
            view = self.observation.status()
            out["observation"] = {key: view[key] for key in
                                  ("version", "digest", "layer", "visible", "channels", "limits", "template",
                                   "protocol")}
        return out

    def _structure_view(self) -> dict | None:
        """The structure a patch is written against: what is running, or pending.

        ``base_version`` is this ``digest``. A patch committed at this boundary
        is already the base of the next one at the same boundary, so a second
        patch need not wait a round to see the first.
        """
        chain = self.structure_chain
        if chain is None:
            return None
        row = chain.current()
        if row is None:
            return None
        view = {"version": row["version"], "digest": row["digest"], "pending": False}
        try:
            view["loop"] = chain.structure(row["version"]).to_dict()
        except (OSError, ValueError):
            view["loop"] = None
        pending = self._pending_loop
        if pending is not None:
            view.update(digest=pending["digest"], pending=True, loop=pending["loop"],
                        next_version=chain.next_version())
        return view

    # -- this run
    def open_boundary(self, round_: int) -> dict:
        with self._cond:
            if self.boundary is None or (self.boundary.get("kind", "round") == "round"
                                         and self.boundary["round"] < round_) or (
                    self.boundary.get("kind") == "idle" and self.boundary["state"] != "held"
                    and round_ > self.released_round):
                self.boundary_seq += 1
                self.boundary = {"round": round_, "state": "held", "opened_at": _now(),
                                 "seq": self.boundary_seq, "kind": "round"}
                self.host.trajectory_journal().append("layer_boundary_held", round=round_,
                                                      seq=self.boundary_seq, kind="round")
            return dict(self.boundary)

    def open_idle_boundary(self, facts: Mapping, stated: str | None = None) -> dict | None:
        """Hold at an idle boundary (``multivac_rsi.idle_boundary``); None while another is held.

        It carries the round already released -- no attempt finished -- and the
        idle facts the layer above is woken to read, with the lower Agent's own
        last words about what it is doing, labelled as its words.
        """
        with self._cond:
            if self.boundary is not None and self.boundary["state"] == "held":
                return None
            self.boundary_seq += 1
            self.boundary = {"round": self.released_round, "state": "held", "opened_at": _now(),
                             "seq": self.boundary_seq, "kind": "idle", "idle": dict(facts),
                             "agent_stated_reason": (scrub(stated)[:IDLE_REASON_CHARS]
                                                     if isinstance(stated, str) and stated else None)}
            boundary = dict(self.boundary)
        self.host.trajectory_journal().append("layer_boundary_held", round=boundary["round"],
                                              seq=boundary["seq"], kind="idle", idle=dict(facts))
        return boundary

    def wait_release(self, round_: int, timeout_s: float, seq: int | None = None) -> dict | None:
        """The release of ``round_`` (or of boundary ``seq``), or None while it is still held."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while (
                (self.released_seq < seq)
                if seq is not None
                else (
                    self.released_round < round_
                    or (
                        self.boundary is not None
                        and self.boundary.get("state") == "held"
                        and int(self.boundary.get("round") or 0) <= round_
                    )
                )
            ):
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return dict(self.boundary or {})

    def release_for_finish(self) -> bool:
        """An operator's finish releases a held boundary (idle or round): research is closing, not waiting.

        The layer above may release the same boundary afterwards; that second
        release is answered as already done (:meth:`release`), not refused.
        """
        with self._cond:
            boundary = self.boundary
            if boundary is None or boundary["state"] != "held":
                return False
            kind = boundary.get("kind", "round")
            if kind not in {"idle", "round"}:
                return False
            self.boundary = {**boundary, "state": "released", "released_at": _now(),
                             "released_by": "operator_finish", "notice": "operator finish", "harness": None,
                             "loop": None, "observation": None}
            self.released_seq = max(self.released_seq, int(boundary.get("seq") or 0))
            if kind == "round":
                self.released_round = max(self.released_round, int(boundary.get("round") or 0))
            self._cond.notify_all()
        self.host.trajectory_journal().append("layer_boundary_released", round=boundary["round"],
                                              seq=boundary.get("seq"), kind=kind, released_by="operator_finish")
        return True

    def release_for_progress(self) -> bool:
        """The Agent submitted while an idle boundary was held: that is what the boundary waited for.

        Released here, as by an operator's finish; the layer above's release
        that follows is answered as already done, and its message is moot.
        """
        with self._cond:
            boundary = self.boundary
            if boundary is None or boundary.get("kind") != "idle" or boundary["state"] != "held":
                return False
            self.boundary = {**boundary, "state": "released", "released_at": _now(),
                             "released_by": "progress", "notice": "", "harness": None,
                             "loop": None, "observation": None}
            self.released_seq = boundary["seq"]
            self._cond.notify_all()
        self.host.trajectory_journal().append("layer_boundary_released", round=boundary["round"],
                                              seq=boundary["seq"], kind="idle", released_by="progress")
        return True

    def withdraw_idle(self, seq: int) -> bool:
        """This run takes back idle boundary ``seq`` it opened and nobody answered.

        Left held, it would block every later boundary of this run
        (:meth:`open_idle_boundary` returns None while one is held, and
        :meth:`open_boundary` hands it back instead of the next round). A
        release from above that comes after is answered as already done.
        """
        with self._cond:
            boundary = self.boundary
            if (boundary is None or boundary.get("kind") != "idle" or boundary["state"] != "held"
                    or boundary.get("seq") != seq):
                return False
            self.boundary = {**boundary, "state": "released", "released_at": _now(),
                             "released_by": "withdrawn", "notice": "", "harness": None,
                             "loop": None, "observation": None}
            self.released_seq = max(self.released_seq, seq)
            self._cond.notify_all()
        self.host.trajectory_journal().append("layer_boundary_released", round=boundary["round"],
                                              seq=seq, kind="idle", released_by="withdrawn")
        return True

    # -- the layer above
    def release(self, round_: int, notice: str | None, seq: int | None = None) -> dict:
        with self._cond:
            boundary = self.boundary
            if (boundary is not None and boundary["state"] == "released"
                    and boundary.get("released_by") in {"operator_finish", "progress", "withdrawn"}
                    and (boundary.get("seq") == seq if seq else boundary.get("round") == round_)):
                # The operator's finish, or the Agent's own submit, released it
                # first; nothing is lost by saying so, and a message written for
                # an Agent that has already moved on is moot.
                if boundary["released_by"] == "progress" and seq and str(notice or "").strip():
                    self.host.trajectory_journal().append("idle_message_moot", seq=seq)
                return {"released": round_, **({"seq": seq} if seq else {}), "already": boundary["released_by"]}
            if (boundary is None or boundary["state"] != "held"
                    or (boundary.get("seq") != seq if seq else boundary["round"] != round_)):
                raise LayerError("no held boundary for that round", "invalid")
            harness, loop = self._pending_harness, self._pending_loop
            observation = self._pending_observation
            self._pending_harness = self._pending_loop = self._pending_observation = None
            self.boundary = {**self.boundary, "state": "released", "released_at": _now(),
                             "notice": scrub(str(notice or ""))[:20000], "harness": harness,
                             "loop": loop, "observation": observation}
            self.released_seq = max(self.released_seq, int(self.boundary.get("seq") or 0))
            kind = self.boundary.get("kind", "round")
            if kind == "round":
                self.released_round = round_
            # The layer has read them and is answering now; what the next
            # boundary carries is what happened after this one.
            self.refusals = []
            if kind == "idle" and self.on_idle_release is not None:
                # Kept before anyone waiting on this release wakes: a held
                # ``eval.status`` answers as soon as it does, with the message.
                self.on_idle_release(dict(self.boundary))
            self._cond.notify_all()
        self.host.trajectory_journal().append("layer_boundary_released", round=round_,
                                              seq=self.released_seq, kind=kind,
                                              harness_version=(harness or {}).get("version"),
                                              loop_version=(loop or {}).get("version"))
        return {"released": round_, **({"seq": self.released_seq} if kind == "idle" else {})}

    def apply_harness(self, path: str, version: str, note: str, *, reset_session: bool = False) -> dict:
        source = Path(path)
        if not source.is_absolute() or not source.is_dir():
            raise LayerError("a harness version is a directory the layer above recorded", "invalid")
        with self._cond:
            if self.boundary is None or self.boundary["state"] != "held":
                raise LayerError("a harness is installed only while this layer holds at a boundary", "policy")
        try:
            files = self.profile.install(source, version)
        except ValueError as error:
            raise LayerError("harness rejected: " + str(error), "invalid") from None
        record = {"version": version, "note": scrub(str(note))[:4000], "files": files,
                  "agents_md": (source / "AGENTS.md").read_text(encoding="utf-8")[:NOTICE_HARNESS_CHARS]}
        if reset_session:
            record["reset_session"] = True
        with self._cond:
            self._pending_harness = record
        self.host.trajectory_journal().append("layer_harness_installed", version=version, files=files,
                                              source="layer_above", reset_session=bool(reset_session))
        return {"installed": version, "files": files}

    def apply_loop(self, raw: Mapping, version: str, note: str, author: str = "layer_above") -> dict:
        """The loop the layer above gives this run for the round after this one.

        Checked exactly as a run configuration's own loop is checked at launch
        -- ``parse_declared_loop`` then ``require_total`` -- because the
        standard for a loop handed down at a boundary is the standard for a
        loop declared at launch, neither looser nor stricter. That already
        refuses the things that would matter here: a structure that leaves any
        of the six positions unspoken, one that declares the framework's own
        evaluation position the Agent's, and one that says nothing happens
        where the billed evaluation happens.

        Installed only while this layer holds at a boundary -- the same rule
        and the same words as :meth:`apply_harness`, for a sharper reason: a
        loop replaced under a running lap would leave that lap's accounting
        describing a structure that no longer exists.
        """
        from multivac_rsi.loop_patch import PATCH_SCHEMA
        from multivac_rsi.loop_structure import parse_declared_loop, require_total
        with self._cond:
            if self.boundary is None or self.boundary["state"] != "held":
                raise LayerError(
                    "a loop is installed only while this layer holds at a boundary", "policy")
        try:
            structure = require_total(parse_declared_loop(dict(raw or {})),
                                      where="the loop from the layer above")
        except (ValueError, TypeError) as error:
            raise LayerError("loop rejected: " + str(error), "invalid") from None
        # A whole structure is the patch that replaces everything, written
        # against whatever this run holds now: commit_loop never named a base,
        # and a layer replacing the loop wholesale has nothing to merge with.
        patch = {"schema_version": PATCH_SCHEMA, "base_version": self._base_digest() or "sha256:none",
                 "ops": [{"op": "replace_structure", "structure": structure.to_dict()}]}
        record = self._install(patch, note=note, author=str(author or "layer_above"),
                               kind="replace", version=str(version), check_base=False,
                               label="loop rejected")
        return {"installed": str(version), "depth": record["depth"]}

    def _base_digest(self) -> str | None:
        view = self._structure_view()
        return view["digest"] if view else None

    def apply_patch(self, patch: Mapping, note: str, author: str = "layer_above") -> dict:
        """A typed edit of this run's loop, applied at the round after this one.

        The same rule as :meth:`apply_loop` -- only while held -- and the same
        checks on the *result*, plus the one a whole structure did not need:
        ``base_version`` must be the structure this run is walking (or has
        pending from an earlier commit at this boundary). Anything else is
        refused as ``conflict`` and nothing changes, so the run goes on with
        what it had and the author gets the digest to write against.
        """
        with self._cond:
            if self.boundary is None or self.boundary["state"] != "held":
                raise LayerError(
                    "a loop patch is applied only while this layer holds at a boundary", "policy")
        from multivac_rsi.loop_patch import LoopPatchError, is_channel_patch, read_patch
        try:
            channel = is_channel_patch(read_patch(dict(patch or {})))
        except LoopPatchError:
            channel = False  # refused below, with the loop patch's own record
        if channel:
            return self.apply_channel_patch(patch, note, author)
        if self.structure_chain is None:
            raise LayerError("this run walks no configured loop, so there is no structure to patch",
                             "not_configured")
        record = self._install(dict(patch or {}), note=note, author=str(author or "layer_above"),
                               kind="patch", version="", check_base=True, label="patch rejected")
        return {"installed": record["version"], "digest": record["digest"],
                "base_version": record["base_version"], "next_version": record.get("next_version"),
                "ops": record["ops"], "depth": record["depth"], "loop": record["loop"]}

    def apply_channel_patch(self, patch: Mapping, note: str, author: str) -> dict:
        """A ``define_channel`` patch from the layer above: a channel for this run's Agent.

        Installed by the run's :class:`~multivac_rsi.observation.derived.DerivedChannels`
        under the rule every author meets there (inputs in this Agent's visible
        set, the script reviewed, a new plan version) plus the layered one: the
        author is ``L<k>`` and this run is a strictly lower layer.
        """
        import re
        from multivac_rsi.observation.derived import DerivedChannelError
        derived = self.observation
        if derived is None:
            raise LayerError("this run's Agent observes no declared channel, so it has no observation plan to "
                             "derive a channel from", "not_configured")
        match = re.fullmatch(r"L(\d+)", str(author or ""))
        if match is None:
            raise LayerError("a channel patch from above names its author layer as L<k>", "invalid")
        round_ = (self.boundary or {}).get("round")
        try:
            result = derived.install(dict(patch or {}), author=str(author), author_layer=int(match.group(1)),
                                     round_=round_, note=note)
        except DerivedChannelError as error:
            raise LayerError("channel patch rejected: " + scrub(str(error))[:1500], error.code) from None
        with self._cond:
            self._pending_observation = {"version": result.get("version"), "digest": result.get("digest"),
                                         "channels": result.get("channels"), "note": scrub(str(note))[:4000]}
        return {**result, "kind": "observation"}

    def _install(self, patch: Mapping, *, note: str, author: str, kind: str, version: str,
                 check_base: bool, label: str) -> dict:
        """Apply ``patch`` to what this run holds, check the result, and hold it pending."""
        from multivac_rsi.loop_patch import (LoopPatchError, apply_patch, check_committed, digest,
                                        last_upper_write_round, ops_text, read_patch,
                                        starvation_refusal)
        from multivac_rsi.loop_structure import LoopStructure
        round_ = (self.boundary or {}).get("round")
        journal = self.host.trajectory_journal()
        chain = self.structure_chain
        base = None
        try:
            if self._write_gap is not None:
                # A cycle installed while this boundary is held takes effect at
                # the next one (the layer below reads the release inside its own
                # lap, which is the one-round delay), so that is the boundary
                # the bound is about. Refused here as well as there, so the
                # layer above hears it in its own reply rather than from a round
                # it has stopped watching.
                starved = starvation_refusal(last_upper_write_round(chain), self._write_gap,
                                             (round_ or 0) + 1)
                if starved is not None:
                    raise LoopPatchError(starved, code="starved")
            patch = read_patch(patch)
            with self._cond:
                pending = self._pending_loop
            current = chain.current() if chain is not None else None
            if pending is not None:
                base_structure = LoopStructure.from_dict(dict(pending["loop"]))
                base = pending.get("digest") or digest(base_structure)
            elif current is not None:
                base_structure = chain.structure(current["version"])
                base = current["digest"]
            else:
                base_structure = LoopStructure()
            if check_base and patch["base_version"] != base:
                raise LoopPatchError(
                    f"this patch was written against {patch['base_version']}, and the loop here is "
                    f"{base}" + (" (a patch committed at this boundary is pending)" if pending else "")
                    + "; nothing was changed. Read the current structure with `multivac-rsi layer status` "
                    "and write the patch against its digest", code="conflict")
            result = apply_patch(base_structure, patch, define=self._define)
            # A definition is known when this patch defines it, a patch already
            # pending at this boundary did, or the run's store holds it.
            known = {**dict((pending or {}).get("definitions") or {}), **dict(result.definitions)}
            check_committed(result.structure, stacked=self._stacked,
                            package_root=self.package_root,
                            resolve=self.package_root is not None, allowed=self.allowed,
                            definitions=self._lookup(known))
            # The host's own rule, last, on the structure that would be installed.
            # Here rather than at the boundary that applies it, so the layer that
            # wrote this hears the refusal in its own gate reply rather than from a
            # round it has stopped watching.
            if self._structure_check is not None:
                self._structure_check(base_structure, result.structure, patch["ops"])
        except LoopPatchError as error:
            journal.append("loop_patch_refused", round=round_, author=author, kind=kind,
                           op_index=error.op_index, code=error.code,
                           reason=scrub(error.describe())[:600])
            raise LayerError(f"{label}: " + scrub(error.describe())[:1500], error.code) from None
        except (ValueError, TypeError, OSError) as error:
            journal.append("loop_patch_refused", round=round_, author=author, kind=kind,
                           op_index=None, code="invalid", reason=scrub(str(error))[:600])
            raise LayerError(f"{label}: " + scrub(str(error))[:1500], "invalid") from None
        structure = result.structure
        record = {"version": version or (chain.next_version() if chain is not None else ""),
                  "note": scrub(str(note))[:4000], "loop": structure.to_dict(), "kind": kind,
                  "author": author, "patch": patch if kind == "patch" else None,
                  "base_version": base, "digest": digest(structure), "ops": result.ops,
                  "depth": structure.depth, "definitions": known}
        if chain is not None:
            record["next_version"] = chain.next_version()
        with self._cond:
            self._pending_loop = record
        journal.append("layer_loop_installed", version=record["version"], depth=structure.depth,
                       source="layer_above", kind=kind, digest=record["digest"],
                       base_version=base, ops=ops_text(result.ops) if kind == "patch" else None)
        return record

    def _lookup(self, known: Mapping):
        """``ref -> definition``: what this boundary defined, then the run's store."""
        from multivac_rsi.op_definitions import OpDefError
        store = self.opdefs

        def lookup(ref):
            if ref in known:
                return known[ref]
            if store is None:
                raise OpDefError(f"no op definition {ref} is known to this run")
            return store.get(ref)
        return lookup

    def finish(self, result: Mapping) -> None:
        with self._cond:
            self.finished = dict(result)
            self._cond.notify_all()


class BaseLayerAction:
    """Gate operations of the base task run (L0) in a stack.

    The runner reports each turn end; after a newly completed round it holds
    until the layer above releases the round. A new round cannot start while a
    completed round waits for that review.

    The idle count (``multivac_rsi.idle_boundary``) is fed from three places,
    because one DSH turn can hold a whole session: every ``eval.*`` gate call
    (:meth:`after_eval`), the runner's turn ends, and -- when ``clock_s`` is
    given -- a clock that looks every ``clock_s`` seconds, for an Agent that
    waits without calling anything. All of them read the broker's in-memory
    counts (``EvalBroker.idle_marks``), never a backend query.
    """

    OPERATIONS = gate_ops.LAYER_BASE
    MESSAGES_FILE = ("control", "idle_messages.json")
    PENDING_RESET_FILE = ("control", "layer_pending_reset.json")

    def __init__(self, link: LayerLink, host, *, clock_s: float | None = None,
                 long_poll_s: float = IDLE_LONG_POLL_S):
        self.link, self.host = link, host
        self._tracker = None
        self._tracker_ready = False
        #: One lock for opening an idle boundary and for the message file: the
        #: gate's threads, the clock and the runner all reach them.
        self._lock = threading.RLock()
        #: The message file's own lock. The link calls :meth:`_keep_message`
        #: holding its condition, and ``_idle`` takes that condition holding
        #: ``_lock``, so the file must not need ``_lock``.
        self._messages_lock = threading.Lock()
        self.clock_s, self.long_poll_s = clock_s, long_poll_s
        self._clock_thread: threading.Thread | None = None
        self._closed = threading.Event()
        #: The marks the last ``eval.status`` reply was built on, for the
        #: unchanged-status long poll (review of rev 6, point 8).
        self._last_status_marks: dict | None = None
        #: When an evaluation's state was last refreshed through the backend:
        #: by the Agent's own status calls, or by the clock (review of rev 6.1, A).
        self._last_refresh = time.monotonic()
        self._plateau_journaled = False
        link.on_idle_release = self._keep_message
        link.since_best_source = self._since_best
        link.best_candidate_weights_source = self._best_candidate_weights
        link.active_evaluations_source = self._active_evaluations

    def _idle_tracker(self):
        """The base run's :class:`~multivac_rsi.idle_boundary.IdleTracker`, or None when its policy has no idle bound."""
        if self._tracker_ready:
            return self._tracker
        broker = self.host.evaluation_session()
        if broker is None:
            return None
        with self._lock:
            if self._tracker_ready:
                return self._tracker
            stop = getattr(broker, "iteration_stop", None)
            bound = stop.idle_bound() if hasattr(stop, "idle_bound") else None
            if bound is not None:
                from multivac_rsi.idle_boundary import STATE_FILE, IdleTracker
                self._tracker = IdleTracker(bound, Path(self.host.run_dir).joinpath(*STATE_FILE))
                if self._tracker.restored:
                    self.host.trajectory_journal().append("idle_state_restored", **self._tracker.state())
                self.link.boundary_seq = max(self.link.boundary_seq, int(self._tracker_seq() or 0))
            self._tracker_ready = True
        if self._tracker is not None and self.clock_s and self._clock_thread is None:
            self._clock_thread = threading.Thread(target=self._clock, name="idle-clock", daemon=True)
            self._clock_thread.start()
        return self._tracker

    #: How long the clock lets a running evaluation go unrefreshed: the
    #: broker finalizes one only inside a status read, so an Agent that
    #: submits and then sleeps would read as running forever.
    REFRESH_AFTER_S = 300.0

    def _refresh_if_stale(self) -> None:
        if time.monotonic() - self._last_refresh < self.REFRESH_AFTER_S:
            return
        status = self._marks_status()
        if not status or not ((status.get("submissions") or {}).get("running")):
            return
        broker = self.host.evaluation_session()
        self._last_refresh = time.monotonic()
        broker.iteration_status()

    def _clock(self) -> None:
        while not self._closed.wait(self.clock_s):
            if self.link.finished is not None:
                return
            try:
                self._refresh_if_stale()
                self._idle(None, counts=False)
            except Exception as error:  # noqa: BLE001 - the clock keeps looking
                self.host.trajectory_journal().append("idle_clock_error", error_type=type(error).__name__)

    def _tracker_seq(self) -> int:
        try:
            raw = json.loads(Path(self.host.run_dir, "control", "idle_boundary_seq.json").read_text())
            return int(raw.get("seq") or 0)
        except (OSError, ValueError, AttributeError):
            return 0

    def _save_seq(self) -> None:
        try:
            path = Path(self.host.run_dir, "control", "idle_boundary_seq.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"seq": self.link.boundary_seq}))
        except OSError:
            pass

    def _agent_jobs(self) -> dict:
        active = finished = 0
        for name in ("training_action", "inference_action"):
            getter = getattr(self.host, name, None)
            action = getter() if callable(getter) else None
            activity = getattr(action, "activity", None)
            if callable(activity):
                try:
                    counts = activity()
                except Exception:  # noqa: BLE001 - an unreadable count is not a turn failure
                    continue
                active += int(counts.get("active") or 0)
                finished += int(counts.get("finished") or 0)
        return {"active": active, "finished": finished}

    def _marks_status(self) -> dict | None:
        """The counts the idle rule reads, from the broker's memory when it can say them."""
        broker = self.host.evaluation_session()
        if broker is None:
            return None
        read = getattr(broker, "idle_marks", None)
        try:
            return dict(read() if callable(read) else broker.iteration_status())
        except Exception:  # noqa: BLE001 - the count waits for a readable status
            return None

    def _best_candidate_weights(self) -> Mapping | None:
        broker = self.host.evaluation_session()
        fn = getattr(broker, "best_candidate_weights", None)
        return fn() if callable(fn) else None

    def _active_evaluations(self) -> int:
        broker = self.host.evaluation_session()
        fn = getattr(broker, "active_evaluations", None)
        if not callable(fn):
            return 0
        return int(fn())

    def _since_best(self) -> dict | None:
        broker = self.host.evaluation_session()
        read = getattr(broker, "rounds_since_best", None)
        return read() if callable(read) else None

    def _workspace_root(self) -> Path | None:
        root = getattr(self.host, "workspace", None)
        if root is not None:
            return Path(root)
        broker = self.host.evaluation_session()
        workroot = getattr(broker, "workroot", None) if broker is not None else None
        return Path(workroot) if workroot is not None else None

    def _observe_progress(self) -> None:
        """Feed the idle count a turn that opens a round boundary; its verdict is moot."""
        tracker = self._idle_tracker()
        status = self._marks_status()
        if tracker is None or status is None:
            return
        tracker.observe(
            status,
            jobs=self._agent_jobs(),
            marker=self._marker(),
            workspace_fingerprint=_workspace_fingerprint(self._workspace_root()),
        )

    def _marker(self) -> list:
        """What the layer above last handed down to this run: its harness and loop versions."""
        structure = self.link.structure_chain.current() if self.link.structure_chain is not None else None
        return [self.link.profile.version, (structure or {}).get("version")]

    def _held(self) -> dict | None:
        boundary = self.link.boundary
        return dict(boundary) if boundary and boundary["state"] == "held" else None

    def _idle(self, stated, *, counts: bool = True) -> dict | None:
        """One observation with no round to review: idle, plateau, or nothing."""
        tracker = self._idle_tracker()
        if tracker is None:
            return None
        with self._lock:
            if self._held() is not None:
                # Under review already: the next window starts at its release.
                return None
            status = self._marks_status()
            if status is None or status.get("finish_requested") or status.get("selected_attempt_id"):
                return None
            if int(status.get("completed_attempts") or 0) > self.link.released_round:
                # A finished round is already pending review; never mask it with an idle boundary.
                return None
            fp = _workspace_fingerprint(self._workspace_root()) if counts else None
            verdict = tracker.observe(
                status,
                jobs=self._agent_jobs(),
                marker=self._marker(),
                counts=counts,
                workspace_fingerprint=fp,
            )
            if verdict["verdict"] != "plateau":
                # Progress after a plateau starts it over: the next one is journaled again.
                self._plateau_journaled = False
            if verdict["verdict"] == "plateau":
                if not self._plateau_journaled:
                    # Once: under ``end`` every clock tick and gate call after
                    # it says plateau again until the turn ends the session.
                    self._plateau_journaled = True
                    self.host.trajectory_journal().append("idle_plateau", **verdict["facts"])
                return {"hold": False, "end": "plateau", "idle": verdict["facts"]}
            if verdict["verdict"] != "idle":
                return None
            facts = dict(verdict["facts"])
            try:
                since = self._since_best()
            except Exception:  # noqa: BLE001 - a fact the report can do without
                since = None
            if since:
                facts.update(since)
            boundary = self.link.open_idle_boundary(facts, stated)
            if boundary is None:
                return None
            self._save_seq()
            return {"hold": True, "round": boundary["round"], "seq": boundary["seq"], "kind": "idle"}

    # -- the message from above, until one reply has carried it
    def _messages_path(self) -> Path:
        return Path(self.host.run_dir).joinpath(*self.MESSAGES_FILE)

    def _read_messages(self) -> dict:
        try:
            raw = json.loads(self._messages_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write_messages(self, messages: Mapping) -> None:
        path = self._messages_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(messages, indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            pass

    def _pending_reset_path(self) -> Path:
        return Path(self.host.run_dir).joinpath(*self.PENDING_RESET_FILE)

    @staticmethod
    def _is_unsafe_reset_path(path: Path) -> bool:
        try:
            if path.is_symlink() or path.parent.is_symlink():
                return True
            is_junction = getattr(path, "is_junction", None)
            if callable(is_junction) and is_junction():
                return True
            parent_junction = getattr(path.parent, "is_junction", None)
            if callable(parent_junction) and parent_junction():
                return True
        except OSError:
            return True
        return False

    def _read_pending_reset_unlocked(self) -> dict | None:
        path = self._pending_reset_path()
        if self._is_unsafe_reset_path(path):
            return None
        try:
            if not path.is_file():
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    def _peek_pending_reset(self) -> dict | None:
        with self._messages_lock:
            return self._read_pending_reset_unlocked()

    def _record_pending_reset(self, released: Mapping, notice: str) -> None:
        record = {
            "seq": released.get("seq"),
            "round": int(released.get("round") or 0),
            "version": (released.get("harness") or {}).get("version"),
            "notice": str(notice or ""),
            "at": _now(),
        }
        path = self._pending_reset_path()
        tmp = path.with_suffix(".tmp")
        with self._messages_lock:
            try:
                if self._is_unsafe_reset_path(path) or self._is_unsafe_reset_path(tmp):
                    return
                path.parent.mkdir(parents=True, exist_ok=True)
                if self._is_unsafe_reset_path(path) or self._is_unsafe_reset_path(tmp):
                    return
                tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
                tmp.replace(path)
            except OSError:
                pass

    def _take_pending_reset(self) -> dict | None:
        path = self._pending_reset_path()
        with self._messages_lock:
            record = self._read_pending_reset_unlocked()
            if record is None:
                return None
            if not self._is_unsafe_reset_path(path):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            return record

    def _ack_pending_reset_seq(self, pending: Mapping | None) -> None:
        if not pending or pending.get("seq") is None:
            return
        key = str(pending["seq"])
        with self._messages_lock:
            messages = self._read_messages()
            row = messages.get(key)
            if isinstance(row, dict) and not row.get("delivered"):
                row["delivered"] = True
                self._write_messages(messages)

    def _keep_message(self, released: Mapping) -> None:
        """An idle boundary was released from above: keep what it says until a reply carries it.

        Called by the link holding its condition, so it takes neither ``_lock``
        nor builds the tracker: an idle boundary exists only once the tracker does.
        """
        tracker = self._tracker
        if tracker is not None:
            # The next window starts at the release, whatever was handed down;
            # a changed version is also a hand-down (``hand_down``).
            if not tracker.hand_down(self._marker()):
                tracker.restart_window("released")
        text = base_notice(released)
        reset_session = bool((released.get("harness") or {}).get("reset_session"))
        if reset_session:
            self._record_pending_reset(released, text)
        if not text.strip():
            return
        with self._messages_lock:
            messages = self._read_messages()
            messages[str(released.get("seq"))] = {"text": text, "delivered": False, "at": _now()}
            self._write_messages(messages)

    def _take_messages_with_keys(
        self, seq: int | None = None, *, mark: bool = True
    ) -> tuple[str, list[str]] | None:
        with self._messages_lock:
            messages = self._read_messages()
            keys = sorted((key for key, row in messages.items() if isinstance(row, dict)
                           and not row.get("delivered") and (seq is None or key == str(seq))), key=int)
            if not keys:
                return None
            text = "\n\n".join(str(messages[key].get("text") or "") for key in keys)
            if mark:
                for key in keys:
                    messages[key]["delivered"] = True
                self._write_messages(messages)
            return text, [str(key) for key in keys]

    def _take_all_messages_with_keys(self) -> tuple[str, list[str]] | None:
        return self._take_messages_with_keys(mark=True)

    def _take_message(self, seq: int | None = None, *, mark: bool = True) -> tuple[str, list] | str | None:
        """The undelivered messages (all, or boundary ``seq``'s).

        Marked delivered as they are taken; with ``mark=False`` they are only
        read, and the keys come back for :meth:`_mark_delivered` once the reply
        carrying them has been written (review of rev 6.1, C).
        """
        taken = self._take_messages_with_keys(seq=seq, mark=mark)
        if taken is None:
            return None
        return taken if not mark else taken[0]

    def _mark_delivered(self, keys: list) -> None:
        with self._messages_lock:
            messages = self._read_messages()
            for key in keys:
                if isinstance(messages.get(key), dict):
                    messages[key]["delivered"] = True
            self._write_messages(messages)

    def ack_messages(self, ids: list) -> list:
        """The Agent printed these messages (``layer.ack``): mark them delivered."""
        with self._messages_lock:
            messages = self._read_messages()
            known = [key for key in ids if isinstance(messages.get(key), dict)
                     and not messages[key].get("delivered")]
        if known:
            self._mark_delivered(known)
            self.host.trajectory_journal().append("layer_message_acknowledged", ids=known)
        return known

    def _has_message(self) -> bool:
        return any(isinstance(row, dict) and not row.get("delivered") for row in self._read_messages().values())

    # -- the gate's eval calls
    def before_eval(self, op: str, req: Mapping | None = None) -> None:
        """Hold an ``eval.status`` a while when nothing can change soon; never any other call.

        Bounded by ``long_poll_s``, under the eval CLI's 120 s timeout: a call
        held until the layer above answers would time out at the client and
        its reply would reach no one.
        """
        if op != "eval.status" or not self.long_poll_s:
            return
        bound = self.long_poll_s
        client = (req or {}).get("timeout_s")
        if isinstance(client, (int, float)) and not isinstance(client, bool):
            # Never past the client's own wait, with a margin to write the reply.
            bound = min(bound, float(client) - 10.0)
        if bound <= 0:
            return
        try:
            tracker = self._idle_tracker()
            if tracker is None or self._has_message() or self._peek_pending_reset() is not None:
                return
            held = self._held()
            if held is not None and held.get("kind") == "idle":
                self.link.wait_release(int(held.get("round") or 0), bound, seq=int(held["seq"]))
                return
            if held is not None or self._last_status_marks is None:
                return
            deadline = time.monotonic() + bound
            while time.monotonic() < deadline and not self._closed.is_set():
                status = self._marks_status()
                if status is None:
                    return
                from multivac_rsi.idle_boundary import progress_marks
                marks = progress_marks(status, self._agent_jobs())
                if (marks != self._last_status_marks or marks["accepted"] == 0 or marks["running"]
                        or marks["jobs_active"] or status.get("finish_requested")
                        or self._held() is not None or self._has_message()
                        or self._peek_pending_reset() is not None):
                    return
                time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
        except Exception as error:  # noqa: BLE001 - a hold is a courtesy; the call goes on
            self.host.trajectory_journal().append("idle_long_poll_error", error_type=type(error).__name__)

    def after_eval(self, op: str, reply: dict) -> dict:
        """Observe the call, close an idle boundary a submit answered, and carry any message from above."""
        try:
            tracker = self._idle_tracker()
            if tracker is None or not isinstance(reply, dict) or not reply.get("ok"):
                return reply
            held = self._held()
            if op == "eval.submit_attempt" and held is not None and held.get("kind") == "idle":
                status = self._marks_status() or {}
                from multivac_rsi.idle_boundary import progress_marks
                if progress_marks(status, self._agent_jobs())["accepted"] > int(
                        (held.get("idle") or {}).get("accepted_submits") or 0):
                    self.link.release_for_progress()
            if op in {"eval.status", "eval.attempt_status"}:
                # Both refresh the broker's evaluations through the backend.
                self._last_refresh = time.monotonic()
            self._idle(None)
            extra: dict[str, Any] = {}
            taken = self._take_message(mark=False)
            if taken:
                text, keys = taken
                extra["message_from_layer_above"] = text
                # Delivered when the Agent says it printed them (``layer.ack``
                # with these ids), not when the reply is written: the relay
                # takes a reply whose client already gave up (Q8 A). Until
                # then they ride on the next reply too.
                extra["layer_message_ids"] = list(keys)
            review = self.review_status()
            if review is not None:
                extra["layer_above"] = review
            if op == "eval.status":
                status = self._marks_status()
                if status is not None:
                    from multivac_rsi.idle_boundary import progress_marks
                    self._last_status_marks = progress_marks(status, self._agent_jobs())
            hook = extra.pop(AFTER_SEND, None)
            if extra and isinstance(reply.get("result"), dict):
                reply = {**reply, "result": {**reply["result"], **extra}}
            elif extra:
                reply = {**reply, **extra}
            return {**reply, AFTER_SEND: hook} if hook is not None else reply
        except Exception as error:  # noqa: BLE001 - the Agent's reply outranks the count
            self.host.trajectory_journal().append("idle_observe_error", error_type=type(error).__name__)
            return reply

    def review_status(self) -> dict | None:
        """Read-only view of any held or pending layer review boundary."""
        held = self._held()
        completed, last = self._completed()
        if (held is not None and held.get("kind") == "round") or (
            completed > self.link.released_round and not last
        ):
            info: dict[str, Any] = {
                "state": "reviewing",
                "kind": "round",
                "round": held["round"] if held is not None and held.get("kind") == "round" else completed,
                "note": (
                    "the layer above is reviewing your finished round; submissions are blocked "
                    "until the review completes — end this turn now (write .rsi/agent_next.json) "
                    "and wait for the review"
                ),
            }
            if held is not None and held.get("kind") == "round" and held.get("seq") is not None:
                info["seq"] = held["seq"]
            return info
        if held is not None and held.get("kind") == "idle":
            return {
                "state": "reviewing",
                "seq": held["seq"],
                "kind": "idle",
                "note": (
                    "you had stopped making progress, so the layer above is reviewing your run; "
                    "nothing changes until the review completes — end this turn now and wait for the review"
                ),
            }
        pending = self._peek_pending_reset()
        if pending is not None:
            info = {
                "state": "reset_pending",
                "note": (
                    "the layer above committed a new harness and requested a fresh session — "
                    "end this turn now (write .rsi/agent_next.json) so the fresh session can start"
                ),
            }
            if pending.get("seq") is not None:
                info["seq"] = pending["seq"]
            if pending.get("version"):
                info["version"] = pending["version"]
            return info
        return None

    def _completed(self) -> tuple[int, bool]:
        """Finished evaluations, and whether the stop policy admits no further one."""
        broker = self.host.evaluation_session()
        if broker is None:
            return 0, False
        status = broker.iteration_status()
        completed = int(status.get("completed_attempts") or 0)
        stop = status.get("iteration_stop") or {}
        maximum = stop.get("max_attempts") if stop.get("mode") in {"attempts", "score"} else None
        target = bool(status.get("target_attempt_id")) and completed >= int(stop.get("min_attempts") or 1)
        return completed, target or (maximum is not None and completed >= maximum)

    def check_round_start(self, op: str) -> None:
        if op not in ROUND_START_OPS:
            return
        completed, _ = self._completed()
        if completed > self.link.released_round:
            raise LayerError(
                "the layers above review each finished round before the next one starts "
                "(no candidate was claimed or queued); end this turn now (write .rsi/agent_next.json "
                "with your next step) and resubmit after the review completes",
                "layer_review",
            )

    def describe(self):
        return {"role": "base", "operations": list(self.OPERATIONS), "index": 0}

    def close(self):
        self._closed.set()

    def open_ssh_tunnel(self, payload):
        raise LayerError("the base task has no lower layer", "not_configured")

    def call(self, op: str, payload: Mapping) -> Any:
        if op == "describe":
            return self.describe()
        if op == "status":
            return self.link.status()
        if op == "turn_end":
            # Before any boundary opens: a revived run's numbering carries on.
            self._idle_tracker()
            completed, last = self._completed()
            if completed > self.link.released_round and not last:
                opened = self.link.open_boundary(completed)
                if opened.get("kind") != "idle":
                    # The finished round is progress: the idle count starts from this turn.
                    self._observe_progress()
                self._save_seq()
                return _hold_reply(opened)
            boundary = self.link.boundary
            if boundary and boundary["state"] == "held":
                return _hold_reply(boundary)
            stated = payload.get("stated") if isinstance(payload, Mapping) else None
            idle_reply = self._idle(stated)
            if idle_reply is not None:
                return idle_reply
            pending = self._take_pending_reset()
            if pending is not None:
                self._ack_pending_reset_seq(pending)
            idle_taken = self._take_all_messages_with_keys()
            idle_text = ""
            if idle_taken is not None:
                idle_text, idle_keys = idle_taken
                self.host.trajectory_journal().append(
                    "layer_idle_messages_delivered",
                    via="turn_end",
                    seqs=idle_keys,
                )
            if pending is not None:
                pending_notice = str(pending.get("notice") or "")
                if idle_text.strip() and pending_notice.strip():
                    pending_seq = pending.get("seq")
                    try:
                        max_idle_seq = max(int(k) for k in idle_taken[1]) if idle_taken else -1
                        pending_first = pending_seq is not None and int(pending_seq) < max_idle_seq
                    except (TypeError, ValueError):
                        pending_first = False
                    combined = (
                        f"{pending_notice}\n\n{idle_text}"
                        if pending_first
                        else f"{idle_text}\n\n{pending_notice}"
                    )
                else:
                    combined = idle_text if idle_text.strip() else pending_notice
                self.host.trajectory_journal().append(
                    "layer_pending_reset_delivered",
                    via="turn_end",
                    seq=pending.get("seq"),
                    version=pending.get("version"),
                )
                return {
                    "hold": False,
                    "reset_session": True,
                    "notice": combined,
                }
            if idle_taken is not None and idle_text.strip():
                return {"hold": False, "notice": idle_text}
            return {"hold": False}
        if op == "resume":
            round_ = int(payload.get("round") or 0)
            seq = payload.get("seq")
            seq = int(seq) if isinstance(seq, int) and not isinstance(seq, bool) and seq > 0 else None
            broker = self.host.evaluation_session()
            finish = getattr(broker, "finish_request", None)
            if callable(finish) and finish() is not None:
                self.link.release_for_finish()
            released = self.link.wait_release(round_, min(float(payload.get("timeout") or 30), _POLL_CAP_S),
                                              seq=seq)
            named = {"seq": seq} if seq is not None else {}
            if released is None:
                return {"released": False, "round": round_, **named}
            tracker = self._idle_tracker()
            if tracker is not None:
                tracker.hand_down(self._marker())
            if seq is not None:
                # Kept by an idle release; whichever of a gate reply and this
                # resume comes first carries it, once. When seq is for an idle
                # release whose boundary later moved to a round boundary, still
                # deliver its kept idle message rather than the new round's state.
                taken = self._take_message(seq)
                if taken is not None or released.get("kind") == "idle":
                    notice = taken or ""
                else:
                    notice = base_notice(released)
            else:
                notice = base_notice(released)
            pending = self._take_pending_reset()
            if pending is not None:
                self._ack_pending_reset_seq(pending)
                pending_notice = str(pending.get("notice") or "")
                same_seq = (
                    pending.get("seq") is not None
                    and released.get("seq") is not None
                    and str(pending.get("seq")) == str(released.get("seq"))
                )
                if same_seq:
                    if not str(notice or "").strip() and pending_notice.strip():
                        notice = pending_notice
                elif pending_notice.strip():
                    notice = (pending_notice + "\n\n" + notice) if str(notice or "").strip() else pending_notice
                self.host.trajectory_journal().append(
                    "layer_pending_reset_delivered",
                    via="resume",
                    seq=pending.get("seq"),
                    version=pending.get("version"),
                )
            reset_session = bool((released.get("harness") or {}).get("reset_session")) or (pending is not None)
            reply = {"released": True, "round": round_, **named, "notice": notice}
            if reset_session:
                reply["reset_session"] = True
            return reply
        raise LayerError("unknown layer operation", "invalid")


_WORKSPACE_FP_SKIP_DIRS = frozenset({
    "eval", "layer", "harness", "mount_space", "adapters", "observations", ".git", "__pycache__",
})


def _workspace_fingerprint(workroot: Path | str | None, *, max_files: int = 2000) -> str | None:
    """Fast, bounded, symlink-safe digest of mutable files under ``workroot``."""
    if workroot is None:
        return None
    try:
        root = Path(workroot)
        if root.is_symlink() or not root.is_dir():
            return None
        digest = hashlib.sha256()
        count = 0
        stack = [root]
        while stack and count < max_files:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                return None
            subdirs = []
            for entry in entries:
                if (current == root and entry.name.startswith(".")) or entry.name in _WORKSPACE_FP_SKIP_DIRS:
                    continue
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        st = entry.stat(follow_symlinks=False)
                        rel = os.path.relpath(entry.path, root)
                        digest.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode("utf-8", "surrogateescape"))
                        count += 1
                        if count >= max_files:
                            break
                except OSError:
                    continue
            for sub in reversed(subdirs):
                stack.append(sub)
        return digest.hexdigest()[:16]
    except OSError:
        return None


def _hold_reply(boundary: Mapping) -> dict:
    reply = {"hold": True, "round": boundary["round"], "kind": boundary.get("kind", "round")}
    if "seq" in boundary and boundary["seq"] is not None:
        reply["seq"] = boundary["seq"]
    return reply


def base_notice(released: Mapping) -> str:
    """The platform notice the base Agent receives when its round is released."""
    harness = released.get("harness")
    parts = []
    observation = released.get("observation")
    if observation and observation.get("channels"):
        parts.append(f"[platform notice] The layer above defined derived observation channels for you: "
                     f"{', '.join(observation['channels'])} (plan {observation.get('version')}). Its note: "
                     f"{observation.get('note')}\nTheir files appear under observations/<id>/ in your workspace, "
                     "indexed in observations/index.json, once their transforms have run; `multivac-rsi observation "
                     "status` shows each one's state.")
    idle_release = released.get("kind") == "idle" and released.get("released_by") not in {"operator_finish",
                                                                                          "progress"}
    if idle_release:
        idle = released.get("idle") or {}
        if idle.get("on_exhausted") == "end":
            parts.append(f"[platform notice] You submitted nothing for {idle.get('idle_turns')} turns and "
                         f"{idle.get('idle_seconds')} s, so the layer above was woken to review your run "
                         f"(report {idle.get('reports')} of {idle.get('reports_allowed')}). After "
                         f"{idle.get('reports_allowed')} reports with no new submission the run ends as "
                         "'plateau' with your best-scored candidate measured. Waiting is not an end state: submit "
                         "an improving candidate, or select your final one.")
        else:
            # Runtime text, not a hashed template: what a release after an idle
            # report asks of the Agent (idle design rev 6 §2).
            parts.append(f"[platform notice] You had stopped making progress -- nothing submitted for "
                         f"{idle.get('idle_seconds')} s with nothing of yours running -- so the layer above "
                         f"reviewed your run (idle report {idle.get('reports')}). The run does not end because "
                         "you stopped. After this message, make a new attempt -- submit a new candidate -- "
                         "before you query status or ask to finish again.")
    if harness:
        parts.append(f"[platform notice] The layer above reviewed your round {released.get('round')} and updated "
                     f"your harness to {harness['version']}. Its note: {harness['note']}\n"
                     "The updated AGENTS.md replaces your earlier instructions from now on:\n\n"
                     + harness["agents_md"])
        skills = [name for name in harness.get("files", ()) if name.startswith("skills/")]
        if skills:
            parts.append("Updated skills: " + ", ".join(skills) + " (read them before relying on them).")
    if released.get("notice"):
        parts.append(("Message from the layer above: " if idle_release else "") + str(released["notice"]))
    return "\n\n".join(parts)


#: Issued by the runner process, which needs no shell -- so they say nothing
#: about whether the layer's own tooling works. Everything else does.
RUNNER_OPERATIONS = frozenset({"describe", "await", "turn_end"})


class LayerAction:
    """Gate operations of an upper layer: the Agent's ``multivac-rsi layer ...`` and its runner.

    An adapter and nothing more: every decision -- commit, pass, revert, the
    activation hand-over and the turn counting -- is the algorithm object's, and
    is delegated to the coordinator it bound. What this class implements itself
    is the read-only views of the runs below and the ssh grants into them, which
    are child-run and lease concerns.
    """

    OPERATIONS = gate_ops.LAYER_UPPER

    def __init__(self, coordinator):
        self.coordinator = coordinator

    def check_round_start(self, op: str) -> None:
        return None

    def describe(self):
        c = self.coordinator
        return {"role": "layer", "index": c.index, "lower": f"L{c.index - 1}", "operations": list(self.OPERATIONS),
                "lower_cycle": c.lower_cycle, "lower_ssh": c.lower_ssh, "propagate_up": c.propagate_up,
                "max_turns_per_activation": c.max_turns}

    def close(self):
        self.coordinator.close()

    def call(self, op: str, payload: Mapping) -> Any:
        c = self.coordinator
        if op == "describe":
            return self.describe()
        if op not in self.OPERATIONS:
            raise LayerError("unknown layer operation", "invalid")
        if op not in RUNNER_OPERATIONS:
            # One funnel for every ``layer.*`` call, so the count cannot drift
            # from the operations that exist: see
            # LayerCoordinator.note_agent_operation.
            c.note_agent_operation(op)
        if op == "await":
            return c.await_activation(float(payload.get("timeout") or 30))
        if op == "turn_end":
            return c.turn_end(answered=bool(payload.get("answered", True)),
                              error_kind=payload.get("error_kind"),
                              error=payload.get("error"))
        if op == "history":
            # Under the history lock, as every other snapshot is (LayerCoordinator._write_history): taken
            # without it, finished and activations could be read either side of one change.
            with c._history_lock:
                return c.history()
        if op == "status":
            return self._status()
        if op == "answer_proposal":
            return c.answer_proposal(str(payload.get("id") or ""),
                                     bool(payload.get("accept", False)),
                                     str(payload.get("message") or ""))
        if op == "propose":
            return c.propose_upward(str(payload.get("message") or ""), payload.get("patch") or {})
        if op == "upper":
            # The one operation that reads upward. Answered by the coordinator
            # because the top of the stack has no link to answer from, and the
            # top is not a second kind of thing: it returns the empty
            # projection with its own reason, not an error.
            return c.upper_view()
        if op == "commit":
            return c.commit(str(payload.get("message") or ""),
                            reset_session=bool(payload.get("reset_session", False)))
        if op == "commit_loop":
            return c.commit_loop(str(payload.get("message") or ""), payload.get("loop") or {})
        if op == "commit_patch":
            return c.commit_patch(str(payload.get("message") or ""), payload.get("patch") or {})
        if op == "pass":
            return c.pass_(str(payload.get("message") or ""))
        if op == "continue":
            return c.continue_(str(payload.get("message") or ""))
        if op == "revert":
            return c.revert(str(payload.get("version") or ""), str(payload.get("message") or ""))
        if op in {"ssh_grant", "ssh_revoke"}:
            return self._ssh(op, payload)
        return getattr(self, "_" + op)(dict(payload))

    def _status(self):
        c = self.coordinator
        child = c.service.get(c.lower_id)
        view = {"index": c.index, "lower": c.service.public(child), "handled_round": c.handled_round,
                "lower_version": (c.versions.current() or {}).get("version"), "finished": c.finished}
        if getattr(c, "lower_resumed", False):
            view["lower_resumed"] = True
        # What the layer below has asked of this one, if anything: carried in
        # status rather than behind an operation of its own, because an Agent
        # that reads its status is the one that would answer it.
        pending = getattr(c, "pending_proposal", None)
        view["proposal"] = ({"id": pending.get("id"), "proposer": pending.get("proposer"),
                             "ops": list(pending.get("ops") or ()), "note": pending.get("note"),
                             "collected_at_round": pending.get("collected_at_round")}
                            if pending else None)
        act = c.open_activation()
        view["open_activation"] = {k: v for k, v in act.items() if k != "brief"} if act else None
        if child.state == "running":
            try:
                view["live"] = c.service.control(child.id).call("status")
            except ChildRunError as error:
                view["live"] = {"unavailable": error.code}
        return view

    # -- views of lower layers (read-only)
    def _run_dir(self, payload) -> tuple[Path, Any]:
        c = self.coordinator
        child = c.service.get(c.lower_id)
        depth = payload.get("layer")
        target = c.index - 1 if depth in (None, "") else int(depth)
        if not 0 <= target < c.index:
            raise LayerError(f"layers below you are L0..L{c.index - 1}", "invalid")
        run = child.run_dir
        for _ in range(c.index - 1 - target):
            lower = self._lower_runs(run)
            if len(lower) != 1:
                raise LayerError("that layer has not started yet", "not_ready")
            run = lower[0]
        return run, child if target == c.index - 1 else None

    @staticmethod
    def _lower_runs(run: Path) -> list[Path]:
        if run.is_symlink():
            raise LayerError("children path crosses a link", "policy")
        children_dir = run / "children"
        if children_dir.is_symlink():
            raise LayerError("children path crosses a link", "policy")
        if not children_dir.is_dir():
            return []
        lower: list[Path] = []
        for child_dir in sorted(children_dir.iterdir()):
            if child_dir.is_symlink():
                raise LayerError("children path crosses a link", "policy")
            if not child_dir.is_dir():
                continue
            child_run = child_dir / "run"
            if child_run.is_symlink():
                raise LayerError("children path crosses a link", "policy")
            if child_run.is_dir():
                lower.append(child_run)
        return lower

    def _trajectory(self, payload):
        run, _ = self._run_dir(payload)
        after, limit = int(payload.get("after", 0)), min(int(payload.get("limit", 100)), 500)
        path = run / "monitor_trajectory.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        events = []
        for line in lines[after:after + limit]:
            try:
                events.append(json.loads(scrub(line)))
            except json.JSONDecodeError:
                continue
        return {"events": events, "next": after + len(lines[after:after + limit]), "total": len(lines)}

    def _trace(self, payload):
        import base64
        from multivac_rsi.child_runs import project_trace_line, retained_trace, _READ_LIMIT
        c = self.coordinator
        run, child = self._run_dir(payload)
        offset = int(payload.get("offset", 0))
        limit = min(int(payload.get("limit", _READ_LIMIT)), 1 << 20)
        if child is not None and child.state == "running":
            observed = c.service.control(child.id).call("trace", offset=offset, limit=limit)
            data, size, source = base64.b64decode(observed["data"]), observed["size"], "live"
        else:
            whole = retained_trace(run)
            if whole is None:
                return {"source": "none", "events": [], "next_offset": offset, "size": -1,
                        "hint": "a live trace is served for your direct lower layer only"}
            data, size, source = whole[offset:offset + limit], len(whole), "retained"
        cut = data[:data.rfind(b"\n") + 1]
        complete = scrub(cut.decode("utf-8", "replace"))
        result = {"source": source, "size": size, "next_offset": offset + len(cut)}
        if payload.get("raw"):
            result["text"] = complete
        else:
            max_chars = min(int(payload.get("max_chars", 2000)), 20000)
            result["events"] = [event for line in complete.splitlines()
                                if (event := project_trace_line(line, max_chars)) is not None]
        return result

    def _path(self, payload) -> Path:
        run, _ = self._run_dir(payload)
        mount = run / "rsi_mount.json"
        if not mount.is_file():
            raise LayerError("that layer's workspace is not bound yet", "not_ready")
        root = Path(json.loads(mount.read_text(encoding="utf-8"))["agent_root"]).resolve()
        relative = str(payload.get("path") or ".")
        if PurePosixPath(relative).is_absolute() or ".." in PurePosixPath(relative).parts:
            raise LayerError("paths are relative to that layer's workspace", "invalid")
        cursor = root
        for part in PurePosixPath(relative).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise LayerError("path crosses a link", "policy")
        if not cursor.resolve().is_relative_to(root):
            raise LayerError("path leaves that workspace", "policy")
        return cursor

    def _files(self, payload):
        path = self._path(payload)
        if not path.is_dir():
            raise LayerError("not a directory in that workspace", "invalid")
        entries = []
        try:
            items = sorted(path.iterdir())[:1000]
        except PermissionError:
            raise LayerError("directory is not readable", "policy") from None
        for item in items:
            try:
                info = item.lstat()
            except OSError:
                continue
            entries.append({"name": item.name, "size": info.st_size,
                            "type": "link" if item.is_symlink() else "dir" if item.is_dir() else "file"})
        return {"path": str(payload.get("path") or "."), "entries": entries}

    def _diff(self, payload):
        from multivac_rsi import round_diff
        run, _ = self._run_dir(payload)
        if (
            payload.get("layer") in (None, "")
            and not (run / "heval" / "frozen_candidates").is_dir()
            and self.coordinator.lower_is_layer
        ):
            for _ in range(max(0, self.coordinator.index - 1)):
                if (run / "heval" / "frozen_candidates").is_dir():
                    break
                lower = self._lower_runs(run)
                if len(lower) != 1:
                    raise LayerError("that layer has not started yet", "not_ready")
                run = lower[0]
        round_a = payload.get("round_a")
        round_b = payload.get("round_b")
        if round_a is None or round_b is None:
            raise LayerError("diff requires round_a and round_b", "invalid")
        raw_max_chars = payload.get("max_chars")
        try:
            max_chars = 32768 if raw_max_chars is None else int(raw_max_chars)
        except (TypeError, ValueError):
            raise LayerError("max_chars must be an integer", "invalid") from None
        try:
            return round_diff.diff_rounds(
                run,
                round_a,
                round_b,
                stat_only=bool(payload.get("stat", False)),
                max_chars=max_chars,
            )
        except FileNotFoundError as error:
            raise LayerError(str(error), "not_found") from None
        except PermissionError as error:
            raise LayerError(str(error), "policy") from None
        except ValueError as error:
            raise LayerError(str(error), "invalid") from None

    def _read(self, payload):
        from multivac_rsi.child_runs import _READ_LIMIT
        path = self._path(payload)
        if path.is_symlink() or not path.is_file():
            raise LayerError("not a file in that workspace", "invalid")
        offset, limit = int(payload.get("offset", 0)), min(int(payload.get("limit", 65536)), _READ_LIMIT)
        try:
            with path.open("rb") as stream:
                stream.seek(offset)
                data = stream.read(limit)
        except PermissionError:
            raise LayerError("file is not readable", "policy") from None
        return {"path": payload.get("path"), "offset": offset, "size": path.stat().st_size,
                "text": scrub(data.decode("utf-8", "replace"))}

    # -- ssh into the direct lower layer's units
    def _lower_control(self):
        c = self.coordinator
        if not c.lower_ssh:
            raise LayerError("this stack does not open the lower layer to ssh", "policy")
        return c.service.control(c.lower_id)

    def _ssh(self, op, payload):
        from multivac_rsi.child_runs import _note_kind
        c = self.coordinator
        if op == "ssh_grant":
            if callable(getattr(c, "mark_side_effect_mutated", None)):
                c.mark_side_effect_mutated()
            grant = self._lower_control().call("ssh_grant", lease=str(payload.get("lease") or ""),
                                               public_key=str(payload.get("public_key") or ""))
            c.host.ledger.record(_note_kind(), ref="layer:" + str(c.lower_id), charged=False, note="layer_ssh_grant",
                                 data={"lease": payload.get("lease"), "grant_id": grant.get("grant_id"),
                                       "key_sha256": grant.get("key_sha256")})
            return grant
        self._lower_control().call("ssh_revoke", lease=str(payload.get("lease") or ""),
                                   grant_id=str(payload.get("grant_id") or ""))
        c.host.ledger.record(_note_kind(), ref="layer:" + str(c.lower_id), charged=False, note="layer_ssh_revoke",
                             data={"lease": payload.get("lease"), "grant_id": payload.get("grant_id")})
        return {"revoked": True}

    def open_ssh_tunnel(self, payload):
        return self._lower_control().tunnel(str(payload.get("lease") or ""), str(payload.get("grant_id") or ""))


__all__ = [
    "AgentProfile",
    "BaseLayerAction",
    "LAYER_SCHEMA",
    "LayerAction",
    "LayerError",
    "LayerLink",
    "NOTICE_HARNESS_CHARS",
    "ROUND_START_OPS",
    "base_notice",
    "harness_files",
    "round_scores",
]
