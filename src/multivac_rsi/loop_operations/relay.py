"""A relay driver: an op-only layer that adopts a lower run and drives it for a while.

The fixture the driver lease (``multivac_rsi.child_runs``, "Owner and driver")
is proven with, and the shape a stack host's layers will have: a second
service that did not start the run below, adopts it through
:meth:`~multivac_rsi.child_runs.ChildRunService.adopt` (``ProcessCycle.start``
with ``adopt``), and drives it with its own token once the owner hands the
lease over.

It is a layer in the same sense as any other: its boundary is one lap of a
structure :func:`~multivac_rsi.loop_operations.stack.compile_stack` compiles,
walked on the loop runner. Its activation is ``never``, so the lap is
operations only -- observe the run below, the policy says no, nothing is
decided, the lower run is released (with the relay's token) and recorded.

Configured on a layer run as ``driver_relay: {take_round, return_round}``,
a test-fixture mode: at the ``take_round`` boundary the layer hands its lease
to the relay instead of releasing, the relay releases, and at the
``return_round`` boundary the relay hands it back before the layer decides
anything. It runs in the layer's own controller process, with its own
service, handle, token and heartbeat thread.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.loop_structure import LoopStructure

RELAY_SETTINGS = frozenset({"take_round", "return_round", "heartbeat_s"})


def check_relay(raw: Mapping[str, Any] | None) -> dict | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or set(raw) - RELAY_SETTINGS or {"take_round", "return_round"} - set(raw):
        raise ValueError("driver_relay takes take_round, return_round and optionally heartbeat_s")
    take, back = raw["take_round"], raw["return_round"]
    if type(take) is not int or type(back) is not int or take < 1 or back <= take:
        raise ValueError("driver_relay hands the lease over at take_round >= 1 and back at a later return_round")
    beat = raw.get("heartbeat_s", 10.0)
    if isinstance(beat, bool) or not isinstance(beat, (int, float)) or beat <= 0:
        raise ValueError("driver_relay.heartbeat_s must be positive")
    return {"take_round": take, "return_round": back, "heartbeat_s": float(beat)}


class _NoVersions:
    """The relay keeps no harness versions: it decides nothing."""

    def current(self):
        return None


class RelayStack:
    """The ``stack`` service of a relay layer (see the module docstring)."""

    label = "relay"

    def __init__(self, host, *, owner_service, child_id: str, declaration: LoopStructure, index: int,
                 take_round: int, return_round: int, heartbeat_s: float = 10.0, poll_s: float = 5.0,
                 adopter=None):
        from multivac_rsi.child_runs import ChildRunService
        from multivac_rsi.loop_operations.layer import level, nested_cycle
        from multivac_rsi.loop_operations.stack import (STACK_SERVICE, LowerRun, compile_stack,
                                                   process_newloop)
        from multivac_rsi.loop_runner import PROCESS_CYCLES, LoopRunner
        self.host = host
        self.take_round, self.return_round = int(take_round), int(return_round)
        self.heartbeat_s = float(heartbeat_s)
        self.service = adopter if adopter is not None else ChildRunService.adopter(
            host, label=self.label, poll_s=poll_s)
        own = level(index, {"activation": {"plugin": "never"}}, nested_cycle(declaration))
        self.executed = compile_stack(own, index=index, propagate_up=False)
        self.lower_run = LowerRun(self)
        self._adopt_from = owner_service
        self.lower_id = self.lower_run.start(adopt=owner_service.child_ref(child_id))["lower_id"]
        self.token = self.service.token_of(self.lower_id)
        self.runner = LoopRunner(self.executed, run_dir=host.run_dir,
                                 services={STACK_SERVICE: self,
                                           PROCESS_CYCLES: {process_newloop(self.executed).name: self.lower_run}})
        self.root = Path(host.run_dir) / "control/layer/relay"
        self.rounds: list = []
        self.lower_result = None
        self.versions = _NoVersions()
        self.abandoned = False
        self.drives = False
        self._released_round: int | None = None
        self._beating = threading.Event()
        self._closed = threading.Event()
        threading.Thread(target=self._heartbeat, daemon=True, name="relay-heartbeat").start()

    # ---- ProcessCycle.start(adopt=...)
    def adopt_lower(self, ref: Mapping[str, Any]) -> str:
        return self.service.adopt(ref, owner=self._adopt_from)

    # ---- the lease
    def drive(self, round_: int) -> None:
        """The relay holds the lease: walk one lap, which releases the run below."""
        self.drives = True
        self._beating.set()
        self._released_round = None
        try:
            lap = self.runner.lap(round_, path=self.label, carried={"lower_rounds": [], "lower_result": None})
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root / "laps.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(lap.to_dict(), ensure_ascii=False, default=str) + "\n")
        except Exception as error:  # noqa: BLE001 - the release below outranks the lap
            self.host.trajectory_journal().append("relay_lap_error", round=round_,
                                                  error_type=type(error).__name__)
        if self._released_round != round_:
            self.release_lower(round_)

    def give_back(self, round_: int, *, to_token: str, to: str) -> dict:
        """Hand the lease back (while the boundary is held) and stop heartbeating."""
        try:
            return self.service.handoff(self.lower_id, to_token=to_token, to=to)
        finally:
            self.drives = False
            self._beating.clear()

    def _heartbeat(self) -> None:
        while not self._closed.wait(self.heartbeat_s):
            if not self._beating.is_set():
                continue
            try:
                self.service.control(self.lower_id).call("layer_heartbeat")
            except Exception:  # noqa: BLE001 - a missed beat is what expiry is for
                pass

    def close(self) -> None:
        self._closed.set()
        self._beating.clear()
        self.service.close()

    # ---- what the stack operations ask of their service
    def await_above(self, round_: int) -> dict:
        return {}

    def view(self, round_: int, step: str, rounds=None) -> dict:
        return {"layer": self.label, "round": round_, "rounds": list(rounds or ()), "activations": [],
                "last_activation_round": None, "step": step}

    def consult(self, view: Mapping[str, Any], options: Mapping[str, Any]) -> bool:
        from multivac_rsi.loop_operations.layer import load_activation
        return bool(load_activation(options.get("activation")).active(view))

    def activate(self, *args, **kwargs) -> dict:
        raise RuntimeError("a relay has no Agent to activate")

    def release_lower(self, round_: int) -> None:
        self._released_round = round_
        self.service.control(self.lower_id).call("layer_release", round=round_, notice=None)

    def handled(self, round_: int, decision, lower_version) -> dict:
        return {"round": round_, "decision": None, "driver": self.label}

    def propagated_since(self, round_: int) -> int:
        return 0


__all__ = ["RELAY_SETTINGS", "RelayStack", "check_relay"]
