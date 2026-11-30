"""Mixed mode: the run's live Agent session performs the loop's Agent positions.

A configured loop used to run to completion *before* the Agent session existed,
so a position declared ``{"performer": "agent"}`` (or an operation with
``performer: "agent"``) could only be answered by the loop's own driver, with
one number, through the desk (``loop_host.driver_answers``). That is not the
Agent doing the position: it is a model call standing where the Agent was
declared, and it can produce no candidate.

Here the two run side by side instead (``docs/MIXED_MODE.md``):

* the loop runs in a thread on the controller, as soon as evaluation is bound;
* the Agent session starts as usual and its runner asks the gate
  ``loop.await``; while the loop is running an algorithm step the session
  waits without calling a model;
* when the loop reaches an Agent step, :meth:`SessionPositions.perform` opens
  an **activation**: the position, its declared inputs and outputs, as a turn
  prompt. The runner runs turns until the Agent writes
  ``.rsi/position_result.json``; each turn is reported with ``loop.turn_end``
  and recorded in the run's trajectory;
* the outputs go back into the lap exactly as a plugin's would. A
  ``candidate`` among them is billed by the framework-owned evaluation at
  ``experiment`` (``loop_host``), never by the Agent: while the loop runs the
  gate refuses the Agent's own billed submissions and its final selection;
* when the loop ends, ``loop.await`` answers ``finished`` and the same session
  continues as an ordinary agent-owned session (unless the loop already
  selected a candidate).

Nothing here exists for a run with no ``loop`` key or a loop with no Agent
step: :func:`hosts_agent_positions` is false for both and the host takes the
paths it always took.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping

from multivac_rsi import gate_ops
from multivac_rsi.loop_structure import CYCLE_ORDER, LoopStructure, Performer

#: Where the Agent writes what it returns for a position, in its workdir.
POSITION_RESULT_REL = ".rsi/position_result.json"

#: Who the record says performed a position handed to the session.
SESSION_ANSWERER = "agent.session"

DEFAULT_TIMEOUT_S = 3600.0
DEFAULT_MAX_TURNS = 8

#: Agent gate operations refused while the loop runs: billing and selecting are
#: the loop's (framework evaluation and ``loop.selection``) until it finishes.
LOOP_OWNED_OPS = ("eval.submit_reference", "eval.request_final")


class LoopSessionError(RuntimeError):
    """A safe public error for ``loop.*`` gate operations."""

    def __init__(self, message: str, code: str = "loop") -> None:
        super().__init__(message)
        self.code = code


def hosts_agent_positions(structure: LoopStructure) -> bool:
    """True when a lap of this structure has a step the Agent performs.

    Nested cycles included, because a ``newloop`` lap is walked by the same
    runner and reaches its Agent steps the same way.
    """
    for position in CYCLE_ORDER:
        for operation in structure.at(position):
            if operation.performer is Performer.AGENT:
                return True
            if operation.newloop is not None and hosts_agent_positions(operation.newloop):
                return True
    return False


@dataclass(frozen=True)
class SessionAnswer:
    """What the session returned for one Agent step."""

    performed: bool
    outputs: Mapping[str, Any] = field(default_factory=dict)
    turns: int = 0
    note: str = ""
    #: True when no later Agent step can be answered either (the session ended
    #: or the loop was closed), so the lap loop should stop, not try again.
    final: bool = False


def _stated(value: Any, limit: int = 6000) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, indent=1)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= limit else text[:limit] + f"\n... ({len(text) - limit} more characters)"


class SessionPositions:
    """The hand-over between the loop thread and the live Agent session.

    One activation at a time, because a lap is sequential: the loop thread
    blocks in :meth:`perform` while the session's runner works the activation
    through :meth:`call`. Everything is under one condition variable.
    """

    OPERATIONS = gate_ops.LOOP

    def __init__(self, *, workroot: Path | str | None, journal: Any = None,
                 timeout_s: float = DEFAULT_TIMEOUT_S, max_turns: int = DEFAULT_MAX_TURNS,
                 required_fields: tuple[str, ...] = (),
                 clock: Callable[[], float] = time.monotonic,
                 opening_sent: bool = False) -> None:
        if not timeout_s or float(timeout_s) <= 0:
            raise ValueError("session position timeout must be positive")
        if int(max_turns) < 1:
            raise ValueError("session position max_turns must be at least 1")
        self.workroot = None if workroot is None else Path(workroot)
        self.journal = journal
        self.timeout_s = float(timeout_s)
        self.max_turns = int(max_turns)
        self.required_fields = tuple(required_fields)
        self.clock = clock
        self._cond = threading.Condition()
        self._activation: dict[str, Any] | None = None
        self._finished: dict[str, Any] | None = None
        self._session_gone = False
        self.history: list[dict[str, Any]] = []
        self.opening_sent = bool(opening_sent)

    # ------------------------------------------------------------ recording
    def _record(self, event: str, **fields: Any) -> None:
        if self.journal is None:
            return
        try:
            self.journal.append(event, **fields)
        except Exception:  # noqa: BLE001 -- recording never changes control flow
            pass

    # ------------------------------------------------------- loop-thread side
    def perform(self, step: Any, operation: Any, inputs: Mapping[str, Any]) -> SessionAnswer:
        """Hand one Agent step to the session and wait for what it returns."""
        with self._cond:
            if self._session_gone:
                return SessionAnswer(False, note="the Agent session has ended", final=True)
            if self._finished is not None:
                return SessionAnswer(False, note="the loop was closed", final=True)
            activation = {"id": str(step.id), "step": str(step.id),
                          "position": step.position.value, "operation": operation.name,
                          "outputs": list(operation.outputs), "inputs": sorted(inputs),
                          "prompt": self.prompt(step, operation, inputs),
                          "max_turns": self.max_turns, "turns": 0, "result": None,
                          "taken": False,
                          "opened_at": self.clock()}
            self._activation = activation
            self._cond.notify_all()
        self._record("loop_position_handed", step=activation["step"],
                     position=activation["position"], operation=operation.name,
                     inputs=activation["inputs"], outputs=activation["outputs"],
                     performer=SESSION_ANSWERER, max_turns=self.max_turns,
                     timeout_s=self.timeout_s)
        deadline = activation["opened_at"] + self.timeout_s
        with self._cond:
            while activation["result"] is None:
                if self._session_gone:
                    activation["result"] = SessionAnswer(
                        False, turns=activation["turns"], final=True,
                        note="the Agent session ended before it returned this position")
                    break
                # The timeout bounds a session that never picks the position
                # up. Once it has (``await`` returned it), the turns it runs
                # are bounded by max_turns and the session's own deadline: a
                # single dsh turn can legitimately run for over an hour
                # (v02acc-d4-20261112a), and cutting it off discarded the work.
                left = deadline - self.clock()
                if left <= 0 and not activation["taken"]:
                    activation["result"] = SessionAnswer(
                        False, turns=activation["turns"],
                        note=f"the Agent session did not take this position within {self.timeout_s:g} s")
                    break
                self._cond.wait(min(left, 5.0) if left > 0 else 5.0)
            if self._activation is activation:
                self._activation = None
            answer: SessionAnswer = activation["result"]
            self._cond.notify_all()
        row = {"step": activation["step"], "position": activation["position"],
               "operation": operation.name, "performed": answer.performed,
               "turns": answer.turns, "outputs": sorted(answer.outputs), "note": answer.note,
               "seconds": round(self.clock() - activation["opened_at"], 3)}
        self.history.append(row)
        self._record("loop_position_returned", performer=SESSION_ANSWERER, **row)
        return answer

    def finish(self, *, selected: bool = False, stopped: str = "", error: str = "") -> None:
        """The loop is over: release the session into its own research."""
        with self._cond:
            self._finished = {"selected": bool(selected), "stopped": str(stopped or ""),
                              "error": str(error or "")}
            self._cond.notify_all()

    def session_ended(self) -> None:
        """The Agent session is gone: no activation can be answered any more."""
        with self._cond:
            self._session_gone = True
            self._cond.notify_all()

    @property
    def finished(self) -> bool:
        with self._cond:
            return self._finished is not None

    # ------------------------------------------------------------- the gate
    def check(self, op: str, req: Mapping[str, Any]) -> None:
        """Refuse the Agent's own billing and selection while the loop runs."""
        if self.finished:
            return
        level = str(req.get("level") or "").strip()
        if op in LOOP_OWNED_OPS or (op == "eval.submit_attempt" and level in ("", "gate")):
            raise LoopSessionError(
                "this run's configured loop is still running, and while it runs the framework "
                "bills candidates (at the experiment position) and the loop selects; return your "
                f"candidate for the open position in {POSITION_RESULT_REL} instead. Unbilled "
                "levels the run declared stay open to you.", "loop_owned")

    def call(self, op: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if op == "describe":
            return {"mode": "session_positions", "result_file": POSITION_RESULT_REL,
                    "max_turns": self.max_turns, "finished": self.finished,
                    "opening_sent": self.opening_sent}
        if op == "await":
            return self.await_activation(float(payload.get("timeout") or 30))
        if op == "turn_end":
            return self.turn_end(dict(payload))
        raise LoopSessionError("unknown loop operation", "invalid")

    def await_activation(self, timeout: float) -> dict[str, Any]:
        deadline = self.clock() + max(0.0, min(float(timeout), 60.0))
        with self._cond:
            while True:
                act = self._activation
                if act is not None and act["result"] is None:
                    if not act["taken"]:
                        act["taken"] = True
                        self._record("loop_position_taken", step=act["step"],
                                     position=act["position"], performer=SESSION_ANSWERER)
                    was_sent = self.opening_sent
                    self.opening_sent = True
                    return {"state": "activation", "activation": act["id"], "step": act["step"],
                            "position": act["position"], "operation": act["operation"],
                            "prompt": act["prompt"], "max_turns": act["max_turns"],
                            "turns": act["turns"], "opening_sent": was_sent}
                if self._finished is not None:
                    return {"state": "finished", **self._finished}
                left = deadline - self.clock()
                if left <= 0:
                    return {"state": "waiting"}
                self._cond.wait(min(left, 5.0))

    def turn_end(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._cond:
            act = self._activation
            if act is None or act["result"] is not None or str(payload.get("activation")) != act["id"]:
                return {"activation_open": False}
            act["turns"] += 1
            turn = act["turns"]
            raw = payload.get("result")
            answered = bool(payload.get("answered", True))
            notice = ""
            closed = False
            if isinstance(raw, Mapping) and str(raw.get("declined") or "").strip():
                act["result"] = SessionAnswer(False, turns=turn,
                                              note="declined by the Agent: " + str(raw["declined"])[:500])
                closed = True
            elif raw is not None:
                outputs, problem = self.validate(act, raw)
                if problem:
                    notice = problem
                else:
                    act["result"] = SessionAnswer(True, outputs=outputs, turns=turn,
                                                  note=f"performed by the run's Agent session in {turn} turn(s)")
                    closed = True
            if not closed and turn >= act["max_turns"]:
                act["result"] = SessionAnswer(False, turns=turn,
                                              note=f"no usable {POSITION_RESULT_REL} after {turn} turn(s)"
                                                   + (f"; last problem: {notice}" if notice else ""))
                closed = True
            if closed:
                self._cond.notify_all()
        self._record("loop_position_turn", step=act["step"], position=act["position"],
                     turn=turn, answered=answered, returned=raw is not None,
                     closed=closed, problem=notice or None,
                     error_kind=payload.get("error_kind"))
        out: dict[str, Any] = {"activation_open": not closed, "turn": turn}
        if notice and not closed:
            out["notice"] = notice
        return out

    def validate(self, act: Mapping[str, Any], raw: Any) -> tuple[dict[str, Any], str]:
        """The outputs the session returned, or the problem to tell it about."""
        if not isinstance(raw, Mapping) or not isinstance(raw.get("outputs"), Mapping):
            return {}, (f"{POSITION_RESULT_REL} must be an object with \"outputs\" (an object) "
                        "or \"declined\" (a reason)")
        outputs = dict(raw["outputs"])
        missing = [name for name in act["outputs"] if name not in outputs]
        if missing:
            return {}, ("this position declares output(s) " + ", ".join(missing)
                        + f" and {POSITION_RESULT_REL} does not carry them")
        if "candidate" in outputs and outputs["candidate"] is not None:
            problem = self._candidate_problem(outputs["candidate"])
            if problem:
                return {}, problem
        return outputs, ""

    def _candidate_problem(self, candidate: Any) -> str:
        rel = candidate.get("path") if isinstance(candidate, Mapping) else candidate
        if not isinstance(rel, str) or not rel.strip():
            return "'candidate' is a workspace-relative path, or an object whose 'path' is one"
        pure = PurePosixPath(rel.strip())
        if pure.is_absolute() or ".." in pure.parts:
            return ("'candidate' path must be relative to the evaluation workspace (the path "
                    "eval submit-attempt --path takes) and must not leave it")
        if self.workroot is not None and not (self.workroot / pure).exists():
            return f"'candidate' path {rel!r} does not exist in the evaluation workspace"
        for name in self.required_fields:
            if name == "rationale":
                continue
            if not isinstance(candidate, Mapping) or not str(candidate.get(name) or "").strip():
                return (f"this task requires {name!r} on every submission; return 'candidate' as "
                        f"an object with 'path' and {name!r}")
        return ""

    # ------------------------------------------------------------- the turn
    def prompt(self, step: Any, operation: Any, inputs: Mapping[str, Any]) -> str:
        outputs = list(operation.outputs)
        lines = [
            "[platform: configured loop] This run's improvement loop is configured, and this "
            f"position is yours: {step.position.value}, step {step.id}, operation "
            f"{operation.name!r}. The loop's other positions are run by algorithm operations; "
            "it is waiting for you.",
        ]
        if inputs:
            lines += ["", "What the earlier steps of this lap hand you (declared inputs):",
                      _stated(dict(inputs))]
        else:
            lines += ["", "No earlier step hands you anything at this position."]
        if outputs:
            lines += ["", "You must return: " + ", ".join(outputs) + "."]
        else:
            lines += ["", "This position declares no outputs; return {} as outputs, or a "
                          "'candidate' if you staged one."]
        lines += [
            "A 'candidate' is the program you prepared, as {\"path\": \"<path relative to the "
            "evaluation workspace, the same path `multivac-rsi eval submit-attempt --path` takes>\""
            + "".join(f", \"{name}\": \"...\"" for name in self.required_fields if name != "rationale")
            + ", \"rationale\": \"<what you changed and why>\"}. The framework bills it at the experiment position and the verdict goes to "
              "the next steps of the loop.",
            "Do the work in this session. While the loop runs, do not submit at the billed "
            "gate level, do not submit a reference and do not request final selection: those "
            "are the loop's. Unbilled levels the run declared remain open to you.",
            f"When you are done, write {POSITION_RESULT_REL} as {{\"outputs\": {{...}}}}, or "
            "{\"declined\": \"<why>\"} if you cannot. You have at most "
            f"{self.max_turns} turn(s) for this position; to keep working past a turn, write "
            ".rsi/agent_next.json with your next step as usual.",
        ]
        return "\n".join(lines)


class MixedLoop:
    """The configured loop in a thread beside the Agent session."""

    def __init__(self, host: Any, config: Any, *, setup: Any, structure: LoopStructure,
                 opening_sent: bool = False, resume: bool = False) -> None:
        self.host, self.config, self.setup, self.structure = host, config, setup, structure
        self.resume = bool(resume)
        broker = host.evaluation_session()
        required = tuple(getattr(getattr(getattr(broker, "monitor", None), "rules", None),
                                 "required_submission_fields", ()) or ())
        options = config.loop_session_positions()
        self.session = SessionPositions(
            workroot=getattr(broker, "workroot", None), journal=host.trajectory_journal(),
            timeout_s=options.get("timeout_s", DEFAULT_TIMEOUT_S),
            max_turns=options.get("max_turns", DEFAULT_MAX_TURNS), required_fields=required,
            opening_sent=opening_sent)
        self.report: dict[str, Any] | None = None
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="multivac-rsi-mixed-loop", daemon=True)

    def start(self) -> "MixedLoop":
        self.host.bind_loop_action(self.session)
        self.host.trajectory_journal().append("loop_mixed_mode", performer=SESSION_ANSWERER,
                                              note="the configured loop runs beside the Agent "
                                                   "session, which performs its Agent positions")
        self.thread.start()
        return self

    def _run(self) -> None:
        from multivac_rsi.loop_host import run_configured_loop
        try:
            self.report = run_configured_loop(self.host, self.config, setup=self.setup,
                                              structure=self.structure, session=self.session,
                                              resume=self.resume)
        except BaseException as error:  # noqa: BLE001 -- re-raised on the main thread
            self.error = error
            self.session.finish(error=type(error).__name__)
            return
        report = self.report or {}
        self.session.finish(selected=bool((report.get("selection") or {}).get("selected")),
                            stopped=str(report.get("stopped") or ""))

    def join(self) -> dict[str, Any] | None:
        """After the session: wait for the loop, and fail as it failed."""
        self.session.session_ended()
        self.thread.join()
        if self.error is not None:
            raise self.error
        report = dict(self.report or {})
        report["session_positions"] = list(self.session.history)
        return report


__all__ = ["DEFAULT_MAX_TURNS", "DEFAULT_TIMEOUT_S", "LOOP_OWNED_OPS", "LoopSessionError",
           "MixedLoop", "POSITION_RESULT_REL", "SESSION_ANSWERER", "SessionAnswer",
           "SessionPositions", "hosts_agent_positions"]
