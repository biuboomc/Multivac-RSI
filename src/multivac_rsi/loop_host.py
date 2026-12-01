"""The configured loop on a platform run's main path.

``run_config`` has carried a ``loop`` since e435b39d and ``multivac_rsi.loop_runner``
has executed one, but the two never met: a configured run validated and froze
its structure and then handed the whole session to the Agent anyway, so the
only runs the platform's runner ever walked were the algorithm-package
demonstrations. This module is the meeting point: a run whose structure is
non-empty executes it here, and a run whose structure is empty never reaches
this module at all -- ``run_from_config`` checks ``is_agent_driven`` before
importing it, because the empty structure is today's behaviour and must stay
byte for byte what it was.

What the services are, and where they come from
-----------------------------------------------

An operation is called with the run's handles beside the platform's reserved
keys (``multivac_rsi.loop_runner.OperationCall``). On the main path those handles
are the run's **registered resources**, not anything invented here:

* ``evaluate`` submits a candidate through the run's own
  :class:`~multivac_rsi.eval_broker.EvalBroker`, at a named invocation level
  (``multivac_rsi.eval_levels``). Every evaluation an operation makes -- the billed
  gate score and the cheap unbilled probe alike -- goes through the broker, so
  it lands in the broker's records: a probe in the level's own receipt tree,
  unbilled, and a gate submission in the official history. There is no second
  path to the evaluator from here, which is the point: a host that runs the
  checker itself produces numbers the run cannot account for.
* ``levels`` is what the session actually performs: the gate, plus whatever
  unbilled levels the run configuration declared. A probe level big enough for
  a population algorithm is declared in configuration
  (``invocation_levels`` -- ``load_invocation_level`` parses it), never by
  widening the built-in ``PROBE_LEVEL``: the built-in cap is a default, and a
  run that needs 1600 probe calls says so where the run is declared.
* ``ledger`` is the run's :class:`~multivac_rsi.improvement_object.VersionLedger`
  -- the broker's own when the run declared improvement objects, otherwise one
  under ``<run_dir>/loop/versions`` so a loop can version what it stages.
* ``declaration`` and ``objects`` are the run's resolved
  :class:`~multivac_rsi.improvement_object.ObjectDeclaration` rows, exactly as the
  broker bound them.
* ``workspace`` is the broker's workroot: candidate paths an operation hands
  to ``evaluate`` are relative to it.
* ``model`` is the run's own driver, wrapped by
  :meth:`multivac_rsi.agent.AgentContext.wrap_llm` -- the same wrapping the Agent's
  model handle gets, so an algorithm's model spend lands on the **same budget**
  as an agent's and an operation cannot buy itself more inference by being an
  algorithm instead of an agent. An algorithm that proposes a candidate has to
  call a model: RSIHub's ``mutate`` and FlashRSI's ``evolve`` both do, and
  before this handle existed a configured loop was handed the workspace, the
  ledger, the objects and ``evaluate`` and **no way to reach a model at all**,
  so the only operations it could carry were the ones that read and record.
  When the run configured no driver the name is a :class:`NoModelConfigured`,
  which is falsy and raises by name on use -- handing out ``None`` would travel
  into the operation and fail as an attribute error on a line that has nothing
  to do with the cause.

None of these may take a name in
:data:`~multivac_rsi.loop_runner.RESERVED_CALL_KEYS`, and a task setup that
contributes handles of its own (``loop_services`` on the setup) may neither
take one nor replace a platform handle -- a setup-supplied ``evaluate`` would
be exactly the evaluator bypass this wiring exists to end.

The framework-owned evaluation
------------------------------

``EXPERIMENT`` is :data:`~multivac_rsi.loop_structure.FRAMEWORK_OWNED_POSITION`:
no operation sits there and the runner does not invent one. The platform
evaluates the staged candidate from ``after_step``, at the gate level, through
the same broker -- after the last ``change->experiment`` guard when the
structure has one, otherwise straight after the operation that produced the
candidate. Two recorded gaps are deliberately left as they are rather than
half-fixed here: the framework evaluation is credited to no performer, and its
step id (``round/N/experiment/0``) can collide with a covered position's.
Both are written down in ``artifacts/loop-runner/HANDOFF.md``.

Where the Agent still is
------------------------

Freedom is the absence of operations (``multivac_rsi.loop_structure``): a position
no operation accounts for contributes no step, so the runner schedules nothing
there and the Agent keeps it. A loop with no Agent step executes its laps
first, once evaluation is bound, and the Agent session then runs as it always
has, with the lap record under ``<run_dir>/loop/`` beside it.

A loop **with** an Agent step runs in mixed mode (``multivac_rsi.loop_session``,
``docs/MIXED_MODE.md``): ``run_from_config`` starts these laps in a thread
beside the Agent session and passes ``session``, and each Agent step is handed
to that live session as a turn instead of to the desk. ``driver_answers``
below is what an Agent step gets when no session is passed.
"""

from __future__ import annotations

from . import legacy_identifiers

import hashlib
import json
import math
import os
from pathlib import PurePath
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.loop_runner import (
    LoopRunError,
    LoopRunner,
    OperationOutcome,
    RESERVED_CALL_KEYS,
    CandidateRefused,
    StopLap,
    resolve_one,
    selection_name,
)
from multivac_rsi.evaluation_backend import TERMINAL_STATES
from multivac_rsi.loop_patch import StructureChain, ops_text
from multivac_rsi.op_definitions import OpDefStore
from multivac_rsi.human_step import OutsideDesk, desk_for_run
from multivac_rsi.loop_operations import PART_FILE_OPERATIONS, registered_operation
from multivac_rsi.loop_structure import (
    CYCLE_ORDER,
    FRAMEWORK_OWNED_OUTPUT,
    FRAMEWORK_OWNED_POSITION,
    LoopStructure,
    Operation,
    Performer,
    Position,
    Step,
)

SCHEMA_VERSION = "multivac_rsi.loop_host.v1"
CHECKPOINT_SCHEMA_VERSION = "multivac_rsi.loop_checkpoint.v1"

#: Where the main path records what the loop did, inside the run directory.
LOOP_DIR = "loop"

#: ``stopped`` when the run's wall deadline ended the loop, rather than the
#: research ending. It is its own value because a reader has to be able to tell
#: three endings apart afterwards, and that distinction is the whole value of
#: the record: the stop policy closing research (``loop_stop_policy_closed``),
#: an operation of a lap refusing to continue (``stopped`` carries that lap's
#: own reason), and the platform cutting the loop short here. Finalization
#: reads this exact string off the loop report to know it must hand over.
WALL_DEADLINE = "wall_deadline"

#: Who the desk records as having answered a position declared the Agent's.
#: Named, because "the loop's own driver" and "the run's Agent session" are two
#: different parties and a reader of the desk has to be able to tell which one
#: answered -- the Agent session does not exist yet while these laps run.
DRIVER_ANSWERER = "loop.driver"


class NoModelConfigured:
    """Stands in for ``model`` when the run configured no driver.

    An algorithm that proposes a candidate has to call a model; RSIHub's
    ``mutate`` and FlashRSI's ``evolve`` both do.  Before this handle existed a
    configured loop was handed ``evaluate``, the workspace, the ledger and the
    objects and **no way to reach a model at all**, so the only operations it
    could carry were the ones that read and record.  Raising here, by name,
    beats handing out ``None``: a ``None`` would travel into the operation and
    fail as an attribute error on a line that has nothing to do with the cause.
    """

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def __bool__(self) -> bool:
        return False

    def __call__(self, *args: Any, **kwargs: Any):
        raise LoopRunError(self._reason)

    def __getattr__(self, name: str):
        raise LoopRunError(self._reason)


def _model_handle(host: Any, declared: Mapping[str, Any] | None = None):
    """The run's own driver, metered on the run's own budget.

    This is :meth:`multivac_rsi.agent.AgentContext.wrap_llm` -- the same wrapping
    the Agent's model handle gets -- so an algorithm's model spend lands on the
    same budget as an agent's rather than beside it.  An operation therefore
    cannot buy itself more inference by being an algorithm instead of an agent.
    """
    from multivac_rsi.agent import AgentContext

    inner = None
    if declared:
        import os
        from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
        spec = AgentDriverSpec(**{str(k): v for k, v in dict(declared).items()})
        # The key is the caller's to resolve: a driver built without one sends
        # no Authorization header at all (``_auth_headers`` returns {}), and the
        # endpoint answers 401 -- which reads as a rejected key rather than as
        # an absent one. So an unset variable is refused here, by name.
        key = os.environ.get(spec.api_key_env) if spec.api_key_env else None
        if spec.api_key_env and not key:
            return NoModelConfigured(
                "this loop's driver names " + spec.api_key_env + " and that "
                "variable is unset here, so its requests would carry no "
                "credential and the endpoint would refuse them as if the key "
                "were wrong; the site profile's credential_files is what exports it")
        inner = OpenAICompatibleDriver(spec, api_key=key)
    if inner is None:
        inner = getattr(host, "agent_driver", None) or getattr(host, "llm", None)
    if inner is None:
        return NoModelConfigured(
            "this run configured no driver, so a loop operation has no model to "
            "call; declare one in the run's agent driver configuration")
    budget = getattr(host, "budget", None)
    if budget is None:
        return NoModelConfigured(
            "this run has no budget, so a loop operation's model calls could not "
            "be metered; the platform does not hand out an unmetered model")
    return AgentContext.wrap_llm(inner, budget)


def wall_deadline_passed(host: Any, reserve_s: float | None) -> dict[str, Any] | None:
    """What the run's wall budget has left, when a deadline is armed.

    ``None`` when no deadline is declared (every run before this) or when the
    budget still has more than the reserve left; otherwise the reading that
    ended the loop, so the record carries the number and not just the verdict.

    The budget is the one the run already has
    (:class:`multivac_rsi.budget.Budget`), read through ``remaining().wall_s``, and
    the reserve is in the same seconds. Nothing in this module consulted it
    before: ``grep budget`` here found only the model-call metering in
    :func:`_model_handle`, and the one ``remaining().wall_s <= 0`` check on the
    main path is in the baseline phase, where it *raises*. So a run could not
    be told to spend at most so much and then hand over what it had measured,
    which is the whole of test-time scaling.

    A run that arms a deadline and has no budget is a configuration error, not
    a deadline that never fires: silently never stopping is the failure this
    exists to remove, so it is refused by name.
    """
    if reserve_s is None:
        return None
    budget = getattr(host, "budget", None)
    if budget is None:
        raise ValueError(
            "loop.deadline reads the run's remaining wall budget at each round "
            "boundary, so it needs a budget to read; this run has none")
    left = float(budget.remaining().wall_s)
    if left > float(reserve_s):
        return None
    return {"remaining_wall_s": round(left, 3), "reserve_wall_s": float(reserve_s)}


def reference_evaluated(broker: Any, journal: Any, *, timeout_s: float) -> Mapping[str, Any] | None:
    """Complete the run's configured reference, if the task requires one first.

    A task may declare a baseline the gate depends on: epfl6's ``baseline-solver``
    is the unmodified reference program, and ``EvalBroker`` refuses a candidate
    with *request and complete the configured reference evaluation first* until
    it has a completed attempt for it. In an agent-driven run the Agent does
    that, because its brief tells it to; in a configured loop **nobody did**, so
    every lap ran its whole observe and change block -- a real model call, a real
    unbilled probe, a staged candidate -- and then lost all of it at the gate.

    This is not an algorithm's decision. Every run on such a task needs the
    reference whatever algorithm is driving, and the framework already owns the
    evaluation at :data:`FRAMEWORK_OWNED_POSITION`, so it owns this too. It
    happens once per run: a reference already completed is left alone.

    Returns the reference's status when one was required, else None.
    """
    target = getattr(broker, "evaluation_target", None) or {}
    baseline = target.get("baseline") or {}
    if not isinstance(baseline, Mapping):
        return None
    reference_id = str(baseline.get("reference_id") or "")
    if not baseline.get("required") or not reference_id:
        return None

    from multivac_rsi.compute.lease import Requester

    status = broker.submit_reference({"reference_id": reference_id},
                                     requester=Requester.HOST)
    attempt = str(status.get("attempt_id") or "")
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while str(status.get("status")) not in TERMINAL_STATES:
        if not attempt:
            raise StopLap(
                "the configured reference evaluation returned no attempt to wait "
                "on, so the gate's precondition cannot be established")
        if time.monotonic() >= deadline:
            raise StopLap(
                "the configured reference evaluation did not finish within "
                + str(int(timeout_s)) + "s; it is the gate's precondition, so "
                "the lap cannot evaluate a candidate. loop.reference_timeout_s "
                "is what sets this deadline")
        status = broker.wait_attempt({"attempt_id": attempt, "timeout_s": 30})
    journal.append("loop_reference_evaluation", reference_id=reference_id,
                   attempt_id=attempt or None, status=str(status.get("status")),
                   ok=str(status.get("status")) == "completed")
    if str(status.get("status")) != "completed":
        raise StopLap(
            "the configured reference evaluation ended " + str(status.get("status"))
            + "; it must complete before a candidate is evaluated")
    return status


def _lookup_attempt_result(broker: Any, attempt: str) -> dict[str, Any]:
    """Read *attempt*'s result without misattributing another attempt's ``last_result``."""
    from multivac_rsi.eval_broker import EvalBrokerError

    result = broker.last_result()
    if not attempt or not isinstance(result, Mapping):
        return dict(result) if isinstance(result, Mapping) else {}
    if str(result.get("status") or "") == "pending":
        return dict(result)
    got_aid = result.get("attempt_id")
    if got_aid in (None, "", attempt):
        return dict(result)
    scored_fn = getattr(broker, "scored_attempts", None)
    if callable(scored_fn):
        for entry in scored_fn():
            if entry.get("attempt_id") == attempt:
                score = entry.get("score")
                return {"attempt_id": attempt, "status": "completed", "ok": True,
                        "score": score, "aggregate": score, "metrics": {}}
    scores_map = getattr(broker, "_scores", None)
    if isinstance(scores_map, Mapping) and attempt in scores_map:
        score = scores_map[attempt]
        return {"attempt_id": attempt, "status": "completed", "ok": True,
                "score": score, "aggregate": score, "metrics": {}}
    raise EvalBrokerError(
        f"last_result returned attempt {got_aid!r} instead of {attempt!r}",
        "policy",
    )


def candidate_evaluated(broker: Any, journal: Any, submission: Mapping[str, Any],
                        *, step_id: str, timeout_s: float) -> dict[str, Any]:
    """Wait for the framework's own submission, then attach its result.

    ``evaluate`` returns as soon as the attempt is **accepted**, so the score
    does not exist yet -- and ``broker.last_result`` says so itself, answering
    ``{"status": "pending", "next_operation": "eval.wait"}`` rather than
    raising. Nobody waited, so every operation downstream of
    :data:`FRAMEWORK_OWNED_POSITION` read that dict as the lap's result. On
    epfl6 ``reflect`` was shown it in place of a number, the algorithm's own
    ``gate`` stage saw only ``accepted``, and ``record`` bound nothing: the
    run's ledger held **no value at all** for two laps the gate had scored
    1.807714097870419 and 2.063583926554019.

    The framework owns this position, so it owns the wait, exactly as it owns
    the reference's in :func:`reference_evaluated` -- and the two now read the
    same because they are the same thing.

    A submission that names no attempt is left as it was, so a backend that
    answers synchronously keeps working.
    """
    gate = dict(submission)
    attempt = str(gate.get("attempt_id") or "")
    if attempt:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        status: Mapping[str, Any] = gate
        while str(status.get("status")) not in TERMINAL_STATES:
            if time.monotonic() >= deadline:
                journal.append("loop_framework_evaluation", step=step_id,
                               ok=False, attempt_id=attempt,
                               error="the attempt did not reach a terminal "
                                     "status within the deadline")
                raise StopLap(
                    "the framework-owned evaluation did not finish within "
                    + str(int(timeout_s)) + "s, so this lap has no score to "
                    "hand its own stages. loop.gate_timeout_s is what sets this "
                    "deadline, and it falls back to loop.reference_timeout_s "
                    "when it is not declared")
            status = broker.wait_attempt({"attempt_id": attempt,
                                          "timeout_s": 30})
        gate["status"] = status.get("status")
    if gate.get("status") not in (None, "completed"):
        return gate
    # Imported here, as the lap's own evaluate does: importing eval_broker at
    # module scope would make loop_host depend on it to be imported at all.
    from multivac_rsi.eval_broker import EvalBrokerError

    try:
        result = _lookup_attempt_result(broker, attempt)
    except EvalBrokerError as error:
        # Swallowed before, which left no trace of why a lap had no number.
        journal.append("loop_framework_result", step=step_id, ok=False,
                       attempt_id=attempt, error=str(error))
        return gate
    if str(result.get("status")) == "pending":
        journal.append("loop_framework_result", step=step_id, ok=False,
                       attempt_id=attempt,
                       error="the broker reports the result still pending "
                             "after the attempt reached a terminal status")
        return gate
    gate["result"] = result
    return gate


def await_the_layer_above(host: Any, journal: Any, round_: int) -> bool:
    """Hold a finished round until the layer above this run releases it.

    A base task's Agent already does this: ``BaseLayerAction.turn_end``
    answers ``hold`` once a round is complete, and ``check_round_start``
    refuses the operations that would start another one until the layer above
    releases it. A configured loop passes through none of that -- its
    evaluation is the framework's own ``broker.submit_attempt`` with
    ``Requester.HOST`` and never reaches the Agent Gate -- so nothing opened
    the boundary, and a layer placed over a configured loop would wait at a
    review it was never asked for while the loop below ran every round past
    it.

    Held at the *top* of the round loop for the round just finished, which is
    the same rule in the same words: a new round does not start while a
    completed one waits. The last round is not held, because no round follows
    it to be stopped -- the layer's own ``final_review`` is what asks for that
    one.

    The wait is bounded the way the layer's own wait is
    (``LayerCoordinator._boundary``): by the release, or by this controller
    being asked to stop. Not by a deadline -- the layer above is an agent, and
    how long it thinks is not this loop's to cap.

    Returns the released boundary, which carries what the layer decided; an
    empty mapping when there is no layer above; and ``None`` when the stop came
    first, so the caller ends the run rather than starting a round the layer
    above has not seen.
    """
    link = getattr(host, "layer_link", None)
    if link is None:
        return {}
    from multivac_rsi.controller_stop import stop_requested
    opened = link.open_boundary(round_)
    while isinstance(opened, Mapping) and opened.get("kind") == "idle" and opened.get("state") == "held":
        while link.wait_release(int(opened.get("round") or 0), 30.0, seq=int(opened["seq"])) is None:
            if stop_requested():
                journal.append("loop_boundary_abandoned", round=round_,
                               reason="controller_stop")
                return None
        opened = link.open_boundary(round_)
    journal.append("loop_boundary_held", round=round_)
    while True:
        released = link.wait_release(round_, 30.0)
        if released is not None:
            harness = released.get("harness") or {}
            journal.append("loop_boundary_released", round=round_,
                           harness_version=harness.get("version"),
                           loop_version=(released.get("loop") or {}).get("version"),
                           notice=bool(released.get("notice")))
            return released
        if stop_requested():
            journal.append("loop_boundary_abandoned", round=round_,
                           reason="controller_stop")
            return None


def driver_answers(services: Mapping[str, Any]) -> Any:
    """Answer an Agent-declared position with the loop's own declared driver.

    A configured loop runs before the run's Agent session exists -- which is
    why ``loop.driver`` exists at all: the model an operation calls is the
    loop's, not the Agent's. A position declared ``{"performer": "agent"}`` is
    that same statement with no named work attached, so it is answered the same
    way, through the desk, where the question and the answer are on the record
    like any other.

    Two limits are the desk's and are stated rather than worked around. A
    result is **one finite number** (:func:`multivac_rsi.human_step.report`), so this
    fills the position's single declared output with a number; a position that
    has to produce a candidate is an operation, not a desk step. And the
    answerer sees the request alone, exactly what a person reading the desk
    sees -- not the lap's carried values.

    A driver that answers with anything but a number declines, with what it did
    say in the note. Guessing a number out of prose would put a figure on the
    record that nobody reported.
    """
    def answer(request: Any, desk: Any) -> None:
        from multivac_rsi.human_step import report

        if getattr(request, "performer", None) is not Performer.AGENT:
            # The desk takes one answerer for the whole runner, and this one is
            # a model. A position declared a **person's** must not be answered
            # by it: ``execute_outside_step`` calls ``answer`` for every
            # outside performer, so passing this unconditionally meant a
            # ``performer: "human"`` position was answered by the loop's driver
            # within milliseconds and the person was never asked. The record
            # said ``reported_by: "loop.driver"``, so it was at least traceable
            # -- but a number attributed to a model standing where a person's
            # measurement belongs is worse than an unreturned step, and the
            # desk's whole deadline-and-``unreturned`` apparatus never fired
            # because nothing was ever outstanding. Returning leaves the
            # request on the desk for whoever it is addressed to, which is what
            # ``execute_outside_step`` is built to wait for.
            return
        model = services.get("model")
        complete = getattr(model, "complete", None)
        if complete is None:
            report(desk.root, request.step, declined=True, reported_by=DRIVER_ANSWERER,
                   note=str(getattr(model, "reason", "") or
                            "this loop declared no driver, so an agent position has "
                            "no model to answer it"))
            return
        asked = [f"You are answering one position of an improvement loop: {request.step}.",
                 f"The operation is {request.operation!r} and what it asks is:",
                 request.asks]
        if request.metric:
            asked.append(f"The metric is {request.metric}.")
        if request.objective:
            asked.append(f"The objective is {request.objective}.")
        if request.inputs:
            asked.append("The names handed to this position are: "
                         + ", ".join(request.inputs) + ".")
        if request.note:
            asked.append(request.note)
        asked.append("Answer with one number and nothing else.")
        try:
            said = complete("\n".join(asked), max_tokens=200)
        except Exception as error:  # noqa: BLE001 -- a driver failure is a decline
            report(desk.root, request.step, declined=True, reported_by=DRIVER_ANSWERER,
                   note=f"the driver raised {type(error).__name__}")
            return
        text = str(said or "").strip()
        numbers = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
        if len(numbers) != 1:
            report(desk.root, request.step, declined=True, reported_by=DRIVER_ANSWERER,
                   note=("the driver was asked for one number and said "
                         + (repr(text[:200]) if text else "nothing")))
            return
        report(desk.root, request.step, value=float(numbers[0]),
               reported_by=DRIVER_ANSWERER, note=f"answered {text[:120]!r}")
    return answer


def outside_policy(host: Any) -> Any:
    """The outside-step policy this run's own authority states.

    How long a position performed outside the platform is held open, what to do
    about silence, and how many times to re-ask are a *run's* settings --
    ``multivac_rsi.human_step.OutsidePolicy`` exists for them and
    :meth:`OutsidePolicy.from_task` reads them off the frozen ``TaskSpec``, at
    ``extra["outside_step"]``, which is the same place ``iteration_stop`` is
    read from (``eval_broker``). Nothing called it. The host path passed no
    policy at all, so every request on the desk took the module default of a
    day no matter what the run said, and a mechanism built so that "what is
    honoured is what the run authority holds rather than what a caller happened
    to pass" was honouring the caller's absence.

    A host with no task spec, and a run that states nothing, both get the
    defaults -- so this changes nothing for a run that never spoke.
    """
    from multivac_rsi.human_step import OutsidePolicy

    extra = getattr(getattr(host, "task", None), "extra", None)
    if not isinstance(extra, Mapping) or extra.get("outside_step") is None:
        return OutsidePolicy()
    return OutsidePolicy.from_task(extra)


#: What the declared selection is called with, beside the run's services.
SELECTION_CALL_KEYS: tuple[str, ...] = ("options", "run_dir", "laps")


def perform_selection(host: Any, config: Any, journal: Any, *, services: Mapping[str, Any],
                      laps: Any, broker: Any) -> dict[str, Any]:
    """Run the declared selection, and make the irreversible call here.

    The operation **names** an attempt; ``request_final`` is the platform's to
    call. Selecting ends research for good, so an operation that could end it by
    itself would make the one irreversible action in a run the only one no host
    looked at. It is also why no lap is handed a way to select: only the
    declared selection is asked, and only once, after the laps.

    Four cases, and the first two are the ones that used to be one. An
    **undeclared** selection leaves the choice exactly where it is today -- the
    Agent calls ``eval.request_final`` in the session that follows these laps
    -- but it is recorded as undeclared, because that is what it is.
    ``loop_selection()`` used to answer ``{"performer": "agent"}`` for a missing
    key and this function journalled it as ``loop_selection_declared``, so the
    record asserted a choice nobody had made and a reader could not tell a
    default from a decision. A **declared** ``{"performer": "agent"}`` is the
    same behaviour, decided.

    ``{"nobody": "<reason>"}`` is the structural zero and it infers nothing: no
    one chooses, so ``request_final`` is not called and the reason is on the
    record. It exists because that case is real and was unsayable -- a
    ``selection_free`` evaluation (``LayerEvaluation.selection_free``, which
    ``ConfiguredTaskSetup.finalize`` reads) reports a stack rather than
    selecting from it, so an upper layer's run genuinely ends with no final
    candidate. Note what is *not* done here: the loop's selection is not
    inferred from the evaluation's ``selection_free``, and ``selection_free`` is
    not checked against it. They are statements about two different things --
    what kind of thing the task's evaluation is, versus who chooses among the
    loop's candidates -- and deriving either from the other would be exactly the
    inference this change removes, in a new place. What the change does buy
    there is the absence of a lie: an undeclared selection on a
    ``selection_free`` task no longer claims that the Agent will finalize
    something the task never scores.

    An operation here is the loop choosing instead, which is a real change to
    what comes after it: once a candidate is selected the broker refuses
    anything that would spend (``EvalBroker._after_selection``), so the Agent
    session that follows these laps can read but not submit. That is recorded
    rather than left to be discovered.
    """
    declared = dict(config.loop_selection())
    if not declared:
        journal.append("loop_selection_undeclared", performer="agent", selected=False)
        return {"performer": "agent", "declared": False, "selected": False}
    if set(declared) == {"nobody"}:
        reason = str(declared["nobody"])
        journal.append("loop_selection_nobody", reason=reason, selected=False)
        return {"performer": "nobody", "declared": True, "selected": False,
                "reason": reason}
    if "plugin" not in declared and declared.get("performer") == "agent":
        journal.append("loop_selection_declared", performer="agent", selected=False)
        return {"performer": "agent", "declared": True, "selected": False}
    chooser = Operation.from_dict(declared)
    journal.append("loop_selection_declared", performer="plugin",
                   operation=chooser.name, selects=chooser.plugin)
    operator = resolve_one(chooser.plugin, package_root=config.package)
    clash = sorted(set(services) & set(SELECTION_CALL_KEYS))
    if clash:
        raise ValueError("run services may not take the selection's own call keys: "
                         + ", ".join(clash))
    said = operator({"options": dict(chooser.options),
                     "run_dir": Path(host.run_dir),
                     # ``LapOutcome.to_dict`` records the carried **names**, which
                     # is what belongs in a file; choosing needs the values -- the
                     # gate rows hold the attempt ids there is anything to choose
                     # between. This is the one caller that gets them.
                     "laps": tuple({"round": int(lap.round), "path": lap.path,
                                    "stopped": lap.stopped, "refused": bool(lap.refused),
                                    "carried": dict(lap.carried)} for lap in laps),
                     **dict(services)})
    if said is None:
        said = {}
    if not isinstance(said, Mapping):
        raise ValueError(f"loop.selection {chooser.name!r} returned "
                         f"{type(said).__name__}; it returns one mapping, which names "
                         "the attempt to finalize or nothing to leave the choice")
    attempt = said.get("attempt_id")
    reference = said.get("reference_id")
    if attempt is None and reference is None:
        journal.append("loop_selection_declined", operation=chooser.name,
                       note=str(said.get("note") or ""), selected=False)
        return {"performer": "plugin", "declared": True, "operation": chooser.name,
                "selected": False, "note": str(said.get("note") or "")}
    req = {"attempt_id": attempt} if attempt is not None else {"reference_id": reference}
    answer = broker.request_final(req)
    journal.append("loop_selection_made", operation=chooser.name,
                   selected=True, **{k: v for k, v in req.items()})
    # Said once, here, because this is where it becomes true.
    journal.append("agent_session_cannot_spend",
                   reason="a candidate is selected, so the Agent session that follows "
                          "these laps may read but not submit")
    return {"performer": "plugin", "declared": True, "operation": chooser.name,
            "selected": True, **{k: v for k, v in req.items()},
            "answer": dict(answer)}


def loop_services(host: Any, *, extra: Mapping[str, Any] | None = None,
                  driver: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The run's handles, from its registered resources and nowhere else.

    ``extra`` is what a selected task setup contributes beside them. It may
    neither take one of the platform's reserved call keys nor replace a
    platform handle: shadowing ``evaluate`` would route an operation's
    evaluations around the broker, and a service called ``inputs`` would
    shadow the declared hand-over itself.
    """
    from multivac_rsi.compute.lease import Requester
    from multivac_rsi.improvement_object import VersionLedger

    broker = host.evaluation_session()
    if broker is None:
        raise ValueError(
            "a configured loop requires the run's evaluation session to be "
            "bound before it executes; there is no second path to the evaluator")
    default_kind = str(broker.evaluation_target.get("candidate_kind") or "answers")
    eval_lock = threading.Lock()

    def evaluate(path: str | None = None, *, candidates: Any = None,
                 level: str | None = None, kind: str | None = None,
                 rationale: str = "", attempt_id: str | None = None,
                 changed_surface: str | None = None) -> dict[str, Any]:
        """Submit through the run's broker, at a level the session performs.

        No level names the billed gate score; an unbilled level must be one
        the run configuration declared, and the broker refuses any other --
        including the built-in probe when the run did not declare one, so a
        probe allowance is always on the record rather than assumed.
        """
        req: dict[str, Any] = {"kind": str(kind) if kind else default_kind,
                               "rationale": str(rationale or "")}
        # A task may require fields of every submission (epfl6 requires
        # rationale and changed_surface), and the monitor refuses a submission
        # that omits one. An operation knows which surface it staged; this
        # helper had no way to say it, so every algorithm submission was denied
        # before it reached the evaluator.
        if changed_surface is not None:
            req["changed_surface"] = str(changed_surface)
        if path is not None:
            req["path"] = str(path)
        if candidates is not None:
            req["candidates"] = [str(item) for item in candidates]
        if level is not None:
            req["level"] = str(level)
        if attempt_id is not None:
            req["attempt_id"] = str(attempt_id)
        with eval_lock:
            return broker.submit_attempt(req, requester=Requester.HOST)

    ledger = broker.object_ledger
    if ledger is None:
        ledger = VersionLedger(Path(host.run_dir) / LOOP_DIR / "versions")
    objects = {declaration.object_id: declaration
               for declaration, _root in broker.improvement_objects}
    services: dict[str, Any] = {
        "evaluate": evaluate,
        "model": _model_handle(host, driver),
        "levels": broker.performed_levels(),
        "workspace": Path(broker.workroot),
        "ledger": ledger,
        "objects": objects,
        "object_roots": {declaration.object_id: Path(root)
                         for declaration, root in broker.improvement_objects},
        "declaration": next(iter(objects.values()), None),
        "record_result": ledger.record_result,
        "state": {},
    }
    # Where a ``script`` operation runs: an ``env`` lease on the run's own
    # gateway (CPU only, offline). Absent without compute, and the interpreter
    # then refuses rather than run the code in the controller.
    from multivac_rsi.script_lease import for_host
    scripts = for_host(host)
    if scripts is not None:
        services["script_leases"] = scripts
    for name, value in dict(extra or {}).items():
        if name in RESERVED_CALL_KEYS:
            raise ValueError(
                "run services may not take the platform's own call keys: " + name)
        if name in services:
            raise ValueError(
                f"run services may not replace the platform's {name!r} handle; "
                "the run's registered resources are what a loop operation is "
                "handed, and a substitute would be the bypass this wiring ends")
        services[name] = value
    clash = sorted(set(services) & set(RESERVED_CALL_KEYS))
    if clash:
        raise ValueError(
            "run services may not take the platform's own call keys: "
            + ", ".join(clash))
    return services


def _allocate_platform_step_id(
    round_num: int,
    structure: LoopStructure,
    credited_steps: set[str],
    *,
    sibling: int | None = None,
) -> str:
    """Pick the lowest unused experiment step id for a platform step and record it."""
    declared_experiment_steps = {
        f"round/{round_num}/{FRAMEWORK_OWNED_POSITION.value}/{idx}"
        for idx in range(len(structure.at(FRAMEWORK_OWNED_POSITION)))
    }
    used_step_ids = credited_steps | declared_experiment_steps
    eval_index = 0
    while True:
        base_id = f"round/{round_num}/{FRAMEWORK_OWNED_POSITION.value}/{eval_index}"
        candidate = Step(
            round=round_num,
            position=FRAMEWORK_OWNED_POSITION,
            index=eval_index,
            operation="evaluate",
            performer=Performer.PLATFORM,
            sibling=sibling,
        ).id
        if candidate not in used_step_ids and base_id not in declared_experiment_steps:
            if sibling is None and base_id in used_step_ids:
                eval_index += 1
                continue
            step_id = candidate
            break
        eval_index += 1
    credited_steps.add(step_id)
    return step_id


def evaluation_triggers(structure: LoopStructure) -> set[tuple[Position, str]]:
    """After which steps the framework-owned evaluation happens.

    The last ``change->experiment`` guard when the structure has one; a
    structure without that connection has it straight after whatever produced
    the candidate. Nested cycles are included, because a candidate produced
    inside a lower lap has to be scored before the lap above reads a verdict.
    Same rule as the algorithm-package harness, because it is the same hole in
    the cycle: evaluating is a stage name in neither framework.
    """
    out: set[tuple[Position, str]] = set()
    guards = structure.at(Position.CHANGE_TO_EXPERIMENT)
    if guards:
        out.add((Position.CHANGE_TO_EXPERIMENT, guards[-1].name))
    else:
        for position in CYCLE_ORDER:
            for operation in structure.at(position):
                # A bare ``{"performer": "agent"}`` position declares no
                # outputs, but the session may still return a candidate from
                # it (mixed mode); the evaluation fires only if one was staged.
                if "candidate" in operation.outputs or position in structure.agent_positions:
                    out.add((position, operation.name))
    for _position, operation in structure.newloops():
        if operation.newloop is not None:
            out |= evaluation_triggers(operation.newloop)
    return out



_TYPED_TAG = "__rsi_type__"


def encode_loop_state(value: Any) -> Any:
    """Losslessly encode loop ``state`` / ``carried`` values for ``checkpoint.json``.

    Round-trips ``set``, ``tuple``, ``Path``, and nested dicts/lists; fails
    closed with ``ValueError`` on non-finite floats or unserializable objects.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cannot serialize non-finite float in loop state: {value!r}")
        return value
    if isinstance(value, PurePath):
        return {_TYPED_TAG: "path", "value": str(value)}
    if isinstance(value, set):
        encoded_items = [encode_loop_state(item) for item in value]
        encoded_items.sort(key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
        return {_TYPED_TAG: "set", "items": encoded_items}
    if isinstance(value, tuple):
        return {_TYPED_TAG: "tuple", "items": [encode_loop_state(item) for item in value]}
    if isinstance(value, list):
        return [encode_loop_state(item) for item in value]
    if isinstance(value, Mapping):
        keys = list(value.keys())
        if all(isinstance(k, str) and k != _TYPED_TAG for k in keys):
            return {k: encode_loop_state(v) for k, v in value.items()}
        return {
            _TYPED_TAG: "mapping",
            "entries": [[encode_loop_state(k), encode_loop_state(v)] for k, v in value.items()],
        }
    raise ValueError(f"cannot serialize loop state value of type {type(value).__name__}")


def decode_loop_state(value: Any) -> Any:
    """Inverse of :func:`encode_loop_state`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [decode_loop_state(item) for item in value]
    if isinstance(value, Mapping):
        if _TYPED_TAG in value:
            kind = value.get(_TYPED_TAG)
            if kind == "path":
                raw_path = value.get("value")
                if "value" not in value or not isinstance(raw_path, str):
                    raise ValueError(f"malformed typed loop state 'path' entry: {value!r}")
                return Path(raw_path)
            if kind == "set":
                items = value.get("items")
                if "items" not in value or not isinstance(items, list):
                    raise ValueError(f"malformed typed loop state 'set' entry: {value!r}")
                return {decode_loop_state(item) for item in items}
            if kind == "tuple":
                items = value.get("items")
                if "items" not in value or not isinstance(items, list):
                    raise ValueError(f"malformed typed loop state 'tuple' entry: {value!r}")
                return tuple(decode_loop_state(item) for item in items)
            if kind == "mapping":
                entries = value.get("entries")
                if "entries" not in value or not isinstance(entries, list):
                    raise ValueError(f"malformed typed loop state 'mapping' entry: {value!r}")
                out_map = {}
                for entry in entries:
                    if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                        raise ValueError(f"malformed typed loop state 'mapping' pair: {entry!r}")
                    out_map[decode_loop_state(entry[0])] = decode_loop_state(entry[1])
                return out_map
            raise ValueError(f"unknown typed loop state tag: {kind!r}")
        return {k: decode_loop_state(v) for k, v in value.items()}
    raise ValueError(f"cannot decode loop state value of type {type(value).__name__}")


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".tmp.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class _RestoredStepRef:
    def __init__(self, step_id: str) -> None:
        self.id = str(step_id)


class _RestoredStepOutcome:
    def __init__(self, step_id: str) -> None:
        self.step = _RestoredStepRef(step_id)


class _RestoredLap:
    """Lap summary restored from ``loop/checkpoint.json`` for selection and summary."""

    def __init__(self, record: Mapping[str, Any]) -> None:
        summary = dict(record.get("summary") or {})
        self.round = int(summary.get("round") or 0)
        self.path = str(summary.get("path") or "")
        self.stopped = str(summary.get("stopped") or "")
        self.refused = bool(summary.get("refused"))
        self.refusal_kind = str(record.get("refusal_kind") or "")
        self.carried = dict(decode_loop_state(record.get("carried_values") or {}))
        step_ids = list(record.get("step_ids") or ())
        if not step_ids and isinstance(summary.get("steps"), list):
            step_ids = [str(row.get("step") or "") for row in summary["steps"] if isinstance(row, Mapping)]
        self.steps = tuple(_RestoredStepOutcome(sid) for sid in step_ids)
        self._summary = summary

    def to_dict(self) -> dict[str, Any]:
        return dict(self._summary)


def load_loop_checkpoint(run_dir: Path | str) -> dict[str, Any] | None:
    path = Path(run_dir) / LOOP_DIR / "checkpoint.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or legacy_identifiers.current(raw.get("schema_version")) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("unsupported or malformed loop/checkpoint.json")
    return dict(raw)


def loop_is_finished(run_dir: Path | str) -> bool:
    loop_dir = Path(run_dir) / LOOP_DIR
    summary_path = loop_dir / "summary.json"
    ckpt = load_loop_checkpoint(run_dir)
    if ckpt is not None:
        if ckpt.get("loop_finished") is True and summary_path.is_file():
            return True
        return False
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return summary.get("failure") is None
    return False


def load_loop_summary_report(run_dir: Path | str) -> dict[str, Any]:
    loop_dir = Path(run_dir) / LOOP_DIR
    summary = json.loads((loop_dir / "summary.json").read_text(encoding="utf-8"))
    versions = summary.get("structure_versions") or ()
    structure_version = versions[-1].get("version") if versions else None
    laps_out = []
    for lap in summary.get("laps") or ():
        step_ids = [row.get("step") for row in (lap.get("steps") or ()) if isinstance(row, Mapping)]
        laps_out.append({
            "round": lap.get("round"),
            "steps": step_ids,
            "stopped": lap.get("stopped") or "",
            "refused": bool(lap.get("refused")),
            "carried": list(lap.get("carried") or ()),
        })
    return {
        "schema_version": summary.get("schema_version") or SCHEMA_VERSION,
        "rounds_configured": summary.get("rounds_configured"),
        "rounds_run": summary.get("rounds_run"),
        "structure_replacements": list(summary.get("structure_replacements") or ()),
        "structure_patches": list(summary.get("structure_patches") or ()),
        "structure_version": structure_version,
        "resolved_operations": list(summary.get("resolved_operations") or ()),
        "free_positions": list(summary.get("free_positions") or ()),
        "agent_positions": list(summary.get("agent_positions") or ()),
        "unoccupied": dict(summary.get("unoccupied") or {}),
        "stopped": summary.get("stopped") or "",
        "selection": summary.get("selection"),
        "laps": laps_out,
    }


_APPEND_LOCK = threading.Lock()


def _append(path: Path, row: Mapping[str, Any]) -> None:
    with _APPEND_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    default=str) + "\n")


def store_definitions(store: Any, journal: Any, definitions: Mapping[str, Any], *,
                      author: str, round_: int) -> list[str]:
    """Write what a patch defined into ``loop/opdefs`` and journal each one."""
    refs = []
    for ref, definition in dict(definitions or {}).items():
        stored, new = store.put(definition, author=author, round_=round_)
        name, _, digest = stored.partition("@")
        journal.append("loop_op_defined", round=round_, name=name, digest=digest, ref=stored,
                       kind=definition.get("kind"), author=author, new=bool(new))
        # The review every new definition gets (design 3.7): a script naming
        # an evaluator-side path was refused before it got here, so for one
        # this records the clean result; a template is reviewed and recorded.
        from multivac_rsi.op_definitions import path_flags
        journal.append("loop_op_reviewed", round=round_, ref=stored, kind=definition.get("kind"),
                       rule="opdef-path-scan", flags=path_flags(definition), author=author)
        refs.append(stored)
    return refs


#: How many laps in a row may end without producing anything before the loop
#: stops of its own accord.
#:
#: The number is from the runs, not from taste. Longest streak of consecutive
#: laps that produced nothing, read out of the six colour-safety runs' own
#: ``loop/laps.jsonl``: acc09g-1124a **5**, acc10h-1124a 2, acc13h-1124a 1, the
#: other three 0 -- and acc09g went on to finish ``ok=True`` with 29 of its 30
#: attempts and a held-out 19.1602, so five in a row is ordinary search
#: behaviour and a bound has to sit well clear of it. Twenty is four times that,
#: and it is cheap where the alternative is not: twenty laps of a loop that
#: refuses every one cost under a second and about 17 kB, against the 540,000 s
#: wall and the tens of GB that the measured 268 laps/s extrapolates to.
#:
#: A lap that refuses its candidate counts the same as one whose operation
#: refused its inputs: both produced nothing, and a loop doing either twenty
#: times in a row is not going anywhere. A lap that completes resets the count.
REFUSED_LAPS_CAP = 20

#: Laps in a row in which at least one evaluation settled and none measured
#: anything, after which the loop stops (:data:`UNMEASURED_LAPS`). A lap in
#: which no evaluation settled neither counts nor resets the count; one that
#: measured anything resets it. Read from ``EvalBroker.evaluation_tally``.
#:
#: Since 2026-11-27 an evaluation whose leases never became usable is that
#: candidate unmeasured instead of the run ended (acc11o-1126a ended at 8 of 30
#: attempts on one). Without a bound of its own, a broken evaluator pool would
#: then spend every lap of an ``until_stop`` loop on nothing. Not
#: :data:`REFUSED_LAPS_CAP`'s 20: a 30-attempt run would burn two thirds of
#: itself first, and every such lap can cost two ``ready_timeout_s`` waits per
#: evaluation lease. Three is the review's number for "the pool is broken, not
#: unlucky".
UNMEASURED_LAPS_CAP = 3

#: The stops this loop gives itself, named so that a reader of
#: ``summary.json`` or the journal is told which one it was rather than finding
#: an empty string.
REFUSED_LAPS = "refused_laps_exhausted"
CONFIG_STRUCTURE_REFUSED = "configured_structure_refused"
ROLLBACK_FAILED = "structure_rollback_failed"
UNMEASURED_LAPS = "unmeasured_laps_exhausted"

#: Which operations have to be told the file inside the part, by name, from the
#: registry that resolves operation names:
#: ``multivac_rsi.loop_operations.PART_FILE_OPERATIONS``. Keyed to the operation
#: because a module is not uniform -- ``rsihub.select`` reads the ledger and
#: ``rsihub.analyze`` rewrites the part -- and because a declared operation's
#: plugin field is a bare registered name, which no module string matches.
#:
#: The limit is stated rather than left to be discovered: an operation out of a
#: task package (``package:ops.py:fn``) resolves to no registered name and its
#: options are not checked here.


def part_file_refusal(declaration: Any, roots: Mapping[str, Any],
                      options: Mapping[str, Any]) -> str | None:
    """Why this operation's ``options`` do not name a file it could rewrite.

    Asked of the real validator rather than of a copy of its rule: the part is
    located the way the operation would locate it and ``target_inside`` is
    called with the options as given, so this cannot drift from what the lap
    would do. Only a refusal the operation could answer is returned -- one about
    the run's own setup (no mutable part, no bound root) is not this patch's
    fault and is left for the lap to raise.
    """
    from multivac_rsi.loop_operations.part_edit import (PartEditRefused, mutable_part,
                                                        part_path, read_target,
                                                        target_inside)
    call = {"options": dict(options or {}), "object_roots": dict(roots or {}),
            "declaration": declaration}
    try:
        part = mutable_part(declaration,
                            flashrsi_role_wanted=(options or {}).get("part_role") or None)
        source = part_path(call, declaration, part)
    except PartEditRefused:
        return None
    if not source.is_dir() and not source.exists():
        return None
    try:
        read_target(call, source, target_inside(call, source))
    except PartEditRefused as error:
        return str(error) if getattr(error, "lap_recoverable", False) else None
    return None


def batch_size_refusal(options: Mapping[str, Any], levels: Mapping[str, Any]) -> str | None:
    """Why this operation would offer more candidates than a level will take.

    ``population`` is the search's own knob and the call it produces is one
    baseline plus that many variants -- 1 + 8 by default
    (``loop_operations.flashrsi.DEFAULT_POPULATION``). The cap is the level's
    ``max_candidates``, which no operation can read: ``grep -rn max_candidates``
    reaches ``eval_levels`` and nowhere else, which is why acc12g's layer could
    hand down a batch of 7 against a cap of 4 without seeing the conflict.

    Returns None rather than guessing when the level cannot be identified: an
    operation that names no ``evaluate_level`` and a run that performs more than
    one unbilled level leave nothing to check against.
    """
    from multivac_rsi.eval_levels import candidate_batch_refusal
    options = dict(options or {})
    if "population" in options:
        try:
            size = 1 + int(options["population"])
        except (TypeError, ValueError):
            return "options.population is a whole number of variants"
    else:
        return None
    named = str(options.get("evaluate_level") or "").strip()
    unbilled = {name: level for name, level in dict(levels or {}).items()
                if not getattr(getattr(level, "access", None), "billed", True)}
    if named:
        level = dict(levels or {}).get(named)
    elif len(unbilled) == 1:
        level = next(iter(unbilled.values()))
    else:
        return None
    if level is None or getattr(level, "access", None) is None:
        return None
    return candidate_batch_refusal(level, size)


def stored_definition(opdefs: Any, extra: Mapping[str, Any] | None = None) -> Any:
    """Resolve an op definition reference the way a lap would, or to None.

    ``extra`` is what the arriving patch defines: at a boundary and in an
    operator patch the definitions are not in the store yet -- they are written
    only once the patch takes effect -- so a check that read the store alone
    would see nothing for the very operation being inserted.
    """
    known = dict(extra or {})

    def resolve(ref: Any) -> Any:
        if not isinstance(ref, str) or not ref:
            return None
        if ref in known:
            return known[ref]
        if opdefs is None:
            return None
        try:
            return opdefs.get(ref)
        except Exception:  # noqa: BLE001 - an unreadable definition is the lap's to refuse
            return None

    return resolve


def level_refusal(options: Mapping[str, Any], levels: Mapping[str, Any],
                  definitions: Any = None) -> str | None:
    """Why the level this operation would evaluate at is not one it may use.

    The two arrival checks FIX-2 asked for and the first version left out: a
    level this run does not perform, and a level that bills.
    ``loop_operations.declared._unbilled`` refuses both at the lap, in these
    words; saying it when the structure arrives means the patch is refused
    instead of the run's next lap, and on an ``until_stop`` lower, instead of
    every lap after it.

    Checked only for an operation whose definition this run can read and which
    declares ``max_evaluations > 0``, because that is the condition under which
    ``declared.script`` reaches ``_unbilled`` at all. An operation that asks for
    no evaluations never reaches that refusal, so it is not refused here: the
    part-file check was sent back by review for being wider than the validator
    it stands in for, and this one is held to the same line.
    """
    options = dict(options or {})
    if definitions is None:
        return None
    definition = definitions(options.get("definition"))
    if not isinstance(definition, Mapping):
        return None
    try:
        if definition.get("kind") == "atomic":
            caps = set(definition.get("capabilities") or ())
            wants = "probe_eval" in caps and int(definition.get("max_evaluations") or 0) > 0
        else:
            wants = int(definition.get("max_evaluations") or 0) > 0
    except (TypeError, ValueError):
        return None
    if not wants:
        return None
    named = options.get("evaluate_level")
    if not isinstance(named, str) or not named:
        return ("a script that asks for evaluations names options.evaluate_level, "
                "an unbilled level this run declared")
    pairs = dict(levels or {})
    if named not in pairs:
        return ("evaluate_level %r is not a level this run performs (%s)"
                % (named, ", ".join(sorted(pairs)) or "none"))
    billed = getattr(getattr(pairs[named], "access", None), "billed", None)
    if billed is True or (billed is None and named == "gate"):
        return ("evaluate_level %r is billed; a script's evaluations are performed "
                "only at an unbilled level" % named)
    return None


def atomic_part_refusal(declaration: Any, roots: Mapping[str, Any],
                        options: Mapping[str, Any]) -> str | None:
    """Pre-flight check that a mutable part exists and any explicit ``options.file`` is valid."""
    from multivac_rsi.loop_operations.part_edit import (
        PartEditRefused,
        mutable_part,
        part_path,
        validate_relative_part_path,
    )

    opts = dict(options or {})
    call = {"options": opts, "object_roots": dict(roots or {}), "declaration": declaration}
    try:
        part = mutable_part(declaration, flashrsi_role_wanted=opts.get("part_role") or None)
    except PartEditRefused as error:
        return str(error)
    source = None
    try:
        source = part_path(call, declaration, part)
    except PartEditRefused:
        source = None
    if source is not None and source.is_symlink():
        return "part source cannot be a symlink"
    if "file" in opts and opts["file"] is not None:
        source_is_dir = source.is_dir() if source is not None and source.exists() else True
        try:
            rel = validate_relative_part_path(opts["file"], source_is_dir=source_is_dir)
        except PartEditRefused as error:
            return str(error)
        if source is not None and source.exists():
            if not source.is_dir():
                if rel != source.name:
                    return (
                        f"this part is the single file {source.name!r}, so options.file "
                        f"{rel!r} names something it does not contain"
                    )
            else:
                target = source / rel
                source_res = source.resolve()
                cur = source
                for comp in rel.split("/"):
                    cur = cur / comp
                    if cur.is_symlink():
                        return f"options.file {rel!r} traverses a symlink"
                if not target.resolve().is_relative_to(source_res) or target.resolve() == source_res:
                    return f"options.file {rel!r} escapes the mutable part"
    return None


def options_refusal(structure: LoopStructure, services: Mapping[str, Any] | None,
                    definitions: Any = None) -> str | None:
    """Why the operations of ``structure`` cannot run as their options stand.

    Called when a structure arrives -- handed down at a boundary, or queued by
    the operator -- against the declaration and the levels the run already has.
    The first refusal is returned with the operation named: a patch is refused
    whole, so the author needs the first reason and not a list.
    """
    if not services:
        return None
    declaration = services.get("declaration")
    roots = services.get("object_roots") or {}
    levels = services.get("levels") or {}
    for position in CYCLE_ORDER:
        for operation in structure.at(position):
            options = dict(operation.options or {})
            plugin = str(operation.plugin or "")
            reasons = []
            registered = registered_operation(plugin)
            if declaration is not None and registered in PART_FILE_OPERATIONS:
                reasons.append(part_file_refusal(declaration, roots, options))
            if registered == "atomic" and definitions is not None:
                defn = definitions(options.get("definition"))
                if isinstance(defn, Mapping) and defn.get("kind") == "atomic":
                    caps = set(defn.get("capabilities") or ())
                    if declaration is not None and ("workspace_edit" in caps or "probe_eval" in caps):
                        reasons.append(atomic_part_refusal(declaration, roots, options))
                    if "model" in caps:
                        model_handle = services.get("model")
                        if (
                            isinstance(model_handle, NoModelConfigured)
                            or not model_handle
                            or not hasattr(model_handle, "complete")
                        ):
                            reasons.append(
                                "this operation declares 'model' capability, and this run has no configured model"
                            )
            reasons.append(level_refusal(options, levels, definitions))
            reasons.append(batch_size_refusal(options, levels))
            for reason in reasons:
                if reason:
                    return "%s (%s): %s" % (operation.name, plugin, reason)
    return None


def run_allowlist(chain: Any, config: Any, *, bridged: Mapping[str, Any] = ()) -> Any:
    """The plugin allow-list, fixed from the launch structure (``v0000``)."""
    from multivac_rsi.loop_patch import PluginAllowlist
    try:
        launch = chain.structure(chain.records()[0]["version"])
    except (IndexError, KeyError, OSError, ValueError):
        launch = None
    extra = []
    try:
        declared = dict(config.loop_selection() or {})
    except Exception:  # noqa: BLE001 - a config without a selection declares none
        declared = {}
    if isinstance(declared.get("plugin"), str):
        extra.append(declared["plugin"])
    return PluginAllowlist.for_launch(launch, extra=extra, bridged=bridged)


def apply_operator_patches(loop_dir: Path, chain: Any, journal: Any, *, round_: int,
                           package_root: Any = None, allowed: Any = None,
                           opdefs: Any = None,
                           services: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Apply what ``multivac-rsi run patch-loop`` queued, in the order it was queued.

    The operator is one more author, held to the same rule as a layer: the
    patch is written against a digest, and when that is not the structure
    this run is walking it is refused as ``conflict`` and the run goes on with
    what it had. Each file is moved to ``patches/applied`` or
    ``patches/refused`` beside an outcome record; nothing is deleted.
    """
    from multivac_rsi.loop_patch import (LoopPatchError, apply_patch, check_committed,
                                    pending_operator_patches, settle_operator_patch)

    out: list[dict[str, Any]] = []
    for path in pending_operator_patches(loop_dir):
        author = "operator"
        try:
            queued = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(queued, Mapping):
                raise LoopPatchError("a queued patch file is an object holding 'patch'")
            author = str(queued.get("author") or "operator")
            patch = queued.get("patch")
            current = chain.current()
            base = chain.structure(current["version"])
            if not isinstance(patch, Mapping) or patch.get("base_version") != current["digest"]:
                raise LoopPatchError(
                    f"written against {patch.get('base_version') if isinstance(patch, Mapping) else None}, "
                    f"and this run walks {current['version']} ({current['digest']})", code="conflict")
            from multivac_rsi.op_definitions import definer
            result = apply_patch(base, patch,
                                 define=definer(opdefs) if opdefs is not None else None)
            known = dict(result.definitions)
            check_committed(result.structure, package_root=package_root,
                            resolve=package_root is not None, allowed=allowed,
                            definitions=(lambda ref: known[ref] if ref in known
                                         else opdefs.get(ref)) if opdefs is not None else None)
            shape = options_refusal(result.structure, services,
                                    stored_definition(opdefs, result.definitions))
            if shape:
                # The same refusal a stale patch gets: this one is refused, the
                # structure is untouched and the run goes on with what it had.
                raise LoopPatchError(shape, code="options")
        except LoopPatchError as error:
            journal.append("loop_patch_refused", round=round_, author=author, kind="patch",
                           op_index=error.op_index, code=error.code,
                           reason=error.describe()[:600], source="operator")
            settle_operator_patch(loop_dir, path, applied=False,
                                  detail={"code": error.code, "op_index": error.op_index,
                                          "reason": error.describe(), "round": round_})
            continue
        except (OSError, ValueError, TypeError) as error:
            journal.append("loop_patch_refused", round=round_, author=author, kind="patch",
                           op_index=None, code="invalid", reason=str(error)[:600],
                           source="operator")
            settle_operator_patch(loop_dir, path, applied=False,
                                  detail={"code": "invalid", "reason": str(error), "round": round_})
            continue
        if result.definitions:
            store_definitions(opdefs, journal, result.definitions, author=author, round_=round_)
        row = chain.record(result.structure, kind="patch", author=author, round_=round_,
                           patch=dict(patch), note=str(queued.get("note") or patch.get("note") or ""))
        journal.append("loop_structure_patched", round=round_, version=row["version"],
                       parent=row["parent"], digest=row["digest"], author=author,
                       ops=ops_text(result.ops), source="operator")
        settle_operator_patch(loop_dir, path, applied=True,
                              detail={"version": row["version"], "round": round_})
        out.append({"structure": result.structure, "row": row, "ops": result.ops})
    return out


def evaluation_tally(broker: Any) -> dict[str, int] | None:
    """The broker's settled-evaluation counts, or None for a broker that keeps none."""
    read = getattr(broker, "evaluation_tally", None)
    return dict(read()) if callable(read) else None


def unmeasured_bound_reached(journal: Any, host: Any, round_: int, laps_: int) -> str:
    """Say that the loop stopped because its evaluations measured nothing, lap after lap."""
    journal.append("loop_unmeasured_laps_exhausted", round=round_, laps=int(laps_),
                   cap=UNMEASURED_LAPS_CAP)
    link = getattr(host, "layer_link", None)
    if link is not None and hasattr(link, "note_refusal"):
        link.note_refusal(
            round_=round_, step="", operation="", error_type="UnmeasuredLapsExhausted",
            text=("%d laps in a row evaluated candidates and measured none of them, which "
                  "is this loop's bound, so it stopped. The evaluations failed or measured no "
                  "unit; their records say which (an evaluator lease that never became "
                  "usable is the usual cause)." % laps_))
    return UNMEASURED_LAPS


def refusal_bound_reached(journal: Any, host: Any, round_: int, laps_: int,
                          lap: Any) -> str:
    """Say that the loop stopped because nothing was coming out of it.

    Journalled and handed up, because the point of the bound is that the stop is
    legible: a run that ends here has produced no attempt at all, and whoever
    wrote the structure -- the layer above, or the configuration -- is the one
    who can answer for it.
    """
    journal.append("loop_refused_laps_exhausted", round=round_, laps=int(laps_),
                   cap=REFUSED_LAPS_CAP, last_refusal=lap.refusal_kind or "candidate")
    link = getattr(host, "layer_link", None)
    if link is not None and hasattr(link, "note_refusal"):
        link.note_refusal(
            round_=round_, step="", operation="", error_type="RefusedLapsExhausted",
            text=("%d laps in a row produced nothing (the last by %s), which is this "
                  "loop's bound, so it stopped. Nothing was submitted, so no attempt "
                  "was spent; a structure that refuses every lap cannot be answered "
                  "by walking more of them."
                  % (int(laps_), lap.refusal_kind or "a refused candidate")))
    return REFUSED_LAPS


def run_configured_loop(host: Any, config: Any, *, setup: Any = None,
                        structure: LoopStructure | None = None,
                        session: Any = None,
                        resume: bool | None = None) -> dict[str, Any] | None:
    """Execute the run's declared loop, lap by lap.

    Before the Agent session, or -- with ``session`` (mixed mode,
    ``multivac_rsi.loop_session``) -- beside it, handing each Agent step to it.

    Returns the loop's report, or ``None`` for a structure with no operations
    and no session -- though the caller is expected not to call this at all in
    that case, so that the agent-driven path stays exactly what it was. With a
    session, a loop whose only steps are the Agent's is walked (Known Issue 10).
    """
    from multivac_rsi.eval_broker import EvalBrokerError

    structure = config.loop_structure() if structure is None else structure
    if structure.is_agent_driven and session is None:
        return None
    # What this run's rounds are is this run's own statement to the layer above
    # it (``layer_link.CYCLE_KINDS``): a layer cannot read it off its own
    # declaration, because ``loop_operations.layer.declare`` gives the base
    # cycle ``all_free`` whether an Agent session or this runner walks it. Said
    # here, where the runner is about to walk them, so it holds for the first
    # boundary and for the final review of a run that never reached one.
    declare = getattr(getattr(host, "layer_link", None), "declare_cycle", None)
    if callable(declare):
        declare("configured_loop")
    broker = host.evaluation_session()
    extra = None
    hook = getattr(setup, "loop_services", None) if setup is not None else None
    if callable(hook):
        extra = hook(host)
    services = loop_services(host, extra=extra, driver=config.loop_driver())
    evaluate = services["evaluate"]
    journal = host.trajectory_journal()
    loop_dir = Path(host.run_dir) / LOOP_DIR
    steps_log = loop_dir / "steps.jsonl"
    laps_log = loop_dir / "laps.jsonl"
    current: dict[str, Any] = {"round": 0, "step": None, "operation": None,
                               "candidate": None, "evaluated": False,
                               # What an operation of this lap said about the
                               # staged candidate's validity, if one said
                               # anything. Reset with the candidate.
                               "invalid": None,
                               # Once per run, not once per lap.
                               "reference": False,
                               # Step IDs already credited in the current lap (e.g. by a coarse operation).
                               "credited_steps": set()}

    def step_row(outcome: OperationOutcome) -> dict[str, Any]:
        """One ``steps.jsonl`` row: the outcome, and the structure it ran under."""
        row = outcome.to_dict()
        row["structure_version"] = walking["version"]
        try:
            operation = runner.structure.operation_at(outcome.position, outcome.step.index)
        except Exception:  # noqa: BLE001 - a nested or synthetic step has no row here
            operation = None
        if operation is not None and operation.name == outcome.operation and operation.plugin:
            row["plugin"] = operation.plugin
            # Which options this lap ran with, comparable across laps and
            # versions without copying them (a definition ref is among them).
            row["options_digest"] = hashlib.sha256(json.dumps(
                operation.options or {}, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
            pinned = (operation.options or {}).get("definition")
            if isinstance(pinned, str) and "@" in pinned:
                # A defined operation is its interpreter *and* the definition's
                # address: "prompt_edit@sha256:...".
                row["definition"] = pinned
                row["plugin_ref"] = (selection_name(operation.plugin) + "@"
                                     + pinned.partition("@")[2])
        return row

    state_lock = threading.Lock()
    eval_gate_lock = threading.Lock()
    thread_state = threading.local()

    def _new_slot() -> dict[str, Any]:
        return {
            "candidate": None,
            "candidates_by_sibling": {},
            "fanned_candidate": False,
            "evaluated": False,
            "evaluated_siblings": set(),
            "invalid": None,
            "invalid_by_sibling": {},
        }

    def _slot() -> dict[str, Any]:
        slot = getattr(thread_state, "slot", None)
        if slot is None:
            slot = _new_slot()
            thread_state.slot = slot
        return slot

    def before_step(step, operation):
        with state_lock:
            current["round"] = step.round
            # Kept so that an operation which raises can be named: the exception
            # leaves ``LoopRunner.lap`` with no step or operation in it.
            current["step"], current["operation"] = step.id, operation.name
        journal.append("loop_step_started", step=step.id,
                       operation=operation.name, position=step.position.value,
                       performer=operation.performer.value)

    def _evaluate_one(candidate: Any, *, sibling: int | None, invalid: Any) -> dict[str, Any]:
        rel = candidate.get("path") if isinstance(candidate, Mapping) else candidate
        surface = (candidate.get("changed_surface")
                   if isinstance(candidate, Mapping) else None)
        repeats = bool(candidate.get("repeats_earlier")) if isinstance(candidate, Mapping) else False
        if not isinstance(rel, str) or not rel.strip():
            raise CandidateRefused(
                "the staged candidate names no workspace-relative path the "
                "platform can evaluate; a 'candidate' output is a path, or a "
                "mapping whose 'path' is one")
        with state_lock:
            step_id = _allocate_platform_step_id(
                int(current["round"]),
                runner.structure,
                current["credited_steps"],
                sibling=sibling,
            )
        started = time.monotonic()
        if repeats:
            journal.append("loop_candidate_repeats", step=step_id, ok=False,
                           path=rel)
            raise CandidateRefused(
                "the staged candidate repeats a payload this run already "
                "submitted, which this task's monitor refuses, so it was not "
                "submitted; the operation said so itself")
        if invalid is not None:
            journal.append("loop_candidate_invalid", step=step_id, ok=False,
                           path=rel, checks=invalid.get("checks"),
                           probe=invalid.get("probe"))
            raise CandidateRefused(
                "an operation of this lap reported the staged candidate unfit "
                "to submit ('validation' with ok false), so the gate was not "
                "spent on it; the operation said so itself")
        with eval_gate_lock:
            if not current["reference"]:
                reference_evaluated(broker, journal,
                                    timeout_s=config.loop_reference_timeout_s())
                current["reference"] = True
            required = tuple(getattr(getattr(broker, "monitor", None), "rules", None)
                             and broker.monitor.rules.required_submission_fields or ())
            if "changed_surface" in required and not (surface or "").strip():
                raise CandidateRefused(
                    "this task requires 'changed_surface' on every submission and "
                    "the staged candidate does not state one; return the candidate "
                    "as a mapping whose 'changed_surface' names the part role that "
                    "changed, beside its 'path'")
            stated = (str(candidate.get("rationale") or "").strip()
                      if isinstance(candidate, Mapping) else "")
            try:
                submission = evaluate(path=rel, changed_surface=surface, rationale=stated or (
                    "framework-owned evaluation of the staged candidate at the "
                    "experiment position"))
            except EvalBrokerError as error:
                journal.append("loop_framework_evaluation", step=step_id,
                               ok=False, error=str(error))
                infrastructure = getattr(error, "infrastructure_failure", None)
                if infrastructure is not None:
                    journal.append("loop_evaluation_unmeasured", step=step_id,
                                   attempt_id=str(infrastructure.get("attempt_id") or ""),
                                   evaluation_handle=infrastructure.get("evaluation_handle"),
                                   lease_id=infrastructure.get("lease_id"),
                                   attempts=infrastructure.get("attempts"))
                    raise CandidateRefused(
                        "this candidate was not measured: its evaluator leases did not become "
                        "usable, after their fresh leases") from error
                raise StopLap("framework evaluation refused: " + str(error)) from error
            gate = candidate_evaluated(broker, journal, submission, step_id=step_id,
                                       timeout_s=config.loop_gate_timeout_s())
        _append(steps_log, {
            "schema_version": SCHEMA_VERSION, "step": step_id,
            "operation": "evaluate",
            "position": FRAMEWORK_OWNED_POSITION.value,
            "performer": Performer.PLATFORM.value,
            "attempt_id": gate.get("attempt_id"),
            "seconds": round(time.monotonic() - started, 3),
            "structure_version": walking["version"]})
        journal.append("loop_framework_evaluation", step=step_id, ok=True,
                       attempt_id=str(gate.get("attempt_id") or ""))
        return gate

    def after_step(outcome: OperationOutcome) -> Mapping[str, Any] | None:
        _append(steps_log, step_row(outcome))
        slot = _slot()
        if not outcome.nested:
            with state_lock:
                current["credited_steps"].add(outcome.step.id)
                current["credited_steps"].update(credit.step.id for credit in outcome.satisfied)
        produced = outcome.produced
        sib = outcome.step.sibling
        if not outcome.nested and produced.get("candidate") is not None:
            if sib is not None:
                if sib == 0:
                    slot["candidates_by_sibling"] = {}
                    slot["evaluated_siblings"] = set()
                    slot["invalid_by_sibling"] = {}
                slot["candidates_by_sibling"][sib] = produced["candidate"]
                slot["fanned_candidate"] = True
            else:
                slot["candidates_by_sibling"] = {}
                slot["evaluated_siblings"] = set()
                slot["invalid_by_sibling"] = {}
                slot["fanned_candidate"] = False
            slot["candidate"] = produced["candidate"]
            slot["evaluated"] = False
            slot["invalid"] = None
        validation = produced.get("validation")
        if (not outcome.nested and isinstance(validation, Mapping)
                and validation.get("ok") is False):
            if sib is not None:
                slot["invalid_by_sibling"][sib] = dict(validation)
            else:
                slot["invalid"] = dict(validation)
        if (outcome.position, outcome.operation) not in evaluation_triggers(
                runner.structure):
            return None
        if sib is not None:
            if sib in slot["evaluated_siblings"]:
                return None
            if sib in slot["candidates_by_sibling"]:
                candidate = slot["candidates_by_sibling"][sib]
            elif not slot["fanned_candidate"] and not slot["evaluated"]:
                candidate = slot["candidate"]
            else:
                candidate = None
            if candidate is None:
                return None
            invalid = slot["invalid_by_sibling"].get(sib, slot.get("invalid"))
            gate = _evaluate_one(candidate, sibling=sib, invalid=invalid)
            slot["evaluated_siblings"].add(sib)
            slot["candidates_by_sibling"].pop(sib, None)
            return {FRAMEWORK_OWNED_OUTPUT: gate}
        if slot["candidates_by_sibling"]:
            ordered = sorted(slot["candidates_by_sibling"].items(), key=lambda item: item[0])
            gates = [
                _evaluate_one(
                    cand,
                    sibling=sib_idx,
                    invalid=slot["invalid_by_sibling"].get(sib_idx, slot.get("invalid")),
                )
                for sib_idx, cand in ordered
                if sib_idx not in slot["evaluated_siblings"]
            ]
            for sib_idx, _cand in ordered:
                slot["evaluated_siblings"].add(sib_idx)
                slot["candidates_by_sibling"].pop(sib_idx, None)
            slot["evaluated"] = True
            return {FRAMEWORK_OWNED_OUTPUT: gates} if gates else None
        if slot["evaluated"]:
            return None
        candidate = slot["candidate"]
        if candidate is None:
            return None
        gate = _evaluate_one(candidate, sibling=None, invalid=slot.get("invalid"))
        slot["evaluated"] = True
        return {FRAMEWORK_OWNED_OUTPUT: gate}

    # A position declared the Agent's is executed, not recorded as skipped: the
    # request goes on a desk under the run and the loop's own driver answers it.
    bridged_ops = (config.compiled_library_operations()
                   if hasattr(config, "compiled_library_operations") else {})

    def build_runner(current: LoopStructure) -> LoopRunner:
        """One spelling, because a replaced loop is run by the same wiring.

        A loop handed down at a boundary differs from the declared one in its
        structure and in nothing else: the same package, run directory,
        services, desk and driver answer it, or the replacement would quietly
        be a different kind of run.
        """
        return LoopRunner(current, package_root=config.package,
                          run_dir=host.run_dir, services=services,
                          extra_operations=bridged_ops,
                          before_step=before_step, after_step=after_step,
                          outside_desk=desk_for_run(host.run_dir),
                          outside_options={"answer": driver_answers(services),
                                           "policy": outside_policy(host)},
                          session=session)

    resuming = bool(getattr(host, "resumed", False)) if resume is None else bool(resume)
    checkpoint_path = loop_dir / "checkpoint.json"
    summary_path = loop_dir / "summary.json"
    if resuming and loop_is_finished(host.run_dir):
        return load_loop_summary_report(host.run_dir)
    ckpt = load_loop_checkpoint(host.run_dir) if resuming else None
    chain = StructureChain(loop_dir / "structures")
    if ckpt is not None:
        current_row = chain.current()
        if current_row is None:
            raise ValueError("cannot resume configured loop: loop/structures chain is empty")
        if ckpt.get("structure_digest") != current_row.get("digest"):
            raise ValueError(
                f"checkpoint structure_digest {ckpt.get('structure_digest')!r} disagrees with "
                f"current structure chain {current_row.get('digest')!r}"
            )
        walking = dict(current_row)
        structure = chain.structure(walking["version"])
        completed_on = ckpt.get("completed_on")
    else:
        # Every structure this run walks is a version in loop/structures/, and the
        # layer above writes its patches against the digest of the current one.
        walking = dict(chain.ensure_initial(structure))
        # The version of the structure under which a lap last completed. A rollback
        # goes back to this and to nothing else: a structure that has only ever
        # refused is not evidence of anything that works.
        completed_on = None
    runner = build_runner(structure)
    package_root = getattr(config, "package", None)
    # Fixed here from the launch structure, so no committed structure widens
    # what the next one may select.
    allowed = run_allowlist(chain, config, bridged=bridged_ops)
    opdefs = OpDefStore(loop_dir / "opdefs")
    attach = getattr(getattr(host, "layer_link", None), "attach_structure", None)
    if callable(attach):
        attach(chain, package_root=package_root, allowed=allowed, opdefs=opdefs)
    rounds = config.loop_rounds()
    if rounds is None:
        # Declared "until_stop": the lap count is the stop policy's. Both ways
        # this can be unanswerable are refused now, not after the budget is
        # spent on laps nothing will end. ``broker`` is the one this function
        # already bound for the laps -- a second name for it here shadowed it
        # and left the gate step with None.
        if not hasattr(broker, "research_closed"):
            raise ValueError(
                'loop.rounds "until_stop" asks the run\'s stop policy when to '
                "stop, so it needs a bound evaluation session to ask")
        if broker.iteration_stop.mode == "agent_decides":
            raise ValueError(
                'loop.rounds "until_stop" needs a stop policy that can end '
                "research: iteration_stop.mode agent_decides never closes it, so "
                "the loop would not stop. Declare attempts, wall_time or score, "
                "or give loop.rounds a number")
    rounds_declared = "until_stop" if rounds is None else rounds
    reserve = config.loop_deadline_reserve_s()
    gate_timeout = config.loop_gate_timeout_s()
    reference_timeout = config.loop_reference_timeout_s()
    journal.append("loop_started", rounds=rounds_declared,
                   **({"agent_steps_by": "agent.session"} if session is not None else {}),
                   deadline_reserve_wall_s=reserve,
                   # Both waits, resolved, because one key used to set both and
                   # a reader could not tell what bounded the gate.
                   reference_timeout_s=reference_timeout,
                   gate_timeout_s=gate_timeout,
                   gate_timeout_from=("loop.gate_timeout_s"
                                      if gate_timeout != reference_timeout
                                      else "loop.reference_timeout_s"),
                   depth=structure.depth,
                   operations=sorted(runner.operations),
                   free_positions=[p.value for p in structure.free_positions()],
                   agent_positions=[p.value for p in structure.agent_positions],
                   unoccupied={p.value: row.reason
                               for p, row in structure.unoccupied.items()})
    laps: list[Any] = []
    replacements: list[dict[str, Any]] = []
    patches: list[dict[str, Any]] = []
    ended = ""
    closed = ""
    session_interrupted = False
    carried: dict[str, Any] = {}
    index = 0
    opening_sent_prior = False
    # The structure the configuration itself declares, checked the way a
    # handed-down one and an operator's patch are. It was the one arrival
    # ``options_refusal`` never saw, and it is the only structure that can
    # refuse on the first lap -- where ``completed_on`` is None, so there is no
    # earlier version to roll back to and every later lap refuses the same way.
    launch_refusal = options_refusal(structure, services, stored_definition(opdefs))
    if launch_refusal:
        journal.append("loop_structure_refused", round=0, author="config",
                       kind="compile", op_index=None, code="options",
                       reason=launch_refusal[:600], source="config")
        launch_link = getattr(host, "layer_link", None)
        if launch_link is not None and hasattr(launch_link, "note_refusal"):
            launch_link.note_refusal(round_=0, step="", operation="",
                                     error_type="StructureOptionsRefused",
                                     text=launch_refusal)
        ended = CONFIG_STRUCTURE_REFUSED
    #: What ended the loop other than its own stop conditions, and the
    #: exception to raise once this function has written the loop down.
    failure: dict[str, Any] | None = None
    pending: BaseException | None = None
    #: Laps in a row that produced nothing (see :data:`REFUSED_LAPS_CAP`).
    refused_in_a_row = 0
    #: Laps in a row whose evaluations measured nothing (:data:`UNMEASURED_LAPS_CAP`).
    unmeasured_in_a_row = 0
    if ckpt is not None:
        services["state"].update(dict(decode_loop_state(ckpt.get("state") or {})))
        carried = dict(decode_loop_state(ckpt.get("carried") or {}))
        index = max(0, int(ckpt.get("next_round") or 1) - 1)
        refused_in_a_row = int(ckpt.get("refused_in_a_row") or 0)
        unmeasured_in_a_row = int(ckpt.get("unmeasured_in_a_row") or 0)
        current["reference"] = bool(ckpt.get("reference_done"))
        laps = [_RestoredLap(row) for row in (ckpt.get("laps") or ())]
        replacements = list(ckpt.get("replacements") or ())
        patches = list(ckpt.get("patches") or ())
        opening_sent_prior = bool(ckpt.get("session_opening_sent"))

    def _session_opening_sent() -> bool:
        if opening_sent_prior:
            return True
        if session is None:
            return False
        if getattr(session, "opening_sent", False):
            return True
        return any(
            row.get("performed") or int(row.get("turns") or 0) > 0
            for row in getattr(session, "history", ())
        )

    def _save_checkpoint(*, next_round: int, loop_finished: bool,
                         checkpoint_laps: list[Any] | None = None) -> None:
        saved_laps = laps if checkpoint_laps is None else checkpoint_laps
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "next_round": int(next_round),
            "refused_in_a_row": int(refused_in_a_row),
            "unmeasured_in_a_row": int(unmeasured_in_a_row),
            "completed_on": completed_on,
            "reference_done": bool(current["reference"]),
            "carried": encode_loop_state(carried),
            "state": encode_loop_state(services["state"]),
            "laps": [
                {
                    "summary": lap.to_dict(),
                    "carried_values": encode_loop_state(dict(lap.carried)),
                    "refusal_kind": getattr(lap, "refusal_kind", ""),
                    "step_ids": [row.step.id for row in lap.steps],
                }
                for lap in saved_laps
            ],
            "replacements": replacements,
            "patches": patches,
            "loop_finished": bool(loop_finished),
            "session_opening_sent": _session_opening_sent(),
            "structure_digest": walking.get("digest"),
        }
        _write_atomic_json(checkpoint_path, payload)
    try:
        # ``not ended`` rather than ``True``: a launch structure that was refused
        # has already named this loop's stop, and there is no lap to walk.
        while not ended:
            index += 1
            if rounds is None:
                closed = broker.research_closed() or ""
                if closed:
                    journal.append("loop_stop_policy_closed", round=index, reason=closed)
                    break
            elif index > rounds:
                break
            # The boundary, and only the boundary. A deadline is checked after the
            # declared rounds and the stop policy, because a loop that has run
            # every lap it was asked for finished -- it was not cut short -- and
            # before the wait on the layer above, because waiting costs the wall
            # time this check has just decided not to spend.
            reading = wall_deadline_passed(host, reserve)
            if reading is not None:
                ended = WALL_DEADLINE
                journal.append("loop_wall_deadline_reached", round=index, **reading)
                break
            if index > 1:
                if getattr(host, "_driver_service_follows_selection", False):
                    broker = host.evaluation_session()
                    if broker is not None and callable(getattr(broker, "best_candidate_weights", None)):
                        active = getattr(broker, "active_evaluations", None)
                        if not callable(active) or int(active()) == 0:
                            from multivac_rsi.managed_driver import sync_managed_driver_to_selection
                            sync_managed_driver_to_selection(
                                host, broker.best_candidate_weights(), allow_quiescent_shared=False
                            )
                released = await_the_layer_above(host, journal, index - 1)
                if released is None:
                    ended = "controller_stop"
                    break
                handed = released.get("loop") or {}
                changed = False
                if handed:
                    # ``apply_loop`` / ``apply_patch`` validated this and stored the
                    # structure's own serialisation, so reading it back is
                    # ``from_dict`` and not a second parse of a configuration form.
                    structure = LoopStructure.from_dict(dict(handed["loop"]))
                    kind = str(handed.get("kind") or "replace")
                    shape = options_refusal(
                        structure, services,
                        stored_definition(opdefs, handed.get("definitions")))
                    if shape:
                        # Checked here because the alternative is the lap: on
                        # 2026-11-24 three two-layer runs committed a structure
                        # at a boundary and died on its first lap, each with one
                        # of thirty submissions spent. The patch is refused, the
                        # run keeps the structure it was walking, and the reason
                        # goes to the layer that wrote it.
                        journal.append("loop_patch_refused", round=index,
                                       author=str(handed.get("author") or "layer_above"),
                                       kind=kind, op_index=None, code="options",
                                       reason=shape[:600], source="layer_above")
                        link = getattr(host, "layer_link", None)
                        if link is not None and hasattr(link, "note_refusal"):
                            link.note_refusal(round_=index, step="", operation="",
                                              error_type="StructureOptionsRefused", text=shape)
                        structure = chain.structure(walking["version"])
                        handed = {}
                if handed:
                    if handed.get("definitions"):
                        store_definitions(opdefs, journal, handed["definitions"],
                                          author=str(handed.get("author") or "layer_above"),
                                          round_=index)
                    row = chain.record(structure, kind=kind,
                                       author=str(handed.get("author") or "layer_above"),
                                       round_=index, patch=handed.get("patch"),
                                       note=str(handed.get("note") or ""),
                                       ledger_version=handed.get("version") or None)
                    walking = dict(row)
                    if kind == "patch":
                        patches.append({"round": index, "version": row["version"],
                                        "parent": row["parent"], "author": row["author"],
                                        "ops": list(handed.get("ops") or ())})
                        journal.append("loop_structure_patched", round=index,
                                       version=row["version"], parent=row["parent"],
                                       digest=row["digest"], author=row["author"],
                                       ops=ops_text(handed.get("ops") or ()))
                    else:
                        replacements.append({"round": index, "version": handed.get("version"),
                                             "depth": structure.depth,
                                             "note": handed.get("note") or ""})
                        journal.append("loop_structure_replaced", round=index,
                                       version=handed.get("version"), depth=structure.depth,
                                       structure_version=row["version"], parent=row["parent"],
                                       operations=sorted(
                                           op.name for _p, ops in structure.operations.items()
                                           for op in ops))
                    changed = True
                # An operator's patches (``multivac-rsi run patch-loop``) take effect at
                # the same boundary, after the layer's, each against what is
                # current by then -- so a stale one is refused, not merged.
                for applied in apply_operator_patches(loop_dir, chain, journal, round_=index,
                                                      package_root=package_root, allowed=allowed,
                                                      opdefs=opdefs, services=services):
                    structure = applied["structure"]
                    walking = dict(applied["row"])
                    patches.append({"round": index, "version": walking["version"],
                                    "parent": walking["parent"], "author": walking["author"],
                                    "ops": applied["ops"]})
                    changed = True
                if changed:
                    runner = build_runner(structure)
            with state_lock:
                current.update(round=index, candidate=None, evaluated=False, invalid=None, credited_steps=set())
            thread_state.slot = _new_slot()
            before = evaluation_tally(broker)
            lap = runner.lap(index, carried=carried)
            laps.append(lap)
            carried = dict(lap.carried)
            _append(laps_log, lap.to_dict())
            after = evaluation_tally(broker)
            if before is not None and after is not None:
                settled = after["attempted"] - before["attempted"]
                if after["measured"] > before["measured"]:
                    unmeasured_in_a_row = 0
                elif settled > 0:
                    unmeasured_in_a_row += 1
                    journal.append("loop_lap_unmeasured", round=index, evaluations=settled,
                                   in_a_row=unmeasured_in_a_row, cap=UNMEASURED_LAPS_CAP)
                    if unmeasured_in_a_row >= UNMEASURED_LAPS_CAP:
                        ended = unmeasured_bound_reached(journal, host, index,
                                                         unmeasured_in_a_row)
                        _save_checkpoint(next_round=index + 1, loop_finished=False)
                        break
            if lap.refusal_kind:
                # An operation refused the inputs it was given: its options, its
                # target, the size of the batch it offered. That ends this lap
                # and nothing more. Before this, the exception left
                # ``LoopRunner.lap`` and ended the whole run -- which is how
                # acc12g-1124a, acc13h-1124a and acc14o-1124a each finished
                # 2026-11-24 with one of their thirty submissions, every one of
                # them on the first or second lap after the layer above rewrote
                # the structure.
                #
                # The text is not in this row, by the same rule as the outer
                # handler's: what is kept here is the type, the round and the
                # operation. The text goes where it can be acted on.
                journal.append("loop_operation_refused", round=index,
                               step=current.get("step"), operation=current.get("operation"),
                               error_type=lap.refusal_kind)
                link = getattr(host, "layer_link", None)
                if link is not None and hasattr(link, "note_refusal"):
                    # The layer above wrote the operation, so it is the only
                    # party that can answer the refusal -- and each of those
                    # three messages already named the fix ("set options.file to
                    # one of design.py, run.sh"). It reads this off ``status()``
                    # at the next boundary.
                    link.note_refusal(round_=index, step=str(current.get("step") or ""),
                                      operation=str(current.get("operation") or ""),
                                      error_type=lap.refusal_kind, text=lap.stopped)
                if completed_on is not None and walking.get("version") != completed_on:
                    # Back to the structure that last completed a lap. Appended
                    # as a new version rather than rewound: ``loop/structures/``
                    # is the record of what this run walked, and a rollback is
                    # one more thing it walked, not an erasure of the attempt.
                    from_version = walking.get("version")
                    try:
                        row = chain.record(chain.structure(completed_on), kind="rollback",
                                           author="platform", round_=index,
                                           note=("an operation of %s refused the inputs it "
                                                 "was given (%s), so the run went back to "
                                                 "%s, the last structure that completed a lap"
                                                 % (from_version, lap.refusal_kind,
                                                    completed_on)),
                                           rolled_back_from=from_version,
                                           rolled_back_to=completed_on)
                        structure = chain.structure(row["version"])
                    except (OSError, ValueError, KeyError) as error:
                        # The chain write is its own step and fails as itself. It
                        # used to reach the outer handler, which filed it as
                        # ``{"stage": "lap", "round": N}`` naming the operation
                        # that had refused -- a label that sends a reader to the
                        # wrong place for a full disk or a read-only directory.
                        journal.append("loop_structure_rollback_failed", round=index,
                                       from_version=from_version, to_version=completed_on,
                                       error_type=type(error).__name__)
                        ended = ROLLBACK_FAILED
                        break
                    walking = dict(row)
                    runner = build_runner(structure)
                    journal.append("loop_structure_rolled_back", round=index,
                                   from_version=from_version, to_version=completed_on,
                                   version=row["version"], error_type=lap.refusal_kind)
                refused_in_a_row += 1
                if refused_in_a_row >= REFUSED_LAPS_CAP:
                    ended = refusal_bound_reached(journal, host, index,
                                                  refused_in_a_row, lap)
                    _save_checkpoint(next_round=index + 1, loop_finished=False)
                    break
                _save_checkpoint(next_round=index + 1, loop_finished=False)
                continue
            if lap.refused:
                # One candidate was declined, not the loop. The operations ran and
                # the next lap produces a different candidate, so the round loop
                # goes on; ending the run here is what left ac001-val-gepa-20261105a
                # unable to answer a rejected child by trying another parent.
                journal.append("loop_candidate_refused", round=index,
                               reason=lap.stopped)
                refused_in_a_row += 1
                if refused_in_a_row >= REFUSED_LAPS_CAP:
                    ended = refusal_bound_reached(journal, host, index,
                                                  refused_in_a_row, lap)
                    _save_checkpoint(next_round=index + 1, loop_finished=False)
                    break
                _save_checkpoint(next_round=index + 1, loop_finished=False)
                continue
            if lap.stopped:
                # A stopped lap settled this round against the candidate; running
                # the remaining rounds would spend the budget on a loop that has
                # already refused to continue.
                ended = lap.stopped
                if session is not None and getattr(session, "_session_gone", False):
                    session_interrupted = True
                    _save_checkpoint(next_round=index, loop_finished=False,
                                     checkpoint_laps=laps[:-1])
                else:
                    _save_checkpoint(next_round=index + 1, loop_finished=False)
                break
            completed_on = walking.get("version")
            refused_in_a_row = 0
            _save_checkpoint(next_round=index + 1, loop_finished=False)
    except Exception as error:
        # An operation that raises used to take the loop out with it: no
        # selection, no summary.json and no ``loop_finished`` row, so a run
        # whose completed rounds were on disk in loop/laps.jsonl ended with
        # nothing that said the loop had ended or why, and those rounds were
        # never offered to the final selection. The exception still ends the
        # run -- the caller names the stage (``run_config`` ->
        # ``mark_failure_stage(error, "configured_loop")``) -- but not before
        # what the loop did get through is written down.
        #
        # The exception's text is not recorded here: an operation is a
        # plugin and its message is not known to be free of gold or
        # secrets, which is the rule for this journal. The type, the round
        # and the operation are what is kept; the text reaches the
        # controller's own report by being raised.
        pending = error
        failure = {"stage": "lap", "round": int(current.get("round") or index),
                   "step": current.get("step"), "operation": current.get("operation"),
                   "error_type": type(error).__name__}
        ended = ended or "operation_failed"
        journal.append("loop_operation_failed", **failure)
    stopped = ended or closed
    try:
        selection = perform_selection(host, config, journal, services=services,
                                      laps=laps, broker=broker)
    except Exception as error:
        # The selection is the loop's last act, and it can fail on its own (a
        # declared chooser that raises) or on the partial state a failed lap
        # left behind. The summary is what has to exist afterwards either way,
        # so this is recorded and then raised after the summary is written.
        selection = {"performer": None, "declared": None, "selected": False,
                     "failed": True, "error_type": type(error).__name__}
        journal.append("loop_selection_failed", error_type=type(error).__name__,
                       after=(failure or {}).get("error_type"))
        pending = pending if pending is not None else error
        failure = failure or {"stage": "selection", "error_type": type(error).__name__}
    summary = {"schema_version": SCHEMA_VERSION,
               "structure": structure.to_dict(),
               "depth": structure.depth,
               "rounds_configured": rounds_declared, "rounds_run": len(laps),
               # ``structure`` above is the one the last lap ran. When a layer
               # replaced it this is not the configuration's own, and these
               # rows are what say so rather than leaving a reader to find the
               # difference.
               "structure_replacements": replacements,
               # The typed edits, and every version the run walked.
               "structure_patches": patches,
               "structure_versions": [{key: row.get(key) for key in
                                       ("version", "parent", "digest", "author", "round", "kind")}
                                      for row in chain.records()],
               "resolved_operations": sorted(runner.operations),
               "coverage": {position.value: {"operations": list(row["operations"]),
                                             "anchor": row["anchor"].value,
                                             "outputs": list(row["outputs"]),
                                             "coarse": row["coarse"]}
                            for position, row in structure.coverage().items()},
               "free_positions": [p.value for p in structure.free_positions()],
               "agent_positions": [p.value for p in structure.agent_positions],
               "unoccupied": {p.value: {"vacancy": row.vacancy.value,
                                        "reason": row.reason}
                              for p, row in structure.unoccupied.items()},
               "stopped": stopped,
               # None on every loop that ended by its own conditions. Set when
               # an operation or the selection raised: which stage, which round,
               # which step and operation, and the exception's type.
               "failure": failure,
               "selection": selection,
               "laps": [lap.to_dict() for lap in laps]}
    (loop_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    if failure is None and not session_interrupted:
        _save_checkpoint(next_round=len(laps) + 1, loop_finished=True)
    journal.append("loop_finished", rounds_run=len(laps), stopped=stopped,
                   **({"failed_at": failure["stage"], "error_type": failure["error_type"]}
                      if failure else {}))
    if pending is not None:
        raise pending
    return {"schema_version": SCHEMA_VERSION,
            "rounds_configured": rounds_declared, "rounds_run": len(laps),
            # Both the file and the report carry this: a reader of the run
            # report is the one most likely to compare the operations below
            # against the configuration and find them different.
            "structure_replacements": replacements,
            "structure_patches": patches,
            "structure_version": walking["version"],
            "resolved_operations": sorted(runner.operations),
            "free_positions": [p.value for p in structure.free_positions()],
            "agent_positions": [p.value for p in structure.agent_positions],
            "unoccupied": {p.value: row.reason
                           for p, row in structure.unoccupied.items()},
            "stopped": stopped,
            "selection": selection,
            "laps": [{"round": lap.round,
                      "steps": [row.step.id for row in lap.steps],
                      "stopped": lap.stopped, "refused": bool(lap.refused),
                      "carried": sorted(lap.carried)} for lap in laps]}


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "LOOP_DIR",
    "SCHEMA_VERSION",
    "decode_loop_state",
    "encode_loop_state",
    "load_loop_checkpoint",
    "load_loop_summary_report",
    "loop_is_finished",
    "WALL_DEADLINE",
    "wall_deadline_passed",
    "evaluation_triggers",
    "outside_policy",
    "NoModelConfigured",
    "reference_evaluated",
    "loop_services",
    "run_configured_loop",
]
