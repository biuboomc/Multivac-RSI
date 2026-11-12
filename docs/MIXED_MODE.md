# Mixed mode: Agent positions performed by the live Agent session

A configured loop can give some positions to algorithm operations and others to
the Agent. Before this, the loop ran to completion *before* the Agent session
existed, so a position declared the Agent's was answered by `loop.driver` with a
single number through the desk (`loop_host.driver_answers`). That is a model
call standing where the Agent was declared; it could not edit the workspace and
could not produce a candidate. Mixed mode makes the run's own Agent session
perform those positions.

## When it applies

`RunConfig.loop_hosts_agent_positions()`: the configuration **declares a
`loop`** and a lap of it has a step performed by `agent` (a bare
`{"performer": "agent"}` position, or a list operation with
`"performer": "agent"`, nested cycles included).

* No `loop` key: unchanged. The undivided loop (`LoopStructure.all_free()`) is
  still not walked; the session is never asked for positions.
* A loop with operations and no Agent step: unchanged. The laps run in
  `on_ready` before the session, exactly as before.

## Design: the loop runs beside the session and hands it turns

Fewest moving parts, reusing the two mechanisms that already exist: the
layer-session pattern of "the runner waits on the gate, then runs turns for an
activation" (`runner/own_loop.run_layer_session`), and the Agent's own file
protocol (`.rsi/agent_next.json`).

1. **Host.** Once evaluation is bound (`on_ready`, or before the local
   process), `loop_session.MixedLoop` binds a `SessionPositions` object as the
   gate's loop action and starts `run_configured_loop(..., session=...)` in a
   thread. The Agent session then starts as usual.
2. **Algorithm steps** run on the controller as before (same services, same
   broker, same `loop.driver`).
3. **An Agent step.** `LoopRunner.perform_in_session` calls
   `SessionPositions.perform(step, operation, inputs)`, which opens one
   *activation*: a turn prompt naming the position, step id, operation, its
   declared inputs (values, capped) and declared outputs, and how to return.
   It blocks until the session returns, declines, times out, or ends.
4. **Runner.** In the agent-owned branch, the runner asks `loop.describe`; if
   the run is in mixed mode it runs `run_position_session` first: it waits on
   `loop.await` (no model calls while algorithm steps run); for an activation
   it runs turns (the opening brief leads the first) until the Agent writes
   `.rsi/position_result.json` as `{"outputs": {...}}` or
   `{"declined": "<why>"}`. Every turn is reported with `loop.turn_end`
   (carrying the file when present). Between turns of one activation the
   Agent's own `agent_next.json` prompt continues it; a turn without a result
   gets a notice naming what is missing.
5. **Outputs** are validated by the host (every declared output present; a
   `candidate` is a workspace-relative path that exists, with every required
   submission field such as `changed_surface`) and then enter the lap exactly
   like a plugin's. A problem is sent back as the next turn's notice.
6. **Billing.** A `candidate` is billed by the framework-owned evaluation at
   `experiment` (`loop_host.after_step`), through the broker, as before. The
   Agent does not bill during the loop: while it runs the gate refuses the
   Agent's `eval.submit_attempt` at the billed gate level,
   `eval.submit_reference` and `eval.request_final` (code `loop_owned`).
   Unbilled levels the run declared stay open to it.
7. **After the loop.** `loop.await` answers `finished`; the same native
   session continues as an ordinary agent-owned session (`run_owned_session`)
   with a notice that the research is now its own -- unless the loop's
   declared selection already selected, in which case the session ends with
   `stop: "selected"`.

## Budget, ledger, evidence, deadlines, failure

* **Budget.** Agent turns spend through the Agent's own driver transport
  (budgeted proxy), algorithm steps through `loop.driver` wrapped by the same
  budget (`AgentContext.wrap_llm`). Gate attempts are billed by the broker as
  host requests, as for any configured loop.
* **Ledger / records.** `loop/steps.jsonl` has the Agent step as
  `performer: "agent"` with the outputs it returned and the note
  `performed by the run's Agent session in N turn(s)`; the trajectory has
  `loop_mixed_mode`, `loop_position_handed`, one `loop_position_turn` per turn
  and `loop_position_returned`; the loop report carries `session_positions`.
  The runner report carries `loop_positions`. Turns are in the native trace.
* **Deadlines.** Per activation: `loop.session_positions.timeout_s` (default
  3600) bounds how long the host waits for the session to *take* the position
  (`loop.await` returning it); once taken, the activation is bounded by
  `max_turns` (default 8, counted by the host) and the session deadline, not
  by wall time, because one dsh turn can run longer than an hour
  (v02acc-d4-20261112a lost its round-1 position that way). The
  session deadline still ends the runner; the loop's own wall deadline
  (`loop.deadline`) is still checked at round boundaries.
* **Failure.** A position not returned (declined, turn cap, timeout) refuses
  that lap's candidate if the step declares outputs (the next lap tries again)
  and is recorded `performed: false` otherwise. If the session ends, every
  later Agent step stops the loop (`StopLap`). A loop exception is re-raised
  on the main thread after the session ends. A mixed-mode run is not
  resumable, like any run with a configured loop.

## Known Issue 10

Closed for declared loops: a loop whose only declarations are `nobody`,
`framework` and the Agent now runs in mixed mode -- each lap hands the Agent
positions to the session, and a candidate the session returns at such a
position is billed (the bare Agent position counts as a candidate producer for
the framework evaluation when no `change->experiment` guard exists). Not
writing `loop` is still how a run says "full freedom".

## Configuration

```json
"loop": {
  "rounds": 2,
  "session_positions": {"timeout_s": 3600, "max_turns": 8},
  "positions": {"change": [{"name": "mutate", "performer": "agent",
                            "inputs": ["parent", "analysis", "evidence"],
                            "outputs": ["candidate", "mutation"]}], "...": "..."}
}
```

Example: `examples/run_configs/val_epfl6_rsihub_mixed.json` (RSIHub's observe
and reflect stages, `change` declared to the Agent).
