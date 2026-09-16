# RSI core (v1)

The v1 core is intentionally small.  It defines a workflow, not a domain
implementation:

```
initialization → execute → test/observe → brainstorm/reflect/improve → repeat
```

## Initialization

Initialization is a bootstrap/recomposition step.  The agent receives a work
container plus a view of resources exposed by a compatibility layer.  It may
organize existing models, code, tools, data and compute, and build the harness,
tests and workflow it needs.  The platform does not prescribe a memory system,
log format, artifact store or test framework.

The only readiness condition is that the agent can start one cycle.  The
agent's `InitializationResult.state` is optional metadata owned by the agent.

## Three blocks

* **Execute** applies the current plan to the selected subject in the supplied
  environment.  It may edit code, train weights, deploy a service, or run an
  experiment.  An open-source harness (dsh/codex/opencode/pi/stub) may be used
  *only* as this step's executor via `run_turn`; it is not the loop itself.
* **Test/Observe** uses internal tests (agent-supplied, human-supplied, or both)
  and observes the resulting state.  The hidden external evaluator is outside
  the agent-visible workflow and is authoritative for the human-defined goal.
* **Brainstorm/Reflect/Improve** diagnoses the algorithm, the environment and
  the evaluation process, then creates the next improvement plan.  It may
  choose any target exposed by the compatibility layer in open mode.

The core does not require the agent to retain every result.  It only offers
channels and a work container; the agent decides what to materialize for the
next cycle or for a higher-level RSI.

## Recursive use

Any running RSI process can be the subject of another RSI.  The same three
blocks and initialization contract are reused at every level.  A fixed root
evaluator, authority boundary and resource policy remain outside the
agent-controlled write surface.
