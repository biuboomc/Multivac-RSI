# The operator call contract, and why it is here

`rsiplat.loop_structure.Operation` carries a `plugin` string, declared `inputs`
and `outputs`, a `fanout`, a `placement` and a `performer`. What it does not
carry — and what nothing else in the platform states — is **what a
loop-operation plugin is called with and what it must return**. There is no ABC,
no result dataclass, no file contract, and no entry-point group.

RSIHub states its equivalent in `library/PROTOCOL.md`: one ABC per stage
(`pick`, `rollout`, `analyze`, `mutate`, `assess`, `reflect`, `decide`,
`annotate`), a result dataclass each, an `OperatorContext` with ten named
fields, a subprocess contract over environment variables (`EVOLVE_WORKSPACE`,
`EVOLVE_CHECKOUT`, `EVOLVE_RUN_DIR`, `EVOLVE_GENID`, `EVOLVE_PARENT`,
`EVOLVE_ROUND`, `EVOLVE_STAGE_TIMEOUT_S`, `EVOLVE_OPERATOR_TIMEOUT_S`), a
`--config` JSON argument, and a normative list of files
(`parents.json`, `rollout/summary.json`, `gate.json`, `record/fields.json`, …).
"Files, not classes, are normative."

So this document is the contract this acceptance harness invented, and its
existence is gap **F2-5**.

## The contract used here

An operator is a module-level callable reached through
`rsiplat.plugin_reference.resolve("rsiplat.loop_operations", …)`. It is called
with one mapping, `ctx`, and returns one mapping whose keys must include every
name in the operation's declared `outputs` — the runner refuses the step
otherwise, which is the only use the platform's `outputs` field gets anywhere.

| `ctx` key | what it is |
| --- | --- |
| `step` | the `Step.id` the platform rendered, e.g. `round/3/change/0` |
| `position` | the `Position` value this operation sits at |
| `round` | the lap number |
| `options` | the operation's own nested `options`, unread by the platform |
| `inputs` | the outputs of earlier steps in this lap, keyed by name |
| `state` | the run's mutable state: `archive`, `rows`, `parents`, `staged`, `policy`, `credit` |
| `ledger` | the `improvement_object.VersionLedger` |
| `declaration` | the resolved `ObjectDeclaration` for the primary object |
| `objects` | every declared object by id |
| `bench` | the epfl6 objective |
| `levels` | the configured `InvocationLevel`s by name |
| `splits` | the train / gate / sealed split names |
| `run_dir` | the run directory |
| `record_result` | bind one evaluator result to one version |
| `stage_candidate` | materialise, version and surface-check a candidate |

`placement` is honoured as `inline` only: every operator runs in the runner's
process. RSIHub runs operators as subprocesses precisely so that workspace code
is never imported into the framework, and `Placement.PROCESS` is a declared
value with no implementation anywhere — gap **F2-7**.

`fanout` is honoured as 1. `Step.id` has no coordinate for the *n*-th sibling of
a fanned-out operation, so `fanout: 8` would give eight versions the same
`produced_by` string — gap **F1-6**.

`Performer.HUMAN` and `Performer.AGENT` operations are logged and skipped: a
harness that could run them would be the agent transport, which is a different
thing from a loop runner.
