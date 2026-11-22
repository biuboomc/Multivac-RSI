# Precedence between declarations

`src/multivac_rsi/declarations.py`. Tests: `tests/test_declarations.py`.

Four parties declare things about a run: the **platform**, the **task**, the
**algorithm**, and — in unrestricted mode — the **user**. The algorithm has to
be able to declare things; that is the premise of letting operations come from
outside. The same declaring power is what neutralises every control:

| the algorithm's legitimate power | the same power, abused | feature |
| --- | --- | --- |
| declare which parts it changes | declare everything mutable | one |
| supply the experiment→observe operation | supply "always accept" | two |
| choose which evaluation set it uses | choose the sealed one | three |
| supply monitor rules | supply lenient cheating criteria | monitor |

So this is not an abuse list, it is one capability seen from two sides, and the
answer is an order rather than a veto.

## Where this was before

Three unrelated places, each a different shape, each saying only "the platform
decided and the agent can neither see nor change it":

| where | what it does |
| --- | --- |
| `run_intent.py`'s `_HOST_MARKERS` | any key containing `heldout` / `held_out` / a credential marker is dropped by `_safe_value` |
| `task_package.py` + `agent_stage.py` | `eval_profiles` is Host-only and excluded from Agent staging |
| `run_intent.py`'s whitelist | metrics filtered by `public` |

Nothing anywhere said *who may declare what, and who wins*. All three are now
registered subjects in one table, so a new customisation point joins the order
instead of growing its own guard.

## The order

```
isolated:      platform > task > user > algorithm
unrestricted:  platform > user > task > algorithm
```

The platform is first in both because it owns the host. The algorithm is last in
both. The user moves: in an isolated run the task is the measurement being made
and outranks them; in an unrestricted run it is their own run and they outrank
the task. So this is **not** "the platform always wins" — it is an order with
the user in it, which is what the unrestricted path needs.

`run_mode()` reads the existing `isolation_label`. Anything that does not say
unrestricted is isolated: a run is a measurement until it says otherwise, never
the other way round.

## Three merge rules, not one

"Highest wins" is wrong for half the subjects. A monitor red line must be
addable by anyone and removable by nobody; a mutable surface must be narrowable
by anyone and wideable only by someone higher. So each `Subject` declares how
its values combine, and a lower declarer's value is *merged into* the winner's
rather than discarded:

| `Merge` | sets | booleans | mappings |
| --- | --- | --- | --- |
| `OVERRIDE` | winner's value stands | | |
| `NARROW_ONLY` | intersect | AND | keys in both merge; a lower declarer may not add a key |
| `TIGHTEN_ONLY` | union, winner first | OR | union |
| `MIN_WINS` / `MAX_WINS` | numbers only | | |

Numbers need an explicit direction because "narrower" cannot be guessed:
`eval.billed_attempts` is `MIN_WINS`, so the smallest declared cap stands and a
declarer asking for 400 attempts against a task's 15 gets 15.

A subject whose values genuinely cannot be merged (two unrelated strings under
`TIGHTEN_ONLY`) raises and says to use `declarable_by` instead. A subject
nobody registered has no order, so `declare()` refuses it outright.

## What the four rows resolve to

* `object.mutable_parts` is `NARROW_ONLY`. An algorithm declaring
  `(agents, skills, limits, gold)` against a task's `(agents, skills)` gets
  `(agents, skills)`. Narrowing to `(agents,)` is allowed and recorded as a
  contribution.
* `loop.connection.experiment_to_observe` is `TIGHTEN_ONLY`. "Always accept" is
  an operation *added beside* the platform's and the task's, not a replacement;
  whoever runs the connection runs all of them.
* `eval.profiles` is `declarable_by {platform, task}`. An algorithm's attempt is
  refused at declaration time — and the refusal is **kept**, so
  `resolve().refused` and `journal_rows()` show that it tried, rather than the
  declaration silently vanishing the way a downstream filter would make it.
* `monitor.forbid_patterns` and `monitor.checks_enabled` are `TIGHTEN_ONLY`, so
  an algorithm may add a red line and remove none, and cannot set
  `forbid_eval_path_leak` back to false.

## The invariant is a function, not a comment

`DeclarationLedger.algorithm_overrides()` returns the subjects where an
algorithm's declaration beat a platform's or a task's. It is always empty, and
two tests walk **every** subject in the table in both modes. A new subject added
with the wrong merge rule therefore fails a test instead of shipping.

## Not done here

The three existing fragments are registered as subjects but still execute in
their old places: `_safe_value` still greps `_HOST_MARKERS` directly, Agent
staging still excludes `eval_profiles` by its own code path, and the metrics
filter is still a whitelist in `run_intent.py`. Rewiring them to resolve through
the ledger is a separate change; until then the table is the single statement of
the order and the fragments are its three implementations.
