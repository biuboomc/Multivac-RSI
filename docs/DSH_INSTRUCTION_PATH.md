# Driving the loop from an instruction to a coding harness

A person says something to `dsh` in the ordinary way. Behind it the platform
runs an improvement loop, and what the loop produces is written back to the
real thing.

**This is one optional way to use the platform.** It is not a second product,
not a product form, and not a mode. There is no setting that turns it on and
nothing is built *around* the platform to support it: a run driven this way is
an ordinary run, and `Breakdown.render()` produces an ordinary run
configuration with nothing in it recording where it came from
(`test_the_rendered_configuration_says_nothing_about_where_it_came_from`).
Take the sentence away from the front and the platform is exactly as it was.

The usage is five steps:

1. a person instructs the harness;
2. the agent breaks that instruction into what the configuration can express —
   a task, an objective, a budget, what counts as an improvement;
3. the platform runs its internal iteration;
4. the result comes either from a measure the agent set, or from a deployment
   outside the platform that reports back;
5. the product is written back — to the harness, to weights, or to a skill.

## Where each step stands

| step | state | what runs |
| --- | --- | --- |
| 1 — the instruction | **running** | `instruction_breakdown.front_door_prompt()` composes the person's instruction with the format of the answer and nothing else. The harness turn itself is the platform's existing dsh adapter (`runner/engines.py`). |
| 2 — the breakdown | **running, and unchecked** | the agent writes `.rsi/breakdown.json`; `read_breakdown()` reads it; `render()` merges it into a run configuration the loader accepts. **Nothing checks that the breakdown is faithful to the instruction.** See below. |
| 3 — the iteration | **running (existing)** | unchanged platform machinery. What is new is only that a breakdown renders a configuration `multivac-rsi-run --check` accepts. |
| 4 — evaluation from outside | **running** | `human_step.execute_human_step()` — the path that did not exist. Both branches land here. |
| 5 — the write-back | **running for `copy`, declared for `reference`** | `write_back.write_back()`. A copy is verified; a reference cannot be, and says so. |

## Step 4: the position the platform does not perform

`loop_structure.Performer` is a closed enum — `AGENT`, `PLUGIN`, `HUMAN`.
`Performer(...)` coercion refuses an unknown string in
`Operation.__post_init__`, `Operation.from_dict` refuses a configured one, and
there is no `multivac_rsi.performers` entry-point group, so it is **not extensible
by configuration**
(`test_the_performer_set_is_closed_so_outside_execution_cannot_be_a_fourth_kind`).

That is not a problem to design around, because **external execution is
`HUMAN`**: the platform controls neither when such a step returns nor whether
what it reports is true, and it is paid for in the world rather than in
GPU-seconds — which is what `HUMAN` already means. A measure the agent sets for
itself is `AGENT`. Neither needs a new performer kind.

That is not a claim that the three values cover everyone who acts. They do not:
the platform itself, evaluating a candidate, has no name among them, which is
the same hole `FRAMEWORK_OWNED_POSITION` marks in the stage table — nothing an
operator declares fills the `experiment` block. That gap is open and is
recorded in `docs/IMPROVEMENT_LOOP_STEPS.md`; it is not a prerequisite for the
`HUMAN` path, which is why the two are kept apart.

What was missing was the execution. `human_operation()` was defined and
exported and had no caller outside `loop_structure.py`, so `HUMAN` was
declarable and nothing ran it. `multivac_rsi/human_step.py` is that path, and
executing such a step can only be three moves:

```python
from multivac_rsi.human_step import OutsideDesk, execute_human_step

desk = OutsideDesk(run_dir / "outside")
result = execute_human_step(operation, step, desk=desk)
```

1. **open** — the request is written to `<desk>/<step>/request.json`: what is
   asked, which metric, which direction, which inputs are handed over, and when
   it expires.
2. **wait** — until a result is deposited or the deadline passes. `now` and
   `sleep` are injectable, so a deadline can be reached in a test without a
   test that takes a day.
3. **record** — `returned`, `declined` or `unreturned`, written to
   `outcome.json` beside the request.

`declined` is kept apart from `unreturned` on purpose: somebody read the
request and said no, versus nobody answered. A loop that cannot tell those
apart cannot decide whether asking again is worth anything. `unreturned` is an
**outcome and not an error** — an external experiment that never comes back is
the ordinary case.

### What the run does about the silence

The deadline makes an unanswered request survivable; it does not say what
happens next, and for a while nothing did. The lap ended `unreturned`,
`record()` refused to write a number nobody reported, and the run went on —
defensible, but never a decision, because there was nothing to decide it with.
All three answers are now sayable, and the run says which:

| `unreturned` | what happens |
| --- | --- |
| `re_ask` | the request is reopened for another `deadline_s`, up to `re_asks` more times; the outcome's note records how many times it asked. Worth something when nobody saw the request, worth nothing when somebody saw it and will not answer — which is what `declined` already distinguishes |
| `carry_forward` | the lap ends with the candidate unmeasured and the run goes on. **The default**, because it is exactly what used to happen, so naming the policy changes no existing run |
| `stop` | the run ends. The outcome is written to the desk *first* and `OutsideStepStopped` is raised after, so a run that stops here can still say what it asked for and how long it waited. Not a `HumanStepError`: nothing was asked wrongly |

A run states these, together with the deadline, under its configured task
setup — `task_setup.options.overrides.outside_step` with `deadline_s`,
`unreturned` and `re_asks`. They land in `TaskSpec.extra["outside_step"]`, part
of the frozen run authority like every other override, and come back out
through `OutsidePolicy.from_task()`:

```python
from multivac_rsi.human_step import OutsidePolicy, execute_human_step

result = execute_human_step(operation, step, desk=desk,
                            policy=OutsidePolicy.from_task(host.task))
```

Before this the deadline was reachable from an operation's `options` and from a
caller's argument and from nowhere else — so the one place a deployer writes
could not say how long to wait — and the other two did not exist at all. The
order of precedence is narrowest first: the operation, then an explicit
argument, then the run, then the module default.

### How a person answers

A directory is deliberately dull: anything that can write a JSON file can
answer, so the platform never holds a connection open to something it does not
control.

```bash
python -m multivac_rsi.human_step list <desk-root>
python -m multivac_rsi.human_step report <desk-root> 'round/1/change->experiment/0' \
    --value 1.401 --by fleet-operator --note "two racks, 48 netlists"
python -m multivac_rsi.human_step report <desk-root> '<step>' --declined \
    --note "no maintenance window this quarter"
```

Answering a step nothing asked about is refused, and a result that is neither a
value nor a refusal is refused. What comes back is **data from outside the
platform**: it is parsed and bounds-checked and nothing more. None of the
refusals in that module is about whether the number is true, and none of them
should be mistaken for a check that it is.

### Declaring the position

Entirely in configuration, on the operation:

```json
{"positions": {"change->experiment": [{
  "name": "deploy_on_the_real_fleet",
  "performer": "human",
  "inputs": ["candidate"],
  "options": {
    "asks": "map the production netlists and report the mean LUT-6 ratio",
    "metric": "mean_lut_ratio",
    "objective": "minimize",
    "evidence_kind": "real_deployment",
    "deadline_s": 7200
  }}]}}
```

An option key nothing reads is refused rather than ignored, because a
misspelled `deadline_s` would otherwise silently mean "wait a day".
`LoopStructure.waits_on_a_person` is recursive, so a runner can learn before it
commits a lease that this loop contains a step it does not drive.

The `candidate` an outside step is handed is not produced by any operation in
that structure, so it has to be declared in `LoopStructure.available` —
otherwise the structure is refused for consuming what no earlier step produces.
`Breakdown.loop_structure()` sets it from the step's own `inputs`. That check
exists because a loop which consumes evidence it has not gathered yet used to
be accepted in silence; see `docs/IMPROVEMENT_LOOP_STEPS.md`.

## The kind of evidence is on the result, not in anyone's memory

Three kinds of claim reach the loop and they are not the same claim:

| kind | who produced it | pooled with the others? |
| --- | --- | --- |
| `sealed` | the platform, on material the candidate could not read | never |
| `agent_set` | the agent's own measure | never |
| `real_deployment` | observed outside the platform, reported back | never |

`evidence_kind.one_kind()` refuses a mixed collection and `pooled_mean()`
refuses mixed kinds *and* mixed metrics, so the averaging call site fails
instead of returning a plausible number. An **unmarked** result raises as well:
"nobody said where this came from" and "the platform measured it" are the two
things that must never be confused, so there is no default.

The mark rides in `VersionResult.detail`, which is why nothing in
`improvement_object.py` had to change. A result from outside is recorded with
`billed=False`: the work happened outside the platform's compute, and charging
it to the compute budget would bill the run for something it did not buy.

A real-deployment observation stays **outside** any comparison with the sealed
measure. It is an observation, not a measurement the platform can stand behind.

## Step 5: the write-back

Two modes, because two kinds of object cannot be treated alike.

* `copy` — the declared parts are staged beside the destination, re-digested
  there with the declaration that produced the version, and only then moved
  into place. The record says `verified=True` and names what was compared. A
  part is replaced **whole**, so a stale file from an older write-back does not
  survive beside a new skill.
* `reference` — nothing is copied. A pointer naming the version, where it lives
  and its per-part digests is written at the destination. Tens of GB of weights
  are not copied to prove they arrived, and whether the serving system reads
  the pointer is **not observable from the platform**. `verified=False`, with
  the reason on the record. A `WriteBackRecord` for a reference cannot be
  constructed with `verified=True` at all.

This is the honest half: some write-backs cannot be confirmed by the platform
and the interface has to exist for them regardless — what it must not do is
report them as confirmed. `WriteBackLog.unconfirmed()` is how you find them.

Two properties worth knowing before relying on it:

* **A refused write-back leaves the destination exactly as it was.** The
  obvious order — copy, then check — leaves the real harness holding unverified
  bytes when the check fails. Staging is why it does not.
* **A version whose location was overwritten cannot be written back.** A
  version is a reference plus a digest manifest, never a copy, so if the lap
  that produced it has since overwritten those files, its bytes are gone and
  the write-back is refused rather than shipping different bytes under that
  version's id. **A run that intends to write an older version back has to keep
  each lap's candidate in its own location** — the demonstration does, and
  records the refusal that happens when it does not.

## Step 2 has no check, and this is what one would have to compare

`Breakdown.faithfulness` has exactly one legal value, `unchecked`. Setting it
to anything else is refused, so every rendered breakdown carries the admission
with it. The gap is not a disclaimer; `FAITHFULNESS_COMPARISONS` names the four
comparisons:

1. **the objective** — does the metric and its direction measure the thing the
   instruction asked to improve, or a proxy for it;
2. **the scope** — is the task package, and the split the result is taken on,
   the material the instruction was about;
3. **the budget** — is what this run may spend what the instruction allowed;
4. **the bar** — is "better" here what the instruction would call better:
   against which reference, by how much, on which split.

Why there is no check yet is not that nobody got to it. Comparing a sentence
against a configuration needs an independent reading of the sentence, and that
reading is the capability under test — a check written from the same reading as
the breakdown agrees with it by construction. What can be built without that
circularity is narrower and worth doing: **three of the four can be put to the
person who gave the instruction** rather than to a model, as a confirmation
before the run starts, and the breakdown already keeps the instruction verbatim
so such a check has something to compare against. The fourth, the objective, is
the one that genuinely needs a second reader.

## Open questions, for the deployer rather than the code

* **The waiting deadline for an external experiment.** `DEFAULT_DEADLINE_S` is
  **one day** and is a default, not a decision: long enough for a person in
  another timezone to see the request and answer the next working morning,
  short enough that a request nobody noticed does not hold a lap — and the
  lease under it — open for a week. How long the platform *should* wait depends
  on what the experiment is, so an operation overrides it in
  `options["deadline_s"]` and a caller overrides it per call. A request cannot
  be opened without one.
* **What to do with an `unreturned` lap.** The platform records the outcome and
  ends the lap. Whether the loop should re-ask, carry the candidate forward
  unmeasured, or stop is a policy nobody has written.

## Running the demonstration

```bash
PYTHONPATH=src python3 scripts/dsh_instruction_path.py \
    --out artifacts/dsh-instruction-path
```

It asks for no compute, launches no run, and everything it creates is named
`dsh-instruction` so it cannot be mistaken for an arm of anything. It takes a
few seconds, three of which are a real deadline expiring.
`artifacts/dsh-instruction-path/summary.json` records, per step, whether it
`ran`, was `stood_in_for`, or was `not_reached` — including the two things that
are stood in for (the agent, and the external reporter) and the files whose
absolute paths were rewritten so the artifact carries nothing about one
machine.

What the committed artifact shows:

* lap 1 returns `1.401` from outside, recorded unbilled and marked
  `real_deployment`;
* lap 2 is never answered and ends `unreturned` after a real three-second
  deadline, with nothing recorded, because silence is not a measurement;
* **both branches of step 4 on one desk** — the agent's own measure runs
  through the same `OutsideDesk` as performer `AGENT` and lands on the same
  version marked `agent_set` (`1.38`, beside the reported `1.401`);
* pooling those two real rows is refused, and so is pooling all three kinds
  once a sealed row is added — the sealed one is constructed for that purpose
  and the artifact says so, because this script measures nothing with a sealed
  measure;
* the skill the loop produced is copied into `harness-we-ship` and verified;
* a weights object is written back by reference and recorded as unconfirmed;
* writing an older version back after its location was overwritten is refused
  and the destination is untouched.

## Not built

* **Nothing walks `steps()`.** There is still no runner that iterates a
  `LoopStructure`, dispatches each operation and hands the declared inputs
  over. `execute_human_step()` is the function such a runner calls for a
  `HUMAN` position; the `PLUGIN` and `AGENT` dispatch, and the runner itself,
  are not here. The demonstration calls `execute_human_step()` directly.
* **`run_config` does not accept a loop structure.** Its top-level field list
  is closed, so a configured run cannot yet carry `positions`. The breakdown
  renders the structure into its own document instead, and a run driven from a
  configuration file cannot reach a `HUMAN` position until that field exists.
  This is the one seam between step 2 and step 4 that is still open.
* **No live dsh turn was run.** The seam is implemented at the protocol level
  and the demonstration reads a breakdown from a file. The dsh SDK is not
  installed on the control host, so nothing here is evidence that an agent
  produces a good breakdown — only that a breakdown produced in that shape is
  accepted.
* **No breakdown can declare both branches at once.** A `Breakdown` names one
  source for its measure, so a run is sealed, or agent-set, or
  real-deployment. The demonstration exercises the agent branch outside the
  breakdown for that reason. Whether one loop should be allowed to take a
  measure from two sources — and what that would mean, given that the two
  cannot be compared — is not decided.
* **Nothing enforces the write-back at the end of a run.** `write_back()` has
  to be called; no boundary calls it, and no run configuration declares a
  target that the platform acts on.
* **`unreturned` has no policy.** See the open questions above.
