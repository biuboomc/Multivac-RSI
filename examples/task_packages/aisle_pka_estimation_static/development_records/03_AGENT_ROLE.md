# Why the Agent no longer sees any spectra (2026-11-19)

This record exists because the decision cost a run, and because it is a
trade-off rather than a fix. The package still declares the channel; what
changed is the harness self-improvement run, which declines it, and the
staging, which no longer puts a spectrum in that Agent's workspace at all.
Someone reading `observations.json` will find the channel intact and should
know why one of the two runs that use this package refuses it.

## What happened

`aisle-pka-harness-20261119a` ran for 4.4 hours, spent 4.33 card-hours and
13.26 M tokens, and submitted **no candidate at all**. Its journal ends with a
clean voluntary stop:

```
agent_session_end | FAIL | stop_reason=agent
self_iteration_promotion | reason=no finalized selected candidate
```

and the finalization says `"Agent did not finish and select a completed
candidate"`, `completed_attempts: 0`, `turns: 3`.

The retained trace says why. The Agent's own todo list, written in turn 1, has
three items in progress: submitting the reference evaluation (its job), then
"Build stdlib PNG decoder + plot geometry inspector; verify calibration
assumptions on dev images" and "Implement and validate scale-free pKa a..."
(not its job). Its tool use across the session was `bash` 65, `read` 11,
**`read_image` 27**, `skill` 2, `todo_write` 1. Its last message analyses the
indicator's two dissociations, states `{"pka": [5.2, 8.5]}` as a final answer,
and reports that it has written `{"stop": true}` to `.rsi/agent_next.json`. It
also believed its plan had been submitted.

So the Agent spent the run answering the task instead of improving the harness
whose sessions answer the task. Nothing in the run record said so: a
`stop_reason=agent` with `completed_attempts: 0` reads as a tidy finish.

## Why this package in particular

Of the four AISLE self-harness configurations, this was the only one that
declared `agent.driver.image_input`, and the only one whose Agent drifted. The
other three are text-only and their Agents stayed on the harness.

The image declaration was not incidental. This package declared an observation
channel for the Agent:

```json
{"id": "dev_spectra", "modality": "image", "delivery": "workspace_file",
 "paths": ["dev/instances/*/spectra/*.png"], "max_images": 18, "required": true}
```

with no `role`, which means `outer_agent`. `01_SPLITS.md` recorded it as the
dev split being "Agent-visible ... as the `dev_spectra` image channel". The
intent was reasonable: an Agent writing instructions about reading spectra can
look at the spectra those instructions will be read against.

That intent is what the run acted on. The channel required the driver to
declare image input, the declaration made DSH's `read_image` able to return an
image, and `read_image` is what the Agent used to do the task itself.

## What was changed

Two things, and the second only because the first made it necessary.

1. The Agent's own environment selects `RSI_DSH_FILE_TOOLS=shell`, so its DSH
   has no `read_image`. This is the per-role knob:
   `rsiplat.observation.capabilities` builds a role's binding from "the engine
   *as configured* -- the Agent's `agent.env`". It is not `image_input`, which
   is the served model's capability: one managed Driver serves the Agent and
   the evaluated sessions both, and `checked-plan-harness` refuses a run whose
   two declarations differ ("the sessions call the model the run's managed
   Driver serves"). Declaring the Agent text-only was tried first and was
   refused with exactly that message.
2. The harness self-improvement run declines the channel by name
   (`observation.roles.outer_agent.declines: ["dev_spectra"]`). With no image
   tool on that role, the observation preflight refuses the run outright --
   "role outer_agent cannot receive channel dev_spectra (image)" -- and a
   channel whose modality the role's own configuration removed is refused
   whether or not it is required. The preflight's own advice is to keep the
   tool or leave the channel out.

   This is a choice of the *run*, not of the package. `dev_spectra` is still
   declared and still `required: true`, and the solver-program run
   (`aisle_pka_estimation_static_configured.json`) still takes it: that run's
   Agent writes the program that reads the plots, its protocol tells it to look
   at them, and it keeps its image tool. Deleting the channel from the package
   broke that path for one commit; declining it in the one run that must not
   have it is the repair.

   Declining it is also not enough by itself. `plan_harness.stage` copied each
   agent-visible instance's *session* images into the Agent's workspace, so
   that the Agent could see what a session receives -- and a PNG in the
   workspace is the images whatever the brief says, since bash and the
   standard library decode one. (That is what the 20261119a Agent set out to
   do: "build stdlib PNG decoder" was its second todo.) So the staging now
   leaves the session images out while the Agent's own plan delivers no image
   channel, and a declined channel's sources leave that role's visible set
   with it.

   `declines` is new, and it is new because of this. A run could already drop
   an optional channel by listing the ones it takes, but leaving out a required
   one was refused outright -- the package marks required what the role must
   have, and until now one package could not serve two runs that disagree about
   that. Marking the channel optional instead would have been the wrong way
   round: "optional" is read by the capability preflight as "the package can do
   without it", and the solver-program run cannot. So the platform gained one
   field: a run may drop a required channel when it names it, and the resolved
   plan records the decision, so it shows in the plan's digest and in
   `control/observation.json` rather than looking like an omission.

`session_spectra` (declared for `inner_model`, delivered `session_inline`) and
the `instance_spectra` source are untouched. An evaluated session still sees
the spectra of the instance it answers, which is the whole task.

## The cost, stated plainly

The Agent can no longer look at a spectrum. It writes instructions for reading
plots it has never seen, and its only evidence about whether those instructions
work is what the sessions do with them: the per-instance gate feedback on
`practice` (plan validity and `feasible_rate`, with the checker's reason when a
plan was rejected) and the aggregate it gets back from each round.

That is a real loss, and it may make this task harder rather than easier. It
was accepted for two reasons. The first is that the Agent's product is a
harness, so the signal it should improve against is how the sessions perform,
not its own reading of a plot. The second is structural: an image-capable Agent
and `native_checkpoint` cannot coexist. `export_native_checkpoint` refuses any
trace carrying attachment dependencies, and an image tool result is exactly
that -- replaying the export's checks over this run's retained trace leaves
that as the single failing check, on 27 rows, one per `read_image` call. Both
`20261118g` and `20261119a` lost their checkpoint this way.

If the trade is later judged the wrong way, what has to come back is the
run's `declines` entry, the Agent's image tool, and the acceptance that the run
will have no native checkpoint.

## What the Agent is told

`agent_protocol_harness.md` now opens with three rules rather than leaving the
role to be inferred: the only product is a harness candidate, the Agent never
answers the task itself, and the first turn submits the reference evaluation
and then a candidate. Rule 2 names the missing file tools, so the Agent does
not spend a call discovering them, and says that only the evaluated sessions
see the images.
