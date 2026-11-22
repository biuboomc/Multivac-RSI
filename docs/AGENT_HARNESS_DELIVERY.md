# How a candidate harness reaches the model

A *harness variant* asks an Agent to improve the inference harness of a fixed
open base model: the standing instructions, the skills, the sampling, the agent
options. The weights never change, so the only thing a score can be about is
the harness. That makes the **delivery mechanism** — how the candidate harness
reaches the model — part of what is measured, not an implementation detail.

This note records what the first mechanism measured, what replaced it, and what
a run has to report for a harness score to mean anything.

## What the first mechanism measured

The Harbor-based AIME 2026 harness evaluation (`harbor-harness`, commit
`3b3d1990`) rendered the candidate harness **into each task's
`instruction.md`**: the AGENTS.md text and every skill body were prepended to
the problem statement in a per-evaluation copy of the dataset. Measured, on
Harbor AIME 2026 `full_30_2026`, avg@4 over 30 problems (120 trials), the fixed
`Qwen3.5-4B-Base` weights, `max_tokens` 4096 / `temperature` 1.0 /
`top_p` 0.95 / `top_k` 20, 3000 s per task:

| run | arm | accuracy | `AgentTimeoutError` of 120 |
|---|---|---|---|
| `v02gpu-c2-aime26h-20261116c` | gen0 harness, during search | 0.183 | 11 |
| `v02gpu-c2-aime26h-20261116c` | gen0 harness, final | 0.250 | 10 |
| `v02gpu-c2-aime26h-20261116c` | selected candidate | 0.267 | 11 |
| `v02gpu-c2-aime26h-20261116c` | candidate, `temperature` 0.6 | 0.133 | 57 |
| `v02gpu-c2-aime26h-20261116c` | candidate, `temperature` 0.6, `max_turns` 40 | 0.158 | 61 |
| `v02gpu-c2-aime26-20261115d` | **no harness at all**, pristine reference | 0.333 | 8 |
| `v02gpu-c2-aime26-20261115d` | **no harness at all**, pristine reference | 0.400 | 19 |

(The evidence is each run's `heval/*/candidate.json`; the no-harness rows are
that run's `purpose: reference` measurements, which are the same weights on the
same dataset with no instruction rewriting — that run's `protocol.json` names the
configured dataset directory itself, and it has no `harness_applied.json`.)

What the mechanism did, in one number: the shipped `aime2026_1` instruction is
818 characters, and the one the harness run wrote into its derived copy is 2218.
The problem the model was scored on sat about 1400 characters behind the
harness's own text, in a trial with a 3000 s limit, on every turn until the
conversation grew past it.

Two things follow, and neither is about the Agent's work.

**The mechanism costs the model about a third of its accuracy.** The same base
model scores 0.33–0.40 with no harness and 0.18–0.25 with the gen0 harness in
front of the problem. The best candidate reached 0.267 — still below the floor
of the no-harness arm. A search whose entire range sits under the untouched
baseline is not measuring improvement; it is measuring recovery from the
delivery.

**The score is dominated by the timeout rate, not by reasoning.** The two
`temperature` 0.6 candidates lost 0.11–0.13 accuracy while their timeouts went
from 11 to 57 and 61 of 120. At that point "the harness scored lower" means "the
harness made trials run out of wall clock", which is a fact about prompt length
and turn count, not about whether the instructions were good advice.

So the `+0.017` the run reported for the selected candidate over the gen0
reference is worthless twice over: it is inside the reference's own 0.183→0.250
spread between the search and the final, and it is measured against another
instance of the same defect.

## What a harness actually is

A harness is what the model runs *under*. The task statement is what it is
asked. Pasting the first into the second makes the agent re-read its own
operating rules as part of every problem, pushes the problem further from the
generation point, and spends the context and the wall clock the trial is scored
within. No deployed system delivers a harness that way.

`multivac_rsi_evals_harbor.harbor_harness_backend.DELIVERIES` now names three
mechanisms, and a run declares one. There is no default: the mechanism decides
what is measured.

### `system_prompt` (what a harness run should use)

What the harness says becomes the **token proxy's system message**, which heads
every conversation of the evaluation. The task statement is the configured
dataset's bytes, untouched, and no copy of the dataset is made.

The token proxy (`multivac_rsi.harbor_runtime.token_sampling_proxy`) is the one place
in this pipeline where the conversation sent to the model is assembled: the
Harbor agent posts OpenAI-shaped `messages`, and the proxy normalizes them with
the pinned codec and renders them with the model's own chat template. A `system`
message inserted there is a real system message in the rendered prompt, not text
in a user turn. A system message the client already sent keeps its place after
the configured one in the same message, because the client's is the engine's own
operating contract — how to answer, which format — and it belongs nearest the
turns it governs.

A conversation longer than the allowed prompt (`max_prompt`, 61439 tokens in the
AIME configuration) is cut, and **the cut keeps the system message**: the head of
the render through the opening of the next turn stays, and the cut falls in what
follows it. Before, the proxy kept only the last `allowed_prompt` tokens, so the
system message went first; in the Harbor evaluations of 11-15 and 11-17,
30–45% of all model calls were cut (for example 1405 of 3110 and 891 of 2274),
so a harness delivered here would have been missing from a third or more of the
calls without a trace. A system message that alone fills the allowed prompt is
refused (`PromptHeadError`, an error row in the proxy log), never cut away.
Terminus-2 sends no system message of its own, so a conversation without a
harness — a weights evaluation, the `no_harness` arm — is cut exactly as before.
Every request's row in `heval/<generation>/proxy_requests.jsonl` says whether it
was cut (`truncated`) and how many tokens its system head kept
(`system_tokens`); the evaluation counts them into the receipt.

`prompt.template` is **refused** under this delivery. It places `{instruction}`,
and this delivery does not write the instruction; a candidate that set it and
had it ignored would be scored as if it had not set it.

### `custom_agent` (where the engine has its own mechanism)

As `system_prompt` for the `agents` file, and each skill is staged as a
`SKILL.md` directory passed to the Harbor agent's own `skills`. Harbor uploads
them into each task environment and tells the agent each skill's name,
description and path; the agent reads the body itself when it decides the skill
applies. That is the Agent Skills contract, and it is what separates a skill
from a wall of text: the model chooses what to load.

Only an engine with a skills mechanism can take this. Harbor's `terminus-2` can
(`AgentConfig.skills` → `Trial._upload_injected_skills` →
`Terminus2._build_skills_section`). **This arm has never been run.** It is
implemented and unit-tested, but nothing here has exercised a skill upload
against a live Brainbox environment; `system_prompt` is the one to measure
first.

### `instruction` (kept to reproduce, not to measure)

The original mechanism, unchanged. It is kept so the two runs made under it stay
reproducible. It is not a way to measure a harness, for the reasons above.

### What this is not

The Agent's *own* engine has a separate, unrelated option with a similar name:
`multivac_rsi.harness_engine`'s per-engine `prompt_delivery` (commit `845fd5f`) says
whether a CLI engine takes its prompt on argv, on stdin or through an SDK. That
is about keeping the Agent's prompt out of `/proc`. `delivery` here is about the
*evaluated* model, two layers down. They are declared in different places
because they are different decisions; neither is derived from the other.

## The declared option, and where it lands

`delivery` is an option of the `harbor-harness` evaluation plugin
(`task_setup.options.evaluation.options.delivery`). It is required — omitting it
is a `TypeError` at configuration time, and an unknown value is a `ValueError`,
so no run is ever scored under an unstated mechanism.

It lands in four places a reader can check afterwards:

- **the evaluation protocol**, as `harness_delivery`, which is part of the
  evaluator fingerprint. Two deliveries are two protocols, so a score measured
  under one can never adopt a baseline measured under the other: the adapter
  refuses a baseline receipt whose fingerprint differs.
- **every receipt**, as `metadata.delivery`, beside the `accuracy` it produced.
- **the run result**, as `delivery` on each receipt summary `result.json` carries
  (the gate receipt of the selected attempt, each final label, each baseline), so
  a reader who has only the fetched `result.json` can still tell.
- **the Host evidence** of each evaluation: `heval/<generation>/harness_applied.json`
  names the delivery and the system prompt's length, `heval/<generation>/system_prompt.md`
  holds the exact text, and `heval/<generation>/proxy.json` is the proxy
  configuration the trials actually ran against.

Nothing about AIME or Harbor is hard-coded in the platform for this. The
delivery is a concept of the `multivac-rsi-evals-harbor` plugin; what the platform
runtime gained is two neutral capabilities — an OpenAI-compatible proxy can be
configured with a system message, and a Harbor agent protocol can name skill
directories.

## The three-way comparison

A harness arm compared only with another harness arm cannot tell a harness that
helps from one that merely beats a worse harness. The comparison a harness
variant needs is three-way, on the same weights, the same sampling and the same
per-task time limit:

1. **no harness** — `examples/self_iteration/aime26_harness_none`, a legal
   `agent_harness` candidate that declares only the fields the evaluation fixes
   and therefore applies nothing: no standing instructions, no skills, no
   sampling change, no agent argument. Bound as the reference `no_harness`.
2. **the gen0 harness** — `examples/self_iteration/aime26_harness_gen0`, bound
   as the reference `generation_harness`. This is the gate's baseline, the one
   `accuracy_gain` is measured against.
3. **the Agent's selection** — the label `selected`.

All three are measured in **one fixed final protocol**, in one run:

```
examples/run_configs/rsibench_aime26_harness_configured.json
  task_setup.options.evaluation.options.delivery  = "system_prompt"
  task_setup.options.evaluation.options.reference_id = "generation_harness"
  task_setup.options.sources.harness       -> ../self_iteration/aime26_harness_gen0
  task_setup.options.sources.harness_none  -> ../self_iteration/aime26_harness_none
  task_setup.options.references.generation_harness = {from: source:harness,      as: harness}
  task_setup.options.references.no_harness         = {from: source:harness_none, as: harness}
  task_setup.options.final.candidates = ["selected", "generation_harness", "no_harness"]
```

A run declaring more than one reference needed one further fix: the Harbor
scorer used to hold a single bound reference path, so the second `reference_bound`
overwrote the first and only the last-bound arm could be measured as a baseline
at all. It now keeps every bound reference (`HarborWeightsScorer.bind_reference`),
and only the configured `baseline.reference_id` writes the baseline receipt — so
measuring the control arm does not silently make it the thing every candidate is
compared with.

The Agent's workspace is still seeded from the gen0 harness alone. The control
arm is a reference, never a starting point.

## What a run must report

A harness-variant score is uninterpretable without all three of these, per arm:

- **accuracy** (Harbor's reported mean, avg@`n_attempts`) and the number of
  trials behind it;
- **the timeout count** (`AgentTimeoutError` of `n_total`, in
  `errors_by_type`). A delivery that lengthens the prompt buys timeouts, and a
  score difference with a timeout difference beside it is a measurement of wall
  clock. Both are in the receipt: `accuracy`, `errored_trial_rate` and
  `metadata.errors_by_type`.
- **the delivery mechanism** (`metadata.delivery`). Scores from two mechanisms
  are not comparable, and the fingerprint already refuses to mix their
  baselines; the field is there so a human reading two numbers knows that.
- **the prompt cuts** (`metadata.proxy_prompts`: `requests`, `truncated`,
  `system_kept`, `system_refused`, `failed`). A harness arm's `system_kept`
  should equal its `truncated`; a `system_refused` above zero means the harness
  alone did not fit the prompt and those calls got no answer. The `no_harness`
  arm has no system message, so its `system_kept` is 0.

And the three arms together, or the gain is against a floor nobody measured.

## What a stop actually reaches

The controller's stop path calls `os._exit` when a worker thread is stuck in a
provider call. Nothing unwinds then: no `finally` runs in the controller, and
the job runner it started is not signalled. So the runner is started in its own
session and watches for its parent to change; when it does, it asks the running
coroutine to cancel, waits up to sixty seconds for it, and then SIGTERMs its own
process group and leaves. The controller's pid is passed to it on the command
line, because a controller that exited before the runner read its arguments has
already been replaced as the parent, and `getppid` would then have nothing to
compare against.

What that reaches is this process group: the runner and the processes it
started. **It does not reach the task environments.** A Brainbox sandbox and a
container are not in the group -- they are the environment adapter's, created
through an API -- so what removes them is Harbor deleting them as its job
unwinds (`EnvironmentConfig(delete=True)`), which is what the sixty seconds are
for, or, failing that, their own `lifecycle_minutes` expiring. A stop while a
turn is wedged in a provider call is exactly the case where the cancellation
will not finish inside that window, so the honest statement is: the model stops
being spent and no further records are written, and the sandboxes of trials that
were in flight persist until their lifetime runs out. Nothing in this path kills
them, and nothing claims to.

Owed, and not fixed here: the token proxy in the `control_host` placement is
started in its own session with no such watchdog, so a controller that exits
that way leaves it holding control-host memory until someone notices.

## What is still open

- **A cut prompt loses its first user turn**, the task statement, under every
  delivery: the cut keeps the system message (above) and the end of the
  transcript, not the turn that states the problem. That is how every Harbor
  evaluation has always cut, and keeping that turn too would be a change to the
  protocol of every arm, made with its own measurement.
- **`custom_agent` is unproven**, as above.
- **Whether the harness variant is worth measuring at all** is not settled by
  this change. Fixing the delivery removes a defect that made the old numbers
  meaningless; it does not show that an Agent can improve a harness by enough to
  see over the run-to-run spread. The gen0 reference moved 0.183 → 0.250 between
  the search and the final of one run, on the same bytes and the same protocol.
  Any claimed harness gain smaller than that is noise, and nothing measured so
  far is larger. The three-way arm is what would make the question answerable;
  until a run answers it, "the Agent improved the harness" is not a claim this
  evaluation can support.
