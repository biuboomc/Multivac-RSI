# WildClawBench OpenClaw package

This package integrates the OpenClaw flavor of WildClawBench as a target-Agent
harness environment. The package-local evaluator creates a short-lived,
Host-metered OpenAI-compatible proxy for the target Agent, runs the selected
task in a target container, then reconstructs its output in a fresh verifier
container for scoring.

There are two variants of that, and they differ only in what the candidate is.
In `adapters/evaluation.py` the candidate is an OpenClaw harness -- a portable
OpenClaw workspace -- and the target's model is the external one the
configuration names. In `adapters/weights_evaluation.py` the candidate is
**weights**: a PEFT adapter the run's training service produced over the
generation's base checkpoint, which this evaluator serves on a GPU lease of its
own because an adapter exists only after training and no configuration could
name it. The harness is then fixed for every round and hashed into the
protocol, so a round measures the weights and nothing else. The task, the
containers, the grader and the per-task records are the same code in both.

`domains_n2_v1` is the inexpensive smoke profile: two fixed tasks from each of
the six upstream domains (12 tasks total). It is frozen for comparable inner-
and outer-harness smoke runs. `all_tasks_v1` is the full profile: all 60
non-template task markdown files at the pinned upstream commit (10
Productivity, 12 Code Intelligence, 6 Social Interaction, 11 Search Retrieval,
11 Creative Synthesis, and 10 Safety Alignment). The evaluator verifies that
the full profile exactly matches the task markdown set in the supplied pinned
source before it stages any task.

`gate_n1_v1` is the third profile: one task from each domain (6 tasks), the
lowest-numbered one `domains_n2_v1` does not hold and the pinned commit has a
`workspace/<domain>/<task>` root for, so the two sets are disjoint by
construction and neither names a task the runner cannot stage. That second
condition is not decoration: the pinned commit ships 60 task statements and 57
roots, and the rule first ran over the statements, so two of the six selected
tasks had no root and the run refused at startup. It exists for the weights variant, where every attempt is a
training job plus a pass with a card held throughout: the attempts are scored
on `gate_n1_v1` and the final arms on `domains_n2_v1`, which no attempt
touches. `TaskSets` refuses two splits that share a task, and `freeze`
registers the final split's fingerprints with the run's training guard while
leaving the gate split -- a steering signal the Agent is scored on every
attempt -- unregistered. The harness variants select neither and are
unchanged.

The smoke templates are
`examples/run_configs/self_openclaw_wildclawbench_smoke.json` and
`examples/run_configs/self_outer_openclaw_wildclawbench_smoke.json`. The
corresponding full-profile templates are
`examples/run_configs/self_openclaw_wildclawbench_full.json` and
`examples/run_configs/self_outer_openclaw_wildclawbench_full.json`. Full runs
retain sequential task evaluation and allocate a 72-hour wall budget: a
baseline plus one candidate can consume up to 30 hours from the configured
15-minute per-task timeout alone.

The outer template is intentionally nested: its candidate is the outer RSI
Agent's flat DSH profile (`AGENTS.md` plus optional `skills/*.md`). A fresh
downstream DSH session runs under that profile, produces a fresh OpenClaw
target harness from the fixed seed, and only that generated target harness is
scored by WildClawBench. The OpenClaw workspace is therefore a target-agent
harness runtime layout, not a separate RSI subject. The smoke configuration
uses `promotion: always` solely to exercise the candidate-selection and
promotion path; it is not a held-out improvement claim. The full outer
configuration instead uses metric-gated `after_final` promotion.

The upstream source is pinned at commit
`8e1fde746584ae1a9c49b70526d49a7a572625cd`, and workspace files are pinned to
Hugging Face dataset revision `75f945578aa00cbdb8f46e4d42e4f4e98f704b4f`.
For `all_tasks_v1`, `{site:rsi_root}/source/sources/wildclawbench` must be a combined source root:
the pinned Git checkout plus the complete pinned dataset `workspace/` tree
(including `exec/` and private `gt/` trees for every selected task). A partial
smoke-data checkout is deliberately rejected when task input staging finds a
missing task root. The task workspace data and a digest-pinned WildClaw
OpenClaw image are intentionally operator-provided; they are not copied into
this repository.

The official image enables Brave web search through `BRAVE_API_KEY`. The smoke
profile passes that variable when an operator provides it; otherwise the runner
disables only that unresolved optional tool so recent OpenClaw versions can
start. Browser and direct network tools remain available to tasks.

The runner also sets OpenClaw's independent per-model-response deadline via
`model_timeout_s`. This is distinct from a task's total deadline: the image
otherwise defaults that target-Agent deadline to 30 seconds, which can
prematurely fail a healthy remote-model request. Upstream WildClawBench sets
no per-response deadline of its own, so the shipped profiles set this to the
task bound and let `min(task timeout_seconds, task_timeout_s,
model_timeout_s)` leave each task its own deadline; the earlier 120 seconds
was this adapter's own number, not an upstream one, and a slow but healthy
response inside a 1200-second task had no reason to be cut at 120.

A task's own OpenClaw run can also hit the `openclaw agent --timeout` deadline
(a task's `timeout_seconds`, bounded by `task_timeout_s`). The CLI still exits 0
after that, so the runner reads the gateway's `embedded run timeout` line for
the session it drives; a subagent's own timeout, logged under that subagent's
session id, is not the task's.

What that timeout means depends on whose deadline ran out
(`multivac_rsi.deadline.deadline_verdict`, which this runner and both outer-harness
evaluators share). A task declares its own `timeout_seconds`, and running out
of it is **that task's result**: the record carries `scored: true` and
`agent_timed_out: true`, and **the workspace the cut-off run left is graded**,
exactly as upstream grades it -- upstream's OpenClaw runner kills the agent on
`subprocess.TimeoutExpired` and returns its execution with `error=None`, and
`grade_the_task` skips the automated checks only when that error is set. A
hard zero here would be a different measurement under the benchmark's name.

Only when this evaluator's own bounds are **shorter** than the declared
deadline, and so cut the task short, is there no result to record: then the
task is an error, `scored: false`, counted in `agent_error_rate`, and the
message names both bounds. The deadline the run actually had is the smallest
of the task's own `timeout_seconds`, `task_timeout_s` and `model_timeout_s` --
the bound the embedded run is configured with -- so keep **both**
`task_timeout_s` and `model_timeout_s` at or above the largest
`timeout_seconds` in the split (1200 across the upstream tasks) and no task is
ever cut short. A run that both exited nonzero and timed out is an error
alone, never an error and a scored task at once.

Every receipt also carries an `outcomes` record (`multivac_rsi.outcome_classes`):
each task's class -- `scored`, `timeout` (`agent_timed_out`) or `error` (any
other unscored task: a nonzero agent exit, a container or grader fault) -- the
count per class, and `overall_score` over the scored tasks alone. It sits
beside the metrics only: `overall_score` itself still averages every task, an
unscored one as its 0.0, and `overall_score_gain` and the gate read it exactly
as before. `python -m multivac_rsi.runs` and `control/result.json` show the record next to the
score.

`model_max_tokens` is the target Agent's explicit per-request output allowance
(8192 in the DeepSeek smoke profile). It is written into the custom OpenClaw
model catalog and matched by the Host proxy's enforced request bound, so an
inherited image catalog cannot silently expand a request to 32K tokens.

Containers do not run on the control host. The evaluator holds one lease on
its own container device (`container_compute`, a `{backend, options}`
specification; the templates use the `rjob-container` device, see
`docs/SCP_LAB_COMPUTE_PROFILE.md` section 10) and starts the target and
verifier containers nested inside it through the platform's
`compute.container.*` capabilities. `container_unit` is that lease's shape
(4 CPU and 16 GB by default; each task container must fit inside it). A device
that does not declare `container` is refused before any source, proxy or lease
exists.

The model endpoint is the platform's budgeted proxy (`driver_transport`). Its
`delivery` is `tcp` (the container connects to the Host proxy) or
`shared_file` (the templates): a target-local loopback relay exchanges bounded
requests through a directory the Host and the container both see. That
directory is the container lease's own Host-shared workspace, so nothing about
it is configured. Only a scoped proxy token reaches the container; the upstream
provider key stays in the Host process.

## The weights variant

`task_setup.options.evaluation.plugin` selects it as
`wildclawbench_openclaw_weights=package:adapters:WildClawBenchWeightsEvaluation`.
Beyond the harness variant's options it takes `harness_source` (the fixed
target harness, by source id), `base_model` (the generation's base checkpoint
directory) and a `serve` block -- the image, the context, the card count and
the LoRA rank the candidate is served under. The run must configure a
`training` service: the evaluation declares
`required_candidate_producer() == "training_service"`, so a launch check
refuses a run whose candidate could come from anywhere else.

`task_profiles` has no default and must name both splits -- the gate split the
attempts are scored on (`split` names which of them that is) and the held-out
split the final arms are scored on, for the acceptance runs
`["gate_n1_v1", "domains_n2_v1"]` with `split: "gate_n1_v1"`. A configuration
that names one is refused when it is read: `freeze` registers the splits that
are *not* the gate with the run's training guard, so a single profile would
register nothing, and the platform's answer to a weights run with no held-out
record is to note that no check was performed and let the training proceed.

Each round is a paired measurement on one card. With an adapter candidate vLLM
answers under two names at once -- the adapter under the served name, the base
it was trained from under that name plus `-base` -- so a round runs the task
set against the candidate, then the same tasks again against its own base, and
`paired_scored_gain` is the difference over the tasks both passes scored. That
is what promotion reads. `overall_score_gain` beside it is the unpaired
headline against the pre-Agent reference round (`pristine_model`, measured by
`baseline_before_agent`) and carries that round's drift inside it. The two
passes take their task units one after the other and release them in between;
the serving lease is held across both, so the round's own demand is one card
plus `concurrency` zero-card units.

A full-checkpoint candidate is refused before a card is held: there is no
second name to serve the base under, so no paired arm exists for it. A round
whose two passes share no scored task is refused rather than reported as a
gain of 0.0, which would read as "no change".

This variant exports no trajectories. The target runs in a container of the
Host's and what comes back to the Agent is each round's aggregate, so the
training data is the Agent's to construct -- `agent_protocol_weights.md` says
so plainly, because the OSWorld weights brief promises a published trajectory
directory and this task has none.

The serving itself is not this package's code: it is
`multivac_rsi_evals_harness_support.served_weights`, one implementation shared
with the OSWorld weights evaluation, bound here to this package's subject
name, in-lease paths, key variable and journal event. Its digest is inside this
evaluator's fingerprint, so a receipt is bound to the serving code it was
measured under.

## What the task owner supplies

- **A base checkpoint and a serving image** (weights variant only): the
  generation's base model directory (the acceptance runs use
  `{site:base_model_qwen3_8_27b}`) and a digest-pinned vLLM image that can
  serve a LoRA over it. The platform ships no default for either.
- **`wildclawbench_openclaw_image`** (site value): the digest-pinned WildClaw
  OpenClaw image. It runs nested in the container device, so it must be
  pullable by that device's Docker daemon.
- **Dataset staging**: `{site:rsi_root}/source/sources/wildclawbench`, the
  pinned Git checkout plus the pinned dataset `workspace/` tree (above).
- **A container device** in the site profile: `container_device_charged_group`,
  `container_device_namespace`, `container_device_private_machine`,
  `container_device_ssh_namespace`, `container_device_image` (a privileged
  unit image with Docker and QEMU baked in, built from
  `docker/container-device/Dockerfile`) and
  `container_device_registry_credential` (the path of a docker `config.json`
  the control host already holds; it is copied into each unit for the nested
  daemon's pulls). The daemon's sockets, state and that credential sit in a
  root-only directory research code cannot enter. The platform ships no default
  for any of them.

WildClawBench task data follows an important upstream convention: a task's
declared workspace root contains `exec/`, which is the only tree mounted into
the target OpenClaw container. A sibling `gt/`, when present, remains private
to RSI and is copied only into the fresh verifier after the target delta has
been checked. Keep that layout intact when staging `wildclawbench_root`.
