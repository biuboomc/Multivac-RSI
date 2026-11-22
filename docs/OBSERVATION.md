# Observation

Observation is a module of its own, next to task, loop, driver, compute and evaluation. It answers one
question: **who sees what, when, and in what form**. Before it had a name, the answer was spread out. A
task package's stage held the files the Agent could read. An adapter plugin decided that the OSWorld
model under test gets one screenshot per step. Evaluation feedback chose its own fields.

Code: `src/multivac_rsi/observation/`. The old name `multivac_rsi.observations` re-exports it, so existing imports
keep working. How an image in the workspace reaches the driver model and how it is metered is covered in
[image input](IMAGE_INPUT.md).

## Objects

| Object | What it is | Declared by | Code |
|---|---|---|---|
| **Source** | A raw observable: a staged file, an environment's per-step screenshot or accessibility tree. It has a modality, an origin and a visibility ceiling (`visible_to`: the roles that may ever read it). | task package, benchmark adapter | `observation/sources.py` |
| **Channel** | What one role actually perceives: one or more sources, a transform, a delivery and a budget (image count, bytes per image and in total, pixels, history length). | package default; the run may narrow it | `observation/channels.py` |
| **Transform** | The program that turns a channel's sources into what the role receives. A package's channels run `identity`; a derived channel runs `agent_script`. | registered plugin (`multivac_rsi.observation_transforms`), or the Agent for a derived channel | `observation/transforms.py` |
| **Delivery** | How a channel reaches its role: `workspace_file` (the platform stages it), `step_request` (the benchmark adapter puts it into each model request), `session_inline` (the platform gives an evaluated session its instance's files with the opening turn). `tool_result` is reserved. | platform | `observation/delivery.py` |
| **Capability matrix** | Engine × model × modality, plus request features a model or gateway rejects. The launch preflight is built on it. | engine classes, driver presets, site profile | `observation/capabilities.py` |
| Sealing | Material no role may hold, recognised by content. | run (`agent.observations.sealed`) | `observation/sealing.py` |
| Plan | A run's `observation:` section resolved against the package, with a digest. | platform | `observation/plan.py` |
| Derived channel | A channel the Agent defines at run time: a script over sources it can already see, run in an offline lease, versioned with the plan. | the run's Agent, or the layer above it | `observation/derived.py` |

## Two roles

The two roles follow different rules:

- **`outer_agent`**: the Agent that does RSI. It sees task material and, later, diagnostics of its own
  candidates. Delivery is `workspace_file`. Its engine is `agent.harness` and its model is `agent.driver`.
- **`inner_model`**: the model or policy under test inside a benchmark loop, such as OSWorld's per-step
  screenshot. What it sees is part of the candidate being evaluated. The benchmark fixes its sources
  (upstream observation types). Delivery is `step_request`, performed by the benchmark's adapter plugin.
  The model under test can also be an **evaluated session**: a candidate harness solving one task instance
  in a fresh session that the platform's own worker runs. Its images are the instance's own files (source
  origin `instance_files`), delivered `session_inline`.

## Visibility and sealing

| Rule | How it holds |
|---|---|
| A role reads only its visible set | The package's `visible_to` on each source sets the ceiling. A run may narrow a role's set but never widen it past the ceiling. Every source a role's channels read must be in its set. |
| A file outside the Agent's visible set is refused | When the stage is indexed, a staged file that matches a declared workspace source outside `outer_agent`'s set is refused. |
| Held-out material is never visible | Sealing is by content. A staged file whose bytes equal a sealed file is refused, whatever its name. No visibility setting relaxes this. |
| The Agent cannot change any of it | The visible sets come from the package and the run configuration. Nothing the Agent writes is read as either. A derived channel adds what the Agent perceives, never what it may read: its inputs must already be in the visible set. |

## How a task declares

`manifest.json` names `"observations": "observations.json"`. The schema is `multivac_rsi.observations.v1`.
A declaration written before roles and sources existed still means what it meant then: each channel is
an `outer_agent` channel, and its `paths` declare a source under the channel's own id.

An outer-Agent channel, from the pKa package:

```json
{"id": "dev_spectra", "modality": "image", "delivery": "workspace_file",
 "media_types": ["image/png"], "paths": ["dev/instances/*/spectra/*.png"],
 "max_images": 18, "max_bytes_per_image": 524288, "max_total_bytes": 4194304, "max_pixels": 9000000,
 "required": true}
```

An inner-model channel with its upstream sources, from the OSWorld package:

```json
{"sources": [
   {"id": "screenshot", "modality": "image", "origin": "environment_step", "visible_to": ["inner_model"]},
   {"id": "a11y_tree", "modality": "text", "origin": "environment_step", "visible_to": ["inner_model"]}],
 "channels": [
   {"id": "screen", "role": "inner_model", "modality": "image", "delivery": "step_request",
    "sources": ["screenshot"], "media_types": ["image/png"], "max_images": 1,
    "max_bytes_per_image": 10485760, "history": {"keep_last": 1, "max_keep_last": 1}}]}
```

Channel fields:

- `role` defaults to `outer_agent`. `transform` defaults to `identity`.
- `history.keep_last` is the window of a stepped channel. `max_keep_last` is the most a run may choose.
- `required` defaults to `true`. A required channel cannot be dropped by a run, and the preflight refuses
  a role that cannot receive it.

Source fields:

- `modality` is one of `text`, `image`, `audio`, `video`. This version delivers only image channels.
- `origin` is `workspace_files`, `environment_step` or `instance_files`. An `instance_files` source names
  instance-relative globs in `paths` and is visible to `inner_model` only. `evaluation_feedback`, `rollout_recording` and
  `transform_output` are reserved and refused. A transform's output is a derived channel, which the Agent
  defines at run time (below), not a source a package declares.

An evaluated-session channel, from the pKa package: each harness-evaluation session that solves one
instance gets that instance's nine spectra.

```json
{"sources": [
   {"id": "instance_spectra", "modality": "image", "origin": "instance_files",
    "paths": ["spectra/*.png"], "visible_to": ["inner_model"]}],
 "channels": [
   {"id": "session_spectra", "role": "inner_model", "modality": "image", "delivery": "session_inline",
    "sources": ["instance_spectra"], "media_types": ["image/png"], "max_images": 9,
    "max_bytes_per_image": 524288, "max_pixels": 9000000, "required": false}]}
```

`session_inline` is static (no `history`). On the Host, `session_files` checks one instance's matching
files against the channel's budget before anything leaves it. The worker
(`multivac_rsi_evals_harness_support/dsh_harness_worker.py`) places them in the session's own working directory before the
session starts, and the Host names them in the opening prompt. The session's engine shows each file to its
model with the engine's image tool, which sends it as an inline image part, as for any image an engine
reads (see [image input](IMAGE_INPUT.md)). Nothing else in the instance directory is placed: the plugin's
own prompt allowlist decides which text files the prompt carries.

What each evaluated session did is kept with the evaluation (`multivac_rsi_evals_harness_support/harness_session_evidence.py`,
both `checked_plan_harness` and `rsibench_gpqa_harness`). The worker lists the session's native traces
(`qNNNN/harness/dsh/profile/sessions/<cwd>/<session>/session.v3.jsonl.zstd` -- DSH names a
directory for the session's cwd above the session's own) and sums the model usage they record
(`input_tokens`, `output_tokens`, `cache_read_tokens`, `total_tokens`, `model_calls`). Before the
evaluation lease is released the Host copies the traces to
`heval/evaluation_runs/<attempt>/sessions/<instance>/<session>/`, in instance order, until the
evaluation's cap is reached, and writes `sessions/retention.json` (kept, skipped at the cap, failed). The
cap is the task evaluation option `session_trace_max_bytes` (default 256 MiB per evaluation, `0` keeps
none); it is not part of the evaluator's fingerprint. The receipt's `metadata.session_tokens` has each
session's totals and their sum. These are diagnostics read from traces written inside the lease; the run is
charged by the Host's metered Driver proxy.

## How a run overrides

A run configuration gets a top-level `observation` section. Everything in it is optional, and without it
the package decides alone:

```json
"observation": {
  "roles": {
    "outer_agent": {"channels": {"dev_spectra": {}}, "visible": ["dev_spectra"]},
    "inner_model": {"channels": {"screen": {"keep_last": 1}}}
  },
  "driver_models": {
    "claude-*-official": {"rejects": ["chat_completions.system_message"],
                          "note": "this gateway refuses a system message on chat completions"}
  }
}
```

Keys:

- **`roles.<role>.channels`**: a list of channel ids, or a map of ids to `{keep_last}`. Leaving a channel
  out of this list drops it, and leaving out one the package marks required is refused; `keep_last` may be
  chosen from 1 to the package's `max_keep_last`.
- **`roles.<role>.declines`**: channel ids this role deliberately does not receive. For the outer Agent
  this is the one way to drop a channel the package marks required, and the run has to name it: the
  resolved plan records `declines` for that role, so the plan's digest and `control/observation.json`
  carry the decision. **A required channel of `inner_model` cannot be declined** -- that channel feeds the
  thing the evaluation scores, and a run that dropped it would be scoring a different task under the same
  name, so it is refused. A declined id must be declared and belong to that role, and naming it in
  `channels` as well is refused. It exists because one task package can serve two runs with different
  needs -- the pKa package's `dev_spectra` is required by the solver-program run, whose Agent writes the
  code that reads the plots, and declined by the harness self-improvement run, whose Agent improves
  instructions rather than reading spectra and runs with its image tool removed.

  Declining has two effects beyond the channel itself, both of which a run should expect:

  - The declined channel's **sources leave that role's visible set**, unless a channel the role kept reads
    the same source. Declining a channel and still naming its source in `visible` does not bring it back.
  - For the outer Agent, `checked-plan-harness` stages **no session images** once the role declines a
    channel and is left with no image channel of its own. The evaluated sessions still receive theirs, and
    the channel is still declared to the Agent so it knows what a session sees; what changes is that no
    PNG is written into the Agent's own stage for it to decode.
- **`roles.<role>.visible`**: the role's visible source ids.
- **`driver_models`**: see the capability preflight below.

Each of these is refused at load or at `--check`, with the path of the offending key:

- an unknown role or field;
- a channel the package does not declare, or a channel that belongs to another role;
- dropping a required channel;
- a `keep_last` outside the package ceiling;
- a visible source beyond the package's `visible_to`;
- a channel that reads a source outside its role's visible set.

The task setup's older `agent.observations.history` still works and goes through the same override rule
(`apply_run_overrides` / `choose_keep_last`). Setting one channel's history there *and* in
`observation.roles` is refused. `agent.observations.sealed` stays where it was, because it names
`source:`/`package:` references the task setup resolves.

## Capability preflight

`RunConfig.check()` runs `--check`, `--check-plugins`, `launch_example --check-only` and the start of
every run. It resolves the plan and checks each role against the engine and model that must receive it.

| Side | Declares | Where |
|---|---|---|
| engine | `observation_modalities`: `text`, plus `image` when the engine class names an `image_file_tool` | engine class; listed by `python -m multivac_rsi.harness_engine` under `observation` |
| engine as configured | `image_tool_removed_by(env)`: the option in the role's own environment that removes the image tool, or nothing | engine class; read with the Agent's `agent.env`, and with an evaluated session's environment as its plugin declares it |
| engine | `driver_request_features`: what its requests carry (`system_message`, `tool_role`) | `CliHarnessGlue` for the five built-ins |
| model | `image_input` | `agent.driver.image_input` (driver presets, see [image input](IMAGE_INPUT.md)) |
| model on this gateway | `rejects`: `<protocol>.<feature>`, with protocol one of `chat_completions`, `messages` or `responses`, and feature one of `system_message`, `tool_role` or `image_input` | `driver_models` in the **site profile**, which `launch_example` copies into the run's `observation.driver_models`, or in the run itself (the run's own glob wins) |

The launch is refused in two cases:

- **A required channel's modality is missing.** A role's required channel needs a modality that its
  engine and model do not both accept.
- **A request feature is rejected.** The engine sends a request feature that a `driver_models`
  declaration says the model rejects on the driver's protocol.
- **The role's configuration removed the image tool.** An image channel, required or optional, reaches
  an engine whose own options removed its image tool -- DSH with `RSI_DSH_FILE_TOOLS=shell`. That is a
  contradiction inside the run, not a gap the package said it can do without. The check's report then
  shows `accepts: ["text"]` and `image_tool_removed_by`; it never reports image delivery the configured
  engine cannot perform.

Any other optional channel the pair cannot receive is reported, not refused.

The refusal is the one controller message that is printed rather than withheld. It is built only from
names and fixed text, and it appears as `refusal` in the check's JSON (and so in `check_tail`):

```
observation preflight: role outer_agent cannot receive required channel dev_spectra (image): engine dsh
accepts text, image; model deepseek-v4.1-flash over chat_completions accepts text (its driver does not
declare image_input: agent.driver.image_input). Run it with an engine and model that both accept image --
for an image, a vision model whose driver declares image_input, with the bound's image_tokens_per_image.
```

The gateway limit described in [image input](IMAGE_INPUT.md) is a site fact, so it belongs in the site
profile:

```json
"driver_models": {
  "claude-*-official": {"rejects": ["chat_completions.system_message"]},
  "claude-*-awsb": {"rejects": ["chat_completions.system_message"]}
}
```

With it, pi, opencode and dsh on such a model are refused at check time:

```
observation preflight: role outer_agent cannot reach its model: engine pi sends system message over
chat_completions, and model claude-opus-5-5-official rejects chat_completions.system_message
(observation.driver_models). ...
```

claude-code on Messages is unaffected.

A DSH whose file tools were removed is refused the same way, naming the option:

```
observation preflight: role outer_agent cannot receive channel dev_spectra (image): engine dsh as configured
has no image tool: RSI_DSH_FILE_TOOLS=shell removes DSH's file tools, read_image among them;
RSI_DSH_FILE_TOOLS=shell_with_read keeps read and read_image and leaves writes to the shell. ...
```

Under the lease boundary (Landlock ABI 1) use `RSI_DSH_FILE_TOOLS=shell_with_read` for any DSH role that
must see images; see [image input: DSH under the lease boundary](IMAGE_INPUT.md#dsh-under-the-lease-boundary).
The DSH evaluated-session worker refuses to start a session whose files include images when its own
environment removes the tool, in case a run reached it without the preflight.

The `inner_model` role is bound by whoever calls the model under test.

- A benchmark adapter plugin (`step_request`) has no hook to declare that binding, so its channels are
  recorded as `{"checked": false}` rather than checked.
- An evaluation plugin that runs evaluated sessions itself declares them: its class carries
  `evaluated_session(options, agent_spec) -> (engine, driver[, transport[, environment]])`, read without
  constructing the plugin (`RunConfig.evaluated_session_binding`). The environment is what configures the
  sessions' engine (`checked-plan-harness`: `session.environment`). The preflight then checks every `session_inline` channel in the
  plan against that engine and driver **as required**, whatever the package marks: an optional channel is
  one a run may drop, not one a session may silently fail to see.
- A required `session_inline` channel with no declared session is refused. An optional one is recorded
  unchecked; a run that does not evaluate sessions drops it with `observation.roles.inner_model.channels: []`.

## Derived channels

An Agent may define channels of its own. A layer above may define them for the Agent of a strictly lower
layer. A derived channel is a small script that reads sources the receiving Agent can already see and
writes text or image files for it to look at. Examples are a table read off the spectra, or a cropped or
annotated image. Code: `observation/derived.py`.

### Definition

The definition (`multivac_rsi.observation_channel.v1`) is data:

```json
{"schema_version": "multivac_rsi.observation_channel.v1",
 "id": "peak_table", "modality": "text", "description": "what the files are",
 "inputs": ["dev_spectra"],
 "transform": {"files": {"main.py": "..."}, "entry": "main.py", "argv": [],
               "cpu": 1, "mem_gb": 2, "timeout_s": 300},
 "budget": {"max_files": 16, "max_bytes_per_file": 65536, "max_total_bytes": 900000,
            "model_calls": 0, "max_output_tokens": 2048},
 "layer": 0, "note": "why"}
```

Field rules:

- `id` is a new lower-case id. It may not be a package channel or source.
- `modality` is `text` or `image`.
- `inputs` lists source ids, at most 8.
- `layer` is optional and names which layer's Agent receives the channel.
- The transform has no field for network, image, mounts or GPU. A definition that names one is refused.
- `role: inner_model` is refused. What the model under test perceives is not edited here.

### The one path

A definition always travels as a loop patch (`multivac_rsi.loop_patch.v1`) whose ops are all
`{"op": "define_channel", "channel": {...}}`. Its `base_version` is the receiving run's **observation-plan
digest**, not a loop structure's.

There are two ways to send it:

| Sender | Command | Gate operation |
|---|---|---|
| The run's own Agent | `multivac-rsi observation define --channel <file.json> -m "<why>"`, or `--patch <file.json>` for a whole patch. `--base-version` defaults to the current digest. | `observation.patch` |
| The layer above | `multivac-rsi layer commit-patch -m "<why>" --patch <file.json>`. This ends the activation, like any commit. | `layer.commit_patch`, which the lower run receives as `layer_apply_patch` |

Both reach `DerivedChannels.install`, the one place a definition is checked.

A patch carries either `define_channel` ops or loop ops, never both. `apply_patch` refuses `define_channel`,
because a loop structure has no observation plan.

`multivac-rsi observation status` (gate `observation.status`) shows:

- the plan version and digest;
- the visible sources;
- each derived channel and its state (`pending`, `delivered`, `refused`, `failed`, `superseded`);
- the definition template, the script protocol and the limits.

From above, `multivac-rsi layer status` carries the same view as `observation`.

### What is checked

| Check | Refusal code |
|---|---|
| Patch shape, and `base_version` equal to the current plan digest | `invalid`, `conflict` |
| Every input is in the receiver's `outer_agent` visible set and is a `workspace_files` source. The reason names the inputs and the visible set. | `not_visible` |
| A layer's patch names only a strictly lower layer (author `L<k>`, target `< k`). A run's own Agent may define channels only for itself. | `not_allowed` |
| The script, as an `multivac_rsi.opdef.v1` definition of kind `script`, passes the closed key set, CPU ≤ 4, `mem_gb`, `timeout_s` and the evaluator-side path scan (`opdef-path-scan`). | `invalid`, `review` |

Every refusal is journaled as `observation_channel_refused`, with its code and reason. One refused op
refuses the whole patch, and nothing changes.

### Versioning

A new or changed definition becomes a new plan version, recorded in `control/observation/versions.jsonl`
and `vNNNN.json`. Each version records its parent, digest, author, round and the channel refs.
`v0000` is the configuration's own plan. A resubmitted identical definition is not a new version.

When a new version is recorded:

- the plan gains the channel, with transform `{"plugin": "agent_script", "definition": "<id>@sha256:…",
  "script": "observe.<id>@sha256:…", "inputs": [...]}`, so the plan digest changes;
- `control/observation.json` is rewritten with the new `digest` and `version`, the `launch_digest`, and the
  `derived` ids;
- the script is stored content-addressed in `loop/opdefs`;
- the journal gets `loop_op_reviewed` (kind `observation_transform`), `observation_channel_defined` and
  `observation_plan_versioned`.

### Running the transform

The transform runs in an `env` script lease (`multivac_rsi.script_lease`) with these limits:

- no GPU;
- the definition's CPU (≤ 4, and ≤ the run's `max_cpu_per_lease`) and memory;
- the run's `env` network policy, which must be `none`. Otherwise the channel is refused with code
  `network`, and no lease is requested.

The lease is given only two things. `/job/code` holds the definition's files. `/job/part/<source>/<path>`
holds copies of the input sources' staged files. A staged file with sealed bytes is refused before it is
copied.

The entry is run as `python3 main.py --inputs IN.json --part /job/part --out OUT.json`. `IN.json` holds:

- `inputs`: `[{source, path, sha256}]`;
- `responses`;
- `model_calls_left`.

`OUT.json` is one of:

- `{"items": [{"name": "x.txt", "text": "..."}]}` for a text channel;
- `{"items": [{"name": "x.png", "base64": "..."}]}` for an image channel.

**Model calls.** When the budget declares `model_calls > 0`, a phase may instead write
`{"model_requests": [{"messages": [...], "system": "...", "max_tokens": N}]}`. The Host sends each request
through the run's own metered driver client (`configured_model_client`: the driver bound, then the run's
token budget). It then runs the script again, with the replies as `responses`. The lease itself never has
a network route.

A request beyond the declared count, or above `max_output_tokens`, is refused with code `budget` before
the driver is called. The calls and tokens are recorded as the channel's `budget_charge`. The lease is
charged like any lease.

### Output, sealing and delivery

The items are written to `control/observation/derived/<version>/<id>/stage/observations/<id>/`. They are
then indexed with `index_observations(sealed=, hidden=)`, against the run's sealed digests and the hidden
sources' globs.

- An image is sniffed, and its extension must match its type.
- A text file must be UTF-8 and named `.txt`, `.md`, `.csv`, `.tsv` or `.json`.
- A file with sealed bytes refuses the whole output, with code `sealed` and journal
  `observation_output_refused`. Nothing is delivered.

What passes is copied into the receiving Agent's workspace (the submission workspace mount) under
`observations/<id>/`, and indexed in `observations/index.json` there. Each channel's index entry carries
`provenance`:

- `transform`;
- `definition_sha256`;
- `input_sha256`, over every input's source, path and sha256;
- `version`;
- `author`.

`control/observation/derived/<version>/<id>/provenance.json` adds the inputs, the lease id, the outputs
and the budget charge. The journal records `observation_channel_delivered`. A transform whose definition
was replaced while it ran is `superseded`, and the newer version delivers instead.

The channel appears in the Agent's index on its next round, once its transform has run. The opening brief
of an Agent that observes declared channels has one paragraph saying the capability exists. It says how
to define a channel, and not which channel to write. A layer's activation brief has the same line for the
layer below.

Wiring: the configured task setup binds this after the worker workspace (`bind_derived_observation`). It
registers the gate's `observation.*` operations and, in a stack, attaches it to the run's `LayerLink`.

## Records

| Record | What | When |
|---|---|---|
| `control/observation.json` | the resolved plan, its `digest` and what the preflight checked | every run whose package declares observations |
| journal `observation_resolved` | digest, channels and visible sets per role | same |
| `--check` output `observation_digest` | the digest | same |
| `observation.json` beside an evaluation receipt (`heval/evaluation_runs/<attempt>/`, and each final label's receipt directory), plus `observation_digest` on the `submit` / `final_evaluation_completed` journal rows | the digest and the channels | when an `inner_model` channel feeds the thing being scored, `session_inline` included |
| `control/result.json` `observation`, and `observation_digest` on each receipt it reports | the digest | same as the records it reads |
| `control/observation/` (`versions.jsonl`, `vNNNN.json`, `states.json`, `derived/<version>/<id>/provenance.json`, `index.json`), journal `observation_channel_defined` / `observation_plan_versioned` / `observation_channel_delivered` / `observation_channel_refused` / `observation_output_refused` | the derived channels, their versions, provenance and refusals | when a derived channel is defined |

The digest covers everything that decides what a role perceives:

- channels with their sources, transform, delivery and budget;
- the visible sets;
- the sources;
- the sealed references.

It does not cover who receives them (engine, model, `driver_models`). Two runs that differ in what is
perceived never share a digest, and two runs that perceive the same thing always do.

Scores are only comparable within one digest. This version records the digest and does not yet split
scores by it.
