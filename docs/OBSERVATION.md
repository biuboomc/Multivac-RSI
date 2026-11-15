# Observation

Observation is a module of its own, next to task, loop, driver, compute and evaluation. It answers one
question: **who sees what, when, and in what form**. Before it had a name, the answer was spread out. A
task package's stage held the files the Agent could read. An adapter plugin decided that the OSWorld
model under test gets one screenshot per step. Evaluation feedback chose its own fields.

Code: `src/rsiplat/observation/`. The old name `rsiplat.observations` re-exports it, so existing imports
keep working. How an image in the workspace reaches the driver model and how it is metered is covered in
[image input](IMAGE_INPUT.md).

## Objects

| Object | What it is | Declared by | Code |
|---|---|---|---|
| **Source** | A raw observable: a staged file, an environment's per-step screenshot or accessibility tree. It has a modality, an origin and a visibility ceiling (`visible_to`: the roles that may ever read it). | task package, benchmark adapter | `observation/sources.py` |
| **Channel** | What one role actually perceives: one or more sources, a transform, a delivery and a budget (image count, bytes per image and in total, pixels, history length). | package default; the run may narrow it | `observation/channels.py` |
| **Transform** | The program that turns a channel's sources into what the role receives. This version runs only `identity`. | registered plugin (`rsiplat.observation_transforms`) | `observation/transforms.py` |
| **Delivery** | How a channel reaches its role: `workspace_file` (the platform stages it), `step_request` (the benchmark adapter puts it into each model request). `tool_result` is reserved. | platform | `observation/delivery.py` |
| **Capability matrix** | Engine × model × modality, plus request features a model or gateway rejects. The launch preflight is built on it. | engine classes, driver presets, site profile | `observation/capabilities.py` |
| Sealing | Material no role may hold, recognised by content. | run (`agent.observations.sealed`) | `observation/sealing.py` |
| Plan | A run's `observation:` section resolved against the package, with a digest. | platform | `observation/plan.py` |

## Two roles

The two roles follow different rules:

- **`outer_agent`**: the Agent that does RSI. It sees task material and, later, diagnostics of its own
  candidates. Delivery is `workspace_file`. Its engine is `agent.harness` and its model is `agent.driver`.
- **`inner_model`**: the model or policy under test inside a benchmark loop, such as OSWorld's per-step
  screenshot. What it sees is part of the candidate being evaluated. The benchmark fixes its sources
  (upstream observation types). Delivery is `step_request`, performed by the benchmark's adapter plugin.

## Visibility and sealing

| Rule | How it holds |
|---|---|
| A role reads only its visible set | The package's `visible_to` on each source sets the ceiling. A run may narrow a role's set but never widen it past the ceiling. Every source a role's channels read must be in its set. |
| A file outside the Agent's visible set is refused | When the stage is indexed, a staged file that matches a declared workspace source outside `outer_agent`'s set is refused. |
| Held-out material is never visible | Sealing is by content. A staged file whose bytes equal a sealed file is refused, whatever its name. No visibility setting relaxes this. |
| The Agent cannot change any of it | The visible sets come from the package and the run configuration. Nothing the Agent writes is read as either. |

## How a task declares

`manifest.json` names `"observations": "observations.json"`. The schema is `rsiplat.observations.v1`.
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
- `origin` is `workspace_files` or `environment_step`. `evaluation_feedback`, `rollout_recording` and
  `transform_output` are reserved and refused.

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

- **`roles.<role>.channels`**: a list of channel ids, or a map of ids to `{keep_last}`. The run may drop
  only optional channels, and it may choose `keep_last` from 1 to the package's `max_keep_last`.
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
| engine | `observation_modalities`: `text`, plus `image` when the engine class names an `image_file_tool` | engine class; listed by `python -m rsiplat.harness_engine` under `observation` |
| engine | `driver_request_features`: what its requests carry (`system_message`, `tool_role`) | `CliHarnessGlue` for the five built-ins |
| model | `image_input` | `agent.driver.image_input` (driver presets, see [image input](IMAGE_INPUT.md)) |
| model on this gateway | `rejects`: `<protocol>.<feature>`, with protocol one of `chat_completions`, `messages` or `responses`, and feature one of `system_message`, `tool_role` or `image_input` | `driver_models` in the **site profile**, which `launch_example` copies into the run's `observation.driver_models`, or in the run itself (the run's own glob wins) |

The launch is refused in two cases:

- **A required channel's modality is missing.** A role's required channel needs a modality that its
  engine and model do not both accept.
- **A request feature is rejected.** The engine sends a request feature that a `driver_models`
  declaration says the model rejects on the driver's protocol.

An optional channel the pair cannot receive is reported, not refused.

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

The `inner_model` role is bound by whoever calls the model under test, which is the adapter plugin. This
version has no hook for the plugin to declare that binding, so inner channels are recorded as
`{"checked": false}` rather than checked.

## Records

| Record | What | When |
|---|---|---|
| `control/observation.json` | the resolved plan, its `digest` and what the preflight checked | every run whose package declares observations |
| journal `observation_resolved` | digest, channels and visible sets per role | same |
| `--check` output `observation_digest` | the digest | same |
| `observation.json` beside an evaluation receipt (`heval/evaluation_runs/<attempt>/`, and each final label's receipt directory), plus `observation_digest` on the `submit` / `final_evaluation_completed` journal rows | the digest and the channels | when an `inner_model` channel feeds the thing being scored |
| `control/result.json` `observation`, and `observation_digest` on each receipt it reports | the digest | same as the records it reads |

The digest covers everything that decides what a role perceives:

- channels with their sources, transform, delivery and budget;
- the visible sets;
- the sources;
- the sealed references.

It does not cover who receives them (engine, model, `driver_models`). Two runs that differ in what is
perceived never share a digest, and two runs that perceive the same thing always do.

Scores are only comparable within one digest. This version records the digest and does not yet split
scores by it.
