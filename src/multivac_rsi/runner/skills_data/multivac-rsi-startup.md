---
name: multivac-rsi-startup
description: Operate a configured RSI task through platform interfaces; read at session startup to avoid known request, path, waiting and continuation errors.
---

# RSI session operation

You own research decisions and continuation. The Host executes requests and
enforces configuration. This skill explains interfaces, not which data, method,
model or experiment to choose. The task view and action descriptions are the
authority for permissions, schemas, budgets, deadlines and completion criteria.
Examples below apply only when the selected adapter declares those contracts.

## Discover before requesting execution

Read `.rsi/inventory.json`, the task view and
`.rsi/submission_workspace.json` when present. Shell cwd and submission root
can differ. Create inputs under the declared writable roots; request paths are
canonical paths relative to the submission workspace, not absolute shell paths
or temporary files outside it. Read the descriptions of actions you need,
including required submission fields and final-selection protocol.

Use configured train/infer/eval actions for their execution environments. The
Agent shell is not necessarily the training or GPU inference environment.
Scheduler access, credentials, private evaluation inputs and environment repair
remain outside the research interface. Report infrastructure failures rather
than changing images, limits or permissions to bypass them.

## Training requests

Train and infer submissions have an outer envelope (`submit_schema`) separate
from the request-file contents (`request_schema`). For the shell CLI, write the
request JSON file first, then use `multivac-rsi train submit --path requests/train.json
--request-id train-1` (or `multivac-rsi infer submit --path requests/infer.json
--request-id probe-1`). Each command is one line. `--path` names that file, not
the dataset directory or the probe-items file. `--request-id` is a stable label
of 1-128 letters, digits, underscore, dot or hyphen, starting with a letter or
digit; it is not inline JSON. Read CLI `--help` rather than inventing flags.

When training is available, read `train.describe`: `request_schema`,
`input_contract`, `base_recipe`, `mutable_fields`, data roots and model evolution.
Do not copy fixed recipe fields into the change request. For a contract using
JSON Pointer changes, an example is:

```json
{"data_path":"data","changes":{"/learning_rate":0.0001}}
```

The field is `/learning_rate`, not `learning_rate`, and must be authorized.
An empty `changes` object uses the base recipe. For LlamaFactory's dataset
directory contract, supply `dataset_info.json` and dataset names matching the
configured recipe; other adapters may use different inputs. `base_job_id` means
a completed owned training job, only when model evolution permits it.

## Inference requests and model selectors

Read `infer.describe.request_schema`, `input_contract` and `model_sources`.
The request file and the probe-input file are different objects. For example,
when the declared training source template is `training/<job_id>`:

```json
{"model_id":"training/<completed-job-id>","items_path":"queries/probe.json"}
```

Use a named source or instantiate its declared `selector_templates`; consult
`source_descriptions` for the identifier meaning. Do not invent colon syntax,
substitute a candidate/artifact ID for a job ID, or pass a checkpoint path as a
model selector. A submitted or queued training job is not a completed model.

For a batch inference adapter's `items` contract, the referenced probe file looks like:

```json
{"items":[{"id":"probe-1","prompt":"Your public probe"}]}
```

IDs are unique strings and prompts are strings. This is not the inference
request object. Other adapters, including VLM adapters, may declare a different
input contract; follow that contract instead of reusing this example blindly.

## Waiting and recovering without duplicate execution

Distinguish rejection before registration, pending execution and terminal
failure. A validation rejection creates no job: correct it using the schema and
returned feedback before resubmitting. Do not wait on an invented ID.

After registration, retain the returned handle. An observation timeout means
the wait ended, not that the job failed; continue observing the same handle.
Queue readiness and execution have separate configured deadlines. Read the
action's observation limit rather than passing the full allocation deadline to
a single wait. For long queues, you may write bounded polling within your
configured session limits; avoid a new model turn for every unchanged status.

Reuse IDs for an unchanged idempotent request. Changed inputs need a fresh
request identity after the original is bound. Do not edit bound snapshots or
resubmit a running operation merely because it is slow. Inspect terminal errors
before deciding whether a corrected retry is appropriate under remaining budget.

## Feedback, iteration and closing

If the task exposes `train.evaluate`, submit the actual completed owned job with
the declared candidate kind and metadata. Observe that evaluation handle until
terminal, then read `eval.last_result` or the configured feedback action.
Pending submission, rejection and failure are not completed research rounds.
Choose the next authorized change from actual feedback. If the task requires
iteration after feedback, two prewritten submissions do not satisfy it.

Select an eligible completed attempt through `eval.request_final` when that is
the declared protocol. Report scores and missing stages accurately: training
plus evaluation does not establish successful inference, and two completed
rounds do not by themselves establish improvement. Check all configured success
criteria, not merely the last action's status.

At a Harness turn boundary, write valid JSON to `.rsi/agent_next.json` under the
harness workspace: `{"prompt":"your own next action"}` to continue or
`{"stop":true}` to stop, subject to the task's stop policy. A prose conclusion
or a decision/reason object does not replace this protocol. Continue tools
within a turn when useful; do not wait for the Host to invent the next action.
