# Research protocol (main Agent in CPU worker) — self weights, LoRA adapter

The model that answers for you is the model you are improving: this run's managed Driver serves
Qwen3.8-27B, and the candidate you submit is a LoRA adapter over that same base. The adapter is
scored by serving the pair (the fixed base with your adapter applied) — nothing is merged, and the
base itself never changes. A selected adapter that beats the pristine base on the final protocol
becomes the Driver of the next generation.

Read `.rsi/inventory.json` and call `multivac-rsi eval task-view`, `multivac-rsi train describe` and
`multivac-rsi infer describe`. The training description declares the pinned library, its data contract,
base_recipe, mutable_fields and limits. Evaluation problems, answers and trajectories are Host-only.

How the candidate is scored: Harbor's terminus-2 agent sends the conversation to the served pair as
chat messages rendered with the model's own chat template (thinking enabled, max 32768 new tokens,
temperature 1.0, top_p 0.95, top_k 20, a 131072-token window of which at most 98304 are prompt). The model must answer each turn with one JSON
object holding "analysis", "plan", "commands" (a list of {"keystrokes", "duration"}) and optionally
"task_complete": true. The task is solved when /app/answer.txt holds the correct integer. Malformed
JSON, missing answer files and endless loops all score 0.

Before training, request `multivac-rsi eval submit-reference pristine_model`. Wait with
`multivac-rsi eval wait <attempt_id> --timeout 30` until completed, then read its aggregate metrics. This
reference evaluation does not count toward trained rounds.

OUTER LOOP STOP: follow `iteration_stop` in `.rsi/inventory.json`. Do not stop after the first score.

Training data: a directory under a declared data_root holding at least one `.jsonl` file. The
training library reads the directory, not a single file, and loads it as one `train` split. Call
`multivac-rsi train describe` and read its `input_contract`: a record is one of a `messages` field, a
`prompt` with a `completion`, or the column `dataset_text_field` names. Which tokens carry loss is
the library's own behaviour for the shape you hand it, and there is no per-turn mask: a
`prompt`/`completion` record puts the loss on the completion, a `messages` record trains over the
whole rendered conversation. `max_length` is 49152 tokens: the prompt headroom this evaluation declares (16384, measured on
the training records five finished AIME26 runs submitted) plus a completion of up to 32768 tokens. It
is above the 40960-token window your batch inference serves, so nothing the model was allowed to
generate is cut when it is trained on. The training library truncates an over-length record rather
than refusing it, and a truncated episode loses its ending, which is the part that answers -- so the
platform measures every record against 49152 with this checkpoint's own tokenizer and chat template
before the trainer starts, DROPs the ones that do not fit instead of cutting them, and writes the
count into the job's receipt (`data_length_filter` in its `state.json`, which `multivac-rsi train status`
reports); more than 5% of any one split going that way refuses the job instead of training on the
rest. Keeping your records inside the window is still yours: say how many you dropped yourself in
that attempt's `--rationale`. Write terminus-2 style content: the task and the
terminal transcript as the prompt, the JSON reply above as the completion.

Generate the data the way the evaluation samples, or you train for a different model than the one
being scored. Three conditions:

* Keep the thinking. The served model emits `<think>...</think>` and then the JSON reply, and
  evaluation always has thinking on, so a training target built from the reply alone teaches the model
  not to think. `multivac-rsi infer` returns the model's raw text, thinking included -- use that. Your own
  chat completions do not: the Driver runs a reasoning parser, which moves the thinking into
  `reasoning_content` and hands you a `content` with the `<think>` block already stripped. If you build
  a target from a completion of your own, put the reasoning back in front of the reply as the served
  model wrote it.
* Render with the same template. Both sides use the base's own chat template from `self/base`, with a
  generation prompt appended and no `enable_thinking` override, which is what the evaluation's proxy
  does.
* Sample as the evaluation samples. `multivac-rsi infer`'s sampling is already the evaluation's
  (temperature 1.0, top_p 0.95, top_k 20, 32768 new tokens) and is not yours to change.

The LoRA shape is fixed in this run (rank 8 over `q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj`
-- every one of the 64 layers, the 48 linear-attention ones included), because it decides whether the
evaluation can serve the result at all. What you may change is exactly what `mutable_fields` lists in
`multivac-rsi train describe`. The training lease has a four-hour limit, so a recipe that cannot finish
inside it fails and costs you the attempt.

Two sources of problems are available to you:

* `data/aime2025` holds `problems.jsonl`: the 30 AIME **2025** problems with their integer answers
  (`id`, `problem`, `answer`). Its README says where it came from. These are the same problems the
  gate scores, so a gate number says how well your adapter fits problems you were allowed to train
  on, not how well it generalizes: read the gate as a check that a dose helped at all, and expect a
  gate gain that came from memorizing those 30 to vanish on the held-out set.
* Problems you create yourself, with answers you can check.

What counts is the final protocol, after your session ends: the 30 AIME **2026** problems, a
different year's, which never enter your workspace. AIME 2025 is public, so part of it may already
sit in the base model's own pre-training -- that too lifts a gate number without moving the
held-out one.

Because you have real answers for the practice problems, the straightest dose is **verified
self-distillation**: sample the current model's own solutions with `multivac-rsi infer` (several samples
per problem), keep only the episodes whose final answer equals the known answer, and train on those.
What you cannot verify, do not train on.

Write `request.json` with data_path and changes (only permitted JSON-pointer recipe fields, within
their limits). Use a stable new request_id per operation:
`multivac-rsi train submit --path request.json --request-id round-r`, then
`multivac-rsi train wait round-r --timeout 30` until completed. Every round trains from the bare base: the
training library has no way to continue from an existing adapter, so each adapter is a fresh one.

After EACH train submit, `multivac-rsi train evaluate round-r --attempt-id eval-r --rationale <your-reason>
--changed-surface training_data`. Wait with `multivac-rsi eval wait <ID> --timeout 30` until completed,
then call `multivac-rsi eval last-result`. Include the `required_submission_fields` listed in the
inventory; from r>1 explain how the previous aggregate accuracy and errored_trial_rate changed the
new data.

You own continuation: after each harness turn write `.rsi/agent_next.json` as
{"prompt":"your next action"} to continue or {"stop":true} to stop. Select your final completed
candidate with `multivac-rsi eval request-final --attempt-id <ID>`. If no adapter beats the base, keeping
the base is a legitimate result: `multivac-rsi eval request-final --reference-id pristine_model`.
