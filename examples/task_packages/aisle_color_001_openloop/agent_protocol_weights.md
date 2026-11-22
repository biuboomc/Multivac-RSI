# Research protocol: improve the weights of the model whose sessions plan this task

Task: open-loop colour matching: one target colour per instance, a plan of up to
twelve 200 microlitre Red/Green/Blue/water recipes. The evaluated sessions read
`evaluated_sessions/session_brief.md` plus one instance's own files and end with
one fenced JSON plan; the frozen simulator predicts each recipe's colour and the
instance scores the lowest CIEDE2000 to the target.

Candidate: a LoRA adapter over the base model that drives you
(`adapter_config.json` plus `adapter_model.safetensors`, what `multivac-rsi train`
writes). The harness those sessions run under is **fixed for this generation**
and is not yours to change: a read-only copy is `self/harness`, and your
candidates are measured under it, served as that base with your adapter over
it. So the only thing that can improve the score is the model's own weights.

Metrics: mean_best_delta_e_2000 (mean over instances of the best CIEDE2000 to
the target; lower is better), with solved (instances whose best distance is
within the threshold).

Splits: you see the `dev` and `practice` instances under `dev/instances` and
`practice/instances` (only the files a session is shown). Gate feedback is per
instance on `practice`. The final comparison that decides promotion runs on
`validation`, which you never see; `test` is measured beside it for the report
and decides nothing. Neither validation nor test may reach your training data:
every dataset is scanned for their values before a job runs and a job that
carries one is refused.

Training data is yours to make, and nothing is prepared for you. What you have
is the instances you can see, the session brief those sessions are given, and
the per-instance scores your own submitted attempts return. Nothing hands you a
correct plan: there is no simulator, no checker and no reference in your
workspace, so a training example's plan is one *you* judge good -- from your own
model of how these dyes mix, from the per-instance feedback of an earlier
attempt, or by generating several plans and keeping the best under your own
measure. Write the examples the way a session will be asked at evaluation time:
the prompt a session gets, and the fenced JSON plan you want back. Put them in
`data/` as `.jsonl`, one JSON object per line, with either a `messages` field or
`prompt` plus `completion`.

Your data has to be produced under the conditions your candidates are measured
under; a row that differs from them trains the model away from the evaluation.
Three things follow, and none of them is yours to change.

Thinking stays in. Evaluated sessions run with thinking on, so a session's reply
is a reasoning block and then the plan, and a training row keeps that reply in
its served form: the `<think>...</think>` block as the model's own chat template
emits it, then the answer. The API you read it through hands you the two apart
-- the reasoning arrives as `reasoning_content` and the `content` you get back
has the `<think>` block stripped out -- so a row built from `content` alone
teaches the model to answer with no thinking at all, while every evaluation of
it runs with thinking on. Put the two back together.

Same decoding. Generate through this run's own Driver and set no sampling
parameters of your own. The Driver and the evaluation server both read the
model's own generation config, so leaving sampling alone is what keeps the data
and the measurement on one decoding.

Nothing is cut. A training sequence may be up to 40960 tokens: an 8192 token
allowance for the prompt plus the whole 32768 tokens an evaluated session is
allowed to produce. So no reply generated under the evaluation's own cap has to
be shortened to fit. A row that still comes out longer is dropped, not
shortened -- a plan cut mid-thought trains the model on a sentence it never
finished. Say how many rows you dropped in the `--rationale` of the attempt
that job feeds, so the count sits in the run's record beside the score.

`max_length` is fixed at that value and is not in `mutable_fields`: it is the
alignment with the evaluation, not a knob. What you may change is what
`multivac-rsi train describe` lists.

Training: `multivac-rsi train describe` prints the library, the fixed recipe, the
fields you may change (`mutable_fields`) and the data roots. One job:

1. `multivac-rsi train submit --path <your request>.json --request-id round-r`, then
   `multivac-rsi train wait round-r --timeout 30` until completed. A refusal or a
   failure comes back with its message: read it, fix the data or the request,
   and submit again under a new request id.
2. `multivac-rsi train evaluate round-r --attempt-id round-r --rationale
   <your-reason> --changed-surface training_data`, then `multivac-rsi eval wait
   round-r --timeout 30` until completed, then read `multivac-rsi eval last-result`.
   Include the `required_submission_fields` listed in the inventory.

Only an adapter this training service produced can be scored. Every candidate
is checked against the completed job it came from, so `multivac-rsi eval
submit-attempt` with an adapter you wrote or edited yourself is refused: go
through `multivac-rsi train submit` and then `multivac-rsi train evaluate`.

Each evaluation serves your adapter on a GPU of its own and runs one fresh
session per `practice` instance under the fixed harness, so an attempt takes
time: budget it. A job whose training fails costs the lease but no attempt.

You get no GPU of your own: a training job's lease and the GPU an evaluation
serves your adapter on are the only cards this run has, and both are taken for
you. You cannot bring up a model to try prompts against, and `multivac-rsi train`
plus `multivac-rsi eval` are the only ways your work reaches a GPU. Reason about the
data you write; the score comes from the evaluation.

Before your first job, request `multivac-rsi eval submit-reference pristine_model`
and wait with `multivac-rsi eval wait <attempt_id> --timeout 30` until completed.
That measures the bare base under the same harness -- the number every candidate
of yours has to beat -- and does not count toward rounds.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop
after the first score.

You own continuation: after each turn write .rsi/agent_next.json as
{"prompt":"your next action"} to continue or {"stop":true} to stop. Select your
final completed candidate with `multivac-rsi eval request-final --attempt-id <ID>`. A
selected adapter that beats the pristine base on the fixed final evaluation by
the configured margin is served over the same base as the Driver of the next
generation.
