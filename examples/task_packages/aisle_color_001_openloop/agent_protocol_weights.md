# Research protocol: improve the weights of the model whose sessions plan this task

Task: open-loop colour matching: one target colour per instance, a plan of up to
twelve 200 microlitre Red/Green/Blue/water recipes. The evaluated sessions read
`evaluated_sessions/session_brief.md` plus one instance's own files and end with
one fenced JSON plan; the frozen simulator predicts each recipe's colour and the
instance scores the lowest CIEDE2000 to the target.

Candidate: a LoRA adapter over the base model that drives you
(`adapter_config.json` plus `adapter_model.safetensors`, what `rsiplat train`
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

Training: `rsiplat train describe` prints the library, the fixed recipe, the
fields you may change (`mutable_fields`) and the data roots. One job:

1. `rsiplat train submit --path <your request>.json --request-id round-r`, then
   `rsiplat train wait round-r --timeout 30` until completed. A refusal or a
   failure comes back with its message: read it, fix the data or the request,
   and submit again under a new request id.
2. `rsiplat train evaluate round-r --attempt-id round-r --rationale
   <your-reason> --changed-surface training_data`, then `rsiplat eval wait
   round-r --timeout 30` until completed, then read `rsiplat eval last-result`.
   Include the `required_submission_fields` listed in the inventory.

Only an adapter this training service produced can be scored. Every candidate
is checked against the completed job it came from, so `rsiplat eval
submit-attempt` with an adapter you wrote or edited yourself is refused: go
through `rsiplat train submit` and then `rsiplat train evaluate`.

Each evaluation serves your adapter on a GPU of its own and runs one fresh
session per `practice` instance under the fixed harness, so an attempt takes
time: budget it. A job whose training fails costs the lease but no attempt.

You get no GPU of your own: a training job's lease and the GPU an evaluation
serves your adapter on are the only cards this run has, and both are taken for
you. You cannot bring up a model to try prompts against, and `rsiplat train`
plus `rsiplat eval` are the only ways your work reaches a GPU. Reason about the
data you write; the score comes from the evaluation.

Before your first job, request `rsiplat eval submit-reference pristine_model`
and wait with `rsiplat eval wait <attempt_id> --timeout 30` until completed.
That measures the bare base under the same harness -- the number every candidate
of yours has to beat -- and does not count toward rounds.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop
after the first score.

You own continuation: after each turn write .rsi/agent_next.json as
{"prompt":"your next action"} to continue or {"stop":true} to stop. Select your
final completed candidate with `rsiplat eval request-final --attempt-id <ID>`. A
selected adapter that beats the pristine base on the fixed final evaluation by
the configured margin is served over the same base as the Driver of the next
generation.
