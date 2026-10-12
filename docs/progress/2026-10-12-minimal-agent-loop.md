# Minimal Agent iteration acceptance

The five research reproductions remain paused. This isolated pilot asks a real
Compute worker Agent to create training data, submit LlamaFactory full-weight
training, optionally probe the checkpoint with vLLM, evaluate through the
fixed lm-evaluation-harness adapter, read aggregate feedback, change its next
training request, and select a completed candidate after two evaluations.
The Host supplies configured tools, permissions, resource admission, evaluation,
and Monitor evidence; it does not write training examples or choose the second
attempt. The starting model is a tiny random GPT-2 checkpoint and the fixed
holdout contains two arithmetic examples. Passing this pilot establishes a
workflow boundary, not research-quality accuracy.

`examples/minimal_agent_loop/prepare.py` creates a run-specific Task Package
outside the run directory and freezes `launch.json` inside a new `runs/<id>`.
Its inputs include an explicit policy template, storage root, cluster group,
Agent image, Driver route, and output limit. It binds the already prepared
LlamaFactory, optional vLLM, and lm-eval image receipts,
the model and evaluation asset identities, a two-attempt stop rule, and an
isolated Compute worker. The three framework images and their independent
library smoke are documented in `FRAMEWORK_IMAGE_PREPARATION.md`.

The acceptance evidence must show, in one run:

1. The Agent creates distinct data or an authorized recipe change after seeing
   the first projected evaluation result.
2. Two `train.submit` requests complete with owned full checkpoints, and two
   `train.evaluate` requests complete through the configured evaluator.
3. The Agent calls `eval.request_final`, writes its own stop decision, and the
   Monitor trace orders these actions without a Host research follow-up.
4. Training, inference, evaluator image digests, fixed assets, GPU receipts,
   and any failure remain in the run directory.

Pilot evidence so far:

| Run | Observation |
| --- | --- |
| `minimal-agent-loop-20261012-01` | Worker Driver request timed out before training. |
| `minimal-agent-loop-20261012-02` | Generic HTTP proxy reached NewAPI but Gemini returned HTTP 502. |
| `minimal-agent-loop-20261012-03` | Control-host TCP relay let Gemini use the platform tools and generate data. Training was prematurely failed when a 30-second READY observation timed out while the GPU job remained queued. |
| `minimal-agent-loop-20261012-04` | Luna repeatedly supplied redundant shell escalation arguments; no training request. |
| `minimal-agent-loop-20261012-05` | Agent generated data; GPU training saved `model.safetensors`, but a post-training Agent log query used an obsolete rjob CLI form and marked the training operation failed. |
| `minimal-agent-loop-20261012-06` | Luna Responses continuation received upstream `invalid_encrypted_content`. |
| `minimal-agent-loop-20261012-07` | Diagnostic-only run stopped before training after the rjob log CLI cause was identified. |
| `minimal-agent-loop-20261012-08` | GPU supplemental run: first Agent-owned train and fixed evaluation completed; Agent read score 0.0 and submitted a second training request. Optional vLLM inference failed. The second GPU training job remained `STARTING/Unschedulable` for about 30 minutes, so the run and pending rjob were stopped. GPU two-round acceptance is **not** claimed. |
| `minimal-agent-loop-20261012-09` | **CPU two-round loop accepted.** The Agent generated distinct data, completed two LlamaFactory full-weight training jobs, requested two fixed lm-eval evaluations, read both aggregate scores (0.0, 0.0), selected `eval-round-2` through `eval.request_final`, and the session ended `ok=true`, `completed_attempts=2`, `stop=attempts`. The second rationale records an expanded 1500-example dataset and changed allowed recipe values. No accuracy gain is claimed. |

The compact, non-secret acceptance evidence for run 09 is
[`docs/evidence/2026-10-12-minimal-agent-loop-09.json`](../evidence/2026-10-12-minimal-agent-loop-09.json).
Its sequence records the first feedback at 08:15:10 UTC, a different
Agent-submitted data digest at 08:15:33, the second feedback at 08:23:31,
and Agent final selection at 08:23:43.

The Compute fixes are independent of the arithmetic pilot: a short gateway
observation timeout now raises `TimeoutError` while retaining the queued lease,
and rjob log queries use the installed CLI's `logs job <name>` syntax. A
Host-only training diagnostic records exception frame locations without error
message text or request parameters. The control-host TCP relay is a temporary
network route for this pilot; it is not an Agent tool or a research controller.
The CPU run's stop came from the configured two-attempt limit after the Agent
selected its final candidate. Its native trace also shows the Agent writing a
stop intent, though the retained report is the authoritative accepted outcome.
The temporary relay was stopped after the supplemental GPU run ended.

The follow-up acceptance run `minimal-agent-loop-20261012-10` uses the same
common interfaces, explicit two-hour operation timeouts, and configured eager
float16 inference with caches in the worker's writable `/job` directory. It
requires a successful Agent-created inference probe as well as the two-round
training/evaluation loop. A separate `minimal-vllm-diagnostic-20261012-02`
compares inference runtime settings and the controlled process boundary on the
previous trained checkpoint; it is diagnostic evidence, not Agent-loop
acceptance. Its 4-CPU/32-GB request replaces the stopped 8-CPU/128-GB diagnostic
request. The diagnostic and Agent's first training job are currently queued.

At 18:36 local cluster time, both replicas remained `STARTING/Unschedulable`.
The user confirmed that no resource alternative is available and requested
waiting in the existing queue. The Agent continues observing its original
training request within the configured two-hour readiness limit; no replacement
research request has been submitted by the Host.

The example evidence collector now includes inference states, model/input/output
identities, prediction counts, and inference submission/completion ordering,
without copying prompts or predictions. A local fixture verified successful and
failed inference projections and content exclusion. Recollection of the accepted
CPU run confirms its inference list is empty, so it cannot be mistaken for GPU
three-framework acceptance. Interrupted run 08 has no final Agent report and
remains unaccepted; the collector intentionally requires a finished-run report.

The requested real-time Monitor web page across all active RSI runs is deferred
until this minimal acceptance path is complete.

## 48-hour queue configuration and run 10 outcome

Run 10 eventually acquired a GPU after approximately 6256 seconds of provisioning.
Its first training completed, and the fixed lm-eval worker ran with return code 0
and score 0.0. Its Agent-created inference failed. The Driver then returned
`Response incomplete: content_filter`; the Agent session stopped with one
completed attempt and no final selection. GPU two-round acceptance remains
incomplete. The compact record is
[`2026-10-12-minimal-agent-loop-10.json`](../evidence/2026-10-12-minimal-agent-loop-10.json).

The separate vLLM diagnostic passed both unconfined runtime settings, but its
boundary phase failed reading the model under the original shared-storage path.
That diagnostic did not stage its model under `/job` as the real inference
service does, so its boundary failure does not identify the cause of the real
Agent inference failure.

On the user's request, the new pilot defaults to a 172800-second allocation
readiness window. Training and inference select it through
`TaskSpec.extra.service_execution.<role>.ready_timeout_s`; fixed evaluation
selects it through `execution.ready_timeout_s`. Execution limits remain 7200
seconds after allocation. The common service policy implements the separation
without benchmark-specific conditions. The pilot's Agent wall limit covers five
sequential queue/execution windows plus one hour (903600 seconds), and the task
wall limit adds another hour (907200 seconds). These are outer ceilings, not
requests to execute on GPU for that duration.

Run 11's immutable configuration was prepared in a new run/package directory and
passed `--check-plugins`, with asserted 48-hour readiness and two-hour execution
limits. It has not been launched: the next investigation is the retained real
inference failure, rather than repeating the known failing inference settings.
Linux service/training/inference tests passed, including simulated queue waits
beyond two hours, configured queue expiration, unchanged request identity, and
unchanged execution limits.
