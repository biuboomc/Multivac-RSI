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
