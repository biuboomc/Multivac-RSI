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

## Controlled vLLM diagnosis and retry

Trusted diagnostic 04 used run 10's actual trained checkpoint and Agent-authored
probe inputs through the same inference service staging and process boundary.
The model loaded, but Triton failed publishing `cuda_utils` with errno 18
(`Invalid cross-device link`) from a nested temporary directory to its parent.
The stderr remains in diagnostic 04's Host-only control directory. This establishes
the failure mechanism without mistaking the earlier unstaged diagnostic for it.

The existing optional `rsiplat.runtime_adapters.triton_atomic` adapter was baked
into a derived vLLM image through the ordinary framework image builder, offline
hash-locked wheel installation, version/import probes, push, and digest probes.
Its source and wheel provenance are retained under
`source/runtime/framework_images/20261012/vllm-controlled-cache/`. It is selected
using Triton's `TRITON_CACHE_MANAGER` environment setting; no inference/kernel
special case or filesystem permission change was added.

Trusted diagnostic 05 then completed with exit code 0 and four predictions over
the exact same checkpoint/input hashes. Its worker is stopped. The compact
result and complete image preparation receipt are respectively
[`2026-10-12-vllm-controlled-diagnostic-05.json`](../evidence/2026-10-12-vllm-controlled-diagnostic-05.json)
and [`2026-10-12-vllm-controlled-framework-images.json`](../evidence/2026-10-12-vllm-controlled-framework-images.json).
These prove environment compatibility, not Agent-owned RSI acceptance.

Run 12 was prepared separately with the verified image receipt, the explicit
cache-manager configuration and 48-hour queue limits. It passed configuration
checks and started on Gemini 3.8 Flash at 22:14 local time (14:14 UTC). The Agent
owns the next datasets, probes, training/evaluation requests and final selection.
The brief asks it to use its own bounded shell polling over the original request
for long queues, avoiding a Driver call per unchanged status. GPU two-round
acceptance remains pending. The existing atomic-cache and image tests passed
(13 tests); one initial test failure was a missing evidence fixture in the
uploaded source subset, which was supplied before that test passed.

Run 12 then ended at 22:16 local time with the same upstream
`Response incomplete: content_filter`, before any training submission. Its
zero-attempt record is retained in
[`2026-10-12-minimal-agent-loop-12.json`](../evidence/2026-10-12-minimal-agent-loop-12.json).
On the user's existing fallback authorization, run 13 selects GPT-6-luna using
`chat_completions` and `max_completion_tokens=128000`, preserving the verified
inference image, Target, evaluator and queue limits. It started at 22:19 local
time and is pending. The example's Driver protocol/output-parameter switches
are explicit configuration, without a model-name branch in the platform.

Run 13 was refused before training because the upstream Chat Completions route
requires reasoning disabled for function tools. The selected DSH SDK uses its
own selectable effort names and an explicit `reasoningEfforts` wire map. The
configured harness now accepts `RSI_DSH_REASONING_EFFORT` and
`RSI_DSH_REASONING_LEVELS`, mapped by the vendor adapter with no model-name
condition. A real DSH SDK against an offline local HTTP fixture verified tools,
`reasoning_effort=none` and `max_completion_tokens=128000` together; this is
wire-contract evidence, not an upstream or Agent-loop success claim. The
compact proof is
[`2026-10-12-dsh-reasoning-wire.json`](../evidence/2026-10-12-dsh-reasoning-wire.json).
47 related harness/Driver tests passed on Linux.

Run 14 started at 22:42 local time (14:42 UTC) with GPT-6-luna, explicit SDK
`off` mapped to upstream `none`, and the same verified Target/framework images,
fixed evaluator and 48-hour readiness configuration. Its real Agent loop is
pending. Previously stopped sessions are retained and are not resumed or
presented as successful runs.

Run 14 completed two Agent-owned GPU LlamaFactory training jobs and two fixed
lm-eval evaluations (scores 0.0 and 0.0). The first feedback was read at 14:56:59
UTC, and the Agent submitted a different data digest and evolved parent model
at 14:57:16. It selected `arithmetic-eval-2` at 14:59:53 and stopped with
`ok=true`, `completed_attempts=2`. The result is
[`2026-10-12-minimal-agent-loop-14.json`](../evidence/2026-10-12-minimal-agent-loop-14.json).
This proves the GPU training/evaluation iteration path without claiming model
improvement. It does **not** pass the full three-framework gate: the Agent's
inference input was a list of `text` objects, while the selected adapter requires
an `items` object containing string `id` and `prompt` fields. No inference GPU
was allocated for the malformed input.

The interface gap was that `infer.describe` exposed input modality and model
sources but no actual input schema. Inference adapters now declare an immutable
`input_contract`, just as training adapters do. The common action publishes it
and its own request schema; vLLM declares its JSON shape and distinct-ID rule.
No benchmark or model-name logic was added to the common action. 39 related
inference/resume tests passed, including descriptor discovery through the Agent
CLI, rejecting the observed malformed input before allocation, and contract
immutability. Run 15 started with this discoverable contract and otherwise the
same Driver/Target/images/evaluator/48-hour queue configuration. Full
three-framework acceptance remains pending.

Run 15 ended with `continuation_missing` and zero training jobs. Its three
retained request snapshots used plain recipe keys (`dataset`, `learning_rate`,
`max_steps`) instead of authorized JSON pointers. A generic exception projection
hid the correctable recipe syntax/scope error. The record is
[`2026-10-12-minimal-agent-loop-15.json`](../evidence/2026-10-12-minimal-agent-loop-15.json).

Training discovery now includes its request schema and documents `changes` as
an authorized JSON Pointer map. Recipe syntax/scope validation happens before
data snapshot or resource allocation and returns a fixed public explanation
referencing `mutable_fields`, without copying values or private error messages.
The same unchanged policy is applied again when compiling the plan; permissions
are not relaxed. 36 related Agent-entry/recipe/evaluation-handoff tests passed,
including correcting a rejected request under the original request ID and
allocating only once. Seven initial setup errors came from an omitted
`demo_control` test fixture in the uploaded source subset; supplying that fixture
made all seven affected tests pass.

Run 16 was prepared with this training interface and the inference contract,
passed plugin validation, and started independently. It retains the verified
framework image digests, GPT-6-luna Chat configuration, two-hour execution
limits and 48-hour allocation readiness. Acceptance is pending; Host operator
work has not supplied research data or submitted research operations.

Run 16 completed two GPU training jobs, two fixed evaluations (0.0, 0.0), changed
data after first feedback, selected `arithmetic-attempt-2` and stopped
`ok=true`. Its compact record is
[`2026-10-12-minimal-agent-loop-16.json`](../evidence/2026-10-12-minimal-agent-loop-16.json).
Full three-framework acceptance is still **not** claimed: two inference requests
used colon-delimited `training:job` selectors and were rejected before operation
registration or GPU allocation. The published model catalog listed only a source
prefix, leaving its delimiter and source-ID meaning implicit.

The shared catalog now publishes exact `selector_templates` and declared source
descriptions. The inference binding explains that a training source uses its
completed `job_id`, not its candidate ID; generic resolver authorization is
unchanged. 36 inference/continuation/terminal-recovery tests passed, including
instantiating the discovered template to infer over a completed owned checkpoint.
Run 17 was prepared separately, passed configuration checks, and started only
after run 16's controller had exited. The full acceptance path remains pending.

## Local thinking Driver verification (2026-10-13)

Run 17 ended with zero completed evaluations and `continuation_missing`. It
passed a probe-items file to `infer.submit --path`, where a separate request
object containing `model_id` and `items_path` is required. Its record is
[`2026-10-12-minimal-agent-loop-17.json`](../evidence/2026-10-12-minimal-agent-loop-17.json).
The already verified descriptors and authorizations are retained; no file-format
guessing aliases or task-specific repair controller was added.

Two isolated native SDK transport probes (no training or task acceptance) tried
GPT-6-luna Responses/high and Gemini Chat/high. Both received upstream HTTP 502
before successful two-turn continuation. Their source remains in
`source/runtime/reasoned_driver_probe_20261013.py` and
`source/runtime/gemini_chat_probe_20261013.py`. A usable reasoning-enabled API
route is not claimed.

Following the user's existing temporary-local-Driver authorization, run 19
selects the existing Qwen3-4B-Thinking-2507 assets through the managed-vLLM
deployment and context-bound plugins. The Target model and fixed evaluation
remain unchanged. The Driver reserves one GPU; training or inference can reserve
one additional GPU, with total concurrency limited to two and four leases.
Its configuration records context 262144, output allowance 128000, a 4-million
token accounting ceiling, and GPU/wall ceilings covering the configured
48-hour readiness windows. These are ceilings; resources are released on run
termination. No provider credential is required for this run.

The local plugin was built/installed separately with wheel SHA256
`9d4f4373243089d8f08ec18f92c04864339dbeeaa2232a8ca5c7b6629954f0ee`.
It uses the shared readiness observer and fresh process/context-bound verification,
without reusing a former service's evidence. 36 relevant deployment/bounds/guard
tests passed. An initial run 18 was refused before allocation because its
inherited DEPLOY role allowed zero GPUs; run 19 declares the Host-only deployment
GPU explicitly. Agent permissions were not widened. The run 19 controller
(PID2000492) and deployment rjob `rsi-20261013-003442-028df7-83174439` are live;
Driver readiness/bounds and Agent-owned acceptance are pending.

## Startup operation skill (2026-10-13)

Actual Agent failures are summarized in the packaged
`src/rsiplat/runner/skills_data/rsiplat-startup.md`: submission workspace versus
shell cwd, training JSON Pointer changes, inference request versus input files,
model source selectors, asynchronous observation and final/continuation protocol.
Adapter descriptions and configured limits remain authoritative; library examples
are conditional and the skill does not select research data or methods.

`prepare_turn_prompt` injects the complete concise skill into the first input,
including custom task briefs and plugin harnesses without native skill discovery.
The file is also distributed to workspace and harness skill directories. Later
Agent-authored continuation is returned unchanged. The existing DSH-specific tool
argument guidance remains separate. No frozen run 19 source or prompt was changed.

54 Linux tests passed across opening-brief, gate-skill, harness-surface and runner
harness coverage. These establish startup delivery, not successful Agent research
behavior. Full train/infer/eval acceptance remains pending. Validation used the
isolated runtime directory `source/runtime/startup-skill-validation-20261013` and
source archive SHA256
`2f77c0afb876d230e6e60bdc043de64e0dbed7610085dc39b9f453d86b0da915`.

## User-selected API Drivers (2026-10-13)

The user superseded temporary local-Driver selection: subsequent runs must use
the original API with one of `gemini-3.8-flash`, `gpt-6-luna`, `glm-5.3-flash`,
or `deepseek-v4.1-flash`. Run 19 has already exited with zero completed attempts
and `continuation_missing`; its managed Driver job is stopped. Do not launch
another local Driver as a fallback.

All four listed routes passed a fresh Chat two-request tool handshake, including
valid tool arguments, tool-result replay and final response. Evidence is in
`docs/evidence/2026-10-13-api-driver-tool-probe.json`; this is a transport check,
not native-harness or RSI acceptance. The probe's 4096 output allowance applies
only to short diagnostics and must not replace production Agent limits.

Next selected Driver is Gemini through Chat with max_tokens 65536 and a 7200s
request timeout. `examples/minimal_agent_loop/api_driver_gemini.json` contains
the selected `agent.driver` and environment fragment. Merge the environment
with the run's existing settings; remove prior model-specific reasoning
overrides and any managed local Driver service/transport configuration when
preparing a fresh API run. This fragment is not a standalone run config and
does not implement automatic mid-session model switching. Preserve the
configured credential/network and accounting boundary of the API run.

The other three are authorized alternatives if the chosen route proves unusable.
GPT-6-luna's probe used max_completion_tokens and reasoning_effort=none; Gemini,
GLM and DeepSeek used max_tokens without an explicit reasoning override. Actual
Agent output allowances for new GLM/DeepSeek routes still need validation; do not
infer their maximum from the short handshake. Credentials were supplied via
echo-disabled stdin and are absent from files and evidence.

## Submit envelope discovery (2026-10-13)

Run 19's retained native tool calls confirmed invented `--request` and
`--request-file` flags with `--path data`. Argparse silently abbreviated
`--request` to `--request-id`, handing the JSON string to the identity validator.
The error was therefore not evidence of scheduler failure. Both training and
inference CLI operations now reject abbreviated flags. Both descriptions expose
the common `submit_schema` (path to request JSON plus stable request_id), separate
from request-file `request_schema` and adapter-input `input_contract`.
The shared ID pattern and accepted payload remain unchanged. Rejections explain
the valid shape without echoing supplied data, and the startup skill includes
the corresponding CLI form without selecting research inputs.

Linux training/inference/opening/operation protocol checks passed before the
abbreviation fix. Targeted CLI/training/inference checks are then rerun for that
fix: 55 tests passed. Validation archives are under
`source/runtime/submit-schema-validation*`.

Gemini Chat completed two successive native DSH turns using output allowance
65536 and timeout 7200; each returned its expected reply. Report:
`docs/evidence/2026-10-13-native-api-gemini-dialogue.json`. This check did not retain
native tool transcripts and therefore establishes native dialogue compatibility,
not independently audited tool execution or RSI acceptance. The next real pilot
must retain its native evidence and satisfy all three framework stages.

Run 20 started from immutable source `3c963af` / `platform-submit-envelope-20261013`
with Gemini Chat, output allowance 65536, per-request timeout 7200, readiness
172800 and operation execution 7200. It retains required native trace/checkpoint.
The selected upstream API is unchanged; worker traffic uses the existing configured
control-host TCP relay. No local Driver or extra Driver GPU is selected.
Preparation and controller identity are under
`source/development_records/minimal-agent-loop-20261013-20/`.
At the latest observation controller PID2004110 is live, Agent lease is ready,
and training/inference are configured. No completed research attempt is yet
recorded. Revalidate the controller and original run handles before following up;
do not restart because an observation timed out. The operator preparation script
only assembles configuration and launches the Agent session; it does not create
training samples, probe items or research continuation.

Subsequent run 20 observation: the Agent successfully submitted its own
`requests/train_round1.json` as `train-round1`. The training GPU rjob
`rsi-20261013-015454-8b1fae-95679677` reached RUNNING and LlamaFactory SFT
completed. Candidate weights digest is
`f88f1e3e916928f7cb09a739bae76abbd2ed532517d26766003a94e9e852f691`;
the training resource receipt records RELEASED. Agent `train.evaluate` handed
that completed candidate to `attempt-1`, lm-eval finished at 0.0, and the Agent
read `eval.last_result`. Monitor's evidence_ok=false means that it still needs
at least two submissions to check an improvement round, not evaluator failure.
The first pre-submission last_result request correctly returned no existing
evaluation result, and the Agent continued without Host-authored repair.

Partial evidence is
`docs/evidence/2026-10-13-minimal-agent-loop-20-partial.json`, also available under
`source/development_records/minimal-agent-loop-20261013-20/partial-evidence-first-eval.json`.
Full-framework acceptance remains false: successful inference, feedback-driven
second-round changes, final selection and final native evidence are still pending.
The original Agent worker `rsi-20261013-013819-f2d446-386877` and controller
PID2004110 remained live at the latest observation. Do not replay its research
actions from the Host or restart while these handles are still active.

## Run 20 ended: functional three-framework loop (2026-10-13)

The controller has exited and all six identified jobs (Agent, two TRAIN, two
HEVAL, one INFER) were confirmed Stopped. Agent selected attempt-2, wrote its
stop marker and retained native evidence. Both training data hashes differ;
the second submission follows first completed-feedback read and evolves from
the first owned checkpoint. vLLM's model digest matches the selected second
candidate. The read-only audit checked native archive/member/checkpoint hashes,
Gate Agent origins, native CLI mentions, feedback order, completed operations,
persisted candidate_selection and resource receipts. It uses the selection
artifact/event, not the earlier scoring feedback's stale selected=false field.

Full operation-loop evidence is `docs/evidence/2026-10-13-minimal-agent-loop-20.json`
and `2026-10-13-minimal-agent-loop-20-audit.json`. The former now reports
nonempty_text_output_count separately: inference completed with four rows, four
generated tokens, and zero nonempty text outputs. Scores remain 0.0/0.0; no
accuracy improvement is claimed. Native execution has 68 steps inside one
Harness turn; two research rounds do not require two outer harness invocations.
The archive also records 27 retry events, so one completed run does not establish
stable API availability. Scope is operation-loop validation, not full platform,
API hard-budget enforcement, production recovery or five-paper completion.

MiniCPM environment preflight used the exact prepared training image, offline,
read-only model assets, CPU only, 4 CPU / 16GB limits and no training/generation.
The first diagnostic failed because the image's Python entrypoint interpreted
the supplied interpreter binary as a script; it never reached model loading.
The second explicitly selected the pinned interpreter as entrypoint and loaded
MiniCPM5-2B in bf16, parameter count 2516756480. LlamaFactory's existing template
parser (template=null) preserved the native Jinja template and matched its token
sequence for a neutral format fixture, avoiding a model-name branch or a custom
template implementation. GPU training compatibility remains unverified.
Receipt: `docs/evidence/2026-10-13-minicpm-llamafactory-compatibility.json`.

Ordinary model metadata probes made zero generation requests. The model list
exposes no numeric limits, single-model endpoints return JSON error envelopes
with HTTP200, and native Gemini model retrieval returns404. Record:
`docs/evidence/2026-10-13-api-model-metadata.json`. Do not interpret HTTP200 alone
as a usable model-cap contract or substitute assumed alias limits for reviewed
request bounds. The original API/model selection remains unchanged.

## GPQA public training handoff preparation (2026-10-13)

Inspection found that the scorer still required fixed_trainer's trainer_meta.json
despite migration to LlamaFactory. It was absent from legitimate framework output
and self-asserted, so it is no longer an authorization source. Shared
TrainingAction.authorize_artifact checks trusted producer binding, completed jobs,
frozen content, terminal evidence and optional GPU receipts. Broker projects
artifact_source only from its trusted binding. GPQA selects the GPU requirement
in its plugin; no benchmark branch was added to the common layer. Missing/forged
provenance and changed frozen output are rejected.

Queue and execution deadlines now come from frozen runtime options. Examples
select172800/7200, with separate Agent/task wall ceilings covering one reference,
five sequential train/eval rounds and initial Agent allocation. GPU/LLM totals
remain independent finite budgets. The example selects verified LlamaFactory
image/version, native template=null, bf16 and final-only model saving. Actual
MiniCPM tree digest is d2e0fad9ea6428793ca370faa2095dbae6c1416ba93c779fd3fd96a03a6a7b9b,
size5043808545 bytes, recorded in source/development_records.

96 Linux checks cover ownership, forged metadata, frozen-copy mutation, GPU
receipt requirements, scorer wiring, Broker and run configuration. Initial
failures were in new test setup (duplicate unchanged payload) and an old
placeholder expectation; corrected cases passed. Plugin check passed with no
resource/model dispatch. Validation archives are under
source/runtime/gpqa-owned-provenance-validation*-20261013.
Actual GPU training/full100/five rounds remain pending; control address,
API request-bound evidence and real protocol acceptance are still required.
