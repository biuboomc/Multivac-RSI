# Reviewed local vLLM request bounds adapter: live acceptance pending

Common commit `ca548e0` adds an independently installable plugin under
`examples/vllm_driver_bounds`, using the existing `rsiplat.driver_bounds`
entry point. No vLLM-specific Kernel dispatch or model-name heuristic is added.
All five reproduction branches received the same implementation.

Its request bound is reviewed prompt-context cap plus unchanged explicit
completion allowance. For the configured Qwen3-4B service this is
262144 + 128000 =390144 total tokens reserved per request. Exact terminal usage
returns unused reservation; unresolved usage keeps the reservation held. This
is not a reduction of Agent generation allowance or an approximate tokenizer.

The first adapter covers local-serve text Chat Completions with function tools.
It refuses n/best_of, model changes, multimodal inputs, prompt truncation overrides,
server-side tools, missing/conflicting output limits and duplicate JSON keys.
Receipt digests bind the model/endpoint/context and frozen implementation/live
negative-test artifacts. The trusted operator must review those artifacts;
schema validation cannot authenticate a dishonest file or remote service.
Service replacement needs fresh evidence; lifecycle attestation remains a gate.

Request/receipt contracts plus existing transport tests passed22 checks. This
does **not** prove real vLLM enforcement, provider token semantics or actual SDK
acceptance. No production bounds receipt was manufactured and no paid Agent
was launched. Public API and Responses adapters remain unimplemented.

## Independent live verification service

Submitted existing reviewed Qwen driver launcher to a new independent directory:
`/mnt/shared-storage-user/account/rsi/runs/local-qwen-driver-20261011-e5a2ecb3ab`.
Scheduler job `local-qwen-driver-a8bd011a942e-41729451`, replica
`local-qwen-driver-a8bd011a942e-41729451-5kcfg`.
The independent `rjob get` observation showed Starting on H200 node0098;
service health/startup is not proven yet. Do not reissue solely because it waits.
Resources:1 GPU,8 CPU,128000MB memory, bounded14400s service lifetime.
Existing pinned image, model revision and max-model-len262144 were reused;
initial assets/target models and user experiment storage were not removed.

Next inspect actual vLLM version/runtime arguments, obtain a safe short-output
token receipt and a genuine over-context rejection without changing max_tokens,
bind the evidence to this exact service lifecycle, and exercise the installed
plugin through the actual SDK. Release this verification service after completion
or terminal failure, preserving its directory and failure evidence.

AAR original evaluator582 and controller1902754 remained live at epoch1791687404:
719 replies/719 requests/719 claims, no final native output or Agent selection.
Counts are transport evidence, not final scores. Gödel request6 remains shelved.

The full unified-platform work goal remains active: five-task common-runtime
acceptance, training adaptation reports, broad LLM/VLM/Agent evaluation-library
acceptance, physical isolation, multi-role budgets, recursive N-layer RSI/replay/
reconnect and external-user final acceptance are not closed by this plugin.
