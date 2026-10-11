# Reviewed local vLLM bounds: actual inference and SDK receipt proof

Plugin implementation `c93cdb2` is independently packaged and registered through
`rsiplat.driver_bounds`. Its committed LF wheel was byte-compared with source,
installed immutably in `source/runtime/user_plugins/vllm-bounds-c93cdb2-lf/installed`,
SHA256 `8e6c8870b0e53c872c14421a4f7a25efbcb69c9357f3488087b561c10cf625ea`.
The Host core was the unchanged c02c89d runtime; this is plugin extension without
benchmark/provider-specific Kernel code. Windows selected regressions passed102.

## Reviewed server enforcement

Independent service `runs/local-qwen-driver-20261011-e5a2ecb3ab` used the existing
pinned image/model and vLLM `0.16.0rc2.dev502+gade81f17f`.
Actual Python server argv contained `--max-model-len 262144` and max-num-seqs1.
Relevant installed chat protocol/serving and engine source digests/lines were
retained, showing prompt/context validation and sampling output limits.
`/models` independently matched the selected model/context.

Live proof directory `bounds-proof-1791687726445235322`:

- A max_tokens1 request returned prompt_tokens11/completion_tokens1/total_tokens12.
- `/tokenize` measured262169 prompt tokens; Chat Completions rejected that input
  with HTTP400 against context262144 while requested max_tokens remained128000.
- Implementation artifact SHA256
  `d81044f20809cba9f3ced5b79215430aef9559a9162f5aea1cc9d76b3cf43ace`.
- Negative-test artifact SHA256
  `319adfa9b54b5c4d7a76cffcc949b3711530fa92ddbfb5476fabf82c7844825f`.

The first runtime verifier matched the timeout wrapper as well as the Python
server and failed its uniqueness assertion. That failed proof directory was
retained; filtering by the actual Python executable fixed the observer.

## Installed plugin + actual SDK

`runs/vllm-bound-sdk-20261011-a864670a95` exercised the registered plugin through
`configured_driver_transport` and actual installed DSH0.1.5rc1. A supported
compatible-provider patch selected the scoped proxy. The native SDK made real
local model inference; this was a fixed infrastructure diagnostic, not research.

The first request reserved390144 =262144 context +128000 output allowance, then
settled exactly7220 tokens. Remaining382924 was insufficient to reserve the next
request's390144 bound, so the second SDK turn returned a scoped budget_exhausted
error with only one actual dispatch in the ledger. Request field max_tokens
remained128000 on both attempts; the plugin did not rewrite request bytes.
Native checkpoint SHA256
`afa579035f4fe4c13f8758ed241256131d83aaa554ff1fa709f5398ed364e202`, minimum_seq24.

The original diagnostic report incorrectly expected finish_reason=stop; this
SDK returned completed. An independent `completed_receipt_audit.json` verified
the retained ledger, native checkpoint, evidence digests and all ten checks,
ok=true, with **no new model request**. The original false report was preserved.
Future diagnostic code accepts the actual successful enum.

Earlier SDK diagnostic runs were retained independently:

- `be1211bfce` and `99d2cf8d8a` refused before dispatch because pi-ai included
  store:false. c93cdb2 admits only false and still refuses stored server state.
- `b27c511258`, `26fbdb5297`, `b1961034f4` encountered upstream502/EOF through the
  ambient proxy. They held the full390144 reservation as uncertain and blocked
  the next request; these reservations were not reset or reported as zero cost.
  Diagnostic routes were corrected by setting both no_proxy and NO_PROXY for
  the controlled internal service. The live proof used a new independent run.

No paid external model API was called. Local inference used the one-GPU service,
requested8CPU/128000MB, independently from Agent workers and target models.

## Cleanup and remaining scope

After proof, `rjob stop local-qwen-driver-a8bd011a942e-41729451` succeeded.
Independent rjob get confirmed Stopped, replica
`local-qwen-driver-a8bd011a942e-41729451-5kcfg` STOPPED. No user experiment directory
or initial asset was removed. The reviewed receipt belongs to that stopped
service and must not be used to attest a replacement endpoint.

This proves conservative bounds and exact settlement for this reviewed local
service and SDK path. Normal local-process/Compute launch were verified in prior
diagnostics; this run invokes the configured transport context directly, not the
entire research startup path with this plugin. Production managed-service
lifecycle binding/replacement detection remains open, as does a verified remote
API bound. Do not claim arbitrary receipt authenticity, universal vLLM support,
network isolation, or all-role cumulative budget completion.

The five-task common-runtime acceptance, complete training adaptation reports,
LLM/VLM/Agent library acceptance, physical isolation, N-layer RSI with safe
replay/reconnect and external-user final acceptance remain active. Gödel request6
is shelved; the old AAR stopped Agent has no safe runnable checkpoint and its
accepted evaluator remains separately observed/drained.
