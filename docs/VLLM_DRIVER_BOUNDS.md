# Reviewed single-sequence driver bounds (pending live acceptance)

This plugin uses the existing `multivac_rsi.driver_bounds` entry-point API and ships
in the core package. Select `vllm-reviewed-context` in
`agent.driver_transport.bounds_plugin`. Kernel changes are not needed.

Nothing it checks is particular to a serving library, so its code lives
neutrally at `multivac_rsi.driver_services.reviewed_bounds`;
`multivac_rsi.driver_services.vllm_bounds` is the import path the entry point names.
The registered name is historical and was deliberately left alone rather than
renamed or given a synonym; see
[managed model services](MANAGED_DRIVER_SERVICES.md) for why. Two
receipt schemas are accepted -- `multivac_rsi.vllm_context_bound.v1`, which
`managed-vllm` has always written and still writes, and
`multivac_rsi.reviewed_context_bound.v1`, which a later implementation writes. See
[managed model services](MANAGED_DRIVER_SERVICES.md).

It covers local-serve Chat Completions, one textual chat sequence and ordinary
function tools. It rejects extra sampling candidates, hidden server-side tools,
prompt truncation overrides, multimodal messages, implicit or conflicting output
limits, duplicate JSON keys and model changes. It does not modify request bytes
or the configured generation allowance.

Assistant history may contain textual `reasoning_content` or SDK textual
`reasoning`. Each spelling needs its own fresh receipt flag:
`reasoning_text_replay_verified` or `reasoning_alias_text_replay_verified`.
The managed plugin probes both tool-history request forms through the same
budgeted client, records each usage, and refuses startup if either fails.
Nontext or non-assistant reasoning remains unsupported. These probes establish
request acceptance and usage accounting; they do not prove how a model uses
historical reasoning internally.

The conservative reservation is **verified prompt-context cap + requested output
allowance**. For the reviewed Qwen deployment: 262144 + 128000 = 390144 tokens.
Measured terminal usage settles that reservation; unused tokens are available
again. Unknown usage keeps the reservation held through the existing ledger.

## Required operator evidence

Options: `receipt` (Host-only absolute path) and `receipt_sha256` (the frozen
receipt digest). The receipt format is:

```json
{
  "schema_version": "multivac_rsi.vllm_context_bound.v1",
  "base_url": "http://CONTROLLED_SERVICE:8000/v1",
  "model": "local-qwen3-rsi-driver",
  "max_model_len": 262144,
  "single_sequence_prompt_limit_verified": true,
  "completion_limit_verified": true,
  "implementation": {"path": "/absolute/implementation-evidence.json", "sha256": "DIGEST"},
  "negative_test": {"path": "/absolute/live-negative-test.json", "sha256": "DIGEST"}
}
```

The operator must independently review the actual pinned server implementation,
launch arguments, model identity, endpoint and live over-context rejection/token
receipts. The plugin verifies frozen evidence identities and scope, not the truth
of arbitrary user-authored files. `/models` metadata or a configured integer
alone does not prove enforcement. A replaced/restarted service requires fresh
evidence; this plugin does not discover or attest service replacement itself.
The Host must pin and manage that lifecycle. Public endpoints lacking this
controlled-service evidence are unsupported by this adapter.

The capability declaration means the reviewed deployment's bound is selected;
it is not a blanket guarantee about all vLLM versions or third-party endpoints.
This example passed request/receipt contracts and actual SDK/real-inference
acceptance for one reviewed pinned deployment. See
`progress/2026-10-11-live-vllm-bounds-sdk-proof.md`. That verification
service was stopped after proof; its receipt does not attest any replacement.
Do not activate it for paid production runs without fresh deployment evidence
and managed-service lifecycle review.
Responses, VLM and remote API providers need their own verified adapters.

## Optional process-instance binding

Trusted deployment setup can create `LinuxProcessIdentityObserver` from this
package using its Host Compute client, deployment lease and private PID file,
then pass it as `identity_observer` to `register_driver_service`. Configure
`service_binding` plus `service_identity: "process"` on driver_transport to
require it; a lease-only binding cannot satisfy that requirement.

The Linux observer returns only a SHA256 identity combining PID/start ticks,
kernel boot identifier, command digest and the explicit profile. Default
`identity_profile="executable"` additionally requires the executable path.
Operator-selected `identity_profile="lifecycle"` omits that path for restricted
procfs deployments; it detects process exit/replacement, not executable identity.
There is no automatic fallback when the default profile is denied. Missing, exited,
zombie or changed processes refuse before admission. No command/environment
text is returned. Other physical environments provide their own observer through
the same callable interface; Kernel does not interpret Linux process fields.

The PID file must be in trusted deployment storage. This probe does not itself
authenticate the HTTP listener, prevent external replacement after observation,
or detect in-place model/code mutation in the same process. Lifecycle locking
coordinates platform release; deployment authentication and hard isolation remain
separate capabilities requiring actual evidence.

The lifecycle profile passed actual background launch, stable observation,
process exit refusal and changed replacement on a managed zero-GPU worker
(`process-observer-preflight-20261011-d7f585de08`). The default profile's procfs
permission failure was retained in its own run. See the managed cache/serve
progress report for GPU inference verification; neither check alone establishes
production endpoint authentication or a complete research run.
