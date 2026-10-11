# Reviewed vLLM driver bounds (pending live acceptance)

This separate plugin uses the existing `rsiplat.driver_bounds` entry-point API.
Install its package in the Host environment and select `vllm-reviewed-context`
in `agent.driver_transport.bounds_plugin`. Kernel changes are not needed.

It covers local-serve Chat Completions, one textual chat sequence and ordinary
function tools. It rejects extra sampling candidates, hidden server-side tools,
prompt truncation overrides, multimodal messages, implicit or conflicting output
limits, duplicate JSON keys and model changes. It does not modify request bytes
or the configured generation allowance.

The conservative reservation is **verified prompt-context cap + requested output
allowance**. For the reviewed Qwen deployment: 262144 + 128000 = 390144 tokens.
Measured terminal usage settles that reservation; unused tokens are available
again. Unknown usage keeps the reservation held through the existing ledger.

## Required operator evidence

Options: `receipt` (Host-only absolute path) and `receipt_sha256` (the frozen
receipt digest). The receipt format is:

```json
{
  "schema_version": "rsiplat.vllm_context_bound.v1",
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
`../../docs/progress/2026-10-11-live-vllm-bounds-sdk-proof.md`. That verification
service was stopped after proof; its receipt does not attest any replacement.
Do not activate it for paid production runs without fresh deployment evidence
and managed-service lifecycle review.
Responses, VLM and remote API providers need their own verified adapters.
