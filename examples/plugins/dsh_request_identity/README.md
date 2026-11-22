# Optional SDK request-identity prototype

This separate client extension uses DSH public `agent/request` and `llm/stream`
hooks and a scoped standard fetch wrapper. It is not automatically installed or
enabled by the platform. It was exercised on installed DeepSeek Harness0.1.5rc1.

An explicit SDK patch inserts the trusted module:

```json
[
  {"insert": [{
    "id": "multivac-rsi-dsh-request-identity",
    "name": "/absolute/trusted/identity.mjs",
    "config": {
      "header": "Idempotency-Key", "namespace": "root-driver",
      "provider": "multivac-rsi-compatible", "baseURL": "http://CONTROLLED-PROXY:PORT/v1"
    }
  }]}
]
```

The header must match the budget proxy configuration. Keep the caller namespace
stable on recovery and distinct across independent callers. IDs derive from
namespace/session/turn/step/provider/model, not payload equality. Retry in the
same observed SDK slot reuses its ID; the next independent turn gets another ID.
This is identity, not authentication. Proxy scoped credentials remain necessary.

Only the declared provider and two OpenAI-compatible POST endpoints are scoped.
Request bodies, authorization, generation allowance and cancellation signals
are forwarded unchanged. Missing coordinates, conflicting existing IDs and
unsupported auxiliary calls fail rather than dispatching without identity.
Unrelated fetch traffic and other providers retain native behavior. The fetch
wrapper is restored on extension disposal; no provider internal method is patched.

Actual installed SDK probe with a scripted endpoint verified two ordinary turns
and a controlled503 retry: three HTTP attempts; the first two used the same
ID and exact payload digest; the third used a different ID. max_tokens128000
remained configured. This proves live SDK retry identity for that fixture,
not paid inference, production bound enforcement or cross-process recovery.

Cold SDK restore coordinate stability, combined strict proxy/error handling,
completed-response replay/tool dedup, auxiliary calls, Responses protocol and
multiple concurrent sessions still need evidence. Do not enable this prototype
for research runs until those capability/authority gates are satisfied.
