# Provider error receipts

`rsiplat.provider_errors.classify_provider_error()` now classifies common
upstream failures (`rate_limited`, `transient`, `upstream`, `request` and
`unknown`) and removes common API-key/bearer patterns from the message.

The Host metered LLM wrapper records `LedgerKind.PROVIDER_ERROR` with the
category, retryability and redacted message, then re-raises the original
exception. It does not replay a whole Agent turn automatically because a turn
may already have changed data, requested a lease or submitted an evaluation.
`retry_provider_call()` now provides an opt-in exponential-backoff receipt for
explicitly idempotent operations; it refuses non-retryable 4xx failures and
never wraps a whole Agent turn. Operation-aware scheduling remains the
controller's responsibility.
