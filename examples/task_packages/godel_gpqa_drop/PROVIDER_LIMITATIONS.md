# Provider limitation record

The real Gemini adapter was verified on a four-row smoke (two GPQA and two DROP), with no credential in the solver or receipt. A larger sequential GPQA validation run reached a provider safety refusal at request index 7:

```json
{"status":400,"body":{"error":{"type":"prompt_blocked","code":"prompt_blocked","message":"request blocked by Gemini API: OTHER"}}}
```

The Host-only diagnostic is retained at `control-host:/home/account/godel-private/gpqa-diagnose-8-retry.provider-errors.jsonl`. One separate request returned a transient 502/EOF; the adapter now retries 408/425/429/5xx and transport failures with bounded exponential backoff. The prompt-blocked response is not retried and the run is marked incomplete.

This is an external provider limitation on a benchmark item. Rephrasing, removing content, or replacing the item would change the benchmark protocol, so the adapter does not do that. A complete GPQA baseline requires an approved model/provider route that serves every row under the same prompt and model configuration. Until then, no full GPQA accuracy or Agent feedback score is reported.
