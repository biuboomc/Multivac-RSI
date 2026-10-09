# Agent generation allowance

The current default per-response allowance is **262,144 tokens (256k)**.
It includes model reasoning when the provider accounts for reasoning in its
completion budget. It is separate from the input context window and the total
run budget.

`agent.env.RSI_MAX_TOKENS` configures the harness allowance. Explicit
`DSH_MAX_TOKENS` and `RSI_PI_MAX_TOKENS` overrides retain precedence. The DSH
SDK receives the final worker environment's value as `max_tokens`; Pi receives
it as `models[].maxTokens`. Direct AgentDriver and metered LLM calls use the
same 256k default. A caller can still explicitly choose a smaller allowance.

No model-name clamp is applied. If the selected endpoint rejects the requested
allowance, preserve and report that failure instead of reducing it or changing
models automatically. Provider/stream timeouts in the research worker examples
remain 7,200 seconds (2 hours); the overall Agent session can be longer.

The four research task examples' cumulative LLM budgets are 12,000,000 tokens,
instead of the former 50,000/80,000, so a single allowed 256k response does not
already exceed the entire run budget. This is a finite total budget, not a
promise of unlimited 256k responses. Gödel's evaluated-policy calls have a
separate cumulative budget and configured per-response allowance. Official
target decode protocols, such as AIME's 16,000 tokens, are independent.

Live runs use frozen source/configuration identities and persistent SDK
sessions. Editing the repository does not hot-update them. Build and record a
new source/wheel/configuration identity for subsequent launches; retain old
run evidence and release its owned resources before replacement.

On 2026-10-09 a synthetic request with no benchmark input verified that the
current NewAPI Gemini endpoint accepted `max_tokens=262144` (HTTP 200). A short
response establishes parameter acceptance, not the endpoint's effective
maximum on a long generation. The authorized GPT-6-luna fallback rejected
`max_completion_tokens=262144` (HTTP 400), reporting a 128,000-token maximum.
Do not select that fallback while requiring a 256k completion allowance.
