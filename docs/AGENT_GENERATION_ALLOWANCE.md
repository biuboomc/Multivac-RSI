# Agent generation allowance and request protocol

**Current availability (2026-10-09):** the production-entrypoint Luna probe now
receives an upstream HTTP503 `No available channel`. Its constructor is correctly
Responses / max_output_tokens / 128,000. The same complete entrypoint and a real
tool side effect pass with Gemini at 65,536. AI4AI V12 therefore explicitly uses
Gemini / Chat Completions / 65,536 / 7,200 seconds. Luna 128,000 configurations
remain ready for later runs when its channel is available. This is a recorded
startup choice, not a hidden clamp or a mutation of an existing session.

The selected API Agent driver is GPT-6-luna with a **128,000-token**
per-response allowance and a **7,200-second** provider/stream timeout. This is
 the larger verified provider maximum after the user accepted using the maximum
available allowance. The shared direct/metered driver default is 128,000.
It is distinct from the input context window and cumulative run token budget.

The initial 256k deployment was not supported in real Agent execution:
Gemini's streaming request rejected 262,144 and reported the range [1,65,537).
A short non-streaming gateway response with HTTP 200 did not prove that the
upstream model honored that allowance. Luna rejects more than 128,000.
Historical diagnostics and failed runs remain unchanged.

`agent.env.RSI_MAX_TOKENS` selects the harness allowance. Explicit
`DSH_MAX_TOKENS` and `RSI_PI_MAX_TOKENS` overrides retain precedence. DSH uses
the final worker environment, never silently applying a model-name clamp.
A selected provider that rejects the configured value fails transparently.
For Gemini, configure 65,536 explicitly; for other local or remote endpoints,
configure their supported allowance instead of assuming the default.

The driver configuration declares wire protocol and parameter spelling:

```json
{
  "kind": "openai_compatible",
  "base_url": "http://YOUR_GATEWAY/v1",
  "model": "gpt-6-luna",
  "api_key_env": "RSI_DRIVER_KEY",
  "timeout_s": 7200,
  "api_protocol": "responses",
  "output_limit_parameter": "max_output_tokens"
}
```

`chat_completions` accepts `max_tokens` or `max_completion_tokens`;
`responses` requires `max_output_tokens`. Direct driver requests use the
selected endpoint and response/usage schema. DSH configures its installed
`llm-pi-ai` plugin through the SDK's supported overlay for Responses or the
`max_completion_tokens` dialect; the existing DeepSeek route remains the
default Chat Completions path. Pi's model configuration also selects the API.
Configuration files contain credential variable names, never credential values.

The actual Luna Chat Completions tool request rejected reasoning with function
tools and required Responses or reasoning disabled. The selected implementation
uses Responses and does not disable reasoning to work around that restriction.
An actual SDK fixture verified streaming, a bash function call and its returned
tool result at 128,000. A separate real Luna SDK call completed the synthetic
READY prompt through the same route with the complete tool catalog present.
These are infrastructure checks, not research-loop acceptance or a forced
128,000-token long generation.

The five research task packages leave the cumulative LLM token cap unset
(`budget.llm_tokens: null`, 2026-10-14). It remains a reserved field: usage is
still ledgered, a metered request still needs an enforced per-request bound,
and `0` still admits no metered request. The earlier 12,000,000 value was a
uniform placeholder; measured Agent sessions used 4–12.5 million tokens
(mostly cached input), so it would have stopped Agents once enforced.
Godel's evaluated solver policy is a separate model/protocol binding; changing
the Agent driver does not change it implicitly. Fixed target decode protocols,
such as AIME's 16,000-token evaluation, are also independent.

Live source/configuration identities and persistent SDK sessions are frozen.
Repository edits do not hot-update existing runs. Build a new source/wheel and
record a new startup identity; preserve old evidence and release owned resources
before replacing that run.

The full serialized `AgentDriverSpec` must survive every boundary. Both the
Harness and the worker entrypoint previously rebuilt partial dictionaries and
discarded the protocol. The entrypoint now preserves the frozen runtime spec;
only an absent runtime spec uses the centralized `AgentDriverSpec.from_env`
compatibility mapping. The private native run-turn record includes the actual
constructor's provider, protocol, parameter and allowance.
