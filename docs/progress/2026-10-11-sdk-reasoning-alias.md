# SDK reasoning alias and configured client lifetime

The actual-history transport fixture
`sdk-real-reasoning-wire-20261011-1eec3d2a92` captured an assistant message
with `content: null`, textual `reasoning`, and `tool_calls`. The earlier scripted
fixture emitted `reasoning_content` instead. The reviewed vLLM request adapter
refused the actual `reasoning` field before token admission. This explains the
second-request refusal in GPQA episode `0530db0a3b`; it does not establish any
training or research completion.

The optional vLLM adapter now covers each textual spelling only when its own
fresh deployment receipt proves a successful, metered tool-history request.
Startup probes both spellings with unchanged one-token output allowances and
records their separate usage. Nontext reasoning, non-assistant reasoning,
multimodal requests, and unverified spellings remain refused. Original request
bytes and research reasoning are not rewritten. This is a transport capability,
independent of the benchmark, model being trained, and Agent research strategy.

Configured Host model clients also refuse use after their context closes, before
network access or budget admission. This applies equally to Agent, Monitor, and
Judge clients.

Validation: 38 focused contract tests passed on Windows. These are contract
tests, not real vLLM service evidence. The copied checkpoint transport fixture
made zero paid model calls and allocated zero GPUs; its rerooted header means it
is not research recovery evidence. New real deployment validation is pending.

Temporary Driver authorization: local Qwen3-4B Thinking uses a separately
budgeted GPU, 8 CPU, 128 GiB, context 262144, output 128000, timeout 7200 seconds.
MiniCPM and fixed evaluation protocols remain configured as before. New GPQA
five-round full-data acceptance still has zero accepted candidates.
