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

Validation: 38 focused contract tests passed on Windows and 576 selected Linux
contracts passed (`platform-linux-contracts-20261010-75467796f8`, four upstream
warnings). These are contract tests, not real vLLM service evidence. The copied checkpoint transport fixture
made zero paid model calls and allocated zero GPUs; its rerooted header means it
is not research recovery evidence.

Fresh deployment `gpqa-local-driver-20261011-687ce51986` passed the pinned
server implementation/context negative test and both metered textual history
probes. One-token simple request used 14 tokens; `reasoning_content` tool-history
request used 170; `reasoning` tool-history request used 181. Each returned exactly
one completion token. The independently hashed negative artifact records all
three receipts. The service receipt has both replay flags, context 262144 and
the configured model identity. These probes cover request acceptance and bounds,
not the model's internal use of historical reasoning or research completion.
Agent session startup has begun; full five-round acceptance remains pending.

The real Agent subsequently completed `eval.task_view` and independently
requested pristine-model reference evaluation (`ref-79883bd29b00433fabeac18b61f95370`).
Three research requests settled successfully after startup; cumulative usage
including probes was 32622 tokens at this observation. This crosses the previous
second-request refusal point. There are still zero training candidates, so this
is transport/Agent operation evidence, not five-round research acceptance.

Earlier launch `750482fa60` failed before allocation because its operator shell
did not load the cluster environment; zero model calls and zero GPU allocations.
The failed directory is retained. The new launch explicitly loads ssh-init.

Temporary Driver authorization: local Qwen3-4B Thinking uses a separately
budgeted GPU, 8 CPU, 128 GiB, context 262144, output 128000, timeout 7200 seconds.
MiniCPM and fixed evaluation protocols remain configured as before. New GPQA
five-round full-data acceptance still has zero accepted candidates.
