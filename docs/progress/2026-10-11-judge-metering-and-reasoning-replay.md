# Judge metering and reasoning replay

Thinking episode `gpqa-local-driver-20261011-ec92db2ab5` passed actual service
probes and entered the real Agent session. Native task_view executed; the next
model request was refused before dispatch as `driver_request_or_usage_invalid`.
Agent report: `turn_error`, one turn, zero candidates. Native trace/checkpoint
are retained; Driver job `rsi-20261011-161028-010d19-29136913` confirmed Stopped.

Installed-SDK fixture `sdk-reasoning-wire-20261011-808cecee3c` used two scripted
responses, no model calls/GPU. It reconstructed the wire transition: assistant
`content:null`, textual `reasoning_content`, and `tool_calls`, followed by a tool
result. The previous vLLM-bound adapter rejected the added message field.

The optional deployment adapter now accepts only assistant textual reasoning,
and only with a fresh `reasoning_text_replay_verified` receipt. Managed startup
makes a fixed reasoning/tool-history inference on the actual service, charges
its measured usage and binds that evidence before research starts. Nontext or
unreviewed reasoning remains refused. Context/output bounds stay262144+128000;
no Core model-name branch or token estimate replaces enforcement.

AAR Judge integration:

* `judge_transport` is an explicit optional task-plugin setting. Every mapped
  model uses the common configured Host model client and root token budget.
* Negotiation occurs before HEVAL allocation; transport configuration is frozen
  in the execution spec. Client contexts close on success/failure.
* Original model map, YES/NO suffix, temperature0, output limits and retry/attempt
  journal remain. Request-token admission/settlement is added rather than
  replacing the journal with a token estimate.
* Tests cover exact prompt/parameters, measured settlement, zero network calls
  on token rejection, unknown usage without paid retry, private journal filtering
  and rejection of a second unsupported model before any HEVAL execution.

These are common mechanisms plus task-level wiring. AAR still needs independently
verified bounds for its fixed remote routes and a new real episode; the old
over-budget/no-selection episode is not reset. All-role compute accounting,
hard boundaries and recursive acceptance remain under the original goal.

Runtime `d28a1b6`, wheel SHA256
`b5e39922e61936a578c3568da19cc6e221f44a3ab765e495ece2002e05ea855c`;
independent serving plugin SHA256
`ebcea29ea1f2a6c7cc0de56d51c6235e1b609ea7bb2092cde3d749b4cf046729`.
Linux `platform-linux-contracts-20261010-9150db7eb3`: 575 passed, four upstream
warnings, no model/GPU calls. New independently configured Thinking episode
`gpqa-local-driver-20261011-0530db0a3b`, PID1936635, is preparing service.
No completed training round or final selection is yet claimed.
