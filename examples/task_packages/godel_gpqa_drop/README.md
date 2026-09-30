# Gödel GPQA + DROP adaptation preparation

Status: task protocol and infrastructure preparation. This directory is not yet a runnable task package and no Gödel benchmark closure is claimed.

Use one shared adapter with two explicit task instances, GPQA and DROP. Each instance has its own initial solver, feedback, candidate source and final evaluation. Preserve the task metrics rather than inventing a combined GPQA/DROP average. The target is editable solver and Agent improvement logic, with no MiniCPM training dependency.

The official paper, pinned upstream commit, data hashes, split definitions and source discrepancies are recorded in [UPSTREAM_PROTOCOL.md](UPSTREAM_PROTOCOL.md). The current upstream DROP validation debug cap must be removed to restore the paper's 128-row validation. Full GPQA final evaluation requires the 166-row test split and five repeated evaluations; DROP requires the 800-row test split. Paper-level six-cycle numerical reproduction is distinct from an adapted platform task closure and must be reported explicitly.

## Isolation interface

`rsiplat.tool_rpc` provides a POSIX file queue for Host-mediated tools. A disconnected worker receives the queue and an immutable tool-client module. The Host retains the API key, provider configuration, allowed handlers and private audit directory. The Host reads bounded regular files through held directory descriptors, freezes accepted requests, executes only configured handlers, and publishes JSON results. Symlinks, hardlinks, FIFO requests and mismatched identities are rejected. A renamed queue directory cannot redirect the held Host directory descriptor.

Completed calls and interrupted calls are recognized from Host-private audit entries after restart. Interrupted calls are not automatically retried. `submit` returns a request ID; `observe` resumes observation of that same ID after an observation timeout. This preserves tool-call-count limits; it is not yet a generic wall/GPU/token budget recovery implementation. Task launchers must still provision and verify the network namespace, queue-only mounts, provider parameter validation and usage accounting.

## Verified infrastructure evidence

- Linux transport tests: 12 passed, covering model-tool round trips, malformed request boundaries, Host exception filtering, call budget rejection, recovery without repeat invocation and continuation of the same call after observation timeout.
- Actual Docker probe at source `b9f4b9c`: `/home/account/godel-private/rpc-probe-2/receipt.json`, passed=true, worker exit 0. The container had only loopback, zero external routes and no injected NewAPI/Gate key environment variables; it received `RPC_OK` from a Host-mediated Gemini call. The probe was a read-only, unprivileged, 0-GPU container with only the queue and client module mounted.
- The earlier 32-token probe produced truncated `RPC_` and is retained as a failed probe. The passing probe used 256 output tokens and finish_reason=stop. Its usage was prompt_tokens=7, completion_tokens=103 and total_tokens=110; provider metadata reports 100 reasoning tokens. Do not budget only the visible output characters.
- Later transport budget/descriptor-cleanup changes at `a6d9220` have Linux test verification; this record does not claim that the earlier live probe ran those later changes.

Pending: real H-worker/GPFS transport validation, controlled provider wrapper matching the upstream Agent API, public validation adapters, immutable source replay, genuine Agent-authored self-modification trajectories, matched initial-policy baselines, full final GPQA/DROP evaluation and final source selection. The Docker model-tool probe is not a benchmark or proof of Gödel self-improvement.

H-worker execution must also verify nonroot UID, empty effective/bounding capabilities and no-new-privileges after network namespace creation. `unshare -n` alone is insufficient when the editable process retains CAP_SYS_ADMIN. The Docker probe requests nonroot UID, drops all capabilities and enables no-new-privileges; equivalent H-worker enforcement remains pending.
