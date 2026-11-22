# Gödel GPQA + DROP adaptation preparation

Status: task protocol and infrastructure preparation. This directory is not yet a runnable task package and no Gödel benchmark closure is claimed.

DPO's adapted task has now closed; its verified shared platform mechanisms are merged into this branch at `f8c5b73`. The merged branch's full Linux regression suite passes with four skipped checks. Continue with the actual Gödel provider/evaluation adapters and source-improvement runs.

Use one shared adapter with two explicit task instances, GPQA and DROP. Each instance has its own initial solver, feedback, candidate source and final evaluation. Preserve the task metrics rather than inventing a combined GPQA/DROP average. The target is editable solver and Agent improvement logic, with no MiniCPM training dependency.

The official paper, pinned upstream commit, data hashes, split definitions and source discrepancies are recorded in [UPSTREAM_PROTOCOL.md](development_records/UPSTREAM_PROTOCOL.md). The current upstream DROP validation debug cap must be removed to restore the paper's 128-row validation. Full GPQA final evaluation requires the 166-row test split and five repeated evaluations; DROP requires the 800-row test split. Paper-level six-cycle numerical reproduction is distinct from an adapted platform task closure and must be reported explicitly.

## Isolation interface

`multivac_rsi.tool_rpc` provides a POSIX file queue for Host-mediated tools. A disconnected worker receives the queue and an immutable tool-client module. The Host retains the API key, provider configuration, allowed handlers and private audit directory. The Host reads bounded regular files through held directory descriptors, freezes accepted requests, executes only configured handlers, and publishes JSON results. Symlinks, hardlinks, FIFO requests and mismatched identities are rejected. A renamed queue directory cannot redirect the held Host directory descriptor.

Completed calls and interrupted calls are recognized from Host-private audit entries after restart. Interrupted calls are not automatically retried. `submit` returns a request ID; `observe` resumes observation of that same ID after an observation timeout. This preserves tool-call-count limits; it is not yet a generic wall/GPU/token budget recovery implementation. Task launchers must still provision and verify the network namespace, queue-only mounts, provider parameter validation and usage accounting.

## Verified infrastructure evidence

- Linux transport tests: 12 passed, covering model-tool round trips, malformed request boundaries, Host exception filtering, call budget rejection, recovery without repeat invocation and continuation of the same call after observation timeout.
- Actual Docker probe at source `b9f4b9c`: `/home/account/godel-private/rpc-probe-2/receipt.json`, passed=true, worker exit 0. The container had only loopback, zero external routes and no injected NewAPI/Gate key environment variables; it received `RPC_OK` from a Host-mediated Gemini call. The probe was a read-only, unprivileged, 0-GPU container with only the queue and client module mounted.
- The earlier 32-token probe produced truncated `RPC_` and is retained as a failed probe. The passing probe used 256 output tokens and finish_reason=stop. Its usage was prompt_tokens=7, completion_tokens=103 and total_tokens=110; provider metadata reports 100 reasoning tokens. Do not budget only the visible output characters.
- Later transport budget/descriptor-cleanup changes at `a6d9220` have Linux test verification; this record does not claim that the earlier live probe ran those later changes.

Pending: controlled provider wrapper matching the upstream Agent API, public validation adapters, immutable source replay, genuine Agent-authored self-modification trajectories, matched initial-policy baselines, full final GPQA/DROP evaluation and final source selection. Infrastructure probes are not a benchmark or proof of Gödel self-improvement.

H-worker execution must also verify nonroot UID, empty effective/bounding capabilities and no-new-privileges after network namespace creation. `unshare -n` alone is insufficient when the editable process retains CAP_SYS_ADMIN. `multivac_rsi.isolated_exec` now implements this boundary, checks the new network namespace against its parent, clears inherited environment and closes nonstandard inherited descriptors before executing source. Privileged bootstrap uses its fixed clean environment; candidate loader variables are applied only after privilege reduction and kernel validation. Start the trusted launcher with Python `-I`, and keep its code and bootstrap directory outside candidate-writable paths.

## H-worker boundary and GPFS evidence

The kernel-only probe `/home/account/godel-private/isolated-exec-probe-1.json` passed at source `69705c4`. A later combined probe at source `c9cf598` retained `/home/account/godel-private/h-worker-rpc-probe-2/receipt.json`: UID/GID 65534, no supplementary groups, all five capability sets zero, no-new-privileges=1, new namespace with only loopback and zero routes. The process completed one `GPFS_RPC_OK` echo through the Host queue, without credential environment variables.

The first GPFS setup failed before Actor execution because the allocated RSI root was not writable by the Host user. Trusted worker setup now creates only a new dedicated `rpc-probe-*` queue with the required shared permissions; it does not relax model/data asset permissions. Kernel and transport tests total 25 passed on Linux.

These probes borrowed an existing Host-owned H worker for static infrastructure assertions. They do not verify an Agent-only data mount, CUDA training under the dropped UID, the Gödel provider wrapper or benchmark execution. The task launcher must stage a separate worker with only its permitted sources/queue/public data before an actual self-modifying Agent run.
