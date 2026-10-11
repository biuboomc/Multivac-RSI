# Real managed serve: cache failure retained, independent retry

## Current evidence (supersedes the historical waiting states below)

All three GPU diagnostics are terminal and independently confirmed scheduler
Stopped. The first controller deadline completed and released its lease. The
second process exited during startup and released its lease; its root log was
not captured before release, so no exact cause is claimed for that run.

Triton3.6's default FileCacheManager publishes from a nested temporary directory.
An actual zero-GPU worker with Landlock ABI1 reproduced errno18 EXDEV. Moving
the cache root to /tmp alone does not remove that cross-directory operation.
The opt-in `rsiplat.runtime_adapters.triton_atomic:SameDirectoryFileCacheManager`
uses a temporary file in the destination's own parent, retaining atomic replace
without granting filesystem permissions. The vendor TRITON_CACHE_MANAGER
selector enables it; normal platform imports require no Triton dependency.

Run `triton-atomic-proof-20261011-501ce4cd06` verified the original failure, actual
vendor selection, binary get/put and group operations on ABI1/Triton3.6. Its
proof artifact SHA256 is
`1a749e4b98f132e7f34238d3b8cbba65b2df3208a282e8ea7a08f81d44e7e78a`.
Lease released. Corrected tests produced Windows25 passed/1 POSIX skip and
Linux4 passed without warnings (`atomic-cache-tests-20261011-f7551072b5`).
Earlier threaded tests emitted writer failure warnings and are not counted as
clean validation. Implementation15134cb and test correction63fc879 have been
synchronized to all five task branches.

Third GPU run `managed-vllm-process-proof-20261011-f3bf64ab6c` used immutable
runtime15134cb and explicitly selected that adapter. Its preserved
`private_service.log` shows actual weight loading, torch compilation, CUDA graph
capture and HTTP200 /v1/models. It then failed closed during initial process
identity observation (`DriverServiceUnavailable`). No inference was dispatched;
successful startup is not a successful identity/usage/stop-refusal proof.
Service log SHA256:
`f9c0b378e68bf8e1b15340243887b245fb2ef63a85e057d46b74c87429472f16`.
Lease914bd1830a6f released and exact scheduler job
`managed-driver-proof-20261011-121421-9b71f8-1d8fa` independently Stopped.

A separate zero-GPU diagnostic `process-observer-preflight-20261011-3463f291d5`
uses the same Host background launch and actual Compute connect_exec observer
to retain the precise probe stderr. It has no provider calls or research
candidates. It reproduced PermissionError13 resolving /proc/PID/exe and
independently confirmed its worker Stopped. The model startup failure hypothesis
is therefore not the explanation for the third GPU run.

The independent Linux observer now accepts an explicit `identity_profile`.
Default `executable` retains the original requirement and fails closed without
fallback. Opt-in `lifecycle` fingerprints profile, PID, start ticks, boot ID and
command digest, with the existing second start/state check. It does not read or
authenticate the executable pathname. Neither profile authenticates HTTP
listeners or prevents in-place process mutation. Actual managed-worker
replacement/exit passed in zero-GPU run
`process-observer-preflight-20261011-d7f585de08`: identity stable, exited process
refused, replacement identity changed. Lease released, scheduler independently
Stopped. Runtimeab8fbe3 installed imports were compared against frozen source
and passed376 Linux checks in `process-identity-contracts-20261011-fde0fad0c1`.
Windows16 passed/2 Linux skips without cache warnings. New GPU inference/stop
checks use independent run `managed-vllm-process-proof-20261011-6b8ec4d0b2`,
controller1920445, explicit lifecycle profile; terminal result ok=true. Actual
inference settled12 tokens, identity stayed stable, and the request guard refused
the stopped process. Service log was retained before release with SHA256
`e944ca430bdabc972e06cd711dbd65fc0ca54670f6210036c80be753f1b3fcf7`.
Lease released, scheduler job `managed-driver-proof-20261011-122410-690d6f-66526`
independently Stopped (replicarqdsk). This fixed direct driver diagnostic does
not prove fresh SDK startup integration, replacement endpoint authentication,
production receipt bounds or an autonomous research run. Local copies of the
terminal managed-worker/serve/common-contract reports are in docs/evidence.
These limits cannot be hidden behind the identity hash.

## Historical observations

First process-identity deployment diagnostic
`managed-vllm-process-proof-20261011-615b27b6f3` reached an actual Running
Role.DEPLOY worker, staged Qwen and launched vLLM through Host.launch_vllm_serve.
Its API server process478 exited during engine startup. Independent worker
observation verified the PID missing and retained exact root-cause log lines in
`operator_startup_failure.json`.

Root cause: torch/Inductor/Triton attempted its atomic compiled-file submission
under `/workspace/.rsi-home/.triton/cache` and received OSError18 EXDEV. No model
request, identity registration or successful managed inference was produced.
This is a startup failure, not proof the request guard failed.

After collecting evidence, scheduler job
`managed-driver-proof-20261011-114936-c62316-92c36` was stopped. Independent rjob get
confirmed Stopped/replica87pjd STOPPED. The controller1917638 remains alive until
its original bounded health wait expires; its final Host release/report must
still be observed. No user experiment directory, model asset or failed evidence
was removed, and no live Python controller/source was hot-patched.

The separate retry changes only deployment cache environment to worker-local
`/tmp/rsiplat-{triton,inductor,vllm,hf}-cache`. It retains pinned image/model,
context262144, resources1GPU/8CPU/128GiB and the original platform runtimeeb52acc.
No permission boundary, auth path or serving decode setting was relaxed.
The new startup loop distinguishes authoritative process exit from an observer
failure: exit stops the diagnostic; failed observation remains uncertain until
the existing deadline. This avoids waiting ten minutes after a known dead process.

Retry run `managed-vllm-process-proof-20261011-bce1fba3b1`, controller1918240,
lease-d42db2dc3d03. Latest exact-controller observation confirmed it live in
waiting_ready, without success receipt or provider calls. Continue observing
that handle; do not recreate a job solely because an observation times out.

The public process-identity interface and separate Linux observer passed95
Windows checks/1 skip and374 Linux checks, including actual process replacement.
That proof is distinct from this still-incomplete served-model deployment check.
Core implementation and docs were synchronized to all five branches. The real
proof uses a fixed short-output request and does not alter Agent generation
allowance128000 or constitute autonomous research.

The full platform goal remains active. Managed inference/stop/refusal and resource
cleanup still need terminal evidence. Remote API enforced bounds, endpoint
authentication, final common-version five-task acceptance, training scope,
LLM/VLM/Agent library acceptance, hard isolation, all-role budgets, N-layer RSI/
replay/reconnect and external-user acceptance remain open. AAR has completed
native scoring but no eligible Agent final selection; Gödel request6 is shelved.
