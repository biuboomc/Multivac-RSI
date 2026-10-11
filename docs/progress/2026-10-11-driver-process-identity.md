# Configurable driver process-instance identity

Implementation `eb52acc6020f7fdbc7aa39fd910d2ccca7ab127a` extends the existing
Host-owned deployment binding with an optional identity observer. Configured
`driver_transport.service_identity="process"` requires that observer and refuses
a lease-only binding. Missing/malformed identity, observer failure, exit or a
different instance refuses before model admission. An observation refusal does
not mark the deployment lease terminal or create a replacement.

Trusted deployment setup passes `identity_observer` to register_driver_service.
The callable returns an opaque SHA256 identity; Kernel does not parse PID/OS/
cluster-specific fields. The initial value is frozen with the lease/handle,
endpoint/model and checked within the per-request lifecycle lock. User physical
environments can implement their own observer through the same interface.

The separate vLLM example package includes LinuxProcessIdentityObserver. It uses
Host Compute connect_exec on the sealed deployment to read its private PID file.
Its worker probe combines PID, /proc start ticks, kernel boot ID, command digest
and executable path, checking for exit/zombie and changed start ticks during
observation. Only the resulting identity digest leaves the worker; raw command,
environment and credentials are not emitted. PID paths must be canonical.

This is not HTTP endpoint authentication, an attestation of arbitrary plugin
truth, or prevention of external replacement after observation. In-place model/
code mutation in one process and hard filesystem/network isolation remain separate
requirements. The PID file must be in trusted deployment storage.

## Verified contracts and actual Linux processes

Windows selected tests:95 passed,1 Linux-only skip. The first path-validation
selection exposed that PurePosixPath preserves a double-leading slash; the
observer now explicitly rejects it. The negative test was retained.

Linux installed run `process-identity-contracts-20261011-9f730304c0` passed374
checks, including a real subprocess that exits and a replacement subprocess
whose identity differs. Contract tests also cover required observer refusal,
invalid fingerprints and replaced instances without changing lease terminal state.
No external model calls/GPU leases were used by that contract run. Installed
imports were byte-compared to committed LF source; recovery subprocess fixtures
may use identical committed source.

Runtime `platform-eb52acc-archive1-installed`, wheel SHA256
`bc379bdefcf5c62704a2caae2d14300cf2f64ef074068ea60b6790713792fba2`.

## Real managed serve proof in progress

Independent run `managed-vllm-process-proof-20261011-615b27b6f3`, controller1917638,
uses Host Compute Role.DEPLOY, existing pinned image/Qwen initial assets and the
normal Host.launch_vllm_serve interface. Resources1GPU/8CPU/128GiB, lease
lease-880021114e77, scheduler job managed-driver-proof-20261011-114936-c62316-92c36.
Latest independent observation confirmed the exact controller live and scheduler
Running, replica87pjd RUNNING on H200 node0098, phase staging_model. No success
receipt/inference/process-stop proof has been produced yet. Do not restart based
on an observer timeout. Its source/runtime remain frozen; subsequent docs do not
hot-patch it.

The fixed planned check is: health-gated serve, observe/register instance,
one local short-output request with exact token settlement, verify stable identity,
stop that service process, observe guard refusal, then release the deployment.
This is infrastructure verification, not a research round or Agent model
substitution. The fixed max_tokens1 probe does not change the Agent's128000
generation allowance. No paid external API is called. Preserve independent
failure evidence and verify scheduler cleanup when terminal.

Remote API enforced bounds, endpoint/process authentication and fresh final-
common-runtime five-task acceptance remain open. The full work goal also retains
training adaptation scope, LLM/VLM/Agent library acceptance, hard isolation,
all-role budgets, recursive RSI/replay/reconnect and external-user acceptance.
AAR's original evaluation is terminal/audited but has no eligible Agent final
selection; Gödel request6 remains shelved.
