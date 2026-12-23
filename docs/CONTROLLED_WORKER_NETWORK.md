# Network-Isolated Execution for Controlled Workers

An `rjob` compute configuration can explicitly enable `enforce_network_policy=true`, which also requires `automount_service_account_token=false`. When disabled, the backend advertises only `open` network capability, and any request for `none` is rejected before resource allocation. When enabled, `open` and `none` in role policies are supported; `whitelist` is not supported, and overriding a role's network decision via `process_boundary_policy` is disallowed.

When a role specifies `none`, the trusted launcher first creates a new Linux network namespace before applying the existing file-permission boundary, credential environment scrubbing, capability clearing, and `NoNewPrivs`. The research command and its child processes inherit this namespace; if namespace creation fails, execution is refused rather than falling back to networked execution or handing administrative capabilities to the research process. Scheduler and SSH management connections remain owned by the control plane.

```json
"compute": {
  "backend": "rjob",
  "options": {
    "enforce_network_policy": true,
    "automount_service_account_token": false
  }
}
```

Roles requiring network isolation still declare `none` in the corresponding `roles.<role>.network` field of the Task Spec. Enabling the backend option alone does not alter role policies on the user's behalf; the Agent driver and research workers can use different policies. Image-specific Python interpreters can be configured via `worker_python_by_image`.

Live 0-GPU verification against the same ROLL digest-pinned image confirmed: the new child namespace differs from that of the trusted parent process, a UDP external route check returns `ENETUNREACH`, `capabilities=0`, `NoNewPrivs=1`, a subsequent `unshare` attempt by a child process is denied, and management-credential scrubbing checks pass. `open` commands on the Agent image also function normally. Test results: Windows 82 passed / 1 skipped, Linux 83 passed; live diagnostic compute resources have been transitioned to `Stopped`.

Currently, each controlled invocation creates an independent namespace, and a persistent shared local TCP environment across invocations is not yet provided; accordingly, this does not claim acceptance of GPU/CUDA workloads, all networking libraries, or full untrusted-code isolation. Protected directory assembly and task directory mapping for the fixed AI4AI grader must still be completed before starting a new research snapshot. See `docs/evidence/2026-10-09-controlled-worker-environment.json` for evidence.
