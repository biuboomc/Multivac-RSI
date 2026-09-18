# Mock PJLab backends

Practice rjob + OpenSandbox **usage and safety** against local mocks before
wiring the real PJLab control plane. These adapters implement the full
`ComputeBackend` lifecycle on disk. They never call `rjob` or `sandboxctl`.

| Registry id     | Class                   | Real stub (lifecycle=False)   |
|-----------------|-------------------------|-------------------------------|
| `mock-rjob`     | `MockRjobBackend`       | `rjob` → `RjobRlaunchBackend` |
| `mock-sandbox`  | `MockOpenSandboxBackend`| `harbor` → `HarborSandboxBackend` |

## How the Host uses them

```python
from rsiplat.compute.backends import get_backend
from rsiplat.host import Host

backend = get_backend("mock-rjob", root="/tmp/rsi-mock-rjob")
# or: get_backend("mock-sandbox", root="/tmp/rsi-mock-sbx")
host = Host.create(task, backend, run_dir)
```

Plan compilation selects them when allowlisted among available backends:

```python
from rsiplat.plan_compile import LogicalCycleIntent, compile_cycle_plan

plan = compile_cycle_plan(
    LogicalCycleIntent(preferred_medium="mock-rjob"),
    [backend],
)
```

The real `rjob` / `harbor` stubs still refuse `supports("lifecycle")`, so
`preferred_medium="rjob"` raises `MediumUnsupportedError` unless a real
adapter (or these mocks) is supplied. No silent downgrade to local.

## Mock vs real

| Concern              | Mock                                      | Real (future)                          |
|----------------------|-------------------------------------------|----------------------------------------|
| Control plane        | In-process + local staging                | `rjob` / `sandboxctl` on control-host         |
| Isolation            | Per-lease dir under adapter `root`        | Cluster staging / provider FS          |
| GPU metrics          | `gpu_s` / `gpu_idle_s` always `None`      | Only when metrics/billing exist        |
| Sessions (rjob)      | One `run()` = one local command           | Adapter-held SSH; keys never to agent  |
| Sessions (sandbox)   | Refused (`sessions=false`)                | Provider channel only if declared      |
| destroy (sandbox)    | Soft stop (retain); `hard_delete` purges  | `sandbox stop` vs explicit `delete`    |

## Safety rules

1. **Never mount a real agent workspace.** Policy mounts whose host `src`
   falls outside the adapter staging `root` are refused.
2. **Unit paths stay under `/job`.** Absolute paths outside that tree, or
   `..` escapes, raise `BackendError`.
3. **Honest capabilities.** Network for mock-rjob is `WHITELIST|OPEN` (no
   `NONE`). Sandbox mounts and sessions are false until a provider proves them.
4. **Usage honesty.** Unmeasured GPU fields are `None`, never `0`.
5. **No secrets in logs.** SSH keys, SAT tokens, and registry passwords must
   not appear in log lines, manifests, or `ArtifactRef` metadata (mocks never
   create them).

See also `docs/PJLAB_ADAPTER_DESIGN.md` and `scripts/mock-pjlab-smoke.sh`.


## Connection-oriented leases

`MockRjobBackend` advertises `sessions=true` and returns a **local** machine
entry (`host=127.0.0.1`, allocated port identity, `user=job`, `protocol=local`)
on wait/entry. Connect is always gate-mediated into the unit staging directory;
**no SSH private keys** are created or returned. `MockOpenSandboxBackend` keeps
`sessions=false` (exec-only / optional pseudo-connect via exec).

## Agent CLI (design A)

The same mocks are reachable through the unified agent CLI once
`Host.start_agent_gate()` is running — the model never calls `rjob` /
`sandboxctl`. See `docs/AGENT_CLI.md` and `scripts/agent-cli-smoke.sh`.


## Real rjob (authorized separately)

Registry id `rjob` → `RjobRlaunchBackend` (`compute/backends/rjob_rlaunch.py`).
Same AgentGate / `rsiplat lease|connect` surface as mock-rjob. Differences:

| | mock-rjob | rjob (real) |
|---|---|---|
| Control plane | in-process | `rjob` CLI on control-host |
| Entry protocol | `local` | `ssh` (adapter-held key) |
| Mounts | isolated staging under adapter root | **refused** in red-line build |
| GPU metrics | always `None` | always `None` until sampled |
| Caps name | `mock-rjob` | `rjob-rlaunch` |
| destroy | local teardown; log says `[rjob stop]` (no CLI) | `rjob stop <job>` by default; `rjob delete` only if `delete_job_on_destroy` |

Do **not** treat stub `rjob-stub` as runnable. See `docs/TEST_SAFETY.md` and
`docs/ADAPTER_CONTRACT.md`.
