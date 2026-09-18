# Codex sandbox ↔ AgentGate (UDS)

## Problem

Codex `--sandbox workspace-write` installs a seccomp filter that **denies
`connect(2)`** when `sandbox_workspace_write.network_access` is false (default).
Creating an `AF_UNIX` socket is allowed, but connecting to Host
`agent.gate.sock` returns **EPERM** — even when the socket path is under the
writable workspace (`.rsi/agent.gate.sock`).

Putting the sock on a different path does **not** fix this; the block is
syscall policy, not path visibility.

## Minimal relax (preferred)

Stay on `workspace-write` and enable:

```toml
[sandbox_workspace_write]
network_access = true
```

Or CLI: `-c sandbox_workspace_write.network_access=true`.

This is **not** `danger-full-access`. Filesystem writes outside the workspace
remain restricted; only the connect/network seccomp path is relaxed so the
model-side `rsiplat` CLI can reach the Host gate.

Env knobs used by `CodexHarness` / Option A smoke:

| Env | Default | Meaning |
|-----|---------|---------|
| `RSI_CODEX_SANDBOX` | `workspace-write` | Codex `--sandbox` mode |
| `RSI_CODEX_NETWORK_ACCESS` | `1` | Write/override `network_access=true` |

Set `RSI_CODEX_SANDBOX=danger-full-access` only if the network_access path
fails on a given Codex build.

## Also wired

- `shell_environment_policy.inherit = all` so `RSI_AGENT_GATE` /
  `RSI_WORKDIR` survive into sandboxed shell tool calls (helps
  `.rsi/last_connect.json` harvest).
- Smoke no longer plants `do_connect.sh`; prompts ask for stepwise
  `rsiplat lease request|wait|connect|release`.

## Reproduce (control-host)

```bash
RSI_TURN_TIMEOUT_OVERRIDE=420 HARNESS=codex STEPS=1 \
  RSI_CODEX_SANDBOX=workspace-write RSI_CODEX_NETWORK_ACCESS=1 \
  bash scripts/e2e-option-a-nonstub-smoke.sh
```

Keys: `~/newapi-harness.env` only. No real rjob. ConnectCli is not the product path.

## Real rjob harness path

Same sandbox knobs apply when Host uses `RjobRlaunchBackend` on control-host:

```bash
RSI_TURN_TIMEOUT_OVERRIDE=1200 HARNESS=codex STEPS=1 \
  RSI_CODEX_SANDBOX=workspace-write RSI_CODEX_NETWORK_ACCESS=1 \
  bash scripts/e2e-real-rjob-harness-smoke.sh
```

Evidence: `artifacts/real-rjob-harness-smoke/`. This is **not** the Host CLI
smoke (`real-rjob-gate-smoke`). Keys stay on the control plane.

