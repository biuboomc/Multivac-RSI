# Skill: rsiplat compute (lease → wait → connect → release)

Use this skill when you need a machine from inside the harness session.
You are the main agent (model + harness). Request compute yourself via the
unified platform CLI; do **not** expect Host `ConnectCliExecutor` to do it.

## Prerequisites

- `RSI_AGENT_GATE` is set to the Host Unix JSON gate socket (injected when
  the harness session starts). Never invent a socket path.
- Keys / SSH private material stay on the Host. Machine `entry` has only
  host/port/user/protocol/lease_id — never keys.

## Flow

```bash
# 1. Request a lease (role from Task Spec; image is a label for the backend)
ID=$(rsiplat lease request --role env --image local:agent --timeout 60)

# 2. Wait until READY; JSON includes "entry" (addressing only)
rsiplat lease wait "$ID" --until READY

# 3a. One-shot command through the gate (preferred for scripted work)
rsiplat connect "$ID" -- python -c 'print("ok")'

# 3b. Interactive Session REPL (needs allow_session / worker role)
# rsiplat connect "$ID"

# 4. Always release
rsiplat lease release "$ID"
```

Aliases: `rsiconnect <id> -- <cmd…>` for one-shot connect.

## Rules

- Prefer **connect** over legacy `lease exec`.
- Do not run Host `bash -i`, raw `ssh`, or ask for private keys.
- Do not call `rjob` / `sandboxctl` — the gate maps roles to backends.
- HEVAL / JUDGE leases are not available through the agent gate.
- Put/get paths must stay under the run sandbox (workspace / artifacts /
  scratch / unit staging).

## Observability

After connect, record agent-visible notes under `.rsi/` if useful
(`last_connect.json`-style). Surface self-mod under `harness/<id>/` remains
visible on the next turn of the same harness session.
