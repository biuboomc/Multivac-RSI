# Skill: rsiplat compute (optional)

Use this skill when you need a machine from inside the harness session.
Product path is **free exploration** (model + harness under budget / lease /
hidden HEVAL). Request compute yourself via the unified platform CLI; do
**not** expect Host `ConnectCliExecutor` to do it.
This flow is **optional** — skip it until you actually need a GPU/CPU unit.

## Train path (AgentGate — already exposed)

**Training MiniCPM / GPU work IS this lease flow.** There is no separate
TrainService feature to wait for.

- `rsiplat lease request --role train --gpu 1 …` = AgentGate GPU self-declare
- Then `lease wait` → `connect` (fixed trainer) → `lease release`
- **Do not** write `.rsi/blocker.json` with `train_orchestration_tools_missing`
  when `lease.*` + `--role train` are available — that is a false positive

Pack-1 closing continues with `rsiplat eval submit-attempt --kind weights`
(not Host `answers.json` farming).

## Prerequisites

- `RSI_AGENT_GATE` is set to the Host Unix JSON gate socket (injected when
  the harness session starts). Never invent a socket path.
- Keys / SSH private material stay on the Host. Machine `entry` has only
  host/port/user/protocol/lease_id — never keys.
- `rsiplat` / `python -m rsiplat` must be on PATH (image entry points).
- You are running **inside** the `agent_cpu` / `root_v2` worker
  (`python -m rsiplat.runner.main`), not on the Host driver.

## Flow (when you need a machine)

Call the CLI **step by step in this session** (separate tool/shell calls is
fine). Do **not** depend on a bundled helper script. Do **not** lease only
to print `ok` and release.

```bash
# 1. Request a lease (role from Task Spec; image is a label for the backend)
#    --role train = AgentGate GPU self-declare (pack1 train path)
ID=$(rsiplat lease request --role train --gpu 1 --image "$TRAIN_IMAGE" --timeout 7200)
# ID must be a non-empty string from the CLI — do not invent it

# 2. Wait until READY; JSON includes "entry" (addressing only)
rsiplat lease wait "$ID" --until READY --timeout 3600

# 3a. One-shot command through the gate (your real work, not a probe)
rsiplat connect "$ID" -- <training or eval command>

# 3b. Interactive Session REPL (needs allow_session / worker role)
# rsiplat connect "$ID"

# 4. Release when the machine is no longer needed
rsiplat lease release "$ID"
```

Aliases: `rsiconnect <id> -- <cmd…>` for one-shot connect.

Do not print `DONE` and stop just because a lease connected. Stay on the
task goal (eval / train / iterate as you choose).

## Observability (after a real connect)

**Do not hand-write** `.rsi/last_connect.json` with an empty `lease_id`.
That is not proof of connect.

Successful `rsiplat connect … -- …` writes `.rsi/last_connect.json` with
`initiated_from=model-via-rsiplat-cli` and a **non-empty** `lease_id`.
That is the preferred audit. Host ConnectCli is a different path and must
not be used here.

If you must write the file yourself, copy the real `$ID` from `lease request`
output — never leave `lease_id` empty.

## Rules

- Prefer **connect** over legacy `lease exec`.
- Do not run Host `bash -i`, raw `ssh`, or ask for private keys.
- Do not call `rjob` / `sandboxctl` — the gate maps roles to backends.
- Do not ask the Host / outer scripts to proxy-submit GPU rjobs for you; self-request via this CLI (AgentGate) only.
- HEVAL / JUDGE leases are not available through the agent gate.
- Put/get paths must stay under the run sandbox (workspace / artifacts /
  scratch / unit staging).
- Surface self-mod under `harness/<id>/` remains visible on the next turn of
  the same harness session.
- Empty-`lease_id` `last_connect.json` without gate_audit traffic does **not**
  count as model-initiated connect.
- Do not search Host home / shared FS for HEVAL gold. Eval scores are
  `rsiplat eval last-result` only.
- Do not treat Host `answers.json` / Session `t2-fe-rjob-f6f8011b` /
  `*_close_loop.py` as package-1 closing evidence.
