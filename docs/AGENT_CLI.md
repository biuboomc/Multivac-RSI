# Agent CLI (design A)

**Decision (2026-09-17):** the primary execute path is **not**
`work.exec(runner --prompt)`. Instead the **model resides in the harness** and
drives compute through a **unified platform CLI** (`rsiplat …`). The Host only
gates (budget / policy) and maps requests onto backends
(`mock-rjob` / `mock-sandbox` / `local` / later real). The model never sees
`rjob` or `sandboxctl`.

**Connection-oriented leases (2026-09-17):** `request` (+ `wait`) returns a
**machine entry** (host/port/user/protocol/lease id). The model then
**connects** with **one-shot** `rsiplat connect <lease_id> -- <cmd…>` (or
`rsiconnect …`) while the **Host gate** holds SSH/session keys and proxies.
**Private keys are never given to the model.** Interactive Host `bash -i` is
**disabled** (no unit isolation / denylist bypass). `release` returns the
machine. `lease exec` remains as a thin/legacy helper.

```
  harness / model                 Host                         backend
 ┌──────────────────┐  Unix JSON ┌────────────────────┐       ┌──────────────┐
 │ rsiplat lease …  │ ─────────► │ AgentGateServer    │ ────► │ PolicyGateway│
 │ rsiplat connect  │ RSI_AGENT_ │  (run_dir/          │       │ → ComputeBackend
 │ (agent_cli)      │  GATE sock │   agent.gate.sock) │       │   (mock/local/…)
 └──────────────────┘            └────────────────────┘       └──────────────┘
                                      │
                                      │ keys / tokens stay here
                                      ▼
                                 session proxy (no keys in CLI output)
```

## Primary flow

```bash
export RSI_AGENT_GATE=/path/to/run/agent.gate.sock

ID=$(rsiplat lease request --role env --image local:agent --timeout 60)
rsiplat lease wait "$ID" --until READY
# wait JSON includes "entry": {host, port, user, protocol, lease_id} — never keys

rsiplat connect "$ID" -- echo ok      # one-shot via Host gate (required form)
rsiconnect "$ID" -- echo ok           # console_scripts alias
# rsiplat connect "$ID"               # REJECTED — interactive disabled

rsiplat lease release "$ID"
```

`lease entry <id>` reprints the machine entry. `lease exec` still works as a
legacy one-shot helper; prefer **connect -- cmd** for the SSH-like path.


## Kernel execute mode (`RSI_EXECUTE_MODE`)

| Mode | Class | Meaning |
|------|-------|---------|
| `connect-cli` (**primary**) | `ConnectCliExecutor` | lease request → wait → connect → release via the agent gate; writes `.rsi/connect_marker.txt` + `last_connect.json`. No `runner --prompt`. |
| unset / `legacy-prompt` (**legacy**) | `HarnessExecutor` | host-driven `work.exec(python -m rsiplat.runner.main --prompt …)` or in-process stub. |

```bash
export RSI_EXECUTE_MODE=connect-cli   # KernelCycleImprover uses ConnectCliExecutor
# default / RSI_EXECUTE_MODE=legacy-prompt → HarnessExecutor
```

Optional: `RSI_CONNECT_ROLE` (default `env`), `RSI_CONNECT_IMAGE` (default `local:connect-cli`).

## Rejected / legacy paths

* **Rejected:** giving the agent SSH private keys or asking it to run raw `ssh`.
* **Legacy:** `HarnessExecutor` + `python -m rsiplat.runner.main --harness … --prompt …`
  (host-driven runner). Kept for existing kernel tests / agent-runner image —
  **not** the primary agent compute surface.
* **Legacy helper:** `rsiplat lease exec <id> -- <argv…>` (still gate-mediated,
  still no keys).

## Wire-up

```python
from rsiplat.host import Host

host = Host.create(task, backend, run_dir)
sock = host.start_agent_gate()   # → <run_dir>/agent.gate.sock
# os.environ["RSI_AGENT_GATE"] is set; same path is policy-injected into
# future lease env so in-unit processes can find the socket.
```

Env:

| Variable            | Meaning                                      |
|---------------------|----------------------------------------------|
| `RSI_AGENT_GATE`    | Absolute path to the Unix domain socket      |
| `RSI_EXECUTE_MODE`  | `connect-cli` (primary) or `legacy-prompt`   |
| `RSI_CONNECT_ROLE`  | Role for ConnectCliExecutor (default `env`)  |
| `RSI_CONNECT_IMAGE` | Image for ConnectCliExecutor leases          |

No secrets appear in gate responses. Lease policy still comes only from the
Task Spec role table (no silent scheduler downgrade). Machine `entry` fields
are public addressing metadata only (`host` / `port` / `user` / `protocol` /
`lease_id`).

## CLI reference

```bash
pip install -e .[dev]
export RSI_AGENT_GATE=/path/to/run/agent.gate.sock

rsiplat lease request --role env --image local:agent --timeout 60
rsiplat lease wait <id> --until READY          # prints state + entry
rsiplat lease entry <id>                       # entry only
rsiplat connect <id> -- python -c 'print("hi")'   # one-shot only
rsiconnect <id> -- echo hi                     # alias
rsiplat lease exec <id> -- python -c 'print("hi")'   # legacy helper
rsiplat lease put <id> ./local.txt /job/in.txt
rsiplat lease get <id> /job/out.txt --out ./out.txt
rsiplat lease logs <id>
rsiplat lease release <id>
rsiplat describe
```

### Exit codes

| Code | Meaning                          |
|------|----------------------------------|
| 0    | success (connect/exec: remote 0) |
| 1    | generic / remote non-zero / I/O  |
| 2    | `LeaseRejected` (policy/…)       |
| 3    | `BackendError` (infra)           |
| 64   | CLI usage error                  |

Errors are printed to stderr with type + message; `--raw` prints the full
`{ok, result|error}` envelope.

## Security notes (AuthZ + connect + paths)

* **Lease ownership:** every lease records `(requester, role)` at `request`
  time. The agent gate always acts as `Requester.AGENT`. Subsequent ops
  (`wait` / `exec` / `connect` / `put` / `get` / `release` / …) refuse any
  lease whose owner is not AGENT — so a leaked Host **HEVAL/JUDGE** lease id
  cannot be touched via the gate. Host-side `host_compute()` remains ungated.
* **Connect:** **one-shot only** (`connect <id> -- <cmd…>`). Interactive Host
  `bash -i` is disabled (would escape isolation and bypass the session
  denylist). One-shot still goes through `connect_exec` (Session denylist when
  the backend advertises sessions, else `exec`). Roles with
  `allow_session=false` still reject interactive attempts.
* **put/get Host paths:** agent `put` src and `get --out` must resolve under
  the run sandbox (workspace / artifacts / scratch / unit staging). Paths like
  `/etc/hosts` are `LeaseRejected[authz]`.
* **Gate concurrency:** the Unix gate serves each connection on its own thread
  so one-shot calls are not head-of-line blocked.

## Mock machine entry

`MockRjobBackend` assigns a loopback **port identity** per unit and returns
`protocol=local`, `host=127.0.0.1`, `user=job`. There is **no** private key
file and **no** listener the agent can SSH to: `rsiplat connect <id> -- cmd`
always goes through the Host gate (one-shot in the unit). Keys/tokens stay in
adapter/gate memory only.

## Smoke / tests

```bash
pytest tests/test_agent_cli.py tests/test_connect_cli_executor.py
bash scripts/agent-cli-smoke.sh
bash scripts/e2e-connect-harness-smoke.sh                 # local backend
RSI_E2E_BACKEND=mock-rjob bash scripts/e2e-connect-harness-smoke.sh
```

The E2E harness boots Host+gate, bootstraps the workplace (`.rsi/` inventory /
checks / initial_plan / cycles), runs the model-side CLI connect flow with an
observable marker, then one `KernelCycleImprover` step via `ConnectCliExecutor`
so next-plan / cycles remain readable. **Mock/local only** — no real rjob,
sandboxctl, or PJLab keys.

See also `docs/RSI_CORE.md` (pointer) and `docs/MOCK_PJLAB.md` (mock backends
behind the same CLI).
