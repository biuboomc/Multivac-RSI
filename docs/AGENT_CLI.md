# Agent CLI (design A)

**Decision (2026-09-17):** the primary execute path is **not**
`work.exec(runner --prompt)`. Instead the **model resides in the harness** and
drives compute through a **unified platform CLI** (`rsiplat …`). The Host only
gates (budget / policy) and maps requests onto backends
(`mock-rjob` / `mock-sandbox` / `local` / later real). The model never sees
`rjob` or `sandboxctl`.

**Connection-oriented leases (2026-09-17):** `request` (+ `wait`) returns a
**machine entry** (host/port/user/protocol/lease id). The model then
**connects** with `rsiplat connect <lease_id>` (or `rsiconnect <lease_id>`) —
SSH-like — while the **Compatibility/Host gate holds SSH (or session) keys**
and proxies the session. **Private keys are never given to the model.**
`release` returns the machine. `lease exec` remains as a thin/legacy helper.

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

rsiplat connect "$ID"                 # interactive shell via gate proxy
# or:
rsiplat connect "$ID" -- echo ok      # one remote command via same proxy
rsiconnect "$ID" -- echo ok           # console_scripts alias

rsiplat lease release "$ID"
```

`lease entry <id>` reprints the machine entry. `lease exec` still works as a
legacy one-shot helper; prefer **connect** for the SSH-like path.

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

| Variable         | Meaning                                      |
|------------------|----------------------------------------------|
| `RSI_AGENT_GATE` | Absolute path to the Unix domain socket      |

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
rsiplat connect <id>                           # interactive (gate proxy)
rsiplat connect <id> -- python -c 'print("hi")'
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

## Mock machine entry

`MockRjobBackend` assigns a loopback **port identity** per unit and returns
`protocol=local`, `host=127.0.0.1`, `user=job`. There is **no** private key
file and **no** listener the agent can SSH to: `rsiplat connect` always goes
through the Host gate, which runs commands (or an interactive shell) in the
unit staging dir (`cwd` maps to `/job`). Keys/tokens stay in adapter/gate
memory only.

## Smoke / tests

```bash
pytest tests/test_agent_cli.py
bash scripts/agent-cli-smoke.sh
```

See also `docs/RSI_CORE.md` (pointer) and `docs/MOCK_PJLAB.md` (mock backends
behind the same CLI).
