# Agent CLI (design A)

**Decision (2026-09-17):** the primary execute path is **not**
`work.exec(runner --prompt)`. Instead the **model resides in the harness** and
drives compute through a **unified platform CLI** (`rsiplat lease …`). The Host
only gates (budget / policy) and maps requests onto backends
(`mock-rjob` / `mock-sandbox` / `local` / later real). The model never sees
`rjob` or `sandboxctl`.

```
  harness / model                 Host                         backend
 ┌──────────────────┐  Unix JSON ┌────────────────────┐       ┌──────────────┐
 │ rsiplat lease …  │ ─────────► │ AgentGateServer    │ ────► │ PolicyGateway│
 │ (agent_cli)      │ RSI_AGENT_ │  (run_dir/          │       │ → ComputeBackend
 │                  │  GATE sock │   agent.gate.sock) │       │   (mock/local/…)
 └──────────────────┘            └────────────────────┘       └──────────────┘
```

## Legacy path (kept)

`HarnessExecutor` + `python -m rsiplat.runner.main --harness … --prompt …` remains
in the tree as a **legacy / host-driven** execute path used by existing kernel
tests and the agent-runner image. Do **not** treat it as the primary agent
compute surface. Prefer design A (`rsiplat lease …`) for new work.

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
Task Spec role table (no silent scheduler downgrade).

## CLI reference

Install editable, then either console script or module:

```bash
pip install -e .[dev]
export RSI_AGENT_GATE=/path/to/run/agent.gate.sock

rsiplat lease request --role env --image local:agent --timeout 60
# or: python -m rsiplat.agent_cli lease request ...
# or: python -m rsiplat lease request ...

rsiplat lease wait <id> --until READY
rsiplat lease state <id>
rsiplat lease exec <id> -- python -c 'print("hi")'
rsiplat lease put <id> ./local.txt /job/in.txt
rsiplat lease get <id> /job/out.txt --out ./out.txt
rsiplat lease logs <id>
rsiplat lease release <id>
rsiplat describe          # CompatibilityView JSON if Host registered one
```

### Exit codes

| Code | Meaning                          |
|------|----------------------------------|
| 0    | success (exec: remote exit 0)    |
| 1    | generic / remote non-zero / I/O  |
| 2    | `LeaseRejected` (policy/…)       |
| 3    | `BackendError` (infra)           |
| 64   | CLI usage error                  |

Errors are printed to stderr with type + message; `--raw` prints the full
`{ok, result|error}` envelope.

## Smoke / tests

```bash
pytest tests/test_agent_cli.py
bash scripts/agent-cli-smoke.sh
```

See also `docs/RSI_CORE.md` (pointer) and `docs/MOCK_PJLAB.md` (mock backends
behind the same CLI).
