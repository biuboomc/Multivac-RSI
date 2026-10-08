# Agent CLI (design A)

**Decision (2026-09-17):** the primary execute path is **not**
`work.exec(runner --prompt)`. Instead the **model resides in the harness** and
drives compute through a **unified platform CLI** (`rsiplat …`). The Host only
gates (budget / policy) and maps requests onto backends
(`mock-rjob` / `mock-sandbox` / `local` / later real). The model never sees
`rjob` or `sandboxctl`.

**Connection-oriented leases (2026-09-17):** `request` (+ `wait`) returns a
**opaque lease ID** and later a Gate connection entry. The model then
**connects** with **one-shot** `rsiplat connect <lease_id> -- <cmd…>` (or
`rsiconnect …`) while the **Host gate** holds SSH/session keys and proxies.
**Private keys are never given to the model.** Interactive `rsiplat connect <id>`
uses a **Session / `open_channel`** REPL inside lease isolation (denylist +
ledger); it is **not** Host `bash -i`. One-shot `connect <id> -- cmd` remains a
shortcut (does not replace interactive). `release` returns the machine.
`lease exec` remains as a thin/legacy helper.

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
# wait JSON includes "entry": {lease_id, protocol: "gate"}

rsiplat connect "$ID"                 # interactive Session REPL (needs allow_session)
rsiplat connect "$ID" -- echo ok      # one-shot shortcut via Host gate
rsiconnect "$ID" -- echo ok           # console_scripts alias

rsiplat lease release "$ID"
```

`lease entry <id>` reprints the machine entry. `lease exec` still works as a
legacy one-shot helper; prefer **connect -- cmd** for the SSH-like path.


## Kernel execute path (Option A: harness session)

`KernelCycleImprover` / `build_executor` **default** to `HarnessExecutor`
(persistent session on `.rsi/` + `harness/<id>/`). When the harness starts,
`RSI_AGENT_GATE` is injected so the **in-session agent** runs
`rsiplat lease|wait|connect|release` itself. Platform skill `rsiplat-compute`
is seeded for stub / opencode.

Unset `RSI_EXECUTE_MODE` → harness. `RSI_EXECUTE_MODE=connect-cli` selects
Host `ConnectCliExecutor` (**scaffold / smoke only**). `legacy-prompt` **raises**
— no silent Host prompt-feed resurrection.

Optional scaffold knobs: `RSI_CONNECT_ROLE` (default `env`),
`RSI_CONNECT_IMAGE` (default `local:connect-cli`).
Harness smoke with `RSI_STUB_COMPUTE_SMOKE=1` makes stub initiate the CLI flow.

## Rejected / non-primary paths

* **Rejected:** giving the agent SSH private keys or asking it to run raw `ssh`.
* **Rejected:** Host process `bash -i` with only `cwd=unit` (escapes isolation /
  bypasses denylist). Interactive connect must use Session / `open_channel`.
* **Scaffold only:** Host `ConnectCliExecutor` (not product main path).
* **Legacy helper:** `rsiplat lease exec <id> -- <argv…>` (still gate-mediated,
  still no keys). Prefer **connect**.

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
| `RSI_EXECUTE_MODE`  | unset/`harness` = product; `connect-cli` = scaffold; legacy raises |
| `RSI_HARNESS`       | Engine id for HarnessExecutor (default `stub`) |
| `RSI_CONNECT_ROLE`  | Role for scaffold ConnectCli / stub smoke (default `env`)  |
| `RSI_CONNECT_IMAGE` | Image for scaffold ConnectCli / stub smoke leases          |

No secrets appear in gate responses. Lease policy still comes only from the
Task Spec role table (no silent scheduler downgrade). The Agent entry contains
only `lease_id` and `protocol=gate`; backend SSH topology stays inside the adapter.

### Lease request protocol

CLI options translate into protocol fields: `--mem` → `mem_gb`, `--disk` →
`disk_gb`, `--timeout` → `timeout_s`, and `--gpu-mem` → `gpu_mem_gb`.
Direct JSON callers must use protocol names. `lease.request` accepts only
`op`, `role`, `image`, `timeout_s`, `gpu`, `gpu_mem_gb`, `cpu`, `mem_gb`,
`disk_gb`, `exclusive`, and `label`. Unknown fields fail before allocation;
the caller cannot set its own requester identity. Omitted resource fields
retain the existing defaults (CPU 2, memory 8 GiB, disk 20 GiB, GPU 0,
timeout 300 seconds).

A successful request returns `result.id` and `result.resources`, containing
the accepted public specification (role, image, GPU count and memory constraint,
CPU, memory, disk, exclusivity, and timeout). This is the requested specification,
not measured hardware usage or a scheduler placement receipt. Policy mounts,
environment values, backend handles, SSH addresses, and credentials are excluded.
The CLI still prints the bare lease ID by default; `--json` shows the result
and `--raw` shows the complete response envelope.

## CLI reference

```bash
pip install -e .[dev]
export RSI_AGENT_GATE=/path/to/run/agent.gate.sock

rsiplat lease request --role env --image local:agent --timeout 60
rsiplat lease wait <id> --until READY          # prints state + entry
rsiplat lease entry <id>                       # entry only
rsiplat connect <id>                           # interactive Session (allow_session)
rsiplat connect <id> -- python -c 'print("hi")'   # one-shot shortcut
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
* **Connect interactive:** `connect <id>` opens a Session via
  `backend.open_channel` (unit/session boundary; mock confined to unit dir;
  real adapters hold SSH keys). Each line runs through `Session.run` (command
  denylist + ledger). **Never** Host `bash -i`. Requires `allow_session`
  (e.g. WORKER).
* **Connect one-shot:** `connect <id> -- <cmd…>` is a shortcut through
  `connect_exec` (Session denylist when the backend advertises sessions, else
  `exec`). Does **not** replace interactive; does not require `allow_session`.
* **put/get Host paths:** agent `put` src and `get --out` must resolve under
  the run sandbox (workspace / artifacts / scratch / unit staging). Paths like
  `/etc/hosts` are `LeaseRejected[authz]`.
* **Gate concurrency:** the Unix gate serves each connection on its own thread
  so one-shot calls are not head-of-line blocked.

## Real SSH interactive (adapter-held key)

On the control-host control plane (this agent box cannot resolve `cluster.example`),
wire `backend.open_channel` → `SshSessionChannel` (`rsiplat.compute.ssh_channel`)
with the private key kept only on the Host. Gate path is unchanged:

`rsiplat connect <id>` → Session (denylist) → `SshSessionChannel.run` → `ssh -i <host-key> user@host -- argv`.

Hold worker (DO NOT delete until PM/Dean say):

* META=`rsi-connect-hold-20260917-153609-70634649`
* REPL=`rsi-connect-hold-20260917-153609-70634649-vtjd7`
* SSH=`rsi-connect-hold-20260917-153609-70634649-vtjd7.account+root.ailab-project.pod@cluster.example`
* Specs: project_gpu, gpu=0, zero mounts, ROLL_0722

Mock/local interactive remains unit-confined (`LocalProcessBackend` /
`MockRjobBackend` `open_channel`); no Host `bash -i`.

## Mock machine entry

`MockRjobBackend` assigns a loopback **port identity** per unit and returns
`protocol=local`, `host=127.0.0.1`, `user=job`. There is **no** private key
file and **no** listener the agent can SSH to: `rsiplat connect <id> -- cmd`
always goes through the Host gate (one-shot in the unit). Keys/tokens stay in
adapter/gate memory only.

## Smoke / tests

```bash
pytest tests/test_agent_cli.py tests/test_connect_cli_executor.py \
       tests/test_harness_gate_skills.py tests/test_harness_consciousness.py
bash scripts/agent-cli-smoke.sh
bash scripts/e2e-harness-gate-smoke.sh                    # Option A product path
RSI_E2E_BACKEND=mock-rjob bash scripts/e2e-harness-gate-smoke.sh
bash scripts/e2e-connect-harness-smoke.sh                 # ConnectCli scaffold
```

**Product E2E** (`e2e-harness-gate-smoke`): Host+gate + workplace; default
`KernelCycleImprover` → `HarnessExecutor(stub)`; stub (with
`RSI_STUB_COMPUTE_SMOKE=1` + seeded `rsiplat-compute` skill) itself runs
lease→wait→connect→release and writes `.rsi/last_connect.json` with
`execute_mode=harness` / `initiated_from=stub-harness`. **Mock/local only** —
no real rjob, sandboxctl, or PJLab keys.

**Scaffold E2E** (`e2e-connect-harness-smoke`): still exercises Host
`ConnectCliExecutor` explicitly.

See also `docs/RSI_CORE.md` (pointer) and `docs/MOCK_PJLAB.md` (mock backends
behind the same CLI).

## Free exploration (product default)

Product path: harness session free exploration under budget / lease / hidden
HEVAL. Skills `rsiplat-compute` / `rsiplat-eval` (optional observe/iterate)
are the agent surface. Host does **not** stage InnerLoop turns.

Deprecated / non-product (do not teach as main path): `--own-loop`,
`KeepGoalImprover`, `legacy_improve.TemplatePlanImprover`, Host
`InnerLoop` + `KernelCycleImprover`. See `docs/RSI_CORE.md` and
`docs/MIGRATION_NEUTRAL_DEFAULTS.md`.


Opening brief hard step: on harness start the runner injects
``.rsi/opening_brief.md`` as the first user message (names
``.rsi/inventory.json`` and skills paths). See
``docs/MIGRATION_NEUTRAL_DEFAULTS.md``.

