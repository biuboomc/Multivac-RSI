# Usage Guide

This page covers **day-to-day operation**: installing, running self-checks, launching a run, inspecting it, reading scores, and reclaiming disk space.
External users running on their own compute and custom tasks should start with the [User Manual](USER_MANUAL.md): that guide is organized by workflow and uses the zero-install `python3 -m multivac_rsi.…` invocation form, whereas this page uses installed console scripts such as `multivac-rsi-run`. Both invoke the exact same entry points; Appendix A of the manual provides the full cross-reference table.
Keep two things in mind before proceeding:

1. **There are two CLIs for two distinct audiences.** `multivac-rsi` is **Agent-side** — it communicates exclusively with the Host's `Agent Gate` (`RSI_AGENT_GATE`) and never talks directly to the cluster scheduler. `python -m multivac_rsi.runs` and `scripts/launch_example.py` are **operator-side**. Mixing up the two is the single most common operational mistake.
2. **Read the Release Notes and Known Issues first.** This page explains how to operate `Multivac-RSI`, not which scientific or systems claims have been proven. Unproven areas are disclosed in [Release Notes](RELEASE_NOTES.md) (9 disclosures), and known defects you may encounter are cataloged in [Known Issues](KNOWN_ISSUES.md) (12 items).

## 1. Installation and Self-Check

```bash
pip install -e .[dev]
python3 -m multivac_rsi.snapshot_metadata     # generates src/multivac_rsi.egg-info; required
python -m pytest
```

`src/multivac_rsi.egg-info` is **gitignored**, so neither a fresh checkout nor a `git archive` snapshot contains it. Without it, the test suite aborts during collection and looks as if the codebase is broken — this is item 3 in [Known Issues](KNOWN_ISSUES.md). Do **not** try to work around it with `pip install -e .`; run `snapshot_metadata` as shown above.

## 2. Site Configuration

Site-specific values (cluster names, gateways, storage roots, container registries, credential file paths) **never enter the repository**.
They live in a machine-local profile at `$XDG_CONFIG_HOME/multivac-rsi/site.json` (defaulting to `~/.config/multivac-rsi/site.json`; mode `0600` is recommended).
Run configurations contain `{site:NAME}` placeholders that are bound only at launch time.
A template is provided at `examples/sites/example.json`.

If you run preflight without a site profile, the rejection output names every missing site field:

```bash
multivac-rsi-run examples/run_configs/<name>.json --check
```

`--check` validates only the configuration and task package without importing plugins; `--check-plugins` additionally imports the selected task and service factories and validates their arguments without constructing live services.
**Passing `--check-only` does not guarantee that a run will actually start** — this is item 9 in [Known Issues](KNOWN_ISSUES.md), so even configuration-only commits must be verified with a real launch.

## 3. Launching a Run

There are two launch paths for different purposes:

```bash
# Standard operator workflow: launch from an example config, creating a read-only snapshot and recording launch inputs
python3 scripts/launch_example.py <example-name> <run-id>

# Launch directly from a config file (no snapshot, no recorded launch.json)
multivac-rsi-run <config-path>
```

What `launch_example.py` does under the hood is worth knowing: it uses `git archive HEAD` to export the current commit into a **read-only snapshot** (`chmod -R a-w`), binds the site profile into the configuration, writes the bound result to `launch.json`, and starts the controller from that immutable snapshot. That is why a `platform-snapshot-<short-sha>` directory appears alongside the run directory. Common flags:

| Flag | Purpose |
|---|---|
| `--site` | Use an alternate site profile instead of this machine's default profile |
| `--check-only` | Write `launch.json` and run `--check-plugins` without starting the controller |
| `--patch` | Merge `examples/config_fragments/<name>.json`; repeatable and applied in the order given |
| `--parent-run` | Record which completed prior-generation run this run continues |
| `--from-node` | Start from a specific recorded node of an earlier run: `source-run-id[:node]` |

`multivac-rsi-run` flags: `--check`, `--check-plugins`, `--resume <manifest>` (resume from a native checkpoint by reconstructing a worker), and `--overlay <file>` (JSON Merge Patch; repeatable, composed in order into a flat overlay).

## 4. Inspecting Runs

### Runs Console (Shared Terminal and Web Views)

```bash
python -m multivac_rsi.runs                 # terminal console (curses)
python -m multivac_rsi.runs --list          # print the table once and exit
python -m multivac_rsi.runs --web           # web interface over the exact same facts
```

The web view provides four screens: `runs` (run list and per-run detail view), `tasks` (per-task summary), `compare` (checked runs plotted on a shared axis), and `storage` (volume headroom, store object counts, garbage-collection plans, and retrieval). Inside the detail view, **"the journal itself"** expands raw lines from `monitor_trajectory.jsonl` — displaying every field of each line numbered by its position in the file, filterable by event type and scrollable from either end of the file; in the terminal console, press `J` on the run-inspection screen for the same view.

Terminal keybindings match the footer displayed at the bottom of each screen. On the list screen:

```
enter inspect · d reclaim · p pin · P retain · g collect · G retrieve · s sort · t group
  · / filter · z sizes · n new · x stop · y rerun · c check · C compare · T tasks
  · w web · ? connect help · r reload · q quit
```

When inspecting a single run (after pressing `Enter`):

```
v what happened · J raw journal · b what was spent · l loop position · m what was measured
  · d reclaim · p pin · P retain a node · r reload · q back
```

Use `j`/`k` or the arrow keys to move and `/` to filter by run ID, task, or model. **`n` launches a new run** — it does *not* jump to the next filter match (earlier versions of this document misstated this, and pressing `n` opens the launch dialog). Filtering narrows the table directly; there is no "next match" key.

**Write operations are gated behind two separate opt-in flags, both disabled by default**:

| Flag | What it enables |
|---|---|
| `--web-allow-release` | Allows the web UI to reclaim storage, enforcing the exact same guards and typed confirmation phrase as the terminal console; read-only when omitted |
| `--web-allow-launch` | Allows the web UI to launch, stop, and rerun jobs. Because launching spends cluster compute, it is **a separate permission** from storage reclamation |
| `--web-behind-proxy` | Omits the URL capability token when running behind an authenticating reverse proxy; binds exclusively to loopback |
| `--web-port` | Loopback port (default `8765`); use the same port in SSH `LocalForward` |

Other useful flags: `--group {none,task,driver,agent}` groups runs by task, driver model, or harness; `--sizes` measures total disk usage and reclaimable bytes per run (**this walks every file under the runs root and takes several minutes**); `--quiet-s` blocks reclamation of any run whose evidence files were touched within the specified window.

### Monitor Console

```bash
multivac-rsi-monitor --runs-root <runs-root> --port <port>
```

**Read-only.** Displays run overviews, recent actions, evaluation curves and receipts, improvement step charts, and budget/lease telemetry. Binds strictly to loopback; access remote hosts over an SSH tunnel. See [Monitor Console](MONITOR_CONSOLE.md) for details.

### Reading a Run Directory Directly

Key files inside a run directory:

| Path | Contents |
|---|---|
| `monitor_trajectory.jsonl` | Event stream. On `event=="submit"`, `aggregate` is **that submission's score** (a bare float, not a dictionary); on `event=="method"`, `declared` records the Agent's self-reported rationale |
| `ledger.jsonl` | Accounting ledger for resource billing and audit entries |
| `compute_device.jsonl` | Compute lease and device lifecycle events |
| `control/run_config.json` | Concrete configuration actually executed by this run (post-site-binding) |
| `control/monitor_result.json` | Terminal run outcome: `ok` / `stop` |
| `control/layer/` | Layer records for hierarchical runs: `activations.jsonl`, `versions/versions.jsonl`, `laps.jsonl`, `history.json` |
| `agent_process/report.json` | Agent session report: `stop` / `agent_stop` / `returncode` |

## 5. Reading Scores

**Three concepts must be kept strictly separate**, or one number will be misread as another:

1. **The gate score** is the score on the split visible to the improvement loop and is submitted repeatedly.
   It lives in `monitor_trajectory.jsonl` under `aggregate` on `event=="submit"` records.
2. **The held-out score** is the score on the sealed split and is produced at most once per run.
   It lives under `metrics` in `final_evaluation/selected/receipt.json` — **except for `ai4ai`, where it lives under `formal_evaluation/selected/`** (searching only for `final_evaluation` will miss it and make the run appear unscored).
   Alongside it in the same directory, `baseline-solver/receipt.json` (or `artifact_provenance.baseline`) is **the baseline re-evaluated within the exact same run**, making it directly comparable to the held-out score.
3. **A higher gate score does not imply a higher held-out score.** In the `epfl6` paired control experiment, the arm that scored higher on the gate scored lower on the held-out split, reversing the ranking completely. Never report an improvement on the gate split as an improvement on the underlying task.

**For layered runs, check both levels**: the top-level `control/monitor_result.json` reports the outcome of the **parent layer session**, whereas the actual base research run lives under `children/l001-*/run/` with its own `control/monitor_result.json`. It is entirely possible — and has occurred in practice — for the parent layer to end with `ok: false` while the child run finishes with `ok: true`.

**Always report scores alongside their measurement scale.** Empirically measured benchmarks: on `epfl6`, the held-out inter-seed spread is **0.0775** (so with 3 seeds per arm, the standard error of a two-arm difference is roughly `0.065`, making smaller effects unresolvable); on `ai4ai`, the held-out split has 413 examples, giving a single-run accuracy standard error of roughly **0.024**.

## 6. Reclaiming Storage

Press `d` in the runs console, or start the web console with `--web-allow-release`. Both paths enforce the exact same safety guards and require typing the same confirmation phrase. Any run whose evidence was modified within `--quiet-s` is protected from reclamation.
Pass `--sizes` first to inspect how much space reclamation would free (slow, as it walks the entire directory tree).
For storage quotas and retention policies, see [Storage Caps and Reclamation](STORAGE.md).

## 7. Common Pitfalls

| Symptom | Actual Cause |
|---|---|
| Test suite aborts during collection as if code is broken | Fresh checkout or snapshot lacks `src/multivac_rsi.egg-info` (Known Issue 3). Run `python3 -m multivac_rsi.snapshot_metadata` |
| `--check-only` succeeds, yet the run fails immediately on launch | Preflight does not import execution engines, letting configurations through that the engine rejects on startup (Known Issue 9) |
| Run terminates with `transport_lost` | The session was actively writing heartbeats when the transport connection was severed remotely. **Root cause remains unknown**, though configured timeouts and channel idle limits have been ruled out (Known Issue 12). Distinct from `missing_session_report` (where the session never spoke at all) |
| Run terminates with `missing_session_report` | The session wrote no report whatsoever — not even a single heartbeat |
| An entire loop lap is skipped without logging a single line | That loop declared only `nobody` and the Agent, with no scheduled work (Known Issue 10) |
| A list field in the trajectory contains exactly 8 items | The logger truncates list fields to 8 elements and now writes `truncated_fields` on the same record with the true length; records written **before 2026-11-11** lack `truncated_fields`, so 8-element lists in older logs remain ambiguous (Known Issue 6) |
| Failure records contain no exception message | Intentional redaction by design (Known Issue 11) |
| Commit rejected by the push hook | One or more pushed commits contain site-specific values. Run `python3 -I scripts/site_leak_check.py` locally first |

## 8. Agent-Side Commands for Layered Runs

An upper-layer Agent inspects itself and the child layer beneath it via `multivac-rsi layer`:

```
describe    Show this Agent's layer index and permitted operations
status      Inspect the child run, its active unit, and this Agent's open activation
history     View per-round base-task scores, this layer's activations, and child harness versions
trajectory  Read Monitor events for a specified layer
trace       Read Agent harness events (reasoning, tool calls, results) for a specified layer
files/read  List directories or read files inside the child Agent's workspace
commit      Apply the modified child harness and close the current activation
pass        Close the current activation without making changes
revert      Roll the child layer back to an earlier harness version and close the current activation
ssh         Open an SSH session into a unit belonging to the child layer
```

If an activation exhausts its turn budget without reaching a decision, the platform records `no_decision` (**not** `pass` — `pass` is an explicit abstention after inspection, and the two must not be conflated).

## 9. Other Commands

| Command | Purpose |
|---|---|
| `multivac-rsi lease {request,wait,state,exec,put,get,logs,entry,release}` | Compute lease lifecycle operations (Agent-side CLI mirroring `ComputeClient`) |
| `multivac-rsi eval {task-view,submit-reference,submit-attempt,last-result,attempt-status,wait,cancel,status,request-final}` | Host-mediated evaluation commands with zero access to gold answers |
| `multivac-rsi action {list,submit,execute,status,wait}` | Pre-configured task actions selected prior to launch |
| `multivac-rsi {describe,connect,ssh}` | Capability view, gate-mediated attachment, and direct SSH using dedicated keys |
| `multivac-rsi-images {lock,report,resolve,prepare}` | Offline preparation and locking of configured framework container images |

For deeper architectural details on launch entry points and plugin contracts, see [Configured Run Entry and Plugin Interfaces](CONFIGURED_RUN_ENTRY.md); for cluster setup, see the [Deployment Guide](DEPLOYMENT_GUIDE.md).
