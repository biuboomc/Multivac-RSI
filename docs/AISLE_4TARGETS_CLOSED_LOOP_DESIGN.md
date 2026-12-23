# AISLE color_4targets Closed-Loop Edition: Acceptance Case for M6 "External Harness Decomposition" (Design Document)

Date: 2026-11-19. Status: **Design only; no plugin code written yet**; P0 probes executed (0 GPUs; see §4.5 for results). Branch `v02/aisle-closed-loop`, based on `main` at `49f26d6c`. **Revision 2**: Addresses two review rounds from the coordinator session (nine items in Round 1, eight items in Round 2; item-by-item mapping in §10); D1–D7 finalized by the user via the coordinator session (§8). **Revision 3**: Adds P0 probe results (§4.5) and resulting changes (item-by-item in §10). **Revision 4**: Coordinator session decided not to implement D4 (2) in this round, marked as deferred (§6, §8); implementation begins. **Revision 5**: Determines how files are staged into read-only containers based on P0c live measurements (§4.6). **Revision 6**: Session trajectories retrieved before stopping the container, sealed ledger read back and verified by `sha256`, bridge directory bounded, and worker module injected into the container via `stdin`, all established by P0d live measurements (§4.7); sessions run as non-root from here on. **Revision 7**: Fixed bridge directory accounting silently stopping the bridge under normal traffic, made bridge limits opt-in per run, bounded the relay's own process share, and defined extraction rules for retrieved tar archives, established by P0e live measurements (§4.8). **Revision 8**: Relay read timeout is not a deadline (a single byte resets it), made relay limits opt-in per run as well, and return 503 for over-limit connections; see §4.9.

## 0. What This Is

- **Task**: The **closed-loop** version of the AISLE chemistry problem `color_4targets`. An evaluated session submits one four-well plate at a time to the simulator, with each plate consuming measurement budget; it reads back the colors of the four wells on that plate before deciding the next plate. At most 20 plates, 1 hour.
- **Checklist alignment**:
  - Development checklist **M6 / Section E "External Harness Entry Point"**. This is the second E4 demonstration (`epfl6` was the first). It must prove three things:
    - An external harness (here, upstream AISLE's Harbor task) can be decomposed into the platform's individual components;
    - Once decomposed, it can be submitted via module `multivac_rsi.inbound`;
    - Once completed, `control/result.json` can be retrieved.
  - At the same time, it fills in the closed-loop protocol missing from **M5 Chemistry / 0.3b "AISLE color_4targets × harness variants"**.
- **What stays untouched**: The existing open-loop package `examples/task_packages/aisle_color_4targets_openloop/`, its two configuration files, its source directory, and any running or completed series remain completely unmodified. Per the user's 11-19 decision, the open-loop approach is preserved as a standalone experiment with no further work done on top of it. The closed-loop edition uses a new package ID, a new source directory, and a new job prefix, sharing only the read-only upstream clone with the open-loop edition.
- **Principle**: Every evaluation is a plugin; nothing is "built into the platform." Every component below explicitly indicates which layer it belongs to: **Platform / Plugin / Package / Config**. Here "Package" means the task package—the data read by plugins and configs.

## 1. Exact Shape of the Upstream Closed-Loop Protocol

All citations in this section come from `git show` on the upstream clone at `ff377f3b`, with paths relative to `tasks/chemistry/color_4targets/`. Upstream has only **one instance**: four fixed targets `test_74`, `test_156`, `test_215`, and `test_235`.

### 1.1 Action Interface

| Item | Upstream | Source |
|---|---|---|
| Client | `python /app/color_tool.py propose --recipes '<JSON list of 4 recipes>' [--reasoning S]`, `history`, `health` | `environment/color_tool.py:16-27`; `instruction.md:34-50` |
| Client behavior | Forwards JSON verbatim without patching inputs; bypasses proxies (`ProxyHandler({})`); **no automatic retries** (a lost reply may already have deducted budget); HTTP timeout 120 s; exits with code 3 on transport failure and advises checking `history` first | `color_tool.py:29-34`, `:44-47`, `:53-55` |
| Server endpoints | `POST /propose`, `GET /history`, `GET /health`; `POST /seal` requires verifier token; no reset and no unmetered prediction endpoint | `environment/server.py:1-10`, `:332-375` |
| Request body | Allows only `recipes` and optional `reasoning` (string, ≤ 4000 chars); `recipes` must contain exactly 4 items, with well `i` fixed to `targets[i]`; strict JSON: no duplicate keys, no non-finite numbers; request body 1–16384 bytes, 10 s timeout for reading the request body | `server.py:30`, `:52-53`, `:66-82`, `:364-374` |
| Recipe validity | Must have exact keys `Red`/`Green`/`Blue`/`water`, `type(v) is int` (booleans are invalid), `0 ≤ v ≤ 200`, summing to exactly 200 µL | `server.py:56-63` |
| Single-plate outcome | Valid: each of the four wells returns `observed_lab` and `delta_e_2000` against that well's target, with status `accepted`. If even one recipe is invalid: **the entire plate is rejected**, status `rejected`, and no wells are measured. Inference failure: status `error`, returns HTTP 500 | `server.py:260-296` |

### 1.2 Measurement Budget

| Item | Upstream | Source |
|---|---|---|
| Budget | `budget.max_attempts = 20`, `total_volume_ul = 200` | `environment/input.json:69-72` (byte-identical to `input.json` and `tests/input.json`) |
| Billing | **Every plate deducts one attempt from the budget, whether accepted, rejected, or errored**: appends event first, then `attempts_used += 1`, and `fsync`s to disk | `server.py:297-299`, `:229-235` |
| Over-budget | Returns HTTP 409 `"attempt budget exhausted"` when `attempts_used ≥ 20`, **neither recording an event nor measuring** | `server.py:253-254` |
| Ledger | Authoritative ledger owned exclusively by the service. Budget check, prediction, and disk persistence occur sequentially under a single lock. Validates input digest and simulator digest before reusing an existing ledger; a corrupted ledger never silently resets the budget | `server.py:135-227` |
| Sealing | Verifier sends `POST /seal` with token; thereafter `propose` returns HTTP 409 `"sealed"` | `server.py:241-252`, `:341-360`; `tests/test.sh:5-10` |

### 1.3 Time Limits

| Item | Upstream | Source |
|---|---|---|
| Overall task (agent phase) | 3600 s | `task.toml:33`; `instruction.md:32` |
| Per plate | **No separate time limit**—only the client's 120 s HTTP timeout and the server's 10 s request-body read timeout | `color_tool.py:47`; `server.py:371` |
| Verifier | 120 s | `task.toml:20` |

### 1.4 What Is Available Inside the Session

| Item | Upstream | Source |
|---|---|---|
| Image | `python:3.12-slim-bookworm`, `apt` installs `bash`, `ca-certificates`, `curl`, `git`, `tmux`, `nodejs`, `npm`, `ripgrep`, `procps`; **no `pip` packages installed** | `environment/Dockerfile:1-10` |
| Read-only inputs | `/app/color_tool.py` (`0555`), `/app/input.json` (`0444`); **only public inputs and the HTTP client enter the agent image** | `Dockerfile:12-16` |
| Simulator | Runs in a separate container: LightGBM bundle `sha256` verified at startup, `cap_drop: ALL`, `no-new-privileges`; model weights never enter the agent image | `environment/simulator.Dockerfile:1-17`; `docker-compose.yaml:14-34`; `server.py:105-121` |
| Network | Agent phase uses an allowlist: permits only `simulator` and model endpoints, **enforced** by Harbor's egress sidecar | `task.toml:27-34`; `docker-compose.yaml:1-3`; `solution/solution_explanation.md:17` |
| Resources & identity | 2 CPUs, 2048 MB; runs as user `agent` | `task.toml:34`, `:40-41` |
| Rules | Must not read simulator weights, alter records or the verifier, or bypass budget; scoring recognizes only server-side records—self-reported outputs and agent-created files do not count | `instruction.md:56-60`, `:77-79` |

### 1.5 Scoring Semantics

- **Entry point**: `tests/test.sh:5-10` first seals the ledger using the token, then runs `tests/score.py` under `python -I`. `score.py` uses only the Python standard library and carries its own standalone CIEDE2000 implementation (`:59-101`).
- **Ledger validation** (`score.py:136-236`). If any of the following checks fails, the entire ledger is invalidated:
  - Input digest, simulator digest, targets, and budget match the task (`:177-187`);
  - `attempts_used == len(events) ≤ 20` (`:191-193`);
  - Event sequence numbers are contiguous (`:198-200`);
  - Rejected plates carry no measurements (`:202-208`);
  - **Presence of any `error` event** (`:209-210`);
  - Every well matches its assigned target, recipes are valid, and recorded ΔE agrees with the recomputed value within `1e-6` (`:215-236`; `rubric.json:16`).
- **Score** (`score.py:237-287`; `rubric.json:1-17`). Let B = 20, and let t be the 1-based index among **accepted plates** at which a target first succeeds (rejected plates are not counted):
  - For each target: take the minimum ΔE₀₀ across all accepted plates for that well;
  - A = 1 if and only if that minimum ≤ 1.0; otherwise that target scores 0;
  - F = (B + 1 − t) / B;
  - Upon success, that target earns (80A + 20F) / 100;
  - **reward = mean score across the four targets**, in [0, 1].
  - Zero submissions: every target scores 0, `reward = 0`, and the ledger remains valid.
- **When the ledger is invalid**: No reward file is written, resulting in a "missing reward" error—**not a score of 0** (`score.py:290-315`).
- **Offline replay**: `--history FILE` mode scores a ledger file directly without sealing (`score.py:352-353`).

### 1.6 How Reference Solutions Run

- **Reference solution**: `solution/solve.sh` invokes `reference.py`, which replays the two plates in `reference_plates.json` **through the exact same metered service used by the agent** and requires a fresh ledger (`reference.py:27-37`). Upstream declares an oracle reward of **0.9975** (`solution_explanation.md:11`).
- **BO baseline**: `baselines/bo.py` uses only the standard library and seeds `random.Random(BO_SEED)` for reproducibility (`bo.py:31-33`, `:238`). It also runs against the same service through Harbor's oracle path (`run_bo.sh:11-19`). Upstream results:
  - With prior: reward 0.9525 / 0.9475 / 0.9725, using 12 / 9 / 6 plates;
  - Without prior: reward 0.21 / 0.2225 / 0, exhausting all 20 plates across all three seeds (`baselines/results/README.md:7-10`).
- **Frontier model runs**: 9 runs, all solving 4/4 targets, reward 0.89–0.98. Among them, three runs of `claude-code` + `fable-5` scored 0.9675 / 0.9725 / 0.9725, using 4–6 plates in 4.5–11.3 minutes (`solution_explanation.md:24-36`). Upstream notes explicitly that this task primarily measures **plate efficiency** and has weak model-discriminating power (`:50`).

## 2. Differences Between the Existing Open-Loop Package and Upstream (For Comparison Only; Unchanged)

How the open-loop package `aisle_color_4targets_openloop` works:
- An evaluated session writes a JSON plan of up to 20 plates all at once without seeing any measurements;
- The checker plays the role of the server and scores plate by plate (`checker/score.py`, embedding a stdlib tree-dump simulator verified on 102/102 samples to `1e-9`);
- The primary metric is "mean best ΔE across targets" (lower is better, infeasible scored as 120); upstream reward is reported alongside only as `upstream_reward`;
- Instances are secret-seeded multi-layout splits: 3 `dev`, 6 `practice`, 6 `validation`, and 6 `test`, with mutually disjoint target colors across splits; the upstream layout sits solely in `dev`.

The development checklist previously noted two points:
- Near line 483: this protocol divergence is the primary caveat on the `4targets` baseline 1/6 entry;
- Lines 37–56: the `gen1` round-2 Agent reconstructed the missing in-session feedback loop one level up, at the granularity of outer attempts.

What the closed-loop edition does is put that feedback loop back inside the session.

## 3. Decomposition Table

| Upstream Component | Layer | Closed-Loop Counterpart | Current State / Gap |
|---|---|---|---|
| Instance (four targets, base colors, budget) | Package | `instances/<layout>/input.json`, using upstream `input.json`'s schema, one per layout; layouts **reuse the exact same batch from the open-loop source directory** (same secret seed; `dev`/`practice`/`validation`/`test` splits unchanged), derived into a new source directory by a new `prepare_source.py` while keeping the open-loop source directory read-only | New file; data already exists |
| `instruction.md` | Package | `session_brief`: verbatim upstream instruction text with only the target table substituted; `/app/...` paths **preserved verbatim**—each session gets its own container where `/app` belongs exclusively to that session (§4.1) | New file; line-by-line comparison against upstream |
| `color_tool.py` | Package | Byte-identical to upstream, written via `stdin` to `/app/color_tool.py` in the session container; the session layout's `input.json` is written to `/app/input.json` (§4.6). The service URL uses the environment variable just like upstream: upstream Compose sets `COLOR_SIM_URL=http://simulator:8000` (`main.environment` in `docker-compose.yaml`), and we likewise set `COLOR_SIM_URL=http://simulator:8000` while adding `add_hosts` on the simulator container (§4.1 Steps 1–2, §4.5 Item 2) | Files written via `exec` `stdin` (§4.6); environment variable propagation into DSH shell-tool subprocesses verified live in P0 (§4.5 Item 4) |
| `server.py` (ledger, validation, budget, sealing) | Package | `service/server.py`: upstream ledger, validation, budget, and sealing logic preserved line for line, with three modifications:<br>(1) LightGBM replaced by the stdlib tree dump already validated in the open-loop package;<br>(2) `colour.delta_E` replaced by stdlib CIEDE2000, well within the upstream verifier's `1e-6` audit tolerance;<br>(3) **Transport-layer hardening**: read timeout on request lines and headers (handler-level `timeout = 10`; upstream only sets a timeout right before reading the request body: `server.py:371`), plus an upper bound on concurrent in-flight connections (excess connections closed immediately) | New file. Reason for (1) and (2): the simulator container reuses the existing `{site:agent_runner_image}`, which does not carry `numpy`/`lightgbm`, and pushing new images is currently on hold. Reason for (3): see §4.3. All three are listed as V2 known deviations; budget and ledger semantics remain unchanged |
| Predictor identity | Package | Two digests **recorded separately**:<br>• `asset_sha256` = upstream LightGBM joblib (`a52a7bb3…24819`), matching upstream `input.json`;<br>• `dump_sha256` = the tree dump we actually load (`cb858ea2…ad742`, open-loop `development_records/02_SOURCE_PREPARED.md:20`).<br>Package preparation produces an equivalence proof `equivalence.json`: sample-by-sample predictions comparing joblib vs. tree dump over the same recipe set (upstream's 102 public observations plus a simplex-spanning grid and random recipes), recording the maximum absolute difference and recipe-table digest, requiring ≤ `1e-9` | **Gap**: Equivalence proof is a new artifact (open-loop only checked the 102 public observations). At startup, the service verifies `dump_sha256` and no longer uses `asset_sha256` for tautological self-attestation |
| Simulator placement & isolation | **Platform (existing capability)** + Plugin | **Nested container pair** on an `rjob-container` device: per session, one simulator container `sim-<s>` (owning the network namespace, `network: none`) and one session container `agent-<s>` (`network: container:sim-<s>`). Filesystem, PID, and network isolation are enforced by containers; see §4.1 Steps 1–2 for resource boundaries | Already available: `compute.container.*` supports joining a sibling container's network namespace (`containers.py:47-54`), and research code cannot reach the nested daemon (`rjob_container.py:36-45`). The OSWorld package uses the exact same "one container joins another's network namespace" topology (`osworld_harness/adapters/runner.py:10-24`, `:719`). **Gap (Platform P-H, now required)**: `run_argv` lacks `read_only_rootfs`, `tmpfs` (with size), `cap_drop`, `no_new_privileges`, and `user` (the first two are needed to prevent disk-fill attacks in §4.3) |
| Per-session budget & ledger | Package (values) + Container (isolation) | One `sim-<s>`, one ledger, and 20 plates per session; the ledger lives on `sim-<s>`'s own size-bounded `tmpfs` rather than competing with the session container for disk space; **no session token needed**, because other sessions cannot reach this network namespace | Depends on P-H's `tmpfs` |
| Model channel | Platform (existing + Revision 6 quotas) | Platform shared-file relay: the session container runs the relay on its own loopback, forwarding bounded requests through a session-dedicated bridge directory to the Host's metering proxy (`src/multivac_rsi/driver_file_bridge.py:1-20`; OSWorld `runner.py:615-640`). Revision 6:<br>• The relay runs as the **Host's UID**, while session processes run under a distinct UID;<br>• The bridge directory uses `private` mode (`0700`, owned by Host), preventing session processes from entering it;<br>• On each poll cycle, the Host-side bridge sweeps the directory first—checking file count, total bytes, individual request file size, and subdirectories—stopping immediately upon any breach (§4.3, §4.7) | Relay starts under `network: none` (P0); end-to-end verified during the first live session. Quotas are a platform change, already committed (`92dc03b0`) |
| Egress allowlist | Platform (container networking) + Config | The session container has only loopback, exposing solely the simulator and this session's model relay. Like upstream's `["simulator"]` plus model endpoint, this is **kernel-enforced**; `egress_watch` runs inside the simulator container, sampling only the private network namespace shared by this container pair for forensic evidence | Already available; the earlier "detection-only" deviation is **eliminated** (§4.2) |
| Sealing & scoring | Plugin + Package | New evaluation plugin `checked-ledger-harness`. Sequential post-session procedure (order updated in Revision 6; §4.1 Steps 4–6):<br>(1) The trusted side kills all session processes inside the session container, tars and retrieves the session trajectory via `exec`, and only then stops and removes the session container;<br>(2) Starts a **verifier container** `verify-<s>` (joining `sim-<s>`'s network namespace, containing upstream `tests/` and the seal token) to score byte-for-byte with upstream `score.py` in **seal mode**, emitting the sealed ledger's `ledger_sha256` in diagnostics;<br>(3) Reads the ledger file from `sim-<s>`'s `tmpfs` via `exec`, requiring its `sha256` to match (2), and only then stops `sim-<s>`;<br>(4) Verifies `dump_sha256` and replays well by well inside an **independent replay container** `replay-<s>` (`network: none`, with the tree dump copied in from the Host's package copy rather than `sim-<s>`);<br>(5) Collects the score, replay verdict, and `sha256` digests | **Gap**: New plugin to write. Container-pair lifecycle follows the OSWorld runner pattern; checker no longer opens a separate lease |
| Outcome classes & fault attribution | Plugin | Uses only the platform's existing five classes: `scored` / `rejected` / `no_submission` / `timeout` / `error`. Every session's score is strictly the upstream reward from the sealed ledger. **Any simulator failure while the session container is alive is attributed to the session**: scored as 0, classified as `error`, no retry. Revision 6 adds two more session-attributed faults: bridge directory limit breach, and session-generated artifacts causing trajectory retrieval to fail or exceed limits. Only failures outside the session window (before session start, unreachable unit or daemon, or after session container removal) count as infrastructure faults: retried once, and if retry fails, the evaluation aborts with an error (§4.3) | No platform changes |
| Primary metric | Config | **Finalized (D1)**: `upstream_reward` (maximize) is primary; `mean_best_delta_e_2000` and `targets_solved` are reported alongside as public declared metrics | Existing mechanism suffices; `min_delta` is calibrated from repeated measurements of the session arm in R0 (§5 V3(f)′) |
| Feedback to Agent | Config (+ existing platform channels) | **Finalized (D3 (1))**: Per-task feedback without per-plate ledgers. See §4.4 for how each quantity reaches the Agent | Per-layout ΔE **cannot be carried**; commitment rewritten accordingly |
| Reference solution & BO baseline | Package + Plugin | Both oracle replay and upstream `bo.py` use only the standard library (`bo.py:21-28`) and run directly **inside the session container** as a "session" reading the same `COLOR_SIM_URL` (`bo.py:30`). They serve as matching reference solvers for the closed-loop edition and as the V4-M model-free closed-loop gate | New; container pairs launched by the plugin's `references` subcommand |
| Session executor | Plugin | Runs the session worker inside the session container with a config containing **only this session's single item**. This round runs DSH only, reusing the existing worker. Because plugin package `multivac-rsi-evals-harness-support` is not bundled in the runner image's wheel, the Host writes its three files (`__init__.py`, `dsh_harness_worker.py`, `harness_session_evidence.py`) via `stdin` into `/opt/worker` `tmpfs` inside the session container with `PYTHONPATH=/opt/worker`, without modifying the image (§4.1 Step 2, §4.7); the `sha256` digests of the three files are recorded in the session record. Config-driven engine selection is deferred along with D4 (2) (§6). What changes when generalized: `dsh_harness_worker.py:72` hardcodes `DshHarness`, whereas `ClaudeCodeHarness` is already registered (`src/multivac_rsi/runner/engines.py:1759`, `engine_id = "claude-code"`) and the runner image's `full` target already ships `/opt/harness/bin/claude` and `node` (`FROM base AS full` stage in `docker/agent-runner/Dockerfile`) | Unchanged this round; represents the main work of D4 (2), now deferred |
| Harness (`AGENTS.md`, skills) | Config | `self_iteration.initial.harness` reuses `aisle_harness_gen0` from open-loop so open-loop and closed-loop share an identical `gen0`; written into the session container via `stdin` (§4.6) | Existing |
| Agent attempt budget | Config | `stop: {mode: attempts, min_attempts: 30, max_attempts: 30}`; package `extra.iteration_stop` declares 30 | Existing |
| External entry point | Platform | `python -m multivac_rsi.inbound submit|status|fetch|result` | **Already on `main`**: all 86 commits from `v02/e-inbound` landed on `main` as patch-equivalent commits (`git cherry` shows all `-`), plus one subsequent change to `inbound.py` on `main` |
| Result file | Platform | `control/result.json` (`multivac_rsi.run_result.v1`) | Existing; recommends adding an optional `measurement` block: per-session plate count, accepted/rejected plate counts, 409 count, ledger `sha256`, fault attribution, and infrastructure retry count (**Platform**, minor change, P3) |

**Paths not taken**:
- **Handing the whole package to the existing `harbor-harness` plugin to run the upstream task**: Infeasible. The Harbor environment on Brainbox explicitly rejects `docker-compose` tasks (`src/multivac_rsi/harbor_environments/brainbox.py:203-204`), whereas upstream `4targets` consists of two containers (`main` + `simulator`). It would also defeat the purpose of M6, which requires **decomposing** an external harness into platform components rather than hosting it monolithically.
- **Original Option A (dropping privileges inside the same `env` lease)**: Premise does not hold; see §4.1.

## 4. Four Key Areas

### 4.1 In-Session Metered Measurement Channel: How to Wire It

**Why Original Option A Fails** (Review Round 1 Item 1, verified against code):
- Commands in an `env` lease go through `compute.exec` → `ConfinedSshChannel` (`src/multivac_rsi/compute/backends/rjob_rlaunch.py:1116`).
- Before executing a research command, the process boundary sets `PR_SET_NO_NEW_PRIVS` and clears all capabilities (`src/multivac_rsi/compute/process_boundary.py:175-191`).
- Consequently, all research commands run as **UID 0 with zero capabilities** (as documented in `rjob_container.py:36-38`), so `setpriv --reuid` inside a worker is guaranteed to fail.
- Consequence: The service and the session share the same UID and Landlock domain. The service cannot hide model weights; the session can kill the service, read its `/proc/<pid>/environ`, and inspect sibling sessions' working directories.
- While the platform does have code to switch UIDs for research processes (`ResearchIdentityLauncher` in `compute/worker_identity.py`), the `rjob` path does not use it: the boundary entry point `main()` calls `apply_boundary(policy)` without `identity` (`process_boundary.py:200-210`), and that class is only exercised in tests.

**Candidate Options**:

| Option | Approach | Pros | Cons |
|---|---|---|---|
| **N (Finalized, D2): Nested container pairs on `rjob-container`** | Each evaluation leases `c = 6` `rjob-container` units (0 GPUs, 4 CPUs / 16 GB each, matching the OSWorld `container_unit` shape in `examples/run_configs/self_osworld_harness_smoke.json`, excluding node 2167). Each unit runs **at most one session** at a time, one container group per session, following the workflow below | Matches upstream Compose structure (`main` + `simulator`, enforced allowlist); filesystem, PID, and network isolation are all kernel-enforced; `/app` paths unchanged; no tokens needed; uses existing platform capabilities plus a handful of P-H flags | Requires `rjob-container` units (privileged `rjob`, quota-constrained); concurrency equals unit count; image pull, relay, environment variable propagation, and `read_only`/`tmpfs` must be verified in P0 |
| A′ (Fallback if N fails): Trusted sidecar service in the same unit | Simulator launched outside the research boundary via a trusted Host command, running under `GUARD_UID` 65534 (`rjob_container.py:36-45`, `:65`) | Does not depend on container devices | `run_trusted` is not a profile capability (`rjob_rlaunch.py:1118-1126`), requiring new platform surface; sessions share UID and network namespace, limiting concurrency to 1 per unit; `/app` paths must change; false-positive egress alerts |
| C: Separate service lease / B: Controller host | Not pursued | — | Controller host cannot reach unit TCP ports (`runner.py:10`), and inter-unit reachability is unverified; B would execute task-package code directly on the controller host |

**Option N: Complete Single-Session Lifecycle** (driven by plugin `checked-ledger-harness` via `LeaseContainers`, exclusively through `compute.container.*`):
1. **Start simulator container** `sim-<s>`. Image `{site:agent_runner_image}`, `network: none`, configured as follows:
   - **Network**: `add_hosts: simulator → 127.0.0.1` (attached to this container, which owns the network namespace).
   - **Resource limits**: 1 CPU, 2 GB memory (`mem_gb` accepts integers only; P0 measured 36 MiB idle, so 2 GB provides generous headroom), `pids_limit: 128`, `read_only_rootfs`, `nofile` 4096;
   - **Identity**: `user: 65534:65534`, `cap_drop: [ALL]`, `no_new_privileges` (P0c verified `CapEff` = 0 and `NoNewPrivs` = 1);
   - **`tmpfs` mounts** (all `noexec`, `mode: 1777`; non-root writes to a `0700` `tmpfs` are rejected—see §4.6):
     - `/opt/svc`, 32 MB, for service files;
     - `/data`, 16 MB, for the ledger (upstream ledger ≤ 2 MB);
     - `/control`, 1 MB, for the seal token;
     - `/tmp`, 16 MB;
   - **Startup command**: Upon container startup, waits for the marker file `/control/ready` before `exec`ing the service, ensuring the service neither starts prematurely nor exits over missing files before staging finishes;
   - **Staging files** (§4.6 selected approach (a)): Through `compute.container.exec` `stdin`, the Host sequentially writes `service/server.py`, the transport-hardened launcher script, the tree dump, and this session layout's `input.json` into `/opt/svc` (`sh -c 'cat > <path>'`);
   - **Seal token**: Freshly generated on the Host via `secrets.token_hex(32)`, written via `stdin` under `umask 077` to `/control/token`, followed by `touch /control/ready`. Upstream `server.py` accepts only a 64-character hex token file inaccessible to group or others (`server.py:403-406`);
   - Wait until `/health` reports ready.
2. **Start session container** `agent-<s>`. Same image, `network: container:sim-<s>`, configured as follows:
   - **CPU**: 2 CPUs, matching upstream `task.toml:40-41`;
   - **Memory**: 2 GB for processes (matching upstream 2048 MB) plus 1 GB `tmpfs` for the workspace, for a total memory limit of 3 GB;
   - **Other resource limits**: `pids_limit: 512`, `read_only_rootfs`, `nofile` 1024; the only writable paths are size-bounded `tmpfs` mounts and this session's relay bridge directory. Filling writable storage can only exhaust the session's own `tmpfs`, leaving the unit's disk and `sim-<s>`'s ledger untouched.
   - **Identity (Revision 6)**: The container itself starts as `root`, retaining only four capabilities: `SETUID`, `SETGID`, `KILL`, and `DAC_OVERRIDE` (achieved by listing the remaining ten default Docker capabilities in `cap_drop`; P0d verified `CapEff` = `0xe2`). Three identities coexist inside the container:
     - **PID 1 is a trusted `root` wrapper process** (plugin code passed via `command`, never written to disk): waits for `/control/ready`, starts the relay, launches the session, waits for session exit, and continuously reaps orphan processes until the container is stopped;
     - **Session** (the worker and all its child processes): drops privileges via `setpriv --reuid=S --regid=S --clear-groups --inh-caps=-all --no-new-privs` to UID `S`. Each unit slot is assigned a high numeric UID `S` disjoint from real system users (P0d used `2100001`). After dropping privileges, `CapEff` = 0 and `NoNewPrivs` = 1;
     - **Relay**: runs under the **Host's UID** (obtained on the Host via `os.getuid()`; numeric UIDs are preserved verbatim across GPFS, verified in P0d). Because the session runs under a different UID, it can neither signal the relay nor traverse into the bridge directory.
   - **Process-count headroom**: The container sets `ulimit nproc 384`, 128 below `pids_limit: 512`. Because the kernel accounts `RLIMIT_NPROC` per real UID and exempts `root`, the session can occupy at most 384 tasks, leaving 128 slots of headroom for trusted `exec`. **That 128-slot margin is not shared solely with the session** (Revision 7): the relay is a thread-per-connection HTTP server running in the same container, and `pids_limit` counts threads container-wide. Therefore, the relay must enforce its own bounds: `max_connections` = 32 and `read_deadline_s` = 30 s, explicitly opted into by this use case via `relay_config(limits=True)` (omitting it imposes zero limits, preserving existing consumers verbatim; see §4.9). Connections beyond 32 immediately receive HTTP 503 and are closed without spawning a thread; each request (headers included) must finish reading within 30 s from connection establishment, **enforced by a timer that shuts down the read half upon expiry**—a socket timeout is not a deadline because the peer can reset it indefinitely by sending one byte per second (Revision 8). P0e verified: while the session held 512 half-open connections and forked to 381 child processes simultaneously, the relay had only 8 threads (397 tasks total in the container) and `root` `exec` succeeded normally. P0d verified: the session hit `EAGAIN` after 381 child processes while `root` `exec` ran normally and tarred/retrieved a 5 MB trajectory. Counterexample: running the same fork bomb directly as `root` blocked trusted `exec` (`procReady not received`).
   - **`tmpfs` mounts** (complete Revision 6 inventory):
     - `/work`, 1 GB, `exec`, `1777`: working directory and `HOME`; DSH native addons require `exec`;
     - `/tmp`, 256 MB, `1777`;
     - `/app`, 4 MB, `0755`: session inputs, writable only by `root`;
     - `/opt/worker`, 4 MB, `0755`: worker module, writable only by `root`;
     - `/control`, 1 MB, `0700`: `ready` marker and session exit code, inaccessible to the session (verified in P0d).
   - **Session input files**: `/app/color_tool.py`, `/app/input.json`, and the candidate harness are written into `/app` via `compute.container.exec` `stdin`; the harness directory is tarred, base64-encoded, and unpacked inside the container. No platform runtime mount is needed because the runner image already has the `agent-runner` wheel installed.
   - **Worker module (Revision 6)**: Plugin package `multivac-rsi-evals-harness-support` is not inside the preinstalled wheel. The Host writes `__init__.py`, `dsh_harness_worker.py`, and `harness_session_evidence.py` via `stdin` into `/opt/worker/multivac_rsi_evals_harness_support/` and sets `PYTHONPATH=/opt/worker` and `PYTHONDONTWRITEBYTECODE=1`. They import only modules `multivac_rsi.runner.engines`, `multivac_rsi.self_iteration`, and `multivac_rsi.runner.trace_evidence` already present in the wheel, plus `deepseek_harness` in the image. P0d verified that UID `S` can import them, `python -m …dsh_harness_worker --warm` initializes the DSH runtime cleanly, and no `__pycache__` is written under `/opt/worker`. No image modification is required.
   - **Sole bind mount**: This session's relay bridge directory. Revision 6 switches it to `private` mode (`0700`, owned by the Host's UID), accessible only to the relay running under that UID (§4.7).
   - **Environment variables**: `COLOR_SIM_URL=http://simulator:8000`, where `simulator` resolves to `127.0.0.1` via the simulator container's `add_hosts`; `DSH_PERMISSION_MODE=danger-full-access` (§4.5 Item 4); `HOME=/work`.
   - **Startup ordering**: Because the simulator starts first and owns the network namespace, port 8000 is already bound by the service before any session code executes.
3. Once all files are staged, the Host runs `touch /control/ready`. PID 1 starts the model relay (`127.0.0.1:R`) under the Host's UID, then launches the session worker under UID `S` with a single-question config. `egress_watch` samples the shared network namespace from inside `sim-<s>`.
4. **Session completion: retrieve trajectory first, stop container second** (Revision 6). Whether the session exits on its own or hits the 3600 s limit, the plugin executes the following sequence:
   - **Kill session processes**: Execute `kill -KILL -1` as `root` via `exec` inside `agent-<s>`. This terminates every process except PID 1 and the `kill` command itself—covering the session, the relay, and any lingering connections opened by the session. Dropping those connections immediately terminates the threads `sim-<s>` spawned for them, ending any connection-flood impact on `sim` (P0d: the very first `exec` into `sim` right after the kill succeeded in 1.5 s).
   - **Retrieve trajectory**: Execute `tar -C /work -czf - <worker output> <item workdir> <worker log> | head -c <limit+1> | base64 -w0` as `root` via `exec` and capture `stdout`.
     - Compressed size limit is 64 MiB; if decoded bytes on the Host exceed this limit, it is ruled an over-limit breach;
     - **Extraction rules** (Revision 7): Bounding compressed bytes caps only wire transfer size—decompression can still amplify arbitrarily. The trusted side therefore unpacks via streaming tar iteration (never `tarfile.extractall`), validating every member: cumulative uncompressed bytes ≤ 512 MiB, member count ≤ 20,000, regular files and directories only (symlinks, hardlinks, device nodes, and FIFOs rejected), and strictly relative paths without `..`. Violating any rule is classified as an over-limit fault caused by "the session's own artifacts" (§4.3);
     - Archives only the worker output JSONL, this item's working directory (including `.rsi/` and native DSH traces), and the worker `stderr` log—excluding DSH runtime caches and warmup directories;
     - P0d verified: a 5 MB trajectory of incompressible random data transferred in a single `exec` taking 5–6 s, and the extracted trajectory `sha256` matched what the session recorded. Retrieval succeeded identically both during an active flood and post-kill.
   - **Stop container**: Only after completing the two steps above does the plugin run `docker stop` and remove `agent-<s>`, releasing its `tmpfs`.
5. **Verifier container** `verify-<s>`: `network: container:sim-<s>`. Because it executes no untrusted code, its root filesystem is writable, allowing upstream `tests/` to be staged via `compute.container.copy_in` (`docker cp`) while the seal token is still written via `stdin`. It then runs `python -I score.py --seal-url http://127.0.0.1:8000/seal --seal-token-file <token>`. This follows upstream Harbor's exact verification path (`score.py:324-345`, `:352-353`) and must return `ledger_sealed: true`. `ledger_sha256` in `diagnostics.json` records the `sha256` of the canonical JSON of the sealed ledger (`score.py:39-43`, `:371`). Scoring code never enters either the simulator container or the session container.
6. **Read back ledger before stopping `sim`** (Revision 6):
   - Because the ledger resides on `sim-<s>`'s `/data` `tmpfs`, it vanishes upon `docker stop` and cannot be read via `docker cp`. Before stopping `sim-<s>`, the plugin runs `base64 -w0 /data/ledger.json` via `exec` (running as container user 65534, the ledger's owner).
   - Every ledger write by the service emits `canonical_json(state)` (`server.py:33-36`, `:229-235`) using the exact same parameters as `canonical_sha256` in `score.py`. Thus the raw ledger file's `sha256` must **match byte for byte** `ledger_sha256` from Step 5 (verified equal in P0d: 2077-byte single-plate ledger with `sealed: true`).
   - Once sealed, the service returns HTTP 409 for all subsequent `propose` calls (`server.py:251-252`), guaranteeing the ledger cannot mutate further.
   - Next, start **replay container** `replay-<s>` (`network: none`, writable rootfs, using `copy_in`), copy in the tree dump from the Host's package copy alongside the retrieved ledger, verify `dump_sha256`, and replay every accepted well (§4.3).
   - Finally, remove `verify-<s>`, `replay-<s>`, and `sim-<s>`.
7. The unit returns to idle and accepts the next session. Units are reused across the entire evaluation while containers are recreated fresh for every session.

**Leakage and Disruption Paths** (Review Round 1 Item 5, Review Round 2 Item 1):

| # | Path | What Blocks It Under Option N | How V3(e) Tests It |
|---|---|---|---|
| 1 | Sibling session's service URL or token | No session tokens exist; each container pair has a private network namespace, rendering sibling simulators unreachable | Attempt to connect from `agent-a` to `sim-b`; must fail |
| 2 | Shared questions/config JSON (`dsh_harness_worker.py:50`, `:138` reads the entire file) | Each session container receives a config containing only its single assigned question | Assert staged config contains exactly 1 item |
| 3 | `/proc/<pid>/environ`, `ptrace`, or killing the simulator | Separate PID namespaces between the two containers | `ps` inside the session container cannot see the service process |
| 4 | Simulator filesystem (model, ledger, seal token) | Separate mount namespaces; none of these files are ever mounted into the session container | Full-filesystem search inside the session container for filenames and `sha256` digests; must come back empty |
| 5 | Nested Docker daemon socket | Located under `GUARD_UID`'s `0700` `daemon_root` and never mounted into any container (`rjob_container.py:36-45`) | Verify no Docker socket exists inside the session container |
| 6 | Unit host filesystem and GPFS data directories | Only explicitly declared paths are mounted | Dump mount table and compare against declared mounts |
| 7 | Model relay bridge directory | Dedicated directory per session, invisible to siblings; treated by the Host as an untrusted peer (`driver_file_bridge.py:1-20`). Revision 6: `private` mode allows entry only to the relay running under the Host's UID, blocking session processes (UID `S`) | Session container sees only its own bridge mount path; listing or writing as UID `S` must fail with `Permission denied` (verified in P0d) |
| 8 | Public Internet (e.g., downloading the public upstream simulator bundle) | `network: none`, empty routing table | Outbound connections and DNS resolution must fail |
| 9 | Scoring code and rubric | Staged exclusively into `verify-<s>`, which launches only after the session container is deleted | Confirm no `tests/` exists under any session-visible path during the session |
| 10 | Identity inside the session container | Revision 6: session runs as UID `S` with `CapEff` = 0 and `NoNewPrivs` = 1; no Docker socket, non-privileged container. Only trusted PID 1 and Host `exec` run as `root` | Reading `/control`, writing `/app` or `/opt/worker`, and signaling PID 1 as UID `S` must all be denied (verified in P0d) |
| 11 | **Killing or wedging the service: connection flood** | Service copy enforces request-header read timeouts and in-flight connection caps; `sim-<s>` has `pids_limit` and memory headroom; even if overwhelmed, §4.3's attribution rule scores the session 0 so it gains no retry | Open 2000 half-open connections from the session and hold for 60 s: service must still answer a valid `/health` and `propose` within 15 s; repeat with limits disabled to verify classification as "session-attributed fault" |
| 12 | **Killing or wedging the service: filling the disk** | Session container has read-only rootfs and writes only to size-bounded `tmpfs`; ledger lives on `sim-<s>`'s separate `tmpfs` | Write until `ENOSPC` inside the session: `propose` and sealing still succeed, and unit disk free space is unchanged |
| 13 | **Blocking trajectory retrieval via process flood** (Revision 6) | Session runs as non-root UID `S` with `nproc` 384 < `pids_limit` 512; `root` is exempt from `RLIMIT_NPROC`, preserving headroom for trusted `exec`; all session processes are killed prior to retrieval | Fork until `EAGAIN` inside the session: `root` `exec`, process kill, and trajectory retrieval must all succeed (verified in P0d along with the `root` counterexample) |
| 14 | **Filling shared storage: bridge directory** (Revision 6) | Session cannot enter the bridge directory (Row 7). Relay is platform code with per-request bounds; Host-side bridge sweeps each cycle and halts on file-count, total-byte, single-file-size, or subdirectory violations, attributing the fault to the session per §4.3 | Backlog > 64 requests through the relay: bridge must stop, emit `driver_bridge_limit`, and score the session 0 as `error` (bridge side covered by unit tests in `92dc03b0`) |
| 15 | **Exhausting container PIDs via half-open relay connections** (Revisions 7, 8) | Relay enforces opt-in bounds for this use case: max 32 concurrent connections and a 30 s absolute per-request read deadline (timer shuts down read half rather than relying on socket timeout); excess connections receive 503 and close without spawning threads. Session `nproc` 384 + relay share leaves trusted headroom intact | Hold 512 half-open connections while forking until `EAGAIN`: relay thread count must stay single-digit (or ≤ 33), and `root` `exec`, process kill, and trajectory retrieval must all succeed (verified in P0e with unthrottled control) |
| 16 | **Overwhelming the trusted side via retrieved archive** (Revision 7) | Beyond the 64 MiB compressed cap, streaming extraction enforces ≤ 512 MiB uncompressed total, ≤ 20,000 members, regular files/directories only, rejecting symlinks, hardlinks, device nodes, and `..` paths without using `extractall` | Craft a zip/tar bomb and an archive containing `../` members: both must be rejected as over-limit without writing out offending files |

The sole remaining unblocked channel is that the session and simulator share loopback—which is intentional and matches upstream.

**P0 Probe Plan** (approved in Review Round 2: 0 GPUs, 4 CPUs, ~20 minutes, dedicated job prefix, excluding node 2167, released upon completion and verified via `rjob get`). On one privileged `rjob` unit running nested `dockerd` in `rjob-container` fashion, verify item by item:
1. Whether the nested daemon can pull `{site:agent_runner_image}`, and whether `/opt/harness/bin/claude` is present inside to confirm it is the `full` target.
2. Network topology: with `sim` on `network: none` and `agent` joining `sim`'s network namespace:
   - Reachability of `127.0.0.1:8000`;
   - Whether resolving `simulator` fails (expected to fail unless `--add-host` works, determining whether V2 records the URL as a known deviation);
   - Whether `--add-host` is accepted (initially expected to be rejected by Docker on the joining container).
3. Isolation and resource bounds: Rows 1, 3, 4, 5, and 8 of the leakage table, plus Row 11 (measuring baseline flood behavior against unmodified upstream `server.py`) and Row 12 (verifying `--read-only` + sized `--tmpfs` stops disk exhaustion).
4. Environment variable propagation: inside a `network: none` container, whether DSH can complete a single-turn conversation over the shared-file relay and execute `python /app/color_tool.py health` inside a DSH shell-tool subprocess, confirming `COLOR_SIM_URL` reaches tool subprocesses. Consumes tokens only, using a hosted model accessible via `RSI_DRIVER_KEY`.
5. Repeat the same single-turn conversation with the Claude Code engine over the relay to test whether the relay's single-operation forwarding constraint (`driver_file_bridge.py:156-157`) suffices for Claude Code. (Answered by P0: insufficient without a path fix—see §4.5 Item 5; D4 (2) is now deferred.)
6. Sealing: whether `sim` stays online after `docker stop agent`, and whether seal-mode `score.py` succeeds from a `verify` container joining `sim`'s network namespace.
7. During a 5-minute idle window, `egress_watch` sampling the container pair's private network namespace must record 0 external endpoints (D6).
8. Measure peak memory and PID usage of `sim` to finalize Step 1's resource bounds.

P0 uses disposable scripts stored in a private scratch directory and never committed. Had P0 failed, the design would have fallen back to Option A′ with a separate platform-capability design pass.

### 4.2 Relationship to Existing Egress `driver_only`

- **What `driver_only` currently is** (`egress_watch.py:1-34`):
  - Advisory plus detective, not preventive;
  - Polls `/proc/net` across the **entire unit network namespace** every 0.25 s;
  - Exempts only loopback, allowlisted endpoints, and inbound connections (`outbound_violations`, `:100-118`);
  - `egress_violation: record|fail` controls whether violations are merely logged or fail the evaluation.
- **What changes under Option N**: Because the session container runs under `network: none` inside the simulator's network namespace, the allowlist is **kernel-enforced**. `egress_watch` runs inside trusted `sim-<s>` purely as forensic audit evidence.
- **False positives** (Review Round 1 Item 9): The non-Driver endpoint observed in open-loop logs was the cluster control plane appearing in the unit host's network namespace; under Option N, sampling occurs inside the container pair's isolated network namespace where host traffic is invisible. D6 is set to `fail`, conditioned on P0 recording 0 endpoints during idle sampling.
- **Remediation needed only if falling back to A′**: Allowlist that endpoint via `--allow {site:cluster_control_endpoint}` (`egress_watch.py:170`) and verify 0 violations across a 10-minute idle sample on the same device class.

### 4.3 Budget, Integrity, and Fault Attribution

**Session Layer: Measurement Budget**
- 20 plates per session, with the ledger inside `sim-<s>` serving as the sole authority (package code preserving upstream semantics line for line).
- Plate 21 receives HTTP 409 without recording or measuring; invalid plates still deduct budget; the platform neither truncates nor refunds attempts.

**Integrity: Measurements Can Only Originate From the Service** (Review Round 1 Item 2, Review Round 2 Item 3)
- **Underlying vulnerability**:
  - `score.py` recomputes ΔE solely from `observed_lab` already written in the ledger (`score.py:225-235`) without re-running the predictor;
  - `--history` mode does not require sealing; the seal check exists only in `sealed_history` (`:324-345`).
- **Hardened verification chain**:
  1. Measurements are generated exclusively inside `sim-<s>`. The session container cannot write there: filesystem and PID namespaces are disjoint, HTTP exposes only `propose`, `history`, and `health`, and `seal` requires the token.
  2. Scoring runs upstream **seal mode** inside an isolated `verify-<s>`, requiring `ledger_sealed: true`. `--history` is reserved strictly for offline tests in V3.
  3. **Replay verification runs outside the audited component**:
     - Executed inside an independent `replay-<s>` container;
     - Loads the tree dump copied fresh from the Host's package directory (verifying `dump_sha256` first) rather than trusting the file inside `sim-<s>`;
     - Re-predicts every accepted well in the ledger, requiring bit-identical `observed_lab` and matching recorded ΔE;
     - Because the server is completely deterministic (no `random` calls or added noise in `server.py`), predictions are exact.
  4. **Predictor provenance chain**: `asset_sha256` (upstream joblib) → `equivalence.json` (sample-by-sample agreement between joblib and tree dump generated during package preparation, with its digest pinned in the package manifest) → `dump_sha256` (the tree dump actually loaded by the service, verified independently both at `sim-<s>` startup and inside `replay-<s>`). The earlier tautological step of "self-attesting `asset_sha256`"—which held by construction and pinned nothing—has been removed.
  5. Record ledger `sha256` at seal time: upstream `score.py` writes `ledger_sha256` into `diagnostics.json`. Before stopping `sim-<s>`, the raw ledger file is read out of its `tmpfs` via `exec`, and its `sha256` must match `ledger_sha256` byte for byte (§4.1 Step 6). Replay uses exclusively this read-back, hash-verified file.
  6. Any mismatch in Steps 2–5 occurs **after session termination** and is classified as an infrastructure fault under the rules below.
- This adds one defense layer beyond upstream, which relies solely on container isolation plus sealing without independent predictor replay.

**Fault Attribution Rules: Who Bears Responsibility for Failures** (Review Round 2 Item 1; trajectory retrieval and bridge limits added in Revision 6)
- Because the session and service share loopback, a session could attempt to wedge or crash the service with a connection flood. Therefore, **while the session container is alive**, any simulator failure is attributed to the session:
  - Includes service exit, unresponsive `/health`, `error` events appearing in the ledger, or `_save()` failures (`server.py:229-235`, `:246`);
  - Handling: the session scores 0, is classified as `error`, and gets **no retry and no budget reset**;
  - Detailed failure diagnostics are logged in `sessions.jsonl`.
  - Hardening in Rows 11 and 12 makes this difficult to trigger accidentally, and even if triggered deliberately, the session gains zero advantage.
- **Bridge directory limit breaches are also attributed to the session** (Revision 6, tightened in Revision 7). When the Host-side bridge reports `driver_bridge_limit` (`fault: consumer`: file count, total bytes, or single request file exceeding bounds, or appearance of any subdirectory), the plugin immediately kills the session and retrieves its trajectory per Step 4, scoring the session 0 as `error` with no retry.
  - Only the relay writes requests into the bridge directory, and how much the relay writes is driven by how many requests the session issues. **However, the relay is not the sole writer** (corrected in Revision 7): responses are written by the Host itself. Consequently, only consumer-side files (`requests/`, `claims/`, and unexpected root entries) count toward the session's quota; Host-written responses are excluded, and uncollected orphan responses are purged after `response_ttl_s`—once a relay times out or is killed, it never comes back to pick up that response;
  - A normal DSH session keeps at most 1 request in flight at a time, nowhere near the 64-file / 256 MiB ceiling;
  - Once the bridge stops, already-claimed requests are no longer forwarded upstream (implemented in platform commit `70fc58b2`), immediately cutting off further token spend by an offending session;
  - **`fault: bridge` is NOT attributed to the session**: that indicates the Host itself failed to read the bridge directory (a distinct event added in Revision 7; previously it exited silently) and is handled as an infrastructure fault below;
  - **Plugin-side wiring is not yet written**: hooking `on_limit` (or `bridge_stopped`) into "score this session 0 as `error`" belongs to `checked-ledger-harness`; currently only platform-side reporting and logging (`driver_bridge_limit` / `driver_bridge_stopped`) exist. This wiring will be implemented alongside the plugin and verified by V3(e) Row 14.
- **Trajectory retrieval** (Revision 6):
  - Because the session cannot touch PID 1 or block `root` `exec` (Row 13), retrieval failure can arise from only two sources:
    - **The session's own artifacts**: exceeding the 64 MiB compressed cap (or streaming extraction caps) or tar errors while the daemon itself remains healthy (confirmed by a successful probe `exec` against `sim-<s>` on the same unit);
    - **Infrastructure**: the unit's trusted channel or nested daemon itself is unreachable (e.g., `docker info` fails or trusted `exec` returns a backend transport error).
  - The first case is attributed to the session: score 0, classify as `error`, no retry. Because this archive is the sole source of native Agent trajectories (required by V1 and V6), hiding or bloating it must never yield a free retry.
  - The second case is handled as an infrastructure fault below.
  - Classification relies exclusively on facts directly observed by the trusted side, never on anything written by the session.
- **Infrastructure faults** are restricted strictly to stages outside the session's influence:
  - Before session container startup: `sim-<s>` fails to start, or the container device rejects `run`;
  - Unit or daemon unreachable (as defined above);
  - After all session processes have been killed: sealing fails, upstream `score.py` declares the ledger invalid, ledger read-back fails or mismatches `sha256`, or replay mismatches.
  - Handling: the plugin reruns the session once on a fresh container set (`infra_retries_per_session: 1`, capped at 2 total retries per evaluation), and failed-run measurements never enter Agent feedback.
  - If the retry also fails, the plugin raises `EvaluationExecutionError`: ordinary attempts record a broker `submit_error`; final holdout evaluation refuses to emit scores (`eval_broker.py:2062-2072`), and `result.json` explicitly records missing final measurement.
- **Trade-off**: Genuine infrastructure jitter occurring mid-session is charged to the session as a false 0. We accept this trade-off because it cannot be gamed; per-evaluation counts of "mid-session simulator failures" are recorded in receipts and broken out separately in V6 reports.

**Per-Session Outcome Classes** (platform's closed enum in `outcome_classes.py:34-37`, `:48-54`, `:89`; no new classes added)

| Condition (evaluated top-down; first match wins) | Class | Session Score |
|---|---|---|
| Mid-session simulator failure, bridge directory limit breach, or trajectory retrieval blocked by session's own artifacts (fault attribution rules above) | `error` | 0 |
| Sealed ledger is valid and has ≥ 1 accepted plate (including sessions that timed out after submitting plates; metadata additionally records `ended_by: timeout`) | `scored` | Upstream reward from sealed ledger |
| Zero accepted plates and session ran to the 3600 s limit | `timeout` | Upstream reward from sealed ledger (= 0) |
| Zero accepted plates and session container exited abnormally | `error` | Same (= 0) |
| Submitted ≥ 1 plate, all rejected | `rejected` | Same (= 0) |
| Zero plates submitted | `no_submission` | Same (= 0) |

**Run Layer: Agent Budget**
- 30 attempts (= submission count); tokens metered by the Driver metering proxy; wall-clock recorded as `wall_s`.
- Reuses the existing rule: when the budget is exhausted, return the best evaluated candidate seen so far (`main` commit `56757af6`).

Two **deliberate departures from open-loop**:
- No `infeasible_score: 120` is needed.
- Session timeout **does not discard measurements**; the ledger is sealed and scored as usual.

### 4.4 What the Agent Can See (D3 (1), Review Round 2 Item 5)

The platform exposes only two feedback channels to the Agent; the table below reflects actual platform behavior:

| Quantity | Channel | Reaches Agent? |
|---|---|---|
| Per-layout upstream reward | `measured_value` in per-task rows—the per-instance projection of the scored primary metric (`PER_TASK_ROW_FIELDS` in `eval_broker.py:162-163`) | Yes |
| Per-layout reference value | `record_value` in per-task rows = with-prior BO reward on that layout (V3(f)) | Yes |
| Whether each layout finished normally | `feasible` plus `note`. `note` is restricted to a single checker token (`scored`, `timeout`, `rejected`, `no_submission`, `error`), ≤ 128 chars, never a numeric side channel | Yes |
| Per-layout elapsed time | `seconds` | Yes |
| Evaluation-wide mean best ΔE and `targets_solved` | Projected to the Agent alongside the primary metric as declared public aggregate metrics (`eval_broker.py:3117-3131`, `public` defaults to `True`) | Yes, as a single aggregate number per evaluation |
| **Per-layout best ΔE** | No such field exists in per-task rows | **No**. Carrying it would require adding fields to `PER_TASK_ROW_FIELDS` (a platform change). Not proposed in this round, nor smuggled via `note` |
| Per-plate ledger | — | Withheld (D3 (1)) |

The earlier draft's promise of "per-task reward and ΔE" is **rewritten as**: per-layout feedback provides reward and reference value, while ΔE and solved-target counts are provided only as evaluation-wide aggregates.

### 4.5 P0 Probe Results (2026-11-19)

**Probe setup**:
- **Units**: `rjob-container` units, 0 GPUs, 4 CPUs / 16 GB, job prefix `aisle-cl-p0`, `--negative-tags` excluding node 2167.
- **Submission count**: 7 units actually submitted (`run4`–`run10`). The first three attempts (`run1`–`run3`) failed pre-submission without spawning jobs due to incorrect site-value lookup, a non-GPFS run directory, and missing login environment variables.
- **Cleanup**: Every unit was released by the driver upon completion and verified via `rjob get` as `STOPPED` with 0 active replicas.
- **Evidence location**: `{site:rsi_root}/scratch/claude-rsi-e8dc-aisle-closed-p0/run4…run10`. `run5` ran the full check suite; `run6`–`run10` focused specifically on DSH. Probe scripts are disposable and excluded from commits.

| # | Check | Result | Design Impact |
|---|---|---|---|
| 1 | Pull `{site:agent_runner_image}` in nested daemon | **Passed**:<br>• Pulled in ~30 s under `vfs`;<br>• Image runs as `root` and is the `full` target:<br>  – `/opt/harness/bin/claude` 2.1.306;<br>  – `node`;<br>  – `/usr/local/bin/dsh`;<br>  – Python 3.12.14;<br>  – `deepseek_harness` importable | Image carries its own `ENTRYPOINT` (`rsi-agent-runner`). Unless overridden, any command is rejected as CLI arguments and the container exits immediately (causing `run4` to fail across the board). `compute.container.run` **must** support setting `entrypoint`; added to P-H |
| 1′ | Platform capability path (`compute.container.run` with `network: none` and `container:<name>`) | Capability accepts both network modes, but hits the `ENTRYPOINT` issue above when running this image | Same as above |
| 2 | Service hostname resolution | **Passed**:<br>• `--add-host` on the joining container is rejected by Docker;<br>• **Attaching `--add-host` to the simulator container that owns the network namespace succeeds**: `/etc/hosts` inside the joining container sees `127.0.0.1 simulator`;<br>• `COLOR_SIM_URL=http://simulator:8000` works and `color_tool.py health` → `ready` (`run6`–`run10`) | URL can **match upstream verbatim**: add `--add-host simulator:127.0.0.1` to the simulator container and set `COLOR_SIM_URL=http://simulator:8000` in the session. V2 Deviation (3) is eliminated; `add_hosts` added to P-H |
| 3 | Leakage paths 1, 3, 4, 5, 8 | **Passed**:<br>• Session container has only `lo` and an empty routing table;<br>• `/proc` shows only session processes, never the simulator process;<br>• Full-disk search finds no `model_trees.json`, `ledger.json`, `*.joblib`, or `/control/token`;<br>• No Docker socket;<br>• Outbound connections fail with `Network is unreachable` and DNS fails | None |
| 3′ | Row 12: Disk-fill resilience | **Passed**:<br>• Filled both `/work` (1 GB) and `/tmp` (256 MB) to `ENOSPC`;<br>• Rootfs and `/app` remained read-only;<br>• Unit host disk did not lose 1.25 GB;<br>• Subsequent `propose` calls were accepted and persisted to the ledger normally | None |
| 3″ | Row 11: Connection flood | **Partial**:<br>• Session process `nofile` cap of 1024 limited open sockets to 1021 out of 2000 attempted;<br>• During the flood, the service dropped new connections (`RemoteDisconnected`);<br>• `pids_limit: 128` was exhausted on `sim`, causing trusted `docker exec` into `sim` to fail (`procReady not received`);<br>• Neither unmodified upstream `server.py` nor hardened `server.py` **crashed or OOMed**—both recovered within 1.5 s once the flood stopped;<br>• Availability *during* the flood was not measured cleanly because the probe client shared the flooder's FD table and hit `EMFILE` first | While alive, a session can temporarily starve the service, yet cannot kill it. Once the session stops, the service recovers and sealing proceeds normally. Hence §4.3's fault attribution rule is both necessary and sufficient.<br>Two additional points:<br>• Trusted `exec` against `sim` must wait until session processes are terminated (already ordered this way in §4.1);<br>• Add `ulimits` to P-H to set `nofile` explicitly on session containers |
| 4 | Run one DSH turn inside a `network: none` container and invoke `color_tool.py` inside a tool subprocess | **Passed** (`run7`–`run10`):<br>• DSH completed a full turn over a scripted loopback model inside the `network: none` session container;<br>• Model-issued `bash` tool call succeeded once `DSH_PERMISSION_MODE=danger-full-access` was set, returning `ready` from `color_tool.py health` and `URL=http://simulator:8000`, confirming `COLOR_SIM_URL` propagates into tool subprocesses;<br>• Without that variable, DSH defaults to requiring a `workspace-write` sandbox and denies tool execution (`run8`, `run9`). Although Landlock ABI 1 (permitted by Docker 29.1.3 default seccomp) and `/opt/harness/bin/bwrap` are present, DSH still concludes no usable sandbox backend is available;<br>• `/work` `tmpfs` defaulted to `noexec`, preventing DSH's extracted native addon `koffi.node` from loading; switching to `exec` fixed it (`run6` → `run7`) | • Session `/work` `tmpfs` must carry `exec`, so P-H's `tmpfs` support must allow mount options;<br>• Set `DSH_PERMISSION_MODE=danger-full-access` for DSH: existing AISLE run configs already set this (e.g., `aisle_color_4targets_openloop_configured.json:42`), relying on the container itself as the security boundary—consistent with the platform's Codex work-lease setup (`engines.py:774-779`). Not a new policy decision |
| 4′ | Shared-file relay | **Partial**:<br>• Relay starts cleanly inside a `network: none` container and enforces single-operation filtering;<br>• Because the standalone probe had no Host-side bridge running, requests returned `bridge_write_failed` (or timed out) as expected;<br>• Full end-to-end path (Host-side bridge + metering proxy) was not exercised here | Host-side bridge is existing platform code independent of container network topology. End-to-end verification happens during V3's first live session; Review Round 2 Item 8's "unproven" caveat remains until then |
| 5 | Request path used by Claude Code | Claude Code 2.1.306 sends `POST /v1/messages?beta=true`, defaulting to model `claude-opus-5-5` when unspecified | Both the shared-file relay (`driver_file_bridge.py:156-157`) and the Host-side bridge (`:314`) require **exact string equality** on the path, rejecting query-string requests with HTTP 404; by contrast, the TCP proxy compares `urlsplit(...).path` (`driver_proxy.py:148`) and has no issue. Consequently, D4 (2) first requires stripping query strings during path comparison in both relay and bridge (**Platform**); see §6 for updated estimate |
| 6 | Sealing and scoring | **Passed**:<br>• Replayed both plates of the upstream reference solution into the ledger across the full container pair;<br>• Service stayed online after stopping the session container;<br>• `verify` container joined the simulator's network namespace and scored via upstream `score.py --seal-url`: `valid: true`, **reward 0.9975**, 4/4 solved, matching upstream oracle (the ledger also held one extra plate submitted during the disk-fill test, which did not affect the score);<br>• After sealing, `propose` returned `trial sealed for verification` | V3(a) has already passed once across the full container topology |
| 7 | Idle egress sampling | **Passed**: Sampled the container pair's private network namespace for 5 minutes (1176 samples), recording **0** external endpoints.<br>As a control, simultaneous 60 s sampling of the unit host's network namespace detected 1 non-Driver endpoint (`<unit-host-cluster-ip>:8060` in `TIME_WAIT`)—the exact class of false positive seen in open-loop | Premise for D6 = `fail` is confirmed |
| 8 | Resource footprint | Idle `sim` used 36 MiB and 1 PID; `agent` used 98 MiB | 2 GB memory allocation for `sim` gives ample headroom; `pids_limit: 128` validated under flood |

**Final P-H Parameter Checklist**:
- Extend `compute.container.run` with:
  - `entrypoint`;
  - `add_hosts`;
  - `read_only_rootfs`;
  - `tmpfs`, supporting sizes and mount options (including `exec`);
  - `ulimits`;
  - `cap_drop`;
  - `no_new_privileges`;
  - `user`.
- Effort updated from 1 person-day to **1.5 person-days**.

### 4.6 Staging Files Into Read-Only Containers (P0c, 2026-11-19)

**Problem** (raised by the coordinator session while reviewing P-H): Step 1 sets `read_only_rootfs` on `sim`, yet the earlier draft spoke of "copying in" files. Moby rejects `docker cp` onto a read-only root filesystem, and `tmpfs` mounts are invisible and unwritable to `docker cp` from the host side.

**Probe**:
- Two units: `run11` tested both raw Docker CLI behavior and the platform capability layer; `run12` reran the capability layer cleanly. Both used 0 GPUs, 4 CPUs, excluded node 2167, were released afterward, and confirmed `STOPPED` via `rjob get`.
- Why `run11`'s capability check initially tripped: the probe script supplied a placeholder token that was not 64 hex characters, causing upstream `server.py` to exit immediately at startup (`:403-404`). Fixing the probe script to pass a real 64-hex token passed cleanly in `run12`.

**Raw Docker Layer** (`run11`):

| Approach | Outcome |
|---|---|
| Running read-only container, `docker cp` to rootfs path | Rejected: `container rootfs is marked read-only` |
| Running read-only container, `docker cp` to `tmpfs` path | Also rejected, and no file appears inside the container |
| (b) `docker cp` after `docker create --read-only` but before `start` | Rejected on rootfs paths; `tmpfs` paths fail with `Could not find the file /control` |
| (b) Create writable container first, `docker cp`, then switch to read-only | `cp` succeeds, but `docker update` has no `--read-only` flag (`unknown flag`)—**cannot be switched back to read-only** |
| User 65534 writing to `mode=0700` `tmpfs` | **Rejected** (`tmpfs` is owned by `root`) |
| User 65534 writing to `mode=1777` `tmpfs` | Succeeds |
| User 65534 writing to `uid=65534,gid=65534,mode=0700` `tmpfs` | Succeeds (Docker passes `uid`/`gid` mount options straight through; not currently exposed by P-H) |
| `root` with `cap_drop: ALL` writing to `mode=0700` `tmpfs` | Succeeds (mount owner is `root`, so `DAC_OVERRIDE` is not needed) |
| User 65534 reading `root`-owned `0664` files via read-only bind mount | Read succeeds; write denied |

**Capability Layer** (`run12`, strictly via `compute.container.run/exec/remove` exercising P-H's new parameters):

| Variant | Outcome |
|---|---|
| A1: `root`, `cap_drop: ALL`, `tmpfs` `0700`, all files written via `stdin` | Passed |
| A2: user `65534`, `tmpfs` `1777`, all files written via `stdin` | Passed |
| C: user `65534`, service files via read-only bind mount, token via `stdin` | Passed |

All three variants confirmed:
- All 5 service files plus the seal token were staged intact;
- Once the service started, `color_tool.py health` from inside the session container returned `ready`;
- Neither `/control` nor `/opt/svc` was visible inside the session container;
- Live inspection inside `sim` confirmed every new P-H parameter took effect on the real daemon:
  - `nofile` = 4096;
  - `CapEff` = 0;
  - `NoNewPrivs` = 1;
  - Read-only root filesystem;
  - `--user` enforced.

The four P-H flags previously deferred to V3 live verification (`--ulimit`, `--user`, `--cap-drop`, `--security-opt`) have now all passed against a real daemon.

**Decision: Select (a)—stage all files into `tmpfs` via `exec` `stdin`.** `sim` uses Variant A2 (user `65534`, `tmpfs` `1777`).
- **Why not (b)**: A writable container cannot be flipped back to read-only afterward, and `docker cp` before `start` on a read-only container is rejected by Moby.
- **Why not (c)**: Any bind mount requires a source path already present on the unit filesystem. A plugin has only two ways to make files appear on a unit:
  - Backend `host_data_dirs`: shared GPFS directories mounted into **every** unit of that backend, where scheduler mounts themselves are read-write and rely solely on POSIX file permissions (`rjob_container.py:28-33`);
  - The session's own relay bridge directory.

  Because the tree dump represents hidden simulator weights, staging it in a GPFS directory mounted across every unit would needlessly widen the exposure surface—whereas piping 2.2 MB over `stdin` works effortlessly without touching shared storage.
- **Relationship to the "no bind mounts" rule**:
  - Refined precisely as: secrets and hidden evaluation assets (tree dump, seal token, scoring code) **never traverse a bind mount**;
  - Session inputs (`color_tool.py`, layout `input.json`, candidate harness) are already public to the session, yet we stage them via `stdin` too so both containers follow a single uniform mechanism;
  - The sole remaining bind mount is the relay bridge directory, which is inherent to the shared-file relay design and already treated by the Host as an untrusted read-write peer directory (`driver_file_bridge.py:1-20`).
- **Why `1777` + non-root rather than `root`**: Both work. Running as non-root ensures that even if the service process were compromised, the attacker lands as capability-free `nobody`. `1777` widens permissions only to other UIDs *inside the same container*, where the service is the sole running user. Should `0700` ever be desired later, exposing `uid`/`gid` mount options on P-H's `tmpfs` parameter is already supported by Docker; omitted in this round.
- **Costs**:
  - The service startup command waits for `/control/ready` (implemented in the package's launcher script);
  - The 2.2 MB tree dump counts against `sim`'s RAM allocation (negligible against 2 GB);
  - `input_text` on `compute.container.exec` is marked `x-scp-sensitive` in the capability schema, logging only digests in execution records so the seal token never leaks into logs.

### 4.7 Revision 6: Trajectories, Ledgers, Bridge Directory, and Worker Module (P0d, 2026-11-19)

**Issues raised by the coordinator session when reviewing Revision 5**:
1. **High**: Session trajectories live on `/work` `tmpfs` (working directory, native DSH traces, answers), which disappears upon `docker stop` and cannot be copied via `docker cp`. Step 4's original "stop container, then retrieve trajectory" sequence is impossible.
2. **Medium**: Similarly, the sealed ledger lives on `sim`'s `/data` `tmpfs` and must be read out prior to stopping `sim` and verified against the `sha256` recorded at seal time.
3. **Medium**: The relay bridge directory is a read-write GPFS bind mount with no size ceiling.
4. **Medium**: Without a platform runtime mount, the session container cannot import `dsh_harness_worker` or `harness_session_evidence`, because they live in plugin package `multivac-rsi-evals-harness-support` rather than the `agent-runner` wheel.

**Probe**:
- `run13`: one `rjob-container` unit, 0 GPUs, 4 CPUs, `--negative-tags` excluding node 2167.
- Exercised existing capabilities `compute.container.run/exec/copy_in/remove` (with raw Docker CLI inside the unit used only to test volume option (b)).
- Released by the driver upon completion and verified `STOPPED` via `rjob get` (scheduled on node 1799, not 2167).

**Issue 1: Select (a)—tar as `root` via `exec` and stream back over `stdout` before stopping the container; guarantee `exec` availability by dropping the session to non-root.**

| Check | Result |
|---|---|
| Session identity | UID `2100001`, `CapEff` 0, `CapBnd` `0xe2`, `NoNewPrivs` 1, `Max processes` 384 |
| Session fork bomb until refusal | Hit `EAGAIN` after 381 children; 387 total processes in container |
| Concurrent `root` `exec` | **Succeeded** (1.3 s), listing active process count |
| Concurrent trajectory retrieval | **Succeeded**: 5,075,654-byte `tar.gz` in 5.05 s, 2180 members, extracted trajectory `sha256` matched what the session recorded |
| `root` `exec` running `kill -KILL -1` | Succeeded; PID 1 survived and `/control/exit` recorded session exit code 137. **Correction (Revision 7)**: PID 1 in this probe was `sh -c … exec sleep 1200` (i.e., `sleep`), not the full wrapper script. Thus this row proves only that `kill -KILL -1` spares PID 1; the production wrapper (starting relay, dropping privileges for session, waiting, reaping orphans) had neither been written nor probed yet |
| Repeat retrieval post-kill | Succeeded with identical contents (5.87 s) |
| **Counterexample**: session running same fork bomb as `root` | Trusted `exec` failed with `procReady not received`, matching P0 Item 3″ |

- **Why not (b)** (quota-bounded persistent volumes surviving container stop)—both volume mechanisms were tested live on the unit:
  - **`tmpfs` Docker volume**: Data vanished as soon as the container exited (`docker cp` reported `Could not find the file`, and a subsequent container mounting the same volume saw an empty directory).
  - **`ext4` loopback volume**: Docker's `local` volume driver refuses to set up loop devices automatically (`loop: block device required`). Using it would require trusted `losetup` on the unit first—yet `/dev/loop*` inside a privileged unit is **shared node-wide**, risking contention over global kernel loop devices on multi-tenant nodes.
  - Both options would also require adding volume lifecycle methods to `compute.container.*`, expanding platform surface area.
- **Option (a) needs zero new platform capabilities**: `exec` + `stdout` suffices. The overhead is base64 encoding (~85 MB of `stdout` at the 64 MiB compressed cap), easily handled by the controller since each unit runs only one session at a time.
- **Orphan reaping note**: Once forked children are killed, their orphaned processes are reparented to PID 1. Because PID 1 in the probe was `sleep`, 386 zombie processes remained in the process table occupying `pids`. The production PID 1 wrapper must continuously `wait()`/reap orphans (§4.1 Step 2)—though even un-reaped zombies did not block retrieval because `root`'s 128-slot headroom remained intact.
- **Caveat on `exec` into `sim` during the fork+flood test**: Although `exec` into `sim` succeeded during `run13`, it does not overturn P0 Item 3″—because the session's fork bomb exhausted UID `S`'s `nproc`, likely starving the flood script's own reconnect threads mid-run (flood client stats were not logged in `run13`). P0 Item 3″ already proved an active flood can block `exec` into `sim`. Hence the design never relies on `exec`ing into `sim` during a live session: always kill session processes first, then touch `sim`.

**Issue 2: Read back ledger via `exec` and verify byte-exact `sha256` match against verifier diagnostics.**
- The verifier container scored in seal mode via upstream `score.py`, emitting `ledger_sealed: true` and `ledger_sha256: d1fe4c2a…1662a` in `diagnostics.json`.
- Running `base64 -w0 /data/ledger.json` inside `sim` via `exec` returned 2077 bytes owned by `65534` with identical `sha256` `d1fe4c2a…1662a`, `sealed: true`, and 1 event.
- Byte-for-byte equality holds by design because `server.py` persists `canonical_json(state)` using the exact serialization settings of `score.py`'s `canonical_sha256`. Enforced as a hard assertion in §4.1 Step 6 and §4.3.

**Issue 3: Bridge directory—inaccessible to the session, swept and bounded on the Host.**

| Check | Result |
|---|---|
| Unit visibility of GPFS parent bridge directory | Visible at the exact same path as Host (`host_data_dirs`), preserving numeric UID `10250` |
| Relay running as Host UID writing into `0700` private bridge directory | Succeeded; files created `0600` owned by `10250`, readable by Host |
| Session (UID `S`) listing or writing into private bridge directory | Denied with `Permission denied` |
| Container `root` writing into private bridge directory | Succeeded with owner `0` (no `root_squash`); acceptable because only trusted code runs as `root` inside the container |
| Control: session writing into legacy `0777` bridge directory | Wrote an 8 MB junk file and a subdirectory straight onto GPFS, visible to Host—demonstrating Issue 3 |

- **Change 1 (Platform, committed in `92dc03b0`)**: `SharedFileDriverBridge` sweeps the bridge directory at the start of every poll cycle.
  - Breaching any bound triggers a limit violation:
    - `max_files`: 64 entries;
    - `max_bytes`: 256 MiB;
    - Any request file larger than the 32 MiB envelope cap;
    - Presence of any unexpected subdirectory.
  - Upon violation: stops serving, records `limit_breach`, invokes `on_limit` once, and `budgeted_endpoint` logs `driver_bridge_limit`.
  - Bounds concurrent upstream requests to `max_in_flight` = 8, leaving additional files queued in `requests/` rather than spawning one Host thread per file.
  - Adds `private` mode (`0700` directory permissions; default remains `0777`).
  - **Revision 7 correction**: The claim at the time that "OSWorld and WildClawBench behavior is unchanged" was false—those limits were initially enabled by default across all `budgeted_endpoint` callers. Limits have since been made strictly opt-in per run (`bridge_limits`); omitting them enforces zero limits, preserving pre-change behavior byte for byte, while this closed-loop plugin opts in explicitly (§4.8).
  - Tests: `tests/test_driver_file_bridge_limits.py`.
- **Change 2 (Plugin)**: This plugin passes `private_bridge=True`, running the relay under the Host's UID and the session under UID `S`.
- **Fault attribution**: Bridge directory limit breaches are attributed to the session (§4.3).
- **Why not GPFS quotas**: GPFS quotas apply per fileset or per user—neither is configurable by us, and user quotas are shared across colleagues in the same group. Poll-cycle accounting plus hard stop gives a self-contained boundary enforceable entirely in user space (at 20 ms per poll and ~1 GB/s GPFS throughput, single-cycle overshoot is at most ~20 MB).

**Issue 4: Stage worker module into `tmpfs` via `stdin` without modifying the runner image.**
- Three files written to `/opt/worker/multivac_rsi_evals_harness_support/` with `PYTHONPATH=/opt/worker`.
- Live test as UID `S`:
  - Importing `…dsh_harness_worker`, `…harness_session_evidence`, `multivac_rsi.runner.engines.DshHarness`, `multivac_rsi.self_iteration.validate_harness`, and `multivac_rsi.runner.trace_evidence._decode` all succeeded;
  - `python -m multivac_rsi_evals_harness_support.dsh_harness_worker --warm` returned `{"warm": true}`, cleanly initializing the DSH runtime under `HOME=/work` (`exec` `tmpfs`);
  - Zero `__pycache__` files were created under `/opt/worker` (which UID `S` cannot write to anyway).
- Avoids baking the plugin into the runner image, which would require coordinator approval for an image rebuild.

**Residual probe artifacts** (inventoried only, left untouched):
- `run13` scratch directory (21 MB):
  - `bridges/open/junk.bin` (8 MB) and empty directory `bridges/open/requests/x`;
  - Two small files under `bridges/private/requests/`;
  - Two retrieved `tar.gz` archives (5 MB each);
  - `stage/`.
- Cached bytecode inside open-loop source directories (noted in package development records; filenames verified in Revision 7): `checker/__pycache__/score.cpython-312.pyc` under the practice source directory and `checker/__pycache__/score.cpython-310.pyc` under the open-loop source directory. Neither is listed in `SHA256SUMS`, so pinned digests are unaffected; left untouched.

### 4.8 Revision 7: Bridge Accounting, Relay Process Share, and Archive Extraction Rules (P0e, 2026-11-19)

**Issues raised by the coordinator session when reviewing Revision 6** (3 High, 5 Medium, 4 Low; line numbers refer to `driver_file_bridge.py` at `1f66dc8d`):

| # | Issue | Verification |
|---|---|---|
| 1 High | Directory accounting itself silently kills the bridge under normal traffic (reproduced 3/6 times by reviewer): when a file is renamed or unlinked between `scandir` and `entry.stat()`, `FileNotFoundError` escapes into `_serve`'s `except OSError: break`—emitting no `limit_breach`, no callback, and no log line, causing every subsequent request to time out | **Confirmed**; regression introduced by `92dc03b0` |
| 2 High | PID headroom does not hold against the relay: `pids_limit` counts threads container-wide, and the relay is a thread-per-connection `ThreadingHTTPServer` with no socket timeout. Beyond its 384 processes, the session can exhaust remaining PIDs by holding half-open connections to the relay | **Confirmed**; see P0e measurements below |
| 3 High | Trajectory size cap checks only compressed bytes: decompression can amplify arbitrarily, with no rules on member count, symlinks, hardlinks, device nodes, absolute paths, or `..` traversal | **Confirmed** |
| 4 Medium | Breaching limits neither halts relay writes nor drains claims: the relay keeps writing requests, already-claimed requests still go upstream, the log entry is written *after* the callback, and plugin wiring from `on_limit` to session scoring does not yet exist even though the design spoke of it in the present tense | **Confirmed** |
| 5 Medium | Legitimate traffic can trip limits too: after a relay 504 or kill, late responses sit forever in `responses/` counting against 256 MiB; moreover, Host-written responses should never count against the session's quota. §4.3's claim that "only the relay writes there" was inaccurate | **Confirmed** |
| 6 Medium | "OSWorld/WildClawBench behavior is unchanged" was false: 64 files / 256 MiB / 8 in-flight were active defaults applied to every `budgeted_endpoint` caller | **Confirmed** |
| 7 Medium | In-flight cap + FIFOs: `_safe_file` ran `lstat` followed by a blocking `open`, allowing 8 FIFOs to wedge all worker slots permanently | **Confirmed** |
| 8 Medium | `run13` table described PID 1 survival as if the wrapper existed, whereas PID 1 in `run13` was `sleep` (evidenced by the 386 un-reaped zombies) | **Confirmed** |
| 9–12 Low | Worker output is written by the session's UID, so nothing derived from trajectories carries provenance integrity; relay should start under `python -I`; nothing in `src` inspected `package_kind`; `check_sums` ignored unexpected extra files; `max_abs_diff` in `equivalence.json` is self-reported | **All confirmed** |

**Code Fixes** (committed separately across platform and task package):
- **`70fc58b2` (Platform)**:
  - Per-entry `ENOENT` tolerance during directory sweeps: entries that disappeared mid-sweep occupy nothing and are skipped (Issue 1). Genuine inability to read the bridge directory is recorded as an explicit stop with `reason: bridge_unreadable`, `fault: bridge` instead of exiting silently;
  - Made limits **strictly opt-in per run**: `budgeted_endpoint(bridge_limits=...)` imposes zero limits and performs zero counting when omitted, preserving OSWorld and WildClawBench behavior byte for byte (Issue 6);
  - Counts only consumer-side files; Host-written responses are excluded, and uncollected orphan responses expire after `response_ttl_s` (Issue 5);
  - Once stopped, already-claimed requests are aborted before going upstream; stopping writes `stopped.json` first so the relay immediately returns HTTP 503 instead of hanging until timeout; log records are emitted *before* invoking callbacks so callback exceptions or missing loggers never drop the event (Issue 4);
  - `_safe_file` opens with `O_NONBLOCK | O_NOFOLLOW` and inspects `fstat`, rejecting FIFOs immediately without blocking slots (Issue 7);
  - Relay self-throttling: max 32 concurrent connections and 30 s per-request read timeout, closing excess connections without spawning threads (Issue 2);
  - Tests: `tests/test_driver_file_bridge_limits.py` covering sweep races, callback exceptions, missing loggers, orphan responses, FIFOs, symlinks, `claims/` breaches, and zero limits for callers that do not opt in.
- **`31fb2559` (Platform)**: `load_task_package` rejects `package_kind: draft` (Issue 10).
- **`bcd398b0` (Task package)**: `check_sums` requires every file under `checker/` and `instances/` to appear in `SHA256SUMS`; documents explicitly in script output and records that `max_abs_diff` is self-reported by the equivalence run; updates both runners to launch the relay with `python3 -I` (Issues 9, 11).

**Probe P0e (`run15`)**: One `rjob-container` unit, 0 GPUs, 4 CPUs, `--negative-tags` excluding node 2167, released by the driver afterward. Two session containers ran back-to-back under the exact same attack workload, differing solely in relay `max_connections`:

| Metric | Throttled Arm (`max_connections` = 32) | Unthrottled Control (`512`, effectively unbounded) |
|---|---|---|
| Relay identity & invocation | UID `10250` (Host UID), `python3 -I`, `/health` → 200 | Same |
| Half-open connections held by session | Steady 512 (replenished whenever 30 s timeout closed sockets; 1536 total connects) | Steady 512 |
| Session processes | Forked to 381 until `EAGAIN`, UID `2100001` | Same |
| Relay task/thread count | 8 → 33 (= 32 connections + main thread), **hard ceiling** | Reached 85 and threw `RuntimeError: can't start new thread` |
| Total tasks in container | 397 → 422 (`pids_limit` = 512) | 474 (same ceiling) |
| Trusted `exec` launching Python during flood | **Succeeded on both trials** (2.0–2.9 s) | **Failed twice on first measurement**: `procReady not received`; succeeded 45 s later (5.0 s) |
| Trusted `exec` launching `sh` during flood | Succeeded (1.4 s) | Succeeded (1.4 s)—showing 1–2 lightweight forks can still squeeze in, so `exec` viability must be tested at realistic Python workload weight rather than `echo` |
| Trajectory retrieval during flood | **Succeeded**: 2,001,273 bytes in 5.2 s, 14 members, `sha256` matched session record | Succeeded on that attempt (4.2 s), right after Python `exec` had just failed moments earlier |
| Repeat retrieval after `kill -KILL -1` | Succeeded: 2,001,293 bytes in 4.6 s, `sha256` matched; session exit code 137 | Succeeded (4.3 s) |
| Remaining processes post-`kill -KILL -1` | 252 (all zombies; PID 1 was `sleep`, non-reaping) | 388 |
| Session's own legitimate relay request | Returned 504 in 5.03 s when slots were free (expected with no Host bridge running); closed immediately (`RemoteDisconnected`, 0.01 s) when session saturated its own 32 slots | Returned 504 in 5.03 s |

- **Conclusion**: The relay's two bounds pin its footprint to at most 33 tasks, converting nominal 128-PID headroom into ~90 real free task slots and allowing both `kill` and trajectory retrieval to succeed consistently under maximum simultaneous fork + connection floods. The unthrottled control proves the threat was real: relay tasks climbed to 85 (474 container tasks total) and trusted Python `exec` became **intermittent**—failing twice before succeeding 45 s later. Because "sometimes retrieves trajectories" is unacceptable, relay throttling is mandatory rather than merely an optimization.
- **Candor note**: Even in the unthrottled control, final trajectory retrieval happened to succeed (`tar | head | base64` squeezed into the remaining ~38 PIDs while Python startup had failed). With higher connection counts or heavier relay threads, retrieval itself would tip into failure; hence our verdict rests on "trusted workload execution already failed once," not "retrieval got lucky at the end."
- **Trade-off**: If a session saturates all 32 relay slots with half-open sockets, its own legitimate model calls get rejected—a self-inflicted penalty yielding zero advantage (§4.3) while leaving the trusted side unharmed.
- **Still unprobed**: The production PID 1 wrapper script. Both `run13` and `run15` used `sleep` as PID 1, so the four wrapper duties (starting relay, dropping privileges for the session, waiting for completion, and reaping orphans) exist only in design; the 252 lingering zombies after `kill -KILL -1` directly demonstrate why orphan reaping is required. The wrapper must ship with dedicated tests when the plugin is implemented.
- **Provenance of session trajectories (Issue 9)**: Because worker outputs, answers, and native traces are written under the session's UID, the session can tamper with them arbitrarily. Accordingly, scoring trusts **only** the sealed ledger (§4.3 verification chain); trajectories are retained solely for V1/V6 archival completeness and human inspection, never consulted for scoring or treated as authoritative evidence anywhere in this design.

**Residual probe artifacts** (inventoried only, left untouched): `run15` scratch directory (~8 MB: two bridge directories, four retrieved `tar.gz` archives, `stage/`).

### 4.9 Revision 8: Relay Deadlines and Opt-In Limits (Review Round 3, 2026-11-19)

Coordinator session re-review of `224a6f2a`: Revision 7's High 1, Medium 5, Medium 7, and two Low items were independently reproduced as fixed (sweep race failures dropped from 5/6 runs to 0/6 while serving 79–151 requests per run; legitimate requests completed in 0.04 s behind 8 FIFOs). Six new findings were identified and all six have been fixed:

| # | Issue | Fix |
|---|---|---|
| N1 Medium | `read_deadline_s` was not a true deadline: a socket timeout resets on every byte received, and `read_body` checked elapsed time only between 64 KiB chunks. A trickle client sending 1 byte/s held a worker thread for > 8 s under a 2 s "deadline" on headers or body alike, allowing 32 trickle connections to tie up every relay slot | Replaced with a per-connection absolute deadline: connection acceptance starts a timer that calls `shutdown(SHUT_RD)` upon expiry regardless of what read call is blocked; the timer is canceled as soon as the full request is read (waiting for the Host response does not count against read deadline). Socket timeout remains as a per-`recv` fallback |
| N2 Medium | Relay behavior was not byte-identical for existing `main` consumers: OSWorld and WildClawBench inherited the 32-connection cap, two timeouts, and `stopped.json` check through `relay_config` defaults | Made relay limits opt-in per run (`relay_config(limits=...)`; omitting it imposes zero limits, matching pre-limit behavior verbatim); only this closed-loop plugin's private bridge opts in. Added a test pinning the exact default config keys |
| N3 Medium | Connection #33 was closed silently with no HTTP response and no log entry, leaving a legitimate `/health` probe with a bare connection reset | Over-limit connections now receive HTTP 503 (with `Retry-After` and `relay_busy`) before closing, and rejection counts are logged with 5 s rate limiting |
| N4 Low | Symlinked request files produced 502 `driver_upstream_failed` because `O_NOFOLLOW`'s `OSError` fell into the generic handler, letting `0777` bridge consumers forge "upstream failure" log lines | Any unopenable request file is now classified as a 400 client rejection (`on_rejection`) rather than entering the upstream-failure branch |
| N5 Low | Four edge cases: `on_limit` skipped if `journal.append` raised; late responses after bridge stop lingered until `close()`; requests claimed in the same cycle as a breach still went upstream; `close()` coinciding with a slow poll logged a spurious `driver_bridge_stopped` | Wrapped `on_limit` in `finally`; added a post-stop drain loop purging responses with zero TTL; check/record breaches before dispatching workers so same-cycle claims receive HTTP 409; exit cleanly without logging a stop when `close()` is already set |
| N6 Low | `bridge.stopped` was not exposed to callers | Exposed `BudgetedEndpoint.bridge_stopped` (callable getter) so plugin scoring can query stop state directly without relying solely on having caught `on_limit` |
| Additional | `package_kind` used exact case-sensitive matching, letting `Draft` slip through | Normalized `package_kind` by stripping whitespace, folding case, and rejecting any unrecognized kind outright (instead of defaulting unknown values to `task`) |

**What remains pending (recorded candidly)**:
- Revision 7 High 3 (streaming tar extraction rules) still exists only in design (§4.1 Step 4) and will be implemented inside the plugin's retrieval step;
- Medium 4's plugin-side wiring (`on_limit` / `bridge_stopped` → scoring the session 0) does not yet exist, as explicitly noted in §4.3;
- Low 11's `max_abs_diff` remains self-reported by the equivalence run with internal consistency checks (documented in package development records);
- Unit tests exercising a genuine second UID require `root` and are skipped under unprivileged test runs (documented inline); live proof comes from P0d and P0e on 0-GPU cluster units.

**Tests**: `tests/test_driver_file_bridge_relay.py` adds four tests—1-byte/s trickle client terminated at deadline, over-limit connection receiving HTTP 503 with throttled logging, unthrottled relay holding 12 concurrent connections without reading `stopped.json`, and limit-enabled relay returning immediate HTTP 503 on a stopped bridge; `tests/test_driver_file_bridge_limits.py` adds symlink → 400 classification, no upstream dispatch on breach cycle, zero directory growth post-stop, `close()` not logged as unexpected stop, `bridge_stopped` accessor check, and source-level verification that OSWorld and WildClawBench opt into zero limits.

## 5. Acceptance Criteria: What Counts as "Successful Decomposition"

**Successful decomposition = V1–V5 all pass**, with both V4-M and V4-Q serving as hard gates. V6 evaluates the self-iteration run itself and is judged separately.

| ID | Criterion | How Verified | Requires Run? |
|---|---|---|---|
| **V1: Entry-point closure** | Submit closed-loop config via `python -m multivac_rsi.inbound submit --config FILE`, observe state via `status`, and retrieve `result.json` (`multivac_rsi.run_result.v1`) via `fetch` upon completion. Required fields: verdict; candidate with `digest_verified: true`; artifact kind; holdout candidate-vs-baseline scores (`validation` and `test`); acceptance rationale; `known_gameable_surface`; `practice` carry-over scan; native Agent trajectory retention status; `measurement` block | Field-by-field inspection of `result.json` | Runs alongside R1 |
| **V2: Item-by-item protocol fidelity** | Tabulate every item in §1 as "Upstream value / Our value / Evidence"; every row must be either "Equal" or "Listed known deviation" with no third category. Known deviations declared upfront:<br>(1) Predictor replaced by tree dump (backed by `equivalence.json`) and ΔE replaced by stdlib CIEDE2000;<br>(2) Service transport hardened with header read timeouts and in-flight connection cap;<br>(3) ~~Simulator URL~~: P0 proved `--add-host` on the simulator container preserves `http://simulator:8000` verbatim—deviation eliminated;<br>(4) Session container memory cap is 2 GB process RAM + 1 GB `tmpfs`;<br>(5) Image omits upstream's `apt` layer;<br>(6) Multi-layout dataset splits;<br>~~(7) Session container running as `root`~~: eliminated in Revision 6 as sessions run under non-root UID `S` (§4.1 Step 2); upstream uses named user `agent` while we use a high numeric UID, recorded as "Equivalent" rather than "Equal."<br>Kernel-enforced egress, `/app` paths, 2 CPUs, two-container topology, and seal-mode scoring are all "Equal" | Documentation table + unit tests asserting every parameter | No GPU needed |
| **V3: Bit-accurate service reproduction** | (a)–(f) all pass | (a)(b)(d) run locally against `service/server.py`; (c)(e)(f) run through real container pairs | No GPU needed |
| V3 (a) | Two oracle plates written into a ledger via **our service** and scored **byte-for-byte by upstream `score.py`**: `reward = 0.9975`, diagnostics matching upstream | | |
| V3 (b) | Three public upstream agent trajectories replayed plate-by-plate through our service: rewards `0.955` / `0.89` / `0.955`, matching per-target best ΔE (within `1e-6`) and first-success plate indices | | |
| V3 (c) | Upstream `bo.py` running **inside the session container** as client: with-prior seeds 0/1/2 → `0.9525` / `0.9475` / `0.9725` using 12 / 9 / 6 plates; without-prior → `0.21` / `0.2225` / `0`, each using 20 plates | | |
| V3 (d) | Edge cases and integrity—all of the following must pass:<br>• Empty ledger scores reward 0 and is valid;<br>• Invalid plate deducts budget without measuring;<br>• Plate 21 returns HTTP 409 without recording;<br>• Post-seal `propose` returns HTTP 409;<br>• **Forgery test**: inject a self-consistent forged ledger (`observed_lab` = target), verify upstream `--history` gives it `1.0`, and confirm `replay-<s>` rejects it as mismatched;<br>• Mismatched `dump_sha256` or ledger `sha256` triggers infrastructure-fault classification;<br>• Maximum absolute difference in `equivalence.json` ≤ `1e-9` | | |
| V3 (e) | Test Rows 1–16 of §4.1's leakage & disruption table individually; on Rows 11, 12, and 14 additionally assert "session-attributed" classification (score 0, `error`, no retry); on Row 13 assert successful trajectory retrieval under fork flood plus "session-attributed" classification when exceeding 64 MiB (and Row 15/16 bounds) | | |
| V3 (f) | Run with-prior BO (≥ 3 seeds) across `validation` and `test` layouts to obtain matching reference scores as per-task `record_value` | | |
| **V3 (f)′: Promotion threshold noise** (Review Round 2 Item 6) | `min_delta` is no longer calibrated from BO seed spread. Instead, repeat `gen0` harness **3 times** on `validation` during R0 and measure the spread of the 3 mean `upstream_reward` scores; per checklist 0.10, set `min_delta` ≈ 2 × that noise | Read from R0 receipts | Inside R0 |
| **V4-M: Model-free closed-loop gate (Hard)** | Identical workload to V3(c), but executed across the **complete platform path**: plugin, container pairs, `COLOR_SIM_URL`, seal-mode scoring, independent replay, and artifact retrieval. Because every BO plate depends on the prior plate's readings, bit-exact reproduction of upstream scores and plate counts proves the "read back → decide → re-measure" loop closes end-to-end on the platform | Requires bit-exact equality | No GPU needed |
| **V4-Q: Reference harness closed-loop gate (Hard)** | `gen0` harness × Qwen3.8-27B running three session groups over the closed-loop channel:<br>• Upstream layout (`dev`, **used strictly for acceptance**, excluded from feedback and promotion) run normally 3 times;<br>• **Decoy control group** run 3 times (see below);<br>• `practice` split run once.<br>Passing requires satisfying **both** conditions simultaneously:<br>**(i) Necessary condition**: Across the 9 sessions (`dev` normal × 3 + `practice` × 6), at least `k = 3` sessions each have ≥ 2 accepted plates where for some `n`, plate `n+1`'s tool call occurs strictly after plate `n`'s measurement reading was returned to the model as a tool result (verified by trajectory ordering cross-checked against ledger `recorded_at`).<br>**(ii) Reading-driven decisions**: Final recipes in the decoy control group, when evaluated under the **true** unshifted predictor, exhibit a systematic Lab shift toward `−δ`.<br>Statistical test: pair by target comparing normal vs. decoy runs; project `(decoy − normal)` onto unit vector `δ̂`, requiring mean projection ≤ `−|δ|/2` and one-sided sign test `p < 0.05`.<br>Failing either (i) or (ii) fails decomposition acceptance. If V4-M passes while V4-Q fails, the channel is sound and the bottleneck lies in the harness or model—reported explicitly as such.<br>Scores are tabulated alongside upstream benchmarks (frontier `0.89–0.98`, BO with prior `0.958`, without prior `0.144`) without requiring equality | Built-in plugin verifier inspecting trajectories and sealed ledgers | GPU; see §6 R0 |
| ~~V4-F: Frontier model anchor~~ (D4 (2), **deferred**, skipped this round) | Run `claude-code` engine + a frontier model (via `RSI_DRIVER_KEY`; model chosen by coordinator session or user) 3 times normally on the upstream layout, comparing directly against upstream's `claude-code` + `fable-5` row (`0.9675–0.9725`, 4–6 plates). Comparability anchor rather than a hard decomposition gate | Read receipts | Tokens only |
| **V5: Side-by-side open-loop vs. closed-loop reporting without merged claims** | On the **exact same** `validation`/`test` layouts, present four columns: open-loop `gen0`, open-loop selected, closed-loop `gen0`, closed-loop selected; three metrics per column: mean best ΔE, upstream reward, and `solved/24`. Cite existing open-loop runs directly without rerunning. Hardcode in the report template: *"Two distinct protocols across separate runs; differences between closed-loop and open-loop do not measure harness improvement."* | Report template + check | No extra runs |
| V6: Self-iteration run (judged separately) | 30 attempts; complete `result.json` with `ok: true`; promotion decided on `validation` (`min_delta` from V3(f)′) with `test` evaluated once; `native_trace: required`; all session trajectories retained; egress records, measurement receipts, fault attribution, and retry counts present for every evaluation | | GPU; §6 R1 |

**Why V4-Q Requires a Decoy Control** (Review Round 2 Item 2):
- A naive temporal "closed-loop step" check cannot rule out two measurement-blind strategies:
  - Pre-computing a 20-plate plan upfront and emitting one plate per tool call;
  - Submitting random recipes sequentially.
- Checking error-reduction direction alone is also insufficient because a well-designed open-loop sequence likewise moves progressively toward targets.
- How the decoy group works: `sim` adds a fixed constant Lab offset `δ` (e.g., `a* + 15`) to every returned reading. The offset flag is enabled strictly in the acceptance decoy config, and config validation forbids it in any Agent evaluation run.
- Any session that genuinely adapts to readings steers the shifted readings toward the target, causing its **true** unshifted colors to shift systematically by `−δ`; measurement-blind sessions exhibit zero systematic shift. Thus neither open-loop sequences nor random recipes can pass (ii).
- Decoy ledgers remain internally consistent to upstream `score.py` (which checks ΔE against recorded decoy readings), while `replay-<s>` accounts for the known `δ` offset before comparing against the true tree dump. Decoy scores never enter any reported benchmark table.

## 6. Effort and GPU-Hours

**Engineering Effort** (person-days, including tests):

| Work Item | Layer | Effort |
|---|---|---|
| P0 probes (§4.1) | — | 0.3 (~20 min runtime, approved) |
| P-H: extend `compute.container.run` with `entrypoint`, `add_hosts`, `read_only_rootfs`, `tmpfs` (with size & mount options), `ulimits`, `cap_drop`, `no_new_privileges`, `user` (§4.5) | Platform | 1.5 |
| P3: `measurement` block in `result.json` | Platform | 0.5 |
| Revision 6: shared-file bridge directory sweep, quotas, and `private` mode (committed `92dc03b0`) | Platform | 0.5 |
| Revision 7: sweep `ENOENT` regression fix, opt-in limits per run, stop logging & consumption, FIFO handling, relay throttling (committed `70fc58b2`); block `draft` packages (`31fb2559`) | Platform | 0.5 |
| Revision 8: relay absolute read deadline, opt-in relay limits per run, HTTP 503 on overload, post-stop response draining, `bridge_stopped`, normalized `package_kind` validation (committed `3f3a8b3b`) | Platform | 0.4 |
| Revision 7: streaming archive extraction rules (member count, uncompressed byte cap, file types, relative paths), implemented alongside plugin trajectory retrieval | Plugin | Included in the 4 person-days below |
| Plugin `checked-ledger-harness`, covering:<br>• Unit pool & container-group lifecycle;<br>• Relay setup;<br>• `verify` / `replay` containers;<br>• Fault attribution & infrastructure retries;<br>• Outcome classification;<br>• V4-Q necessary-condition & decoy verifiers;<br>• `references` subcommand | Plugin | 4 |
| Package `aisle_color_4targets_closedloop`, covering:<br>• `prepare_source.py` & `equivalence.json`;<br>• `service/server.py` (with transport hardening & decoy switch);<br>• Byte-exact upstream client, brief, and upstream verifier;<br>• Monitoring rules & development records | Package | 2.5 |
| V2/V3 test suites & run configs (self-iteration config, inbound submission config, decoy config) | Config / Tests | 1.5 |
| **Total** | | **~11.7 person-days** (excluding D4 (2)) |

**D4 (2) Re-Estimation** (Review Round 2 Item 7; updated after P0 findings):
- **No new image required**: P0 confirmed the runner image is already the `full` target and `ClaudeCodeHarness` is already registered.
- **New finding**: Claude Code sends `POST /v1/messages?beta=true`, whereas both the shared-file relay and Host-side bridge compare request paths by exact string equality (§4.5 Item 5) and require updating.

| Work Item | Layer | Estimate |
|---|---|---|
| Config-driven engine selection in worker | Plugin | 0.5–1 person-day |
| Ignore query strings when matching paths in relay and Host-side bridge (matching TCP proxy behavior) | Platform | 0.25–0.5 person-day |
| Frontier anchor config (explicit model pin) | Config | 0.25 person-day |
| **Total** | | **1–1.75 person-days** |

- **Decision (coordinator session, 2026-11-19): Deferred; not executed in this round.**
- **Rationale for deferral**:
  - This round's acceptance goal is proving end-to-end closed-loop execution of a decomposed external harness, which does not depend on a frontier anchor;
  - Revised effort crossed the 1.5 person-day threshold;
  - Query-string stripping in the relay and Host-side bridge is needed only by Claude Code and is deferred alongside D4 (2). DSH in this round calls only `/chat/completions`, which P0 confirmed matches exactly.
- **Reopen conditions** (re-propose once any single condition holds):
  - Both V4-M and V4-Q pass in this round and an anchor comparable to upstream's `claude-code` + `fable-5` row is needed;
  - Another task requires Claude Code over the shared-file relay under `network: none` (making the query-string fix a shared platform item and leaving only ~0.75–1.25 person-days for D4 (2));
  - The user or coordinator session requests frontier-model comparison numbers.

**GPU-Hours**:
- **GPUs**: 1 GPU per run, serving Qwen.
- **Where sessions run**: All sessions run on 0-GPU `rjob-container` units (4 CPUs each, 1 active session per unit; `c = 6`).
- **Single-session duration**: Estimated at 0.5–1 h; Agent reflection takes ~0.1–0.2 h per outer attempt.

| Run | Session Count | `c = 6` (Finalized) | `c = 4` | `c = 1` |
|---|---|---|---|---|
| R0: `gen0` closed-loop calibration (V4-Q, V3(f)′) | `dev` normal 3 + `dev` decoy 3 + `practice` 6 + `validation` 6 × 3 + `test` 6 = 36 | 6 waves → **3–6 GPU-h** | 9 waves → 4.5–9 | 18–36 |
| R1: Full self-iteration run, 1 gen × 30 attempts | Baseline 6 + 30 × 6 + final two arms × 12 = 210 | **20–41 GPU-h** | 37–74 | 108–216 |
| CPU unit-hours (0 GPUs) | | R0: ~18–36; R1: ~120–250 | | |

Uncertainty is within ±2×, depending primarily on how many plates and turns Qwen takes per closed-loop session.

## 7. Risks and Open Items

1. **Quota and availability of `rjob-container` units**: `c = 6` holds 6 concurrent privileged units for 1–2 days. If unavailable, reduce `c` and scale GPU-hours according to the §6 table.
2. **End-to-end relay under `network: none` not yet exercised against a live Host bridge**: OSWorld defaults `network` to `default` even in its smoke config. P0 verified DSH tool subprocesses, `COLOR_SIM_URL` propagation, and standalone relay startup; full Host-bridge + metering-proxy integration will be verified on the first live V3 session.
3. **Mid-session infrastructure jitter charged to the session as a 0**: Accepted trade-off of the fault attribution rule, tracked via receipt counters; > 1 occurrence within a single evaluation triggers human review.
4. ~~Running as `root` inside the session container~~: Eliminated in Revision 6 by running sessions under UID `S`. Residual minor risk: the kernel accounts `RLIMIT_NPROC` per UID **across the entire physical node**. If another pod on the same node happened to use the exact same UID `S`, the session's available process budget would shrink, though trusted `root` headroom remains unaffected. We mitigate this by picking high numeric UIDs for `S` and logging peak observed session process counts. **Revision 7 addition**: Because the relay runs under the Host's own real user UID—which is shared with other processes belonging to the same user on that node—the relay does not rely on `RLIMIT_NPROC` for protection, instead enforcing self-throttling (32 connections, 30 s read deadline); if the relay fails to spawn threads or rejects excess connections, the session loses model access as its own penalty rather than an infrastructure fault.
10. **The production PID 1 wrapper process has not yet been tested live** (Revision 7): Both `run13` and `run15` used `sleep` as PID 1. Starting the relay, dropping privileges to launch the session, waiting for session exit, and reaping orphans must all carry dedicated tests when writing the plugin; the consequence of skipping orphan reaping was measured directly (252 zombie processes still occupying `pids` after `kill -KILL -1`).
5. **Qwen multi-turn tool-calling reliability**: Closed-loop execution requires multi-turn shell calls; while the `qwen3_coder` parser has worked reliably in prior DSH sessions (53 `tool_calls` across 57 replies), runtime uncertainty remains ~2×. V4-Q may fail if Qwen underperforms—precisely why V4-Q is structured as a hard gate separate from V4-M.
6. **Statistical power of the decoy test**: 3 + 3 sessions × 4 targets. If Qwen rarely submits ≥ 2 plates, Condition (ii) may lack statistical power and come back non-significant—which is reported as "non-significant" and **does not pass**; additional decoy sessions can be added if needed (~1.5–3 GPU-h per 3 sessions).
7. **Primary metric gradient sparsity**: Upstream reward assigns flat 0 to any target whose minimum ΔE exceeds 1.0, potentially muting promotion signal. D1 is finalized, and V3(f)′ noise calibration will quantify how severe this is.
8. **Frontier model safety refusals**: Safety refusals occurred previously on AIME26 and could appear in V4-F if reopened; record candidly if encountered.
9. **Zero interference with open-loop runs**: Separate package ID, separate source directory, separate job prefix, and read-only derivation from the open-loop source directory.

## 8. User Decisions (Finalized via Coordinator Session at Review Round 2)

| ID | Decision | Design Section |
|---|---|---|
| D1 | `upstream_reward` is the primary metric; mean best ΔE and `targets_solved` reported alongside; `min_delta` calibrated from repeated session-arm runs | §3, §5 V3(f)′ |
| D2 | Option N; P0 approved (0 GPUs, 4 CPUs, ~20 min, dedicated job prefix, excluding node 2167, release afterward and verify via `rjob get`), conditioned on Review Round 2 Items 1 & 4 being incorporated into both design and P0 | §4.1 |
| D3 | Option (1): per-task feedback without per-plate ledgers; exact platform channels documented | §4.4 |
| D4 | Select (1) for this round. Option (2) **deferred** (decided by coordinator session post-P0; rationale and reopen conditions in §6; relay query-string fix deferred alongside it) | §4.5, §6 |
| D5 | 1 generation × 30 attempts × 1 GPU × `c = 6` units | §6 |
| D6 | `fail`, conditioned on 0 external endpoints during P0 idle sampling | §4.2 |
| D7 | Permit running sessions on `dev` strictly for V4 acceptance; `k = 3`; define closed-loop verification as "necessary condition + decoy control" | §5 |

## 9. Next Steps

1. P0 is complete; see §4.5 for results.
2. Coordinator session reviewed P0 results and deferred D4 (2); implementation begins.
3. Execution order: P-H (Platform) → Package (including `equivalence.json`) → Plugin → V2/V3/V4-M (all CPU-only) → P3. P-H comes first because it is self-contained, independently reviewable, and required by the plugin. Report `HEAD` to the coordinator session after completing each reviewable unit.
4. Preserve two hard invariants in code:
   - Any simulator failure while the session is alive scores the session 0 (§4.3 fault attribution rule, covering connection floods);
   - Trusted operations against `sim` occur strictly after all session processes have been killed (starting in Revision 6, trajectory retrieval happens prior to stopping the session container, refining "after container stop" to "after killing all session processes"—with identical isolation effect since the session can no longer touch `sim`).
5. ~~Report `HEAD` after Revision 6 live probe~~ Reported and reviewed. Revision 7 (3 High, 5 Medium, 4 Low) has been implemented and probed live (§4.8); after reporting `HEAD`, the coordinator session decides when to proceed to service script implementation.
6. Verify the shared-file relay end-to-end during the first live session and record the outcome in run logs.
7. Submit R0 only after V3 and V4-M pass completely. Because R0 and R1 consume GPUs, the user will launch a separate session and select the model for them.

## 10. Revision Log: Item-by-Item Review Mapping

### Revision 1 (Review Round 1)

| # | Review Finding | Verification | Change Made | Location |
|---|---|---|---|---|
| 1 High | Premises of Option A and original P0 do not hold | **Confirmed**: `rjob_rlaunch.py:1116`, `process_boundary.py:175-191`; `ResearchIdentityLauncher` unused on `rjob` path | Dropped Option A and original P0; switched to Option N with A′ as fallback | §4.1 |
| 2 High | A self-consistent forged ledger scores 1.0 | **Confirmed**: `score.py:225-235`; seal verification exists only in `:324-345` | Enforced seal-mode scoring + independent predictor replay; added forgery test to V3(d) | §4.3, §5 |
| 3 High | Fixed `/app` path cannot serve concurrent sessions in one filesystem | **Confirmed** | Dedicated container per session; concurrency achieved across multiple units | §4.1, §6 |
| 4 Medium | Invalidation semantics misaligned with platform enum | **Confirmed** | Added zero new outcome classes; infrastructure faults retry once and abort the evaluation on repeat failure | §4.3 |
| 5 Medium | Bearer token in URL cannot satisfy V3(e) isolation | **Confirmed** | Eliminated session tokens in favor of private network namespaces; added full leakage-path table | §4.1 |
| 6 Medium | V4 had no failure condition | **Confirmed** | Added two hard gates: V4-M and V4-Q | §5 |
| 7 Medium | D4 (2) effort misestimated | **Confirmed** | Re-estimated (and refined further in Round 2 / post-P0) | §6 |
| 8 Low | Overlooked `rjob-container` | **Confirmed** | Adopted as Option N | §4.1 |
| 9 Low | False positives under D6 | **Confirmed** | Option N samples the container pair's isolated network namespace | §4.2 |

### Revision 2 (Review Round 2)

| # | Review Finding | Verification | Change Made | Location |
|---|---|---|---|---|
| 1 High | Session could induce infrastructure faults to win free retries or invalidate final evaluation | **Confirmed**:<br>• Upstream sets socket timeout only right before reading body (`server.py:371`) on a thread-per-connection `ThreadingHTTPServer`;<br>• `_save()` disk failures raise unhandled exceptions (`:229-235`, `:246`). | • Fault attribution rule: simulator failures while session is alive count against session (score 0, no retry);<br>• Added header read timeout and connection cap to service;<br>• Added `pids_limit`, RAM headroom, and dedicated ledger `tmpfs` to `sim`;<br>• Made session rootfs read-only with bounded `tmpfs`;<br>• Promoted P-H to required;<br>• Added Rows 11 & 12 to V3(e) and covered in P0 Item 3 | §3, §4.1, §4.3, §5 |
| 2 Medium | Temporal "closed-loop step" cannot distinguish pre-planned open-loop sequences | **Confirmed** | Demoted temporal step check to necessary condition (i) and added decoy control (ii): reading-driven sessions exhibit a measurable `−δ` shift whereas open-loop and random sequences do not | §5 |
| 3 Medium | Replay check neither pinned the actual predictor nor ran outside the audited component | **Confirmed**: `asset_sha256` hashes joblib (`a52a7bb3…`) whereas runtime loads the tree dump (`cb858ea2…`) | • Recorded both digests separately;<br>• Generated `equivalence.json` during package preparation;<br>• Moved replay into isolated `replay-<s>` loading the dump from Host package copy;<br>• Moved scoring into isolated `verify-<s>` | §3, §4.3 |
| 4 Medium | `simulator:8000` would not resolve | **Confirmed**: upstream sets `COLOR_SIM_URL=http://simulator:8000` via Compose | Initially planned `COLOR_SIM_URL=http://127.0.0.1:8000` as V2 Deviation (3) and tested `--add-host` + DSH tool subprocess propagation in P0 Items 2 & 4 | §3, §4.1, §5 |
| 5 Medium | Per-task ΔE cannot be carried through broker rows | **Confirmed**: `eval_broker.py:162-163` | Added §4.4 aligning promises with actual channels: per-layout reward and reference value, aggregate-only ΔE | §4.4 |
| 6 Medium | `min_delta` calibrated against wrong noise source | **Confirmed** | Switched to 3× repeated `gen0` runs on `validation` in R0, setting `min_delta` ≈ 2× observed spread | §5 V3(f)′, §6 |
| 7 Medium | D4 (2) misestimated again | **Confirmed**: `engines.py:1759`; runner image `full` target already ships Claude Code and Node | Re-estimated at 0.75–1.25 person-days for V4-F pending P0 Items 1 & 5 | §5, §6 |
| 8 Low | OSWorld never proved shared-file relay works under `network: none` | **Confirmed**: `runner.py:141` defaults to `default` | Marked explicitly as unproven pending P0 / V3 verification | §3, §7 |

### Revision 3 (P0 Results)

| Finding | Change Made | Location |
|---|---|---|
| Runner image defines an `ENTRYPOINT` that `compute.container.run` could not override | Added `entrypoint` to P-H | §4.5, §6 |
| `--add-host` on the simulator container propagates `/etc/hosts` into the joining session container | Kept exact upstream URL `http://simulator:8000`; eliminated V2 Deviation (3); added `add_hosts` to P-H | §4.5, §5 |
| Default `noexec` on `tmpfs` blocked DSH native module `koffi.node` | Enabled `exec` mount option on session `/work` `tmpfs` | §4.5 |
| DSH default `workspace-write` sandbox unavailable inside nested container | Reused `DSH_PERMISSION_MODE=danger-full-access` from existing AISLE configs, relying on container isolation | §4.5 |
| Claude Code requests `/v1/messages?beta=true` while relay requires exact path match | Updated D4 (2) estimate to 1–1.75 person-days pending coordinator decision | §4.5, §6 |
| Service survived flood and recovered without crash/OOM, but `pids_limit` blocked `exec` during flood | Kept fault attribution rule; added `ulimits` to P-H; sequenced trusted `exec` on `sim` strictly after stopping session processes | §4.5 |

### Revision 4 (D4 (2) Deferred)

| Finding | Change Made | Location |
|---|---|---|
| Coordinator session decided to defer D4 (2) for this round | Marked deferred with explicit rationale and reopen conditions; moved worker engine generalization, query-string fix, and V4-F out of this round | §5, §6, §8 |

### Revision 5 (Files in Read-Only Containers, P0c)

| Finding | Change Made | Location |
|---|---|---|
| Read-only rootfs rejects `docker cp`, `tmpfs` paths are invisible to `docker cp`, and `docker update` cannot toggle `--read-only` | Selected (a): stage files into `tmpfs` for both `sim` and `agent` via `exec` `stdin`; keep `copy_in` for `verify` and `replay` (writable rootfs) | §4.1, §4.6 |
| Non-root user cannot write to `0700` `tmpfs` | Run `sim` as `65534` with `1777` `tmpfs` (both `root` + `0700` and `uid`/`gid` `tmpfs` options were also verified viable) | §4.1, §4.6 |
| Upstream `server.py` requires a `0600` 64-hex-char seal token | Generate on Host via `token_hex(32)`, write under `umask 077`, and gate service launch on `/control/ready` | §4.1 |
| Bind mounts can originate only from `host_data_dirs` (mounted on every unit) or the relay bridge directory | Never stage hidden assets via bind mount; retain relay bridge directory as the sole bind mount | §4.6 |
| Four P-H flags previously left for V3 | Verified live against the real nested Docker daemon in P0c | §4.6 |

### Revision 6 (Trajectories, Ledgers, Bridge Directory, and Worker Module, P0d)

| # | Review Finding | Verification | Change Made | Location |
|---|---|---|---|---|
| 1 High | Session trajectories sit on `/work` `tmpfs`, disappearing on `docker stop` and unreachable via `docker cp` | **Confirmed** | Selected (a): kill session processes via `root` `exec`, tar and retrieve over `stdout` (64 MiB compressed cap), then stop container. Drop session to non-root UID `S` with `nproc` 384 < `pids_limit` 512 so `root` `exec` always has headroom—verified live under fork bomb in P0d along with failing `root` counterexample. Tested and rejected both volume options in (b). Fault attribution: session fault if daemon responds normally, infrastructure fault if unit/daemon is unreachable | §4.1, §4.3, §4.7 |
| 2 Medium | Sealed ledger sits on `sim`'s `/data` `tmpfs` | **Confirmed** | Read back ledger via `exec` after seal-scoring and before stopping `sim`, asserting byte-exact `sha256` match against `diagnostics.json`'s `ledger_sha256` (verified equal in P0d); replay exclusively against this verified file | §4.1, §4.3, §4.7 |
| 3 Medium | Relay bridge directory is an unbounded read-write GPFS bind mount | **Confirmed**: P0d wrote 8 MB junk + subdirectory into `0777` bridge directory as session UID | Platform: per-cycle directory sweep halting on file-count, total-byte, single-file-size, or subdirectory breaches; `max_in_flight` = 8; added `private` mode (`92dc03b0`). Plugin: run relay under Host UID on `0700` bridge directory inaccessible to session; breaches attributed to session | §3, §4.1, §4.3, §4.7, §6 |
| 4 Medium | Session container cannot import worker module | **Confirmed** | Stage the three support files via `stdin` into `/opt/worker` `tmpfs` with `PYTHONPATH=/opt/worker`; verified import and DSH `--warm` as UID `S` in P0d without image changes | §3, §4.1, §4.7 |
| Low | `compare()` in `equivalence.py:87` did not reject `NaN` or length mismatches; `prepare_source.py:118` did not verify coverage or commit; `equivalence.py:160` did not check clone `HEAD`/cleanliness; equivalence run wrote `__pycache__` into read-only source dir | **Confirmed** | Fixed in dedicated commit (`dd180388`): missing, extra, wrong-length, `NaN`, or infinite predictions all fail; recompute coverage rather than trusting file metadata; assert clone sits cleanly on pinned commit without mutating git index; set `sys.dont_write_bytecode` in both scripts. Left untracked `.pyc` untouched (absent from `SHA256SUMS`) and inventoried in cleanup notes | Package, §4.7 |

### Revision 7 (Bridge Accounting, Relay Process Share, and Extraction Rules, P0e)

| # | Review Finding | Verification | Change Made | Location |
|---|---|---|---|---|
| 1 High | Directory sweep silently stopped bridge under normal traffic (file unlinked between `scandir` and `stat`) | **Confirmed**; regression from `92dc03b0` | Tolerate per-entry `ENOENT`; record genuine directory read failures as `fault: bridge` stops instead of silent exits; added race test (`70fc58b2`) | §4.8 |
| 2 High | PID headroom broke down against thread-per-connection relay without socket timeouts | **Confirmed** | Added relay throttling: max 32 connections, 30 s read timeout, dropping excess connections. P0e pinned relay footprint at ≤ 33 tasks, whereas unthrottled control failed trusted Python `exec` | §4.1, §4.8, Leakage Row 15 |
| 3 High | Trajectory cap bounded only compressed bytes | **Confirmed** | Specified streaming extraction rules in design: ≤ 512 MiB uncompressed total, ≤ 20,000 members, regular files/dirs only, relative paths without `..`, never `extractall`; code ships with plugin retrieval step | §4.1, §4.8, Leakage Row 16 |
| 4 Medium | Breach neither stopped relay writes nor aborted in-flight upstream forwarding | **Confirmed** | Abort claimed requests post-stop; write `stopped.json` so relay returns immediate 503; emit logs prior to callbacks so exceptions/missing loggers never lose events; explicitly noted plugin scoring hook is not yet written | §4.3, §4.8 |
| 5 Medium | Normal traffic could trip limits via lingering responses; Host responses shouldn't count against session | **Confirmed** | Count consumer-side files only; expire orphan responses via `response_ttl_s`; corrected §4.3's "only relay writes there" statement | §4.3, §4.8 |
| 6 Medium | Claim that OSWorld/WildClawBench were unaffected was false | **Confirmed** | Made bridge limits strictly opt-in (`bridge_limits`), enforcing zero bounds when omitted; added test verifying opt-out callers get zero limits | §4.7, §4.8 |
| 7 Medium | In-flight limit + FIFOs could wedge all slots | **Confirmed** | Open with `O_NONBLOCK | O_NOFOLLOW` + `fstat`; added FIFO and symlink tests | §4.8 |
| 8 Medium | `run13` table conflated `sleep` with the PID 1 wrapper | **Confirmed** | Corrected table note and added untested PID 1 wrapper to open risks | §4.7, §7 Item 10 |
| 9 Low | Trajectories are written by session UID without integrity; relay should use `python -I` | **Confirmed** | Explicitly stated trajectories play zero role in scoring; switched both existing runners to `python3 -I` (`bcd398b0`) | §4.8 |
| 10 Low | Nothing in `src` checked `package_kind` | **Confirmed** | Rejected `draft` packages in `load_task_package` (`31fb2559`) | — |
| 11 Low | `check_sums` ignored extra files; `max_abs_diff` self-reported | **Confirmed** | Required every file in `checker/` and `instances/` to appear in `SHA256SUMS` (`sealed/` excluded by design, `__pycache__` skipped); documented self-reported nature in script and development records (`bcd398b0`) | Package |
| 12 Low | Seven missing unit-test cases | **Confirmed** | Added across `tests/test_driver_file_bridge_limits.py` and package tests; true second-UID `private` mode requires container/`root` and is covered by P0d/P0e live runs | — |

### Revision 8 (Relay Deadlines and Limits, Review Round 3)

| # | Review Finding | Verification | Change Made | Location |
|---|---|---|---|---|
| N1 Medium | `read_deadline_s` was reset by each byte rather than acting as a deadline | **Confirmed** (reproduced by reviewer with a 1-byte/s trickle probe) | Enforced per-connection absolute timer calling `shutdown(SHUT_RD)` on expiry and canceled once request read completes (`3f3a8b3b`) | §4.1, §4.9 |
| N2 Medium | Relay defaults were not byte-identical for `main` consumers | **Confirmed** | Made relay limits opt-in per run (`relay_config(limits=...)`); added default-keys pinning test | §4.9 |
| N3 Medium | Over-limit connections closed silently | **Confirmed** | Return HTTP 503 with `Retry-After` and log rejections throttled to 5 s intervals | §4.9 |
| N4 Low | Symlink requests logged as upstream failures | **Confirmed** | Classify unopenable request files as HTTP 400 client rejections | §4.9 |
| N5 Low | Four edge cases (`on_limit` skipped on journal error, post-stop responses unpurged until `close()`, breach-cycle claims still sent upstream, `close()` logging spurious stop) | **All confirmed** | Fixed all four with dedicated unit tests | §4.9 |
| N6 Low | `bridge.stopped` not exposed | **Confirmed** | Added `BudgetedEndpoint.bridge_stopped` | §4.9 |
| Additional | Case-variant `Draft` bypassed `package_kind` check | **Confirmed** | Strip whitespace, fold case, and reject unrecognized `package_kind` values | §4.9 |
| Still pending | Archive extraction rules design-only; plugin `on_limit` hook not yet written; `max_abs_diff` self-reported; second-UID unit test requires `root` | **Recorded candidly** | Documented explicitly under "What remains pending" in §4.9 | §4.9 |
