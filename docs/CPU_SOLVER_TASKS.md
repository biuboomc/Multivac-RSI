# CPU Solver Tasks (`solver-checker` Evaluation Plugin)

Date: 2026-10-25. Status: the plugin, five task packages, five run configs, and five image Dockerfiles are written;
the plugin and a complete configured lifecycle (`reference → attempt → final test`) have passed local-backend testing on synthetic instances.
Official datasets have not yet been prepared, task images have not yet been built, and no runs have been launched.

## One Plugin, Five Tasks

All five tasks follow the same pattern — "the Agent modifies a solver program, and the official checker scores its output":

| Task package | Problem | Primary metric (lower is better) | Per-instance time limit | Shards |
|---|---|---|---|---|
| `roadef2020_rte_maintenance` | RTE power-grid maintenance scheduling | `mean_gap`: gap relative to reference objective | 300 s | 5 |
| `epfl_lut6_synthesis` | EPFL circuit LUT-6 technology mapping | `mean_lut_ratio`: LUT count / best known | 600 s | 4 |
| `roadef2026_segment_routing` | Orange segment-routing traffic engineering | `mean_mlu_gap`: maximum link utilization gap | 300 s | 4 |
| `miplib2017_primal` | MIP primal heuristics | `mean_primal_gap`: MIPLIB primal gap | 120 s | 8 |
| `iea37_wind_layout` | Wind farm layout optimization (Borssele) | `mean_aep_gap`: relative AEP gap | 300 s | 3 |

They share the `solver-checker` plugin (`multivac_rsi_evals_solvers.solver_checker`, evaluation backend
`multivac_rsi_evals_solvers.solver_checker_backend`) and differ across tasks only in their run configs and source datasets:

- **Candidate**: directory `solver/` with entry point `run.sh`, `candidate_kind=solver_program`, containing no symlinks and
  defaulting to a 64 MB cap. Its digest uses the Broker's `payload_digest`, matching `candidate_sha256` on the evaluation receipt.
- **Evaluation**: each evaluation opens a fresh `heval` lease per shard (requiring `protected_runtime` and
  `network=none`), stages the candidate, and then stages the shard's instances one at a time so that at most one instance resides in the lease at any moment. A trusted launcher
  is shipped inline with each instance and registers itself as subreaper for child processes; once the solver exits (or is terminated upon reaching `time_limit_s + grace_s`),
  every process it spawned — including processes detached via `setsid` or double-`fork` — is frozen and killed. The output is immediately retrieved
  and deleted from the lease before the next instance is staged. Any run exceeding `time_limit_s + overrun_s` (default 2 s) is recorded as a timeout,
  while `grace_s` only bounds the maximum wait window. A separate fresh lease is then opened containing only the checker, the instance, and the solver output to run the checker. Candidate code and checker
  never coexist inside the same execution unit. The Host converts the checker's `{"feasible", "objective"}` together with the pinned reference value
  into per-instance scores, returning only the mean score and `feasible_rate` to the Agent.
- **Scoring**: three modes — `relative_gap`, `primal_gap`, and `ratio` — all lower-is-better; infeasible solutions, timeouts,
  missing outputs, and checker failures are all assigned `infeasible_score`.
- **Data**: the source directory contains `instances/<id>/`, `checker/`, `references.json`, `splits.json`,
  and `SHA256SUMS`. The run config pins only `SHA256SUMS`; during `prepare`, the plugin verifies every file listed in `SHA256SUMS`
  (instances, checker, reference values, splits) one by one, rejecting unlisted or mismatched files.
- **Visibility**: the Agent sees only the `dev` split (`dev/instances`, `dev/checker`,
  `dev/references.json`); `validation` (feedback) and `test` (final) remain frozen under
  `control/task/solver_checker/`, private to the Host.
- **Images**: a single task image serves the Agent worker, worker leases requested by the Agent, and evaluation leases. Run configs
  carry a `…@sha256:REPLACE_WITH_<TASK>_DIGEST` placeholder; until replaced with a 64-character hexadecimal digest, the plugin rejects the config during
  `prepare` before any lease is opened.
- **Network**: `none` for all roles except `agent` (which must connect back to `AgentGate` / Driver); the `agent_web_access`
  fragment is deliberately omitted so the Agent cannot look up published best-known solutions online.

## Preparation and Launch

Each task package's `README.md` lists the official files, sizes, and commands. The general workflow is:

1. Download and verify the official files (in-package scripts never download anything over the network).
2. Run `python3 examples/task_packages/<task>/prepare_source.py … --out <source>` to generate instances, checker files, and splits.
3. Reference values: for EPFL and MIPLIB, `prepare_source.py` writes published best-known values directly; for the remaining tasks, compute references inside the task image using
   the baseline solver: `python -m multivac_rsi_evals_solvers.solver_checker references --config … --source … --solver … --work …`.
4. Run `python -m multivac_rsi_evals_solvers.solver_checker finalize <source> --references refs.json`
   (Python package `multivac_rsi_evals_solvers` is provided by the evaluation plugin distribution `multivac-rsi-evals-solvers`: either install that distribution, or set
   `PYTHONPATH=src:plugins/multivac-rsi-evals-solvers/src` inside a repository checkout).
   This writes `references.json` and `SHA256SUMS` and prints the digest to paste into
   `sources.data.files.SHA256SUMS` in the run config.
5. Build `docker/cpu_tasks/<short>.Dockerfile`, push the image, and replace the image digest placeholder in the run config.
   - Networked package installation is the default path that everyone should use. Pass `--build-arg OFFLINE=1` (for `tasr26`) only when the build host cannot fetch `apt` packages:
     it installs `g++` and `make` from `docker/cpu_tasks/offline-packages` without running `apt`.
     That directory is empty in the repository (containing only a `README` explaining how to populate it) because Docker's `COPY` instruction cannot be conditional;
     builds without `OFFLINE` behave identically to how they did before this branch was added.
   - This offline branch applies only to `apt`. Both paths still install `numpy` and `networkx` over the network via `pip`: the observed failure occurred during `apt`
     archive downloads, whereas `pip` behavior through that proxy **has not been tested**, and requiring offline wheels here would mean fixing a failure nobody has observed.
   - **How to populate that directory**: when the site intranet hosts its own internal Debian mirror, fetch `.deb` packages from the internal mirror rather than traversing the egress proxy —
     large packages fail across the egress proxy and trigger `apt` retries that exhaust build memory (see the Dockerfile header comment). After downloading,
     verify every package's byte size and SHA256 digest against the `apt` index before use. Mirror URLs belong to the site and are never committed to the repository.
6. Run `python scripts/launch_example.py <task>_configured <run_id> --check-only`;
   once preflight passes, drop `--check-only` to launch the run.

## Relationship to SCP-Lab Devices

Under `docs/SCP_LAB_COMPUTE_PROFILE.md`, each compute backend instance is modeled as an SCP-Lab device. All five tasks require only
0-GPU, offline, protected-runtime CPU leases — capabilities already provided by the existing `rjob` device
(already used for Gödel solver leases) — so **no new device registration is needed**. Registering a new Brainbox `ComputeBackend` device would be necessary only if evaluation or Agent leases were to be scheduled onto Brainbox
CPU quotas; that backend has not yet been implemented.
Although IEA37's AEP calculator is conceptually closest to an upstream SCP-Lab "official simulator" device, it is a pure Python library that can simply be invoked by the Host inside
the checker; exposing it as an Agent-callable device would only introduce an unnecessary side channel for leaking reference values.

## Items Pending Verification

- ROADEF 2026: the official ranking compares sorted load vectors lexicographically (per qualification logs), whereas our checker takes only the first component (maximum
  link utilization across all time steps); the Subject PDF has not yet been cross-checked to confirm scalarization fidelity.
- IEA37: minimum turbine spacing is enforced at 2 rotor diameters; verify against the case-study announcement PDF. The upstream repository carries no license file.
- MIPLIB: the checker is custom-written (`1e-6` tolerance scaled by bounds) rather than using the official `testscript`; licenses vary instance by instance.
- EPFL: our checker counts only nodes with two or more inputs, excluding constants, buffers, and inverters to match the official leaderboard convention (official best-known
  files append buffers or inverters on outputs); `prepare_source.py` prints any remaining discrepancies.
- RTE: `prepare_source.py` assumes extracted instance filenames follow the form `A_01.json`.

## Pre-flight Checklist Before Onboarding a New Task (Added 2026-10-27)

Complete every item in order before attempting a launch. Step 2 is a direct lesson from a 2026-10-27 incident: the MIPLIB checker invoked HiGHS on
`.mps.gz` files, while the HiGHS binary inside the task image had been compiled without `zlib`, causing **every instance to be marked unreadable and both reference and candidate scores to collapse uniformly to a gap of `1.0`** —
unit-testing the checker on the control host missed this completely because the control host had a different HiGHS binary installed.

1. **Document the provenance of reference values explicitly**: state whether each reference comes from a published optimum/record or from running a baseline solver. For published records, record both the snapshot date and source,
   because records move (the record on Few Shots `p008` advanced on the very day the task was onboarded).
2. **Reproduce reference values offline inside the real task image**, never solely on the control host:

   ```bash
   sudo docker run --rm --network none -v $SRC:/job/src:ro <task_image> \
     sh -c 'python3 /job/src/checker/score.py /job/src/instances/<id> /job/out/<id>/<output_file>'
   ```

   Run every instance and **cross-check each score individually against the authoritative source** (official tables, `.solu`, `problem.toml`).
   Stop immediately on any discrepancy. Passing `--network none` simultaneously verifies that offline leases are self-contained.
3. **Evaluate interpreters and dependencies against the container image, not the control host**. For example, the official Few Shots verifier requires Python 3.12
   (`tomllib`, `fractions`), whereas the control host's system Python is 3.10; preparation scripts such as `prepare_source.py`
   must be invoked explicitly with `python3.12`.
4. **The baseline must be feasible**. An infeasible baseline degrades the reference score into a penalty value and renders the entire gap metric meaningless
   (RTE switched to published best-known values instead of greedy baseline outputs for this exact reason).
5. **Keep third-party commentary out of `source`**: never copy participant write-ups, solution notes, or comments into instance directories — those files enter
   leases belonging to an autonomous code-executing Agent and constitute a prompt-injection surface. Add a test asserting their absence from `source`.
6. **Keep site-specific values out of the repository**: use `{site:NAME}` placeholders in configs, storing real filesystem paths, registry prefixes, and proxy URLs exclusively in
   git-ignored site configuration files. Use placeholders such as `$RSI_ROOT` in `README` files.

   The criterion is **"no concrete hostnames, IP addresses, or registry paths should appear in tracked configs"**, not merely "none of the values from my local site config appear".
   Scanning only for the latter leaves a blind spot: any hardcoded third-party URL absent from the local site config slips right through.
   Such a leak occurred on 2026-10-27 — seven config fragments hardcoded a vendor gateway URL while `llm_gateway` in the site config pointed to a different endpoint,
   so scans matching against "live values in the local profile" missed all seven (fixed in `344c711`).
   Always scan for general patterns matching `https?://…`, dotted IPv4 literals, and `registry.*/` in addition to known site values,
   exempting only non-site literals such as `0.0.0.0`, `127.0.0.1`, and `localhost`.

   **Scan the entire repository tree, not just your diff.** That is a second, independent failure mode — a weak criterion misses third-party
   endpoints, whereas a narrow scope misses pre-existing endpoints. Both occurred independently on 2026-10-27: in the second case,
   `examples/minimal_agent_loop/api_driver_gemini.json` had hardcoded this deployment's own gateway URL in the repository;
   because it sat outside both newly added lines and modified files, diff-only scanning missed a value that was present in the site config all along
   and would have been caught by a full-tree scan (fixed in `a858430`).

   Intentional exceptions must have a clear rationale rather than being stripped blindly: dummy template values in `examples/sites/example.json`,
   sentinel hostnames such as `managed-driver.invalid`, and **data provenance citations** such as `roadef.org` inside `best_known.json`
   (which Step 1 explicitly requires preserving) are not site values.
7. Finally, run `launch_example.py --check-only` and verify that no unresolved placeholders remain aside from `{site:*}` bindings.

## Few Shots Open Problems: Ten Independent Tasks (Added 2026-10-27)

The ten open problems from [few-shots/few-shots](https://github.com/few-shots/few-shots)
(`p001`–`p010`, skipping sandbox problem `p000`) are packaged as ten independent task packages and ten independent runs:
`fewshots_p001_kissing_number_11d` … `fewshots_p010_mona_lisa_tsp`. Candidates emit
`certificate.json`, and the problem's bundled official verifier (Python 3.12 standard library only) recomputes the score. The primary metric is **the problem's native objective
value** (`score: "objective"`, e.g. `vertices`, `gates`, or `tour_length`) rather than a gap against a record:
records move over time, and baking a copied record snapshot into scoring makes stale metadata part of the experimental result — our copy of `p008`'s record was eleven
months out of date, so its Agent independently rediscovered a 106-gate circuit twice without ever knowing a 104-gate construction had already been published. Three other problems displayed a gap of
exactly `0.0`, misleadingly reading as "zero room left for improvement". We now omit static records from both scoring and task staging, and instead **grant network access to the Agent** so it can
look up the current state of the art for itself, while Host-executed solver evaluations remain strictly offline. Invalid or timed-out certificates receive an `infeasible_score` scaled to the problem's native domain
(`0` for maximization problems; far larger than any valid objective for minimization problems) rather than `1.0`.

- One problem per package, so optimization direction is native to each task (6 `minimize` / 4 `maximize`), and shard count is always `1`.
- Per-problem resource budgets: `900`–`1800 s`, `2`–`4` CPU cores, and `8`–`16 GiB` RAM, all within `max_cpu_per_lease: 4`.
- **All ten tasks share a single container image**, `docker/cpu_tasks/fsrec.Dockerfile` (the agent runner base image is already
  `python:3.12-slim`, matching what the verifiers require), so any "one image per task" assertion does not apply to these ten packages.
- All three splits stage the exact same problem instance (differing only by `-f` / `-t` ID suffixes), because each Few Shots open problem consists of a single public target instance
  with nothing to hold out. **The final score answers only "did the candidate beat the record?", not a generalization claim.**
- The primary improvement workflow for candidates is to store discovered certificates under `solver/certificates/<problem_id>.json` for evaluation replay and verification by the official
  verifier — Few Shots submissions are fundamentally mathematical certificates (data) rather than general-purpose solvers, so spending extended compute searching during the Agent's own development
  leases is the expected workflow and is not constrained by the per-instance evaluation timeout.
