# Reading a refusal

The platform refuses rather than degrades, and a refusal names the thing that is
wrong. Read it before changing anything: the field name, the file path or the
variable name is usually in the text.

Every message below was produced on a real checkout — most at commit
`d3fdef6b`, the `checker_only`, `gold` and `multivac_rsi.activity` ones later — by
breaking a known-good bundle one way at a time.

**Where a message comes from matters when you go looking for it.** Three
different things refuse here: the platform core (`src/multivac_rsi/`), the evaluation
plugin that implements this task shape
(`plugins/multivac-rsi-evals-solvers/`), and the launcher script
(`scripts/launch_example.py`). A message from a plugin is not in the core, so
grepping the wrong tree for it reads like the text being invented. The rows
below name the source whenever it is not the core, and
`tests/test_user_manual_and_skill.py` pins each of those claims.

## Refusals you will actually meet

| It says | What is wrong | Fix |
|---|---|---|
| `the controller environment lacks RSI_DRIVER_KEY (required by agent.driver api_key_env) -- the run would fail when that code first reads it. Export it before launching (the site profile's credential_files, or the launching shell)` | the configuration names a variable that is not set. `--check-plugins` and a launch refuse; plain `--check` does not look at the variable at all, and `launch_example.py` runs its check with the site profile's environment sourced, so it can pass where `--check-plugins` in your own shell refuses | export it, or point the site profile's `credential_files` at a file holding it |
| `no site profile for this machine, and --site names none. put this deployment's profile at <config>/multivac-rsi/site.json (cp examples/sites/example.json there and fill it in), name one with MULTIVAC_RSI_SITE_PROFILE=/path/to/site.json, or -- on a machine that has no site values -- record that: touch <config>/multivac-rsi/no-site-profile` | `launch_example.py` found no site profile | write the profile. **The third option does not work for launching**: the marker satisfies the leak check, and the launcher reads only whether a profile was found. The directory is `multivac-rsi` with a hyphen — the distribution's spelling, not the package's |
| `agent runner image '{site:user_images}@sha256:…' still carries the unbound site placeholder {site:user_images}. A launch fills it from the site profile's values; add that name to this machine's site profile, or pass the reference directly` | a `{site:NAME}` the profile has no `values` entry for | add the name under `values`, or run through `launch_example.py`, which is what binds them. `python3 -m multivac_rsi.run_config` does not bind site values |
| `… needs the site profile's values.X` / `unbound placeholders` | same cause, other field | same |
| `task package path not found: …/platform-snapshot-<commit>/examples/run_configs/package` | a relative `package` in a configuration passed to `launch_example --config` | make `package`, `run_dir` and the source paths absolute: `--config` copies the file into the snapshot, where relative paths resolve against `examples/run_configs/` |
| `worker_ready task setup requires compute_worker transport` | `task_setup.plugin: "configured"` with `agent.transport: "local_process"` | the configured route runs the Agent in a leased unit. Set `compute_worker` and give `agent.worker` an image and a gate |
| `gate address is not dialable from the container; set advertise_host to an address the worker can reach` | `advertise_host` is a loopback address | use an address the unit can dial. `launch_example.py` binds `REPLACE_WITH_CONTROL_HOST` from the site profile's `control_host` |
| `compute backend has no Host shared mount capability` | a `configured` task setup on a backend with no `host_mount_path` / `agent_mount_path` | use `docker` (with `workspace_root` in its options) or a cluster backend plugin that implements the pair |
| `evaluation workspace must be a separate direct run child` | the backend's `workspace_root` is a folder *inside* the run directory, so the per-lease child it creates is a grandchild | set `workspace_root` to `{run_dir}` itself |
| `solver-checker requires protected offline execution` | the evaluation plugin's `require_offline` is true on a backend that does not declare both `capabilities().protected_runtime` and `NetworkMode.NONE` | neither `local` nor `docker` declares both. Set `require_offline: false` and know what it gives up, or use a cluster backend plugin that honestly declares them |
| `mkdir: cannot create directory '/workspace/.rsi': Permission denied` | the `docker` backend runs a unit as root with `--cap-drop ALL`, so root has no `CAP_DAC_OVERRIDE`, and `/workspace` in the agent-runner image belongs to a non-root user | point `agent.worker.workdir` at a path writable regardless of ownership, such as `/tmp/agent` |
| `solver lease could not clear an instance` (**evaluation plugin**) | the same missing capability, one stage later: root cannot remove the files `docker cp` placed with the host's ownership. No configuration fixes it | run this route on a cluster backend plugin, or on a backend that does not need `CAP_DAC_OVERRIDE` for Host-copied files |
| `unknown harness 'my-harness'; known open-source adapters: claude-code, codex, dsh, opencode, pi` | `agent.harness` is not in the built-in registry | `python3 -m multivac_rsi.harness_engine` prints the registry; another distribution may add to it through `multivac_rsi.harness_engines`, but may not take a built-in name |
| `instances must belong to exactly one split` (from the **evaluation plugin**, `plugins/multivac-rsi-evals-solvers/…/solver_checker.py`) | an instance id in two splits | an instance the Agent practised on cannot also hold the result out. Split them |
| `task package agent view must not contain host-only marker 'gold'` | the agent-visible text or the opening brief contains `gold`, `heldout`, `reward.json`, `profile_path` or `dataset_path` anywhere, case-insensitively (`golden` is the only exemption) — `assert_no_host_leak` in `src/multivac_rsi/task_package.py` | reword. The sentence most likely to trip it is the one explaining the information boundary correctly: say "the reference answer the Host holds" |
| `a checker-only file survived the solver view of <id>` (**evaluation plugin**) | nothing that has been reproduced. The check applies the same predicate that decided what to drop, so every file it could name was already dropped; a review measured 99 layout and glob combinations and never produced it. The case its own docstring claims — a glob that misses a nested copy of the file — passes silently instead | do not rely on it. Pattern each file at every depth it can appear at: `answer.json` **and** `**/answer.json` (fnmatch's `**/` needs a slash in the path, so alone it lets the top-level file through), and read what `check_task_bundle.py` says is still visible |
| `a prompt file is declared checker_only: a session would read what only the checker may` (**evaluation plugin**) | a file listed in `checker_only` is also one of the plan harness's prompt files | one or the other. A file cannot be both hidden from the candidate and read to it |
| `checker_only lists instance-relative globs` / `checker_only entries are instance-relative globs: <pattern>` (**evaluation plugin**) | `checker_only` is a string instead of a list, or an entry is absolute or contains `..` | instance-relative globs in a list |
| `N instance(s) contain a symlink, and an instance may not` (from `check_task_bundle.py`, not the platform) | an instance holds a symlink. **Five shapes, five reasons, four of them measured** against the Host's `shutil.copytree(symlinks=False)`: a link to a directory delivers that tree under paths no scan of the source can see, a link to a `checker_only` file carries its bytes past the glob written for the target, a link out of the instance carries a foreign file's bytes in, and a broken link makes the Host's own copy raise mid-evaluation. The fifth — a link to an ordinary file inside the instance — behaves, and is refused on the argument that it is a second readable path to the same bytes that every glob would have to cover | replace the link with the file or directory itself. When that means copying a large input per instance, two other ways out: put the shared input in the bundle's own data directory and point the configuration at it, or configure `checksums`, which brings the source under the platform's own refusal (`source data must not contain links:`) — that refusal runs **only** while verifying checksums, and the skill's generator writes none, so without it nothing of the platform's says this |
| `python -m multivac_rsi.activity: error: not a directory: <path>` | `multivac_rsi.activity` pointed at a path that does not exist | fix the path. A directory that exists but holds no run does **not** refuse: it exits 0 with `rows: 0` |
| `python -m multivac_rsi.activity: error: --inferred prints the inferred calls alone; not with --rows, --survey or --no-inferred` | `--inferred` passed together with `--rows`, `--survey` or `--no-inferred` | one reading per call. No flag gives both: the summary's `inferred` carries what the section says about itself — `schema`, `rule_version`, `measured`, `engines`, `labels`, and `reliability` only when at least one engine is on — plus its counts (`calls` inferred, how many left `unknown`, which engines with calls are `engines_off`), but not the per-call answers. Two things that section is read as saying and does not: an engine that is **on** is `{"on": true}` and carries no `why` (only an off one says why), and the summary's `engines` lists only the engines that made a call in this run — `--inferred` and the library answer keep the whole measured table. `--inferred` prints those calls; `--rows` prints the rows, with no inference done at all |
| `max_concurrent_gpus=12 exceeds the platform ceiling of 8 GPUs at once for one run` | a budget above the platform limit | lower it. Eight single GPUs per run is a platform limit, not a site setting |
| a rejection with code `resource_limit` | a lease asking for more than the budget, the role or the backend allows | the effective ask must satisfy all three. The gateway never clamps |
| `runs volume has … free bytes` (from the **launcher script**, `scripts/launch_example.py`) | free space below the site profile's `storage.min_free_bytes` | `python3 -m multivac_rsi.storage status --runs-root <root> --store <store>`, then ask whoever owns the data to reclaim |
| `ValueError: plugin selection requires exactly one multivac_rsi.task_setups:configured; found 0` | no distribution metadata, so every entry-point group resolves empty | `PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata .` |
| `runs root not found: <path>` | `python3 -m multivac_rsi.runs` pointed at a directory that is not there | create it, or pass the site profile's `runs_root` |
| the test suite errors during collection, looking like broken code | same missing metadata | same fix. This is [known issue](../../../docs/KNOWN_ISSUES.md) 3 |
| the controller reaches the model gateway or a worker and gets 502 | the request went through the controller's HTTP proxy | put those addresses in the site profile's `no_proxy` |
| DSH file tools fail with a permission error inside a worker | the kernel offers only Landlock ABI 1 | set `RSI_DSH_FILE_TOOLS=shell`, or `shell_with_read` when images are needed |
| the run used code you did not commit | `launch_example.py` archives the committed `HEAD` | commit, then launch. A bundle outside the checkout is not archived, so its edits do apply |

## What a passing check does not catch

Measured by breaking the same good bundle and running `--check-plugins` on each.
All three of these **passed**:

| The mistake | Where it actually surfaces |
|---|---|
| an instance with no value in `references.json` | when the plugin prepares the source, or as a wrong score |
| a floating image tag instead of `name@sha256:…` | when the plugin prepares, before it leases anything |
| an unknown key in `compute.options` | when the backend factory is called with it |
| a harness that is not installed where the Agent will run | the run's first turn: `unknown harness` for a name outside the registry, and a missing binary for a name inside it. Checks do not import engines |
| a task with no headroom — a reference program that already achieves every reference value | never. The run completes and every score is 0 |
| the same on *some* instances only | never, and the mean hides it: those instances contribute a tie to every attempt, so they dilute the held-out comparison while looking ordinary. `check_task_bundle.py` names them |
| an instance directory holding the answer, with nothing declared `checker_only` **or** with a glob that misses one depth of it | never, in the direction that matters: the candidate program reads the answer, every check passes and the scores look excellent. The plugin's own post-copy check cannot fire (above). `check_task_bundle.py` reports, per instance of every split, the answer-shaped files that are still readable after the declared globs are applied |
| `score: objective` with `objective: maximize` | never as a refusal: the plugin declares the metric direction `minimize` whatever the configuration says and the broker picks the winner with `min()`, so the run selects the worst candidate it measured. `check_task_bundle.py` refuses the combination |

That is what "a check is a floor, not a verdict" means concretely: a check
validates the configuration and imports the selected plugins, and does not
construct them, call a model, test a backend's real capabilities or confirm an
image exists.

`python3 -I skills/multivac-deploy/scripts/check_task_bundle.py <run_config>`
catches the reference-value rows and the three at the bottom of that table, plus
several things no check looks at -- a checker that prints no JSON, a reference
program that writes no output or exits non-zero, an instance directory that is
not there. It executes one split per call, so run it for `validation` and `test`
as well as `dev`. What it is not: a lease. It runs the bundle's own programs as
you, with your environment minus the credential-shaped variables (`dropped_env`
in its output) and with your network access, so point it at bundles you trust
and use `--no-run` for the rest.

One more place a success field and an exit status disagree:
`scripts/launch_example.py` without `--check-only` prints `"check_ok": true` and
exits **1** when its driver probe cannot bill a completion against
`agent.driver`. The configuration check really did pass; the launch was refused
after it, and nothing started. Grade a launch on the exit status.

## Two endings that are not the same

- **`missing_session_report`** — the session never wrote anything, not even a
  heartbeat.
- **`transport_lost`** — the session was writing heartbeats and the transport was
  cut from the far end. The cause is still unknown; configured timeouts and
  channel idleness have been ruled out ([known issue](../../../docs/KNOWN_ISSUES.md) 12).

## Where to look, in order

1. `<run_dir>/control/monitor_result.json` — `ok`, and the stop reason.
2. `<run_dir>/agent_process/report.json` — `stop`, `agent_stop`, `returncode`.
3. `<run_dir>/compute_device.jsonl` — every backend call and its outcome.
4. `<run_dir>/monitor_trajectory.jsonl` — the last events before it stopped.
5. `<run_dir>/ledger.jsonl` — what had been billed.

A layered run has two levels: the top `control/monitor_result.json` is the
*parent* session, and the research run is under `children/l001-*/run/` with a
result of its own. A parent `ok: false` with a child `ok: true` is possible and
has happened.

Full list of known defects, with symptoms:
[known issues](../../../docs/KNOWN_ISSUES.md).
