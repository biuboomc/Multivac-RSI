# Reading a refusal

The platform refuses rather than degrades, and a refusal names the thing that is
wrong. Read it before changing anything: the field name, the file path or the
variable name is usually in the text.

Every message below was produced on a real checkout at commit `d3fdef6b`, by
breaking a known-good bundle one way at a time.

## Refusals you will actually meet

| It says | What is wrong | Fix |
|---|---|---|
| `the controller environment lacks RSI_DRIVER_KEY (required by agent.driver api_key_env) -- the run would fail when that code first reads it. Export it before launching (the site profile's credential_files, or the launching shell)` | the configuration names a variable that is not set. `--check-plugins` and a launch refuse; plain `--check` does not look at the variable at all, and `launch_example.py` runs its check with the site profile's environment sourced, so it can pass where `--check-plugins` in your own shell refuses | export it, or point the site profile's `credential_files` at a file holding it |
| `no site profile for this machine, and --site names none. put this deployment's profile at <config>/rsiplat/site.json (cp examples/sites/example.json there and fill it in), name one with RSIPLAT_SITE_PROFILE=/path/to/site.json, or -- on a machine that has no site values -- record that: touch <config>/rsiplat/no-site-profile` | `launch_example.py` found no site profile | write the profile. **The third option does not work for launching**: the marker satisfies the leak check, and the launcher reads only whether a profile was found |
| `agent runner image '{site:user_images}@sha256:…' still carries the unbound site placeholder {site:user_images}. A launch fills it from the site profile's values; add that name to this machine's site profile, or pass the reference directly` | a `{site:NAME}` the profile has no `values` entry for | add the name under `values`, or run through `launch_example.py`, which is what binds them. `python3 -m rsiplat.run_config` does not bind site values |
| `… needs the site profile's values.X` / `unbound placeholders` | same cause, other field | same |
| `task package path not found: …/platform-snapshot-<commit>/examples/run_configs/package` | a relative `package` in a configuration passed to `launch_example --config` | make `package`, `run_dir` and the source paths absolute: `--config` copies the file into the snapshot, where relative paths resolve against `examples/run_configs/` |
| `worker_ready task setup requires compute_worker transport` | `task_setup.plugin: "configured"` with `agent.transport: "local_process"` | the configured route runs the Agent in a leased unit. Set `compute_worker` and give `agent.worker` an image and a gate |
| `gate address is not dialable from the container; set advertise_host to an address the worker can reach` | `advertise_host` is a loopback address | use an address the unit can dial. `launch_example.py` binds `REPLACE_WITH_CONTROL_HOST` from the site profile's `control_host` |
| `compute backend has no Host shared mount capability` | a `configured` task setup on a backend with no `host_mount_path` / `agent_mount_path` | use `docker` (with `workspace_root` in its options) or `rjob`, or implement the pair |
| `evaluation workspace must be a separate direct run child` | the backend's `workspace_root` is a folder *inside* the run directory, so the per-lease child it creates is a grandchild | set `workspace_root` to `{run_dir}` itself |
| `solver-checker requires protected offline execution` | the evaluation plugin's `require_offline` is true on a backend that does not declare both `capabilities().protected_runtime` and `NetworkMode.NONE` | today only `rjob` declares both. Set `require_offline: false` and know what it gives up, or use a backend that honestly declares them |
| `mkdir: cannot create directory '/workspace/.rsi': Permission denied` | the `docker` backend runs a unit as root with `--cap-drop ALL`, so root has no `CAP_DAC_OVERRIDE`, and `/workspace` in the agent-runner image belongs to a non-root user | point `agent.worker.workdir` at a path writable regardless of ownership, such as `/tmp/agent` |
| `solver lease could not clear an instance` | the same missing capability, one stage later: root cannot remove the files `docker cp` placed with the host's ownership. No configuration fixes it | run this route on `rjob`, or on a backend that does not need `CAP_DAC_OVERRIDE` for Host-copied files |
| `unknown harness 'my-harness'; known open-source adapters: claude-code, codex, dsh, opencode, pi` | `agent.harness` is not in the built-in registry | `python3 -m rsiplat.harness_engine` prints the registry; another distribution may add to it through `rsiplat.harness_engines`, but may not take a built-in name |
| `instances must belong to exactly one split` | an instance id in two splits | an instance the Agent practised on cannot also hold the result out. Split them |
| `max_concurrent_gpus=12 exceeds the platform ceiling of 8 GPUs at once for one run` | a budget above the platform limit | lower it. Eight single GPUs per run is a platform limit, not a site setting |
| a rejection with code `resource_limit` | a lease asking for more than the budget, the role or the backend allows | the effective ask must satisfy all three. The gateway never clamps |
| `runs volume has … free bytes` | free space below the site profile's `storage.min_free_bytes` | `python3 -m rsiplat.storage status --runs-root <root> --store <store>`, then ask whoever owns the data to reclaim |
| `ValueError: plugin selection requires exactly one rsiplat.task_setups:configured; found 0` | no distribution metadata, so every entry-point group resolves empty | `PYTHONPATH=src python3 -m rsiplat.snapshot_metadata .` |
| `runs root not found: <path>` | `python3 -m rsiplat.runs` pointed at a directory that is not there | create it, or pass the site profile's `runs_root` |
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

That is what "a check is a floor, not a verdict" means concretely: a check
validates the configuration and imports the selected plugins, and does not
construct them, call a model, test a backend's real capabilities or confirm an
image exists.

`python3 -I skills/multivac-deploy/scripts/check_task_bundle.py <run_config>`
catches the first and the last of those, and several things no check looks at --
a checker that prints no JSON, a reference program that writes no output or
exits non-zero, an instance directory that is not there. It executes one split
per call, so run it for `validation` and `test` as well as `dev`.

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
