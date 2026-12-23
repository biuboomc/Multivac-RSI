# Run Storage: Limits and Reclamation

Date: 2026-10-22. Code: `src/multivac_rsi/storage.py`.

Run artifacts are saved under each run's own directory. Large files such as models and checkpoints
are stored once in a shared object store (`multivac_rsi.artifacts.ObjectStore`) and hard-linked
into individual runs, so disk space is reclaimed only when no run links to an object anymore.

## Limits

`storage` in the run configuration (populated from site configuration by `launch_example.py` and
overridable per run configuration):

| Field | Default | Effect |
| --- | --- | --- |
| `min_free_bytes` | 300 GiB | When free volume space falls below this threshold: `launch_example.py` refuses to launch; active runs reject `train.submit` and `infer.submit`; no run node is recorded |
| `warn_free_bytes` | 500 GiB | Below this threshold, `launch_example.py` emits `storage_warning` and active runs write `storage_low` at most once per hour |
| `max_run_bytes` | None | Rejects research submissions once the run directory (including linked store files) exceeds this threshold |

When a research submission is rejected, the Agent receives `TaskActionError`
(`storage limit reached: ...`) and `storage_limit_reached` is written to the trajectory. Queries,
waits, and evaluations are unaffected. Setting a field to `null` disables that limit.

## Reclamation

`python -m multivac_rsi.storage`: without `--apply`, prints the execution plan only—modifying no
files and creating neither lock files nor directories in the store.

```bash
python -m multivac_rsi.storage reclaim --runs-root RUNS_ROOT --store STORE --keep trajectories
python -m multivac_rsi.storage status --runs-root RUNS_ROOT --store STORE
python -m multivac_rsi.storage release RUNS_ROOT/RUN --level payload --store STORE
python -m multivac_rsi.storage gc --store STORE
python -m multivac_rsi.storage gc --store STORE --restore SHA256
python -m multivac_rsi.storage pin RUNS_ROOT/RUN [--node startup] --reason "..."
```

`reclaim`: runs the full workflow in one command—iterating over every run under `runs_root`,
releasing each according to `--keep`, and then garbage-collecting the store.

| `--keep` | Retained | Discarded |
| --- | --- | --- |
| `trajectories` (default) | Trajectories and `control/` (files <1 MiB are never touched) | All payloads, **including** the selected candidate |
| `selected` | Trajectories, plus the frozen copy of the selected candidate | All other payloads |
| `nothing` | Nothing | Entire run directory |

`--strays` also deletes leftover directories under `runs_root` that **are not runs** (directories
lacking `control/`, which all three `release` levels refuse to touch and would otherwise require
manual `rm`). `--now` skips the grace period: objects move to `trash` and are permanently deleted
within the same invocation, leaving nothing for `--restore` to recover afterward. Refused runs
(pinned, active, or within the quiet window) are listed under `refused` while processing continues
for the rest—a single refusal never aborts the batch. The store index and per-file digests are
computed once across the entire invocation rather than recomputed per run.

`status`: reports volume free space; store object count, unlinked bytes, bytes shared across
multiple runs, `trash`, and sharing failure count (`share_refusals`); per-run exclusive bytes and
reclaimable bytes upon release, pin status, release status, and nodes. "Thousands of objects in
the store yet zero models" only makes sense alongside `share_refusals`, so both are reported
together.

Three `release` levels:

| Level | Action | Data lost |
| --- | --- | --- |
| `compact` | Replaces large files (≥1 MiB) in the run whose content matches an existing store object with hard links to that object | None |
| `payload` | Additionally unlinks the run's hard links to store objects (except the frozen copy of the selected candidate, which `reclaim --keep trajectories` also discards), making them eligible for `gc`; standalone copies whose content is already in the store are deleted directly **in the same pass**, with no second pass needed | Large files; small evidence files and `control/` are preserved |
| `delete` | Deletes the entire run directory | Everything |

`release` refuses when: the run is pinned; a live controller points at the run directory;
`ledger.jsonl`, `monitor_trajectory.jsonl`, `gate_audit.jsonl`, or `heval/broker_state.json` was
modified within the quiet window (default 1 hour); or the directory is not a direct child of
`runs_root`. After execution it writes `control/storage_release.json`, and the run can no longer
be resumed.

`gc`: moves objects completed more than 24 hours ago **whose files ≥1 MiB have zero remaining run
links** into `trash/`; interrupted staging directories are moved as well; entries that have been
in `trash/` for over 24 hours are permanently deleted. Eligibility inspects only files ≥1 MiB
because `release` never deletes smaller files: `config.json` and `tokenizer_config.json` inside a
model directory keep their run hard links forever, so requiring every file in a payload to have
zero links would let a 3 KB config pin an 8 GiB checkpoint in the store permanently. Reported byte
counts likewise tally only space that will actually return to the volume (files with link count
1). Passing `--grace-h 0 --trash-grace-h 0` moves and deletes in the same invocation with no undo
window. `--apply` acquires an exclusive lock on the store and refuses if any run controller is
alive (older controllers did not acquire locks when linking objects).

## Concurrency Safety

Linking objects (`ArtifactStore.add_path` and sharing private snapshots) holds a shared lock on
the store; if an object is collected after lookup, linking falls back to a private copy. A private
snapshot is replaced only after a complete linked copy has been constructed.

A sharing failure **never** fails a run: the caller keeps its private copy and continues. The cost
used to be complete silence—two runs each pinned two private copies of a 27B base model
(103.54 GiB and 104 GB) while the object store held zero models, discoverable afterward only by
counting inodes. Every refusal now appends a line to `share_refusals.jsonl` at the store root with
`reason` (`adopt_rename` when moving into the store was rejected; `link_payload` when the payload
already existed in the store but could not be hard-linked back into the run), `errno`, snapshot
path, and `sha256`. Recording this line is itself best-effort: if even `share_refusals.jsonl`
cannot be written, the run still proceeds.

## Operational Conventions

## Reclaim Across the Two Consoles

Whole-root reclamation is the only storage operation here that **does not target an individual
run**: `d` releases a single run or group and confirms against that run's or group's own name,
whereas whole-root `reclaim` sweeps the entire `runs_root`, where a single slip affects every run
underneath. Nor are the two consoles reachable by the same audience—the terminal is already a
shell on the host, while the web UI can be opened by anyone holding its URL. Accordingly,
`multivac_rsi.storage.CONSOLE_RECLAIM` defines what each surface may request:

| | `keep=trajectories` / `selected` | `keep=nothing` | `--strays` | `--now` |
|---|---|---|---|---|
| Web (`POST /api/reclaim`) | Allowed | **Refused** | **Refused** | **Refused** |
| Terminal (`D` key) | Allowed | Allowed | Allowed | **Refused** |
| CLI | Allowed | Allowed | Allowed | Allowed |

`keep=nothing` deletes the runs themselves, and `--strays` deletes non-run directories that
`release` levels deliberately leave untouched; neither should sit one click away in a browser.
`--now` is refused in both consoles: it bypasses the grace period, puts nothing in `trash`, and
**leaves nothing recoverable afterward**—the one irreversible reclamation mode belongs exclusively
to someone typing it deliberately at a shell prompt.

Both consoles **confirm by requiring the full `runs_root` path**, typed by hand. Typing one run's
name is the wrong commitment for an operation affecting every run, and a short confirmation word
can be typed without looking.

Running `--apply` against live data is an operator action. Recommended workflow: `reclaim` (dry
run first to inspect per-run plans and totals) → `reclaim --apply`. Omit `--now` to preserve a
recovery window and run `gc --apply` a day later to empty `trash`; pass `reclaim --apply --now`
only when no recovery window is needed. Disposing of an individual run can still use `release`.

## Terminal Console

`python -m multivac_rsi.runs` is the interactive front end to the operations above, listing all
runs on a single screen where selecting one lets you inspect or reclaim it. Both root paths
default to the site configuration (`runs_root` and `values.rsi_root`) without manual flags. It
bypasses no safeguards: deletion still goes through `storage.release` and still refuses pinned
runs, runs with a live controller, and runs whose evidence changed within the quiet window.

```bash
python -m multivac_rsi.runs                      # List runs without scanning sizes
python -m multivac_rsi.runs --sizes              # Also measure sizes (scans full volume; tens of minutes)
python -m multivac_rsi.runs --list               # Print table once and exit
python -m multivac_rsi.runs --runs-root R --store S   # Explicit paths when not using site config
```

| Key | Action |
| --- | --- |
| `↑` `↓` `j` `k` `PgUp` `PgDn` `Home` `End` | Move selection |
| `Enter` | Inspect the selected run |
| `d` | Reclaim: choose `compact` / `payload` / `delete`, review the plan, then confirm; `delete` requires typing the full run name |
| `p` | Pin / unpin the selected run (neither prompts for nor records a reason) |
| `P` | `pin --node --reason`: preserve the entire run or one specific node recorded in it, and record why. A node and a run are **two distinct** objects—pinning one does not pin the other; leaving node blank pins the entire run |
| `g` | Garbage-collect store objects with no remaining run links; the plan lists object digests, which `G` takes as input |
| `G` | `gc --restore`: move an object from `trash` back into the store. Undoes collection and **deletes nothing**; once `trash` expires there is nothing left to restore |
| `c` | Mark / unmark a run for comparison via `C`. Runs removed via `delete` automatically drop out of the selection on reload |
| `C` | Comparison screen: starting point, best overall score, best candidate score, gain over starting point, and attempt/improvement counts for each marked run. Comparability is decided by `run_compare.compare` (the exact same call as the web UI), with reasons for non-comparability listed explicitly |
| `z` | Toggle size measurement; turning it off **stops** an in-progress scan rather than letting it keep reading the disk |
| `w` | Toggle the web console (default port 8765) and display its full URL |
| `?` | Web connection help: local SSH config snippet, reconnect command, and ad-hoc port-forwarding command |
| `n` | Launch a new run: pick an example, assign a run ID, optionally continue a lineage (`--parent-run`) and starting node (`--from-node`), run preflight checks first, then confirm launch. Leaving both optional fields blank starts from scratch |
| `x` | Stop the selected run's controller (requires typing the full run name) |
| `y` | Replay a run using the selected run's original launch inputs (also checks first before confirming) |
| `T` | Task summary screen: groups runs per task by layer depth, showing where each started and what it reached |
| `s` | Cycle sort order: activity time / size / name / scored count (sorting by size is unavailable until sizes are measured) |
| `/` | Filter by run name, task, or model |
| `r` | Reload |
| `q` | Return to previous screen, or quit |

Inspecting a single run (`Enter`) offers an additional set of keys: `v` for what happened, `J` for
the **raw trajectory**, `b` for budget spent, `l` for loop position, `m` for monitor findings,
plus the same `d` / `p` / `P`. `v` is an **interpreted view** of the trajectory—waits are
collapsed and each line keeps only fields recognized by `run_facts.highlights`; `J` shows the raw
lines **themselves**, with every field intact and numbered by position in the file.

### Web Console

The same data can be viewed in a browser: press `w` inside the terminal console, or pass `--web`
to run the web server standalone. It reads the exact same `run_facts`, plots the exact same
`step_chart` curve, and routes deletions through the exact same `storage.release`—it is not a
separate implementation.

```bash
python -m multivac_rsi.runs --web                     # Web server only
python -m multivac_rsi.runs --web --web-port 8700      # Override default port 8765
python -m multivac_rsi.runs --web --web-allow-release  # Enable reclamation from the browser
```

The server binds exclusively to `127.0.0.1` on fixed default port **8765**. On startup it prints
the full URL `http://127.0.0.1:8765/<secret>/`; keep the generated secret path segment when
opening it.

**Running locally**: open the printed URL directly. **Running remotely over SSH**: add the
following under the `Host` entry you normally connect to in `~/.ssh/config` on your local machine
(`%USERPROFILE%\.ssh\config` on Windows):

```sshconfig
Host your-ssh-alias
    LocalForward 127.0.0.1:8765 127.0.0.1:8765
```

Then open a fresh connection (`ssh your-ssh-alias`), start the web console on the remote host, and
open the printed URL in your local browser. Editing `~/.ssh/config` does not affect already-open
SSH sessions. To avoid reconnecting, open a second local terminal and run:

```bash
ssh -N -L 8765:127.0.0.1:8765 your-ssh-alias
```

Because the remote process cannot detect whether local port forwarding is active, it never prints
"forwarding not enabled." Standalone `--web` mode prints both forwarding instructions directly; in
the TUI, press `?` to view them. If your connection already forwards the port, open the URL
directly without starting a second tunnel. The optional site profile field `operator_ssh` fills in
the host alias in these instructions; when unset, replace the placeholder manually.

`w` uses the same `--web-port`. If you change the port, update `LocalForward` to match; if the
port is already in use, startup fails with an explicit error rather than silently picking a random
port. Remote processes never attempt to launch a browser on a remote desktop.

Deployments behind an existing authenticated reverse proxy may still set `web_public_base`
explicitly (an `http(s)` base URL; include `{port}` for port-routing proxies, or write a fixed URL
for path-routing proxies). The console does not read platform authentication scripts, inspect
Jupyter environment variables, or auto-detect proxies. When the proxy handles authentication,
`--web-behind-proxy` omits the URL secret segment; this mode still permits loopback binding only.

**Read-only by default.** Without `--web-allow-release`, every reclaim, collect, and restore
endpoint returns HTTP 403 (**not even dry-run plans are served**, since a plan exposes object
digests), leaving only reversible actions such as pinning enabled—a forgotten browser tab should
never be able to erase site evidence. Even with `--web-allow-release` enabled, deletion still
requires reviewing the plan and typing the full run name, just like the terminal; safeguards live
in `storage.release`, not in the UI.

**The `storage` screen** shows volume headroom (against the default `min_free_bytes` floor applied
to runs—below which new launches and running Agents' submissions are rejected), object / staging /
trash counts in the store, `gc` planning and execution, and trash restoration. Group-level
reclamation is also available on the page: when the run list is grouped by task / driver /
harness, each group header offers "reclaim all," which generates a plan and requires typing the
full **group name**—not an individual run name, because the group name is what is displayed in
front of the operator.

This screen deliberately does **not** run `storage status`: attributing every byte to a run means
walking every file under `runs_root`, which takes several minutes and belongs to `--sizes` / `z`.
Instead, it performs a single `statvfs` call and a handful of shallow directory listings.

The web UI loads zero external resources (no CDNs, no web fonts, no external stylesheets), since
the machine at the far end of the SSH tunnel may have no outbound internet route at all. Cross-site
form submissions cannot reach mutating endpoints either: every write request requires a custom
HTTP header.

### Volume Readings Run in the Background

The volume capacity banner above the list comes from `statvfs`. On shared network filesystems,
`statvfs` **can hang** and **can raise errors outright**; calling it synchronously during screen
redraws meant gambling on every keypress—which once froze the console and dumped a traceback
across its own screen. A background thread now polls `statvfs` at most once every 10 seconds,
retains the last good reading, and displays `volume unreadable (<error type>)` in the header on
failure rather than crashing the session.

### Launch, Stop, and Rerun

Launching from the console **is** `scripts/launch_example.py`, not a reimplementation: snapshots,
site bindings, storage floors, and credentials scoped strictly to the controller environment all
follow the exact same code path. The console merely locates the site profile, lists available
examples and fragments, invokes the launcher, and reads back what it recorded.

```bash
python -m multivac_rsi.runs --web --web-allow-launch    # Enable launch/stop from the browser
```

All three actions follow a preview-then-confirm flow:

- **Launch** runs `--check-only` first, writing out the bound configuration and running plugin
  checks **without starting a controller**; only after checks pass does it ask whether to launch
  for real.
- **Stop** sends `SIGTERM` once. `run_config` runs full cleanup on the first signal and treats a
  second signal as fatal, so the console neither escalates to `SIGKILL` nor re-sends `SIGTERM`.
  Confirmation requires typing the full run name.
- **Rerun** reads `launch_inputs.json` from the selected run. Recording this file was introduced
  alongside rerun support—previously, launching persisted only the **post-binding configuration**
  and controller PID while printing the raw inputs (which example and which fragments were passed)
  to stdout and discarding them, leaving a finished run unable to say how it was invoked. Older
  runs lack `launch_inputs.json`; for those, the console states explicitly that replay is
  unavailable rather than guessing.

`--web-allow-launch` and `--web-allow-release` are **two separate** permissions on the web
console: reclaiming disk space and spending site compute are distinct authorities, and granting
one never implies the other.

### Comparison and Task Summary

- **compare** (`c` to mark, `C` to view in the terminal): capped at 8 runs on the web UI—the
  palette has 8 distinct series colors, and a 9th run would reuse a hue already assigned to
  another run, so the UI rejects a 9th selection rather than cycling colors; the terminal does not
  color-code by run and has no such cap. Selected runs' best-so-far curves are plotted on a shared
  axis against cumulative tokens spent across each run's entire layer stack. Whenever runs differ
  in metric, optimization direction, task, or **starting point**, those caveats are printed
  directly above the chart (above the table in the terminal)—sharing an axis does not make curves
  a controlled comparison. Both consoles call `run_compare.compare`, so they never disagree on
  whether two runs are comparable. Runs without a curve are never silently omitted; they appear as
  "no curve" along with the reason.
- **tasks** (`T` in the terminal): groups all runs of each task by **layer depth**.
  - `reference` is the starting model's own score; an asterisk (`*`) marks groups whose runs did
    not all share the same starting point.
  - `reached` is the best score achieved by a **candidate**. It is not the endpoint of the
    best-so-far curve—that curve starts at `reference`, so reporting its endpoint for a group
    where no candidate beat the baseline would credit the starting model's score as research
    progress.
  - `gained` is the furthest improvement any single run achieved over its own starting point,
    expressed in the metric's native units where positive always means better. It is never
    negative: a run that regressed has zero gain, while the magnitude of regression is visible
    from which side of `reference` its `reached` score falls on.
  - Tasks lacking runs at a second layer depth state explicitly that no cross-depth comparison is
    available. A group of one run is not a control group.

All values are reported in the problem's native units with no "percentage complete"—which would
imply an upper bound nobody has measured.

### Sizes Are On-Demand

Measuring a full volume requires walking every file of every run and takes tens of minutes, so
**by default the console neither scans the disk nor displays size columns** until requested via
`--sizes` or `z`. Once requested, sizes populate incrementally as scanning progresses, seeded from
the previous completed scan; cached results live at `$XDG_CACHE_HOME/multivac-rsi/sizes-*.json`
with cache age shown in the table header, and missing or corrupt cache files are ignored cleanly.

The two size columns mean different things: `size` is total bytes under that run's directory,
whereas `reclaim` is the disk space actually recovered if that run alone is released. The
difference between them is store payload shared with other runs—deleting a single run does not
free shared objects. `reclaim` is displayed only after full-volume attribution finishes.

### Inspecting a Run

The detail screen opened by `Enter` reuses Monitor's research curve
(`multivac_rsi.monitoring.curves.step_chart`), ensuring the terminal and Monitor render the exact
same curve rather than two independent calculations: each submission's score plotted against
cumulative tokens spent across the **entire layer stack** at that moment, annotated with best
score, which submissions achieved improvements, and the Agent's own stated rationale for each
change. Vertical height always means "better"—minimized metrics are plotted inverted so progress
does not render visually as decline—while axis labels retain the problem's native numerical
values.

Counters on the screen label their respective scopes explicitly: each layer in a stack keeps its
own ledger, so `calls` reflects the current layer while curve tokens span the entire stack.
