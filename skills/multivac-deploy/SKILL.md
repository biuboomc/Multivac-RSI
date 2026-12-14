---
name: multivac-deploy
description: Put a task onto Multivac-RSI (the recursive-self-improvement research platform, Python package `multivac_rsi`) on compute the user already has. Use when someone wants to run their own task, benchmark, solver or model-improvement loop on this platform; to wire their machine, container host or cluster in as a compute backend; to turn a problem of theirs into a task package, evaluation and run configuration; or when a `multivac-rsi` / `python3 -m multivac_rsi.*` command refuses and they need to know why. Covers probing the environment, choosing or writing a backend, the site file, the task bundle, `--check`, a first run, and reading the result.
---

# Putting your task on Multivac-RSI

You are wiring someone else's task onto someone else's compute. The platform is
a loop -- observe, change, experiment -- and what the loop does is described by
configuration, not code. So the job is almost never "write a module". It is:
decide which compute backend honestly describes this environment, write a task
package and a run configuration, and get both past the checks before a model
spends anything.

Work through the steps in order. **Each step has a success test. Do not go on
until it passes.** When one fails, the step says where to look; a failure here
costs seconds, and the same failure inside a launched run costs a budget.

One name collision to get out of the way: the platform also has "skills" of its
own, the markdown files in `src/multivac_rsi/runner/skills_data/` that are seeded
into a research Agent's harness profile. Those are for the Agent inside a run.
This one is for you, outside it.

## Hard rules

These hold at every step and are not yours to relax.

1. **A site's real values -- hostnames, addresses, storage roots, registries,
   quota groups, credential paths -- never enter the repository.** They live in
   one per-machine file outside every checkout. Configurations that go into the
   repository write `{site:NAME}`.
2. **Never a key, only the name of the variable holding it.** Configurations
   carry `api_key_env`; the value is exported in the launching shell or read
   from a file the site profile names. Do not echo a key, do not pass one in
   argv, do not write one into a configuration, a log or a report.
3. **A backend declares only what it actually enforces.** The gateway compares a
   request against the declaration and *refuses*; it never quietly degrades. A
   dishonest `capabilities()` turns a refusal into a silent loss of isolation.
4. **Do not delete or reclaim anything you did not create**, and on a shared
   machine do not touch other people's run directories, worktrees or processes.
   Print the command and hand it to whoever owns the data.
5. **The research is the Agent's.** Your job ends at the configuration. Do not
   pick candidates, order the rounds, or write the Agent's rationale.
6. **Check before you launch, and say what a check did not cover.** `--check`
   passing does not mean a run starts.

## Step 0 — Find the checkout and read nothing else yet

```bash
cd <checkout>
ls -d src/multivac_rsi/run_config.py README.md examples/run_configs
```

Success: all three paths are echoed back. The package is `multivac_rsi`; the product
is Multivac-RSI. (`-d` matters: without it `ls` prints the *contents* of
`examples/run_configs`, which buries the answer in 90 filenames.)

Every platform command in this skill is run from the checkout with
`PYTHONPATH=src`, never from an installed copy:

```bash
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
```

The second one is for the reader's sake, not the platform's: without it every
`python3 -m multivac_rsi.…` leaves `__pycache__` directories in the checkout, which
on a checkout you are only borrowing is a change you did not mean to make.

An install also gives console scripts (`multivac-rsi-run`, `multivac-rsi-monitor`,
`multivac-rsi`), which are the same entry points under different names. The
module form works in a fresh checkout with nothing installed, so it is the one
used here. The mapping is in
[the user manual](../../docs/USER_MANUAL.md#appendix-a--command-names-with-and-without-an-install).

## Step 1 — Probe the environment, then choose a backend

```bash
python3 -I skills/multivac-deploy/scripts/probe_environment.py --repo . [--egress-probe]
```

Success: it prints a JSON object and exits 0. Read these fields before deciding
anything:

| Field | What it decides |
|---|---|
| `python.supported` | false means stop: the controller needs 3.10 or newer |
| `repo.metadata_generated` | false means step 2 is not done yet; its `fix` is the command |
| `docker.usable` | a container runtime *answering*, not a client binary on PATH |
| `gpu.present` | whether GPU roles are even possible here |
| `cpu.count`, `memory.available_mib` | one controller per layer; budget from this |
| `harnesses` | which Agent harness binaries exist *on this machine* -- only relevant when the Agent runs beside the controller |
| `site_profile.present` | whether step 3 is already done |

Then pick a backend:

- **`local`** — processes beside the controller. Good for checking a bundle, and
  **it cannot start a `configured` run**: it shares the controller's filesystem,
  enforces no network isolation, and offers no Host-visible shared mount, which
  is what a configured task setup seeds the Agent's workspace in. Measured, after
  every check passed: `local_process` →
  `worker_ready task setup requires compute_worker transport`; switch the
  transport → `BackendError: compute backend has no Host shared mount
  capability`. Never put private evaluation data behind it.
- **`docker`** — sibling containers on this host. The smallest backend a run has
  been seen to **start** on: measured, the Agent's session runs real turns and
  the reference program is executed in a unit of its own, and then a
  `solver-checker` evaluation fails with `solver lease could not clear an
  instance` — the backend runs a unit as root with `--cap-drop ALL`, so root has
  no `CAP_DAC_OVERRIDE` and cannot remove files `docker cp` placed with the
  host's ownership. Right for watching the loop move; not yet shown to finish a
  run. It needs `workspace_root` in its options, and an image your daemon can
  run that carries the harness binary.
- **a cluster scheduler plugin** — any registered `multivac_rsi.compute_backends`
  plugin for an existing cluster (Slurm, Kubernetes, or a site batch scheduler),
  configured through the site profile. On any scheduler, settle the **quota
  target** before the first run: the target is split by card count, every run
  needs at least one 0-card lease (the Agent's own; a `solver-checker`
  evaluation adds two more), and a target with no 0-card quota or no machine
  matching its own selector makes a run that passed every check sit in the
  queue — 1800 s, or 7200 s for a lease in a card-capable role, before
  `stop: placement_timeout` ends it. The deployment's standing answer goes in
  the profile, and per-run overrides go in a run-level `placement` block, which
  reaches every unit where `compute.options` reaches one. Written out: [user
  manual](../../docs/USER_MANUAL.md#where-a-lease-is-allowed-to-land).
- **a backend you write** — anything else: Slurm, Kubernetes, a cloud API, an
  ssh machine pool, an instrument. Nine methods; see
  [references/backends.md](references/backends.md). Do not fake one of the three
  above to stand in for your scheduler.

One line this decides for you, whichever of the three you pick: the evaluation
plugin's `require_offline`. It asks the backend for `protected_runtime` **and**
`NetworkMode.NONE`, and neither `local` nor `docker` declares both — only an isolated cluster backend plugin does — so on `local` or `docker` a
run has to set it false, and the refusal if you do not is
`solver-checker requires protected offline execution`. False is what lets a
candidate reach the network while it is being scored, so it is a thing to say
out loud rather than a default to inherit.

The probe's `recommendation` is a recommendation. It cannot see your
scheduler's policy, your isolation requirements or who else uses the machine.
When it says `local`, it has also told you how far you can get, and that is
worth saying to the user **now** rather than after you have built a bundle: on
one machine with no usable container runtime you can write the task, pass every
check, and not start a run. Getting to a run from there means one of — a
container runtime they can actually reach (check whether `sudo -n docker info`
answers, not just `docker info`), access to a cluster, or a backend of their own
that implements `host_mount_path` / `agent_mount_path`.

Say that before step 4, not after.

## Step 2 — Make the checkout usable

**Only if step 1 reported `repo.metadata_generated: false`.** When it was true,
this is already done: run the second line as the success test and write nothing.

```bash
PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata .
python3 -m pytest -x -p no:cacheprovider --basetemp=<a directory of your own> \
    tests/test_plugin_selection.py
```

Success: the first writes `src/multivac_rsi.egg-info/entry_points.txt` and more, and
the second passes.

The two pytest flags are the same courtesy as `PYTHONDONTWRITEBYTECODE`, for the
same reason: without them pytest writes a `.pytest_cache` into the checkout you
are borrowing, and its temporary files land in a shared default path that
another suite running on the machine is already using. Use them on every pytest
command in a checkout that is not yours, and keep the base temp path short — a
long one has made a test fail on the path length alone.

`src/multivac_rsi.egg-info` is build output and git-ignored, so a fresh clone or
worktree does not have it. Without it the distribution is invisible,
*every* entry-point group resolves to zero entries, and the full test suite
errors during collection in a way that looks like broken code. Do not reach for
`pip install -e .` to produce it.

Run the whole suite (`python3 -m pytest`, with the same two flags) when you have
the minutes, and check first that nobody else on the machine is running one —
two suites at once make the timing-sensitive tests fail for neither party's
reason. It needs
`pytest>=8` and uses local stand-ins only -- no cluster, no model. Do not add
`-q`: the configuration already omits it and a second one hides the result line.

## Step 3 — Write the site file

**Only if step 1 reported `site_profile.present: false`.** When it was true, the
machine already has one: run the success tests below and write nothing — not the
copy, not the `chmod`, not the hooks. On a machine you share, those three
commands land on somebody else's file and somebody else's git configuration.

```bash
mkdir -p ~/.config/multivac-rsi
cp -n examples/sites/example.json ~/.config/multivac-rsi/site.json
chmod 600 ~/.config/multivac-rsi/site.json
```

`-n` matters: this file is the only copy of the machine's real values, and a
copy that overwrites one destroys them.

Fill in from the probe. Required: `schema_version` (`multivac_rsi.site.v1`),
`control_host`, `snapshots_root`, `runs_root`, `records_root`, `python`,
`tmp_root`. Everything a configuration refers to as `{site:NAME}` goes under
`values`, whose names are `lower_snake_case` and whose values are **non-empty
strings** -- a deployment that lacks an optional value omits the key rather than
writing `""`, which is refused. `credential_files` maps an environment variable
name to a file holding the secret.

Delete any scheduler-specific template fields and the `values` your configurations do
not use. A field the running code does not know refuses the *whole* profile, so
adding a top-level field is a flag day; additions belong in `values`.

Success:

```bash
python3 -c "from multivac_rsi.site_profile import load_site, machine_profile; load_site(machine_profile()); print('site profile loads')"
python3 -I scripts/site_leak_check.py
git status --short examples/sites/
```

The first prints `site profile loads`. The leak check exits 0. The third prints
nothing -- a site file inside the checkout is the pre-2026-11 location and
should not be created again.

One thing is left, and the decision comes before the command: the pre-push guard
is what stops a site value from leaving the machine by accident, and installing
it writes `core.hooksPath`, which every worktree of the repository shares. So
install it on a checkout that is yours, and on one you are borrowing do not —
you would be changing the owner's git configuration, and `git config --get
core.hooksPath` printing nothing is not permission.

```bash
scripts/install_git_hooks.sh          # --vendor if this repository has worktrees
```

Fuller detail: [deployment guide](../../docs/DEPLOYMENT_GUIDE.md) §3.

## Step 4 — Turn the user's task into a bundle

Ask one question first: **what does one attempt produce, and what scores it?**
The answer picks the route.

| One attempt is | Route | Where |
|---|---|---|
| a program that reads an input and writes an output, scored by a checker you already have | the `solver-checker` plugin — **start here** | step 4a |
| answers in a JSON file, scored against a private answer key | the `json_accuracy` example plugin, or a `command` evaluator | [references/task-and-evaluation.md](references/task-and-evaluation.md) |
| anything scored by running one command that writes a `receipt.json` | the registered `command` evaluation adapter | same file |
| a model's weights, or a suite from lm-evaluation-harness / Inspect AI | an existing evaluation plugin | same file |
| something none of those fit | a new evaluation plugin in a distribution of your own | same file |

Do not write a new plugin before reading that file. Most tasks are a
configuration of one that exists.

**What this path was built for, and what it costs you elsewhere.** The
`solver-checker` route and the generator below were written for the shape the
platform already runs: an open-ended objective to *minimise*, no private
per-instance key, and references that are published best-known values. A task
of that shape is a few edits. A task of another shape is still possible, and
four specific things are what make it work rather than merely pass:

- **a per-instance answer** needs `checker_only` (step 4a). Without it the
  candidate program can read the answer, every check passes, and the run
  measures nothing you wanted;
- **a higher-is-better objective** cannot use `score: objective` today — the
  winner is picked with `min()` regardless (step 4a). Negate it in the checker
  and keep the task a minimisation;
- **a capped measure** (accuracy, F1, exact match) makes zero-headroom
  instances structural rather than a mistake: once the reference is the cap,
  those instances can only tie. Expect step 4b to say so, and answer it with a
  harder split rather than with different references;
- and **the brief has a word list**: `gold`, `heldout`, `reward.json`,
  `profile_path`, `dataset_path` are refused anywhere in the agent-visible text
  (`golden` excepted), which is exactly how one would phrase the information
  boundary.

None of these four is announced by a failing check at launch time; three of them
are announced by step 4b, and the fourth by the loader.

### Step 4a — Generate a bundle, then replace the placeholder problem

```bash
python3 -I skills/multivac-deploy/scripts/new_cpu_task.py --help
python3 -I skills/multivac-deploy/scripts/new_cpu_task.py \
    --output ~/my-task --repo . --task-id my-task \
    --backend local \
    --harness <one step 1 found, or one your image carries> \
    --base-url <your model base URL> --model <your model>
```

Success: it prints the paths it wrote, exits 0, and `~/my-task/NEXT_STEPS.md`
exists. Three fields in that output are the point of reading it:

- **`observed_ceiling`** — how far a bundle of this shape has been seen to get
  on the backend you asked for. For `--backend local` it reads `checks pass; the
  controller refuses to start`, for the reason in step 1. For a bundle that can
  start, pass `--backend docker --worker-image <name@sha256:…>
  --advertise-host <an address the container can dial>`; the image must be one
  the daemon can run and must carry the harness binary.
- **`reference_headroom`** — what the reference program leaves on the table, per
  split. Above zero is the only reason the placeholder problem is worth running
  at all.
- **`instances`** — twelve, four per split, which keeps the placeholder fast and
  is far too few for a held-out mean to distinguish anything. Your own task
  wants more; see `NEXT_STEPS.md`. Two things follow from the count and nothing
  checks either: `task_setup.options.evaluation.options.shards` (1–64, default
  1) is how many leases an evaluation splits across, and the budget in
  `task_spec.json` (`wall_s`, `lease_count`) sized for twelve instances is not
  sized for ninety.

The paths it writes into `run_config.json` are **absolute** (`package`, and each
`task_setup.options.sources.<name>.path`). If you copy the bundle directory to
try a variant, rewrite those two fields in the copy: otherwise every check you
run on the copy reads the original's files and reports on them, which looks like
a check that passed.

`--harness` has to be a harness that will actually be there at run time: for
`--backend local` that means a binary on **this** machine's PATH (step 1's
`harnesses` table), and for `--backend docker` one inside the image. The checks
in step 6 do not import engines, so a harness that is not installed passes every
one of them and fails on the run's first turn.

What it writes already runs, on a placeholder problem ("pick the fewest items
whose values reach a target"). That is deliberate: you now have something that
passes every check, so each edit can be checked against a known-good state. Four
files hold the problem, and `NEXT_STEPS.md` names them again:

| File | Contract |
|---|---|
| `source/instances/<id>/…` | one instance, any files and any names; the program is given the **directory** as argv[1] — and everything in it, unless named in `checker_only` below |
| `source/checker/check.py` | print **one** JSON object on stdout: `{"feasible": true, "objective": <number>}`, or `{"feasible": false, "reason": "…"}`. Nothing else is read |
| `source/references.json` | one number per instance id: the **best known** value, which the metric compares against. Not your own program's output — a reference equal to it scores 0 and the Agent can only tie |
| `package/baseline/solve.py` | the program the Agent starts from, reached through `baseline/run.sh <instance_dir> <output_file>`; the output's filename is `solver.output` in the run configuration |

**If an instance holds the answer, declare it `checker_only`.** The generated
placeholder is an optimisation problem with nothing to hide, so its list is
empty — do not read that as "an instance has no private part". Any task with a
per-instance answer (a label, an expected output, a key) names those files in
`task_setup.options.evaluation.options.checker_only`, as instance-relative globs
(`answer.json`, `**/answer.json`, validated by
`plugins/multivac-rsi-evals-solvers/.../solver_checker.py`). The Host then stages a
copy of the instance without them for the solver lease *and* for the Agent's
`dev` split, keeps the whole directory for the checker, and runs a re-check
afterwards — **which cannot catch a glob that misses a nested copy of the same
file.** The re-check applies the same predicate that decided what to drop, so
every file it could name is already gone; a review measured 99 layout and glob
combinations and never once produced `a checker-only file survived the solver
view of <id>`. Give each file a pattern per depth — `answer.json` **and**
`**/answer.json`, since fnmatch's `**/` needs a slash and alone lets the
top-level file through — and let step 4b tell you what is still readable. A
prompt file declared `checker_only` is refused outright: `a prompt file is
declared checker_only: a session would read what only the checker may`.

Leave it empty with an answer in the directory and the task is solvable by
reading the answer. Nothing says so: the checks pass, the scores look excellent,
and the run measures file-reading. This is the most expensive mistake available
on this path, which is why Step 4b runs the reference program against the same
filtered copy and reports, per instance of every split, the answer-shaped
files still readable after the declared globs — equal to scanning the staged
copy because an instance may hold **no symlinks**, which it also refuses, each
with its reason: a link to a directory delivers paths no scan of the source can
see; a link to a `checker_only` file carries its bytes past the glob; a link out
of the instance carries a foreign file's bytes in; a broken one makes the Host's
own copy raise; and a link to an ordinary file inside the instance — which
behaves — is refused as a second readable path to the same bytes that every glob
would have to cover. An instance that holds one is then **not scanned** for
readable answers at all, and is named in `unscanned`: the honest answer for it
is not "nothing is visible" but "this cannot say".

The metric the generator writes is `relative_gap`, minimising: an instance
scores `(objective - reference) / max(|reference|, scale_floor)`, capped at
`infeasible_score`, and the target's score is the mean over the split. Three
other modes exist (`primal_gap`, `ratio`, `objective`), defined in
[references/task-and-evaluation.md](references/task-and-evaluation.md). Pick the
one that fits your objective's shape before you write the checker: `relative_gap`
is meaningless with a zero reference, and `ratio` refuses one outright.

**`score: objective` with `objective: maximize` is broken today.** Per-instance
scores are then higher-is-better, but the evaluation plugin declares the
metric's direction as `minimize` whatever the configuration says
(`solver_checker.py`) and the broker picks the winner with `min()`
(`eval_broker.py`) — the run selects the *worst* candidate it measured. No
configuration fixes it; express the task as a minimisation until the platform
does. Step 4b refuses the combination.

Then edit `run_config.json`'s
`task_setup.options.evaluation.options.splits` so every instance id you created
is in **exactly one** of `dev` / `validation` / `test`. That field is either the
mapping itself or a string naming a file under `source/` — one form or the
other, never both, and the string form is what brings the split assignment under
the source digests. Step 4b reads both forms and prints which one it read, as
`splits_from`.

Then rewrite `package/opening_brief.md` to describe your problem. That file is
the first part of what the Agent reads -- the package's own brief always is,
unless `agent.package_brief` is set to false, and whatever
`task_setup.options.agent.brief` lists is appended after it. A brief about
someone else's problem wastes the whole run. Read its **scoring** paragraph as
well as its problem description: the brief states the metric in words, so a
reader who rewrites the problem and leaves that paragraph behind has told the
Agent to optimise a rule the Host is not using.

Which split is which matters more than it looks:

- `dev` is staged into the Agent's workspace, as `dev/instances` and
  `dev/checker` (the plugin copies them there and `.rsi/inventory.json` names
  both paths). It is the only thing it can run itself — so it has to be drawn
  from the same distribution as the other two, or the Agent spends the run
  improving something you are not measuring. Sizes need not match.
- `validation` scores its submissions. It is the number it optimises against.
- `test` is scored once, at the end, on the selected candidate and on the
  reference program. It is the only number that answers "did this improve".

Good on `validation` does not mean good on `test`; on one of the platform's own
tasks the arm that won the feedback split lost the held-out one, with the two
rankings exactly reversed. Never report a feedback score as a result.

### Step 4b — Check the bundle before the platform sees it

```bash
python3 -I skills/multivac-deploy/scripts/check_task_bundle.py ~/my-task/run_config.json
python3 -I skills/multivac-deploy/scripts/check_task_bundle.py ~/my-task/run_config.json --split validation
python3 -I skills/multivac-deploy/scripts/check_task_bundle.py ~/my-task/run_config.json --split test
```

Success: `"ok": true` and an empty `problems`, all three times. The first call
has no `--split` and runs `dev`; the three together cover every split, so you do
not owe a fourth.

It runs your reference program under the configured argv, output name and time
limit, gives the solver side the same filtered copy of the instance the Host
stages (`checker_only`, below) while the checker gets the whole instance
directory, and reports what the Host would score. It imports nothing from the
platform and calls no model, so it is cheap to repeat after every edit. One call
*executes* one split only -- the bookkeeping covers all of them, but a `test`
instance whose files your program cannot read is otherwise not found until the
final evaluation, which is the most expensive moment in the run to find it.

**It is not a lease, and you are not the Host.** Three differences that decide
what a pass means:

- it executes the bundle's own programs **as you**, with your environment
  variables and your network access, in a temporary directory — no container, no
  offline namespace. It drops credential-shaped variables from the child
  environment and lists them as `dropped_env`, and that is all it does. So run
  it on bundles you trust; `--no-run` inspects one without executing anything;
- it does not run the image, so a program that works here and depends on a
  package your evaluator image lacks still fails in the run;
- it does not verify the source checksums or the digests, which is what
  `--check` is for.

Read the result, do not just read the exit status:

- a `problems` entry names what is wrong and what reads the field;
- `checker: "no_report"` means your checker printed no JSON object. This is the
  single most common cause of a run that produces nothing but penalty scores,
  and from inside a run it looks like a bad candidate rather than a bad checker;
- `mean_reference_score` is what the reference program scores, and **both ends
  of its range are dead**, so both are reported as problems rather than as
  numbers. At the infeasible penalty, every candidate is compared against the
  penalty and anything feasible "wins". At the reference value itself — a
  `relative_gap` of 0 on every instance — there is nothing to beat and the best
  a candidate can do is tie. The second is the easier mistake: it happens
  whenever `references.json` holds your own program's output instead of the best
  known value, and it looks exactly like a configuration that works;
- `reference_scores` is the same number **per instance**, and it is worth reading
  even when `problems` is empty. A mean comfortably above zero can hide
  individual instances whose reference is exactly what the reference program
  achieves; on those the best any attempt can do is tie, so they dilute every
  comparison the run makes while looking ordinary everywhere else. The checker
  names them when some are affected and not all — but it can only catch the ones
  that *tie*. A reference that is merely weak, a percent away from what your own
  program does, is indistinguishable from a good one here, and the only thing
  that settles it is work on the problem itself.

## Step 5 — Choose the Agent's harness, model, budget and freedoms

Five harnesses ship: `claude-code`, `codex`, `dsh`, `opencode`, `pi`.

```bash
python3 -m multivac_rsi.harness_engine
```

Success: a JSON registry naming each one and what it needs -- the binaries its
image must carry, the settings it reads, which protocol it defaults to. A
`harness` id outside this registry stops the run on its first line with
`ValueError: unknown harness`.

The generator already wrote the driver and environment settings each harness
needs, following the committed fragments in
`examples/config_fragments/agent_<harness>.json`. One of them looks alarming and
is not: `DSH_PERMISSION_MODE: danger-full-access` (and `RSI_CODEX_SANDBOX` for
Codex) turns off the *harness's own* interactive permission prompts. It does not
widen the platform's boundary — the Agent is inside a unit whose network,
mounts and command denylist come from the role policy, and every request to the
outside goes through the gate, which is where permission is decided. A harness
stopping to ask a human who is not there would simply hang.

What you still decide:

- **the model**: `agent.driver.base_url`, `.model`, `.api_protocol`
  (`chat_completions`, `responses` or `messages`), and `.api_key_env` -- the
  *name* of the variable, exported in the launching shell.
- **the budget**: `task_spec.json`'s `budget` (`wall_s`, `llm_tokens`,
  `lease_count`, `max_cpu_per_lease`, GPU ceilings). A run never exceeds eight
  single GPUs, a platform limit, not a site one.
- **the freedoms**: which roles the Agent may lease, whether it gets a session
  or direct ssh, which metrics it sees. These live in the run configuration, not
  in the code and not in the task package:
  [run-level access policy](../../docs/RUN_ACCESS_POLICY.md) and
  [references/run-config.md](references/run-config.md).

Two defaults worth stating out loud: the Agent reaches its model only through a
metered proxy, so its tokens count against the run's budget; and
`agent_requestable` is the list of roles it may ask for at all. Evaluation
(`heval`, `judge`) is never one of them.

## Step 6 — Pass the checks, in this order

```bash
export RSI_DRIVER_KEY=...                       # whatever api_key_env names
python3 -m multivac_rsi.run_config ~/my-task/run_config.json --check
python3 -m multivac_rsi.run_config ~/my-task/run_config.json --check-plugins
python3 scripts/launch_example.py --config ~/my-task/run_config.json my-task-001 --check-only
```

Success: **exit status 0 from each**, with `"ok": true` from the first two and
`"check_ok": true` from the third.

Grade on the exit status, not on `check_ok`. That field reports the
configuration check only, and the launcher does more after it: without
`--check-only` it bills one minimal completion against `agent.driver` to prove
the key works, and a launch refused there prints `"check_ok": true` and exits
**1**, having started nothing. A reader grading on the field alone scores a
refused launch as a pass.

Four things about these three commands that their output does not show. Each one
was measured on a real configuration, not read off the code:

- **None of them reads the key's value**, and they disagree about whether it has
  to exist. `--check` does not look at the variable at all: it passes with
  `RSI_DRIVER_KEY` entirely unset. `--check-plugins` requires it to be *set*,
  and refuses with `the controller environment lacks RSI_DRIVER_KEY (required by
  agent.driver api_key_env)`. Neither reads what is in it —
  `RSI_DRIVER_KEY=placeholder` passes both — so a dry run costs nothing and
  proves nothing about the key.
- **The third can pass where the second refuses.** `launch_example.py` runs that
  same `--check-plugins` in a shell that has sourced the site profile's
  environment script, so a key the site profile supplies through
  `credential_files` is present there even when your own shell has none. Do not
  read a passing `--check-only` as proof that your shell is set up to launch.
- **`python3 -m multivac_rsi.run_config` does not bind `{site:NAME}`.** Only
  `launch_example.py` does. So a configuration reaching for a site value is
  checkable with the third command and not with the first two — if you point
  `run_dir` or `artifact_object_store` at a site value rather than an absolute
  path, expect the first two to refuse what the launcher accepts.
- **`--check-only` writes outside your own directory, though less than it looks.**
  It archives the commit into the site profile's `snapshots_root`, and that
  snapshot stays — on a shared deployment it is the deployment's storage, not
  yours. The `launch` path it prints is where a record *would* go: `"recorded":
  false` in the same output says none was written, and the check itself runs in a
  temporary directory that is removed. Measured: no record directory and no
  staging leftovers, one snapshot directory.

What each one proves, and what it does not:

| Command | Does | Does not |
|---|---|---|
| `--check` | validates the configuration and loads the task package | import any plugin |
| `--check-plugins` | also imports the selected task-setup and evaluation plugins and checks their arguments by signature | construct them, call a model, test a backend's real capabilities, or verify an image exists |
| `launch_example --check-only` | binds the site profile, archives the commit, runs `--check-plugins` inside the snapshot | start the controller, or write a launch record — it prints where one *would* go and `"recorded": false` |

A configuration that passes all three can still fail to start: the engines that
would refuse it are not imported by a check. So the check is a floor, never a
verdict. See [what a check proves](../../docs/WHAT_A_CHECK_PROVES.md).

When any of them refuses, read the refusal text before changing anything -- it
names the field, the file or the variable. The ones you will actually meet, with
the cause and the fix, are in [references/refusals.md](references/refusals.md).

## Step 7 — One real run, as small as it can be

Before you launch, say out loud how far this backend has been seen to get, and
do not promise more. On `local` the checks are the end of the road. On `docker`
the run starts and the Agent works, and a `solver-checker` evaluation has not
been seen to complete there. A **complete** run of that route wants a cluster backend plugin, or a
backend of your own that implements `host_mount_path` / `agent_mount_path`,
declares `protected_runtime` with `NetworkMode.NONE`, and does not need
`CAP_DAC_OVERRIDE` to manage the files the Host copies in.

```bash
python3 scripts/launch_example.py --config ~/my-task/run_config.json my-task-001
```

Make the first one tiny: one or two attempts, minutes of wall clock, no GPU.
Before you launch:

```bash
free -m                      # one controller per layer; this one needs room
df -h <runs_root>            # below the site's storage floor the launch is refused
```

The launcher archives the **committed** `HEAD` as a read-only snapshot and runs
the controller from that, so commit the checkout first; your bundle is outside
the checkout and its edits apply immediately. By default it also bills one
minimal completion to prove the key works, and refuses the launch if it cannot.

Watch it:

```bash
python3 -m multivac_rsi.runs --list                  # one table, then exit
python3 -m multivac_rsi.runs                         # the console
python3 -m multivac_rsi.monitoring.server --runs-root <runs_root> --port 8766   # read-only, loopback
python3 -m multivac_rsi.activity <run directory>     # offline, after or during a run
```

The run console shows the text of commands **the platform** executed through the
lease sessions. The Agent's own commands are not there: a `lease.exec` goes
straight from `ComputeGateway.exec` to the backend and never passes the session
that writes a `session_cmd` ledger line, so a reader looking for what the Agent
ran is looking at a screen that will never show it. Those are in the activity
timeline (`python3 -m multivac_rsi.activity <run directory>`, which also reads a
finished run offline), together with the arguments it passed its tools. A rule
table also infers which block each of those calls was doing — observe, change or
experiment, `unknown` where the rules cannot tell — by rule and not recorded. The
summary carries its counts rather than its answers: how many calls were inferred,
how many were left unknown, and which engines with calls are off; `--inferred`
prints the per-call answers ([activity](../../docs/ACTIVITY.md)).
`--rows` folds tool output and thinking by default (`folded: true`, `text:
null`); `--show-output` and `--show-thinking` print them, and a failed call's
`error` head — up to a few hundred characters of the result — prints either way,
which is where a credential can reach the screen without anyone asking for the
text.

Within a turn, a `dsh` or `pi` worker can also stream the newly written part of
its trace to the host every `agent.evidence.live_stream_interval_s` seconds
(default 20, `0` off, otherwise 5 to 300) through the archive's own redaction, so
a console can show a turn in progress; the other three engines have no live
source and simply have no stream. Say the honest thing about it when you set a
console up: this is a **design goal that has not run on a real lease yet**, so
promise nothing about mid-turn visibility.
`examples/config_fragments/agent_live_stream_off.json` turns it off.

Both screens redact first, and that redaction is **best-effort, not a
guarantee** — a key in a slot whose name does not read like a credential reaches
the screen, and a `[REDACTED]` on a line does not mean the line is clean.
Monitor's raw-records page does not pass through that layer at all. So treat
what is on the screen as carrying sensitive material, and do not hand a
screenshot to anyone on the assumption that it is safe. The rules and the shapes
measured to slip through are in [known issues](../../docs/KNOWN_ISSUES.md), item
14, and in [Monitor console](../../docs/MONITOR_CONSOLE.md). Say this to whoever
you set the console up for; it is not obvious from looking at it.

Success for a first run is not a good score. It is: the reference program was
evaluated, the Agent submitted at least once and read the feedback, a candidate
was selected, the final evaluation produced a receipt, and every lease was
released.

Read it in this order:

| Read | For |
|---|---|
| `<run_dir>/control/monitor_result.json` | `ok`, and the stop reason |
| `<run_dir>/final_evaluation/selected/receipt.json` | the held-out score — the result |
| `<run_dir>/final_evaluation/baseline-solver/receipt.json` (name from `references`) | the reference, re-measured in the same run; the only fair comparison |
| `<run_dir>/monitor_trajectory.jsonl` | the event stream; `event=="submit"` carries each attempt's feedback score as a bare float in `aggregate` |
| `<run_dir>/ledger.jsonl` | what it cost |
| `<run_dir>/agent_process/report.json` | how the session ended |

Report the held-out number with the reference beside it, and say how many runs
it is. One run is one run.

## Step 8 — When it fails

Work outward, not inward:

1. `control/monitor_result.json` — did the platform stop it, or the Agent?
2. `agent_process/report.json` — `stop`, `agent_stop`, `returncode`.
3. `compute_device.jsonl` — every backend call and its outcome. A lease that
   never became usable shows here.
4. `monitor_trajectory.jsonl` — the last events before it stopped.

Then [references/refusals.md](references/refusals.md), and
[known issues](../../docs/KNOWN_ISSUES.md) — it is a list of real defects with
their symptoms, and several of them look exactly like broken code.

Two endings that are not the same thing: `missing_session_report` means the
session never said anything at all, and `transport_lost` means it was writing
heartbeats and the transport was cut from the far end. The second has no known
cause.

## What this skill does not do

- **It does not prove layering or self-improvement pays off.** Both mechanisms
  run; neither has a demonstrated gain. Read
  [the release notes](../../docs/RELEASE_NOTES.md) before you rely on a result.
- **It does not build images.** No prebuilt image is published. A containerised
  Agent needs one built and pushed to a registry of yours, referenced by digest:
  [Agent runner image](../../docs/AGENT_RUNNER_IMAGE.md).
- **It has not been run on a machine outside the platform's own site.** The path
  above is checked on one deployment; the parts that need another kernel, another
  scheduler or another registry are planned, not evidenced:
  [external user path](../../docs/EXTERNAL_USER_PATH_PLAN.md).

## Further reading

- [User manual](../../docs/USER_MANUAL.md) — the same path written for a person,
  with more on each stage
- [references/backends.md](references/backends.md) — the nine methods, the hard
  rules, conformance tests
- [references/task-and-evaluation.md](references/task-and-evaluation.md) — task
  package layout, the evaluation routes, the information boundary
- [references/run-config.md](references/run-config.md) — the fields of a run
  configuration, and which of them are the Agent's freedoms
- [references/refusals.md](references/refusals.md) — refusal text, cause, fix
