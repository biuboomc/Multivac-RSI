# User manual

This page is for someone who has their **own compute** and their **own task**
and wants both on Multivac-RSI. It is organised by what you do, in the order you do
it, and every command on it was run on a clean checkout before it was written
down.

The platform runs one loop — observe, change, experiment — and a single
configuration describes a whole piece of research: the task, the model, how it is
scored, what is being improved, and the compute behind it. The **Agent** decides
the research. The **Host** owns permissions, budgets, the fixed evaluation and
the audit trail. So adapting the platform to your work is almost always writing
configuration, not code. There are exactly three things you ever *register*: a
device, a library, an algorithm ([the three kinds](REGISTRATIONS.md)).

**An AI agent doing this for you** should read
[`skills/multivac-deploy/SKILL.md`](../skills/multivac-deploy/SKILL.md) instead:
the same path as a decision flow with a success test per step, plus three
scripts that probe a machine, generate a working task bundle, and check one.
That is a skill for whoever is *operating* the platform; the platform's own
skills, in `src/multivac_rsi/runner/skills_data/`, are seeded into a research Agent's
harness profile inside a run, and are a different thing with the same word.

## How this page relates to the others

| Page | What it is |
|---|---|
| this page | the external user's path, in English, with the no-install command forms |
| [usage guide](USAGE.md) | the operator's page, in Chinese: launching, the consoles, reading scores, reclaiming space |
| [deployment guide](DEPLOYMENT_GUIDE.md) | the deployer's page, in Chinese: ten sections with a completion test each, aimed at an AI agent standing up a private environment |
| [configuration reference](../examples/run_configs/README.md) | every committed example run configuration and what it is for |

Where those two pages give a command, they give the installed form
(`multivac-rsi-run`, `multivac-rsi-monitor`, `pip install -e .[dev]`). This page gives the
module form, which works in a fresh checkout with nothing installed;
[appendix A](#appendix-a--command-names-with-and-without-an-install) maps them
one to one. Both are real. For detail beyond this page, follow the links rather
than guessing: these three pages are meant to agree, and where they do not, the
one that was checked most recently is this one.

**Read before you rely on a number:** the [release notes](RELEASE_NOTES.md) put
what is *not* proven first, and [known issues](KNOWN_ISSUES.md) lists real
defects with their symptoms — several of which look exactly like broken code.

## 1. Install, and the first check

```bash
git clone <this repository> && cd <it>
pip install 'pytest>=8'
export PYTHONPATH=src
python3 -m multivac_rsi.snapshot_metadata .
python3 -m pytest
```

Four things about those five lines.

**The package is run from the checkout, not installed.** `PYTHONPATH=src` is how
every command on this page finds it. `pip install .` copies the source into
`site-packages`, after which `import multivac_rsi` anywhere hits that copy instead of
your checkout; `pip install -e .[dev]` is fine and additionally gives you the
console scripts.

**The `snapshot_metadata` line cannot be skipped.** `src/multivac_rsi.egg-info` is
build output and is git-ignored, so a fresh clone or a fresh worktree does not
have it. Without it the distribution is invisible to `importlib.metadata`,
*every* entry-point group resolves to zero entries, and the test suite errors
during collection — which looks like broken code and is
[known issue](KNOWN_ISSUES.md) 3. The command only reads `pyproject.toml`; it
does not run setuptools, so an old setuptools on the machine does not matter.
Do not use `pip install -e .` as a way to produce it, and do not use
`pip wheel --no-deps --no-build-isolation .`, which on setuptools 59.6.0 builds
`UNKNOWN-0.0.0` silently and exits 0.

**Do not add `-q` to pytest.** The configuration already omits it; a second one
becomes `-qq` and hides even the `N passed` line. On a checkout that is not
yours, add `-p no:cacheprovider --basetemp=<a short path of your own>`: the
first keeps a `.pytest_cache` out of someone else's tree, the second keeps your
temporary files out of the default path another suite may be using — and check
that nobody else is running a suite before you start one, since two at once fail
each other's timing-sensitive tests.

**The suite touches nothing real.** Local stand-ins and mock backends only: no
cluster, no model, no network. The rules are in [test safety](TEST_SAFETY.md).

Every command on this page was run on a clean checkout before it was written
down, with one exception marked here: the `pip install` line above. The machine
these were checked on already had pytest 9.1.1, and installing a package to
confirm the line would have changed that machine rather than checked the line.
What *was* confirmed is the requirement — the suite runs on pytest 9.1.1, and
the version floor comes from the README's own quick start. Likewise
`scripts/install_git_hooks.sh` in §2 and the SSH tunnel in §7 are quoted from
the [deployment guide](DEPLOYMENT_GUIDE.md) rather than run: the first writes a
`core.hooksPath` every worktree of the repository shares, and the second had
nothing to tunnel to.

Then check a committed configuration. This one needs no site values at all,
which makes it the right first command on a machine that has nothing set up:

```bash
python3 -m multivac_rsi.run_config examples/run_configs/library_arc_cpu.json --check
```

```json
{"ok": true, "mode": "configuration_check", "task_id": "library-arc-cpu",
 "transport": "local_process", "backend": "local", "driver": {"kind": "local_serve", "...": "..."}}
```

`--check` validates the configuration and loads the task package and imports no
plugin. `--check-plugins` also imports the selected task-setup and evaluation
plugins and checks their arguments against the Python signatures. Neither
constructs anything, calls a model, tests a backend's real capabilities or
confirms that an image exists. See
[what a check proves](WHAT_A_CHECK_PROVES.md), and §9 here for what a passing
check has been *measured* to miss.

## 2. The site file

Your deployment's real values — host addresses, storage roots, image
registries, quota groups, credential paths — live in **one file per machine,
outside every checkout**:

```bash
mkdir -p ~/.config/multivac-rsi
cp -n examples/sites/example.json ~/.config/multivac-rsi/site.json
chmod 600 ~/.config/multivac-rsi/site.json
```

`-n` is not a nicety. That file is the only copy of those values, and a `cp`
that overwrites one destroys them.

Configurations that go into the repository never carry a real value; they write
`{site:NAME}`, and `scripts/launch_example.py` binds it at launch. Required
fields:

| Field | What it is |
|---|---|
| `schema_version` | `multivac_rsi.site.v1` |
| `control_host` | the address a worker dials to reach the Gate and the Driver proxy |
| `snapshots_root` | where read-only source snapshots are archived |
| `runs_root` | where run directories are written |
| `records_root` | where launch records are written |
| `python` | the controller's interpreter |
| `tmp_root` | the controller's temporary directory — keep it shallow, since Unix socket paths have a 108-byte limit |

Then, as needed: `credential_files` (a map of environment-variable name to a
file holding the secret), `controller_profile`, `no_proxy`, `egress_proxy`,
`operator_ssh`, `web_public_base`, `storage` (`min_free_bytes`,
`warn_free_bytes`), the `rjob_*` fields if you use the rjob backend, and
`values`.

**Everything a configuration refers to as `{site:NAME}` goes under `values`.**
Names are `lower_snake_case` and values are **non-empty strings** — there is no
such thing as an empty value here, so a deployment that has no extra package
index omits the key rather than writing `""`, which gets the whole profile
refused. Adding a name to `values` needs no code change. Adding a *top-level*
field is a flag day: every run still in flight carries the code it started with,
the profile is shared, and a top-level key that running code does not recognise
refuses the **entire** profile rather than ignoring that key.

Check it:

```bash
python3 -c "from multivac_rsi.site_profile import load_site, machine_profile; load_site(machine_profile()); print('site profile loads')"
python3 -I scripts/site_leak_check.py
git status --short examples/sites/
```

The first prints `site profile loads`. The second exits 0. The third prints
nothing: a site file inside the checkout is the pre-2026-11 location, still
read so that old checkouts keep working, but not a place to create a new one.

On a machine with no deployment values — someone who just cloned the repository
to run the tests — there is nothing to do: if `~/.config/multivac-rsi` does not
exist, the leak check passes. On a machine that *has* that directory but no
profile, it refuses rather than passing, and
`touch ~/.config/multivac-rsi/no-site-profile` is how you state "deliberately none".
That marker satisfies the leak check. It does **not** satisfy
`scripts/launch_example.py`, which reads only whether a profile was found, even
though its refusal text offers the marker as a third way out.

Install the pre-push guard, which is what actually stops a site value from
leaving the machine:

```bash
scripts/install_git_hooks.sh           # --vendor in a repository with worktrees
```

It writes one `core.hooksPath` and calls `scripts/site_leak_check.py`. The check
has two halves asking different questions: one compares against the values in
your own profile, the other looks for anything *shaped* like an address or an
organisation hostname that is not one of the forms reserved for documentation.
The second half needs no profile, so it runs on any machine and any branch. Its
output gives only the shape, the file and the line number — never the matched
text — because that output gets pasted into logs.

Fuller treatment: [deployment guide](DEPLOYMENT_GUIDE.md) §3.

## 3. Your own compute

One compute backend is one device. Nothing above it — the gateway, leases,
services, the loop — knows whether a lease is a container, a scheduler job, a
pod or an API call.

### What ships

| Name | What it is | Good for |
|---|---|---|
| `local` | processes beside the controller | checking a configuration; unit tests |
| `docker` | sibling containers through the Docker CLI | a first real run on one machine |
| `rjob` | an rjob/rlaunch cluster | real multi-unit runs; needs the site profile's `rjob_*` fields |
| `mock-rjob`, `mock-sandbox` | test stand-ins | tests; they create nothing |

```json
{"compute": {"backend": "docker", "options": {"workspace_root": "{run_dir}/workspace"}}}
```

`options` is handed to the backend's factory unchanged and may use `{run_dir}`,
`{config_dir}` and `{site:NAME}`.

**Two limits of the `local` backend, both worth knowing before you plan a first
run.** It shares the controller's filesystem and enforces no network isolation,
so it must never hold private evaluation data, and a run on it has to set the
evaluation plugin's `require_offline: false` — the one line that lets a candidate
reach the network while it is being scored, and the one line that must not
travel to a backend that *can* isolate. And it implements no Host-visible shared
mount, which the `configured` task setup needs in order to seed the Agent's
submission workspace. Only `docker` (given `workspace_root`) and `rjob`
implement `host_mount_path` / `agent_mount_path`. The consequence, measured:

- `configured` + `agent.transport: local_process` →
  `worker_ready task setup requires compute_worker transport`
- `configured` + `compute_worker` + `local` →
  `BackendError: compute backend has no Host shared mount capability`

Both arrive **after every check has passed**. So on a machine with no container
runtime, the honest ceiling is "the configuration checks out".

**And `docker` has its own ceiling**, also measured. A run does start there: the
Agent's session runs real turns, and the reference program is frozen and
executed in a unit of its own. Two things then get in the way, and both come
from the backend running a unit as root with `--cap-drop ALL`, which leaves root
without `CAP_DAC_OVERRIDE`: staging fails with
`mkdir: cannot create directory '/workspace/.rsi': Permission denied` when the
image's `/workspace` belongs to a non-root user (point
`agent.worker.workdir` at `/tmp/agent` instead), and a `solver-checker`
evaluation then fails with `solver lease could not clear an instance`, because
root cannot remove the files `docker cp` placed with the host's ownership. No
configuration fixes the second one.

A **complete** run of that route therefore wants `rjob` — where the platform's
own CPU solver tasks ran — or a backend of your own that implements
`host_mount_path` / `agent_mount_path`, honestly declares `protected_runtime`
with `NetworkMode.NONE`, and manages Host-copied files without that capability.
`docker` is still where to watch the loop move for the first time.

### Where a lease is allowed to land

On a scheduler-backed backend every lease is submitted to a **quota target** — on
the `rjob` family, a charged group and a namespace — and the scheduler, not the
platform, decides whether anything will take it. Two facts about that decide
whether your first real run starts at all, and no check sees either of them.

**The target is split by card count.** A deployment often has one quota for GPU
work and another for plain CPU work, so a unit carries two sets of fields:
`charged_group`, `namespace`, `ssh_namespace`, `private_machine` for a lease that
asks for no card, and `gpu_charged_group`, `gpu_namespace`, `gpu_ssh_namespace`,
`gpu_private_machine` for one that asks for cards. A carded lease falls back to
the 0-card set when the deployment declares only one quota, which is what every
deployment did before the split existed.

**Every run needs a 0-card lease, whatever the task is.** The Agent's own lease
holds no card; on a `solver-checker` evaluation the solver and checker leases
hold none either. So a deployment whose default target has GPU quota but no CPU
quota cannot start even a CPU-only task, and a target that grants quota but owns
no machine matching its own selector cannot place one.

**What it looks like when it is this.** Nothing refuses. `--check`,
`--check-plugins` and `--check-only` pass, the launch succeeds, the controller
starts, and a lease then sits in the scheduler's queue. The scheduler's own words
are the whole diagnosis, and they come in two shapes: a quota refusal naming the
resource it will not grant (`insufficient group quota: cpu : 2/0 memory :
8.0Gi/0.0Gi` — the target exists and has none of what you asked for), and a
placement failure naming labels (`0/<N> nodes are unavailable: <N> task node
selector does not match node labels` — no machine in that target matches the
selector the submission carried). Both are the scheduler's text, not ours, so
their exact wording is whatever your cluster says.

**It is bounded, but not quickly.** `placement_timeout_s` is how long a lease may
stay queued before the gateway stops it, confirms its release and ends the run
with `stop: placement_timeout`. It resolves per lease role — the unit's own
value, then the run's `overrides.placement_timeout_s`, then the site profile's
`placement_timeout_s`, then the platform default, which is **1800 s for most
roles and 7200 s for the four roles that can hold a card** (`train`, `infer`,
`worker`, `heval`). The *role* picks that default, not the card count, so a
0-card `worker` lease nothing will place waits two hours before the run ends.
`0` disables the bound. When it fires, the ledger gets a `placement timeout`
note carrying the scheduler's last word in `scheduler_reason` — read before the
lease was stopped, because a stopped job's events no longer say why it was
waiting — beside `role`, `label`, `gpu`, `waited_s` and `bound_s`. That note is
the record of why the run went nowhere; a lease still queued has no such record
yet, so while you are waiting the place to look is the scheduler's own queue.

**Declaring the target.** Whatever is always true of the deployment belongs in
the site profile: `rjob_charged_group`, `rjob_ssh_namespace`,
`rjob_private_machine` (`""` sends no selector at all, which is what a hand
submission does) and, for the carded side, `rjob_gpu_charged_group`,
`rjob_gpu_namespace`, `rjob_gpu_ssh_namespace`, `rjob_gpu_private_machine`.
Once `rjob_gpu_charged_group` splits the groups by card count, `rjob_charged_group`
must be the group 0-card leases bill to -- one that accepts a 0-card job and has
nodes to place it on -- because every unit that names no pool takes it for its
worker, Agent and evaluator leases. Nothing in the profile can show a group that
accepts such a job and never places it; the run then waits out its placement
bound (`stop: placement_timeout`), which is why a run-level `placement` block
below is the dependable way to say it. One
0-card field has no profile entry — `namespace` — so a deployment whose CPU pool
sits in a namespace of its own has to say so per run. That goes in a **run-level
`placement` block**, which every `rjob`-family unit inherits for the fields it
does not set itself:

```json
{"placement": {"charged_group": "{site:cpu_charged_group}",
               "namespace": "{site:cpu_namespace}",
               "ssh_namespace": "{site:cpu_namespace}",
               "private_machine": "group"}}
```

That block is `examples/config_fragments/rjob_cpu_shared_pool.json`; add it with
`--patch rjob_cpu_shared_pool`. `compute_zero_card_cpu_quota` is the same idea
for a deployment that also wants its carded leases in a named GPU pool.

**Which level you write it at matters more than it looks.** A run-level
`placement` reaches every unit of the run — the top `compute`, an evaluation's
`evaluator_compute`, a container compute, an inlined lower layer. The same
fields written under `compute.options` reach that one compute section and nothing
else, so on a configuration that has its own `evaluator_compute` they leave the
solver and checker leases on the site default: exactly the leases that were
stuck. Write a quota target as `placement`, not as a compute option — both
fragments above now do, and `tests/test_config_fragments.py` keeps the exact list
of the ones that still do not. Precedence is unit > run > site default, and the
0-card target is inherited **as a block** — a unit that names any of those fields
keeps all of them its own.
[configured run entry](CONFIGURED_RUN_ENTRY.md#run-level-placement) has the whole
field list and the layering rules; `src/multivac_rsi/placement.py` is the code.

### Writing a backend

When your environment is something else — Slurm, Kubernetes, a cloud API, an ssh
machine pool, an instrument — implement the protocol in
`src/multivac_rsi/compute/backend.py`: `capabilities`, `provision`, `status`, `exec`,
`copy_in`, `copy_out`, `logs`, `usage`, `destroy`, and optionally
`open_channel`. The hard rules
([contract](ADAPTER_CONTRACT.md), [guide](DEPLOYMENT_GUIDE.md) §4):

1. **`capabilities()` declares only what you enforce.** An unmeasured quantity
   is `None`, never `0`. The gateway compares a request against the declaration
   and **refuses** — it never swaps backends and never quietly degrades.
2. **Secrets stay inside the adapter.** ssh keys, scheduler tokens, registry
   passwords never appear in `MachineEntry`, a gate reply, the Agent's
   workspace, an artifact or git.
3. **A non-zero exit from `exec` is a normal result.** Raise `BackendError` only
   for infrastructure failure. `copy_out` raises `FileNotFoundError` when the
   source is missing, and the lease stays READY — that is the Agent's mistake.
4. **Preemption surfaces as `status() == "preempted"`**, and the gateway then
   fails the lease without billing it.
5. **Ceilings live on `BudgetSpec` and in the role policy**, and an over-limit
   request is rejected with `resource_limit`, not clamped. The effective ask must
   satisfy the budget, the role and `capabilities()` together.

Register it in your own distribution; the platform ships nothing in this group,
so it needs no change:

```toml
[project.entry-points."multivac_rsi.backends"]
my-cluster = "my_package.compute:backend_factory"
```

```json
{"plugins": {"compute": ["my-cluster"]},
 "compute": {"backend": "my-cluster", "options": {"...": "..."}}}
```

Only the entry points named in `plugins.compute` are imported, a missing or
ambiguous name fails before import, and a plugin may not take a built-in name.
In-process registration (`multivac_rsi.compute.backends.register`) also works, for a
test or an embedded host.

Prove it with the conformance tests — provision → status → exec → copy
round-trip → destroy:

```bash
python3 -m pytest tests/conformance/test_backend_conformance.py
```

Add your backend to that file's `BACKENDS`, or parametrise the same tests in your
own CI. A backend that declares `tracked_executions` or `retained_resources`
must also pass the matching conformance tests beside it. Then do one smoke by
hand: one CPU lease, an `echo`, one file copied back, release.

Your backend is automatically wrapped as a device with a uniform description,
state machine and execution record in `<run_dir>/compute_device.jsonl`
([device profile](SCP_LAB_COMPUTE_PROFILE.md)). You write nothing extra for
that, but you do owe it correct failure semantics: a call with side effects
whose outcome cannot be confirmed is recorded as `unknown` and never retried
automatically.

### Devices that are not compute

A compute backend is for things that run commands and move files. Anything else
goes through its own adapter kind, registered in `multivac_rsi.adapters` as
`kind/name` ([registrations](REGISTRATIONS.md),
[deployment guide](DEPLOYMENT_GUIDE.md) §6):

| The thing | Kind | Methods |
|---|---|---|
| simulator, browser, robot, instrument | `environment/<name>` | `reset`, `observe`, `act`, `snapshot`, `restore`, `close` |
| a system serving the target model | `serving/<name>` | `deploy`, `health`, `infer`, `handover`, `stop` |
| an evaluation system | `evaluation_backend/<name>` | see §4 |
| artifact storage | `artifact/<name>` | `freeze`, `fingerprint`, `store`, `restore` |

The Agent never calls a device. It asks the gate (`multivac-rsi lease …`), the request
passes permission, budget and capability checks, and only then does something
run — leaving a record. Evaluation roles (`heval`, `judge`) can never be
requested by the Agent at all.

## 4. Your own task

Ask one question first: **what does one attempt produce, and what scores it?**
That picks the route, and most tasks need no new code.

| One attempt is | Route |
|---|---|
| a program reading an input and writing an output, scored by a checker you have | the `solver-checker` evaluation plugin |
| answers in a JSON file, scored against a private answer key | `examples/plugins/json_accuracy`, or the `command` adapter |
| anything one command can score, writing a `receipt.json` | the registered `command` evaluation adapter |
| a model's weights, or a suite from lm-evaluation-harness / Inspect AI | an existing plugin — [evaluation adapters](EVALUATION_ADAPTERS.md) |
| none of those | your own evaluation backend |

### The task package

One directory; `manifest.json` is the entry and names the rest
([format](TASK_PACKAGE.md)):

```text
my_task/
  manifest.json          required entry
  task_spec.json         the task, the roles, the budget, the feedback granularity
  opening_brief.md       what the Agent reads first
  agent_protocol.md      the submission contract
  targets.json           which target ids this package may run against
  evaluation.json        the unified evaluation configuration
  monitor_rules.json     what a submission must say, and must not leak
  baseline/              what an attempt starts from
  checker/               a scorer, when the task carries its own
```

```bash
python3 -c "from multivac_rsi.task_package import load_task_package; print(load_task_package('examples/task_packages/demo_control').agent.to_dict()['package_id'])"
```

Two parts of `task_spec.json` decide more than their size suggests. **`roles`**
holds one entry per role (`agent`, `worker`, `infer`, `env`, `train`, `deploy`,
`heval`, `judge`): network mode, GPU ceiling, mounts, whether a session is
allowed, the command denylist; `agent_requestable` is the subset the Agent may
ask for. **`extra.budget_ceilings`** lists the budget fields a run may only
tighten — without it, `overrides.budget` is replace-semantics and a run can
raise its own ceiling. Declaring them is the package author's job, because the
power to set a ceiling belongs to the side that cannot raise it.

What the Agent may see is fixed, not configured per task: goal and budget
summaries, allowed targets, the brief, readable file names, the score backend's
**name**, and the projected `TaskSpec`. The full evaluation profile, the data
locations, the reference answers the Host holds, sealed splits, backend
implementations, verifier products, the role policy, secrets and the Monitor
rules stay Host-side ([isolation](HEVAL_ISOLATION.md)).

Write that boundary into your brief in those words, not the obvious ones: the
loader rejects an agent view or opening brief containing `gold`, `heldout`,
`reward.json`, `profile_path` or `dataset_path` anywhere in its text (only
`golden` is exempt), with `task package agent view must not contain host-only
marker 'gold'`. The sentence that explains the boundary best is the one most
likely to be refused.

### The evaluation configuration

`evaluation.json`, schema `multivac_rsi.evaluation_config.v1`. The Host reads all of
it; the Agent gets `agent_projection()`.

```json
{
  "schema_version": "multivac_rsi.evaluation_config.v1",
  "config_id": "my-task",
  "benchmark": "My benchmark",
  "ownership": "agent_owned",
  "baseline": {"required": true, "comparison": "matched_reference_solver", "metric": "mean_gap"},
  "targets": [{
    "id": "main", "modality": "program", "adapter": "solver_checker",
    "suite": "My benchmark", "split": "validation",
    "candidate_kind": "solver_program", "feedback": "aggregate",
    "metrics": [{"id": "mean_gap", "direction": "minimize", "minimum_delta": 0.0}],
    "stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 6},
    "resources": {"gpu": 0}
  }]
}
```

`modality` is `llm` / `vlm` / `agent` / `program`; `adapter` names the
evaluation backend; `candidate_kind` is what an attempt hands over (`weights`,
`final_model`, `source_patch`, `code`, `answers`, `solver_program`, …);
`feedback` is the granularity projected to the Agent; `evaluator_runtime` holds
the Host-only image, dependency lock and fingerprint. With
`ownership: "agent_owned"` the loader additionally requires
`task_spec.extra.iteration_stop`.

### Three splits, three different meanings

The `solver-checker` plugin names them `dev`, `validation`, `test`, and which is
which matters more than it looks:

- **`dev`** is staged into the Agent's workspace, as `dev/instances` and
  `dev/checker` — the plugin copies them there itself and names both paths in
  `.rsi/inventory.json`, so a brief may point at them without
  `workspace.seed` listing them. The only instances the Agent can run itself,
  which is why they have to be drawn from the same distribution as the other
  two: a `dev` split that is easier, smaller or differently shaped teaches it to
  improve something you are not measuring. The three sizes need not match.
- **`validation`** scores its submissions. The number it optimises against.
- **`test`** is scored once, at the end, on the selected candidate *and* on the
  reference re-measured in the same run. The only number that answers "did this
  improve".

An instance may be in exactly one split (`instances must belong to exactly one
split` — from the evaluation plugin, not the platform core), because an instance
the Agent practised on cannot also hold the result out.

**What inside an instance directory is the candidate's to read.** By default,
all of it: the solver program is handed the directory, and the Agent's `dev`
copy is the same directory. A task with a per-instance answer — a label, an
expected output, a key — names those files in
`task_setup.options.evaluation.options.checker_only`, as instance-relative globs
(`answer.json`, `**/answer.json`). The Host then stages a copy without them for
the solver lease and for the Agent's `dev` split, gives the checker the whole
directory, and runs a re-check afterwards — **which cannot catch the mistake you
are most likely to make.** That re-check asks whether any file in the copy
matches a `checker_only` glob, with the same predicate that decided what to
drop, so every file it could name was dropped a moment earlier; a review
measured 99 layout and glob combinations and produced its refusal
(`a checker-only file survived the solver view of <id>`) zero times. The case it
is described as catching — `checker_only: ["answer.json"]` with a
`nested/answer.json` beside it — is the one that passes silently. So give each
file a pattern for every depth it can appear at: `answer.json` **and**
`**/answer.json`, because fnmatch's `**/` needs a slash in the path and on its
own lets the top-level copy through. A prompt file named there is refused: `a
prompt file is declared checker_only: a session would read what only the checker
may`.

**No symlinks inside an instance.** The Host stages one with
`shutil.copytree(symlinks=False)`, so what a link means depends on what it
points at. Four shapes were measured and none is safe: a link to a directory
delivers that tree under paths nothing reading the source can see (so a glob can
hide `real/answer.json` and the copy still carries `link/answer.json`), a link
to a `checker_only` file carries its bytes past the glob written for the target,
a link out of the instance carries a foreign file's bytes in, and a broken link
makes the Host's own copy raise mid-evaluation. The fifth shape — a link to an
ordinary file inside the instance — behaves, and is refused anyway on an
argument rather than a measurement: it is a second readable path to the same
bytes, one more thing every glob has to cover, and a real file does the same
job.

The case where this costs you something is a large read-only input shared by
many instances, where links are how you avoid copying it per instance. Two ways
out that are not "copy it 100 times": put the shared input in the bundle's own
data directory and point the configuration at it, or configure `checksums`,
which brings the source under the platform's own link refusal. The generator in
the deployment skill writes no `checksums`, so a bundle built the way these
pages describe never reaches that refusal — which is why this check covers every
shape rather than only the ones that are provably unsafe. `check_task_bundle.py` refuses
them all, naming each link and its reason; the evaluation plugin refuses links
too wherever it reads the source (`source data must not contain links:`), but
only when `checksums` is configured.

Leave it empty with the answer in the directory and the task is solvable by
opening the answer. No check fails, no score looks wrong, and the run measures
file-reading. `check_task_bundle.py` (below) runs the reference program against
the same filtered copy and, for every instance of every split, reports the
answer-shaped files a candidate could still read (which is the same set as
scanning the staged copy, given the no-symlink rule above — that rule is what
makes it the same set) — whether or not any glob is
declared, since a declaration that looks right and misses one depth is the case
nothing else reports. It is the only place this gets caught before a launch.

**How many per split is a question the platform will not ask you, and it
decides whether your run can conclude anything.** A held-out mean over a handful
of instances cannot distinguish two candidates; the measured spreads at the end
of §8 are what that looks like in numbers. The platform's own solver tasks use
dozens of instances, sharded three to eight ways
(`options.shards`, an integer 1 to 64). Bring enough that the spread of your
metric across instances is small beside the difference you would act on.

Nothing then re-checks the budget for you. Raising the count multiplies the work
in every evaluation, and `task_spec.json`'s `wall_s` and `lease_count`, and the
per-instance `solver.time_limit_s`, were sized for the count you started with.

**Check the references per instance, not on the mean.** An instance whose
reference value is exactly what your reference program already achieves
contributes a tie to every attempt the Agent makes — it dilutes the comparison
the run exists to make, and looks like an ordinary instance everywhere else.
A split mean comfortably above zero hides any number of them. With a **capped**
measure — accuracy, F1, exact match — this is structural rather than a mistake:
once the best known value is the cap, every instance the reference already
solves perfectly can only tie, and the answer is a harder split, not different
reference values.

**A better feedback score is not a better task score.** On the platform's own
`epfl-lut6-synthesis` task, in a paired comparison, the arm that won the
feedback split lost the held-out one — the two rankings exactly reversed. The
same frozen reference solver scored 1.5773059818086757 on validation and
1.9255725086499347 on test. Never report a feedback score as a result.

### Writing an evaluation plugin, if you must

A minimal installable example is `examples/plugins/json_accuracy`: it scores a
candidate JSON against a Host-private answer key and returns `accuracy`, calling
no model and running no candidate code. `examples/plugins/user_process` goes
further, registering both a compute backend and a source-program evaluator.

```toml
[project.entry-points."multivac_rsi.adapters"]
"evaluation_backend/my-evaluator" = "my_package.evaluation:backend_factory"
```

```json
{"plugins": {"adapters": ["evaluation_backend.my-evaluator"]}}
```

`ThreadedEvaluationBackend` provides `evaluate` / `status` / `wait` / `cancel` /
`resume` / `receipt` / `usage`. An evaluator needing GPU, a container or a
physical environment declares a `runtime_context` parameter in its factory and
uses the Compute, Artifact, Environment and Monitor interfaces the Host injects;
it never holds scheduler credentials, and it releases every resource in a
`finally`. Three invariants whatever you write: the answer key and the scorer
are Host-trusted inputs the Agent must not be able to write; the fingerprint
binds plugin source, inputs and answer bytes together; and
`execution_context.candidate_sha256` is injected by the broker, never set by
you. More: [evaluation adapters](EVALUATION_ADAPTERS.md).

### The run configuration

One file says what this run is. The fields, the placeholder rules, and the whole
`overrides` section are in
[the skill's run-config reference](../skills/multivac-deploy/references/run-config.md)
and in [run-level access policy](RUN_ACCESS_POLICY.md); the committed examples
are catalogued in [the configuration reference](../examples/run_configs/README.md).
Three path rules cause most first-time failures:

- `package` and `run_dir` resolve against **the configuration file's own
  directory**, not the working directory.
- `{run_dir}` and `{config_dir}` expand inside `compute.options` and
  `task_setup.options`. `{site:NAME}` is bound **only** by
  `scripts/launch_example.py`, so a configuration using it cannot be checked
  with `python3 -m multivac_rsi.run_config`.
- `launch_example --config <file>` copies that file into the snapshot as
  `examples/run_configs/caller_config.json`, so a relative `package` resolves
  *inside the snapshot* and the launch refuses with
  `task package path not found: …/platform-snapshot-<commit>/examples/run_configs/package`.
  Use absolute paths in a configuration you keep outside the repository.

### Generating a working bundle

Rather than writing those files from scratch, generate a bundle that already
passes every check and then replace the problem inside it:

```bash
python3 -I skills/multivac-deploy/scripts/new_cpu_task.py \
    --output ~/my-task --repo . --task-id my-task \
    --harness dsh --base-url <your model base URL> --model <your model>
python3 -I skills/multivac-deploy/scripts/check_task_bundle.py ~/my-task/run_config.json
```

The first writes a task package, a source directory and a run configuration for
a placeholder optimisation problem that has deliberate headroom — its reference
program overshoots, and the generator refuses to write a bundle where it does
not — plus a `NEXT_STEPS.md` naming the four files that hold the problem. The
second runs your reference program under the configured argv, output name and
time limit, hands the solver side the same filtered copy of the instance the
Host stages (`checker_only`) while the checker gets the whole directory, reports
what the Host would score, and imports nothing from the platform, so it is cheap
to repeat after every edit; it executes one split per call, so run it for
`--split validation` and `--split test` too. Add `--backend docker
--worker-image <name@sha256:…> --advertise-host <address>` for a bundle that can
also start.

It is not a lease, and the difference decides what a pass means. It executes the
bundle's own programs **as you** — your environment variables (minus the
credential-shaped ones, which it lists as `dropped_env`), your network access,
your filesystem permissions, no container — so run it on bundles you trust, and
use `--no-run` to inspect one without executing anything. It does not run your
evaluator image, so a program that works here and needs a package the image
lacks still fails in the run; and it does not verify the source checksums, which
is what `--check` is for.

Two configuration traps it will tell you about, both of which pass every launch
check: a `score: objective` metric with `objective: maximize` (per-instance
scores are higher-is-better, but the plugin declares the direction as `minimize`
regardless and the broker picks the winner with `min()` — the run selects the
worst candidate it measured, so express the task as a minimisation until the
platform is fixed), and references that equal what your own program already
achieves, on all instances or on some.

## 5. The Agent: harness, model, budget, freedoms

### Harness

Five ship: `claude-code`, `codex`, `dsh`, `opencode`, `pi`. One image carries
all five.

```bash
python3 -m multivac_rsi.harness_engine
```

prints the registry: what each one needs in its image, which settings it reads,
which protocol it defaults to. An id outside it stops the run on its first line
with `unknown harness 'x'; known open-source adapters: claude-code, codex, dsh,
opencode, pi`. Another distribution can add an engine through
`multivac_rsi.harness_engines`, but may not take a built-in name. Swapping harness
is a configuration fragment, not a task change
([agent drivers](AGENT_DRIVERS.md), [availability](HARNESS_AVAILABILITY.md)):

```bash
python3 scripts/launch_example.py rsibench_aime26_configured my-run --patch agent_codex --check-only
```

`opencode` and `pi` are the least exercised of the five: one example
configuration each, and 10 and 7 runs against `dsh`'s 60, `codex`'s 55 and
`claude-code`'s 40, with one run apiece among R20's accepted four. That census,
and the earlier "zero runs, zero example configurations" it corrects, are in
[release notes](RELEASE_NOTES.md), disclosure 3. `claude-code` additionally has
to be named in `RSI_ACCEPTED_PROPRIETARY_HARNESSES`: installed is not the same
as allowed.

### Model

`agent.driver` decides the Agent's model, and it is a different chain from the
task's target model — a served generation does not become the Agent's driver
unless the configuration says so.

`kind` is `openai_compatible` (any service speaking the protocol: vLLM, SGLang,
LiteLLM, a gateway, a vendor API) or `local_serve` (an explicitly declared local
serve, never inferred from the address). `api_protocol` is `chat_completions`,
`responses` or `messages`, and `output_limit_parameter` names the matching
field. A model the platform deploys for the Agent is configured separately under
`driver_service` ([managed model services](MANAGED_DRIVER_SERVICES.md)).

`api_key_env` holds the **name** of an environment variable, never a key. The
value comes from the launching shell, or from a file that the site profile's
`credential_files` points at and the launcher reads into the controller's
environment only. If it is missing:

```text
the controller environment lacks RSI_DRIVER_KEY (required by agent.driver api_key_env)
-- the run would fail when that code first reads it. Export it before launching
(the site profile's credential_files, or the launching shell)
```

Use `driver_transport.kind: "budgeted_proxy"`. The Agent's model requests then go
through a metering proxy on the controller, their tokens count against the run's
budget, and `bounds_plugin` (e.g. `declared-api-limits`) bounds a single
response. Without a budgeted transport, a check passing says nothing at all
about cumulative model usage.

### Worker image

**No prebuilt image is published.** You build one, push it to a registry your
backend can pull from, and put your own full digest-pinned reference in the site
profile's `values.agent_runner_image`; configurations then say
`{site:agent_runner_image}` and need no editing. Every build input is public —
the base image, the platform wheels tracked in `docker/agent-runner/wheels/`,
the harness engines and Claude Code on npm and PyPI. What you need of your own:
a writable registry your backend can reach, one chance to reach public npm/PyPI
(only for the `:full` variant), and your own model credentials. Floating tags are
refused; references are digest-pinned. The Gate's TCP connection has no TLS, so
the worker-to-controller path should be a trusted network or an encrypted channel
your environment provides. Details, including the item-by-item list of what is
and is not externally obtainable:
[Agent runner image](AGENT_RUNNER_IMAGE.md).

### Budget and freedoms

The task package gives defaults; the run configuration decides this time,
without touching code or the package. The switches, and what each one opens, are
tabulated in [run-level access policy](RUN_ACCESS_POLICY.md): per-role policy,
which roles are requestable, which are service-only, each role's image, which
metrics the Agent sees, feedback granularity, budget and stop rules, the
PROVISIONING timeout, and what happens when a run ends with scores but no
choice.

Two platform limits are not yours to raise. A single run may hold at most
**eight single GPUs** at once — `max_concurrent_gpus=12 exceeds the platform
ceiling of 8 GPUs at once for one run` — and one lease may not exceed the
backend's `max_gpu_per_lease`. An over-limit lease request is rejected with
`resource_limit`; nothing is silently clamped.

## 6. Launching

```bash
export RSI_DRIVER_KEY=...
python3 -m multivac_rsi.run_config ~/my-task/run_config.json --check
python3 -m multivac_rsi.run_config ~/my-task/run_config.json --check-plugins
python3 scripts/launch_example.py --config ~/my-task/run_config.json my-run-001 --check-only
python3 scripts/launch_example.py --config ~/my-task/run_config.json my-run-001
```

Before the last line:

```bash
free -m
df -h <runs_root>
python3 -m multivac_rsi.storage status --runs-root <runs_root> --store <store>
```

One controller per layer, so a layered stack needs memory in proportion. Free
space below the site profile's `storage.min_free_bytes` refuses the launch
outright.

What `launch_example.py` does, and why each part matters: it exports the
**committed** `HEAD` with `git archive` into a read-only snapshot
(`chmod -R a-w`), generates the distribution metadata inside it, binds the site
profile's values, records the binding in `launch.json`, runs `--check-plugins`
inside the snapshot, and only then starts the controller from it. So
uncommitted edits to the checkout do not reach the run, and because they do
not, the launch **lists them and refuses** rather than running the committed
tree quietly: commit what the run needs, or pass `--allow-uncommitted` to
launch the committed tree deliberately, which records the paths it waived in
`launch_inputs.json` beside the launch. Edits to a bundle outside the checkout
apply immediately, as before. By default the launch also bills one minimal
completion against **every model service the configuration names** — the
Agent's driver, a lower layer's, a loop operation's, an evaluation's judge or
monitor — and refuses if any of them cannot bill, naming which in
`driver_probe_refused`; one service named in several places is one call, and
the others appear as `also_at`. `--no-probe-driver` skips all of it, making the
run's first turn the first thing to try any credential.

Two things about the archive itself, both of them things an operator has been
caught by. It reports progress on **stderr** while it extracts (stdout is the
one JSON summary a script parses), because on a shared volume this step takes
minutes and used to be silent. And it extracts into a `.archiving-<commit>-`
directory beside the snapshot and renames it into place when it is complete, so
losing the session mid-archive — a dropped `ssh` SIGHUPs python and the `tar` it
pipes into — leaves the snapshot's own name free and the next launch archives
afresh. An incomplete tree already sitting at that name, left by an older
launcher, is reported as `is an incomplete archive of <commit>` with the two
commands that set it aside; nothing deletes it, because the volume is shared and
a run may point at it. Put the launch in `tmux` or under `nohup` and neither
case arises.

If the site profile names a `controller_profile`, a failure in that script now
**stops the launch** and names the file and its exit status, instead of being
discarded: a controller that starts with a half-applied environment fails later,
at a model request that cannot route or a binary that is not found. A script
whose last command may fail benignly has to end in one that succeeds.

Four measured facts about those first three lines, none of them visible in their
output. Plain `--check` does not look at `RSI_DRIVER_KEY` at all and passes with
it unset; `--check-plugins` requires the variable to be *set* and refuses with
`the controller environment lacks RSI_DRIVER_KEY (required by agent.driver
api_key_env)`; neither reads the value, so a placeholder passes both. And
`--check-only` runs that same check in a shell that has sourced the site
profile's environment, so a key the profile supplies through `credential_files`
is there even when your own shell has none — which means the third line can pass
where the second refuses, and a passing `--check-only` is not evidence that your
shell is ready to launch. `--check-only` also leaves the commit snapshot behind
under `snapshots_root`; the `launch` path it prints is where a record *would* go,
and the `"recorded": false` beside it says none was written.

**A fifth thing none of those lines sees: whether the scheduler will take the
run's leases.** A checked, launched, started run whose 0-card lease has nowhere
to land simply queues — for 1800 s, or 7200 s for a lease in a card-capable
role, before `stop: placement_timeout` ends it. On a cluster whose quota targets
are split by card count that is a `--patch` away, and the committed CPU examples
do not carry the fragment themselves; [where a lease is allowed to
land](#where-a-lease-is-allowed-to-land) is the whole of it.

Useful arguments: `--site` for another profile, `--check-only`, `--patch
<fragment>` (repeatable, applied in order), `--allow-uncommitted`,
`--parent-run`, `--from-node`.
Launching a committed example instead of your own file is the same command with
the example's name in place of `--config`.

`python3 -m multivac_rsi.run_config <file>` with no flag also starts a run, directly
from the file — no snapshot, no launch record, no site binding. Convenient; it
gives up the provenance the snapshot provides.

## 7. Watching a run

```bash
python3 -m multivac_rsi.runs --list      # one table, then exit
python3 -m multivac_rsi.runs             # the terminal console
python3 -m multivac_rsi.runs --web       # the same facts as a page, loopback only
```

Without `--runs-root` these read the site profile's `runs_root`; pointed at a
directory that is not there, they refuse with `runs root not found: <path>`
rather than showing an empty table.

**What the console shows is the platform's commands, not the Agent's.** The run
console displays the text of the commands the platform executed through its
lease sessions. A command the Agent asked for with `lease.exec` is handed to the
backend by `ComputeGateway.exec` and never passes the session that writes a
`session_cmd` ledger line, so it never appears there: looking for what the Agent
ran on a console is looking at a screen that will not show it. For that, read
the activity timeline (§8, `python3 -m multivac_rsi.activity <run directory>`), which
also carries the arguments the Agent passed to its tools.

**Mid-turn there is a live stream for two of the engines — a design goal, not yet
a measured one.** Until a turn ends nothing the Agent does reaches the control
host: snapshots are written between turns, the session archive at the end. A
worker running `dsh` or `pi` can also ship the newly written part of its trace
every `agent.evidence.live_stream_interval_s` seconds — default 20, `0` off,
otherwise a whole number from 5 to 300, and only while native trace export is on
— through the same redaction pass the archive uses, so a console can show a turn
in progress. `codex`, `claude-code` and `opencode` have no live source: those
runs simply have no stream, which is not recorded as a stream that stopped. A
stream can stop itself on a limit, a verification failure, or falling so far
behind that the worker has already dropped a chunk; both consoles say so when it
does, since a stopped stream otherwise just looks quiet.
`examples/config_fragments/agent_live_stream_off.json` turns it off. **None of it
has run on a real lease yet** — it is written and reviewed, and how it behaves
under a real run is not established. [activity](ACTIVITY.md) has the mechanism,
the chunk format and what the host compares the stream against afterwards.

**Treat whatever is on either screen as carrying sensitive material.** That text
goes through a redaction pass first, and the pass is **best-effort, not a
guarantee**: it removes key values the rendering process itself happens to hold,
and it blanks a slot whose *name* reads like a credential. A key in a slot whose
name does not read that way, or a bare key with no name beside it, reaches the
screen unchanged — and a `[REDACTED]` appearing on a line does not mean that
line is clean. Monitor's raw-records page (platform events, native session
archives) does not pass through that layer at all. The exact rules and the
shapes measured to slip through are in [known issues](KNOWN_ISSUES.md), item 14,
and in [Monitor console](MONITOR_CONSOLE.md). Read those before you screenshot a
console for anyone, and do not assume a screenshot is safe to share.

The web console has four screens — `runs`, `tasks`, `compare`, `storage` — and
is **read-only unless you say otherwise**. Each write is a separate permission,
because each widens what someone who can reach the page can do:
`--web-allow-release` (reclaim storage), `--web-allow-launch` (start, stop,
repeat runs — it spends your compute, so it is not the same permission as
reclaiming), `--web-allow-desk` (answer an outside step a run is waiting on).
`--web-behind-proxy` drops the secret from the URL path and binds loopback only,
on the assumption that a proxy in front authenticates — if it does not, the page
is public. Without it the page is served under a random secret path and the
command prints the `LocalForward` line to use.

The read-only Monitor is a separate console — run overview, recent actions,
evaluation curves and receipts, the improvement ladder, budget and lease
observations:

```bash
python3 -m multivac_rsi.monitoring.server --config examples/monitor_config.json \
    --runs-root <runs_root> --port 8766
ssh -L 8766:127.0.0.1:8766 <control host>
```

Loopback only; reach it over an SSH tunnel. Details:
[Monitor console](MONITOR_CONSOLE.md). Ways to expose either console, and what
each gives away: [deployment guide](DEPLOYMENT_GUIDE.md) §8.1.

## 8. Taking the results

| Path | What it holds |
|---|---|
| `control/monitor_result.json` | `ok`, and the stop reason |
| `control/run_config.json` | the configuration this run actually used, after binding |
| `final_evaluation/selected/receipt.json` | the held-out score — **the result** |
| `final_evaluation/<reference id>/receipt.json` | the reference re-measured in the same run; the only fair comparison |
| `monitor_trajectory.jsonl` | the event stream |
| `ledger.jsonl` | what it cost |
| `compute_device.jsonl` | every backend call and its outcome |
| `agent_process/report.json` | how the session ended |
| `control/layer/` | a layered run's own records |

### Reading what a run did, offline

```bash
python3 -m multivac_rsi.activity <run directory>                  # one summary object
python3 -m multivac_rsi.activity --survey <runs_root>              # every run under a root
python3 -m multivac_rsi.activity --rows --kind tool <run directory>   # one JSON object per row
python3 -m multivac_rsi.activity --rows --show-output <run directory>  # and what the tools returned
python3 -m multivac_rsi.activity --inferred <run directory>   # the inferred calls, one JSON object per line
```

No site profile, no key, no running controller: it reads the records a finished
run left behind. The summary counts the rows it built and, more usefully, says
where they came from and what it could not read — `sources` per file, `unread`,
`how_known`, and in `--survey` both `runs_that_could_not_be_read` and
`engines_with_a_reader_no_trace_reached` (an engine whose records it knows how to
read but found none of). `--kind` selects `tool`, `gate`, `platform_cmd`,
`model_turn`, `loop_step` or `agent_text`. `masked` counts what the redaction
pass blanked, by name and kind — never values; it can show you that too much was
hidden, never that too little was.

**What `--rows` prints by default, and what it holds back.** A tool row's
`output` arrives as `{chars, cut, folded: true, text: null}`: how much there
was, whether it was cut, and no text. `--show-output` prints the text and
`--show-thinking` the Agent's plain-text thinking — measured on one run, the
same 37 tool rows went from 0 characters of text to 30816. The Agent's own
speech is shown either way, and it quotes what it read. One thing prints even
while folded: the head of a *failed* call's result, in `error` — measured across
60 runs, 40 folded rows carried one, the longest 314 characters. That is a place
a credential can reach the screen (a service echoing a key in a 401 body, a
shell reporting a bare token as an unknown command), and it is a kept trade,
not an oversight: why a call failed is worth more on the screen than that line
costs. So the default is a summary, not a safe screen. What the redaction pass
does and does not catch in this text, with the four families it leaves verbatim,
is in [activity](ACTIVITY.md#what-remains-visible-in-screen-output-and-text) under *What remains visible in screen output and text*.

**Inferred blocks.** The `inferred` section says which of three blocks each tool call was doing —
observe, change or experiment — as judged by a rule table (action-block v3), or `unknown` when the rules
cannot tell. The summary carries its counts rather than its answers: how many calls were inferred, how
many were left unknown, and which engines with calls are off. Its engine table is cut to the engines
that made a call in this run, so a run that only ever used one engine does not read as if all five had
been at work; `--inferred` and the library answer keep the whole measured table. `--inferred` prints the calls themselves,
one per line, each pointing at its row by `seq` of that same read. It prints them alone: combined with
`--rows`, `--survey` or `--no-inferred` it refuses with `python -m multivac_rsi.activity: error: --inferred
prints the inferred calls alone; not with --rows, --survey or --no-inferred`, exit 2. `--no-inferred`
leaves inference out. They are inferred, not recorded: no row changes, and a view must draw them apart
from recorded steps. The rules were checked on a sample before being turned on. Where they cannot tell
they say unknown rather than guess. Inference is on only for the five engines checked (claude-code,
codex, dsh, opencode, pi), not all checked equally, and only while the three files the measurement is
bound to are byte for byte the ones checked: the rules, the file that says what they read, and the
canary that holds the chain in front of them steady. Otherwise the summary says why it is off, naming
the file when a file is what changed. How they were checked — on a sample of 750 calls in which 150
could not be labelled — with the numbers and what they cannot tell, is in
[activity](ACTIVITY.md#what-was-verified-before-inference-went-live) under *What was verified before inference went live*.

Two measured behaviours worth knowing before you trust an empty result. A path
that does not exist refuses — `python -m multivac_rsi.activity: error: not a
directory: <path>`, exit 2 — but **a directory that is not a run does not**: it
exits 0 with `rows: 0` and an empty `unread`, which is indistinguishable from a
run that did nothing. Check the path before you conclude a run was idle. And the
timeline carries the arguments the Agent passed its tools verbatim — with
`--show-output`, the results too — through the same best-effort redaction as the
console (§7), so it is the same kind of screen: not something to paste
elsewhere. The page for it is [activity](ACTIVITY.md).

Three readings to keep apart, because mixing them is how a run gets
over-reported:

1. The **feedback (gate) score** — on the split the Agent optimises against,
   submitted repeatedly. In the trajectory it is `aggregate` on an
   `event=="submit"` line, and it is a bare float, not a mapping.
2. The **held-out score** — produced once per run, in
   `final_evaluation/selected/receipt.json`. One task, `ai4ai`, puts it under
   `formal_evaluation/selected/` instead, so a `find` for `final_evaluation`
   comes back empty there and it looks as if there is no score.
3. The two are not interchangeable, as §4 shows with numbers.

**Report a score with its scale.** Measured spreads: on `epfl6` the between-seed
spread of the held-out metric is 0.0775, so with three seeds per arm the
standard error of a difference between two arms is about 0.065 and nothing
smaller is distinguishable; `ai4ai`'s held-out split has 413 samples, so a single
accuracy has a standard error of about 0.024.

**A layered run has two levels.** The top `control/monitor_result.json` is the
*parent* session; the research run is under `children/l001-*/run/` with a result
of its own. A parent `ok: false` beside a child `ok: true` is possible and has
happened.

Reclaiming space is deliberately a two-permission, typed-confirmation affair:
`d` in the terminal console, or `--web-allow-release` for the page, and
`python3 -m multivac_rsi.storage release|gc` prints a plan and does nothing without
`--apply`. On a shared machine, hand the plan to whoever owns the data rather
than running it ([storage](STORAGE.md)).

## 9. When something refuses

The platform refuses rather than degrades, and the refusal text names the field,
the file or the variable. Read it before changing anything. A table of the ones
you will actually meet — with cause and fix, and all of them captured from a
real checkout — is in
[the skill's refusals reference](../skills/multivac-deploy/references/refusals.md).
The full list of known defects with their symptoms is
[known issues](KNOWN_ISSUES.md).

**What a passing check has been measured to miss.** Breaking one known-good
bundle one way at a time, `--check-plugins` passed on all three of these:

| The mistake | Where it actually surfaces |
|---|---|
| an instance with no value in `references.json` | when the plugin prepares the source, or as a wrong score |
| a floating image tag instead of `name@sha256:…` | when the plugin prepares, before it leases anything |
| an unknown key in `compute.options` | when the backend factory is called with it |
| a harness binary that is not where the Agent will run | the run's first turn; a check imports no engine |
| a task with no headroom — a reference program that already achieves every reference value | never. The run completes and every score is 0 |

That is [known issue](KNOWN_ISSUES.md) 9 — `--check-only` passing does not mean
a run starts — with specifics. `check_task_bundle.py` catches the first and the
last of them, and several things no check looks at: a checker printing no JSON,
a reference program writing no output or exiting non-zero, an instance directory
that is not there.

One more field that disagrees with its exit status:
`scripts/launch_example.py` without `--check-only` prints `"check_ok": true` and
exits **1** when its driver probe cannot bill a completion. The configuration
check did pass; the launch was refused after it and nothing started. Grade a
launch on the exit status, not on `check_ok`.

Two endings that are not the same thing. **`missing_session_report`**: the
session never wrote anything, not even a heartbeat. **`transport_lost`**: it was
writing heartbeats and the transport was cut from the far end — cause still
unknown, with configured timeouts and channel idleness ruled out
([known issue](KNOWN_ISSUES.md) 12).

## 10. What is not established

Said plainly, because it decides what you can claim from a run:

- **Layering runs; that it pays off is not shown.** An outer ring rewrites the
  inner ring's algorithm at round boundaries, and the mechanism works. No
  demonstrated gain ([multi-layer RSI](MULTILAYER_RSI.md)).
- **Self-improving weights run end to end; no gain from them has been shown.**
- **This path has not been executed on a machine outside the platform's own
  site.** Every real run so far has used one control machine, one site profile,
  one registry, one scheduler. The parts needing another kernel, scheduler or
  registry are planned, not evidenced:
  [external user path](EXTERNAL_USER_PATH_PLAN.md).
- **No single-machine backend has been seen to finish a `solver-checker` run.**
  `local` cannot start one and `docker` does not get past the first instance's
  cleanup, for the reasons in §3. The route is proven on `rjob`. So the
  "bring your own compute" story is, today, complete for a cluster and partial
  for one machine.
- The improvements and non-improvements that *are* on the record, per task:
  [supported tasks](SUPPORTED_TASKS.md), and
  [release notes](RELEASE_NOTES.md), where what is unproven comes first.

### Local container deployments & public framework Dockerfiles

- **Zero-registry local container runs**: any compute backend declaring `Capabilities.local_image_ids=True` (such as the built-in `docker` backend) accepts locally built tags or immutable local Image IDs (`sha256:<64hex>`). At launch time `scripts/launch_example.py` asks the backend's `resolve_image()` method to pin local tags to their immutable digest/ID before writing `launch.json`; remote backends (`rjob`, etc.) continue to require registry-qualified `<registry>/<repo>@sha256:<64hex>` references.
- **Multi-arch Agent runner targets**: `docker/agent-runner/Dockerfile` provides `linux/amd64` + `linux/arm64` targets for all 5 built-in harnesses (`pi`, `codex`, `opencode`, `claude-code`, `dsh`, and `full-online`) with `--cap-drop ALL`-compatible `/workspace` permissions.
- **Public Dockerfiles for all 42 frameworks**: see [`docker/frameworks/README.md`](../docker/frameworks/README.md) and [`docker/frameworks/manifest.json`](../docker/frameworks/manifest.json) for self-contained `Dockerfile.gpu-base`, `Dockerfile.training`, `Dockerfile.inference`, and `Dockerfile.evaluation` recipes (no private registry required).
- **Local Docker config checklist**: set `compute.options.workspace_root` to `"{run_dir}"`, set `lower_ssh: false` for layered runs on backends without `DirectSshBackend`, lower `storage.min_free_bytes` in `site.json` on 256–512 GiB laptops, and on macOS Colima pass `--disk 20 --mount <workspace>:w` when your workspace lives outside `$HOME`. See [`docs/DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md) §11 for the full walkthrough.


## Appendix A — command names with and without an install

Both forms run the same entry point. The module form needs `PYTHONPATH=src` and
nothing installed; the script form needs `pip install -e .`.

| Module form (this page) | Console script | What it does |
|---|---|---|
| `python3 -m multivac_rsi.run_config` | `multivac-rsi-run` | check or launch a run configuration |
| `python3 -m multivac_rsi.monitoring.server` | `multivac-rsi-monitor` | the read-only Monitor console |
| `python3 -m multivac_rsi.agent_cli` | `multivac-rsi` | the Agent-side CLI, which talks only to the Host's gate |
| `python3 -m multivac_rsi.framework_images` | `multivac-rsi-images` | prepare configured framework images offline |
| `python3 -m multivac_rsi.runs` | — | the runs console, terminal or web |
| `python3 -m multivac_rsi.storage` | — | inspect and reclaim run storage |
| `python3 -m multivac_rsi.snapshot_metadata` | — | generate the distribution metadata a fresh checkout lacks |
| `python3 -m multivac_rsi.harness_engine` | — | print the harness registry |
| `python3 -m multivac_rsi.inbound` | — | submit / status / fetch, for calling the platform from your own harness |
| `python3 -m multivac_rsi.human_step` | — | answer an improvement-loop step the platform cannot perform |

The Agent-side CLI (`multivac-rsi` / `python3 -m multivac_rsi.agent_cli`) and the
operator-side commands are for two different people: the first speaks only to
the Host's agent gate through `RSI_AGENT_GATE` and never to a scheduler. Mixing
the two is the single most common misuse.

## Appendix B — where to go next

**Operate** — [usage guide](USAGE.md) · [deployment guide](DEPLOYMENT_GUIDE.md) ·
[Monitor console](MONITOR_CONSOLE.md) · [run nodes](RUN_NODES.md) ·
[storage](STORAGE.md)

**Adapt** — [three kinds of registration](REGISTRATIONS.md) ·
[compute adapter contract](ADAPTER_CONTRACT.md) ·
[task package format](TASK_PACKAGE.md) ·
[evaluation adapters](EVALUATION_ADAPTERS.md) ·
[Agent drivers](AGENT_DRIVERS.md) · [Agent runner image](AGENT_RUNNER_IMAGE.md) ·
[run-level access policy](RUN_ACCESS_POLICY.md) ·
[calling the platform from your own harness](INBOUND_ENTRY.md)

**Understand** — [technical overview](TECHNICAL_OVERVIEW.md) ·
[the six positions of the loop](IMPROVEMENT_LOOP_STEPS.md) ·
[multi-layer RSI](MULTILAYER_RSI.md) · [observation](OBSERVATION.md)

**Know its state** — [release notes](RELEASE_NOTES.md) ·
[known issues](KNOWN_ISSUES.md) · [supported tasks](SUPPORTED_TASKS.md) ·
[what a check proves](WHAT_A_CHECK_PROVES.md) ·
[external user path](EXTERNAL_USER_PATH_PLAN.md)

Everything else: [the full documentation index](README.md).
