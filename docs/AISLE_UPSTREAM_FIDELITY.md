# AISLE packages: what is faithful to upstream, and what is not

Date: 2026-11-17. Scope: the four AISLE task packages
(`aisle_color_001_openloop`, `aisle_color_4targets_openloop`,
`aisle_color_safety_openloop`, `aisle_pka_estimation_static`) and the eight run
configurations that drive them.

Upstream is [MasterAI-EAM/ai-scientists-last-exam](https://github.com/MasterAI-EAM/ai-scientists-last-exam)
(Apache-2.0) at `ff377f3b92966383d262c957740f797bec5a6add`, the commit every
package pins. Every number below was read from a local clone checked out at that
revision, not from a summary:
`tasks/chemistry/<task>/environment/Dockerfile` for what the evaluated agent
can import, `task.toml` `[agent] timeout_sec` for its deadline, and
`instruction.md` for its action limit.

This is the honest list, not a report of success: one gap is fixed behind a
site value, one is recorded and left to the lead, and one is open for all four
packages.

## The finding

Our AISLE packages gave the evaluated session a bare `python:3.12-slim`-class
environment and **declared no packages at all**, while two of the four upstream
tasks install a scientific stack at image build time and then seal the agent
offline.

| upstream task | its agent image pip-installs | `[agent] timeout_sec` | action limit |
|---|---|---:|---|
| `color_001` | nothing | 900 | 12 experiments |
| `color_4targets` | nothing | 3600 | 20 plates |
| `color-matching-safety` | `numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1` | 28800 | 12 experiments |
| `pka-estimation` | `numpy==2.2.6 scipy==1.15.3 pillow==11.2.1 matplotlib==3.10.3` | 28800 | 10 actions |

Two consequences we measured rather than reasoned about:

* **pka-estimation.** Upstream's own reference solution
  (`solution/solve.py`) does `import numpy as np` and `from PIL import Image`
  and digitises the plot pixels. **It cannot even import in our session.** In
  `aisle-pka-smoke-20261117e` one session spent 57 of its 60 minutes
  hand-writing a pure-Python PNG decoder after `import PIL` and
  `pip3 install pillow` both failed.
* **color-matching-safety.** Upstream's own `solution/solve.py` happens to be
  standard library only, so the reference never exercises the gap. It is still
  real for an agent searching under a forbidden CIEDE2000 band, which is what
  the stack is installed for.

`color_001` and `color_4targets` install no pip packages upstream and their
references (`solution/reference.py`) are standard library only, so their
environments were left alone. The `environment/requirements.txt` sitting beside
their Dockerfile is **not** a session requirement: it belongs to
`simulator.Dockerfile`, the colour simulator, which upstream's agent reaches
only over HTTP and which this packaging keeps with the checker.

Nothing in the audit's summary turned out to differ from the upstream files.

## What is now faithful

**The mechanism is the one the platform already had**: a task image derived
from the pinned agent runner, named by a site value, declared in the task
package. It is how the five CPU solver tasks and the ten Few Shots tasks
already work (`docker/cpu_tasks/*.Dockerfile`, `extra.lease_images`,
`docs/CPU_SOLVER_TASKS.md`). Nothing was added to `src/multivac_rsi/`: an evaluation
is a plugin, and what a task's environment provides is a fact about the task.

There is no faithful route that avoids an image. The session is sealed: every
package's `worker` role is `network: none` and refuses `^pip\b.*install`, so a
library can only arrive in the image.

Each package's `task_spec.json` now carries, under `extra`:

* **`session_environment`** — the `image` (as `{site:NAME}`), the `build`
  Dockerfile where one exists, `packages` as `{distribution: exact version}`,
  `upstream_packages` beside it, and the upstream file the figures came from.
  `extra` is Agent-visible, so declaring it also tells the Agent what it may
  import instead of leaving it to find out by failure.
* **`session_budget`** — our `session_timeout_s`, upstream's
  `upstream_agent_timeout_s`, upstream's `upstream_action_limit`, and the
  deviation in words.

`tests/test_aisle_package_fidelity.py` holds all of it: that each of the four
packages declares what its environment provides, that the two fixed packages
name upstream's exact versions, that the Dockerfile installs exactly the
declared set and imports it at build time, that both run configurations put the
session on the declared image, and that the declared time budget is the one the
harness run configures. Upstream's own figures are pinned there too, because a
fact about another repository at a fixed commit drifts without anyone noticing.

### The two images

Both were built on 2026-11-18 from the pinned agent runner and pushed to the
deployment's private registry. Their digests are bound as the site values
`aisle_pka_image` and `aisle_safety_image` in the deployment's own git-ignored
profile, never in this repository. `docker/aisle_tasks/pka.Dockerfile` and
`docker/aisle_tasks/safety.Dockerfile` say exactly what each contains:
`ARG BASE` / `FROM ${BASE}` on the pinned agent runner, `USER root`, one
`pip install --no-cache-dir` of upstream's exact pins, and an import check so a
broken wheel fails the build instead of the run. Before the push each image
imported its pins at exactly these versions with networking off, both as the
image's default user and as `rsi`.

The build proxy goes in as Docker's predefined `http_proxy` / `https_proxy`
build args, which `docker history` does not record. The first build passed it
as a custom `PIP_PROXY` ARG -- the pattern of `docker/cpu_tasks/fsrec.Dockerfile`
-- and the site's proxy address came out in the image history in clear text; it
was rebuilt before anything was pushed. The reason this section used to give for
`PIP_PROXY`, that the runner image carries its own proxy in `ENV`, does not hold
for the pinned runner: it sets none.

| | image | site value | pins |
|---|---|---|---|
| pKa | `multivac-rsi-aisle-pka` | `aisle_pka_image` | `numpy==2.2.6 scipy==1.15.3 pillow==11.2.1 matplotlib==3.10.3` |
| safety | `multivac-rsi-aisle-safety` | `aisle_safety_image` | `numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1` |

Both site values are in `examples/sites/example.json` as placeholder digests.
**Until a deployment binds them, a launch of either configuration stops at the
unbound site value rather than quietly running on a bare image.** One step is
open, and only if wanted: the Agent's own `agent.worker.image` is still the
plain runner, so the Agent can import these libraries only in the leases where
its solver runs, not where it edits. Using a task image there also needs its
digest in `SOLVER_BUILDS` in `tests/test_portable_agent_runner_image.py`, which
records which harness binaries a build is known to hold.

## Which upstream revision a package was built from

A second hole, of a different class: `aisle_color_001_openloop` declared
`upstream.task_version = "3.0.0"` and **no `upstream.commit`**, while the other
three AISLE packages all pinned
`ff377f3b92966383d262c957740f797bec5a6add`. A version string is a far weaker
pin than a revision -- upstream can move a task without moving its version, and
nothing here would notice -- and color_001 is the package the headline
self-improvement result rests on.

The package was faithful, only unpinned: read at that revision,
`tasks/chemistry/color_001/task.toml` does say `version = "3.0.0"` and
`[agent] timeout_sec = 900.0`. The commit is now pinned there too, taken from
the revision itself rather than copied from a sibling package, and it is the
one color_001's own `development_records/01_UPSTREAM_RESEARCH.md` and
`06_SOURCE_PREPARED.md` already named. Two tests hold it: every AISLE package
pins the commit and the repository, and the commit a spec pins is the only
40-hex revision its own records name -- a spec that contradicts its records is
worse than one that is silent. The AISLE packages are found by glob and checked
against the pinned-figures table, so a fifth cannot arrive without a commit,
an upstream task path, a deadline and an action limit.

### The same class of hole elsewhere

Every other task package was checked for a declared upstream whose revision is
unpinned, abbreviated, or at odds with the package's own records. Two results:

* **`ai4ai_dpo_preference_alignment` pinned an abbreviation.** Its spec said
  `AI4AI-Bench/tasks/dpo_preference_alignment@5ced1e2` while its own README and
  `development_records/MANUAL_AUDIT.md` carried the full
  `5ced1e2eb1882baf52e6d928f9257006aa71968c`, so a reader of the spec got the
  weaker form. Widened to the full revision, verified as an extension of the
  abbreviation and against the package's own records -- not a new claim about
  upstream. `test_a_declared_upstream_revision_is_written_in_full` in
  `tests/test_task_package_format.py` now holds it for every task package,
  skipping `@sha256:` image digests, which are not revisions.
* **`anthropic_aar_sycophancy` declares an upstream with no identifier at all.**
  `extra.selected_upstream_task` is the bare string `"AAR sycophancy"`: no
  repository, no revision, and nothing elsewhere in the package supplies either
  (its only hex is the runner image digest). Reported, not fixed: the right pin
  is not derivable from the package, and inventing a revision would be worse
  than naming the gap.

The remaining packages are clean. `godel_gpqa_drop` pins
`upstream_commit` in full; `posttrainbench_aime2025` pins both
`official_upstream` and `inspect_evals_upstream` as `repo@<40-hex>`. The CPU
solver, Few Shots, OSWorld, RoboCasa and WildClaw packages declare no upstream
revision in their spec because their source is pinned by content instead --
`sources.data.files.SHA256SUMS` in the run configuration, checked file by file
at prepare time (`docs/CPU_SOLVER_TASKS.md`). That is a stronger pin than a
revision, not a missing one.

## What still deviates, and why

1. **The two images are not built.** Declared, pinned and tested; not pushed,
   not recorded, never run. No AISLE run has yet executed on them.
2. **The Agent's own shell still runs the plain runner.** `agent.worker.image`
   stays `{site:agent_runner_image}` in all eight configurations; only the
   evaluated sessions, the candidate solver and checker leases, and the worker
   leases the Agent requests move to the task image. The reason is mechanical:
   `can_run` credits an image with harness binaries only by recorded digest,
   and an unbuilt image has none. The CPU solver tasks do put the Agent's shell
   on the task image, so this is a gap to close when the digests exist — until
   then the Agent cannot `import numpy` where it edits, only where it tests.
3. **One session time budget serves four tasks whose upstream budgets differ by
   32x.** The three colour packages declare `session_timeout_s: 3600` and pKa
   `7200`, against upstream's 900, 3600, 28800 and 28800. The figures are this
   platform's own, from its own evidence: at concurrency 4 with 1800 s, 5 of 8
   reference sessions timed out without a plan (`aisle-color001-smoke-20261116h`),
   so all four got an hour; on 2026-11-18 the lead widened pKa to two hours
   after two of four reference sessions of `aisle-pka-smoke-20261118f`, with the
   task image in place, still ran out the hour without an answer (an unanswered
   instance scores 14.0, so the hour, not the reading, set the score). The
   request timeout follows the session's and the env lease outlasts every wave.
   The two figures sit next to each other in each package, and a test keeps the
   declared number equal to the one the run configures.
4. **Neither side's budget is directly comparable.** Upstream is closed loop and
   its budget covers choosing and reading every measurement; a session here
   answers one instance open loop, writing one plan and reading nothing back.
   Each package's `extra.protocol_deviation` already said this; the budget
   fields now repeat it where the numbers are.
5. **Our session is told which libraries it has; upstream's agent is not.**
   Upstream's `instruction.md` names no package. Ours now does, in
   `agent_session_brief.md`, because upstream's agent can run `pip list` and
   reach a mirror and ours can do neither. A deliberate deviation in the
   direction of not wasting the budget on discovery.
6. **Resources are more generous than upstream's, not less.** Upstream gives its
   agent 2 CPUs and 2048 MiB (colour) or 4096 MiB (pKa, safety); our sessions
   get `cpu: 4`, `mem_gb: 16`. Unchanged, and flagged only so the comparison is
   not mistaken for like-for-like.
7. **The apt layer is missing for all four packages — a gap the libraries audit
   did not cover.** Upstream's agent image apt-installs `bash`,
   `ca-certificates`, `curl`, `git`, `tmux`, `nodejs`, `npm` and `ripgrep`
   (plus `procps` for the two colour tasks), and says why: "nodejs/npm/ripgrep/
   procps are what the codex and claude-code harnesses install at setup time;
   baking them in keeps trial setup off the Debian mirrors". The agent runner
   has **no apt layer at all** (`docker/agent-runner/Dockerfile`: "No apt/npm
   at build time — control-host typically cannot reach Debian/npm"), so a
   session has only what `python:3.12-slim` ships plus the vendored harness
   binaries, and being offline it cannot install any of it. This affects the two
   colour packages too, which are faithful on *pip packages* only. Closing it
   means an apt layer in a derived image, built where a Debian mirror is
   reachable, and an image for the colour tasks that today need none — more than
   this lane's scope, so it is recorded here and not silently started.
8. **`^pip\b.*install` is narrower than it reads.** It denies `pip install` but
   not `pip3 install`, `python -m pip install` or `uv pip install` — `\b` does
   not match between `pip` and `3`. What actually stopped the pKa session's
   `pip3 install pillow` was the absent route, not the command policy. The
   policy is still correct for a sealed session; it is just not the thing doing
   the sealing. Left as found, because tightening a command denylist is a
   platform-wide decision, not a package one.
