<p align="center">
  <img src="docs/assets/readme/hero.svg" width="100%" alt="Multivac — 以一环，应万变 · One loop. Infinite forms. A ring with three stations: observe, change, experiment.">
</p>

<p align="center">
  <b>A configuration-driven research platform for recursive self-improvement (RSI):<br>one codebase, any task, any compute, any Agent.</b><br>
  <sub>Latest release: <b>AC002</b> (2026-11-20) · <code>main</code> keeps moving after it, so the code here may be newer than the release notes · previous release: AC001</sub>
</p>

<p align="center">
  <a href="#-one-loop">One loop</a> ·
  <a href="#-same-loop-different-tasks">Results, as they are</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="docs/RELEASE_NOTES.md">Release notes</a> ·
  <a href="docs/KNOWN_ISSUES.md">Known issues</a>
</p>

> For decades, Multivac had helped design the ships and plot the trajectories that enabled man to reach the Moon, Mars,
> and Venus, but past that, Earth's poor resources could not support the ships. […] But slowly Multivac learned enough
> to answer deeper questions more fundamentally, and on May 14, 2061, what had been theory, became fact.
>
> — Isaac Asimov, *The Last Question* (1956)

> **Names**: the product is called **Multivac**, and development releases are numbered **AC001, AC002, …**.
> The Python package is still called `rsiplat` — `import rsiplat`, the distribution name, the `src/rsiplat/` directory and
> the prefix of the ten entry-point groups all stay as they are. Renaming the package is a separate pass (3568 occurrences
> carrying an import), scheduled after the validation runs, and not done in this release. The version a wheel reports is
> `version` in `pyproject.toml` (PEP 440, currently `0.1.0`); `AC002` is a release name, not a PEP 440 version,
> and it is declared as `RELEASE_NAME` in `src/rsiplat/__init__.py`.

> **Read two pages before you ship**: the [release notes](docs/RELEASE_NOTES.md) — AC002's disclosures first, AC001's
> kept below them (which things work as a mechanism
> but have no proven effect, and which things are wired up yet have never been run) and [known issues](docs/KNOWN_ISSUES.md).

## Contents

- [⭕ One loop](#-one-loop) — abstraction · access · algorithms · form · examples
- [📊 Same loop, different tasks](#-same-loop-different-tasks)
- [📢 News](#-news)
- [🧱 Three kinds of registration, everything else is configuration](#-three-kinds-of-registration-everything-else-is-configuration)
- [💡 Technical Highlights](#-technical-highlights)
- [🧩 Supported Tasks](#-supported-tasks)
- [🏗️ Architecture Overview](#️-architecture-overview)
- [🚀 Quick Start](#-quick-start)
- [📁 Project Structure](#-project-structure)
- [📚 Documentation](#-documentation)
- [🐳 Agent Runner Image](#-agent-runner-image)
- [🤝 Contributing](#-contributing)
- [🙏 Acknowledgements](#-acknowledgements)
- [📄 License](#-license)

## ⭕ One loop

**Observe, change, experiment — and back to observe.** Whatever makes an AI improve itself here, it is always this same
loop. What you write down, it follows; what you leave open, the Agent decides.

The main Agent decides for itself what to change, what compute to request, when to evaluate, what to do next round and
which candidate to deliver as final; the Host only supplies resource execution, fixed evaluation, permissions, budget,
audit and observability.

### I · Abstraction — the loop stays, only a configuration changes

<p align="center"><img src="docs/assets/readme/config.svg" width="100%" alt="A run configuration with five rows — task, model, evaluation, what is improved, compute — and four committed configurations as columns."></p>

Not one place in the loop is written for a particular task. **One piece of research is one configuration**: the task, the
model, how it is scored and what is held out, what is being improved (a harness, weights, or a strategy), and which
compute stands behind it. Swap the configuration and the same loop does another piece of research. The four columns
above are committed files in `examples/run_configs/`.

Facing this platform, a user has **only three things that are called registration** — a device, a library, an
algorithm (see [three kinds of registration](#-three-kinds-of-registration-everything-else-is-configuration)). Every
other single thing is configuration.

### II · Access — one gate to the real world

<p align="center"><img src="docs/assets/readme/gate.svg" width="100%" alt="The Agent's requests pass the Agent Gate (permission, budget, ledger) before reaching compute, environments, physical devices or your own device; an out-of-policy request is refused."></p>

The Agent never touches a device directly. Every request passes the **Agent Gate** first: it checks the permission, charges
the budget, writes the ledger, and only then lets the request through. Whatever stands behind the gate, the Agent's side
does not change. Solid boxes have run on the platform; dashed boxes use the same interface but **have not been wired** —
today every device is a compute backend, and desktop VMs and robot simulators are reached as leases on one
(see [pluggable compute](#pluggable-compute-every-backend-is-a-device)).

### III · Algorithms — split one round into atomic operations

<p align="center"><img src="docs/assets/readme/loop.svg" width="100%" alt="Six positions on the ring — observe, hand-off, change, hand-off, experiment, hand-off — each filled by operations. Rows show a free Agent, GEPA, RSIHub, FlashRSI and your own algorithm."></p>

The ring has six positions: three blocks and the three hand-offs between them. Each position holds a sequence of atomic
operations, run in order. Any position can hold an operation you define; a position left open is filled by the Agent;
**leave every position open and you have a free research Agent** — which is what most committed configurations are.
Because a round comes apart like this, whole algorithms and algorithm libraries fit in: GEPA's Pareto selection and
reflective mutation, RSIHub's nine stages over four positions, FlashRSI's single `evolve` covering three. What these
adaptations have and have not shown is in
[the improvement loop has six definable positions](#the-improvement-loop-has-six-definable-positions-and-freedom-is-the-absence-of-operations)
and entry 6 of the [AC001 release notes](docs/RELEASE_NOTES.md).

### IV · Form — the harness comes to the front

```text
you      › Make this scheduling solver faster again.
harness  › Tried a few routes; none of them good enough.
harness  › Breaking it into a configuration: task, evaluation, what to improve, budget.
harness  › Handed to the loop in the background — carry on with your work.
harness  › Found one. Verified on the held-out split; the candidate is here.
```

Use your own coding harness as usual. When a problem is hard, it breaks the problem into a run configuration, hands it to
the platform, and comes back with a verified candidate. The entry it uses is three commands —
`python -m rsiplat.inbound submit | status | fetch` — see [inbound entry](docs/INBOUND_ENTRY.md) and
[people use the platform as their own harness](#people-use-the-platform-as-their-own-harness).

### Examples on the same loop

<p align="center"><img src="docs/assets/readme/generations.svg" width="100%" alt="Generation 0 does the task, generation 1 trains an adapter for itself, generation 2 takes over."></p>

**Self-improving weights.** The model at the centre of the ring is both the researcher and the thing being improved; each
generation keeps one LoRA adapter, so the lineage stays traceable. The mechanism — base + generation-0 adapter driving
generation 1 — has run end to end on a 2B model; four promotions moved the score by +0.04 / −0.05 / −0.01 / +0.07, which
**shows the mechanism, not a gain**.

<p align="center"><img src="docs/assets/readme/layers.svg" width="100%" alt="Three nested rings: L0 does the task, L1 rewrites L0's algorithm, L2 rewrites L1; edits land at a round boundary. Beside it, an environment feeds the loop through observation channels that an upper layer can add or rewrite."></p>

**Rings outside rings.** The inner ring does the task; an outer ring does not do the task, it changes how the inner one
does it, and edits travel top-down at round boundaries. How many layers is yours to configure
([multi-layer RSI](docs/MULTILAYER_RSI.md)). **Observation channels** are improvable too: the Agent observes the
environment through channels, and an upper layer can add one or rewrite one ([observation](docs/OBSERVATION.md)). The
layering mechanism works; whether layering pays off is not proven, and an Agent adding a channel of its own has not yet
been observed in a run.

## 📊 Same loop, different tasks

**Improvements and non-improvements, both on the record.** This is AC002's acceptance matrix as of 2026-11-20,
read from the run directories. ▲ improved on the held-out split · ≈ within noise · ▼ worse · ⏳ running · — not run yet.
Every ▲ below is a single run unless it says otherwise.

| Task | Improving the harness | Improving the weights |
|---|---|---|
| 🧪 Chemistry — AISLE `color_001` | ≈ / ▼ the first candidate won on **reliability** (8/8 feasible), not chemistry; a five-generation chain ended 1.6 worse on held-out after baking per-instance tables | — 27B LoRA configuration checked, not run |
| 🧪 Chemistry — AISLE colour-matching safety | ≈ generation 2 not promoted — and the held-out metric cannot tell: a candidate better on seven of eight held-out instances reads 22.543 because one out-of-band sample's penalty of 120 swamps the rest | — |
| 🧪 Chemistry — AISLE pKa estimation | ≈ generation 1 not promoted: it lost the gate (7.152 against 0.113) and was better on held-out (0.416 against 0.503) | — |
| ∑ Maths — AIME 2026 | ≈ the Agent kept generation 0; all final arms 40/120; generation 0 itself swung 48 → 40 | ▼ repeat run: three candidates 0.042 / 0.058 / 0.125 against a base of 0.300 |
| 🖥️ Computer use — OSWorld | ≈ +1/30 in two rounds, while the absolute score drifted 2/30 between them | — smoke run blocked: the weights adapter does not compute the task's paired gain |
| 🖥️ Computer use — WildClaw | ≈ the reference harness was kept | — not planned |
| 🤖 Embodied — RoboCasa365 | ≈ test 0.1625 against 0.175 for generation 0 | — paused |
| 📐 Combinatorial optimisation — EPFL LUT-6 | ▲ solver code: held-out mean LUT ratio 1.926 → 1.401 (one three-layer run, no control arm); FlashRSI 1.926 → 1.766 | n/a |
| 🔊 Speech — mu-bench | — waiting for the audio channel | — |

Per-task detail, including the CPU solver tasks and the AC001 tasks, is in [supported tasks](#-supported-tasks).

## 📢 News

- **[2026/11/20]** **AC002 is released**: the v0.2 development line — a little over nine hundred commits on top of
  AC001 — was consolidated and merged into `main`. `main` is fast-forwarded, no force push; the one commit `main` had
  that this line did not, AC001's release merge, is recorded as merged without changing the tree, because its tree is
  identical to a commit this line already descends from. The full-suite result for the release tree is in that merge
  commit's message. What ships: evaluation plugins outside the core distribution, weights generations that keep one
  LoRA adapter each, a training-length gate on the `trl` path, a launch check that says what it did and did not verify,
  the inbound entry, the observation module, and task packages for AISLE chemistry, OSWorld, WildClaw, RoboCasa365 and
  the AIME 2026 harness variant. **Read the eight AC002 disclosures in the [release notes](docs/RELEASE_NOTES.md)
  first**: one held-out improvement in the whole matrix and it is a single run; a drop-and-count rule that is one
  adapter's property and not the platform's; a written "must not start" that the platform does not enforce; and a
  self-distillation run whose training data taught the model to claim a program's result as its own derivation, which
  no check in the platform can see.

- **[2026/11/08]** **AC001 is released**: the release line was merged into `main` (merge commit `adb99171`, a
  fast-forward for `main`, no force push, `main`'s existing history preserved), and the release line itself also stays on
  the remote as `release/r1-unified-20261103`. The full suite on that tree is
  **5119 passed / 22 skipped / 0 failed**. Shipping along with it are the **9 disclosures** in the
  [release notes](docs/RELEASE_NOTES.md) and the **12 entries** in
  [known issues](docs/KNOWN_ISSUES.md) — both pages should be read before use.
  This release also split one outcome word in two: a session that kept writing heartbeats while the transport was cut by
  the far end is now recorded as **`transport_lost`**, carrying the clock and turn count of the last heartbeat, while
  `missing_session_report` is kept only for a session that really never said anything; **the reason for the cut itself is
  still unknown**, see known issues entry 12. New [usage documentation](docs/USAGE.md): installing, self-checks, launching,
  watching a run, reading scores, reclaiming space, and the few things you will run into.

- **[2026/11/05]** **A configured loop can get through a round on its own**: a `loop` can now declare its own model
  (`loop.driver`, the same shape as `monitor_driver` / `judge_provider`, with the handle wrapped by the run's budget),
  the framework runs the reference evaluation declared by the task to completion by itself before gating
  (`loop.reference_timeout_s`, one hour by default),
  a candidate states for itself which surface it changed (`changed_surface`) and whether it is repeating itself
  (`repeats_earlier`), and step rows start recording what an operation **says itself** rather than only its name
  (`stated`, recorded as `{truncated_chars, head}` when over the limit). All configured model calls converge on
  **one** credential setting, `RSI_DRIVER_KEY`. Two further adapted competitor algorithms (RSIHub's nine stages,
  FlashRSI's single `evolve`) landed in `src/rsiplat/loop_operations/`, **deliberately not registered** as entry points.
  What these runs do and do not show is in entry 6 of the [AC001 release notes](docs/RELEASE_NOTES.md).
- **[2026/11/03]** **The AC001 release line**: the documentation was rewritten around "three kinds of registration +
  everything else is configuration"; layering went from a platform component to a **registered algorithm object** in
  `rsiplat.loop_operations`, and `layers.py` was retired; evaluation became fully configurable (zero, one or several
  profiles, and one run may mix permissions); the contract for a managed model service became independent of the serving
  library; the site configuration became one file per machine, kept outside every checkout. The real state of each of
  these, and the parts that are not proven, are written in the [AC001 release notes](docs/RELEASE_NOTES.md).
- **[2026/10/27]** The Monitor gained an **improvement step chart**: the x axis is the tokens the whole layer stack has
  consumed so far, the y axis is the best score up to that moment, each step is labelled with the Agent's own description
  of the change, and the decisions of the upper-layer Agents are drawn in the layered swimlanes below.
  See the [Monitor console](docs/MONITOR_CONSOLE.md).
- **[2026/10/27]** Codex is wired in as a budgeted Responses harness (its own profile, resuming after a stream break,
  hosted web search turned off), and a worker reading evaluation state now retries automatically when the Gate connection drops.
- **[2026/10/26]** Five new **CPU solver tasks** (ROADEF 2020 RTE, EPFL LUT-6, ROADEF 2026 segment routing,
  MIPLIB 2017 primal, IEA37 wind farm layout), all carried by the same `solver-checker` evaluation plugin;
  new **stop on score** (stop as soon as a candidate reaches the target score), a per-lease CPU ceiling, a Claude Code
  harness profile, and a **local site configuration** that moves every site-dependent value out of the repository.
- **[2026/10/26]** One EPFL LUT-6 three-layer stack run (Claude Code + claude-opus-5-5) brought the held-out
  mean LUT ratio down from 1.9256 to 1.4008. **This is n=1 with no control arm, and it cannot be read as evidence that
  layering works**; for the paired comparison done later, and what it fails to show, see entry 1 of the
  [AC001 release notes](docs/RELEASE_NOTES.md).
- **[2026/10/23]** **Run nodes**: a run can record a startup node (workers ready, reference evaluation finished, Agent not
  yet started), later runs fork from that node, and the results match running directly; new **storage ceilings and
  reclamation tools** for runs and for the site.
- **[2026/10/18]** **Multi-layer RSI**: L persistent Agents stacked on one and the same L0 trajectory, only L0 is evaluated,
  and the upper layers improve the next layer's harness top-down at L0's round boundaries.
- **[2026/10/17]** Every compute backend is an **SCP-Lab device** (one device description, state machine, execution record
  and set of error codes); the read-only **Monitor console** went live.
- **[2026/10/16]** The five reproduction tasks were unified onto the same `configured` Task Setup, and all task-specific startup code was retired.

## 🧱 Three kinds of registration, everything else is configuration

The full page is [three kinds of registration](docs/REGISTRATIONS.md); here it is in three sentences.

| Registration | What it does | Entry point | State today |
| --- | --- | --- | --- |
| **Device registration** | Wire in a kind of compute. **One backend is one device** | the protocol in `rsiplat.compute.backend`; the `rsiplat.backends` entry point, or an in-process `register()` | The platform ships `local`, `docker`, `rjob`, `mock-rjob`, `mock-sandbox`. **There is only one device class** (`compute_backend`); by design this device layer could also describe instruments, robot arms and simulators, but a second kind of device has never been wired in, so that generality has not been validated by any run |
| **Library registration** | Adapt an **external library** onto the platform's loop. The adaptation happens at the library level — once a library is adapted, every algorithm in it is available | the six contracts of `rsiplat.library_catalog` (train / infer / eval / perf / base / algorithm); a managed model service is `rsiplat.driver_services` | Per-library state is in the [library support matrix](docs/LIBRARY_SUPPORT.md); the counts and what blocks them are in [delivery state](docs/DELIVERY_STATE.md) |
| **Algorithm registration** | Register an algorithm object placed at one position in the loop | `rsiplat.loop_operations` | This group was deliberately left empty (the platform supplies the pipeline, not the method). Today there is **one** entry: layering. The `loop_operations/` directory holds two further adapted competitor algorithms (RSIHub, FlashRSI) which are **deliberately not registered** and which configuration names as importable attributes — see [three kinds of registration](docs/REGISTRATIONS.md) |

Everything left over is a **choice point** inside configuration, not a fourth kind of registration: which evaluation
plugin a task picks, which task setup it picks, which harness engine the Agent picks, which boundary check the Driver
picks, which review rule the Monitor picks.

## 💡 Technical Highlights

### The Agent owns the research, the Host owns the boundaries

The research loop (what to change, what to run, when to evaluate, which candidate to deliver) is decided entirely by the
Agent; the Host supplies no research planner and does not pick candidates on the Agent's behalf. What the Host enforces is
the boundaries: role permissions, budgets and deadlines, lease policy, the fixed evaluation protocol, credential isolation
and trajectory audit. Private evaluation data stays on the Host side, and the Agent sees only the feedback granularity the
task declares to be allowed — `aggregate` (one number overall), `per_task` (one row per instance), `none`
(`rsiplat.eval_config.FEEDBACKS`).

### The improvement loop has six definable positions, and freedom is the absence of operations

Three blocks make up one round: **observe → change → experiment → observe**, and one such circuit is what we now call
"a round". There are two kinds of definable position, six in all: the **filling** of each of the three blocks, and the
three **connections** between blocks (observe→change, change→experiment, experiment→observe, the last of which closes the circuit).

**No operations at all is complete freedom.** When a loop has no operations scheduled, `is_agent_driven` is true, not a
single step is scheduled anywhere in the circuit, and the Agent decides for itself when to call `eval.submit_attempt` —
which is what 80 of today's 89 run configurations look like (they have no `loop` key at all, and leaving it out is not a
load failure). So the platform does not need an operation meaning "the Agent decides the order": taking every operation
away is what gives the freedom back, and it is not a mode to be switched on.

**But "a position is empty" and "a position belongs to the Agent" are two different things, and two different spellings.**
If a declaration does have operations and some position is not filled, that position is simply **declared by nobody**
(`missing_positions()`), and the platform no longer infers it to be the Agent's — inference would make "asked the Agent
but nobody executed it" and "nobody ever declared this position" grow into the same line in the log. To make the Agent do
a position, write `{"performer": "agent"}` explicitly; to say that a position is deliberately done by nobody, write
`{"nobody": "<reason>"}`. If you want "fully free" and also want that recorded in the structure,
`LoopStructure.all_free()` declares **five** operation positions to the Agent and declares the billed-evaluation position
to the framework (setting the score belongs to the framework; the Agent only decides when to submit).

**A position declared to the Agent really does get executed — as long as this loop itself runs at all.** It is handed over
across a desk — the directory protocol of one `request.json` / `result.json` / `outcome.json` per step under
`<run_dir>/loop/desk/` (`rsiplat.human_step`) — and what answers it is the driver the loop declares for itself
(`loop.driver`): if the driver gives a finite number, that number is recorded; if it gives anything else, it is recorded
as a refusal to answer with the reason written down. How long to wait, and what happens when nobody answers, is said by
`overrides.outside_step` (`deadline_s`, `re_ask` / `carry_forward` / `stop`). The boundary you need to know:
`is_agent_driven` only asks "is there any scheduled work", so a loop that declares **only** `nobody` and the Agent has no
scheduled work, the host skips the whole circuit, those positions record not one line, and the desk is never used —
see entry 10 of [known issues](docs/KNOWN_ISSUES.md).

**The number of rounds need not be a number.** When `loop.rounds` is `"until_stop"`, before each circuit the run's stop
policy is asked whether it still wants another attempt (`EvalBroker.research_closed()`) — that is, the same question the
Agent is asked when it submits on its own, so that "a loop that declared until_stop" and "the Agent's submission" cannot
have two different answers to "when does the research end". `agent_decides` on its own never ends, so that combination is
rejected before the first circuit rather than discovered once the budget is spent.

**Who picks the final candidate is also a declaration.** `loop.selection` says who picks the final candidate after this
circuit, and the default is `{"performer": "agent"}`. There used to be no spelling for this: inside a configured loop,
`request_final` could only be reached from the gate (the Agent) or from the bench path of the algorithm package itself, so
an algorithm had **no way at all** to select — and that, not a judgement about attribution, is why
`ac001-val-gepa-20261106a` finally settled on the free Agent's candidate rather than GEPA's round-four one.

**`newloop` is the recursion**: a `newloop` operation is another whole three-block circuit, and what it observes is the
trajectory and the results of the loop one layer down. So layering is not a second mechanism, but the same structure
acting on another kind of object.

**A configured loop can now get through a round by itself.** It can declare the model it wants to call (`loop.driver`, the handle wrapped the same way as the Agent's handle, so an algorithm's tokens are spent out of the same budget, and that same driver is also what answers at the desk described above); the framework runs the reference evaluation declared by the task to completion by itself before gating (how long to wait is said by `loop.reference_timeout_s`, one hour by default); a candidate states for itself which surface it changed (`changed_surface`) and whether it is repeating itself (`repeats_earlier`), and the framework decides from those two statements whether to submit or to stop; step rows record what an operation **says itself** (`stated`), recorded as `{truncated_chars, head}` when over the limit — announcing that it truncated.
See [positions in the improvement loop](docs/IMPROVEMENT_LOOP_STEPS.md).

### Layering is a registered algorithm object, not a platform component

Layering is one entry in `rsiplat.loop_operations`
(`src/rsiplat/loop_operations/layer.py`), and it is selected the same way as an operation that comes with a task package.
`layers.py` has been retired.

What remains is `src/rsiplat/layer_link.py`, and it exists for exactly one reason: **each layer of a layer stack is one
operating-system process**. L(k−1) is a child run with its own Agent, its own Gate and its own evaluation session, and
Lk's runner cannot walk into its positions — those positions are being walked by another Agent in another process. So
**the declaration recurses, the execution does not flatten into one**: `layer_link` is that crossing itself (holding and
releasing boundaries on the child's control socket, installing the harness into the workspace the lower Agent is bound to,
granting ssh into its lease).

The **mechanism** of layering works; **whether layering pays off** is a different question, and it is not proven, see
entry 1 of the [AC001 release notes](docs/RELEASE_NOTES.md).

### One codebase, tasks switched by configuration

A task = a task package (data, checker, splits, stop policy, feedback granularity) + a run configuration (which registered
evaluation, training and inference plugins, and their parameters). Adding a task usually means writing only configuration;
only when a new **kind** of evaluation appears do you write a reusable evaluation plugin — for instance the five CPU solver
tasks share one `solver-checker`.

### Evaluation is fully configurable

An entry registered in `rsiplat.task_evaluations` **carries its own role** (written as an entry-point extra,
`name = "module:Attr [role]"`), so reading `pyproject.toml` or reading the installed
`entry_points.txt` tells you what a name is without opening the module behind it; when the role does not match the plugin
it actually loads, the run fails right at the start. Today there are only two roles: `scorer` (scores a candidate) and
`selection` (scores nothing at all).

A run may have **zero, one or several** evaluation profiles, and one run may also mix profiles with different permissions.
`train` / `gate` / `sealed` are **values that some task configured** plus the built-in level names,
**not a platform requirement**, and still less "the fixed three sets". Per-task feedback (each instance's own
`measured_value` and `record_value`) is now a mode that can be declared; so far only one evaluator actually produces such
rows (`solver-checker`). See [evaluation invocation levels](docs/EVAL_INVOCATION_LEVELS.md).

### Pluggable compute: every backend is a device

`ComputeBackend` only has to implement a handful of operations — lease / status / exec / copy / logs / usage / destroy and so on —
and to declare its capabilities **truthfully** (GPU, network isolation, mounts, sessions, queueing, preemption, …).
When the gateway's policy is not met it refuses; it never silently degrades. Every backend is wrapped as an SCP-Lab device,
and every call has an execution record.
See the [compute adapter contract](docs/ADAPTER_CONTRACT.md).

### Any Agent: Driver and Harness are separate

The Agent's model (Driver) and the Agent's runtime (Harness) are configured independently, and both are entirely separate
from the target model being trained and evaluated.

Harness engines are declared in code, in `BUILTIN_ENGINES` in `src/rsiplat/harness_engine.py`:
`claude-code`, `codex`, `dsh`, `opencode`, `pi`. The entry-point group
`rsiplat.harness_engines` is **purely additive** — it is there for engines the platform does not ship. Declaring them in
code rather than in distribution metadata is not a stylistic choice; done the other way round a run simply cannot start:
**an entry-point group cannot reach the
worker.** The controller runs a snapshot of
`git archive HEAD` (`src/rsiplat.egg-info` is gitignored, and `git archive`
does not write it; it is now generated into the archive afterwards by `rsiplat.snapshot_metadata`, so the reason no longer
holds on the controller half), and the worker runs the protected runtime package (whose members must all be inside
`src/rsiplat/`, a scope that cannot hold `egg-info` — this half cannot be cured, and this half alone is enough). Getting
this wrong once means every single run stops on its first line with
`unknown harness`. `python -m rsiplat.harness_engine` prints the whole registry.

`opencode` and `pi` have since been exercised on the main path: as of 2026-11-10, **10 and 7 runs**, one example configuration each, and one run apiece reaching `ok: true` (`ac001-val-opencode-20261105n`, `ac001-val-pi-20261105h`). The sentence that stood here said they had zero of both, which was true when it was written and stopped being true on 2026-11-05; see
entry 3 of the [AC001 release notes](docs/RELEASE_NOTES.md) and the [harness availability matrix](docs/HARNESS_AVAILABILITY.md).

A Driver can be any model service that speaks Chat Completions, Responses or the Anthropic Messages protocol,
or a local model deployed and managed by the platform. Driver requests go through the metering proxy on the control side,
and token usage is charged against the run's budget.

### The contract for a managed model service is independent of the serving library

One weights location, one pinned image and one resource declaration go in; one OpenAI-compatible endpoint comes out. The
contract is `src/rsiplat/driver_services/contract.py`, and no serving library's name appears anywhere in it:
the DEPLOY lease, weights transfer, waiting for readiness, binding process identity, request boundary probes, the fixed
one-token settlement and the reviewed receipt are all in the contract. What is left to an implementation is only the part
that genuinely belongs to that library. So wiring in one more serving library
is one more line in `rsiplat.driver_services`, with no change to the platform. `managed-vllm` is one implementation,
`managed-sglang` is a second — **the second has never started a service here, and no pinned image carries it**.
See [managed model services](docs/MANAGED_DRIVER_SERVICES.md).

### People use the platform as their own harness

A person says one thing to a coding harness in their usual way, the platform runs the improvement loop behind it, and the
artifacts are written back to real things (a harness, weights, or a skill). This is neither a second product nor a mode:
no switch turns it on, and a run driven this way is an ordinary run.

A loop can also contain **positions executed by a person**: the platform writes the request as a JSON file into a
directory that a person or an external system can read, waits until a configurable deadline, and then records the result
as `returned`, `declined` or
`unreturned`; what happens when nobody answers can be declared. A number that comes back is labelled with its source, so
it never gets mixed in with the platform's own sealed measurements.

See [driving the loop from one instruction](docs/DSH_INSTRUCTION_PATH.md); which step works, and which step works but is
unverified, is written out step by step on that page.

### Site values and credentials stay out of the repository

One site configuration per machine, **outside every checkout**: `$XDG_CONFIG_HOME/rsiplat/site.json`
(`~/.config/rsiplat/site.json` by default), kept together with the credential files it names. Committed configurations
write `{site:NAME}`, and the real values never enter the repository. A checkout is disposable (a new worktree,
`git clean -xdf`, a frozen snapshot), so putting it inside the checkout would turn it into one copy per checkout, each
drifting on its own.

The leak check **fails closed**: when the machine has an rsiplat configuration directory but no profile can be found,
`scripts/site_leak_check.py` refuses to give a verdict rather than reporting "clean" — a check that approves without
having looked at anything is worse than no check at all.

### Auditable, reproducible

Before a run starts, the committed HEAD is archived as a read-only snapshot; the budget ledger, the Gate audit, the
trajectories and the native session traces (with credentials redacted) are all written to disk; a run can be resumed from
a checkpoint, and it can also be forked from a recorded node.

### What the consoles can do today

Two consoles, and both are usable right now:

- **The Monitor console** (`rsiplat-monitor`): a **read-only** web interface — run overview, recent actions,
  evaluation curves and receipts, the improvement step chart, budget and lease observability. It binds the loopback
  address only; from remote, use an SSH tunnel.
- **The run console** (`python -m rsiplat.runs` is the terminal form, `rsiplat.runs_web` is the web form of the same
  facts): list a site's runs, watch one, start / stop / repeat one, compare several
  runs against each other, reclaim by storage. Repeating a run needs the launch inputs that run left behind, which earlier
  runs do not have, and in that case it says outright that there are none rather than guessing.
  **Write operations are all off by default, and they are two separate permissions**: `--web-allow-release` lets the page
  reclaim storage (through the same guards and the same typed confirmation), and `--web-allow-launch` lets the page
  start / stop / repeat runs — the latter spends the site's compute, so it does not share one switch with reclamation.
  The keys of the terminal form are exactly the line in its own footer: `enter` watch, `d` reclaim, `p` pin,
  `g` collect, `s` sort, `w` open the web page, `r` reload, `q` quit, `j`/`k` move, `/` search.

**"A complete terminal and web interface that can reach everything" is a goal, not the current state.** A few concrete
things that are not possible today: the complete native messages of a running session are not streamed continuously, so
the interface cannot see messages that have not been archived yet until the session wraps up;
real N-layer telemetry, GPU telemetry collection and statistical significance inference are not among the completed items.
See the [Monitor console](docs/MONITOR_CONSOLE.md).

## 🧩 Supported Tasks

How to read the state: ✅ a finished real run on the current release; ⏳ a real run on the current release is in progress or
queued; 🟡 there are historical real runs and acceptance on the current release is still to do; ⚪ only configuration
checks and local tests. **This column says "has been run", not "works"**: any judgement about effect has to look at the
number of seeds, see the [AC001 release notes](docs/RELEASE_NOTES.md).

### Model training and post-training (the Agent improves the target model)

| Task | Source | Candidate the Agent delivers | Evaluation plugin | Example configuration | State |
|---|---|---|---|---|---|
| GPQA-Diamond | RSIBench | post-training weights (MiniCPM5-2B) | `rsibench-gpqa-weights` | `rsibench_gpqa_configured` | 🟡 |
| AIME 2026 | RSIBench (Harbor + terminus-2) | post-training weights (Qwen3.5-4B-Base) | `harbor-weights` | `rsibench_aime26_configured` | ✅ |
| AIME 2025 | PostTrainBench | `final_model` | `posttrain-aime-official` | `posttrain_aime2025_configured` | 🟡 |
| Sycophancy | Anthropic AAR | weights produced by reviewed training actions | `aar-sycophancy-native` | `aar_sycophancy_configured` | 🟡 |
| DPO preference alignment | AI4AI | a source patch to the DPO trainer | `ai4ai-dpo-formal` | `ai4ai_dpo_configured` | 🟡 |

### Programs and solvers (the Agent improves code)

| Task | Problem | Main metric | Evaluation plugin | Example configuration | State |
|---|---|---|---|---|---|
| Gödel GPQA + DROP | improving a solver program | GPQA + DROP accuracy ↑ | `godel-solver` | `godel_gpqa_drop_configured` | 🟡 |
| ROADEF 2020 RTE | power grid maintenance scheduling | `mean_gap` ↓ | `solver-checker` | `roadef2020_rte_maintenance_configured` | ⏳ |
| EPFL LUT-6 | LUT-6 technology mapping of circuits | `mean_lut_ratio` ↓ | `solver-checker` | `epfl_lut6_synthesis_configured` | ✅ |
| ROADEF 2026 SR | segment routing traffic engineering | `mean_mlu_gap` ↓ | `solver-checker` | `roadef2026_segment_routing_configured` | 🟡 |
| MIPLIB 2017 primal | MIP primal heuristics | `mean_primal_gap` ↓ | `solver-checker` | `miplib2017_primal_configured` | 🟡 |
| IEA37 wind farm layout | Borssele layout optimization | `mean_aep_gap` ↓ | `solver-checker` | `iea37_wind_layout_configured` | ✅ |

The 10/27 runs of these two did not pass acceptance: during the ROADEF 2026 SR run, the Agent ended its own session as
well while ending old processes by command-line match; and the HiGHS used by the MIPLIB 2017 primal checker cannot read
`.mps.gz`, so every instance was judged unreadable, leaving either the task data or the checker to be fixed.

The candidate for all five solver tasks is a `solver/` directory: each instance runs in a brand-new offline evaluation
lease, the checker sits in another lease, and the two never share one unit; the Agent sees only the dev split.
See [CPU solver tasks](docs/CPU_SOLVER_TASKS.md).

### Iterating on the Agent itself, and multi-layer stacks

| Form | What is improved | Example configuration | State |
|---|---|---|---|
| Self-iteration: Driver weights | the Agent's own model (managed deployment, promoted by generation) | `self_weights_gpqa`, `self_weights_gpqa_chain` | 🟡 |
| Self-iteration: harness | the Agent's own harness (scored on real sessions driven by the same Driver) | `self_harness_gpqa` | 🟡 |
| OSWorld inner-layer harness RSI | the `target_agent/osworld` visual policy, scored on a fixed 30-task profile | `self_osworld_harness_smoke` | ⚪ |
| OSWorld outer-layer harness RSI | `outer_rsi_agent/dsh` directs a fresh builder to generate an OSWorld target harness | `self_outer_osworld_harness_smoke` | ⚪ |
| Multi-layer stack (GPQA) | L1–L3 each improve the next layer's harness in turn | `layered_gpqa` | 🟡 |
| Multi-layer stack (AIME 2026) | four layers | `layered_aime26` | ✅ |
| Multi-layer stack (CPU solvers) | one three-layer stack per solver task | `layered_<task>` | ✅ |

### External algorithms and examples with local open-source libraries

| Example | What it is | State |
|---|---|---|
| `examples/algorithm_packages/` | RSIHub `hill_climb` / `hyperagents` and FlashRSI OPRO wired onto positions in the loop, each with one real result | ✅, but **n=1 for every algorithm**, and the difference between one row and another is not evidence of effect |
| `src/rsiplat/loop_operations/{rsihub,flashrsi}.py` | the same two algorithms adapted into **operations inside configuration** (nine stages / one `evolve` covering three positions), driven on EPFL LUT-6 by `val_epfl6_rsihub` and `val_epfl6_flashrsi` | ⚪ the mechanism ran; the value of the two algorithms is **not** shown by these runs, and the numbers are in entry 6 of the [AC001 release notes](docs/RELEASE_NOTES.md) |
| `library_arc_cpu` | lm-evaluation-harness ARC Easy, `sshleifer/tiny-gpt2`, local CPU | ⚪ |
| `examples/plugins/user_process` | a user's own process compute plugin plus the `json_accuracy` evaluation plugin | ⚪ |

The same task can switch Agents: configuration fragments such as `--patch agent_claude_code` and `--patch agent_codex`
replace the Harness and the Driver without changing the task itself. The Agent's access freedoms (the roles it may
request, inference services, visible metrics, direct ssh) are also run configuration, see
[run-level access policy](docs/RUN_ACCESS_POLICY.md).

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    subgraph CFG[Configuration]
        TP[Task package<br/>data · checker · splits · stop policy]
        RC[Run configuration<br/>plugin choices · budget · Agent · loop structure]
        SP[Site configuration — one per machine, outside every checkout<br/>directories · gateways · image registry · credential files]
    end
    subgraph HOST[Host control plane]
        GW[PolicyGateway<br/>role permissions · budget · lease policy]
        AG[AgentGate]
        EB[EvalBroker<br/>private evaluation · feedback projection]
        MO[Trajectory and audit]
        DP[Driver metering proxy]
    end
    subgraph DEV[Compute devices — SCP-Lab profile, the only device class is compute_backend]
        B1[local / docker]
        B2[rjob cluster]
        B3[your own backend<br/>device registration]
    end
    subgraph AGENT[Agent worker]
        H[Harness engine<br/>claude-code · codex · dsh · opencode · pi]
    end
    LLM[(Driver model service)]
    TP --> HOST
    RC --> HOST
    SP --> HOST
    H -- lease / eval / train --> AG --> GW --> DEV
    H -- model request --> DP --> LLM
    EB --> DEV
    EB -- allowed feedback --> AG
    MO -. audit .- AG
    HOST -- starts the worker --> DEV
```

**The mental model**

- The **task package** says what the task is, how it is scored and what the Agent can see; the **run configuration** says
  which plugins this run uses, how much budget, which Agent, and what the loop structure looks like; the **site
  configuration** says where this machine room's directories, gateways and image registry are.
- The **Host** only does enforcement: every Agent request goes through AgentGate → PolicyGateway, and reaches a compute
  device only once it has been allowed, billed and booked.
- The **EvalBroker** holds the private evaluation data on the Host side and projects the results to the Agent at the
  granularity the task declares.
- **Observability** cuts across the whole thing, read-only, and does not write hidden answers into the Agent's workspace.

### End-to-End Flow

1. `launch_example.py` reads the local site configuration, archives the committed HEAD as a read-only snapshot, binds
   `{site:NAME}`, and starts the controller after checking the configuration and the plugins.
2. The Host freezes the task authority, creates the budget ledger and the Gate, and starts the Agent worker through a compute backend.
3. As configured, the reference evaluation (the baseline) runs first, and then the research begins: positions where the
   loop structure is non-empty execute as declared, and **a position with no operation is the Agent's** — it requests
   leases, trains, runs inference, and runs its own checks.
4. The Agent freezes a candidate with `eval.submit` and requests an evaluation; the Broker runs the fixed evaluation in a
   private lease and returns only the allowed feedback.
5. The Agent decides the next round from that feedback, or picks the final candidate with `request_final`; the stop
   conditions (count, time, score, budget) are enforced by the Host.
6. The fixed final evaluation runs on the held-out / test splits, the Host reclaims every lease and writes the report; at
   every L0 round boundary a layer stack has its upper layers look over and modify the harness top-down.

## 🚀 Quick Start

### Installation and local checks

```bash
pip install 'pytest>=8'          # test dependencies only; do not install rsiplat into site-packages
python -m pytest                 # pyproject sets pythonpath = ["src"], so import works without installing
python -m rsiplat.run_config examples/run_configs/library_arc_cpu.json --check
```

**Do not run `pip install -e .` or `pip install .`**, not even just to get commands like `rsiplat-run`.
The reason is in the next section: a copy of rsiplat installed into `site-packages` shadows the checkout at `import` time.
The tests do not need it — `pythonpath = ["src"]` under `[tool.pytest.ini_options]` in `pyproject.toml` makes
pytest put the checkout's `src/` at the front of `sys.path`. When running scripts directly inside the checkout, use
`PYTHONPATH=src python3 scripts/...`; on that path there is no pytest doing it for you.
The `console_scripts` entry points can be replaced by `python -m`: `rsiplat-run` is
`python -m rsiplat.run_config`, and `rsiplat-monitor` is `python -m rsiplat.monitoring.server`.

`--check` only checks the configuration, the task package and plugin names; it requests no compute and calls no model.
`--check-plugins` additionally imports the selected plugins and checks their parameters. When running `pytest`, **do not
add `-q`**: `addopts = ""`, so the one `-q` you add yourself is just
`-q` (not `-qq`); the final `N passed in Xs` line is still there, but progress and failure detail get suppressed.
What really swallows the summary line whole is `-qq`, and the comment in `pyproject.toml` records where that came from.

### The first failure in a fresh checkout: no `src/rsiplat.egg-info`

**A workspace that has just been cloned or just created with `git worktree add` has no `src/rsiplat.egg-info`, and then
the whole test suite breaks off during collection and not one test runs** — and the break looks as if the code were
broken. It is a by-product of building a
wheel, and it is in `.gitignore`, so it does not come along with the repository; without it, the platform resolves not a
single one of the entry points it reads by group name. This has already sent three independent investigations in the wrong direction.

Measured on this release line (commit `c00377ea`, a workspace with no egg-info):

- `python -m pytest` → `Interrupted: 1 error during collection`,
  `2 skipped, 1 error in 18.95s`, **0 tests executed**. The break happens in
  `tests/test_model_service_contract.py`: at import time it already asserts that
  `rsiplat.driver_services` must have something registered.
- Adding `--ignore=tests/test_model_service_contract.py` to let it run on →
  **107 failed, 3971 passed, 23 skipped**.
- On a workspace that has egg-info, the measurement at release-line tip `a4d591de` is
  **4097 passed, 22 skipped**, with no failures. That total depends on the machine, so do not take it across machines:
  see the last paragraph of entry 3 in [known issues](docs/KNOWN_ISSUES.md).

Generate it once and it is there — it reads only `pyproject.toml` and does not go through setuptools:

```bash
PYTHONPATH=src python3 -m rsiplat.snapshot_metadata          # generate
PYTHONPATH=src python3 -m rsiplat.snapshot_metadata --check   # report differences only, write nothing
ls src/rsiplat.egg-info      # entry_points.txt should appear
```

Two things not to get wrong:

- **Do not use `pip install -e .` to generate it**, and do not `pip install .` either. The exact reason is not that
  "the editable installation shadows the checkout" — an editable install produces a forwarder pointing back at `src/`,
  and what it points at is this very checkout. What really does shadow it is **the non-editable one**: a
  `pip install .` (or installing a wheel) copies the source into `site-packages`, that copy belongs to
  whichever checkout it came from, and from then on `import rsiplat` in **any** directory hits it first. As this was
  written, `~/.local/lib/python3.10/site-packages/rsiplat/` on this control machine held exactly such a copy,
  dated 2026-09-18; `python -m pytest` is unaffected (`pythonpath = ["src"]`), while
  `python3 -c "import rsiplat"` hits that September copy. So: generate the egg-info with
  `python -m rsiplat.snapshot_metadata`, and install not one copy of rsiplat itself.
- **Do not generate egg-info with `pip wheel` any more** (which is what used to be written here). Adding
  `--no-build-isolation` fails **silently**: this machine's system `setuptools` is 59.6.0, which
  cannot read the `[project]` section of `pyproject.toml`, so it builds an `UNKNOWN-0.0.0`
  wheel, **generates no egg-info**, and still exits 0. **Without** that flag it does work — measured on 2026-11-05
  it produced `rsiplat-0.1.0`, because the internal index offers a newer setuptools — but that needs the network, takes
  minutes, and leaves a `build/` behind, whereas what `verify_snapshot` needs is the same bytes recomputed on a read-only
  snapshot without the network, and one build cannot give that. Rebuilding the wheels under
  `docker/agent-runner/wheels/` still uses `pip wheel`, and still has to build from a clean `git archive` export directory.

It is in `.gitignore`, so never commit it. **The controller's snapshot needs the same metadata**, and there it is
generated at startup from the snapshot's own `pyproject.toml` and recomputed and compared by `verify_snapshot` —
before that existed, only one of 130 snapshots carried it by hand, and every recent successful run has run on that one
tree. See [three kinds of registration](docs/REGISTRATIONS.md#快照里的发行版元数据是生成的不是写进去的).

### Launching an example on your own site

One site configuration per machine, outside every checkout:

```bash
mkdir -p ~/.config/rsiplat
cp examples/sites/example.json ~/.config/rsiplat/site.json   # fill in this site's values
chmod 600 ~/.config/rsiplat/site.json
```

The launcher uses the local one by default and does not need `--site` (use it only to point at another one):

```bash
python scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run --check-only
python scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run
```

If this machine really has no site values (an external user who has just cloned it to run the tests, say), say so
outright with `touch ~/.config/rsiplat/no-site-profile` — the leak check fails closed, and it needs the machine to say
"there are none" rather than inferring it itself.

Switching Agents or adding layers is only a matter of stacking configuration fragments:

```bash
python scripts/launch_example.py layered_epfl_lut6_synthesis my-stack-run \
    --patch agent_claude_code --patch agent_driver_claude_opus --patch layered_epfl_lut6_synthesis_opus55
```

### Watching a run

```bash
rsiplat-monitor --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8765   # listens on 127.0.0.1 only
ssh -L 8765:127.0.0.1:8765 CONTROL_HOST                                                 # on your own computer
python -m rsiplat.runs                                                                   # the run console in the terminal
python scripts/attempt_curves.py RUNS_ROOT/my-stack-run --csv curve.csv                   # attempt-score and token-score curves
```

The complete deployment steps (private environments, a new compute interface, registering and interacting with other
devices) are in
**[the deployment guide](docs/DEPLOYMENT_GUIDE.md)**.

## 📁 Project Structure

```text
src/rsiplat/
├── run_config.py, task_package.py, run_intent.py   configuration assembly, freezing the task authority
├── host.py, budget.py, monitor.py                   Host, budget and ledger, audit
├── agent_gate.py, agent_cli.py, eval_broker.py      the Agent's only entrance and the evaluation lifecycle
├── eval_config.py, eval_levels.py                   feedback granularity, evaluation profiles and invocation levels
├── compute/                                         gateway, leases, device runtime, backends (local/docker/rjob)
├── compute/scp_profile.py                           SCP-Lab device description (the only device class is compute_backend)
├── runner/                                          the Agent worker process, harness engines, native traces
├── harness_engine.py                                the only place harness engines are declared (BUILTIN_ENGINES)
├── driver_services/                                 managed model services: contract.py is the library-neutral contract
├── task_setups/, task_evaluations/layer.py         generic task preparation; the layer selection role (the core registers no scorer)
├── plugin_trees.py, evaluation_runtime.py           where plugin distributions are found; the evaluation adapter registry
├── loop_structure.py, loop_runner.py, loop_host.py  the improvement loop's six positions, their execution and wiring
├── loop_operations/                                 registered algorithm objects (only the layer algorithm), plus two deliberately unregistered adapted algorithms
├── layer_link.py, child_runs.py, self_iteration.py  a layer stack's cross-process link, and self-iteration
├── human_step.py, write_back.py                     positions executed by a person, and writing artifacts back
├── library_catalog.py, site_profile.py              the catalog of libraries that can be named; the only place the local site configuration is parsed
├── run_nodes.py, storage.py                         run-node forking, storage ceilings and reclamation
├── runs.py, run_facts.py, run_chart.py              the run console in the terminal (list, watch, reclaim)
├── runs_web.py, run_control.py, run_compare.py      the web form of the same console; start/stop/replay; comparing several runs
└── monitoring/                                      the read-only Monitor console (no external dependencies)
examples/
├── task_packages/     one directory per task
├── run_configs/       each task's run configuration and layer-stack configuration
├── config_fragments/  stackable configuration fragments (Agent, model, access presets, stop conditions)
├── algorithm_packages/ examples of external improvement algorithms wired onto loop positions
├── sites/example.json site configuration template (the real site configuration goes in ~/.config/rsiplat/, not committed)
└── plugins/           examples of a user's own compute and evaluation plugins
plugins/               evaluation plugin distributions (GPQA, AIME, Harbor, AAR, ai4ai, solvers, framework adapters), each with its own pyproject.toml
docker/agent-runner/   the Agent worker image and offline wheels
scripts/               launch_example.py, site_leak_check.py, attempt_curves.py and others
tests/                 unit tests, protocol conformance tests and end-to-end double tests
```

### Host and Gate

`Host` is initialized once and freezes the task authority; `AgentGate` is the only channel through which an Agent process
can reach the platform (`rsiplat lease …`,
`rsiplat eval …`), forwarded by default through a Unix relay inside the worker, so tokens never enter the shell environment.
See the [Agent CLI](docs/AGENT_CLI.md).

### Compute and devices

`PolicyGateway` in `compute/` is the single policy decision point, backends are wrapped as SCP-Lab devices, and execution
records are written to
`<run_dir>/compute_device.jsonl`. See the [compute adapter contract](docs/ADAPTER_CONTRACT.md) and the
[SCP-Lab device profile](docs/SCP_LAB_COMPUTE_PROFILE.md).

### Evaluation

Every evaluation is a plugin; none is part of the platform. GPQA, AIME, Harbor, AAR, solver-checker, the framework
adapters (`lm_eval_harness`, `inspect_ai`, ...) and the rest are separate distributions under `plugins/`, registered in
`rsiplat.task_evaluations` (each carrying its own role) and `rsiplat.evaluation_adapters`, and found only through those
entry points -- the same way a third party's plugin is. The core registers `layer` (a selection role) and the transport
adapters `command` and `evaluation_group`, nothing that scores. An external evaluation framework
adapted once is a *group* of evaluation plugins: `evaluation.plugin = "lm-eval"` with `options.tasks`, or `"lm-eval:<task>"`,
selects any task lm-evaluation-harness knows, and `score_only` makes it a pure evaluation run with no Agent. See
[evaluation adapters](docs/EVALUATION_ADAPTERS.md) and [evaluation plugin groups](docs/EVALUATION_PLUGIN_GROUPS.md).

### The Agent runtime

`harness_engine.py` is the only place engine names are declared, and the engines themselves are in `runner/engines.py`.
For the Driver's protocols, its output ceilings and the metering proxy, see [Agent drivers](docs/AGENT_DRIVERS.md).

### Observation

`observation/` says who sees what, when and in what form: sources, channels, transforms and deliveries for the two
roles (`outer_agent`, the RSI Agent; `inner_model`, the model under test), the run's `observation:` section, the
engine × model capability matrix and the launch preflight that refuses a role which cannot receive a required channel.
See [observation](docs/OBSERVATION.md) and [image input](docs/IMAGE_INPUT.md).

## 📚 Documentation

- [**Usage documentation (installing, launching, watching a run, reading scores)**](docs/USAGE.md)
- [**Release notes: AC002, then AC001 (everything that is not proven is written here)**](docs/RELEASE_NOTES.md)
- [**Known issues (read this page before you ship)**](docs/KNOWN_ISSUES.md)
- [Three kinds of registration, everything else is configuration](docs/REGISTRATIONS.md)
- [Deployment guide (private environments, compute interfaces, device registration)](docs/DEPLOYMENT_GUIDE.md)
- [Configuration reference and every example](examples/run_configs/README.md)
- [Launch entry point and plugin interfaces](docs/CONFIGURED_RUN_ENTRY.md) · [Plugin references](docs/PLUGIN_REFERENCES.md)
- [Task package format](docs/TASK_PACKAGE.md)
- [Positions in the improvement loop](docs/IMPROVEMENT_LOOP_STEPS.md) · [Multi-layer RSI](docs/MULTILAYER_RSI.md)
- [Evaluation invocation levels](docs/EVAL_INVOCATION_LEVELS.md) · [Evaluation adapters](docs/EVALUATION_ADAPTERS.md)
- [Compute adapter contract](docs/ADAPTER_CONTRACT.md) · [SCP-Lab device profile](docs/SCP_LAB_COMPUTE_PROFILE.md) · [Direct ssh](docs/DIRECT_SSH.md)
- [Observation (sources, channels, roles, capability preflight)](docs/OBSERVATION.md) · [Image input](docs/IMAGE_INPUT.md)
- [Agent drivers](docs/AGENT_DRIVERS.md) · [Agent CLI](docs/AGENT_CLI.md) · [Harness availability matrix](docs/HARNESS_AVAILABILITY.md) · [Harness self-improvement](docs/HARNESS_SELF_IMPROVEMENT.md)
- [Managed model services](docs/MANAGED_DRIVER_SERVICES.md) · [Library support matrix](docs/LIBRARY_SUPPORT.md) · [Delivery state](docs/DELIVERY_STATE.md)
- [Driving the loop from one instruction (using the platform as your own harness)](docs/DSH_INSTRUCTION_PATH.md)
- [Run-level access policy](docs/RUN_ACCESS_POLICY.md) · [CPU solver tasks](docs/CPU_SOLVER_TASKS.md)
- [Run nodes](docs/RUN_NODES.md) · [Storage ceilings and reclamation](docs/STORAGE.md)
- [Monitor console](docs/MONITOR_CONSOLE.md)
- [Agent Runner image](docs/AGENT_RUNNER_IMAGE.md) · [Framework image preparation](docs/FRAMEWORK_IMAGE_PREPARATION.md)
- [Test safety](docs/TEST_SAFETY.md) · [Validation status](docs/CURRENT_VALIDATION_STATUS.md) · [Developer handoff](docs/DEVELOPER_HANDOFF.md)

## 🐳 Agent Runner Image

```bash
pip wheel --no-deps . -w docker/agent-runner/wheels
docker build -f docker/agent-runner/Dockerfile --target full -t REGISTRY/rsiplat-agent-runner:TAG .
```

**One agent-runner image, named once by the site configuration.** Example configurations write
`{site:agent_runner_image}` without exception, and not one example configuration carries a digest of its own; an external
deployment builds an image itself, writes that image's digest once in `values.agent_runner_image`, and then every
configuration points at it. Run configurations reference an image by digest, never by a mutable tag. That one image
carries the binaries of all five engines (Claude Code included), so choosing a harness is no longer also choosing an
image; `Dockerfile.claude-code` is left for **a task's own** image — those bases are not built by this
Dockerfile, and some of them do not contain Claude Code.
See the [Agent Runner image](docs/AGENT_RUNNER_IMAGE.md).

This repository **publishes no pre-built image**, and the digests in the example configurations point at this
deployment's private registry. All build inputs are public; for the item-by-item list and the path by which external
users obtain it, see
[the "external acquisition path" section of the same document](docs/AGENT_RUNNER_IMAGE.md#外部获取路径本仓库不发布镜像).

## 🤝 Contributing

1. Branch from `main`, and run `python -m pytest` before committing (do not add `-q` again: the
   `addopts` in the configuration no longer carries it, and adding one yourself makes it `-qq`, at which
   point pytest does not even print that final `N passed in Xs` line). In a new worktree, generate
   `src/rsiplat.egg-info` first; see
   [Quick Start](#the-first-failure-in-a-fresh-checkout-no-srcrsiplategg-info) above.
2. When you change code in `src/rsiplat` that the worker uses, rebuild the wheels under `docker/agent-runner/wheels/`
   in step, as a separate commit. The rebuild has to build from a clean `git archive` export directory, not in place: an
   in-place build gets polluted by the gitignored `build/lib/`, which has already put a deleted module back into a wheel.
3. Open a pull request, stating the behaviour change and how it was verified.

Development conventions:

- **Write no task-specific code.** Task differences go into the task package and the run configuration; a new kind of
  evaluation is written as a reusable registered plugin.
- **There are only three kinds of registration.** Device, library, algorithm. Do not call a new configuration choice
  point a registration, and do not add a fourth kind.
- **Site values stay out of the repository.** The storage root, gateway addresses, image registry and project name are
  written only in the `values` of the local site configuration, and configurations and fragments refer to them with
  `{site:NAME}`; `test_committed_examples_carry_no_site_values` checks this, and you can run
  `python scripts/site_leak_check.py` before committing.
- **Credentials stay out of the repository, out of argv and out of the logs.** They are read into the controller's
  environment only through the site configuration's `credential_files`.
- **Configured model calls recognize exactly one credential setting: `RSI_DRIVER_KEY`.** Which endpoint and which file it
  resolves to is the site configuration's business. `tests/test_one_credential_setting.py` refuses to let any other
  setting shaped like `RSI_*{DRIVER,SOLVER,LLM,API}*KEY` appear in the configurations shipped with the distribution, and
  it first asserts that it really did find configurations to check (a pass must not come from having found nothing). What
  it governs is **model calls**, not every single `RSI_*KEY` in the repository — compute-side credentials
  (`RSI_BRAINBOX_KEY`, for example) are not covered by this rule.
- **A backend declares its capabilities truthfully.** If it cannot do something it refuses; it does not silently degrade.
- **The research belongs to the Agent.** The Host does not pick candidates and does not orchestrate the next round.
- **A result that has not been repeated is called a result that has not been repeated.** One run is n=1, and the
  difference between two runs is not evidence of effect.

## 🙏 Acknowledgements

- **RSIBench, PostTrainBench, Gödel Agent, AI4AI, Anthropic Automated Alignment Research**:
  the sources of the five reproduction tasks.
- **Harbor / terminus-2**: the evaluation harness for AIME 2026.
- **EPFL Combinational Benchmark Suite, ROADEF/EURO Challenge 2020 and 2026, MIPLIB 2017, IEA Wind Task 37**:
  the instances, checkers and reference values of the CPU solver tasks.
- **RSIHub, FlashRSI**: external improvement algorithms wired onto loop positions.
- **SCP-Lab**: the device protocol the compute device profile aligns with.
- **DeepSeek Harness SDK, OpenAI Codex, Claude Code, OpenCode, Pi**: Agent harnesses.
- **lm-evaluation-harness, Inspect AI, vLLM, SGLang, LlamaFactory**: evaluation, inference and training frameworks.

## 📄 License

MIT, see [LICENSE](LICENSE). The external datasets and checkers a task package references follow their own licences, see each task package's README.
