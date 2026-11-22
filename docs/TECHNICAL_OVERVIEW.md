# Technical overview

How the platform is put together: what each part owns, the architecture, the end-to-end flow of a run, and
where things live in the source tree. The [README](../README.md) is the short version; this page is the long one.
It was part of the README until 2026-11-21 and is kept as it was written.

## Names

**Names**: the product is called **Multivac-RSI**, and development releases are numbered **AC001, AC002, …**.
The Python package is still called `multivac_rsi` — `import multivac_rsi`, the distribution name, the `src/multivac_rsi/` directory and
the prefix of the ten entry-point groups all stay as they are. Renaming the package is a separate pass (3568 occurrences
carrying an import), scheduled after the validation runs, and not done in this release. The version a wheel reports is
`version` in `pyproject.toml` (PEP 440, currently `0.1.0`); `AC002` is a release name, not a PEP 440 version,
and it is declared as `RELEASE_NAME` in `src/multivac_rsi/__init__.py`.

## One loop, in full


**Observe, change, experiment — and back to observe.** Whatever makes an AI improve itself here, it is always this same
loop. What you write down, it follows; what you leave open, the Agent decides.

The main Agent decides for itself what to change, what compute to request, when to evaluate, what to do next round and
which candidate to deliver as final; the Host only supplies resource execution, fixed evaluation, permissions, budget,
audit and observability.

### I · Abstraction — the loop stays, only a configuration changes

<p align="center"><img src="assets/readme/config.svg" width="100%" alt="A run configuration with five rows — task, model, evaluation, what is improved, compute — and four committed configurations as columns."></p>

Not one place in the loop is written for a particular task. **One piece of research is one configuration**: the task, the
model, how it is scored and what is held out, what is being improved (a harness, weights, or a strategy), and which
compute stands behind it. Swap the configuration and the same loop does another piece of research. The four columns
above are committed files in `examples/run_configs/`.

Facing this platform, a user has **only three things that are called registration** — a device, a library, an
algorithm (see [three kinds of registration](REGISTRATIONS.md)). Every
other single thing is configuration.

### II · Access — one gate to the real world

<p align="center"><img src="assets/readme/gate.svg" width="100%" alt="The Agent's requests pass the Agent Gate (permission, budget, ledger) before reaching compute, environments, physical devices or your own device; an out-of-policy request is refused."></p>

The Agent never touches a device directly. Every request passes the **Agent Gate** first: it checks the permission, charges
the budget, writes the ledger, and only then lets the request through. Whatever stands behind the gate, the Agent's side
does not change. Solid boxes have run on the platform; dashed boxes use the same interface but **have not been wired** —
today every device is a compute backend, and desktop VMs and robot simulators are reached as leases on one
(see [pluggable compute](#pluggable-compute-every-backend-is-a-device)).

### III · Algorithms — split one round into atomic operations

<p align="center"><img src="assets/readme/loop.svg" width="100%" alt="Six positions on the ring — observe, hand-off, change, hand-off, experiment, hand-off — each filled by operations. Rows show a free Agent, GEPA, RSIHub, FlashRSI and your own algorithm."></p>

The ring has six positions: three blocks and the three hand-offs between them. Each position holds a sequence of atomic
operations, run in order. Any position can hold an operation you define; a position left open is filled by the Agent;
**leave every position open and you have a free research Agent** — which is what most committed configurations are.
Because a round comes apart like this, whole algorithms and algorithm libraries fit in: GEPA's Pareto selection and
reflective mutation, RSIHub's nine stages over four positions, FlashRSI's single `evolve` covering three. What these
adaptations have and have not shown is in
[the improvement loop has six definable positions](#the-improvement-loop-has-six-definable-positions-and-freedom-is-the-absence-of-operations)
and entry 6 of the [AC001 release notes](RELEASE_NOTES.md).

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
`python -m multivac_rsi.inbound submit | status | fetch` — see [inbound entry](INBOUND_ENTRY.md) and
[people use the platform as their own harness](#people-use-the-platform-as-their-own-harness).

### Examples on the same loop

<p align="center"><img src="assets/readme/generations.svg" width="100%" alt="Generation 0 does the task, generation 1 trains an adapter for itself, generation 2 takes over."></p>

**Self-improving weights.** The model at the centre of the ring is both the researcher and the thing being improved; each
generation keeps one LoRA adapter, so the lineage stays traceable. The mechanism — base + generation-0 adapter driving
generation 1 — has run end to end on a 2B model; four promotions moved the score by +0.04 / −0.05 / −0.01 / +0.07, which
**shows the mechanism, not a gain**.

<p align="center"><img src="assets/readme/layers.svg" width="100%" alt="Three nested rings: L0 does the task, L1 rewrites L0's algorithm, L2 rewrites L1; edits land at a round boundary. Beside it, an environment feeds the loop through observation channels that an upper layer can add or rewrite."></p>

**Rings outside rings.** The inner ring does the task; an outer ring does not do the task, it changes how the inner one
does it, and edits travel top-down at round boundaries. How many layers is yours to configure
([multi-layer RSI](MULTILAYER_RSI.md)). **Observation channels** are improvable too: the Agent observes the
environment through channels, and an upper layer can add one or rewrite one ([observation](OBSERVATION.md)). The
layering mechanism works; whether layering pays off is not proven, and an Agent adding a channel of its own has not yet
been observed in a run.

## Three kinds of registration, everything else is configuration


The full page is [three kinds of registration](REGISTRATIONS.md); here it is in three sentences.

| Registration | What it does | Entry point | State today |
| --- | --- | --- | --- |
| **Device registration** | Wire in a kind of compute. **One backend is one device** | the protocol in `multivac_rsi.compute.backend`; the `multivac_rsi.backends` entry point, or an in-process `register()` | The platform ships `local`, `docker`, `rjob`, `mock-rjob`, `mock-sandbox`. **There is only one device class** (`compute_backend`); by design this device layer could also describe instruments, robot arms and simulators, but a second kind of device has never been wired in, so that generality has not been validated by any run |
| **Library registration** | Adapt an **external library** onto the platform's loop. The adaptation happens at the library level — once a library is adapted, every algorithm in it is available | the six contracts of `multivac_rsi.library_catalog` (train / infer / eval / perf / base / algorithm); a managed model service is `multivac_rsi.driver_services` | Per-library state is in the [library support matrix](LIBRARY_SUPPORT.md); the counts and what blocks them are in [delivery state](DELIVERY_STATE.md) |
| **Algorithm registration** | Register an algorithm object placed at one position in the loop | `multivac_rsi.loop_operations` | This group was deliberately left empty (the platform supplies the pipeline, not the method). Today there is **one** entry: layering. The `loop_operations/` directory holds two further adapted competitor algorithms (RSIHub, FlashRSI) which are **deliberately not registered** and which configuration names as importable attributes — see [three kinds of registration](REGISTRATIONS.md) |

Everything left over is a **choice point** inside configuration, not a fourth kind of registration: which evaluation
plugin a task picks, which task setup it picks, which harness engine the Agent picks, which boundary check the Driver
picks, which review rule the Monitor picks.

## Technical highlights


### The Agent owns the research, the Host owns the boundaries

The research loop (what to change, what to run, when to evaluate, which candidate to deliver) is decided entirely by the
Agent; the Host supplies no research planner and does not pick candidates on the Agent's behalf. What the Host enforces is
the boundaries: role permissions, budgets and deadlines, lease policy, the fixed evaluation protocol, credential isolation
and trajectory audit. Private evaluation data stays on the Host side, and the Agent sees only the feedback granularity the
task declares to be allowed — `aggregate` (one number overall), `per_task` (one row per instance), `none`
(`multivac_rsi.eval_config.FEEDBACKS`).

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
`<run_dir>/loop/desk/` (`multivac_rsi.human_step`) — and what answers it is the driver the loop declares for itself
(`loop.driver`): if the driver gives a finite number, that number is recorded; if it gives anything else, it is recorded
as a refusal to answer with the reason written down. How long to wait, and what happens when nobody answers, is said by
`overrides.outside_step` (`deadline_s`, `re_ask` / `carry_forward` / `stop`). The boundary you need to know:
`is_agent_driven` only asks "is there any scheduled work", so a loop that declares **only** `nobody` and the Agent has no
scheduled work, the host skips the whole circuit, those positions record not one line, and the desk is never used —
see entry 10 of [known issues](KNOWN_ISSUES.md).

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
See [positions in the improvement loop](IMPROVEMENT_LOOP_STEPS.md).

### Layering is a registered algorithm object, not a platform component

Layering is one entry in `multivac_rsi.loop_operations`
(`src/multivac_rsi/loop_operations/layer.py`), and it is selected the same way as an operation that comes with a task package.
`layers.py` has been retired.

What remains is `src/multivac_rsi/layer_link.py`, and it exists for exactly one reason: **each layer of a layer stack is one
operating-system process**. L(k−1) is a child run with its own Agent, its own Gate and its own evaluation session, and
Lk's runner cannot walk into its positions — those positions are being walked by another Agent in another process. So
**the declaration recurses, the execution does not flatten into one**: `layer_link` is that crossing itself (holding and
releasing boundaries on the child's control socket, installing the harness into the workspace the lower Agent is bound to,
granting ssh into its lease).

The **mechanism** of layering works; **whether layering pays off** is a different question, and it is not proven, see
entry 1 of the [AC001 release notes](RELEASE_NOTES.md).

### One codebase, tasks switched by configuration

A task = a task package (data, checker, splits, stop policy, feedback granularity) + a run configuration (which registered
evaluation, training and inference plugins, and their parameters). Adding a task usually means writing only configuration;
only when a new **kind** of evaluation appears do you write a reusable evaluation plugin — for instance the five CPU solver
tasks share one `solver-checker`.

### Evaluation is fully configurable

An entry registered in `multivac_rsi.task_evaluations` **carries its own role** (written as an entry-point extra,
`name = "module:Attr [role]"`), so reading `pyproject.toml` or reading the installed
`entry_points.txt` tells you what a name is without opening the module behind it; when the role does not match the plugin
it actually loads, the run fails right at the start. Today there are only two roles: `scorer` (scores a candidate) and
`selection` (scores nothing at all).

A run may have **zero, one or several** evaluation profiles, and one run may also mix profiles with different permissions.
`train` / `gate` / `sealed` are **values that some task configured** plus the built-in level names,
**not a platform requirement**, and still less "the fixed three sets". Per-task feedback (each instance's own
`measured_value` and `record_value`) is now a mode that can be declared; so far only one evaluator actually produces such
rows (`solver-checker`). See [evaluation invocation levels](EVAL_INVOCATION_LEVELS.md).

### Pluggable compute: every backend is a device

`ComputeBackend` only has to implement a handful of operations — lease / status / exec / copy / logs / usage / destroy and so on —
and to declare its capabilities **truthfully** (GPU, network isolation, mounts, sessions, queueing, preemption, …).
When the gateway's policy is not met it refuses; it never silently degrades. Every backend is wrapped as an SCP-Lab device,
and every call has an execution record.
See the [compute adapter contract](ADAPTER_CONTRACT.md).

### Any Agent: Driver and Harness are separate

The Agent's model (Driver) and the Agent's runtime (Harness) are configured independently, and both are entirely separate
from the target model being trained and evaluated.

Harness engines are declared in code, in `BUILTIN_ENGINES` in `src/multivac_rsi/harness_engine.py`:
`claude-code`, `codex`, `dsh`, `opencode`, `pi`. The entry-point group
`multivac_rsi.harness_engines` is **purely additive** — it is there for engines the platform does not ship. Declaring them in
code rather than in distribution metadata is not a stylistic choice; done the other way round a run simply cannot start:
**an entry-point group cannot reach the
worker.** The controller runs a snapshot of
`git archive HEAD` (`src/multivac_rsi.egg-info` is gitignored, and `git archive`
does not write it; it is now generated into the archive afterwards by `multivac_rsi.snapshot_metadata`, so the reason no longer
holds on the controller half), and the worker runs the protected runtime package (whose members must all be inside
`src/multivac_rsi/`, a scope that cannot hold `egg-info` — this half cannot be cured, and this half alone is enough). Getting
this wrong once means every single run stops on its first line with
`unknown harness`. `python -m multivac_rsi.harness_engine` prints the whole registry.

`opencode` and `pi` have since been exercised on the main path: as of 2026-11-10, **10 and 7 runs**, one example configuration each, and one run apiece reaching `ok: true` (`ac001-val-opencode-20261105n`, `ac001-val-pi-20261105h`). The sentence that stood here said they had zero of both, which was true when it was written and stopped being true on 2026-11-05; see
entry 3 of the [AC001 release notes](RELEASE_NOTES.md) and the [harness availability matrix](HARNESS_AVAILABILITY.md).

A Driver can be any model service that speaks Chat Completions, Responses or the Anthropic Messages protocol,
or a local model deployed and managed by the platform. Driver requests go through the metering proxy on the control side,
and token usage is charged against the run's budget.

### The contract for a managed model service is independent of the serving library

One weights location, one pinned image and one resource declaration go in; one OpenAI-compatible endpoint comes out. The
contract is `src/multivac_rsi/driver_services/contract.py`, and no serving library's name appears anywhere in it:
the DEPLOY lease, weights transfer, waiting for readiness, binding process identity, request boundary probes, the fixed
one-token settlement and the reviewed receipt are all in the contract. What is left to an implementation is only the part
that genuinely belongs to that library. So wiring in one more serving library
is one more line in `multivac_rsi.driver_services`, with no change to the platform. `managed-vllm` is one implementation,
`managed-sglang` is a second — **the second has never started a service here, and no pinned image carries it**.
See [managed model services](MANAGED_DRIVER_SERVICES.md).

### People use the platform as their own harness

A person says one thing to a coding harness in their usual way, the platform runs the improvement loop behind it, and the
artifacts are written back to real things (a harness, weights, or a skill). This is neither a second product nor a mode:
no switch turns it on, and a run driven this way is an ordinary run.

A loop can also contain **positions executed by a person**: the platform writes the request as a JSON file into a
directory that a person or an external system can read, waits until a configurable deadline, and then records the result
as `returned`, `declined` or
`unreturned`; what happens when nobody answers can be declared. A number that comes back is labelled with its source, so
it never gets mixed in with the platform's own sealed measurements.

See [driving the loop from one instruction](DSH_INSTRUCTION_PATH.md); which step works, and which step works but is
unverified, is written out step by step on that page.

### Site values and credentials stay out of the repository

One site configuration per machine, **outside every checkout**: `$XDG_CONFIG_HOME/multivac-rsi/site.json`
(`~/.config/multivac-rsi/site.json` by default), kept together with the credential files it names. Committed configurations
write `{site:NAME}`, and the real values never enter the repository. A checkout is disposable (a new worktree,
`git clean -xdf`, a frozen snapshot), so putting it inside the checkout would turn it into one copy per checkout, each
drifting on its own.

The leak check **fails closed**: when the machine has a multivac-rsi configuration directory but no profile can be found,
`scripts/site_leak_check.py` refuses to give a verdict rather than reporting "clean" — a check that approves without
having looked at anything is worse than no check at all.

### Auditable, reproducible

Before a run starts, the committed HEAD is archived as a read-only snapshot; the budget ledger, the Gate audit, the
trajectories and the native session traces (with credentials redacted) are all written to disk; a run can be resumed from
a checkpoint, and it can also be forked from a recorded node.

### What the consoles can do today

Two consoles, and both are usable right now:

- **The Monitor console** (`multivac-rsi-monitor`): a **read-only** web interface — run overview, recent actions,
  evaluation curves and receipts, the improvement step chart, budget and lease observability. It binds the loopback
  address only; from remote, use an SSH tunnel.
- **The run console** (`python -m multivac_rsi.runs` is the terminal form, `multivac_rsi.runs_web` is the web form of the same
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
See the [Monitor console](MONITOR_CONSOLE.md).

## Architecture overview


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

## Project structure


```text
src/multivac_rsi/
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
├── sites/example.json site configuration template (the real site configuration goes in ~/.config/multivac-rsi/, not committed)
└── plugins/           examples of a user's own compute and evaluation plugins
plugins/               evaluation plugin distributions (GPQA, AIME, Harbor, AAR, ai4ai, solvers, framework adapters), each with its own pyproject.toml
docker/agent-runner/   the Agent worker image and offline wheels
scripts/               launch_example.py, site_leak_check.py, attempt_curves.py and others
tests/                 unit tests, protocol conformance tests and end-to-end double tests
```

### Host and Gate

`Host` is initialized once and freezes the task authority; `AgentGate` is the only channel through which an Agent process
can reach the platform (`multivac-rsi lease …`,
`multivac-rsi eval …`), forwarded by default through a Unix relay inside the worker, so tokens never enter the shell environment.
See the [Agent CLI](AGENT_CLI.md).

### Compute and devices

`PolicyGateway` in `compute/` is the single policy decision point, backends are wrapped as SCP-Lab devices, and execution
records are written to
`<run_dir>/compute_device.jsonl`. See the [compute adapter contract](ADAPTER_CONTRACT.md) and the
[SCP-Lab device profile](SCP_LAB_COMPUTE_PROFILE.md).

### Evaluation

Every evaluation is a plugin; none is part of the platform. GPQA, AIME, Harbor, AAR, solver-checker, the framework
adapters (`lm_eval_harness`, `inspect_ai`, ...) and the rest are separate distributions under `plugins/`, registered in
`multivac_rsi.task_evaluations` (each carrying its own role) and `multivac_rsi.evaluation_adapters`, and found only through those
entry points -- the same way a third party's plugin is. The core registers `layer` (a selection role) and the transport
adapters `command` and `evaluation_group`, nothing that scores. An external evaluation framework
adapted once is a *group* of evaluation plugins: `evaluation.plugin = "lm-eval"` with `options.tasks`, or `"lm-eval:<task>"`,
selects any task lm-evaluation-harness knows, and `score_only` makes it a pure evaluation run with no Agent. See
[evaluation adapters](EVALUATION_ADAPTERS.md) and [evaluation plugin groups](EVALUATION_PLUGIN_GROUPS.md).

### The Agent runtime

`harness_engine.py` is the only place engine names are declared, and the engines themselves are in `runner/engines.py`.
For the Driver's protocols, its output ceilings and the metering proxy, see [Agent drivers](AGENT_DRIVERS.md).

### Observation

`observation/` says who sees what, when and in what form: sources, channels, transforms and deliveries for the two
roles (`outer_agent`, the RSI Agent; `inner_model`, the model under test), the run's `observation:` section, the
engine × model capability matrix and the launch preflight that refuses a role which cannot receive a required channel.
See [observation](OBSERVATION.md) and [image input](IMAGE_INPUT.md).
