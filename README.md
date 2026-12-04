<p align="center">
  <img src="docs/assets/readme/hero.svg" width="100%" alt="Multivac-RSI — 以一环，应万变 · One loop. Infinite forms. A ring with three stations: observe, change, experiment.">
</p>

<p align="center">
  <b>A research platform for recursive self-improvement.<br>One loop, driven by configuration: any task, any compute, any Agent.</b><br>
  <sub>Latest release: <b>AC002</b> (2026-11-20) · <code>main</code> keeps moving after it, so the code here may be newer than the release notes</sub>
</p>

<p align="center">
  <a href="#-one-loop">One loop</a> ·
  <a href="#-same-loop-different-tasks">Results</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-whats-in-the-box">What's in the box</a> ·
  <a href="#-documentation">Documentation</a>
</p>

Multivac-RSI runs one loop — **observe, change, experiment** — and lets you describe a whole piece of research as a single
configuration: the task, the model, how it is scored, what is being improved, and the compute behind it. The **Agent**
owns the research: what to change, what compute to ask for, when to evaluate, which candidate to deliver. The **Host**
owns the boundaries: permissions, budgets, the fixed evaluation, the audit trail.

What you write down, it follows. What you leave open, the Agent decides.

## ⭕ One loop

### I · Abstraction — the loop stays, only a configuration changes

<p align="center"><img src="docs/assets/readme/config.svg" width="100%" alt="A run configuration with five rows — task, model, evaluation, what is improved, compute — and four committed configurations as columns."></p>

Not one place in the loop is written for a particular task. Swap the configuration and the same loop does another
piece of research; the four columns above are committed files in `examples/run_configs/`. There are only three things
you ever *register* — a device, a library, an algorithm — and everything else is configuration.

### II · Access — one gate to the real world

<p align="center"><img src="docs/assets/readme/gate.svg" width="100%" alt="The Agent's requests pass the Agent Gate (permission, budget, ledger) before reaching compute, environments, physical devices or your own device; an out-of-policy request is refused."></p>

The Agent never touches a device directly. Every request passes the **Agent Gate**, which checks the permission,
charges the budget and writes the ledger before anything runs. A backend declares what it can do, and a request it
cannot meet is refused rather than quietly degraded. Solid boxes have run on the platform; dashed boxes use the same
interface and are not wired yet.

### III · Algorithms — split one round into atomic operations

<p align="center"><img src="docs/assets/readme/loop.svg" width="100%" alt="Six positions on the ring — observe, hand-off, change, hand-off, experiment, hand-off — each filled by operations. Rows show a free Agent, GEPA, RSIHub, FlashRSI and your own algorithm."></p>

The ring has six positions: three blocks and the hand-offs between them. Put your own operation at any position, leave
a position open for the Agent, or leave them all open and you have a free research Agent. Because a round comes apart
this way, whole algorithms and algorithm libraries fit on it.

### IV · Form — the harness comes to the front

```text
you      › Make this scheduling solver faster again.
harness  › Tried a few routes; none of them good enough.
harness  › Breaking it into a configuration: task, evaluation, what to improve, budget.
harness  › Handed to the loop in the background — carry on with your work.
harness  › Found one. Verified on the held-out split; the candidate is here.
```

Keep using your own coding harness. When a problem is hard it hands the platform a configuration and comes back with a
verified candidate — three commands, [`submit`, `status`, `fetch`](docs/INBOUND_ENTRY.md).

### The same loop, further

<p align="center"><img src="docs/assets/readme/generations.svg" width="100%" alt="Generation 0 does the task, generation 1 trains an adapter for itself, generation 2 takes over."></p>

**Self-improving weights.** The model at the centre is both the researcher and the thing being improved; each
generation keeps one adapter, so the lineage stays traceable. The mechanism has run end to end; a gain from it has
not been shown.

<p align="center"><img src="docs/assets/readme/layers.svg" width="100%" alt="Three nested rings: L0 does the task, L1 rewrites L0's algorithm, L2 rewrites L1; edits land at a round boundary. Beside it, an environment feeds the loop through observation channels that an upper layer can add or rewrite."></p>

**Rings outside rings.** An outer ring does not do the task; it changes how the inner ring does it, top-down, at round
boundaries. What a lower layer observes is a channel an upper layer can add or rewrite. The mechanism works; that
layering pays off is not proven.

## 📊 Same loop, different tasks

**Improvements and non-improvements, both on the record.** The acceptance matrix as of 2026-11-20, read from the run
directories. ▲ improved on the held-out split · ≈ no decision, or within noise · ▼ worse · — not run · n/a does not
apply. Every ▲ is a single run.

| Task | Improving the harness | Improving the weights |
|---|---|---|
| 🧪 Chemistry — AISLE `color_001` | ≈ / ▼ the first candidate won on reliability, not chemistry; a five-generation chain ended worse on held-out | — |
| 🧪 Chemistry — AISLE colour-matching safety | ≈ not promoted — the held-out metric cannot tell a better candidate apart once one sample is out of band | — |
| 🧪 Chemistry — AISLE pKa estimation | ≈ not promoted: lost the gate, better on held-out | — |
| ∑ Maths — AIME 2026 | ≈ the Agent kept generation 0 | ▼ below the base model in a repeat run |
| 🖥️ Computer use — OSWorld | ≈ +1/30 in two rounds, inside a 2/30 drift | — blocked: the weights adapter does not compute the task's paired gain |
| 🖥️ Computer use — WildClaw | ≈ the reference harness was kept | — |
| 🤖 Embodied — RoboCasa365 | ≈ 0.1625 against 0.175 | — |
| 📐 Combinatorial optimisation — EPFL LUT-6 | ▲ solver code: held-out LUT ratio 1.926 → 1.401, one three-layer run, no control arm | n/a |
| 🔊 Speech — mu-bench | — | — |

The numbers behind each cell, and every other task the platform carries, are in
[supported tasks](docs/SUPPORTED_TASKS.md). What works as a mechanism but has no proven effect is spelled out in the
[release notes](docs/RELEASE_NOTES.md) — read their disclosures before you rely on a result.

## 🚀 Quick start

```bash
git clone <this repository> && cd <it>
pip install 'pytest>=8'                      # test dependency only — do not `pip install .`
export PYTHONPATH=src                        # the package is run from the checkout, never installed
python3 -m multivac_rsi.snapshot_metadata         # once per fresh checkout: generates the entry-point metadata
python3 -m pytest                            # the full suite
python3 -m multivac_rsi.run_config examples/run_configs/library_arc_cpu.json --check   # check a configuration; nothing is launched
```

Point the platform at your site — one file per machine, outside every checkout — and launch. That file is the only
copy of your site's real values, so the copy below refuses to replace one that exists:

```bash
mkdir -p ~/.config/multivac-rsi
cp -n examples/sites/example.json ~/.config/multivac-rsi/site.json   # -n: never overwrites a site file you already have; then fill in your values
python3 scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run --check-only   # checks everything, starts nothing
python3 scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run
```

Watch it (in a new shell, set `PYTHONPATH=src` again — every `python3 -m multivac_rsi…` command on this page needs it):

```bash
export PYTHONPATH=src
python3 -m multivac_rsi.runs                                                                                     # the run console, in the terminal
python3 -m multivac_rsi.monitoring.server --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8766    # read-only web console, 127.0.0.1 only
```

Switching the Agent or stacking layers is a matter of adding configuration fragments (`--patch agent_claude_code`).
The full path — your own compute, your own task, your own evaluation — is in the
[usage guide](docs/USAGE.md) and the [deployment guide](docs/DEPLOYMENT_GUIDE.md).

## 🧰 What's in the box

| | Shipped | Bring your own |
|---|---|---|
| **Agent harness** | `claude-code`, `codex`, `dsh`, `opencode`, `pi` — one image carries all five | an engine through `multivac_rsi.harness_engines` |
| **Agent model** | any service speaking Chat Completions, Responses or Anthropic Messages, or a model the platform deploys; metered against the run's budget | — |
| **Compute** | `local`, `docker`, `rjob` cluster, and mocks for tests | a backend: lease, exec, copy, logs, usage, destroy — [contract](docs/ADAPTER_CONTRACT.md) |
| **Evaluation** | plugins for RSIBench (GPQA, AIME), PostTrainBench, Harbor, AAR, AI4AI, checked solvers, and framework adapters (lm-evaluation-harness, Inspect AI) | an evaluation plugin — [how](docs/EVALUATION_ADAPTERS.md) |
| **Training** | SFT / LoRA adapters for `trl`, LlamaFactory and ms-swift (other trainers in those libraries are not wired), a pinned program, a Python method | a training adapter |
| **Algorithms** | layering, the one registered loop operation; GEPA, RSIHub and FlashRSI adapted as operations a configuration names directly | an operation at any of the six positions |
| **Consoles** | a read-only web Monitor; a run console in the terminal and on the web | — |

Three kinds of registration cover every row on the right — a **device**, a **library**, an **algorithm**
([details](docs/REGISTRATIONS.md)). Site values and credentials never enter the repository: configurations write
`{site:NAME}`, and a leak check fails closed.

## 📚 Documentation

**Bring your own** — [user manual](docs/USER_MANUAL.md): your own compute, your own task, start to finish · [deployment skill](skills/multivac-deploy/SKILL.md) for an AI agent doing it for you

**Start here** — [usage guide](docs/USAGE.md) · [deployment guide](docs/DEPLOYMENT_GUIDE.md) ·
[configuration reference and every example](examples/run_configs/README.md)

**How it works** — [technical overview and architecture](docs/TECHNICAL_OVERVIEW.md) ·
[the six positions of the loop](docs/IMPROVEMENT_LOOP_STEPS.md) · [multi-layer RSI](docs/MULTILAYER_RSI.md) ·
[observation](docs/OBSERVATION.md)

**Adapt it** — [three kinds of registration](docs/REGISTRATIONS.md) · [compute adapter contract](docs/ADAPTER_CONTRACT.md) ·
[task package format](docs/TASK_PACKAGE.md) · [evaluation adapters](docs/EVALUATION_ADAPTERS.md) ·
[Agent drivers](docs/AGENT_DRIVERS.md) · [Agent runner image](docs/AGENT_RUNNER_IMAGE.md) ·
[calling the platform from your own harness](docs/INBOUND_ENTRY.md)

**Operate it** — [Monitor console](docs/MONITOR_CONSOLE.md) · [run nodes](docs/RUN_NODES.md) ·
[storage ceilings and reclamation](docs/STORAGE.md) · [run-level access policy](docs/RUN_ACCESS_POLICY.md)

**Know its state** — [release notes](docs/RELEASE_NOTES.md) (what is not proven is written first) ·
[known issues](docs/KNOWN_ISSUES.md) · [supported tasks](docs/SUPPORTED_TASKS.md) · [news](docs/NEWS.md) ·
[delivery state](docs/DELIVERY_STATE.md)

Everything else is in the [full documentation index](docs/README.md).

## 🤝 Contributing

Branch from `main`, run `python -m pytest`, and say in the pull request what changed and how it was verified. The
working conventions — no task-specific code, three kinds of registration, site values out of the repository, a
result that has not been repeated is called that — and the things a fresh checkout trips over are in
[CONTRIBUTING.md](CONTRIBUTING.md).

## 🙏 Acknowledgements

RSIBench, PostTrainBench, Gödel Agent, AI4AI and Anthropic Automated Alignment Research for the reproduction tasks ·
Harbor / terminus-2 for the AIME 2026 harness · the EPFL Combinational Benchmark Suite, ROADEF/EURO Challenge 2020 and
2026, MIPLIB 2017 and IEA Wind Task 37 for the solver tasks · RSIHub and FlashRSI for the adapted algorithms · SCP-Lab
for the device protocol · DeepSeek Harness SDK, OpenAI Codex, Claude Code, OpenCode and Pi for the Agent harnesses ·
lm-evaluation-harness, Inspect AI, vLLM, SGLang and LlamaFactory for evaluation, inference and training.

> For decades, Multivac had helped design the ships and plot the trajectories that enabled man to reach the Moon, Mars,
> and Venus […] But slowly Multivac learned enough to answer deeper questions more fundamentally.
>
> — Isaac Asimov, *The Last Question* (1956)

## 📄 License

MIT, see [LICENSE](LICENSE). The external datasets and checkers a task package references follow their own licences;
see each task package's README.

<sub>The product is <b>Multivac-RSI</b>; releases are numbered AC001, AC002, … while a wheel still reports version <code>0.1.0</code>; the Python package is <code>multivac_rsi</code>.</sub>
