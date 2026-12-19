<p align="center">
  <img src="docs/assets/readme/hero.svg" width="100%" alt="Multivac-RSI — Enabling general recursive self-improvement with a Unified Loop and Unified Gate.">
</p>

<p align="center">
  <a href="https://biuboomc.github.io/multivac-rsi-site/">Project Page</a> ·
  <a href="#architecture-unified-loop-and-unified-gate">Architecture</a> ·
  <a href="#empirical-highlights">Empirical Highlights</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#ecosystem-and-extensions">Ecosystem (41 Extensions)</a> ·
  <a href="#documentation">Documentation</a><br>
  <sub>Latest release: <b>AC002</b> · Active development continues on <code>main</code></sub>
</p>

<p align="center">
  <img src="docs/assets/readme/overview.png" width="100%" alt="In Multivac-RSI, the target can be source code, an agent harness, model weights, or the improvement algorithm itself. Three stages form a Unified Loop with three programmable transitions, while the Agent Gate provides controlled access to heterogeneous devices, multimodal observation channels, pluggable evaluators, and extensions.">
</p>

Recursive self-improvement (RSI) systems typically fragment along two axes: **improvement loops** hard-wired to a single search heuristic or editable artifact, and **execution boundaries** coupled to a single runtime, simulator, or benchmark split. **Multivac-RSI** unifies both through two orthogonal abstractions:

- **Unified Loop** — A self-similar six-position cycle (**Observe → T₁ → Change → T₂ → Experiment → T₃**) that composes free research agents, fine-grained stage operators, coarse-grained population workflows, and nested child loops, sustaining evolution across **rounds**, **meta-layers** (`L2 → L1 → L0`), **agent generations**, and **coupled solver–evaluator loops**.
- **Unified Gate (`Agent Gate`)** — A single cyber-physical boundary, backed by a trusted Host control plane, that mediates all outbound execution (**Managed** batch actions and **Leased** high-frequency environments) and inbound multimodal observations (`Text`, `Image`, `Video`, `Audio`), while enforcing permissions, budgets, leak-free snapshot evaluation, and live auditability.

What you declare in configuration, the platform enforces. What you leave open, the Agent explores and revises.

## Architecture: Unified Loop and Unified Gate

### I · Decoupled Specification — The loop stays fixed; only the configuration changes

<p align="center"><img src="docs/assets/readme/config.svg" width="100%" alt="Five validated empirical configurations across combinatorial routing, safety-critical chemistry, harness vs. weight switching, embodied 3D VLA, and coupled co-evolution running on the same core loop."></p>

No task-specific heuristic lives inside the platform kernel. A run is specified declaratively by its **task**, **editable target** (source code, agent harness, model weights, or loop operators), **loop topology**, **logical devices**, and **evaluation contract**. Swapping configurations transitions the same core loop across combinatorial optimization, scientific formulation, desktop computer use, embodied robotic manipulation, and benchmark co-evolution without altering a single line of core loop code.

### II · Unified Gate — Mediated execution, multimodal observation, and verification

<p align="center"><img src="docs/assets/readme/gate.svg" width="100%" alt="All outbound actions and leases and all inbound multimodal observations pass through the Agent Gate, backed by a trusted Host control plane, with built-in Live Monitor, Audit Trail, and Artifact Store."></p>

Agents never touch cluster schedulers, test environments, or credentials directly. Every interaction crosses the **Agent Gate**, backed by a trusted Host control plane:

- **Controlled Outbound Execution (`Managed` & `Leased` Modes)**: Standardized on the **SCP-Lab** logical-device contract (`Observe`, `Act`, `Collect`, `Execute`, `Manage`), the **Agent Gate** supports **Managed Mode** for screened batch requests (such as virtual desktop practice rollouts where test desktops remain sealed) and **Leased Mode** for time-bounded, high-frequency interaction (such as thousands of 3D robotic simulation steps paired with policy training). Out-of-policy calls fail closed.
- **Role-Scoped Multimodal Observation & Leak-Free Verification**: On the inbound path, the **Agent Gate** routes `Text`, `Image`, `Video`, and `Audio` channels according to asymmetric participant visibility (e.g., per-step screenshots to the target policy, approved practice recordings and aggregate scores to the research agent, and authorized trajectory views to upper layers). Every candidate submission is bound to an immutable snapshot with training-data overlap screening, while the built-in **Live Monitor, Audit Trail, and Artifact Store** link snapshots, actions, resource quotas, and scores in real time.

### III · Unified Loop — Dual-granularity algorithm composition

<p align="center"><img src="docs/assets/readme/loop.svg" width="100%" alt="Six programmable positions on the ring — Observe, T1, Change, T2, Experiment, T3 — hosting Free Agent, GEPA, RSIHub, FlashRSI, and New-Loop."></p>

Each round exposes six programmable positions: three primary stages (**Observe**, **Change**, **Experiment**) interleaved with three transitions (**T₁**, **T₂**, **T₃**). Leaving editable positions open yields an autonomous **Free Agent**; binding fine-grained stage operators expresses standalone optimizers (**GEPA**) or modular libraries (**RSIHub**); binding multi-position spanning operations expresses coarse-grained population methods (**FlashRSI** / OPRO) or **`New-Loop`**, which encapsulates an entire nested child loop as a single composite operation.

External coding harnesses can also invoke **Multivac-RSI** asynchronously as a background optimization engine via three commands — [`submit`, `status`, `fetch`](docs/INBOUND_ENTRY.md) — delegating bounded search and returning a held-out verified candidate.

### IV · Recursive Nesting, Coupled Co-Evolution, and Generational Lineage

<p align="center"><img src="docs/assets/readme/layers.svg" width="100%" alt="Left: Multi-layer L2-L1-L0 nesting revising inner schedules and operator code at round boundaries. Right: Coupled capability and evaluator co-evolution through the Evaluation Port."></p>

- **Multi-Layer Recursive Nesting (`L2 → L1 → L0`)**: Because every layer instantiates the same six-position loop, an upper layer treats the inner layer's improvement procedure — its loop schedule, operator code, observation channels, and agent harness — as its editable target. Revisions land cleanly at round boundaries with versioned provenance.
- **Coupled Capability & Evaluator Co-Evolution**: Because a **Multivac-RSI** run satisfies the Evaluation Port contract, a second run can plug directly into the **Agent Gate** as an evolving evaluator, synthesizing and validating progressively harder test banks (`V₁ → V₂ → V₃`) against a rolling reference queue of solver checkpoints.

<p align="center"><img src="docs/assets/readme/generations.svg" width="100%" alt="Generational lineage from Generation 0 rollout collection to Generation 1 candidate checkpoint training and Generation 2 promoted inheritance behind the Agent Gate."></p>

- **Generational Weight & Policy Lineage (`G0 → G1 → G2`)**: Agents and embodied policies collect multimodal rollouts or diagnostic container traces, fit LoRA or vision-language-action (VLA) checkpoints on leased GPUs, and promote verified generations into immutable lineage records.

## Empirical Highlights

Across **36 analyzed runs** (**762 rounds**, **1,017.9 wall-clock hours**), `Observe` consumes only **4.5%** of runtime while `Change` (**41.5%**) and `Experiment` (**54.0%**) account for **95.5%**, confirming low orchestration overhead across both CPU and GPU workloads. Below are the five empirical study pillars validated on the platform:

| Study Pillar | Benchmark & Setup | Editable Target & Loop | Key Verified Result |
|---|---|---|---|
| **1. Multi-Layer Evolution at Competition Scale** | **ROADEF 2026** Segment Routing (vs. 73 human teams) | C++/Python solver · `1L` / `2L` / `3L` across 4 harnesses | Cuts test MLU `1.000 → 0.343`; `2L` (`OpenCode + Gemini-4-Neon`, 30 rds) ranks **20th / 74** (`15` pts); `3L` (`Codex + GPT-6.2-Sol`, 72 rds) breaks 3 stalls (8, 25, 16 rds) to reach **11th / 74** (`52` pts vs. `0` pts in `2L`) |
| **2. Algorithm Integration & Online Revision** | **AISLE Color Safety** Formulation (`DeepSeek-V4.1-Flash`, 30 rds) | Prompt/harness + online `L1` schedule & operator edits (`GEPA`, `RSIHub` HC, `FlashRSI` OPRO) | Maintains **8/8** dev safety across all methods; `2L` cuts dev error **−21.9%** on `GEPA` (`14.59 → 11.39`) and **−12.9%** on `HC` (`12.44 → 10.84`), and cuts `OPRO` reserved test error **−24.1%** (`39.83 → 30.24`, `6/8 → 7/8` safe) |
| **3. Declarative Target Switching** | **AISLE Chemical pKa**, **OSWorld** & **WildClawBench** (`Qwen3.8-27B`) | Config-only toggle: **Agent Harness** vs. **27B LoRA Weights** | **pKa**: harness edits lift feasibility **`25.0% → 100.0%`** (error `10.50 → 0.36`, weights `25.0%`). **OSWorld**: weight updates lift GUI success **`0.0% → 10.0%`** (harness `0.0%`). **WildClawBench**: trace synthesis + LoRA lifts **`0.149 → 0.178`** (`+0.029`) |
| **4. Multimodal Interactive Policy Learning** | **OSWorld** (KVM VMs) & **RoboCasa365** (3D kitchen sim) | **Managed** desktop rollouts (`3L`) & **Leased** 3D sim demos + **SmolVLA** (`2L`, `Gemini-4-Neon`) | **OSWorld**: lifts dev success **`0.0% → 20.0%`** in 4 rounds via visual recordings. **RoboCasa365**: lifts val (`4.2% → 8.3%`) and reserved test success **`0.0% → 8.3%`** in 12 rounds |
| **5. Coupled Solver–Evaluator Co-Evolution** | **LABS** Autocorrelation Binary Sequences (`Gemini-4-Neon`) | Coupled **Solver Loop** ⇄ **Evaluator Loop** (equal 12-attempt budget) | Lifts evaluator quality `0.69 → 0.92` (**9/9** difficulty coverage) and unseen test merit score from `0.86` (static control) to **`0.93`** (`n=100` 5s mean energy `666.0 → 612.4`, **94.6%** of known `E=578` record) |

Per-task breakdowns, full task catalogues, and scope disclosures are documented in [supported tasks](docs/SUPPORTED_TASKS.md) and [release notes](docs/RELEASE_NOTES.md).

## Quick Start

```bash
git clone https://github.com/biuboomc/Multivac-RSI.git && cd Multivac-RSI
pip install 'pytest>=8'                      # test runner only — run from source checkout, do not `pip install .`
export PYTHONPATH=src
python3 -m multivac_rsi.snapshot_metadata    # once per fresh checkout: generates plugin entry-point metadata
python3 -m pytest                            # run the verification suite
python3 -m multivac_rsi.run_config examples/run_configs/library_arc_cpu.json --check   # dry-run validation
```

Configure site credentials and cluster endpoints in a machine-local file outside every repository checkout (`{site:NAME}` bindings fail closed on leaks), then validate and launch:

```bash
mkdir -p ~/.config/multivac-rsi
cp -n examples/sites/example.json ~/.config/multivac-rsi/site.json   # -n preserves any existing site.json; fill in local endpoints
python3 scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run --check-only
python3 scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run
```

Inspect live progress, ring trajectories, semantic episode feeds, and score-vs-token curves in the terminal or browser (`export PYTHONPATH=src` in new shells):

```bash
export PYTHONPATH=src
python3 -m multivac_rsi.runs                                                                                         # terminal & web runs console
python3 -m multivac_rsi.monitoring.server --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8766    # read-only Monitor web server (127.0.0.1)
```

Stacking meta-layers or swapping harnesses requires only configuration patches (e.g., `--patch agent_claude_code`). Step-by-step custom task and cluster onboarding is covered in the [usage guide](docs/USAGE.md) and [deployment guide](docs/DEPLOYMENT_GUIDE.md).

## Ecosystem and Extensions

**Multivac-RSI** organizes integrations along two orthogonal axes — **packaging granularity** (**Component** for a standalone implementation vs. **Collection** for a shared adapter exposing multiple interchangeable implementations) and **capability category** — totaling **41 adapted software extensions** alongside **SCP-Lab** logical devices:

| Category | Built-in & Adapted Integrations | Extension Contract |
|---|---|---|
| **Agent Harnesses (5)** | `claude-code`, `codex`, `dsh` (DeepSeek Harness), `opencode`, `pi` — unified in one runner image | `multivac_rsi.harness_engines` ([drivers](docs/AGENT_DRIVERS.md), [runner image](docs/AGENT_RUNNER_IMAGE.md)) |
| **Algorithm Libraries** | Built-in recursive `layer` & `New-Loop`; standalone **GEPA** component; **2 collections**: `RSIHub`, `FlashRSI` | Six-position loop operations ([loop steps](docs/IMPROVEMENT_LOOP_STEPS.md)) |
| **Training (13)** | `TRL`, `LLaMA-Factory`, `ms-swift`, `Unsloth`, `Axolotl`, `verl`, `OpenRLHF`, `slime`, `NeMo RL`, `ROLL`, `Megatron-LM`, `LitGPT`, `DARE` | Training & checkpoint adapters ([registrations](docs/REGISTRATIONS.md)) |
| **Inference & Profiling (12)** | **10 serving**: `vLLM`, `SGLang`, `TensorRT-LLM`, `TGI`, `LMDeploy`, `llama.cpp`, `Ollama`, `Triton`, `Ray Serve`, `MLX LM` · **2 profiling**: `GuideLLM`, `GenAI-Perf` | Model-serving & profiling adapters ([registrations](docs/REGISTRATIONS.md)) |
| **Evaluation (14 + Suites)** | **14 frameworks**: `lm-evaluation-harness`, `Inspect AI`, `OpenCompass`, `EvalScope`, `Lighteval`, `VLMEvalKit`, `lmms-eval`, `SWE-bench`, `τ-bench`, `Harbor`, `BrowserGym`, `Ragas`, `DeepEval`, `Promptfoo` + domain checkers (`ROADEF`, `AISLE`, `OSWorld`, `SpatialRT/RoboCasa`, `WildClaw`, `LABS`) | `[scorer]` & `[selection]` plugins ([evaluation adapters](docs/EVALUATION_ADAPTERS.md)) |
| **Logical Devices & Compute** | `local`, `docker`, remote GPU/CPU clusters, KVM virtual desktops, 3D embodied simulators, multimodal streams via **SCP-Lab** (`Managed` & `Leased`) | Compute & logical-device protocol ([adapter contract](docs/ADAPTER_CONTRACT.md)) |

## Documentation

- **Onboarding & Deployment** — [user manual](docs/USER_MANUAL.md) · [usage guide](docs/USAGE.md) · [deployment guide](docs/DEPLOYMENT_GUIDE.md) · [run configuration catalogue](examples/run_configs/README.md) · [automated deployment skill](skills/multivac-deploy/SKILL.md)
- **Core Architecture** — [technical overview](docs/TECHNICAL_OVERVIEW.md) · [six loop positions](docs/IMPROVEMENT_LOOP_STEPS.md) · [multi-layer RSI](docs/MULTILAYER_RSI.md) · [multimodal observation](docs/OBSERVATION.md) · [inbound harness entry](docs/INBOUND_ENTRY.md)
- **Extension Protocols** — [registrations (`device`, `library`, `algorithm`)](docs/REGISTRATIONS.md) · [compute & device adapter contract](docs/ADAPTER_CONTRACT.md) · [task package specification](docs/TASK_PACKAGE.md) · [evaluation adapters](docs/EVALUATION_ADAPTERS.md)
- **Operations & Governance** — [Monitor console](docs/MONITOR_CONSOLE.md) · [run nodes](docs/RUN_NODES.md) · [storage ceilings & lease reclamation](docs/STORAGE.md) · [run-level access policy](docs/RUN_ACCESS_POLICY.md)
- **Status & Disclosures** — [release notes](docs/RELEASE_NOTES.md) · [known issues](docs/KNOWN_ISSUES.md) · [supported tasks](docs/SUPPORTED_TASKS.md) · [news](docs/NEWS.md) · [delivery state](docs/DELIVERY_STATE.md) · [full documentation index](docs/README.md)

## Contributing

Branch from `main`, run `python3 -m pytest`, and document what changed and how it was verified in your pull request. Architectural invariants — zero task-specific kernel code, declarative registrations, machine-local `{site:NAME}` isolation, and explicit statistical reporting — are detailed in [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

We thank the authors and maintainers of RSIBench, PostTrainBench, Gödel Agent, AI4AI, Anthropic Automated Alignment Research, AISLE, OSWorld, WildClawBench, RoboCasa365, Harbor / terminus-2, the EPFL Combinational Benchmark Suite, ROADEF/EURO Challenge 2020 & 2026, MIPLIB 2017, and IEA Wind Task 37 for tasks and environments; GEPA, RSIHub, and FlashRSI for evolutionary algorithms; SCP-Lab for the device protocol; Claude Code, OpenAI Codex, DeepSeek Harness SDK, OpenCode, and Pi for agent harnesses; and the open-source training, serving, and evaluation communities integrated across our extension ecosystem.

> For decades, Multivac had helped design the ships and plot the trajectories that enabled man to reach the Moon, Mars,
> and Venus […] But slowly Multivac learned enough to answer deeper questions more fundamentally.
>
> — Isaac Asimov, *The Last Question* (1956)

## License

MIT License — see [LICENSE](LICENSE). External datasets, simulators, and domain checkers referenced by individual task packages remain subject to their respective licenses.

<sub>The product is <b>Multivac-RSI</b>; development releases are numbered AC001, AC002, … alongside PEP 440 package version <code>0.1.0</code>; the Python package is <code>multivac_rsi</code>.</sub>
