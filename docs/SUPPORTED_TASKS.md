# Supported tasks

Every task the platform carries, what the Agent delivers for it, which evaluation plugin scores it, and whether
it has been run. The [README](../README.md#empirical-highlights) summarizes the empirical study pillars; the AC002 baseline numbers
behind it are here and in the [release notes](RELEASE_NOTES.md).

## The acceptance matrix, with its numbers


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

Per-task detail, including the CPU solver tasks and the AC001 tasks, is in [supported tasks](SUPPORTED_TASKS.md).

## Every task

The μ-Bench MiniCPM-o 4.5 [task package](../examples/task_packages/mu_bench_minicpmo45/README.md)
now carries four two-layer free-Agent configurations, data-to-weights training and
both audio tracks. Tool-Augmented uses the explicitly adapted native tool interface;
this is package/interface validation, **not a completed training or speech run**.
The historical acceptance matrix above is unchanged. The cyber difficulty fork's
port is deferred pending access to its external generation pipeline source.


How to read the state: ✅ a finished real run on the current release; ⏳ a real run on the current release is in progress or
queued; 🟡 there are historical real runs and acceptance on the current release is still to do; ⚪ only configuration
checks and local tests. **This column says "has been run", not "works"**: any judgement about effect has to look at the
number of seeds, see the [AC001 release notes](RELEASE_NOTES.md).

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
See [CPU solver tasks](CPU_SOLVER_TASKS.md).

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
| `src/multivac_rsi/loop_operations/{rsihub,flashrsi}.py` | the same two algorithms adapted into **operations inside configuration** (nine stages / one `evolve` covering three positions), driven on EPFL LUT-6 by `val_epfl6_rsihub` and `val_epfl6_flashrsi` | ⚪ the mechanism ran; the value of the two algorithms is **not** shown by these runs, and the numbers are in entry 6 of the [AC001 release notes](RELEASE_NOTES.md) |
| `library_arc_cpu` | lm-evaluation-harness ARC Easy, `sshleifer/tiny-gpt2`, local CPU | ⚪ |
| `examples/plugins/user_process` | a user's own process compute plugin plus the `json_accuracy` evaluation plugin | ⚪ |

The same task can switch Agents: configuration fragments such as `--patch agent_claude_code` and `--patch agent_codex`
replace the Harness and the Driver without changing the task itself. The Agent's access freedoms (the roles it may
request, inference services, visible metrics, direct ssh) are also run configuration, see
[run-level access policy](RUN_ACCESS_POLICY.md).
