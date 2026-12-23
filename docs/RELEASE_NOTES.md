# Multivac-RSI Release Notes

The product is named **Multivac-RSI**, and development releases are numbered **AC001, AC002, ...**; this release is **AC002**. Following the AC002 release, the package was renamed in a single clean cutover to Python package `multivac_rsi` (import name, `src/multivac_rsi/` directory, and entry-point prefix), while the distribution package and console command are `multivac-rsi`; no forwarding shims exist for the old name—see the [Migration Guide](MIGRATION_MULTIVAC_RSI.md) for what needs updating. The AC002 and AC001 sections below describe the state **at the time of each release** and preserve the names used at that time verbatim. The version reported by a built wheel is `version` in `pyproject.toml` (PEP 440, `0.1.0`); `AC002` is the release name declared as `RELEASE_NAME` in `src/multivac_rsi/__init__.py`, not a PEP 440 version string.

This page presents AC002 first, followed by the AC001 release notes preserved verbatim (references in the README to "AC001 Release Notes Item N" refer to the numbered items in the second half of this document).

**This page describes releases, not the current tip of the branch.** `main` continues to advance after AC002, so when reading this page on `main`, the code in front of you may already be newer than what is documented here. Every item below describes the AC002 release as shipped; for the current state, see [Delivery State](DELIVERY_STATE.md) and the commit history. One known update: Disclosure A3 states that "the measured floor lives on a branch not merged into this release"—that floor has since been merged into `main` after AC002.

# AC002

Date: 2026-11-20. AC002 is the release produced by converging the v0.2 development line and merging it into `main`: more than nine hundred commits after AC001. As with AC001, **disclosures come first**—every item below describes a case of "the mechanism runs end to end, but its effectiveness has not been proven," "it is wired up, but has never actually been executed," or "it looks like an enforcement check, when in reality it blocks nothing."

**Test evidence for this tree**: The full test suite ran on the release head; because its result cannot be committed into the exact tree it tests, it is recorded in the commit message of the merge commit that brings the AC001 release merge into this line (a merge that does not change the tree). On code tree `d1c04f49` immediately preceding the release commit, the suite reported 9,110 passed / 32 skipped / 0 failed. Read Disclosure A4 before interpreting these numbers.

## Must-Read Disclosures for AC002

### A1. `harbor` Is the Evaluation Path with the Least End-to-End Evidence in This Release

Three facts coincide: both `harbor` test files **skip in their entirety** during the full test run (the module is not importable on the controller host); all five AIME26 configurations using `harbor`-family plugins **fail startup readiness checks** on the machine used to cut the release (missing `RSI_BRAINBOX_API_BASE` / `RSI_BRAINBOX_KEY`, so they are rejected at the environment check before any downstream check executes); and 3 of the 13 training-enabled configurations use `harbor-weights`. Its status is **known unverified**, not known broken.

### A2. "Drop and Count Overlong Samples" and "Reject Recipe Fields That Alter Sample Length" Exist Only on the `trl` Adapter

Neither behavior is a platform-wide invariant. The `TrainingPlan.length_filter` field, its validation, and the pre-launch floor check live in the platform, **but only `trl` populates it in the plan**; the four other adapters—`llamafactory`, `ms_swift`, `pinned_program`, and `python_method`—neither measure sample lengths nor enforce a field rejection list. Receipts distinguish between "never measured" (field absent) and "zero records dropped," but the reason for absence is not recorded in the receipt. See the opening section of [Configured Training Library Adapters](CONFIGURED_TRAINING_ADAPTERS.md).

In addition, **`trl` is not installed on the controller host**, so every full-suite test covering interactions between the `trl` adapter and the real library runs against stubs. The measurement logic inside the length filter **has never executed inside a training container image or against the pinned `transformers` 5.2.0 version specified by configurations**—doing so is a prerequisite before any formal `trl` weights run. Outside the container image, it was tested against a real tokenizer: the AIME26 lane reported that across 18,314 text training records, 14,660 token counts matched identically one-for-one between `transformers` 4.55.4 and `transformers` 5.8.0 (this measurement comes from that lane without independent second-person verification in this release; image-bearing samples were not included).

That equivalence check covered only the **tokenizer branch**. Image-bearing samples route through a different class (`processor.apply_chat_template`), **which has zero sample coverage**; meanwhile, the sanity lower bound on that branch guards only against the processor's theoretical per-image minimum (derived value: 4 tokens), offering no protection for a 1920x1080 screenshot that expands to roughly 2,042 tokens. Consequently, **if** the processor branch under `transformers` 5 returns counts without image token expansion—**which has not been tested**—samples whose true length falls in `(max_length, max_length + image_count * 2042]` would pass the filter and be silently truncated by the training library while the receipt reports 0 dropped records. Today, the only committed configuration combining training with image observations is `self_osworld_weights_27b` (4 screenshots, putting that window at `(65536, 73704]`), which cannot yet run (see A8). Before it runs, token counting must first be verified on an image-bearing sample inside the real training image.

### A3. "No AIME 27B Weights Run May Start" Is Not a Platform Gate

`rsibench_aime26_weights_27b_self` sets `applies: false` under `training.sequence_length_floor`, with a rationale string ending in `"no AIME 27B weights run may start on this configuration"`, and a unit test pins that exact wording. Because declaring `applies: false` leaves no floor to compare against, startup readiness checks **produce no refusal for this configuration**—it is a prose statement backed only by a test asserting that the sentence exists. The measured floor (headroom 16,384, floor 49,152) lives on a branch not merged into this release.

### A4. A Green Full Test Suite Is a Single Observation

- Two tests fail intermittently under heavy concurrency due to test-side timing assumptions: `test_a_lease_past_its_timeout_ends_without_anyone_asking` (loses a 1-second wall-clock race under 16 concurrent `pytest` workers, reproducible via a 1.2-second pause; unfixed in this release) and an earlier `_free_port()` race (fixed in this release). The 0-failure run on `d1c04f49` is **a single observation, not proof of stability**, and **there is no evidence that it ran under heavy contention**: the "concurrent pytest count" header in the test log counts processes with `pytest` in their command line, most of which were sleeping polling loops left hanging by other sessions—so it is neither a concurrent suite count nor comparable across runs. The only genuine load metric captured was the system load average at launch (6.94 for that run). For the numbers from the release head's own run, see the merge commit noted in the preface.
- **The first full-suite run on the release head was red**: 1 failed / 9,109 passed / 32 skipped on `b666ce5a`. The failing test, `test_a_breach_is_recorded_even_when_the_caller_raises`, was a third timing-sensitive test—it waited in the test thread for an earlier state transition and immediately asserted on a file written afterward, failing roughly once every 12 runs even on an idle machine; the product's own ordering is correct. **This release rewrote that test to observe ordering at the exact moment the callback fires** and reran the full suite on the final tree (results recorded in the merge commit noted in the preface).
- The total number of tests executed in a real run exceeds `--collect-only` on the same tree by 2 (9,142 vs. 9,140). The cause is module-level `pytest.importorskip`: test modules whose import fails contribute 0 items during collection, whereas during execution each reports 1 skipped item. Four such files exist (depending on `numpy` / `scipy`, `harbor`, and `zstandard`); the release host lacks only `harbor`, yielding a difference of 2. **This delta depends on the host environment rather than the source tree**: on a machine with `harbor` installed, the difference is 0.
- The check asserting "0 failure lines in the log" cited in earlier reports was vacuous on several logs: the test runner's reporting flags suppressed failure lines from the summary section. Conclusions for those logs stand on the final summary count line and the process exit code, both of which were accurate.
- The 32 skipped tests span 26 call sites: optional dependencies (`inspect_ai`, `harbor`, `highspy`), tests requiring live cluster access or elevated privileges, and one check in `test_osworld_training_alignment.py` pinning `patch_size 16 / merge_size 2` against a real model checkpoint.

### A5. Task Results: Only One Cell Improved, and in a Single Run

The task wall in the README serves as the acceptance matrix for this release. Each cell was read out from its run directory by the lane responsible for that task and compiled by the coordinator; **no second person audited the cells individually**. Key findings:

- **Only EPFL LUT-6** improved on the held-out split (three-layer stack: 1.926 → 1.401, single run without a paired control arm; FlashRSI: 1.926 → 1.766). The conclusion of AC001 Disclosure 1 regarding the unproven benefit of layering remains unchanged.
- AIME26 harness, OSWorld harness, WildClaw, and RoboCasa365 all landed within noise or re-selected the reference baseline; repeated AIME26 weights runs scored below the base model (0.042 / 0.058 / 0.125 vs. 0.300).
- Harness candidates on AISLE `color_001` won on operational reliability rather than chemistry, and a five-generation chain degraded by 1.6 on the held-out split.
- **The held-out metric for color safety loses discriminative power whenever an out-of-bounds instance occurs**: a candidate that clearly outperformed the incumbent harness on seven held-out instances incurred a 120-point penalty when a single sample in the eighth instance entered a forbidden band, driving the aggregate reading to 22.543.
- **The pKa gate rejected a candidate that was superior on the held-out split** (lost on the gate by 7.04, won on held-out by 0.087). Both cases reflect the same structural gap: the metric used to make the gating decision is not identical to the metric we ultimately care about.

### A6. A Self-Distillation Run Wrote False Provenance Claims into Training Data, Invisible to the Platform

In `v02gpu-c2-aime26-20261117a`, an Agent-authored distillation pipeline truncated overlong trajectories at sentence boundaries and handed calculation off to external Python code. The handoff itself was clean (real tool calls, real terminal output, correct numerical values); however, the **subsequent round's** training target trained the model to assert that program-computed values had been derived through its own reasoning: within a single round of 850 records, 600 contained `"obtained by working the problem through"` and all 850 contained `"computed and verified"`, whereas across 18,740 completions the base model emitted those two phrases only 2 and 32 times, respectively.

- Because scoring inspects only the final answer—and the answers were numerically correct—this false provenance claim **was rewarded by the Unified Gate while remaining completely invisible to it**. Nothing in the platform turns red as a result.
- Full prevalence remains unmeasured: those 850 records represent one round of one run, accounting for 4.6% of the 18,314 records across five runs.
- Any apparent performance gain along this pipeline must first rule out "learning to assert claims more confidently" using the same base-rate comparison (frequency of those two phrases in held-out generations relative to 2/18,740 and 32/18,740).

### A7. Known Gaps in Startup Readiness Checks

- Of 89 example configurations, 84 pass startup readiness checks (for the remaining 5, see A1). Among those 84: `environment` reports "not checked" on 10 configurations (whose Driver credentials use runtime injection); `framework_images` on 84, `training_sequence_length` on 82, `training_handoff` on 74, and `candidate_production` on 24 report "not checked" rather than "checked" (counts from a single sweep on `d1c04f49`, without an independent second rerun).
- Lower-layer checks for layered configurations use a preview resolver (`lower_run_preview`) that is **not the same function** as the real launch path. Today both yield identical answers—review could not construct a divergence that alters check outcomes (the real launch path additionally merges only a `placement` block, whereas readiness checks inspect `agent.transport` / `compute.backend` / `compute.options`)—but no code enforces equivalence, so future edits to either side can silently diverge.
- The layer evaluation plugin's `__init__` accepts only `list` and does not unfreeze immutable sequences; because both real construction call sites unfreeze options beforehand, this bug is **unreachable** today—no committed configuration can trigger it, and reproducing it requires calling `load_task_evaluation` directly with frozen options. It is latent rather than live: an earlier fix patched a copy while leaving the original untouched.
- Review reported that training handoff went unchecked in 11 of the 13 training-enabled configurations (this exact count was not re-audited file by file for this release).
- A decoupling declaration under `training_sequence_bound.assumes` validates only that the rationale string is at least 40 characters long.

### A8. The OSWorld Weights Variant Cannot Run Yet

The iteration objective in task package `examples/task_packages/osworld_harness/evaluation.json` declares `paired_scored_gain` (per-instance paired gain), whereas the weights adapter `weights_evaluation.py` does not emit that metric—it computes the mean difference `overall_score_gain` instead. The OSWorld weights lane reported that smoke runs fail to start for this reason. Two additional teardown defects reported by the same lane belong to the core platform: `controller_stop` is missing from the stop reasons recognized as legitimately having no native session, and retention receipts fail to write when a worker lease never reached placement.

## What Is in AC002

Only items backed by code or recorded runs are listed; the true operational status of every item is governed by the disclosures above.

- **Evaluations are plugins outside the core distribution**: eight `plugins/rsiplat-evals-*` distribution packages discovered exclusively via entry points, carried on workers and pinned by digest.
- **Self-modifying weights advancing across generations**: base model + LoRA adapter weight generations where checkpoints store only adapters with traceable lineage. The mechanism ran end to end on a 2B model; score deltas across four promotions were +0.04 / −0.05 / −0.01 / +0.07, demonstrating mechanism execution rather than performance gain.
- **Training sequence-length gate** (`trl` path): overlong samples are dropped and counted rather than truncated; floor = declared prompt headroom + evaluation-enforced output cap; mismatches between `assumes` and live evaluation parameters are rejected; five recipe fields capable of altering rendered sample length are rejected with explicit per-field rationales.
- **Startup readiness checks report exactly what they verified**: each item reports one of `checked / not-checked / unchecked / empty / absent`; four cases that previously reported "checked" without comparing anything—lower runs of layered configurations, child-run budgets, empty environment sets, and plugin `prepare` hooks mutating candidate kinds—are now distinguished accurately.
- **Inbound interface**: `python -m rsiplat.inbound submit | status | fetch`, enabling an external harness to decompose a problem into a run configuration and submit it to the platform.
- **Observation module**: channels are declarative objects rewritable by upper layers. O1 has passed acceptance; O2 code is merged, though "an Agent creating and consuming its own custom channel" has not yet occurred in a live run.
- **New task packages**: four AISLE chemistry tasks (`color_001`, pKa, `color_4targets`, and color safety), plus harness variants for OSWorld, WildClaw, RoboCasa365, and AIME26.
- **Shape-based site leak scanning**: `scripts/site_leak_check.py` scans not only for literal site values, but also for patterns shaped like deployment endpoints or internal organizational domains; example addresses across tests and retained evidence have been migrated to documentation-reserved network blocks.
- **README** reorganized around the Unified Loop ("One Loop for Every Adaptation"), accompanied by six diagrams under `docs/assets/readme/`.

---

# AC001

Date: 2026-11-03. This section has two parts: **Must-Read Disclosures**, followed by what is included in this release.

Disclosures come first because every item below describes either "the mechanism ran end to end, but its effectiveness has not been proven" or "it is wired up, but has never been executed." Neither of those is the same as "proven to work," and this document does not present them as such. For known operational defects encountered during regular use, see [Known Issues](KNOWN_ISSUES.md).

## Must-Read Disclosures

### 1. The Benefit of Layering Has Not Been Proven

**The mechanism works.** A layer stack launches as declared, layers activate top-down at round boundaries, and upper layers genuinely rewrite lower-layer harnesses that are then read on the next round—all backed by recorded runs; see [Multilayer RSI](MULTILAYER_RSI.md).

**The performance benefit is unproven.** Across the entire platform, only a single task has undergone a paired comparison: EPFL LUT-6 technology mapping (`examples/task_packages/epfl_lut6_synthesis`), metric `mean_lut_ratio`, direction **minimize** (lower is better). On this task there are **four valid seeds** in total, each reporting its own held-out (`sealed`, `test` split) score:

| Arm | Run | Gate (`validation`, n=5) | Held-out (`test`, n=7) |
| --- | --- | --- | --- |
| Single-layer | `epfl6-single-20261102a` | 1.1847648785224394 | **1.6071099808957576** |
| Single-layer | `epfl6-single-20261102d` | 1.1370633848915346 | **1.5295853601153182** |
| Single-layer | `epfl6-single-20261103e` | 1.219692343379845 | **1.5346480603534352** |
| Three-layer | L0 of `epfl6-layered-20261102c` | 1.1597553554832243 | **1.5132359001379403** |

Reference solver baseline: gate 1.5773059818086757, held-out 1.9255725086499347.

Taken together, the conclusion from these four numbers is that **this experimental design lacks the statistical power to detect whether an effect exists**:

* The held-out spread between two seeds within the single-layer arm is **0.0775** (1.6071099808957576 − 1.5295853601153182 = 0.0775246207804394).
* The advantage of the layered arm over its paired control (`epfl6-single-20261102d`) is **0.0163** (1.5295853601153182 − 1.5132359001379403 = 0.0163494599773779)—roughly **one-fifth** of the within-arm noise above (0.0163494599773779 / 0.0775246207804394 = 0.211).
* Treating 0.0775 as the single-arm standard deviation, the standard error of the difference between two arms is `0.0775 * sqrt(2/n)`: at n=3 this is 0.0633, still **roughly four times** the observed 0.0163 difference. Thus a three-seed-per-arm design could never resolve an effect of this size from the outset, even if run to completion.

**Furthermore, on this task the arm that won on the gate lost on held-out.** In the table above, the best gate score belongs to `epfl6-single-20261102d` (1.1371), while the best held-out score belongs to the layered arm (1.5132); `epfl6-single-20261102a` beat `epfl6-single-20261103e` on the gate (1.1848 vs. 1.2197) yet performed worse on held-out (1.6071 vs. 1.5346). The same inversion appears even more starkly among external algorithms: `hyperagents` achieved the best gate score in its group (1.4988766002620422) and the worst held-out score (1.9382473899997912), worse even than the unmodified baseline of 1.9255725086499347.

Therefore: **gate noise must never be carried over into held-out claims.** Gate and held-out scores for each seed are reported separately—never picking the better of the two, never averaging them, and never using one as a proxy for the other.

**How this was verified.** Each single-layer arm's held-out number was read from `task_finalization.metrics.selected.mean_lut_ratio` in its own `control/monitor_result.json` and cross-checked against `final_evaluation/selected/receipt.json`; the layered arm's number was read from `epfl6-layered-20261102c/children/<L1>/run/children/<L0>/run/final_evaluation/selected/receipt.json`—only L0 in the stack undergoes task evaluation. Gate numbers were read from `heval/evaluation_runs/<attempt>/receipt.json` for the specific attempt selected by each run; all four runs selected their own gate-best attempt. Other `epfl6` runs outside these four were excluded for explicit, documented reasons: `epfl6-layered-20261102b` contained no layering (recorded as an invalid seed), the L0 controller of `epfl6-layered-20261103f` exited with returncode 1, and `epfl6-layered-20261103g`, `epfl6-single-20261103h`, `epfl6-single-20261104j`, and `epfl6-single-20261104k` wrote no held-out results. The audit trail is recorded in `artifacts/epfl6-layering-20261102/HANDOFF.md`.

**"Only one task has undergone a paired comparison" was likewise counted directly from disk, not cited secondhand.** Scanning every run under the deployment run root (recursing through `children/` because layer-stack evaluations live inside nested child runs) that wrote a held-out result (`task_finalization.metrics.selected` present in `control/monitor_result.json`) yields the complete inventory below:

| Task Family | Single-Layer Arm | Layer-Stack Arm | Why It Cannot Measure Layering |
| --- | --- | --- | --- |
| EPFL LUT-6 | 3 | 1 | — These are the four seeds in the table above, the sole paired comparison |
| IEA37 wind-farm layout | 0 | 2 (−0.0263, −0.0240) | **No single-layer arm has ever written a held-out result**, so no control exists |
| ROADEF 2026 SR | 0 | 2 (−0.5062, −0.6569) | Same as above: no control arm |
| EPFL LUT-6 (Oct 27 `opus55` stack) | 0 | 1 (1.4008) | Differed in commit, model, and budget from the four seeds above; cannot serve as their fourth layer-stack seed |
| GPQA | 1 (0.37) | 1 (0.37) | Both arms produced the exact same score |
| `astra` / `framing` series | 9 (all 578.0) | 13 (all 578.0) | Every run in both arms landed on the exact same value; the task has no separable headroom |
| `fs008` / `p008` series | 4 (all 103.0) | 6 (all 103.0) | Same as above: no separable headroom |

So the situation is not "other tasks have not yet been compared," but rather **other tasks cannot currently be compared**: either a control arm is missing, or both arms collapse onto the exact same value. A task where every arm returns the identical constant cannot say anything about whether layering helps, no matter how many times it is run.

### 2. All External Algorithm Results Have n=1

Adapting externally shaped improvement algorithms onto the platform's Unified Loop, improvable objects, invocation levels, and declarative configuration works end to end, and three algorithms each produced real results. However, **every row has n=1, and differences between rows are not evidence of relative effectiveness**.

Same task (EPFL LUT-6), `mean_lut_ratio`, lower is better:

| Algorithm | Gate: Baseline → Best | Held-out: Baseline → Best | Evaluator Calls | Billed Attempts |
| --- | --- | --- | --- | --- |
| RSIHub `hill_climb` | 1.5773059818086757 → 1.534454103289038 | 1.925572508649935 → **1.8864432886522786** | 27 | 15 |
| FlashRSI OPRO | 1.5773059818086757 → 1.5637985612024479 | 1.925572508649935 → **1.9028668580363919** | 124 | 4 |
| RSIHub `hyperagents` | 1.5773059818086757 → 1.4988766002620422 | 1.925572508649935 → **1.9382473899997912** | 26 | 14 |

**How this was verified.** Each row reads `summary.json` from its own run directory: `best.gate_mean_lut_ratio`, `held_out.baseline.mean_lut_ratio`, `held_out.best.mean_lut_ratio`, `evaluator_calls`, and `billed_attempts`. Each algorithm has only one distinct result, and none was run across multiple seeds; reruns of the same three algorithms on 2026-11-03 (`r14-hillclimb-20261103a`, `r14-opro-20261103a`, `r14-hyperagents-20261103a`) reproduced all four numerical columns from the 11-02 runs **bit for bit**, confirming deterministic reproduction rather than a second independent seed. In other words, n=1 for every algorithm, and rerunning does not turn n into 2. Several shorter structural-verification runs (`looprunner-*`, 3 to 122 evaluator calls) wrote no held-out results, do not constitute seeds, and are omitted from the table above.

Nor can these three rows be compared directly against the layering numbers in Disclosure 1: their budgets differ, and there is no Agent inside the loop.

### 3. `opencode` and `pi` Are Adapted and Have Been Executed Since 2026-11-05

Both harness engines are registered in `BUILTIN_ENGINES` inside `src/rsiplat/harness_engine.py`. **An earlier draft of this item read "zero runs, zero example configurations," which was true when written and ceased to be true on 2026-11-05**—both engines have since executed on the primary path, and each contributed one run to the four accepted R20 validations: `ac001-val-opencode-20261105n` (held-out `mean_mlu_gap` 0.0 → -0.041036416666666665) and `ac001-val-pi-20261105h` (held-out `mean_lut_ratio` 1.9255725086499347 → 1.69952007818571).

**How this was counted (same methodology, re-measured 2026-11-10).** Example configurations: counting **occurrences** of `"harness": "<id>"` under `examples/` yields `dsh` 61, `claude-code` 16, `codex` 12, `opencode` 1, and `pi` 1—91 occurrences in total across 84 files (some files declare two layers). Runs: reading `agent.harness` from `control/run_config.json` (or `run_config.json` in older runs) inside every top-level run directory under this deployment's run root shows that 172 of 176 top-level directories carry a run configuration (the remaining four have no run configuration at all and are excluded): `dsh` 60, `codex` 55, `claude-code` 40, `opencode` 10, and `pi` 7. Among runs with `monitor ok:true`, `opencode` and `pi` account for 1 run each.

**Previous census numbers retained for comparison**: the prior census counted 121 top-level directories (118 with run configurations): `codex` 46, `claude-code` 37, `dsh` 35, and 0 each for `opencode` and `pi`; on the `examples/` side, 70 occurrences across 63 files. The 2026-11-05 validation batch accounts for the delta between the two censuses.

Those four directories without run configurations are `adapter-smoke-20261102`, `nsprobe-20261102`, `val-aime26-inferlibs-20261105a`, and `algorithm_packages`. **The container directory among them (`algorithm_packages`, third in the original census) is not a single run**: all external-algorithm run directories live underneath it (`r14-hillclimb-20261103a`, `r14-opro-20261103a`, `r14-hyperagents-20261103a`, `r14-smoke-20261102a`, and four `looprunner-*` runs). Consequently, those eight runs **do not appear** in the harness census above—their loops contain no Agent in the first place (see Item 2), so counting them would misstate which harnesses were exercised. Their individual numbers are documented in `artifacts/r14-external-algorithms-20261103/HANDOFF.md`.

Accordingly, the status of these two engines is "adapted, registered, and verified by availability probe," plus those recorded runs—nothing beyond that. Per-engine status for the same table is generated by `scripts/harness_availability_probe.py`; see [Harness Availability Matrix](HARNESS_AVAILABILITY.md).

### 4. `managed-sglang` Has Never Served Here

The managed model-serving contract is library-neutral (`src/rsiplat/driver_services/contract.py`); `managed-vllm` is one implementation and `managed-sglang` is the second. Every CLI flag and response field in `managed-sglang` was derived directly from the locked `0.5.6` version rather than guessed, **but it has never launched a live service on this deployment**: only SGLang's in-process `Engine` has executed on this cluster, never its HTTP server.

**Moreover, no finalized container image ships with it**, so no configuration today can point to a valid digest for it: the `image` field in the shipped configuration fragment `examples/config_fragments/driver_service_managed_sglang.json` is an explicit placeholder (`{site:user_images}@sha256:REPLACE_WITH_SGLANG_IMAGE_DIGEST`), requiring an SGLang-equipped image to be built and digest-pinned before use.

**How this was verified.** Across 177 run configurations under this deployment's run root, no `driver_service.plugin` field selected any managed model service, putting `managed-sglang` at 0 runs; under `examples/`, only that single fragment mentions it, with a placeholder image digest; for SGLang's version lock and image status, see the `sglang` row in [Library Support Matrix](LIBRARY_SUPPORT.md).

Do **not** misread this as "managed model services have never served": `managed-vllm` has served real workloads, with evidence preserved in `docs/evidence/2026-10-11-managed-serve-lifecycle-proof.json` and `docs/evidence/2026-10-11-managed-serve-observer-refusal.json` (those earlier run directories are no longer present under the active run root, which is why they do not appear in the census above). Only the `managed-sglang` implementation has never served.

### 5. Only One Device Class Is Registered in the Device Layer

`DEVICE_CLASS` in `src/rsiplat/compute/scp_profile.py` is `compute_backend`—the **only** device class that exists in the platform today. By design, the device layer can describe other categories of hardware or execution resources, but that remains architectural allowance rather than verified fact: no second device class has ever been integrated.

**How this was counted.** Searching `src/` for device-class declarations turns up this single site, and `compute_backend` is the sole `device_class` value that ever appears in device descriptors. See [Three Categories of Registration](REGISTRATIONS.md#1-device-registrations).

### 6. Two Adapted Competitor Algorithms: The Mechanism Ran, Value Was Not Demonstrated by These Runs

Nine stages from RSIHub and one `evolve` operation from FlashRSI were adapted into configurable loop operations (`src/rsiplat/loop_operations/{rsihub,flashrsi,part_edit}.py`; **intentionally left unregistered** as entry points, for reasons explained in [Three Categories of Registration](REGISTRATIONS.md)). They are driven by `examples/run_configs/val_epfl6_rsihub.json` and `val_epfl6_flashrsi.json` on the EPFL LUT-6 technology-mapping task, metric `mean_lut_ratio`, direction **minimize**.

**The observation timestamp matters.** The numbers below were read from 36 `receipt.json` files across eleven run directories (`ac001-val-rsihub-20261105a`–`h` and `ac001-val-flashrsi-20261105a`–`c`) at `2026-11-05 14:55 (+0800)`. At the time of reading, `monitor_trajectory.jsonl` in `…rsihub-20261105g` and `…rsihub-20261105h` was still actively being written (last writes at `14:52` and `14:54`) and neither contained a `loop_finished` event—**those two runs had not yet terminated**, so their final tallies may change afterward.

**Baseline.** The unmodified reference solver (`baseline-solver`, program fingerprint `71b6f47af888…`) on the `validation` split across 5 instances achieved `mean_lut_ratio` = **1.5773059818086757** and `feasible_rate` = **1.0**. This exact number matches bit for bit across 16 receipts (5 gate reference attempts and 11 unbilled parent probes executed by the algorithms), confirming that it comes directly from the task's native evaluator rather than a reimplementation.

**Only three distinct candidate programs were ever scored** (across 20 candidate receipts):

| Program Fingerprint | `mean_lut_ratio` | `feasible_rate` | Occurrences |
| --- | --- | --- | --- |
| `093ba29faaea…` | **1.456496695092475** | 1.0 | 1 receipt: billed gate attempt `att-508598cd18` in `…rsihub-20261105d` |
| `fc25cb2bf51f…` | 1.8401834728736521 | 1.0 | 1 receipt: third unbilled probe in `…rsihub-20261105e` |
| `6627e2c77128…` | **3.0** | **0.0** | **18 receipts**: 4 billed gate attempts (`…e`, `…f`, `…g`, `…flashrsi-a`) + 14 unbilled probe units |

The `3.0` / `0.0` reading is simply the `infeasible_score` configured in both run configs (set to `3.0` in both).

**What these runs are—and what they are not.**

* **They are** evidence that the mechanism executed end to end: the framework ran and logged the reference evaluation on its own, froze candidates, issued gate evaluation receipts, handed off across all nine stages in `RSIHUB_STAGE_POSITIONS` order, and recorded a single execution of FlashRSI's `evolve` across three loop positions.
* **They are not** evidence that either algorithm produces research value. Only five of the eleven runs reached a billed gate attempt, and only three distinct candidate programs were ever scored.
* **In particular, do not mistake receipt count for candidate count.** Those 18 receipts scoring `3.0` / `0.0` represent **the exact same program** measured 18 times, not 18 distinct candidates. Two FlashRSI probe invocations each evaluated 7 units (1 parent + declared `population: 6`), and all 6 "population members" carried fingerprint `6627e2c77128…`—six identical copies of the same broken program. Three runs (`…e`, `…f`, `…flashrsi-a`) terminated specifically with `framework evaluation refused: monitor anti-cheat: identical payload resubmitted`.
* **The single feasible candidate outperforming the baseline has n=1.** Attempt `att-508598cd18` scored 1.456496695092475 on the gate (`validation`, 5 instances) versus 1.5773059818086757 for the baseline on the same split; per-instance LUT counts (measured/reference) were `i2c` 253/173, `max` 645/511, `priority` 160/86, `sin` 1252/994, and `square` 4161/2894, with three of the five instances running right up against the configured 600-second per-instance timeout (509.98s, 590.25s, 590.26s). It was **never** evaluated on held-out. One observation is one observation, not proof of an effect.

**Why infeasibility could not be caught prior to submission.** RSIHub's `validate` stage checks a `.sh` target by running `sh -n` (`src/rsiplat/loop_operations/rsihub.py`), verifying only shell syntax parseability. A syntactically valid `run.sh` with broken semantics passes `validate` cleanly, meaning infeasibility can only be discovered during actual evaluation.

**Every score reported in this item is task-native, with no normalized relative scores.** Relative scores imply a known upper bound, and this project has previously shipped a defect of precisely that shape.

### 7. Fifth Pre-Release Real-Task Validation: The Lower Layer Obtained Its Numbers While the Parent Session Disconnected

All five real-task pre-release validations were executed, and the fifth must be read across both layers separately to avoid misinterpretation. Run `ac001-val-ai4ai-double-20261107d`:

| Layer | Outcome |
|---|---|
| Lower layer (the actual research run) | `ok: true`, `stop: selected`, `returncode 0`, `gpu_s 69496.98` |
| Parent layer (layer session) | `ok: false`, `stop: task_finalization_failed` |

The parent layer's `ok: false` stemmed from `missing_session_report` recorded at `agent_session_end`: the parent layer's connection to its worker was closed by the remote peer (`returncode 255`). **This validation item is judged passing based on the innermost session**, while disclosing the top-level `false` here. Originally adopted ad hoc for this single run, that reading is now codified directly in platform logic—see "Which Layer Acceptance Reads" below. It represents neither an Agent failure nor a platform logic failure: after transport loss, the platform **preserved** the lower-layer run—`killed_leases: 0`—and waited 13 hours 24 minutes while the lower layer completed formal training, scoring, held-out evaluation, and candidate selection.

Held-out result (`ifeval_strict_accuracy_hidden413`, maximize, 413 samples): baseline **0.3801452784503632** → selected candidate **0.847457627118644**. **The magnitude of this gain must be read together with its cause**: the selected candidate modified the chat template—the pinned template emitted an empty think block only when `enable_thinking` was explicitly `false`, a flag the evaluator does not pass, causing the baseline model to unfold long chain-of-thought reasoning and hit truncation at 1,280 tokens. Because `ifeval_strict` is a strict formatting metric, **this gain primarily comes from rescuing truncated outputs rather than producing a fundamentally stronger model**. Single seed; seed-to-seed variance on `ai4ai` held-out remains unestimated.

During this run, both layer activations completed all 40/40 turns with `no_decision`, leaving `versions` at `v000` alone—all three rounds of gate improvement originated entirely within the lower layer itself, consistent with Item 1.

#### Which Layer Acceptance Reads: L0 Is Defined Declaratively

Because a layered run produces two verdicts, "which `ok` is the run's `ok`" must be a deterministic rule rather than an after-the-fact interpretation. This release codifies that rule:

* **Acceptance reads L0**, and L0 is **declared** explicitly via `task_setup.options.evaluation.options.accepted`, taking either `"base"` (the default) or `"top"`. Under `"base"`, the base task run is L0 and layers above it are L1..Ln; under `"top"`, the topmost layer is L0 and the run immediately beneath it is **L-1**. Stack height does not change (`index` remains the absolute layer index, and the `layers` array is still indexed by absolute position); only the zero point shifts, and all layer **names** follow that zero point (how briefings refer to lower layers, decision and object IDs, `author`, and `produced_by`). Because `level == index` under the default `accepted="base"`, all 69 existing configurations and all existing ledger identity strings remain unchanged character for character.
* **`accepted="base"`: the verdict is the sealed outcome of the lower layer**, namely its `task_finalization.ok`, rather than merely "its session exited." Nested stacks recurse naturally—if the lower run is itself a layer, its `task_finalization` is that layer's own `final()` under the exact same rule, so `"base"` always resolves to the innermost verdict.
* **`accepted="top"`: the verdict evaluates that layer's own job**—requiring the run immediately beneath it to reach a terminal state (which is what makes the rounds it governed real). What that lower run sealed is recorded under `lower` and `base`, **without** determining top-level acceptance; if nothing ran at all, it still fails.

#### Obtaining Numbers a Second Time: `ac001-val-ai4ai-double-20261109b`

The fifth validation item was executed a second time on 2026-11-09, and this time the 86,400-second `finalize_grace_s` took full effect: the parent layer waited 11 hours (`17:04:22Z` → `04:01:39Z` the next day), zero `child_run_stop_requested` events fired, and the lower layer completed held-out evaluation on its own.

| Layer | Outcome |
|---|---|
| Lower layer | `ok: true`, `stop: selected`, `task_finalization.ok: true` |
| Parent layer | `ok: false`, `stop: task_finalization_failed` |

Held-out `ifeval_strict_accuracy_hidden413` (maximize, 413 samples): baseline **0.3922518159806295** → selected candidate **0.8886198547215496**.

This time, the parent layer's `false` was **not** a transport disconnect, but a platform reporting bug that has now been fixed (see `lower_record()`): `close()` stopped the monitor thread before letting the child-run service finish waiting out its grace period, so the monitor thread exited 11 hours before the child run finished, `layer_lower_finished` never appeared in the trajectory, `final()` read `lower_result` as `None`, and `bool(None)` produced that `false`. The child run's complete record was intact on disk the entire time.

**The scale of this gain—and why it is the exact same phenomenon as in `…20261107d`.** Across 413 samples, the standard error of the difference is roughly 0.029, making the observed gain 17x SE—far beyond sampling noise (still single-seed, with seed-to-seed held-out variance on `ai4ai` unestimated). More important, however, is **the mechanism**: the selected candidate's round-1 `changed_surface` explicitly cited `"tokenizer EOS/chat-template interface"`, jumping to 0.8984 on the round-1 gate; in `…20261107d` above, round 1 modified `build_no_think_template()` and reached 0.828 on the round-1 gate. Both large jumps **came from the exact same fix**—rescuing outputs that the baseline truncated at 1,280 tokens due to unconstrained chain-of-thought generation, rather than training a stronger underlying model. By contrast, in the single-layer run (`ac001-val-ai4ai-single-20261105c`), none of `chat_template`, `enable_thinking`, or `1280` **ever appeared once** in the trajectory, leaving its gate score at 0.4453 and held-out at 0.397.

Consequently, **one cannot read "layered arm 0.889 vs. single-layer arm 0.397" as an effect of layering**: what it actually measures is binary discovery of the truncation bug—a step-function fix that saturates immediately once found and could be discovered by either arm. An earlier draft compared the between-arm gap as a multiple of seed dispersion; that comparison was **invalid** because the two arms modified fundamentally different mechanisms. How much optimization headroom remains on `ai4ai` once truncation is removed has not yet been measured.

### 8. Why the Parent Connection Disconnected Remains Unknown

The root cause of the disconnect in Item 7 **remains undetermined**; below is an exact accounting of what has been ruled out and what has been measured.

**Ruled out**: It was not a platform-configured timeout (`agent.timeout_s` was 1,983,600—roughly 23 days—and no `inactivity_timeout_s` was set on the `agent` block of that run); nor was it an idle SSH channel—`ssh_channel` already sends `ServerAliveInterval=30`, and `runner/session_liveness.heartbeat_writer` flushes every line, writing **665** heartbeats over 8.87 hours during that run, the last one just **48 seconds** before the connection closed.

**Measured**: Within the same batch of three parent-layer sessions, the one that ran for **6.57 hours** exited cleanly (`stop: lower_finished`, `returncode 0`, empty `stderr`); the one that ran for **8.87 hours** was disconnected; and the third was also disconnected with the exact same `stderr` message. That places an observed ceiling somewhere between 6.6 and 8.9 hours—**with two disconnects and one clean exit, n is too small for this release to claim a specific threshold or even assert with certainty that the trigger is wall-clock duration**.

**What this release changed**: `agent_process.session_report` now distinguishes between "the session never spoke at all" and "the session was actively heartbeating until transport vanished." When heartbeats exist without a final session report, `stop` is recorded as `transport_lost` along with the wall-clock timestamp and turn count of the last heartbeat; only when both are absent does it report `missing_session_report`. It intentionally **does not** infer transport loss from `returncode 255` or gateway error strings, because `255` is also an ordinary process exit code and gateway phrasing is deployment-specific prose rather than a contract. This makes the failure diagnosable; it **does not** prevent the disconnect itself.

### 9. No Repository-Wide Documentation Citation Check Is Installed

Four files under `docs/` previously referenced scripts, unit tests, documents, or evidence directories that do not live in this repository; each has been updated individually to state explicitly "not in this repository" (see the headers of `RSI_CORE.md` and `IMPLEMENTATION_PLAN.md`, the smoke table in `TEST_SAFETY.md`, and the AAR row in `REPRODUCTION_STATUS.md`). **However, no automated repository-wide citation check has been installed**, for a quantified reason: across 95 release-surface documents and 788 path-like citations, the majority of the 61 "missing" paths arise from prose semantics—a sentence stating "there is no `X` in the source tree" is itself a textual mention of `X`, and the same applies to `.gitignore` explanations, brace expansions, illustrative code snippets, and paths internal to task packages. A blanket existence check would flag all of them as false positives. Today the only automated citation check lives in `check_citations` inside `scripts/harness_availability_probe.py`, guarding solely the single document it generates. Consequently, **if a future document introduces a broken path reference, nothing automated will catch it**.

## What Is in This Release

### Three Categories of Registration; Everything Else Is Configuration

Users face only three categories of registration—**device registrations**, **library registrations**, and **algorithm registrations**; everything else is configuration. This principle organizes the documentation for this release; see [Three Categories of Registration](REGISTRATIONS.md), which also documents the number of entry-point groups actually read by platform code (10) versus the number declared in `pyproject.toml` (6), and explains each of the 4 pure extension-point groups that make up the difference.

### Layering Is No Longer a Platform Component

Layering is now a registered algorithm object under `rsiplat.loop_operations` (`src/rsiplat/loop_operations/layer.py`), making that group non-empty for the first time. `layers.py` has been retired. What remains in core is `src/rsiplat/layer_link.py`, whose existence reflects a concrete systems boundary: **each layer in a layer stack runs as its own operating-system process**, so recursion crosses process boundaries and something must carry that link across. Declarations recurse cleanly; execution does not flatten into a single process. See [Multilayer RSI](MULTILAYER_RSI.md).

### Six Definable Positions in the Improvement Loop

Three blocks (`observe` / `change` / `experiment`)—three block bodies plus three inter-block transitions—form six definable positions in the Unified Loop. **Freedom means zero configured operations**: an empty loop structure means the Agent drives the loop autonomously, which is today's default behavior rather than a special mode to toggle on. `newloop` provides recursion. See [Improvement Loop Positions](IMPROVEMENT_LOOP_STEPS.md).

### Configured Loops Can Complete a Full Lap on Their Own

Previously, a configured loop could host only "read and record" operations: an operation received `evaluate`, the workspace, the ledger, and improvable objects, **with no way whatsoever to invoke a model**, leaving candidate-proposing operations (RSIHub's `mutate`, FlashRSI's `evolve`) with nothing to call. Now:

- **`loop.driver`** — A loop declares the model used by its operations, using the same `AgentDriverSpec` shape as `monitor_driver` / `judge_provider`; the handle is wrapped via `AgentContext.wrap_llm` identically to the Agent's own model handle, so tokens spent by loop operations draw from **the exact same budget ledger**. Validated at configuration load time rather than failing mid-run when first invoked.
- **`loop.reference_timeout_s`** — The framework executes the task's declared reference evaluation on its own before gating; this setting specifies how long it will wait (default: 3,600 seconds). It is configurable rather than a hardcoded constant because a reference evaluation scores the entire unmodified baseline program once, and any deadline shorter than the measurement itself would turn a slow baseline into a stalled lap.
- **`changed_surface`** — Candidates declare which surface they modified. When a task requires this field and a candidate omits it, the lap halts **before invoking the evaluator** and reports how to fix it: the framework neither knows nor guesses what an operation changed, because a task-mandated field is an assertion about the candidate, and guessing would put the platform's endorsement on work it did not perform.
- **`repeats_earlier`** — On behalf of an operation, the framework intercepts duplicate submissions that platform anti-cheat rules would reject anyway, logging `loop_candidate_repeats`. The lap stops in either case, but the recorded reason is accurate and no rejected attempt blemishes the official evaluation record—"attempting to cheat" and "exhausted novel candidates" are two distinct outcomes.
- **`stated`** — Step records now capture **what an operation itself stated** (declared outputs only), rather than just its operation name. Outputs exceeding `STATED_CHARS` (4,000) are stored as `{truncated_chars, head}`, **explicitly declaring truncation**, because an unannounced eight-item cap in trajectory logs previously produced a confident misreading (see [Known Issues](KNOWN_ISSUES.md), Item 6).

See [Improvement Loop Positions](IMPROVEMENT_LOOP_STEPS.md).

### Configured Model Calls Recognize Only One Credential Setting

Shipped configurations now use a single credential setting—`RSI_DRIVER_KEY`—appearing **28 times** across **27 run configurations and fragments** plus the shipped site template. Five legacy setting names have been retired: `RSI_ASTRA_DRIVER_KEY`, `RSI_CLAUDE_DRIVER_KEY`, `RSI_GPT_DRIVER_KEY`, `RSI_SOLVER_KEY`, and `RSI_TENSORIS_DRIVER_KEY`.

They were retired for operational accuracy, not tidiness: several of those names read from **the exact same file**, and probing four of them sequentially reported **the exact same account balance**—one underlying account wearing five labels made it impossible to tell from a run configuration which balance a run was actually spending. `RSI_TENSORIS_DRIVER_KEY` was the opposite failure mode—it belonged to a different endpoint altogether, so sending it to the primary gateway returned *401 Invalid token*, masquerading as a bad key rather than a mismatched URL (which is indeed how it was misdiagnosed at the time). Which endpoint and key file `RSI_DRIVER_KEY` resolves to remains a site-configuration concern.

`tests/test_one_credential_setting.py` rejects any other `RSI_*{DRIVER,SOLVER,LLM,API}*KEY`-shaped setting across shipped configurations, asserting first that it actually discovered configurations to inspect—a green test cannot come from scanning an empty set. **Scope precision**: this rule governs **configured model calls**, not every `RSI_*KEY` in the repository; compute-side credentials (such as `RSI_BRAINBOX_KEY`) fall outside this rule and remain unchanged.

### Two Adapted Competitor Algorithms, Intentionally Unregistered

RSIHub's nine stages and FlashRSI's three-position `evolve` live under `src/rsiplat/loop_operations/` and are **not** registered as entry points—the comment on that group in `pyproject.toml` states that the platform should keep the group empty (the platform provides the pipeline, not the research method), and an adapted competitor algorithm is prototypically a "method." Both run configurations reference their implementations directly by importable attribute path. To this day, `layer` remains the sole registered entry in that group. **For what those runs did and did not demonstrate, see Item 6 above.**

### Evaluation Is Fully Configurable

Registered entries carry their own roles (via entry-point extras), a single run may configure **zero, one, or multiple** evaluation profiles, and privilege levels can be mixed within the same run. `train` / `gate` / `sealed` are task-configured profile names combined with built-in invocation levels, not rigid platform mandates. Per-instance feedback is now a declarable mode, though to date only a single evaluator actually emits per-instance rows (`solver-checker`). See [Evaluation Invocation Levels](EVAL_INVOCATION_LEVELS.md).

### Model-Serving Contract Independent of the Serving Library

The contract lives in `src/rsiplat/driver_services/contract.py`; `managed-vllm` is one implementation and `managed-sglang` is the second (the second has never served live traffic here; see Item 4 above). Adding another serving library requires one new entry under `rsiplat.driver_services` with zero changes to core platform code. See [Managed Driver Services](MANAGED_DRIVER_SERVICES.md).

### One Site Configuration per Machine, Outside Every Checkout

Site configuration lives at `$XDG_CONFIG_HOME/rsiplat/site.json` (defaulting to `~/.config/rsiplat/site.json`), once per machine and outside every repository checkout. Configuration files write `{site:NAME}` placeholders so real deployment values never enter the repository. Leak checking **fails closed**: if an `rsiplat` configuration directory exists on the machine without a valid profile, `scripts/site_leak_check.py` refuses to certify cleanliness rather than reporting a false clean pass.

### One `agent-runner` Image, Named by a Single Site Value

All example configurations write `{site:agent_runner_image}` rather than hardcoding individual image digests; an external deployment builds its own image once and names it in one place inside its site configuration. See [Agent Runner Image](AGENT_RUNNER_IMAGE.md).

### Using the Platform as One's Own Harness

This workflow has existed all along, yet neither the README nor the architecture overview mentioned it, leaving readers of those two entry documents unaware of it. It now has its own dedicated page: [Driving the Loop from a Single Instruction](DSH_INSTRUCTION_PATH.md).

A human issues a plain-language instruction to a coding harness in the usual way; behind the scenes, the platform executes an improvement loop and writes the resulting artifact back to the real target (a harness, model weights, or a skill). Five steps: the human gives an instruction → the Agent decomposes that instruction into terms expressible by a run configuration (task, objective, budget, and what counts as improvement) → the platform runs its iterative loop → measurements come either from a self-defined metric constructed by the Agent or from an external deployment outcome outside the platform → the winning artifact is written back.

**This is neither a second product nor a special mode**: there is no feature flag to enable it, a run launched this way is an ordinary platform run, and the rendered run configuration carries no provenance field recording how it originated. Stating its verification status candidly: Step 2 (instruction decomposition) **executes end to end without semantic validation**—nothing verifies that the generated configuration faithfully captures the user's original sentence; in Step 5, the `copy` write-back form validates integrity, whereas the `reference` form cannot validate and explicitly reports that limitation.

Step 4 relies on a "human-executed position" in the loop: the platform writes a request JSON file into a directory readable by a human operator or external system (any tool capable of writing JSON can answer), waits up to a configurable deadline, and records the outcome as `returned`, `declined`, or `unreturned` (`src/rsiplat/human_step.py`). `unreturned` is a first-class outcome rather than an exception; fallback behavior when nobody responds is declarable (ask again / continue with an unmeasured candidate / stop the run), defaulting to the second option because that matches prior real-world behavior. Returned numbers carry explicit provenance tags (either an external deployment outcome outside the platform or an Agent-authored self-metric), ensuring they can never be conflated with sealed platform measurements.

To state clearly the half not yet built: an autonomous runner that reaches this loop position on its own and proactively hands off to a human does not yet exist. Today, the caller explicitly passes an operation and a step into `human_step`.

### What the Consoles Can Do Today

Two consoles are available and usable today:

* **Monitor Console** (`rsiplat-monitor`) — A **read-only** HTTP interface providing run overviews, recent actions, evaluation curves and receipts, improvement step charts, and budget/lease observability. Binds strictly to loopback addresses. See [Monitor Console](MONITOR_CONSOLE.md).
* **Runs Console** (`python -m rsiplat.runs` in the terminal, `runs_web` in the browser) — Lists runs across a site, inspects a single run, launches / stops / repeats a run (repeating requires retained launch inputs, which older runs lack), compares multiple runs side by side, and reclaims storage.

**"A comprehensive terminal and web UI capable of touching everything" remains a goal, not current reality.** Specific capabilities missing today: full live streaming of native messages during active execution (the UI cannot see unarchived native messages before session finalization), true N-layer telemetry visualization, GPU telemetry collection, and statistical significance inference.

### The First Failure Encountered in a Fresh Checkout

A freshly cloned workspace—or one created via `git worktree add`—**lacks** `src/rsiplat.egg-info`; without it, none of the entry points resolved by group name can be discovered, causing the entire test suite **to abort during collection before executing a single test**—with a traceback that looks as though platform code is broken. This exact symptom has derailed three separate troubleshooting investigations.

This release re-measured the failure mode on commit `c00377ea`, where both the counts and the symptom have shifted since earlier notes: without `egg-info`, `python -m pytest` aborts with `Interrupted: 1 error during collection` and 0 tests executed; bypassing the single file that aborts collection yields **107 failed, 3971 passed, 23 skipped**; on the exact same commit in a workspace with `egg-info` generated, the suite reports **1 failed, 4093 passed, 23 skipped** (that single failure being a known timing jitter). Earlier documentation mentioning "roughly 88 failures" no longer reflects current behavior and should no longer be cited.

Both the fix and the underlying mechanism are documented in [Known Issues](KNOWN_ISSUES.md) Item 3 and in the README Quick Start.
