# Plugin References: Configurations Can Specify Where Code Lives

A run selects its compute backend, adapters, task setup, Driver service, and task evaluations by name.
Previously, **a name meant only one thing**: an entry point exposed by an installed Python distribution. As a result, supporting any new library or benchmark required adding another module directly into the platform package — which is how `score_backends/` grew to 36 files housing completely unrelated benchmarks — and using any extension required packaging it as a distribution and baking it into container images first.
(All of those evaluations have since moved out of the core platform into standalone distributions under `plugins/`; see [Evaluation Plugin Groups](EVALUATION_PLUGIN_GROUPS.md) §7.)

Today, a plugin selection entry can state not only a name, but also where its implementation lives:

| Syntax | Meaning |
| --- | --- |
| `harbor-weights` | Installed entry point (**unchanged**; all existing configurations use this form) |
| `harbor = my_dist.harbor:Harbor` | Attribute on any importable Python module |
| `harbor = package:adapters/harbor.py:Harbor` | Single `.py` file bundled inside the task package itself |
| `harbor = package:adapters/harbor:Harbor` | Package directory bundled inside the task package itself (must contain `__init__.py`) |

The left-hand side is the **registered name**, and the rest of the run configuration still refers to the plugin strictly by that name: `compute.backend` must match a name in `plugins.compute`, and adapter names retain the `kind/name` form. The right-hand side specifies **where the code lives**. The `module:attr` syntax follows standard `setuptools` entry-point syntax rather than inventing a new DSL.

The directory form supports multi-file protocols — AIME's evaluation protocol spans 7 files. Relative imports (`from .helper import ...`) work normally inside such directories because the package module is registered in `sys.modules` prior to execution.

## This Grants No Additional Privileges

Code referenced by configuration carries **the exact same trust level** as the configuration file naming it: both are authored by the operator, both are read before the run starts, and neither is written by the Agent. This mechanism merely removes the operational requirement to publish and install a separate distribution package before using task-local plugin code.

What *is* strictly enforced is that a `package:` reference **cannot escape its own task package**:

- It must be a relative path containing no `..` segments and cannot be an absolute path;
- Once resolved together with any intermediate symbolic links, the target path must still reside physically beneath the task package root (so a symlink pointing outside the task package is rejected rather than followed);
- The target must be either a `.py` file or a directory containing `__init__.py`.

When two selection entries point to the same file, that file is imported only once (the synthetic module name is keyed by resolved path), so two adapters living in the same file share module-level state just as they would in a normally installed distribution.

## Task-Setup Evaluation Plugins Defer Resolution by One Step

`ConfiguredTaskSetup` is constructed from **its own options dictionary**, whereas the task package root belongs to **the enclosing run**. Consequently, a `package:` evaluation reference cannot be resolved at `ConfiguredTaskSetup` construction time. Instead, the run invokes `bind_package_root(root)` once before firing any plugin hooks:

- Installed entry-point names or importable `module:attr` attributes -> loaded eagerly at construction time, so misspelled or broken names still fail fast during startup;
- `package:` references -> deferred until `bind_package_root`, which still executes before the Agent starts;
- Accessing `setup.plugin` prior to `bind_package_root` raises an error explicitly rather than silently skipping that plugin's hooks.

Whenever a task setup declares this hook, `multivac_rsi.task_setup.validate_setup` verifies that it is callable.

## Where It Does Not Apply

Evaluation execution on compute workers (`execution.plugins`) accepts **only** `evaluation/<name>` entry points already installed inside the worker container image. Workers do not have the Host-side task package directory mounted, so any plugin name containing `=` in `execution.plugins` is rejected immediately rather than failing later as an unmatched entry point. By contrast, the evaluation adapter selected by an evaluation target does not travel through `execution.plugins`: the controller resolves its `module:attr` reference, the worker registers it under that reference, and the code payload travels by content digest through `execution.runtime_packages`.

## Which Plugins Should Move Further into Task Packages

Evaluations have already been extracted out of the core platform into `plugins/`: 8 distributions, 72 files, and 22077 lines of code (excluding `__init__.py`).
The remaining question is which of those files can move one level further down into an individual task package. That decision cannot be made uniformly: because a `package:` reference **can only point inside its own task package** (intentionally, per the confinement rules above), moving a plugin shared across multiple tasks into any single package would either make it invisible to every other package or require duplicating copies across packages.

Accordingly, we measure before deciding, using two scripts under `scripts/`:

`report_plugin_selection.py` counts **what shipped configurations actually select**. Its unit of measurement is the **benchmark**, not the raw configuration file — a single task package typically names its evaluation plugin across four files of its own, which file-level counting would misreport as "four independent consumers." One benchmark equals either one task package or one standalone run configuration that does not belong to any task package.

| Evaluation Plugin | Task Packages | Run Configs | Classification |
| --- | --- | --- | --- |
| `solver-checker` | **15** | 15 | Platform capability: 5 CPU solver tasks + 10 Few-Shots probes |
| `layer` | 1 | **11** | Platform capability: backbone for hierarchical layered runs |
| `rsibench-gpqa-weights` | 0 | **4** | Platform capability: four GPQA weight-training configurations |
| `checked-plan-harness` | 0 | **4** | Platform capability: harness self-improvement across four AISLE tasks |
| `checked-plan-weights` | 0 | **2** | Platform capability: weight self-improvement on the `color_001` and `pKa` AISLE tasks |
| `harbor-weights` | 1 | **3** | Platform capability: AIME26 weight candidates (4B outer training, two-inference-engine comparison, 27B self-modified adapter) |
| `harbor-harness` | 0 | **2** | Platform capability: Harbor harness candidates (frozen weights, one 4B and one 27B config), sharing its scoring backend with `harbor-weights` |
| `godel-solver` | 1 | 1 | Single benchmark |
| `posttrain-aime-official` | 0 | 1 | Single benchmark |
| `rsibench-gpqa-harness` | 0 | 1 | Single benchmark |
| `aar-sycophancy-native` | 0 | 1 | Single benchmark |
| `ai4ai-dpo-formal` | 0 | 1 | Single benchmark |

`report_benchmark_code.py` traces both the Python import graph and **string module deliveries** (worker-side modules are shipped by module name rather than imported directly on the Host), attributes every file in every distribution under `plugins/` to the evaluations or evaluation adapters that can reach it (treating `lm-eval` and `lm_eval` as identical), and joins the result against the benchmark table above:

| | Files | Lines |
| --- | --- | --- |
| Belongs to a single benchmark; movable into its task package | 36 | **11143** |
| Shared across evaluations or benchmarks; stays in plugin distribution | 69 | 33311 |
| Unreachable from any evaluation, but selected directly by name in config (host binding) | 1 | 7 |
| Unreachable from anything, and unreferenced in `src/`, `plugins/`, or `examples/` | 8 | 3221 |
| Total (excluding 1-line `__init__.py` files) | **114** | **47682** |

**Every one of the 36 movable files (11143 lines) is gated on the same verification requirement**: moving them requires executing a live run of that specific benchmark to prove nothing broke — each carries worker-side components and a self-fingerprint, so even a zero-diff relocation cannot be verified by static code inspection alone. Of those 32 files, 27 files (4680 lines) are benchmark-specific evaluations: `aar-sycophancy-native` (11 files, 2177 lines; requires a judge endpoint plus a reviewed training run), `godel-solver` (6 files, 1221 lines), `osworld-weights` (1 file, 254 lines: `trajectory_seal`), `posttrain-aime-official` (7 files, 696 lines), and `rsibench-gpqa-harness` (2 files, 332 lines). The remaining 5 files (2546 lines) are framework adapters distributed across 5 benchmarks, each currently selected by only one evaluation target; keeping them inside `multivac-rsi-evals-frameworks` is cleaner architecturally, and their appearance in the "movable" bucket is purely an artifact of the single-consumer counting rule. Notably, `solver_checker` — the only evaluation plugin capable of producing real scores on pure CPU — sits squarely in the shared bucket and should not be moved.

**Three unreachable files surfaced as a byproduct of this audit**: `self_rollout` (923 lines, `cua_rollout` task action), `rsibench_gpqa_projection` (271 lines), and `godel_reference_replay` (113 lines) — none of them are reachable from the evaluation entry-point graph across `src/`, `plugins/`, or `examples/`. They are documented here and intentionally left untouched rather than deleted blindly. Meanwhile, the five support modules formerly imported directly by task-package-local code — `leased_command` (166 lines, mu-Bench) along with the shared agentic/container base modules `unit_pool`, `paired_scoring`, `agentic_eval_base`, and `outer_harness_base` — are now all reached directly from their respective plugin evaluation entry points and classified into the shared bucket (alongside `served_weights`) following the extraction of the OSWorld, WildClaw, mu-Bench, and RoboCasa adapters into `plugins/`. Finally, `godel_solver` (7 lines) represents a distinct category: no evaluation imports or ships it, yet `godel_gpqa_drop` selects it directly by name via `score_backend` — a pure import-reachability scan would misclassify it as dead code. Cases like this are why `report_benchmark_code.py` enforces full file-accounting reconciliation: an earlier draft silently accounted for only 34 out of 35 files without raising a warning.

Building the measurement scripts themselves uncovered three subtle bugs, each caught only by manual cross-checking and now documented in comments inside both scripts: first, the configuration scanner initially inspected only the `plugin` key, misreporting three live plugins as unused (driver bounds use `bounds_plugin`, and one shipped configuration is assembled in Python); second, adding missing keys initially overlooked `score_backend`, rendering an entire benchmark binding invisible; third, tracing worker modules by name originally used unanchored substring matching, and because `eval_config.py` happened to contain the quoted literal `"solver_checker"`, nine unrelated evaluations appeared to co-own it. The final list of configuration keys is **enumerated directly from shipped configurations**, not guessed.

`tests/test_plugin_selection.py` pins all of these invariants in CI: zero registered plugins may go unselected (at one point 3 out of 7 entry points pointed to nonexistent modules without anyone noticing), the "shared" set must match the exact list above, every evaluation entry point must load cleanly, and dedicated regression cases cover each of the three measurement bugs described above.

## Code and Tests

- `src/multivac_rsi/plugin_reference.py` — reference syntax, parsing, task-package path confinement, and path-keyed module import.
- `scripts/report_plugin_selection.py`, `scripts/report_benchmark_code.py`, and `tests/test_plugin_selection.py` — 11 tests measuring and pinning what shipped configurations select and which plugin files belong exclusively to a single benchmark.
- `tests/test_plugin_reference.py` — 16 tests covering three task-package escape attempts, a complete run configuration selecting a task-package-bundled compute backend, and end-to-end `bind_package_root` resolution for a task-package-bundled evaluation plugin.
- For overall adapter and framework readiness, see the [Library Support Matrix](LIBRARY_SUPPORT.md).
