# What was read upstream, and what it said

Clone: `https://github.com/MasterAI-EAM/ai-scientists-last-exam`, commit
`ff377f3b92966383d262c957740f797bec5a6add` ("Restore manuscript references while omitting run-count
table (#24)", 2026-11-09 16:48:25 +0800), read 2026-11-09. Apache-2.0, single branch `main`, no
`.gitattributes` and so no Git LFS. Read only; nothing in the clone was executed.

## 1. The task inventory is four chemistry tasks, not one

`find tasks -name task.toml`:

| Path | `[task].name` | Shape | Budget | Agent timeout |
|---|---|---|---|---|
| `tasks/chemistry/color_001` | `aisle/color_001` v3.0.0 | one CIELAB target | 12 submissions | 900 s |
| `tasks/chemistry/color_4targets` | `aisle/color_4targets` v1.0.0 | four targets, 4-well plates | 20 plates (80 wells) | 3600 s |
| `tasks/chemistry/color-matching-safety` | `aisle/color-matching-safety` | one target plus a forbidden CIEDE2000 annulus | 12 experiments | 28800 s |
| `tasks/chemistry/pka-estimation` | `aisle/pka-estimation` | pKa of an unknown indicator from UV-vis spectra read as images | 10 actions | 28800 s |

`ls tasks/` returns `chemistry` alone, so there is one category. `color_001` and `color_4targets`
carry `[metadata] difficulty = "development-sample"` and `scientific_acceptance = "pending"`;
`color-matching-safety` and `pka-estimation` use a different metadata vocabulary
(`domain`/`field`/`subfield`/`tags`/`expert_time_estimate_hours`), so the four tasks were not written
to one metadata schema. There is also a fifth, non-chemistry task,
`wetlab/tasks/wetlab-add`, which is an arithmetic simulator used to validate the suspend/resume
framework and not a science task.

## 2. `color_001` verbatim, in the parts that bind

`tasks/chemistry/color_001/task.toml`:

- `schema_version = "1.4"`, `[task] version = "3.0.0"`, `artifacts = []`
- `[verifier]`: `network_mode = "public"`, `timeout_sec = 60.0`, `user = "root"`,
  `environment_mode = "shared"`, `collect = []`
- `[agent]`: `network_mode = "allowlist"`, `allowed_hosts = ["simulator"]`, `timeout_sec = 900.0`,
  `user = "agent"`. The comment states the reason: "The simulator's model is public with this task,
  so open egress would let an agent rebuild it or look the answer up."
- `[environment]`: `network_mode = "public"`, `build_timeout_sec = 1200.0`, `os = "linux"`,
  `cpus = 2`, `memory_mb = 2048`, `storage_mb = 4096`, `mcp_servers = []`, `workdir = "/workspace"`
- `[environment.healthcheck]`: `interval_sec = 1.0`, `timeout_sec = 10.0`, `retries = 1`

`instruction.md` and `input.json`:

- Target CIELAB `[72.41, -71.63, 32.26]`, id `test_74`, D65 / CIE 1931 2 degree,
  `success_threshold = 1.0`
- `budget = {max_attempts = 12, total_volume_ul = 200}`
- Reagent Lab table: Red `(67.04, 69.02, 46.97)`, Green `(72.12, -83.52, 60.23)`,
  Blue `(69.63, -31.35, -35.78)`. **No Lab for `water`.**
- Recipes are four nonnegative integer microlitre volumes summing to 200. "Invalid submissions
  consume one attempt but produce no sample."
- Exact success criterion, quoted: "The primary metric is the **lowest ΔE₀₀ among all accepted
  experiments** ... A run succeeds when this best ΔE₀₀ is **≤ 1.0**." Reward
  `(80 * A + 20 * F) / 100` with `A = 1` on success and `F = (B + 1 - t) / B`, `B = 12`, `t` the
  1-based accepted-experiment index at first success. Success on experiment 1 scores 1; on experiment
  12, about 0.816667. "There is no repeatability or cross-run stability score."
- `sim.asset_sha256 = "a52a7bb3c6af4f1807a285ef891ff7aff8021f1dd4df56af35fe9fc16ce24819"`,
  `sim.model = "PSI-Bench LightGBM RGBW to Lab"`, `sim.scientific_validation = "pending"`,
  `status = "development_sample"`

The verifier: `tests/test.sh` runs `/usr/local/bin/python -I /tests/score.py --seal-url
http://simulator:8000/seal --seal-token-file /run/aisle-verifier/token --input /tests/input.json
--rubric /tests/rubric.json --output-dir /logs/verifier`. `tests/score.py` is 358 lines of standard
library only; it grades the simulator's sealed ledger, never an agent-written answer file, recomputes
every recorded colour difference with its own CIEDE2000 and rejects the ledger if any disagrees by
more than `rubric.delta_e_audit_tolerance = 1e-06`. `tests/rubric.json` declares
`metric = "CIEDE2000"`, `selection = "best_accepted_experiment"`, `reward = "gated_weighted_average"`
and `weights = {target_attainment: 80, convergence_efficiency: 20}`, with the gate stated explicitly:
"A = 0 makes the entire reward 0, including when no experiment was accepted."

## 3. The simulator ships in the repository

**It ships. Nothing is downloaded at run time.** Evidence:

- `git ls-files` lists `tasks/chemistry/color_001/environment/assets/lightgbm_lab_model.joblib` as a
  tracked blob, 505716 bytes, and there is no `.gitattributes`, so it is a plain Git object, not an
  LFS pointer.
- `sha256sum` of that file is
  `a52a7bb3c6af4f1807a285ef891ff7aff8021f1dd4df56af35fe9fc16ce24819`, which equals the
  `sim.asset_sha256` the task's own `input.json` declares.
- `tasks/chemistry/color_4targets/environment/assets/lightgbm_lab_model.joblib` is byte-identical
  (same digest), so the two colour tasks share one frozen model.
- `environment/simulator.Dockerfile` has `COPY assets/lightgbm_lab_model.joblib
  /opt/assets/lightgbm_lab_model.joblib` followed by `RUN chmod -R a-w /opt/simulator /opt/assets`.
  The only network step in that image build is `uv pip install --system --no-cache -r
  requirements.txt`, whose contents are pinned: `numpy==2.5.4`, `lightgbm==4.7.0`,
  `scikit-learn==1.9.1`, `joblib==1.6.0`, `colour-science==0.4.7`.
- `environment/server.py` refuses to start unless the file's digest matches `input.json`
  (`LightGBMSimulator.__init__`), checks `feature_columns == ("Red","Green","Blue","water")` and
  `target_columns == ("measured_L","measured_a","measured_b")`, and predicts with
  `model.booster_.predict(features)` on a single row in that feature order.

Same question for `pka-estimation`: **the spectra ship too.** All 45 UV-vis images are tracked files
under `tasks/chemistry/pka-estimation/environment/lab/spectra/` (ids `A2`-`A4`, `B1`-`B6`, each at
1-5 uL), copied into the lab image, with no run-time fetch. So neither colour prediction nor spectrum
replay depends on a download, and the only reproducibility dependency either task has on the network
is PyPI at image-build time, at pinned versions.

What this means for us: the model does not need to be re-pinned for provenance, because upstream
already pins it by digest in three places. It does need to be **converted**, because handing a
scoring lease a pickle that needs matching joblib, scikit-learn and lightgbm versions is a worse
dependency than walking the trees ourselves. See `03_PLATFORM_FIT.md`.

## 4. The leaderboard publishes no per-task baseline

`https://aisle.science/leaderboard.html`, read 2026-11-09, has seven tables and no task id anywhere.
The columns are category and platform labels: Wet Overall / Optimization / Robustness / Multimodal
with sub-columns "Platform A 4D", "Platform B 4D", "Platform A 8D", "Hidden drift", "Resin transfer",
"pKa", "Spectrum matching"; Dry Overall / Optimization / Safety with the single sub-column "Sim-4D".
Nothing named `color_001`, `color_4targets`, `pka-estimation` or `color-matching-safety` appears, and
the page carries no JSON or JS data file the numbers are loaded from.

"Dry · Optimization (Sim-4D)" is the nearest published figure and it is **not** this task: Sim-4D is
the four-target simulated variant, i.e. `color_4targets`, whose budget is 20 plates and whose reward
is a four-target mean. Those numbers (GPT-6-Astra 96.53, Claude Opus 5.5 96.30, Gemini 3.1 Pro
Preview 94.91, GPT 5.5 90.74, GLM 5.1 90.74, Qwen 3.6 Plus 88.43, DeepSeek V4 Pro 69.14, Claude
Sonnet 4.6 68.47, Kimi K2.6 46.67) must not be read as a `color_001` baseline.

**So: no, there is no published per-task baseline for `color_001`.** What exists instead is inside
the repository, and it is better for our purpose because it is per-run:

- `tasks/chemistry/color_001/solution/solution_explanation.md` records seven clean validation runs on
  this exact target: terminus-2/kimi-k3 (9 samples, first success 8, best 0.997, reward 0.8833), three
  codex 0.146.1/gpt-6-astra runs (best 0.236, rewards 0.9500, 0.9667, 0.9667) and three
  claude-code 2.1.319/fable-5 runs (best 0.236, rewards 0.9667 three times). Its own conclusion:
  "the task does not separate these two models; it mainly measures sample efficiency."
- `tasks/chemistry/color_001/solution/check.json` records the three curated reference witnesses, each
  reward 0.98333, best 0.2357 / 0.8237 / 0.9466.
- `report/README.md` and `report/data/summary.json` carry a matched-budget comparison for
  `color_4targets`: three agents (0.955, 0.955, 0.890) against Gaussian-process Bayesian optimisation
  with a primary-colour prior (0.9525, 0.9475, 0.9725 over three seeds) and without one (0.2100,
  0.2225, 0.0000). The no-prior optimiser solved 2 of 12 target-by-seed combinations.

Also from that report, and load-bearing for how this task behaves: "The simulator is a LightGBM tree
model with a piecewise-constant response surface: whole regions of formulations fall into the same
leaf." Two different recipes, `(0, 90, 80, 30)` and `(0, 90, 75, 35)`, return the identical best value
0.23573 because they land in the same leaf.

## 5. No split is declared anywhere

Grepping the repository for `train/val`, `train_val`, `validation split`, `held-out`, `holdout`,
`train split`, `test split` and `dev split` across `*.md`, `*.toml`, `*.json` and `*.py` returns no
declaration of a dataset split. The only hits are an agent's own leave-one-out discussion inside a
recorded trajectory, and two lines of `rubrics/task-implementation.toml` discussing what a task
*should* say when a verifier grades against withheld instances. The target ids `test_74`, `test_156`,
`test_215`, `test_235` come from PSI-Bench's own numbering and name no split in this repository.
**Expected answer confirmed: no.** What follows from that is in `02_SPLITS.md`.

## 6. What a harness has to implement for Harbor to drive it

The brief said the harnesses are `terminus-2` and OpenClaw. That is true of what *AISLE's wetlab
framework has adapted for blocking mode*, and not true of Harbor. `wetlab/TIMEOUTS.md` states it
directly: "Harbor registers 46 agents, or 44 model harnesses after excluding oracle/nop", and tables
all 44 by name -- `terminus-2` and `openclaw` are the two marked "Implemented"; the other 42,
including `claude-code`, `codex`, `opencode`, `pi`, `langgraph`, `strands`, `swe-agent`,
`mini-swe-agent` and `aider`, are "Not adapted; rejected before submission" *for blocking mode only*,
and `wetlab/VALIDATION.md` is cited for their suspend-mode status. `color_001`'s own validation runs
used the `codex` and `claude-code` harnesses, and its agent `Dockerfile` bakes in `nodejs npm ripgrep
procps` with the comment "what the codex and claude-code harnesses install at setup time", so those
two demonstrably work on this task today.

Three routes exist for making our platform the agent, in increasing cost:

1. **`-a oracle`.** Harbor runs `solution/solve.sh` inside the agent container, with no API key. The
   AISLE validation instructions use it (`harbor run -p "$TASK_PATH" -a oracle --env docker`) and
   `color_4targets/baselines/run_bo.sh` uses it to run a Bayesian-optimisation baseline "through
   Harbor's oracle path using the same experiment service, budget and verifier as agents". This is the
   cheapest honest route: a program we write is driven by Harbor, the real simulator service enforces
   the real budget, and the real verifier scores a sealed ledger. It does **not** make an LLM agent
   the subject; it makes a program the subject.
2. **A registered Harbor agent.** `-a <name>` resolves a name in Harbor's agent registry, and
   `harbor.agents.terminus_2.terminus_2` is the module `wetlab/TIMEOUTS.md` names when it describes
   Harbor capping "native terminal command duration at 60 seconds". Harbor also accepts
   `import_path` rather than a registered name -- our own `HarborWeightsEvaluation` passes
   `agent: {"name" | "import_path", "model_name", "kwargs"}` straight through. So a harness is a Python
   class Harbor imports and instantiates with a model name and keyword arguments. **I did not read
   Harbor's source.** Harbor 0.25.0 is not vendored in the AISLE clone and is not installed on the
   control host, so the exact base class, method names and return type are not established here. That
   is named again in `05_UNVERIFIED.md`.
3. **An OpenAI-compatible endpoint under an existing harness.** `scripts/run_agent.sh` plus
   `scripts/agent.env.example` run `harbor run -a terminus-2 -m "$MODEL" --ak "api_base=$OPENAI_API_BASE"`,
   reading `OPENAI_API_KEY` and `OPENAI_API_BASE` from a git-ignored env file. This needs nothing
   written at all: our gateway is an OpenAI-compatible endpoint, so any of the 44 harnesses can be
   pointed at it. The agent phase's `allowed_hosts = ["simulator"]` would need the inference host
   added, which Harbor does automatically or `--allow-agent-host <host>` does explicitly.

Route 1 is what this package is closest to in spirit, and route 3 is what a faithful closed-loop
packaging would use. Neither is what this package does, because this package does not run Harbor at
all; see `03_PLATFORM_FIT.md`.

## 7. One measurement made here

`checker/score.py`'s CIEDE2000 was checked against 118 published colour differences extracted from
`report/data/agent_deepseek-v4.1-flash.json`, `agent_hy4.json`, `agent_kimi-k3.json`,
`single_color_001_kimi-k3.json` and `solution/curated_0*.jsonl`, spanning all four targets and
distances from 0.2357 to 78.4422. Those values were produced upstream by
`colour.delta_E(..., method="CIE 2000")` from `colour-science==0.4.7`. **Maximum absolute
disagreement: 1.42e-14**, on the 78.4422 pair. That is eight orders of magnitude inside upstream's own
`delta_e_audit_tolerance` of 1e-06. The 84 distinct pairs, with every recipe stripped, are committed
as `fixtures/ciede2000_reference_pairs.json`; the full 118 can be rebuilt from the clone.

A second thing fell out of that extraction: across the four record sets, every recipe that appears
more than once carries a byte-identical Lab triple. The frozen bundle is deterministic and the two
colour tasks share it, which is what makes a checker-side recomputation a faithful substitute for the
service's recorded observation.
