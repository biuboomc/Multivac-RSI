# Delivery State: Adapted Libraries per Contract and Remaining Blockers

Updated: 2026-11-04. This document reports only measured numbers, and every number points to its evidence.
For overall goals and acceptance criteria, see [Platform Delivery Goal](PLATFORM_DELIVERY_GOAL.md);
for per-library status, see [Library Support Matrix](LIBRARY_SUPPORT.md).

## 1. Adapted libraries per contract

Added 2026-11-10: the scoring path of `swebench` now has an adapter (`multivac_rsi_evals_frameworks.swebench:SwebenchAdapter`, registered in the default evaluation registry under the name `swebench`), so run configurations can select it by name. It adapts **scoring** only: producing logs requires containers, which is the run's job; turning logs into numbers is this library's job. Ground-truth grading keys (`FAIL_TO_PASS` / `PASS_TO_PASS`) are loaded exclusively from the dataset or a designated local copy, **never from the candidate**—otherwise the candidate would be grading itself.

"Adapted" means **platform adapter code exists and a run configuration can select it by name**—that is, its status falls into one of
`adapter_unverified`, `smoke_verified`, or `implemented`
(`multivac_rsi.library_catalog.CLAIMS_CODE`; `tests/test_library_catalog.py`
enforces that entry points for all three states actually resolve).

| Contract | Adapted | Registered in contract |
| --- | --- | --- |
| Training | **13** | 13 |
| Inference | **10** | 10 |
| Evaluation | **23** | 24 |
| Performance (via evaluation contract) | **2** | 2 |
| Total | **48** | 49 |

Training has all 13 libraries `implemented` (`llamafactory`, `ms_swift`, `trl`, `axolotl`, `unsloth`, `verl`, `dare`, `openrlhf`, `roll`, `slime`, `nemo_rl`, `megatron_lm`, `litgpt`), inference and online serving have all 10 `implemented` (`vllm_batch`, `sglang`, `lmdeploy`, `mlx_lm`, `tgi`, `llama_cpp`, `tensorrt_llm`, `ollama`, `triton_server`, `ray_serve`), the two performance libraries are `genai_perf` and `guidellm` (routed through the evaluation contract because the object under test is the deployment itself rather than a scoring endpoint), and evaluation comprises 11 `implemented` libraries (`aar_sycophancy`, `ai4ai_formal`, `checked_plan_harness`, `godel_host_eval`, `harbor`, `layer`, `posttrain_aime2025`, `rsibench_gpqa_heval`, `script_judge`, `solver_checker`, `vlmevalkit`) plus 12 `smoke_verified` libraries (`browsergym`, `deepeval`, `evalscope`, `inspect_ai`, `lighteval`, `lm_eval_harness`, `lmms_eval`, `opencompass`, `promptfoo`, `ragas`, `swebench`, `tau_bench`).

`ms_swift`, `sglang`, and `lmdeploy` were written on 2026-11-02 and all three ran against a real model on the same day:
the exact same Qwen3-4B-Instruct-2507 checkpoint (8,060,896,487 bytes, sha256 `2c2a34fc`), a single H200 GPU,
and the platform's own lease / restricted-transfer / exec / release path. Both inference adapters ran 8 cases each with 146 prompt tokens,
producing 144 and 155 completion tokens respectively, with all eight answers correct; `ms_swift` ran six steps and collected
a 5,898,240-parameter rank-8 LoRA inside `checkpoint-6`. Receipts live in `artifacts/adapter-smoke/`,
so all three are now `smoke_verified`. (An earlier draft of this paragraph stated that "none of them had ever run against a real model because GPU jobs
failed to schedule"—that reflected the state earlier on 2026-11-02 before the scheduling issue was diagnosed:
those three jobs had submitted `gpu=0` to the GPU pool, and the GPU pool rejects `gpu=0`.)

`trl` was written on 2026-11-04. Prior to the successful run it took three measurements to isolate the cause, and the first two pointed to overly broad conclusions:
first, the 2026-10-31 image derived from `python:3.12-slim` was rejected with
`cannot resolve physical worker interpreter`, and because that base image contained no `openssh` package at all, that appeared to be the culprit;
next, on the same CPU pool, a GPU-base-derived image **with** `openssh` installed failed one step earlier in the very same resolution path;
finally, measurement revealed the actual cause: in the `rjob` backend, `namespace` and `ssh_namespace` are independent, and this site profile's
`rjob_ssh_namespace` is not the CPU pool's namespace—so submitting a job to the CPU pool and addressing the pod via the site's SSH namespace
could never connect over SSH. Switching to the GPU pool allowed the exact same image to succeed end-to-end. We record this because each of the first two hypotheses looked conclusive on its own,
and one of them ("images built by `prepare` cannot be leased") would have falsely written off twelve CPU images at once.

On the same day, five more training libraries received pushed images (`megatron_lm`, `litgpt`, `verl`, `openrlhf`, and `unsloth`;
digests and probed versions are recorded in
[`evidence/2026-11-04-training-images-pushed.json`](evidence/2026-11-04-training-images-pushed.json)),
advancing them from `library_locked` to `image_prepared` while still awaiting adapters at that point.
Re-resolution for `megatron_lm`, `litgpt`, and `verl` reproduced the exact `requirements_sha256` from the 2026-10-31 locks,
whereas `openrlhf` and `unsloth` did not: wheel counts matched (16 and 17), but digests differed,
indicating that at least one transitive dependency shifted during those two weeks—and because the 2026-10-31 wheelhouse was not retained, the exact wheel cannot be diffed.

`deepeval` was the fourth adapter written that day, initially landing at `adapter_unverified`: adapter code existed, run configurations could select it by name,
and contract validation passed (29 tests), yet it had not run against a judge endpoint—and what was missing was not code:
those 66 wheels target `cp312`, whereas the control node runs Python 3.10. That smoke run was completed on 2026-11-04,
advancing `deepeval` to `smoke_verified`. The missing step was precisely *where* execution runs:
`CommandEvaluationAdapter.score` spawns the evaluator as a local subprocess, so **the adapter process itself** must run inside the container image
rather than dispatching a remote worker—one CPU lease (`gpu=0`, 4 CPUs),
the `deepeval` 4.3.2 image, Python 3.12.14, 23.7 seconds exit 0, job
`adpsmoke-deepeval-20261104-115903-11aa49`. Execution went through the run configuration's own resolution path
(`default_evaluation_registry()` followed by `evaluation_adapter_from_config`), using the configured reasoning endpoint as the judge model
with `max_tokens` set to 8192. Across two cases—one on-topic answer and one off-topic—`AnswerRelevancyMetric`
returned `1.0` and `0.0`, each with reasoning, reproducing the exact separation from the manual 10-31 library-lock run.
What it does not prove: one metric and two cases prove that the adapter drives the library and judge model end-to-end,
not that any full benchmark has been measured. The receipt is in `artifacts/adapter-smoke/deepeval.json`.
**This execution shape is reusable**: real results for `evalscope`, `lighteval`, `opencompass`, `ragas`, and `tau_bench`
are likewise measured against an OpenAI-compatible endpoint, so they require the same inexpensive CPU lease
rather than a GPU (see [Library Support Matrix](LIBRARY_SUPPORT.md)).

`lmms_eval` was the fifth adapter written on 2026-11-04 and succeeded on the same day, reaching `smoke_verified`:
implemented at `multivac_rsi_evals_frameworks.lmms_eval:LmmsEvalAdapter`, selectable by name in run configurations,
with 35 contract tests against a stub placed on the worker `PYTHONPATH`.
It is **not** a subclass of the text-harness bridge because the `lmms-eval` 0.7.4 CLI differs in five breaking ways,
each read directly from the wheel rather than assumed from sibling bridges: `--model_args` / `--gen_kwargs` take comma-separated
`key=value` pairs rather than JSON; `--apply_chat_template` is `store_true` and accepts no template name;
there is no `--samples` flag; and aggregated output lands at `<output_path>/<model_name_sanitized>/<datetime>_results.json`,
where both path segments are coined internally by the library so the text-harness `results*.json` glob matches nothing.
Running against the real library on an H200 **reproduced the exact library-lock number**:
40 of the 3088 AI2D test questions, `exact_match` 0.825, `stderr` 0.0608, 41.2 seconds exit 0, job
`adpsmoke-lmms-eval-20261104-124140-ef93a9`. Whereas the library-lock run invoked the CLI manually, this run went through
`default_evaluation_registry()` plus `evaluation_adapter_from_config`, reading scores directly from `lmms-eval`'s own aggregated output file
rather than recomputing them on the platform side. Dataset assets had to be re-fetched first because the copy used during library locking had been garbage-collected;
the two AI2D shards came back at 62,292,686 and 77,173,738 bytes, matching the byte counts recorded in the library lock and confirming identical data.

**Three defects were caught only by this live run**—contract tests could not catch any of them because the stub neither imports tasks nor loads checkpoints.
The cheapest defect was caught by a `gpu=0` probe before touching a GPU: the final line of `qwen2_5_vl.__init__`
is `assert kwargs == {}`, so every key in `model_args` must be an explicitly declared parameter,
and `dtype` is not one of them. The first H200 attempt was spent on a path mismatch: the staged task recorded shard paths as seen from the build host
rather than from inside the lease, causing the library to fail deep inside dataset downloading with
`tenacity.RetryError[... FileNotFoundError]` without naming a single path. The third defect was in the adapter itself:
task-source hashing originally hashed everything under `include_path`, but `lmms-eval` imports the task's `utils.py` directly from that directory,
causing CPython to write `__pycache__` there mid-run—whereupon the adapter rejected the very run it had just launched
as task-source drift when nothing had drifted. `task_source_digest()` now hashes only human-authored source files and skips bytecode artifacts.

What it does not prove: 40 of 3088 questions, 1 of the 58 task groups shipped in the wheel, and installation via the egress proxy
rather than an offline hash-locked wheelhouse—offline hash-locked installation had already been proven during library locking.

`ragas` was the sixth adapter, also completed on 2026-11-04, **passing on the very first run**—because the CPU lease shape had already been settled
for `deepeval` and this bridge was built directly to that template. One CPU lease (`gpu=0`, 4 CPUs),
Python 3.12.14, 16.8 seconds exit 0, job `adpsmoke-ragas-20261104-130455-5afef8`,
reproducing the library lock's exact pair of numbers: `1.0` for the grounded response and `0.0` for the response with a fabricated date and city.

**Its relationship to `deepeval` is worth stating explicitly**, as the first concrete proof that this execution shape transfers cleanly across libraries.
Two of `deepeval`'s three rejection rules carried over unchanged: any `api_key` inside `target` is rejected immediately (since `target` is persisted into
the run directory), and both the threshold and the judge model's `model`/`base_url`/`provider` enter the protocol fingerprint
(shifting the threshold shifts which answers pass, and scores from one judge model are not interchangeable with another's).
**The third rule is inverted**, representing the sole genuine contract difference between the two bridges: `deepeval` rejects metrics requiring retrieved context
as belonging to a separate input contract, whereas for `Faithfulness` that input contract **is** the metric—so
`retrieved_contexts` is required rather than forbidden, and any case lacking non-empty context is rejected
because faithfulness measured against thin air is not a score. Each case has shape
`{id, user_input, response, retrieved_contexts}`.

Two facts read directly from the wheel rather than guessed from sibling adapters: `Faithfulness.ascore` is a coroutine with no synchronous wrapper,
so the worker drives it via `asyncio.run` and reads `MetricResult.value`; and the judge LLM is constructed via
`ragas.llms.base.llm_factory(model, provider=..., client=AsyncOpenAI(...))`.
One operational requirement worth knowing before blaming low scores: the judge model must reliably produce structured output, because `Faithfulness`
decomposes each response into atomic statements and runs NLI over every statement—a model that cannot produce structured output crashes inside the library rather than scoring poorly.
`langchain-community` probed at `0.3.31`, and that pin is load-bearing: `0.4.2` installs cleanly,
after which `import ragas.evaluation` immediately raises `ModuleNotFoundError` on `langchain_community.chat_models.vertexai`—the worker's built-in dependency check exists specifically to catch such image drift.

What it does not prove: one metric, two cases, and zero metrics requiring embeddings,
because the configured endpoint has not yet been required to serve an embedding model.

`evalscope` was the eighth adapter on 2026-11-04, reaching `smoke_verified`, and is **the only adapter so far to overturn a conclusion recorded in the library lock**:
the library lock recorded `eval_type: "server"` for `evalscope` 1.14.1, a value that does not exist in 1.14.1 at all.
The endpoint member of `evalscope.constants.EvalType` is `openai_api`, and the validation error prints all twelve legal values—so
the library lock's observation that "1.14.1 loudly rejects an invalid value and names the valid choices" was completely true (that error message is how we recovered it),
but the value recorded in the lock note was wrong. Using the same CPU lease shape as `deepeval` (`gpu=0`, 4 CPUs, `evalscope` 1.14.1 image,
Python 3.12.14, 5.3 seconds exit 0, job `adpsmoke-evalscope-20261104-134027-9643da`),
three `general_qa` items ran against the configured endpoint and returned **the exact metric nominated by the library itself in `primary_metric_identity`**,
Rouge-L recall, reading `0.3333`.

This live run also uncovered two defects in the adapter itself, both fixed and guarded by dedicated cases among its 48 tests:

First, **thirteen metrics collapsed into one**. `schema_version: 2` reports are self-describing
(`metrics[].identity`, nested `categories[].subsets[]`, and a top-level
`primary_metric_identity`), and in a `general_qa` report thirteen metrics share only two
`identity.name` values (`bleu` and `rouge`), differing exclusively in `identity.dimensions`.
The initial adapter walked the report generically and keyed metrics by `name` alone, collapsing all thirteen onto the single key
`general_qa.example` so whichever metric happened to be written last became the score—the `0.4667` it originally reported
was Rouge-L F1 by pure coincidence. Reading the declared schema structure and naming each metric by its full identity expanded
that single key into 18 distinct keys and aligned the headline score with the library's own `primary_metric_identity`.

Second, **a clean `0.0` was actually an uncomputed metric**. BLEU in `general_qa` calls NLTK,
and NLTK's `punkt_tab` resource attempts a lazy download on first use. Inside an offline container image every lookup raises an exception;
`evalscope` records the exception in each sample's `metric_errors`, assigns zero to that sample,
and aggregates them into a spotless `0.0`—leaving **nothing** in the summary report to distinguish a broken metric from a model genuinely scoring zero.
The adapter now inspects per-sample reviews, strips any metric with library-recorded errors out of `metrics`,
and records the failed metric names and affected sample counts under `metadata.metric_errors`. When an auxiliary metric fails this way, it is logged and scoring proceeds;
when the **primary metric** fails this way, the run is rejected outright because no valid score exists. Hence this receipt reports 18 metrics and no `bleu`.

API key handling also differs from `deepeval` in a subtle way worth noting: `evalscope`'s OpenAI-compatible model adapter writes
`api_key or os.environ.get('EVALSCOPE_API_KEY')`, which looks like an environment-variable fallback,
except `TaskConfig.api_key` defaults to `SecretStr('EMPTY')` whose `get_secret_value()` returns the truthy string
`"EMPTY"`, winning the `or` expression and rendering the environment variable dead by default.
Only passing an **empty** `--api-key` reopens the environment-variable branch. The bridge therefore always passes an empty `--api-key`
and exports `EVALSCOPE_API_KEY` into the subprocess environment from the configured variable name:
the secret never appears in `argv` and never enters the `target` serialized to the run directory,
while any `api_key` present in `target` is rejected immediately. The receipt is in `artifacts/adapter-smoke/evalscope.json`.

What it does not prove: three open-ended QA items are noise rather than a benchmark measurement—an earlier run with the identical configuration scored `0.6667` on the exact same three prompts,
because the endpoint serves a reasoning model answering free-form questions while Rouge scores surface lexical overlap.
This run proves that the adapter drives the library and extracts its declared metrics accurately, not that a 3-item Rouge reading is statistically stable.
None of `evalscope`'s built-in benchmark datasets were exercised; judge-based benchmarks are rejected explicitly,
as is `use_cache` (which replays a prior output directory without querying the model, measuring nothing).

**Adapter count is no longer bounded by pre-installed distributions.** Since 2026-10-31, a selection entry can specify not only a registered name
but also where its code lives, including `.py` files or module directories shipped inside a task package (see [Plugin References](PLUGIN_REFERENCES.md)).
`tests/test_packaged_adapters.py` verifies this across the real validators of all three contracts:
task-packaged trainers and inferencers can be selected by name and pass contract validation,
missing a required contract method triggers rejection, and a task-packaged plugin can shadow a built-in name.
Consequently, **there is no upper bound on the number of adapters accepted by the three contracts**; the 31 counted at that milestone simply reflected adapters already authored in-tree—30 at `implemented` or `smoke_verified` and 1 at `adapter_unverified`.

`vlmevalkit` represents a distinct case worth detailing on its own: **the adapter was completed and 48 tests passed, yet at that stage it had not been driven live,
leaving it at `adapter_unverified` rather than `smoke_verified`.** Originally this row's recorded blocker was judge-model policy
("scoring MMBench with it requires a judge model, a dependency the platform has not yet decided whether to accept");
on 2026-11-04 that decision was made: use a reachable OpenAI-compatible judge endpoint, accept LLM-judged MMBench scores,
and include the judge model in the protocol fingerprint (because the judge model co-determines the score—the library's own
`judge_util.warn_if_judge_model_changed` warns specifically about this). That is exactly what the adapter implements,
so **the originally recorded policy blocker no longer blocks anything**.

What actually blocked a live smoke run was **infrastructure, not the judge model.** Among all evaluation libraries, `vlmevalkit` was the only one without a pushed container image
(absent from the 17 images pushed on 10-31), and nothing from its earlier library-lock run survived on storage—none of
the 73 hash-locked wheels, `requirements.lock`, `Qwen2.5-VL-3B-Instruct` weights, the MMBench TSV,
or the saved predictions from job `libgpu-vlmevalkit-20261101-172322` remained.
All that remained were the source tree `source/code/vlmevalkit-e6fcedaf` and the two lock **input** configurations.
Running it live therefore required re-solving the lock through the egress proxy, building and pushing a container image,
re-pulling ~7 GB of model weights through the `mihomo` relay (since the standard platform proxy cannot reach `huggingface.co`), fetching the TSV from a mirror,
and acquiring a GPU lease—roughly a full day of logistics rather than an hour, and the sole GPU-bound item among those eleven rows.

Two library-specific behaviors are pinned directly in the adapter and covered by tests. First, `exact_matching` is rejected outright:
on multiple-choice benchmarks it writes an empty accuracy table by design (during library locking it produced an 18-byte header-only `acc.csv`,
because only 3 out of 300 model predictions consisted of a bare single option letter), and no fallback can salvage a score from it—it is not
"a cheaper approximation of the same score," it is "no score at all." Second, **an unreachable judge model silently degrades to that exact same empty table**:
after constructing the judge wrapper, `evaluate_heuristic` checks `model.working()`; when false, it emits `warnings.warn`,
sets `model` to `None`, and still exits 0—worse, `name_str` is computed **before** the fallback,
so output filenames still carry the name of a judge model that never ran. The bridge detects and rejects that warning from the library output,
and independently rejects any accuracy table containing zero data rows.

One reusable operational shortcut for future work: `run.py` accepts `--mode eval` and `--reuse`, meaning **re-scoring existing predictions requires no GPU at all**.
Had the predictions from the lock run been retained, verifying this row would have taken a single cheap CPU lease. Because they were purged, the shortcut was unavailable—but
anyone picking up `vlmevalkit` work should check for saved predictions first.

`opencompass` and `tau_bench` were the ninth and tenth adapters on 2026-11-04, both `smoke_verified`,
and both **reproduced their library-lock numbers identically**: `opencompass` scored `100.00` on the same five arithmetic problems
(31.9 seconds, job `adpsmoke-opencompass-20261104-142344-92f08e`),
and `tau_bench` achieved an environment reward of `1.0` over a 24-turn trajectory on `retail` task 0
(52.4 seconds, job `adpsmoke-tau-bench-20261104-143044-a674a0`).

Each of the two involved a structural constraint that could not be solved by writing just another `CommandEvaluationAdapter`.

**`opencompass` takes a Python configuration module, and that Python file is not ordinary Python.** Its CLI accepts only a Python
config module, while its sole model CLI shorthand targets local Hugging Face checkpoints—offering
no CLI flag to point at an OpenAI-compatible HTTP endpoint, so endpoint evaluation mandates generating a `.py` config file.
Interpolating configuration strings into Python source turns data into executable code, so our first draft generated a static Python config that opened a JSON sidecar—which
`mmengine` immediately rejected: `Config.fromfile` **parses** the AST in lazy-import mode rather than executing Python normally,
and `Config._get_base_modules` rejects any `with` statement whose context manager is anything other than `read_base`.
In other words, an `opencompass` config file **cannot open files**. Instead, configuration data enters as **a pure JSON literal**:
a JSON document restricted to `str`/`int`/`float`/`list`/`dict` is simultaneously a valid Python literal expression,
and JSON string escaping guarantees no string value can break out of its quotes. Rather than trusting that argument on faith,
every render passes the generated source through `ast.parse`, recovers the literal via `ast.literal_eval` to verify exact equality against the input spec,
and rejects `bool` and `None` values upfront (since JSON serializes them as `true`/`false`/`null`, which are invalid Python literals).
A test feeds an adversarial prompt attempting quote breakout followed by `os.system(...)`, confirming it remains inert data.
Additionally, `opencompass`'s `--work-dir` is **not** where summary files live: `main.py` appends a wall-clock timestamp directory
and the summarizer appends a second timestamp layer beneath it, so the summary must be located by directory search—raising
an error if more than one summary matches rather than guessing one.

**`tau_bench` lets the environment itself compute the score.** Whereas other bridges ask a library to grade model outputs, `tau_bench` orchestrates a full multi-turn conversation—with
the served model acting as both agent and simulated user—after which its simulated environment diffs the agent's database mutations against the task's
ground truth to emit a scalar reward. The platform **neither computes, scales, nor post-processes** that reward, and the receipt includes an explicit field stating so.
Two hard wheel realities shaped the bridge: first, the published wheel **ships no CLI whatsoever** (no console script,
no `__main__.py`, the packaged `run.py` contains neither `argparse` nor a `__main__` guard,
and the repository's top-level `run.py` was excluded from the wheel), exposing only `run(config: RunConfig)`—so
the bridge invokes it via a fixed Python driver script owned by the platform, following the same principle as `opencompass`:
zero values from `target` ever become Python source code.

The second hard reality was paid for during the first smoke run: when `tau_bench.run` constructs its checkpoint filename,
the agent model name is stripped via `split('/')[-1]`, whereas `user_model` is interpolated **verbatim**.
Our first attempt passed LiteLLM-style `openai/deepseek-v4.1-flash`, injecting an unexpected path separator into the filename
while the library only ran `os.makedirs(log_dir)` on the parent directory—so after the full 24-turn dialogue completed and the environment finished scoring,
saving the checkpoint raised `FileNotFoundError` and discarded the entire run. Inspecting the library source settled the intended calling convention: both agent and simulated user call
`litellm.completion(model=self.model, custom_llm_provider=self.provider, ...)`,
passing the provider through its dedicated parameter while keeping model names slash-free. The adapter now rejects any model name containing `/` upfront
with an explicit explanation—before spending an entire multi-turn trajectory.

## 2. Another 0 libraries: locked, with real results, no adapter yet

`library_locked` means a hash-complete offline lock exists, the library installs cleanly into a digest-pinned base image via
`pip install --no-index --require-hashes`, **and an actual run produced a real numerical result**—not
merely "it imports."

| Contract | `library_locked` |
| --- | --- |
| Total | **0** |

Wheel counts, base-image digests, lockfile SHA-256 digests, measured numbers, and **what remained missing at lock time** for every library
are recorded item by item in [`evidence/2026-10-31-library-locks.json`](evidence/2026-10-31-library-locks.json).

## 3. How much evaluation plugin code belongs to a single benchmark

Zero evaluations live inside the core platform: GPQA, AIME, Harbor, AAR, `ai4ai`, solver checkers, and framework adapters all live in their own plugin distributions under `plugins/`,
discovered exclusively via Python entry points ([Evaluation Plugin Groups](EVALUATION_PLUGIN_GROUPS.md) §7).
`scripts/report_benchmark_code.py` traces both the Python import graph and string-dispatched module names (since worker-side modules are shipped by name),
attributing every file across those plugin distributions to the evaluation plugins that can reach it and joining that set against what shipped configurations actually select:

| | Files | Lines |
| --- | --- | --- |
| Belongs to a single benchmark; movable into its task package | 36 | **11143** |
| Shared across evaluations or benchmarks; stays in plugin distribution | 69 | 33311 |
| Unreachable from any evaluation, but selected directly by name in configuration (host binding) | 1 | 7 |
| Unreachable from anything, and unreferenced across `src/`, `plugins/`, and `examples/` | 8 | 3221 |
| Total (excluding 1-line `__init__.py` files) | **114** | **47682** |

Among the 36 files and 11143 lines in the "movable" bucket, 5 files totaling 2546 lines (each currently selected by a single benchmark target) are general framework adapters
that properly belong in `multivac-rsi-evals-frameworks`; the remaining 31 files totaling 8597 lines
are benchmark-specific code (including the 254-line `trajectory_seal` for `osworld-weights`), and relocating each requires a live verification run of that benchmark.
The 69 shared files fall into several groups (including the four extracted plugin distributions under `plugins/` for OSWorld, WildClaw, mu-Bench, and RoboCasa along with their shared support bases): `solver_checker*` (reachable from two evaluations),
seven `ai4ai*` files (2 configurations), five `harbor*` files (two evaluations), `rsibench_gpqa_*` and `gpqa`,
`plan_harness*` (`checked-plan-harness`, 4 AISLE configurations),
`plan_weights*` together with `served_weights` used to launch candidate servers (`checked-plan-weights`, two self-modifying weight configurations `color_001` and `pKa`),
`dsh_harness_worker` and
`harness_session_evidence` (`multivac-rsi-evals-harness-support`, shared by both `rsibench-gpqa-harness` and
`checked-plan-harness`), plus `registrations`, `lm_eval_harness`, and
`lmms_eval` in the frameworks distribution—reusable plugin capabilities selected by name across tasks rather than hardcoded task configs.
The reporting script self-reconciles: bucketed file counts and line counts must sum exactly to the directory totals, added after an earlier version silently accounted for only 34 of 35 files without warning.
Methodology and earlier attribution misses are documented in [Plugin References](PLUGIN_REFERENCES.md).

## 4. What blocks the remaining items

**Needs a container image push** (`prepare` completes build + push + probe in a single step):

- Completed portion: on 2026-10-31 all 17 of those libraries received digest-pinned images, reaching `image_prepared`. Images were pushed to
  the operator's registry namespace (the same registry hosting worker images) rather than a shared public project registry. Every image digest, lockfile
  SHA-256, and distribution version probed directly from the pushed image is recorded entry by entry in
  [`evidence/2026-10-31-framework-images-pushed.json`](evidence/2026-10-31-framework-images-pushed.json).
  Fourteen of those 17 were built, pushed, and probed in one shot by `prepare`; the remaining 3 (`deepspeed`, `browsergym`, and `ollama`)
  require non-pip system components—`g++` + `libgomp1`, Chromium system libraries plus the browser binary itself, and a 1.5 GB
  server binary—so they were built separately, pushed by digest, and verified via
  `ExistingFrameworkImageSpec` (`kind: "prebuilt"`), following the procedure documented in
  [Library Support Matrix](LIBRARY_SUPPORT.md#building-images-with-non-pip-components).
  Those three additionally executed real workloads inside their pushed digests, giving them one layer stronger evidence than the other fourteen.
  Reaching `image_prepared`, however, does not make a library selectable by a run. Every single one of the 17 image records in that receipt carries the identical `not_yet` string
  `"no platform adapter: no entry point, so a run configuration cannot select it by name"`,
  and the receipt's own `read_carefully.an_image_is_not_an_adapter` note states that claim across **all** entries.
  **That was a point-in-time statement when the images were pushed on 2026-10-31, not a statement about the catalog today**.
  It is now superseded for **14** entries: `browsergym`, `deepeval`, `evalscope`, `genai_perf`, `guidellm`, `lighteval`, `llama_cpp`, `mlx_lm`, `ollama`, `opencompass`, `ragas`, `swebench`, `tau_bench`, `trl`—all of which now expose entry points selectable by name in run configurations.
  Receipts are immutable historical evidence and are never edited retroactively; live status is authoritative only in the `status` field of `multivac_rsi.library_catalog`.
  Of those 17 receipt entries, **14** now have adapter code and **3** do not yet;
  `tests/test_library_catalog.py::test_the_document_does_not_repeat_the_receipts_blanket_adapter_claim`
  fails whenever those two counts change without updating this paragraph—recomputing both integers dynamically from the receipt and live catalog rather than matching static text.
  Both the counts and the sorted ID list in the two sentences above are generated from the receipt and catalog by `scripts/sync_library_docs.py`,
  just like the two summary tables, so do not edit them by hand: `--check` will flag any discrepancy.

  A receipt's `not_yet` field works this way in general: it records what was missing on the day the receipt was minted, not what is missing today.
  What remains missing today is governed by `status` in the catalog—which is why guards such as `test_a_pushed_image_is_not_still_listed_as_missing`
  exist, after an earlier library-coverage audit misclassified seven rows by treating a historical receipt's `not_yet` note as current status.
- `triton_server` still requires a base image that already ships Triton Server: `tritonserver` on PyPI is merely Python bindings for the
  in-process API, so `import tritonserver` immediately fails with `ImportError: libtritonserver.so`;
  the actual server runtime is NVIDIA's C++ shared library shipped inside NVIDIA NGC containers and absent from every Python package index. That leaves it one step behind the three prebuilt images above—all
  three of which had already produced real workload results prior to image packaging, whereas `tritonserver` cannot even be imported standalone.
- That same prebuilt-image workflow also covers 3 libraries absent from PyPI (`promptfoo` requires `npm`,
  while `agentbench` and `tau_bench` are distributed via GitHub).

**Needs a GPU**:

- Advancing 18 libraries from `library_locked` / `descriptor_only` / `adapter_unverified` to `smoke_verified` (3 of which already have adapters and lack only a live GPU run)—installing
  cleanly is not equivalent to running cleanly: a training framework must complete a step and an inference engine must actually load weights.
- Relocating the 3368 benchmark-specific lines tracked earlier across four GPU-bound benchmarks (`aar-sycophancy-native`: 10 files, 1922 lines;
  `godel-solver`: 4 files, 793 lines; `posttrain-aime-official`: 5 files, 419 lines;
  `rsibench-gpqa-harness`: 1 file, 211 lines), each requiring a live run of its own benchmark to prove nothing broke
  (each ships worker-side modules and self-fingerprinting where reading a diff is insufficient), and all four require GPUs.
  The sole CPU-only evaluator, `solver_checker`, sits squarely in the shared bucket (selected by 16 task packages and 26 run configurations) and should remain there.
- Final acceptance runs for the five research reproductions (see [REPRODUCTION_STATUS.md](REPRODUCTION_STATUS.md)).

**Needs an operator command**:

- `/tmp` on the control node is a 7 GiB `tmpfs` with ~255,000 inodes exhausted by leftover `/tmp/pytest-of-account` trees from repeated test runs.
  Inode exhaustion prevents `tests/test_child_runs.py` from creating its control UNIX domain socket
  (the fixture rightly uses `/tmp` because UNIX socket paths have strict length limits). Cleanup: `rm -rf /tmp/pytest-of-account`.
- `python -m multivac_rsi.storage reclaim` has never been executed with `--apply`.
- Five other push-capable checkouts lack the pre-push git hook, and their `HEAD` commits still carry 358–612 files containing site-specific values;
  install via `cd <checkout> && scripts/install_git_hooks.sh` (see [Deployment Guide](DEPLOYMENT_GUIDE.md) §3.1).

## 5. Training bootstrap updated on 2026-11-19 (once, for two reasons): training plans retained before the change cannot be read back

`TrainingPlan.executor_sha256` is the SHA-256 digest of the full `TRAINING_BOOTSTRAP` source (`src/multivac_rsi/training.py`).
That bootstrap script is **a single framework-agnostic program** executed by every training adapter's worker unit. Any edit to it—no
matter how small or which adapter motivated it—changes that digest, causing `TrainingPlan.from_dict` to reject every plan retained **prior to the edit**
with `retained training executor differs`.

This is by design: the digest exists specifically so that a retained plan is never silently replayed under an executor program it was not verified against. We record its
operational consequences here because they affect live recovery workflows rather than abstract theory.

- **What changed (two changes batched into a single commit)**:
  1. Split `expand` inside the bootstrap into `expand` and `expand_env`, restricting in-string substring replacement of path bindings
     exclusively to **`PYTHONPATH`** (`SUBSTRING_ENV`), which is a colon-delimited path list where platform directories must be prepended
     ahead of configuration-supplied paths. Everywhere else—including all other environment variables—substitution occurs **only on exact whole-string match**: `{output}` inside a recipe prompt
     template is a format placeholder rather than a filesystem path, `argv` elements may contain inline Python code or JSON payloads, and arbitrary environment
     variables may carry curly braces for the exact same reason. Scoping substring expansion to `PYTHONPATH` by variable name avoids reintroducing the original bug
     (rewriting literal text that happened to match a placeholder) across arbitrary environment variables.
  2. Added a **sequence-length pre-scan**: when a `TrainingPlan` declares `length_filter`, the bootstrap measures the token count of every dataset row before launching the trainer—using the unit's own
     tokenizer and chat template (plus the image processor for multimodal rows)—**dropping and counting** rows that exceed
     `max_length` rather than letting the trainer truncate them. Truncation slices off the tail of the sequence—the very completion tokens the model is supposed to learn—while
     cross-entropy loss over the truncated prefix looks indistinguishable from healthy training loss, raising zero warnings. If the dropped fraction exceeds
     `max_dropped_fraction` (**which has no default and must be explicitly declared in configuration**, see below), the job **fails loudly**
     rather than training on a silently shrunken dataset.
     Drop counts are recorded in the job's `state.json` (`data_length_filter`), and `LENGTH_FILTER_SOURCE` is embedded into `TRAINING_BOOTSTRAP` as a JSON literal
     so `executor_sha256` covers the exact pre-scan code executed on the worker.
  Both changes were **deliberately landed together**: shifting `executor_sha256` once invalidates prior retained plans once; landing them separately would have invalidated retained plans twice.
  The concrete trigger for change 2 was the OSWorld weights lane, whose recipe configured `max_length: 4096` while a single
  1920×1080 desktop screenshot consumes 2042 visual tokens and each step sends up to four screenshots.
- **The filtered dataset copy preserves directory topology**: one output file per input file, keeping identical filenames.
  When `datasets.load_dataset` loads a directory, it **infers dataset splits from filenames inside that directory**, so concatenating surviving rows into a single file
  would collapse `train.jsonl` + `validation.jsonl` into a single `train` split containing
  the held-out validation rows—and would do so **only when at least one row was dropped**, making the bug maximally elusive. A filter
  introduced to prevent silent sequence truncation must never cause a run to train on its own validation split.
  Files whose rows are all dropped are omitted rather than written empty (an empty file would be parsed as an empty split) and are listed under
  `emptied_files` in `length_filter.json`; `filtered_files` records surviving row counts per file; and `filtered_sha256` hashes
  both the filenames and contents of rewritten data files **plus the directory membership of carried-over entries** (`carried_over`)—because the digest summarizes
  "the directory the trainer will actually read," and omitting carried-over entries would make the digest narrower than what the trainer sees. Carried-over entries are symlinked rather than copied because their bytes belong to the upstream frozen dataset input
  already pinned by the input digest; hashing **membership** (which entries were linked over) verifies directory completeness
  without re-hashing gigabytes of intentionally uncopied image trees. File discovery uses top-level `iterdir`, matching the exact file set inspected during pre-lease preflight by `trl._data_files`
  and read by `load_dataset`—whereas `rglob` would scan nested files the trainer never reads.
- **Defect found during the 2026-11-20 audit: under the actually pinned `transformers` v5 version, the filter was a complete no-op.**
  The text-only branch of `Measure.conversation` called
  `apply_chat_template(messages, tokenize=True, ...)` **without passing `return_dict`**, then passed the return value
  to `flat()`. For any non-list/tuple object, `flat()` called `list(ids)`—and calling `list()` on a Python mapping yields
  **its keys**. In `transformers` 5, `apply_chat_template` returns a `BatchEncoding` mapping by default, so **every single text row measured as exactly 2 tokens**
  (`"input_ids"` and `"attention_mask"`) regardless of true length: zero rows were ever dropped, `count: 0` was recorded,
  and the receipt **affirmatively certified that every row had been measured and fit within `max_length`**. That is worse than an absent guard—it attested
  that guarding succeeded when no measurement had occurred.
  This bug survived initial testing because **the version pinned in production container images differed from the version installed on the development host**: three committed TRL lanes pin
  `transformers` 5.2.0 or 5.22.1 (while the TRL adapter config in `rsibench_aime26_weights_27b_self` omitted a version pin altogether,
  inheriting whatever was in the image), whereas local development and unit tests ran on host `transformers` 4.55.4 where
  `return_dict` defaults to `False` and returns a plain `list[int]`—making the bug **impossible to trigger locally**. Both unit-test stubs likewise returned
  plain lists, matching the developer workstation rather than any production container image.
  Three-part fix: first, the text branch explicitly passes `return_dict=True` and indexes `["input_ids"]` (so return-value handling is governed by our code
  rather than installed library defaults); second, `flat()` explicitly rejects `Mapping` instances instead of iterating over them (callers must select the intended key,
  since a dictionary carrying both `input_ids` and `attention_mask` has no unambiguous flattening); and third, every row measurement is checked against a **derived sanity lower bound**—a
  non-empty row cannot tokenize into fewer than a minimum number of tokens, below which the reading reflects a broken measurement
  rather than a short sample and is rejected immediately. Crucially, this lower bound is **derived from first principles, not guessed**: an initial draft guessed 64 characters per
  token, whereupon the target checkpoint compressed 10,000 spaces into 79 tokens (126.6 characters per token), falsely rejecting legitimate data containing long
  whitespace runs (indented code blocks, aligned ASCII tables, accessibility trees). The true mathematical ceiling that no tokenizer merge rule can beat is **the byte length of the longest entry in the vocabulary**—since
  byte-level BPE tokens of length N cover at most N UTF-8 bytes and hence at most N characters—multiplied by a factor of 2 for safety margin (catching degenerate constant readings like "2 tokens for every row" works identically at 2×,
  whereas hugging the theoretical boundary tightly risks false rejections across minor vocabulary-reporting quirks).
  **Multimodal rows also include per-image token floors**: `text_chars` rightly counts 0 text characters for an image block,
  so an OSWorld sample with 8 characters of prompt text plus three 1080p screenshots would have a text-only lower bound of 1 token—allowing a broken processor returning 2 tokens per row
  to slip straight past the guard on **the exact workload the filter was built to protect**. Because each image occupies its own visual token span, the sanity floor adds a per-image term
  derived from the processor's declared minimum pixel budget
  (`min_pixels // (patch_size² × merge_size²)`), falling back to `2` when processor attributes cannot be introspected (every image occupies at least one content
  token plus one boundary delimiter). Test stubs were updated to return mappings matching **the pinned production version**,
  so any regression back to counting mapping keys will immediately fail `test_a_mapping_return_is_measured_by_its_ids_and_not_its_keys`.
  **General lesson: whenever a dependency is version-pinned in execution images, test stubs must model the pinned version's contract, never whatever happens to be installed on the control workstation.**
- **Drop thresholds are enforced per source file as well as globally, because each file represents a split.** Previously `fraction = dropped / total` was computed only across the entire
  dataset: if `train.jsonl` had 2 rows that were both over-length while `validation.jsonl` had 30 valid rows, the global drop rate of `1/16` stayed below standard thresholds
  and passed—leaving only `validation.jsonl` in the filtered directory while the `train` split named by `dataset_train_split` in the recipe
  **no longer existed**. Both aggregate and per-file drop fractions are now checked, rejecting if either exceeds `max_dropped_fraction`,
  with `dropped_per_file` and `dropped_fraction_per_file` recorded in the receipt.
- **Non-data entries in the dataset directory are carried over into the filtered directory.** Because rebinding points the trainer at `FILTERED_DIR`, anything omitted from `FILTERED_DIR`
  ceases to exist from the trainer's perspective—a multimodal dataset containing `train.jsonl` + `images/` trained fine when zero rows were dropped,
  but dropping even a single row rebound the dataset path to a directory lacking `images/`, breaking relative image paths. Non-data entries are now symlinked by name into `FILTERED_DIR`
  (avoiding copying large image directories read inside the same worker container), and `carried_over` records every linked entry.
- **Two settings no longer carry implicit defaults and must be stated explicitly in configuration.** First, `max_length`: previously, omitting `max_length` disabled the length filter so
  `SFTTrainer`'s internal default took over—describing a **silently truncating** training job, the exact failure mode this filter exists to prevent,
  meaning the configuration most in need of protection bypassed the guard completely. Omitting `max_length` is now rejected at config load time.
  Second, `max_dropped_fraction`: `0.0` (fail the job if even a single sample exceeds `max_length`) and a positive fraction (drop, record counts, and train on the remainder)
  are two distinct scientific policies, neither of which the platform can guess on the user's behalf; an implicit `0.0` default **silently chose "fail" across every committed lane**
  even where operators intended "drop and count." Omitting `max_dropped_fraction` is now rejected.
  All three committed TRL configurations (`aisle_color_001_self_weights`, `rsibench_aime26_weights_27b_self`,
  and the TRL alternative in `val_gpqa_two_training_libraries`) now explicitly specify `"max_dropped_fraction": 0.0`—**preserving
  their exact prior effective behavior one explicit key at a time**, turning implicit inheritance into an auditable declaration. Any lane wanting
  drop-and-count semantics simply sets its chosen threshold; the OSWorld weights lane sets `0.5` on its branch.
- **Keeping `/max_length` mutable: an audit suggested forbidding it; we deliberately allow it and record why.** `max_length` is a training hyperparameter,
  not an evaluation metric; if an agent raises `max_length`, it trains a model over longer contexts and pays the corresponding VRAM cost,
  while the pre-scan filter measures against the newly requested `max_length`—which is **the right behavior**, preserving the invariant that
  zero training samples are truncated at the actual training sequence length. Self-grading hazards arise only when a candidate can relax the standard by which a conclusion is trusted, whereas full auditability is already preserved here:
  `max_length` in the filter receipt records the exact length used during measurement alongside the drop counts
  (pinned by `test_the_pre_scan_measures_this_dataset_on_the_lease_and_drops_nothing`).
  Any reviewer can see immediately if the bound was raised without having to assume it stayed fixed. Forbidding agent raises to `/max_length` would be a policy restriction rather than a bug fix and can be added if explicitly requested.
- **Why zero downstream checks caught the single-file split-collapse bug originally**—worth recording because its general pattern matters beyond this fix.
  The bootstrap rebound the dataset input to a **constant directory path** (`FILTERED_DIR`) rather than `filtered_path` from the note,
  so before and after the fix the trainer received a valid directory—except originally that directory contained a single merged `data.jsonl` file,
  which `datasets.load_dataset` happily parsed as a single `train` split containing both training and held-out validation rows.
  **No downstream layer had any opportunity to object**: the path was a valid directory, dataset loading succeeded, training loss converged cleanly, evaluation produced a score,
  and the process exited 0. The general principle is: **any defect mediated by silent structural reinterpretation (a multi-split directory collapsed into one split,
  a filename convention interpreted semantically) is completely invisible to every downstream check**, because every layer receives a well-formed object
  with nothing syntactically malformed. "Rebinding a constant directory" looked clean at the call site, and that apparent cleanliness is precisely
  how the bug hid; correctness actually lived upstream in **writing one output file per source file**, not at the rebinding line.
  This warning is also documented directly beside the rebinding lines in `training.py` for the next reader who thinks that block looks simple.
- **A receipt field describing a different object than what execution actually bound is itself a receipt defect.** Prior to the fix, `filtered_path`
  pointed to the merged file while execution actually bound its parent directory—two distinct filesystem objects. `filtered_path` now records the directory itself, matching the rebinding.
  This is more than cosmetic: every field in an evidence receipt must truthfully explain why an outcome occurred, which a mispointed path cannot do.
- **Malformed `max_length` declarations fail at configuration load time**: if `max_length` is present in a recipe but is not a positive integer
  (in JSON, `65536.0` is a valid number but not a valid integer sequence length), `TrlSftAdapter._length_filter` raises
  `TrainingInputError`. Previously, non-integer values silently yielded "no filter installed and zero warnings," leaving samples unmeasured
  while the trainer truncated at its internal default—landing in the exact state the filter exists to forbid, via a configuration that **appeared at a glance
  to have bounded its sequence length**. Omitting `max_length` altogether at the low-level helper returns `None` rather than guessing `SFTTrainer`'s default
  (while high-level config validation rejects missing `max_length` as noted above).
- **Recovered jobs preserve their filter counts**: `validate_retained_snapshots` restores `data_length_filter` from `state.json` back into
  the entry's `data_filter` attribute. Without that restoration step, querying a recovered job via `train.status` reported no `data_length_filter`,
  and the next `_persist` call **permanently overwrote and erased** the field still sitting in `state.json`—the exact same state-clobbering pattern previously fixed on the `collected` path, one layer higher.
- **Unreadable filter notes surface explicitly rather than disappearing**: when a plan declared `length_filter` yet `length_filter.json` cannot be read back,
  `TrainService._length_filter_note` returns `{'unreadable': ..., 'note_path': ...}` instead of `None`. It does not retroactively fail a completed training run—the note
  is evidentiary metadata about the dataset rather than a pass/fail gate on weight artifacts—so the read failure is recorded directly in the receipt slot where counts would appear.
- **Blast radius of the digest change**: every training adapter, not just `trl`—retained plans for `trl`, `ms_swift`, `python_method`, `self_lora`,
  and `pinned_program` are all rejected identically; in-flight jobs and terminal jobs alike; and both `research_recovery` paths alike.
- **Unaffected**: runs resumed from their own launch snapshot, because a launch snapshot bundles the exact `TRAINING_BOOTSTRAP` from launch time so its digest remains self-consistent.
- **Why we did not fork a separate bootstrap purely for `trl`**: doing so would break the invariant that every training adapter's worker executes the exact same verified bootstrap program—the
  foundational premise that gives `executor_sha256` its meaning.

### Lower bound on training sequence length: prompt headroom + output cap

Design decision on 2026-11-19 (revised): a training sample's `max_length` must accommodate **the prompt an evaluation may send to the model**
plus **the completion budget the evaluation allows the model to generate**. **Not the serving context window**—`max_context` caps cumulative multi-turn conversation history,
whereas an individual SFT sample consists of one prompt context plus one target assistant response; moreover, a 27B model cannot be trained at `131072` tokens on a single H200 (logits alone require
40–80 GiB), so anchoring the floor to `max_context` would impose a bound impossible to satisfy on the target hardware.

**Configuration schema**. Both quantities are declared **inside the `evaluation` block alongside `options`**, rather than nested inside `options`:

```json
"evaluation": {
  "plugin": "...",
  "options": { ... },
  "training_sequence_bound": {
    "prompt_headroom_tokens": 8192,
    "output_cap_tokens": 32768
  }
}
```

Why alongside `options` rather than inside it: `load_task_evaluation` unpacks `options` as **keyword arguments** directly into each evaluation plugin's factory
(`factory(**dict(options))`), so placing `training_sequence_bound` inside `options` would force **every** evaluation plugin constructor to accept it.
That is exactly how the first prototype crashed—`PlanHarnessEvaluation.__init__() got an unexpected keyword argument
'training_sequence_bound'`. `_keys(evaluation, ("plugin", "options",
"training_sequence_bound"), "evaluation")` in `configured.py` permits it solely at that sibling position, rejecting misplaced declarations at config parse time
rather than waiting until controller startup.

- `prompt_headroom_tokens`: **required**. How many tokens the prompt portion of a training sample may occupy. The platform cannot derive this automatically.
- `assumes`: **optional, but expected whenever the declared bound depends on runtime evaluation parameters**. Shaped like
  `{"model_max_tokens": 8192, "history_steps": 3}` (keys support dotted paths such as `proxy.fixed.max_tokens`),
  verified against the evaluation's **effective** option values at resolution time; any mismatch or missing field fails immediately.
- `output_cap_tokens`: **specified only when the evaluation itself declares no completion cap**. The platform prefers reading the cap directly from **the actual field enforced by the evaluation at runtime**,
  and rejects immediately if both are present and disagree—otherwise a hand-typed number could sit there **unread by any execution code**,
  recreating the very drift this check was built to prevent (an early draft read `serve.context` while the AIME lane actually enforced
  `proxy.max_context`, so adding a dummy `serve.context` just to appease validation would have introduced a dead number).

Fields actually enforced at runtime across active evaluations:

| Evaluation | Field | Enforcing code |
|---|---|---|
| AISLE | `candidate_transport.options.max_output_tokens` | `declared-api-limits` constructs `DeclaredApiBound` from it and rejects requests exceeding the allowance |
| `harbor` (AIME lane) | `proxy.fixed.max_tokens` | `token_sampling_proxy` computes acceptable prompt length as `max_context - fixed.max_tokens` |
| OSWorld | `model_max_tokens` | `unit_loop` passes `max_tokens=int(request["model_max_tokens"])` on every action-generation call |

When multiple completion caps are declared across layers, the minimum governs: whichever downstream boundary sits tightest will reject any completion exceeding that minimum.

**Headroom and output cap are not independent variables—which is why `assumes` exists**. In multi-step evaluations where prompt history embeds prior assistant completions,
a sample's true floor is not a sum of two freely decoupled constants. In OSWorld, the true single-step token floor is
`harness + (history_steps + 1) * screenshot_tokens + (history_steps + 1) * model_max_tokens`
(`runner.step_token_floor`)—because prior assistant turns in the sliding history window are subject to **the exact same** `model_max_tokens` cap—so doubling `model_max_tokens` from `8192` to
`16384` increases the true floor by 4× that delta: `40936` on the default arm versus `73704` on the thinking arm. Without `assumes`, the platform would observe only the `+8192` increment on
`model_max_tokens`, compute `49128`, and **pass**—falling `24568` tokens short of what a single step on the thinking arm can actually consume.
Because the two numbers alone cannot reveal which arm they were calibrated for, `assumes` explicitly records the assumed evaluation parameters and verifies them on resolution;
merging a fragment that enables thinking mode immediately turns validation red at patch-application time rather than launching with a stale floor calibrated for another arm.

**The long-term fix is for evaluation plugins to compute and report their own training floor** (OSWorld's `runner.step_token_floor` already computes this exact formula),
logged as a follow-up item alongside AIME multi-turn episodes, which share the same structural coupling. Until then, `assumes` turns hidden calibration assumptions
into **explicit, falsifiable assertions** rather than leaving a number that holds on one arm and silently underbounds another.

**Two execution paths invoke the exact same check**. `multivac_rsi.training.evaluation_training_bound` resolves the floor,
and `check_training_sequence_length` compares and rejects violations. `RunConfig.launch_readiness` runs it preflight before acquiring any leases;
`prepare_training_request` runs the exact same function **after** `policy.apply(changes)`—the point at submission time where
`mutable_fields` overrides take effect, bypassing launch-time checks. Without the submission-time check, the floor would constrain only the initial launch recipe
while leaving agent-submitted mutations unconstrained during actual training. Agent mutations lowering `max_length` below the floor are rejected,
while mutations raising `max_length` above the floor are permitted (raising is sound: the pre-scan filter measures at the raised length, guaranteeing zero truncation).

**Launch readiness reports all three numbers behind the comparison**, not merely their sum: `{"checked": true, "floor": ...,
"prompt_headroom_tokens": ..., "output_cap_tokens": ..., "output_cap_from": ...}`.
Anyone questioning a computed floor needs to see immediately which half they disagree with—especially since `prompt_headroom_tokens` is the half the platform cannot independently verify.

**Prompt headroom is self-declared and cannot be statically verified by the platform**. Nothing at launch time can prove that `prompt_headroom_tokens` actually covers
every prompt the evaluation will emit at runtime. Consequently, **the pre-scan filter's drop count is the sole empirical post-hoc check**: **a high drop fraction indicates that declared prompt headroom
was underestimated**. That is also why `max_dropped_fraction` has no silent default—drop counts must be consciously confronted
rather than quietly absorbed under a default threshold.

**Explicitly declaring non-applicability**. `training.sequence_length_floor` accepts exclusively
`{"applies": false, "reason": <non-empty string>}`: there is no numeric override syntax on the training side (the floor belongs to the evaluation; letting the training block set its own floor
would let the examinee set the passing grade), and `sequence_length_floor` is forbidden in `mutable_fields`—otherwise an agent could simply disable the floor check
instead of lowering `max_length`, while every receipt continued to look clean. For opted-out runs, `launch_readiness` reports
`{"checked": false, "reason": ...}`, recording an explicit decision rather than an omission.
Currently only one tracked configuration opts out, pinned along with its reason by unit tests so adding another opt-out is always a visible reviewable change:

- `val_gpqa_two_training_libraries`: **permanent**. Its evaluation defines neither a completion token cap nor a context window, leaving nothing from which even half of a sequence floor could be anchored.

`rsibench_aime26_weights_27b_self` previously sat in this opt-out set as a **temporary** placeholder pending traceable empirical measurements of single-sample prompt lengths:
the `98304` figure previously cited for it was `proxy.max_prompt`—Harbor's cumulative prompt ceiling across an **entire multi-turn session**,
not the prompt length of a single training sample, and plugging it in would have pushed the floor right back to `131072`.
On 2026-11-20 that empirical distribution was measured across all 15 training datasets actually submitted by agents in five completed AIME26 weights runs
(`v02gpu-c2-aime26-20261113c`, `-20261115a`, `-20261115c`, `-20261115d`, and `-20261117a`),
spanning **18,314 records**, where each record is **a complete multi-turn episode** (problem statement followed by alternating terminal observations and assistant turns,
ending with the target assistant response; median 7 messages, maximum 13 messages). Measured using this lane's own target checkpoint
and chat template through the platform's exact filter implementation (`Measure` in `LENGTH_FILTER_SOURCE`), prompt lengths measured
**p50 = 689, p90 = 1128, p99 = 2237, max = 4898**, with total record length peaking at `4995`. Declared `prompt_headroom_tokens` was set to **16384**. **What actually governs that choice is its coverage under completion-budget scaling**:
the sole parameter change between those five historical runs and the current configuration is the per-turn completion budget (`4096` → `32768`), and because prior assistant turns embedded inside an episode's prompt are themselves completions,
the assistant-history component of each prompt (p99 = 1865, max = 4453) could scale with the completion allowance; scaling solely that historical-assistant component by 8×
projects **p50 = 2851, p99 = 15324, max = 36069**. `16384` sits **just 6.9% above the projected p99 and deliberately does not cover the projected worst-case maximum**
(sitting 2.2× below `36069`). While `16384` also happens to be 3.3× the unscaled historical max (`4898`), quoting that ratio first would make the headroom look far wider than it really is.
This yields a floor of **49152 = 16384 + 32768**, matching the recipe's `max_length: 49152` and sitting well below the `98304` ceiling to which
`agent.kwargs.model_info.max_input_tokens` clips individual prompts.

**That 8× multiplier is a pessimistic envelope rather than a behavioral forecast—and measurement confirms why.** Across all **50,383** assistant messages
in those same 15 datasets, **zero messages landed in the 3900–4096 range**, only **0.23%** exceeded half the old cap (≥2048), p50 was just `136`, p99 was `1472`,
and the single message exceeding `4096` (`4300` tokens) carried properly closed tags and valid JSON, proving it was never truncated by the `4096` cap. Historical assistant turns were therefore **content-bounded**
rather than cap-clipped, meaning the 8×-scaled upper tail has never been observed in practice. **Accordingly,
`max_dropped_fraction` remains `0.0`**: the pessimistic envelope justifies buying `16384` tokens of prompt headroom insurance, but must not simultaneously license silent data drops—any single sample
exceeding `49152` will fail loudly on the first violation while `data_length_filter` in the receipt measures the true distribution under the new `32768` cap.

**What this historical sample does not cover** (sample size is not coverage): all five historical runs operated at `proxy.fixed.max_tokens = 4096`
across both evaluation and agent data-generation trajectories, making the sample completely homogeneous along the exact axis being extrapolated;
furthermore, episode verbosity is a function of the driver model's writing style, and because the driver model is not an evaluation field, `assumes` cannot lock it—switching driver models
means this empirical distribution characterizes a different population of agents.

**Adapter scope**. The sequence-length floor triggers exclusively on training adapters that declare a length filter—currently only `trl`
(`_lengths_the_platform_reads`). Sequence-length parameters for other training libraries live in each library's own vocabulary (for example, `cutoff_len` in `llamafactory`);
this document records length-filter integration as each adapter's explicit responsibility rather than something the platform guesses—**a documented scope boundary, not a silent skip**.
Across the 13 tracked configurations carrying a `training` block, `trl` accounts for 4 while the remaining 9 are not yet governed by this floor.
- **Operational guidance**: following this bootstrap update, do not attempt to resume training plans retained prior to 2026-11-19; submit a fresh training request, or resume the run from
  its own self-contained launch snapshot.
- **Only `TrlSftAdapter` currently declares `length_filter`**. `llamafactory`, `ms_swift`, `pinned_program`, and
  `python_method` do not yet declare one, so their training datasets remain unmeasured pre-train. The platform cannot synthesize this generically: which recipe key
  controls sequence length belongs to each library's private schema (`max_length` in TRL, `cutoff_len` in LlamaFactory, etc.), so platform-level guessing
  would either miss keys silently or falsely reject valid recipes containing unfamiliar fields. Declaring `length_filter` is therefore an adapter obligation documented on
  `TrainingPlan.length_filter`, while the platform owns the bootstrap enforcement mechanism and plan-level validation. Similarly, nothing automatically couples
  `max_length` to an inference server's context length—most runs do not launch an inference service at all, and when both exist their alignment belongs to that lane's
  dedicated configuration tests (for OSWorld weights, enforced in `tests/test_osworld_training_alignment.py`).
- **`length_filter` itself remains optional on `TrainingPlan`**: `TrainingPlan.from_dict` reads it as an optional key (so plans retained prior to this change
  remain structurally valid), ensuring prior plans are rejected for one exact reason—`executor_sha256` mismatch—rather than two.
  Adapters that do not declare `length_filter` incur zero pre-scan overhead.
- `tests/test_training_bootstrap_identity.py` pins every part of this contract: the digest hashes `TRAINING_BOOTSTRAP` itself, stale digests are rejected with `retained training executor differs`,
  rejection is adapter-independent, matching digests round-trip cleanly, and this document explicitly records the change.
  `tests/test_training_length_filter.py` runs **the actual embedded pre-scan source** against a stubbed `transformers` module (counting 2042 tokens per image, matching
  live OSWorld measurements) to verify dropping, counting, threshold failure, and multi-turn / multimodal measurement fidelity.
- **Receipts record which per-image token lower bound was used**. `tokens_per_image` and `tokens_per_image_from` appear in the filter receipt whenever at least one
  row in the dataset contains an image (the visual floor is resolved lazily so text-only datasets never load a vision processor just to populate a log field).
  Recording both keys is essential because the fallback is **silent**: whenever `min_pixels // (patch_size ** 2 * merge_size ** 2)`
  cannot be derived from processor attributes, the floor falls back to the constant `2`—the **looser** of the two bounds. With `max_chars_per_token` alone,
  someone comparing drop counts across two runs could not tell which per-image bound each run enforced, and the indistinguishable fallback case is precisely the one that lets more anomalous measurements pass.
