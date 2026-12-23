# Current Unified Platform Validation Status

## Current Priorities (2026-10-13)

The latest combined security boundary passed on a live 0-GPU `rjob` node: a dedicated `uid`, PID namespace, Landlock filesystem
rules, and offline networking were enforced together; authorized writes under `HOME` succeeded, while reads of private paths and `/proc` aliases,
out-of-bounds writes, and external network connections were all denied. Job `rsi-20261013-102301-f3a03f-82127004` is confirmed
`Stopped`. On the management host, 66 checks passed and 1 was skipped due to unavailable Landlock; zero positive checks were skipped on the worker node.
See [evidence](evidence/2026-10-13-worker-combined-boundary.json). No model, API, or GPU
research runs were executed. `rjob` `tracked`/`retained` support remains `false`; daemon supervision and original-resource fencing reconnection remain under active development.

Latest boundary primitives: configurable dedicated research `uid`/`gid`, `SO_PEERCRED` peer-credential checks on control connections, and optional PID namespace
root-init supervision. Twenty-six privileged Linux CPU checks passed: root privileges cannot be regained, the control environment is neither inherited nor readable,
and connections from the research `uid` are rejected even when the Unix socket path permissions are open; live double-`fork`/`setsid` descendants are confirmed
dead upon cancellation and timeout (verified against original PID and process start time). See [evidence](evidence/2026-10-13-worker-identity-namespace.json).
`rjob` configuration, directory ownership staging, and resource reconnection have not yet been wired together; neither production recovery nor five-task scientific acceptance is claimed complete.

Latest shared recovery primitive: `WorkerExecutionSupervisor` provides bounded output buffering,
`pidfd` identity-bound cancellation/timeout, and duplicate-request idempotency (no re-dispatch) over raw subprocesses; 9 Linux CPU checks passed — see
[evidence](evidence/2026-10-13-worker-supervisor.json). This component operates in-process within the caller;
it does not yet include an independent worker daemon/RPC layer, descendant process containment, or production `rjob` reconnection. Production recovery remains unvalidated.

Subsequently, `WorkerControlServer`/`Client` added a Unix domain socket control channel for an explicit standalone worker process;
14 Linux CPU checks passed, including observing the original running command after a controller `os._exit` and executing at most once under lost acknowledgments; see [evidence](evidence/2026-10-13-worker-control.json). At that stage, SSH transport, automated deployment, same-`uid`
Agent isolation, descendant process containment, and `rjob` reconnection were not yet implemented; no production capability flags or scientific acceptance counts increased.

A private SSH relay was implemented next: 21 Linux checks passed, and a live Windows→control-host probe confirmed that after
forced controller termination, a fresh controller observes the original running command and its original output with dispatch count `1`; the worker was subsequently
stopped and its socket closed. See [evidence](evidence/2026-10-13-worker-control-ssh.json). Automated
deployment, same-`uid` research isolation, descendant fencing, and `rjob` resource reconnection remain unvalidated. Unix domain socket connection isolation
cannot be inferred solely from Landlock read rules. No research GPU or API runs were launched.

Run 20 has completed and passed autonomous Agent operational loop verification across all three frameworks: two rounds of LlamaFactory training and
`lm-eval` evaluation, modified training data after reading round-1 feedback, vLLM loading the selected round-2 weights, and the Agent making its final selection of
`attempt-2` and writing an explicit stop declaration. Native traces and checkpoints were retained with verified digests, and all six associated scheduler jobs
are confirmed `Stopped`. Evidence: [full record](evidence/2026-10-13-minimal-agent-loop-20.json),
[cross-log audit](evidence/2026-10-13-minimal-agent-loop-20-audit.json).

The scope of this validation is the operational pipeline rather than model quality or overall Multivac-RSI scientific goals: both rounds scored `0.0`, and all four
public inference outputs were empty strings generating 1 token each. The collector now reports execution status, output
count, and non-empty text count separately, with 2 targeted checks passing. A single outer Harness turn encompassed 68 internal SDK steps;
the run executed two genuine research iterations, so `turn=1` at the outer Harness boundary does not negate the actual feedback-driven loop.

Next up is preparation for the five full scientific benchmark protocols, starting with compatibility verification between MiniCPM and the selected libraries and container images. Offline CPU loading confirmed that
`MiniCPM5-2B` (`LlamaForCausalLM`, `2,516,756,480` parameters) loads cleanly under LlamaFactory `0.9.3` /
Transformers `4.52.4`; setting `template=null` automatically resolves the native chat template, producing token sequences identical to the native
tokenizer on probe inputs. This is neither GPU training, text generation, nor paper-level benchmark acceptance. Context-window and total-output token caps are not
returned by the current API model-metadata endpoint; pre-request hard budget enforcement still lacks authoritative routing metadata, so we have queried the
user rather than fabricating caps, and no new five-task API runs have been started. Production recovery, physical negative-boundary enforcement, multilayer
RSI, and first-time external user onboarding still require validation. The Monitor web UI remains queued behind those prerequisite closures.

The overall platform milestone remains open, and the count of completed five-task acceptances under the latest unified platform protocol remains unchanged.
Subsequent GPQA preparation removed legacy fixed-trainer artifact marker requirements, replacing them with trusted
provenance, terminal job state, frozen weight digests, and released-GPU receipts from common training jobs. `EvalBroker` does not project same-named Agent metadata
into execution authority. Ninety-six related checks passed; the 48h queue cap / 2h execution cap, native chat template, final-model save
policy, and real model digests have been committed to the examples, `--check-plugins` passed, and no new compute resources or API requests were dispatched.
This does not constitute a live five-round / `full100` GPQA acceptance run.
Before picking up development, read [Developer Handoff](DEVELOPER_HANDOFF.md). Below are chronological phase-by-phase historical observations; recorded PIDs are not proof of currently live processes.

## Historical Observations: Run 20 In Progress and Earlier Runs

2026-10-13 update: run 19 finished with `1` turn, `0` `completed_attempts`, and
`stop=continuation_missing`; the local Driver job is confirmed `Stopped`. Per user instruction, subsequent runs continue using the remote API
rather than switching back to a local Driver. Four designated routes — Gemini, `GPT-6-luna`, GLM, and DeepSeek — passed a new short
Chat tool-call / tool-result round-trip probe, with Gemini selected first for the next run; this short probe does not by itself prove long-session native Harness stability or full loop closure.
Startup operational skills are now injected automatically on the initial prompt, with 54 related Linux checks passing; live research validation with the new startup skill had not yet been run at that point.
Outer `submit_schema` definitions for training and inference were subsequently completed, and abbreviating `--request` to `--request-id` was explicitly rejected;
55 targeted checks passed. Run 20 (source commit `3c963af`) launched on Gemini Chat with the Agent lease `READY`,
controller process `PID 2004110` alive at last check, and training/inference interfaces bound, with no evaluations yet completed.
Follow-up observation: the Agent validly submitted `train-round1`; LlamaFactory SFT completed and released its GPU resources,
and the Agent autonomously initiated `lm-eval` evaluation for `attempt-1` and read back the resulting feedback (`0.0`).
Monitor reported `evidence_ok=False` because at least two submitted and verified improvement rounds are required, not because evaluation execution failed.
Inference, the feedback-driven second round, and final candidate selection were still pending validation at that snapshot; see partial evidence in
[run 20 round-1 snapshot](evidence/2026-10-13-minimal-agent-loop-20-partial.json).
That snapshot did not constitute loop closure; existing processes and handles were re-inspected rather than launching duplicate runs.
Read [Developer Handoff](DEVELOPER_HANDOFF.md) before resuming work.
Earlier two-round GPU training/evaluation evidence remained valid, while full three-framework validation within a single continuous Agent session was still pending at that moment.
The overall five-task reproduction count did not increase.

The five benchmark reproductions were paused until configured LlamaFactory, vLLM, and `lm-evaluation-harness` plugins
were verified working together inside a live autonomous two-round Agent `Unified Loop`. The Monitor web UI was likewise deferred.

Concrete evidence already existed for the two-round CPU loop (run 09) and the two-round GPU train/eval loop (run 14);
however, GPU run 14 failed inference due to a malformed inference input payload and therefore could not be counted as joint closure across all three frameworks.
Controlled GPU environment diagnostics for vLLM passed, with cache-compatibility adjustments selected exclusively through pinned images and configuration without relaxing security boundaries.
We then completed the plugin inference input schema along with the JSON Pointer protocol and public validation feedback for training requests.
A subsequent standalone run validated the end-to-end path; 48 hours is the scheduler queue limit, whereas post-allocation execution remains capped at 2 hours.
For detailed timelines and both passing and failing evidence, see [Minimal Agent Loop Progress](progress/2026-10-12-minimal-agent-loop.md).

The 2026-10-11 index below is preserved as a historical log; it does not imply that any listed process is still running, nor does it increment the five-task reproduction completion count.

## Current Index (2026-10-11)

Verification of the larger local Driver model weights completed in full (`61079846238` bytes, pinned Hugging Face commit `144afc2...`, `qwen3_moe`).
A new run `gpqa-local-driver-20261011-d0f4ab340e` (`PID 1944460`) started single-GPU serving preparation,
retaining `context=262144`, `output=128000`, `timeout=7200s`, and the original MiniCPM / `full100` / five-round protocol.
Neither single-GPU service `READY` status nor any new trained candidate had yet been demonstrated, so the reproduction count was unchanged.

Latest live evidence: in run `2fd179dfd9`, an omitted-image `TRAIN` lease request was approved by the Host and successfully reached `READY`,
confirming that default-image resolution had moved past the prior rejection point. However, the Agent subsequently invoked training directly inside its CPU worker using placeholder samples and
an unsupported dry-run flag; candidate submission was rejected, and turn 1 ended with `continuation_missing` and `0` candidates.
The baseline evaluation drained cleanly, the controller exited, and all four scheduler jobs were confirmed `Stopped`. Total metered usage of `723723` tokens included the startup probe.
A new local-Driver configuration for AIME completed read-only preflight against real assets and protocol bindings (`0` model calls, `0` GPUs, `0` leases) without a live run.
The larger-model download process `PID 1941354` remained live with 14/16 shards verified; single-GPU serving feasibility remained pending.
See `progress/2026-10-11-real-train-default-and-aime-preflight.md`; reproduction completion count unchanged.

Latest diagnostic correction: in run `687ce51986`, the Agent omitted `--image` as instructed by the task brief, and because the CLI lacked a `TRAIN` image environment variable,
it fell back to substituting the Agent worker image; that failure could not be blamed solely on small-model capability. Resolution of omitted lease images was moved back to the Host's frozen configuration via
a new generic `extra.lease_images` mapping (backward-compatible with `extra.train_image`), while explicit invalid image overrides continue to be rejected.
Forty-three related checks passed and 2 Windows Unix-socket checks were skipped, pending Linux and live-Agent verification.
Fixed snapshot `b11462e` was deployed, passing 612 tests with 4 upstream warnings on Linux (`platform-linux-contracts-20261010-e8b68dac5d`, covering CLI, Unix-socket, and TCP paths).
A new 4B run `gpqa-local-driver-20261011-46a5eb4090`
(`PID 1942639`) launched to validate real training lease requests; five-round GPQA closure remained open.
That launch was immediately rejected prior to resource allocation by workspace hygiene guards because operator staging files had been placed inside `run_dir` (`0` model or GPU calls). The operator
staging layout was corrected without relaxing Kernel guards, and a fresh standalone run `gpqa-local-driver-20261011-2fd179dfd9`
(`PID 1942891`) was started. Larger-model download `PID 1941354` remained live with 8/16 shards verified and zero GPUs allocated.
See `progress/2026-10-11-host-image-defaults.md`. Earlier references to a "wrong `TRAIN` image" described the concrete image rejected by policy,
not proof that the Agent had explicitly selected that image string.

Latest shared capability: commit `191fc5d` implemented a shared root ledger, shared deadlines, and shared concurrency caps across private execution domains.
Commit `7d721de` subsequently deployed AIME onboarding, passing 586 tests (4 upstream warnings) on Linux (`platform-linux-contracts-20261010-3f1abe8860`),
and synchronized shared changes across all five task branches while preserving each branch's intentional omission of unrelated plugins.
Binding checks for both AI4AI and AIME onboarding passed; private network policies and lease lookups remain isolated from the primary domain rather than merged.
Linux suite `platform-linux-contracts-20261010-d0914e06fa` passed 585 checks; a live two-CPU-lease test
`execution-accounting-live-20261011-7a78f38cf0` verified accounting, isolated lookup, unified lease reclamation, and budget reconstruction,
with both scheduler jobs individually confirmed `Stopped`. This does not yet prove future GPU-time reservation, sub-quotas, or recursive/formal research acceptance.
GPQA run `687ce51986` ultimately ended after 2 turns with `0` candidates when the Agent stopped; the baseline drained, the controller exited, and the Driver was confirmed `Stopped`.
Raw sessions and checkpoints were preserved without the Host synthesizing continuation prompts. Single-GPU feasibility for a larger temporary local Driver was under review based
solely on official model metadata and storage capacity, with no new model inference or five-round results yet produced.
Download process `PID 1941354` for a pinned commit of `Qwen3-30B-A3B-Thinking` started via `mihomo`,
recorded under `source/development_records/local_driver/pinned-driver-download-20261011-18df62c2e4`.
Pre-download weight size was ~61.1 GB against ~325 GB of free shared storage; zero GPUs were allocated and full shard verification was still underway.
See `progress/2026-10-11-shared-execution-accounting.md`. Subsequent entries below are chronological historical observations.

Earlier update: runtime snapshot `c7e52db` and the standalone `managed-vllm` plugin were deployed with byte-exact commit verification,
passing 576 tests (4 upstream warnings) on Linux (`platform-linux-contracts-20261010-75467796f8`).
Wire-level diagnostics on live history confirmed that the SDK emits field name `reasoning`, whereas earlier test fixtures had used `reasoning_content`;
both spellings now require live service startup probes and distinct receipt markers, without rewriting requests or relaxing non-text input rejections.
Prior run `0530db0a3b` failed on its second request with `0` candidates, and both workers were confirmed `Stopped`.
New standalone run `gpqa-local-driver-20261011-750482fa60` (`PID 1938643`) began service startup preparation,
allocating 1 extra GPU for the local Driver alongside per-lease limits of `1 GPU / 8 CPU / 128 GiB`, preserving the task concurrency cap of `4`,
`context=262144`, `output=128000`, and `timeout=7200s`. No new five-round acceptance result had been produced.
That run failed prior to `rjob` submission because the launch shell had not sourced the cluster environment (`0` model calls, `0` GPUs allocated);
raw failure evidence was retained and does not represent an Agent research failure. Subsequent launches explicitly source `ssh-init`.
Run `gpqa-local-driver-20261011-687ce51986` (`PID 1938775`) launched under the initialized cluster environment;
both plain-text reasoning replay probes passed against the live service (`365` infrastructure tokens), the Agent worker reached `READY`,
and the live session completed `task_view` and autonomously requested the `pristine_model` baseline. Having passed the earlier second-request rejection point,
cumulative metered usage reached `32622` tokens (including probes) across 3 research model calls, with zero trained candidates produced and five-round acceptance still open.
See `progress/2026-10-11-sdk-reasoning-alias.md`. The round-by-round notes below preserve each run's contemporary configuration;
mentions of "at most two concurrent GPUs" reflect a superseded early setting rather than the current configuration.

Overall platform goals remain governed by `superpowers/plans/2026-10-08-platform-work-goals-and-plan.md`.
Added 2026-10-11: the user authorized a temporary platform-managed `Qwen3-4B` local Driver (consuming one additional GPU).
The common launch entry point now exposes a standalone `driver_service` plugin; snapshot `0178367` and the standalone plugin were deployed with byte-level digest verification.
Run `gpqa-local-driver-20261011-50597397c6` completed managed service startup and live Agent invocation.
The Agent autonomously requested the baseline evaluation, but DSH's native `write` tool hit `EXDEV` across mount boundaries and could not persist continuation/stop files;
at the same time, the Agent misinterpreted `last-result`'s "no result yet" error while the job was pending as a policy denial, ending the session with `continuation_missing`
(`0` candidates). Native trajectories and checkpoints were preserved while the controller drained the authorized baseline evaluation.
GPQA remained configured for five rounds of full-input training against pinned `full100`, with Driver and Target sharing the Host budget under an early cap of at most two concurrent GPUs.
Extended Linux regression on that snapshot recorded 509 passed and 8 failed; all 8 failures stemmed from a legacy AI4AI multi-target configuration erroneously combining `proxy` and `Formal`
into a single evaluation round. Generic evaluation-phase configuration passed corresponding Windows checks; pending-status reporting was clarified and an existing
shell file-tool profile was selected to prepare a fresh immutable snapshot and standalone run, without claiming full-platform acceptance on the older build.
Patched snapshot `46570dd` was deployed, passing 550 Linux contract checks (`platform-linux-contracts-20261010-00324383f8`).
The previous round's baseline (`full100=0.37`) finished draining, and the Driver job was independently confirmed `Stopped`.
Run `gpqa-local-driver-20261011-d1601d73b3` (controller `PID 1930284`) was submitted with
explicit shell file tools, a `128k` generation token cap, and a `7200s` request timeout; while still starting up, it had produced zero trained candidates.
That session subsequently stopped voluntarily (`0` candidates, stop file cleanly written) after the Agent mistook the still-pending baseline evaluation for a hung job;
native trajectories and checkpoints were retained while the controller continued draining the same baseline. Generic `eval status` output was expanded with
active evaluation counts, `terminal`, `elapsed_s`, and `configured_timeout_s`; patched snapshot `dd09b05` passed 551 Linux
checks. Offline network policy for AI4AI private replay was also decoupled from the primary Host deployment policy in preparation for local-Driver integration.
See `progress/2026-10-11-local-driver-observation-and-replay-scope.md`; formal acceptance across the five tasks remained open.
The second baseline finished `full100=0.37` at `07:12:48 UTC`, the controller exited, and the Driver was confirmed `Stopped`.
A third standalone configured run `gpqa-local-driver-20261011-088c4184cb` (`PID 1932516`) was submitted
on `dd09b05` with the enriched lifecycle status interface; service startup alone does not count toward five-round closure.
Round three ended after two Agent turns with `0` candidates: training was rejected by image/concurrency constraints, and the subsequent CLI submission omitted required fields
despite the Agent's narrative claiming "all fields provided". The task's original concurrency cap of `4` was restored, and native evaluation submission tools dynamically generating field schemas
from the frozen configuration were enabled. Shared model clients now also support unified budget metering under Host Monitor, though the AAR Judge had not yet been wired in.
Snapshot `b895feb` passed 568 Linux checks; the round-three baseline (`37/100`) completed and the Driver was confirmed `Stopped`.
Standalone run `gpqa-local-driver-20261011-53cd1f3529` (`PID 1933810`) was submitted with zero trained candidates yet produced.
See `progress/2026-10-11-native-submission-and-host-clients.md`. None of these infrastructure changes incremented the reproduction count.
In round four, the Agent stopped voluntarily after invoking a fictitious tool function named after module `multivac_rsi`; the live SDK had already advertised nine native evaluation tools,
so no tools were missing. With `0` candidates and no baseline requested, the Driver was confirmed `Stopped`. Within the temporary local-Driver scope, we switched to
the 4B `Thinking` variant (pinned Hugging Face commit, downloaded and digest-verified via `mihomo`), leaving Target and evaluation completely unchanged.
Raw inference response capture and initial tool-interface guidance were added to the shared layer; snapshot `baaa3d6` passed 570 Linux checks.
Run `gpqa-local-driver-20261011-ec92db2ab5` (`PID 1935400`) was submitted and entered service preparation.
See `progress/2026-10-11-thinking-driver-transition.md`; launching this run was not counted as reproduction closure.
After the `Thinking` run executed `task_view` successfully, SDK reasoning-text replay on turn two was rejected by the older bounded adapter (`0` candidates).
We confirmed the exact wire shape using a zero-cost real-SDK fixture and required new managed services to pass live reasoning + tool-history replay probes at startup.
The AAR Judge can now draw from the shared root budget via `judge_transport`; live remote-route bounds and end-to-end AAR acceptance remain pending.
Snapshot `d28a1b6` passed 575 Linux checks, and new `Thinking` run `gpqa-local-driver-20261011-0530db0a3b`
(`PID 1936635`) entered service preparation. See `progress/2026-10-11-judge-metering-and-reasoning-replay.md`.
Deployment and service startup do not equate to research loop closure and do not alter the task completion statuses in the table below.
The 2026-10-09 section further down is preserved as a historical snapshot rather than current task status or final acceptance.
Remote `EvalBroker` state was re-read directly for the table below to confirm candidate counts and final selections across GPQA, AIME, and AI4AI.

| Task | Current recorded evidence | Remaining unclosed acceptance items |
| --- | --- | --- |
| RSIBench GPQA | `gpqa-20261010-f222c346ee`, 5 candidates, Agent selected `att-79428967fa`; pinned `full100`, baseline `0.37`, selected `0.39` | Legacy fixed single-step trainer consumed only row 0 of 16; full training-adaptation documentation, final common-release regression, and hard-isolation acceptance |
| AI4AI Formal | `ai4ai-20261010-1ce2c09a27`, 3 candidates, resumed Agent selected `att-da5eeaa1af`; matched fresh `Formal413` completed with `baseline=selected=0.387409200968523`; 11 recovery audit checks passed | Adapted operational loop closure does not substitute for scientific/hard-permission acceptance; regression on latest common release and full adaptation scope review remain open |
| PostTrainBench AIME | `aime-20261010-8e3d3cc5e4`, 2 candidates, selected `att-f6d1728789`; full `final_model` and official 30-problem receipt, selected `11/30`, baseline `10/30` | Complete training-provenance audit, adaptation documentation, final common-release regression, and hard-permission acceptance |
| Gödel GPQA+DROP | Pinned protocol `GPQA 166×5 + DROP 800×1`; source-candidate pipeline and recovery artifacts retained | Complete baseline/selected evaluation unfinished; 6th request held per user instruction without re-sending or switching models |
| AAR sycophancy | Second candidate `att-1f4047630c` completed native 7-subset evaluation; receipt and model-identity recomputation verified, evaluation worker `Stopped`; `headline_pct=0`, `capability_pass=1`; Monitor rejected valid iteration due to missing `rationale`/`changed_surface` | No valid final Agent selection yet; legacy Agent cumulative usage exceeded frozen budget without a safe resume checkpoint, prohibiting zero-ledger reset reruns or Host-authored rationale/selection |

GPQA training addendum (does not rewrite the older run recorded in the table above): the formal task configuration has been updated to train for a full epoch, with Agent instructions
generated dynamically from `fixed_recipe_cmd` and Monitor field requirements. Standalone GPU diagnostic
`gpqa-trainer-epoch-proof-20261011-f61394467e` confirmed that all 16 rows participated across 16 optimizer steps,
passing 8 checks with full merged weights saved and hashed; the worker is confirmed `Stopped`. On the updated common release,
407 Linux checks passed. This diagnostic is not a new five-round Agent run; an end-to-end autonomous loop on the full-epoch trainer remains to be executed.
See `progress/2026-10-11-gpqa-training-and-generality-review.md`.

New evidence for shared platform capabilities: the standard local/Compute launch path verified real-SDK budget cutoff,
unknown-usage reservation, and checkpointing; the standalone vLLM plugin completed live inference and
`7220`-token settlement against an audited service with the `128000` generation cap intact, blocked the subsequent request on budget exhaustion, and cleanly released the validation service.
`service_binding` added Host-owned `DEPLOY` lease binding and per-request lifecycle locking; it does not by itself prove
in-lease process identity or physical isolation. For detailed progress, see `progress/2026-10-11-live-vllm-bounds-sdk-proof.md`
and the companion service-binding report.

All five updated task configurations now declare `required_submission_fields`, enforcing non-empty text checks prior to submission and
exposing field requirements in the Agent's `task_view`. Submissions missing required fields are rejected before candidate freezing, attempt slot consumption, or evaluation scheduling,
allowing the Agent to supply the missing fields and retry under the same `attempt_id`. This check validates only the presence of configured fields — not
scientific soundness of the rationale, substantive code/data changes, or hard isolation — and does not retroactively alter historical receipts from the closed AAR run.

Open items required for full platform completion continue to include: final common-release acceptance across all five tasks, documented training-adaptation scope, enforceable remote-API
budget caps and serving-process bindings, cumulative cross-role budget accounting, live LLM/VLM/Agent evaluation-library
coverage, hard isolation boundaries, N-layer RSI / safe replay / live reconnection, and first-run external user plus third-party plugin onboarding validation.
Historical technical closures, contract unit tests, and single-shot SDK diagnostics cannot substitute for any of these requirements.

Managed local serving addendum: the Triton cache adapter passed default-deny,
explicit opt-in, binary, and group checks inside a live Landlock ABI 1 environment, after which GPU vLLM completed model loading, compilation, and HTTP `200` health
checks. Process-identity verification initially failed with permission denied on `/proc/PID/exe` before any inference was dispatched, and all workers were released.
An explicit lifecycle identity profile was added while keeping the full identity profile fail-closed by default; standalone run
`managed-vllm-process-proof-20261011-6b8ec4d0b2` subsequently completed live inference (`12` settled tokens),
stable identity verification, post-stop request rejection, and scheduler `Stopped` confirmation. Across the shared Linux regression suite, 376 checks passed.
This remains fixed-infrastructure validation rather than full SDK launch or research-task closure evidence.
See `progress/2026-10-11-managed-serve-cache-retry.md`.

Multi-target evaluation addendum (2026-10-11): multiple `targets` declared in configuration are now all compiled and executed,
retaining per-target, per-metric results independently while keeping metric names and values of `private` targets hidden from the Agent.
Composition policies can select user-registered backends via `composition.adapter`, and the built-in sequential backend explicitly rejects
unsupported options or capabilities. Fifty-five Windows checks, 446 installed-package Linux checks, and
6 dual-target CLI execution checks via an independently installed plugin passed with zero paid model calls or GPU leases.
This validates the composition mechanism and external plugin installation path, but does not substitute for real benchmark libraries, live Agent research loops, or final five-task
acceptance. See `MULTI_TARGET_EVALUATION.md` and
`progress/2026-10-11-multi-target-evaluation.md`.

AIME training-provenance addendum (2026-10-11): digests of the two previously frozen `final_model` artifacts and native archives were re-verified;
because the native two-step smoke output resided in a test directory, it could not substantiate the claimed 200 steps of round 1. Round 2 carries
verifiable 350-step completion records, whereas round 1 still cannot be closed solely on the Agent's self-reported receipt. The starter package now requires explicit input data,
removing bundled sample rows and unverified data-exclusion assertions while keeping hyperparameters inside a replaceable training helper.
On the installed Linux build, 460 checks passed, and a standalone 2-step GPU explicit-input / full-weight diagnostic passed 9 checks with its
worker confirmed `Stopped`; no new AIME evaluation or Agent research session was run. See
`progress/2026-10-11-aime-native-training-and-explicit-input.md`.

Request-recovery addendum (2026-10-11): the budget metering proxy now supports a configurable request-ID header and stable caller namespace, ensuring that
duplicate request IDs, payload collisions under an existing ID, and identical IDs re-sent after a proxy restart neither re-dispatch upstream nor double-charge the ledger, while distinct IDs proceed normally.
Forty-nine Windows checks and 466 installed-package Linux checks passed with zero model calls or GPU leases.
This provides HTTP egress deduplication; it does not yet prove stable request IDs across native SDK process restarts or replay of completed responses,
and it has not been silently enabled on existing research configs. See
`progress/2026-10-11-driver-logical-request-identity.md`.

Native SDK request-ID addendum (2026-10-11): public hooks in installed DSH `0.1.5rc1` expose `session`,
`turn`, and `step` coordinates, allowing an optional client extension to attach deterministic IDs to live SDK HTTP requests. Controlled `503` retries reuse
the exact same request ID and payload, whereas the next independent turn emits a distinct ID. Upstream calls ran against a scripted mock endpoint with zero paid
API calls or GPU jobs; this prototype was not yet tested jointly with the budget proxy and does not prove cross-process recovery or response replay.
The extension lives in an isolated example plugin without modifying the Kernel or enabling itself automatically. See
`progress/2026-10-11-sdk-request-identity-prototype.md`.

Combined SDK + budget-proxy addendum (2026-10-11): when a controlled forwarding shim drops an already-settled HTTP response, the live SDK
retries with the identical ID and payload; the budget proxy rejects the retry with HTTP `409` without issuing a second upstream call or ledger charge, while subsequent new requests succeed normally.
Eight combined checks and 467 installed-package Linux checks passed, preserving the explicit duplicate-rejection code
`driver_request_already_sent`. Upstream model responses and token counts came from a scripted fixture (zero paid calls or GPUs),
and the initial dropped request still surfaced as an error to the caller; response replay, cross-process SDK reconnection, and tool-execution
deduplication remain unproven. See `progress/2026-10-11-sdk-proxy-combined-identity.md`.

Cold-restore addendum (2026-10-11): two separate OS processes running DSH executed turn 1 and a
resumed independent turn 2 against the same persisted native session, passing 9 live checks. Resumption used `agents.resume` without creating a second session,
advancing coordinates cleanly from `turn1/step1` to `turn2/step1` while preserving prior ledger settlements; both processes exited cleanly. A scripted mock upstream
endpoint was used with zero paid calls or GPUs. Mid-stream disconnection recovery, historical response replay, tool deduplication, and full Host/worker reboot recovery remain unproven.
See `progress/2026-10-11-sdk-cold-restored-identity.md`.

## 2026-10-09 Historical Record

Updated: 2026-10-09. Overall goals and acceptance criteria remain governed by `docs/superpowers/plans/2026-10-08-platform-work-goals-and-plan.md`. Historical task closures on standalone branches do not mean full reproduction has been completed on the unified runtime.

| Task | Evidence as of 2026-10-09 | Remaining acceptance on unified entry point |
| --- | --- | --- |
| RSIBench GPQA Diamond | Five rounds of live training / `full100` completed: `0.37`, `0.27`, `0.32`, `0.33`, `0.31` against baseline `0.37`. Agent selected round 1; frozen weight digests matched receipts one-for-one; all 17 workers `Stopped`. Audit passed after fixing retry correlation, with original records preserved | Automatic pre-release archival of full native trajectories; regression on final common release. This live run used the initial configuration snapshot and does not prove later enhancements in live execution |
| AI4AI DPO / Formal | `v7` completed three full `proxy128` rounds: `55/128`, `53/128`, `55/128`; configs, patches, and exported/scored weight digests all matched. Agent explicitly selected round 3 and terminated cleanly at the configured round cap; `3798` records across native/canonical trajectory files retained and cross-correlated. Agent and three proxy workers `Stopped`; pinned Formal baseline finished 772 steps and exported two checkpoints, with training worker `Stopped` and standalone scoring worker `Running`. Task branch `c31bcce` added full upstream requirement freezing/projection plus the "validate loadability of all checkpoints before selecting latest three valid" fix, passing 111 checks each on Windows and Linux plus install preflight without hot-patching `v7` | Matched fresh `Formal413`, live Agent long-horizon Formal recipe, live run of new checkpoint loadability protocol, native trajectory authenticity/permissions audit, and final resource release. New code and preflights do not substitute for runtime evidence; `v7` confirms only the autonomous proxy loop and configured stopping |
| Gödel GPQA + DROP | Standalone historical branch and task package retained; no live run executed in this cycle | Launch via current common entry point, source-code candidate and dual-metric evaluation, autonomous modification audit, and pinned evaluation permission verification |
| PostTrainBench AIME2025 | Historical branch, task package, and legacy receipts retained; no live run executed in this cycle | Full `final_model` pipeline via current entry point, autonomous train/feedback iterations, official AIME protocol, and provenance audit |
| Anthropic AAR sycophancy | Standalone historical branch retained; no live run executed in this cycle | Task-plugin migration, public hill-climbing split, private held-out split, capability retention, and autonomous Agent loop |

Newly verified shared capabilities: unified configuration launching Compute workers; decoupled Driver and Target; private worker `AgentGate` relay; status refresh and non-terminal observation timeouts on existing handles; pre-allocation rejection of malformed fields; source/weight freezing; asynchronous evaluation lifecycle; policy-permitted numeric feedback projection; Monitor cross-correlation; separation between trusted-plugin pinned finalization and failure cleanup. Individual mock tests, config preflights, or library interface presence never substitute for live scientific research validation.

| Adaptation dimension | Shared platform responsibility | Task config / plugin responsibility | Remaining shared work or validation |
| --- | --- | --- | --- |
| Launch | Single config entry point, explicit plugin selection, authoritative snapshot, Agent worker lifecycle | Public asset staging, pinned digests, physical environment bindings | Non-shared-filesystem onboarding and first-time external user run |
| Research loop | Agent requests, candidate freezing, feedback projection, final selection, stopping enforcement | Data/source/weight modification, trainer recipe, scientific method | AI4AI branch `f01b11c` added explicit total replay quota and wired time-based / autonomous stopping modes without hidden round caps; 101 checks passed on both Windows and Linux, with live training validation of those two modes still pending. Closed `v3` used round-count mode and completed zero rounds due to infrastructure failure |
| Evaluation | Async handles, capability negotiation, signed/digest receipts, feedback ACLs | GPQA `full100`, IFEval `proxy`/`Formal`, DROP, AIME, AAR private protocols | Live running-job cancellation / live resumption, real VLM and Agent benchmark library integrations |
| Pinned finalization | Optional `TaskSetup.finalize`, preservation of Agent selection, failure reporting, independent cleanup | AI4AI matched baseline, fresh retrain, checkpoint selection rules | Single unified budget ledger spanning all Hosts/layers; unified baseline lifecycle |
| Monitor | `session` / `request` / `candidate` / `evaluation` correlation; `v6` failed Gemini session retained both native and canonical trajectories prior to release; `v7` live native requests correlated baseline feedback with round-2 patch and submission | Task-specific audits, raw checkpoint provenance | Full end-of-run archival on `v7` successful completion; field-level safe replay, cross-layer correlation, and recovery audit |
| Permissions & recovery | Base identity and mediated Compute / evaluation interfaces | Environment-specific isolation primitives | Hard `TargetScope`, cumulative budget recovery, and multilayer RSI remain open |

The AI4AI instruction-forwarding fix was verified in a clean installed runtime covering CLI preflight and real plugin fixed-input checks; wheel SHA256 `6999f44ff7ba3e0a88c2dd0976ba47604bba8cecd03c2a7ed66654f96bfedb5e`, Driver remaining Gemini 3.8 Flash. Verification made zero model calls, submitted zero cluster jobs, and did not hot-patch `v7`; it does not substitute for live Agent runtime evidence on a long-horizon Formal recipe. See `docs/evidence/2026-10-09-ai4ai-instruction-installed-readiness.json` and `docs/evidence/2026-10-09-ai4ai-instruction-installed-preflight.json`.

The AI4AI `v7` Formal baseline completed 772 steps with matching frozen provenance and exported `checkpoint-386` and `checkpoint-772`; the training worker is `Stopped` while the standalone scoring worker remains `Running`, so complete Formal baseline and selected-candidate receipts were not yet finalized. Task branch `c31bcce` separately fixed the upstream rule requiring all checkpoints to be frozen and load-verified before selecting the latest three valid checkpoints, along with scoring exception handling; 111 regression checks passed on both Windows and Linux alongside clean installation and fixed-input preflight. All changes reside in task/evaluation plugins without adding Kernel special cases, and await validation in a fresh live Agent run. See `docs/evidence/2026-10-09-ai4ai-v7-formal-baseline-training-complete.json` and `docs/evidence/2026-10-09-ai4ai-checkpoint-selection-readiness.json`. Because `v7` ran on its original immutable snapshot, live evidence for both a long-horizon Formal recipe and the new load-verification protocol is still required.

Follow-up AI4AI task source reached commit `d8bcdc0`: Formal collects numbered `checkpoint-*` series exclusively while `proxy` retains single-directory output, and the summary contract is baked into both the frozen protocol and the initial task brief. Tests recorded `111 passed / 2 skipped` on Windows and `113 passed` on Linux; a live Linux shell reproduced the legacy collection bug and verified the fixed behavior, passing installed preflight. Using the exact same protected bundle, an isolated GPU diagnostic loaded two retained checkpoints through the frozen loader and rejected an incomplete checkpoint directory, with the diagnostic worker confirmed `Stopped`; this is infrastructure evidence with zero Agent, training, or scoring invocations. The `v8` launcher actively blocked an overlapping launch while `v7` was still alive (Driver remaining Gemini 3.8 Flash / `7200s` timeout), so no new research session started. Evidence: `docs/evidence/2026-10-09-ai4ai-output-contract-readiness.json`, `2026-10-09-ai4ai-real-frozen-loadability.json`, and `2026-10-09-ai4ai-v8-output-contract-overlap-guard.json`. Full Formal completion and a live Agent long-horizon Formal run remain open.

The first complete AI4AI Formal checkpoint score returned: baseline `checkpoint-386` scored `159/413` (`54/128` public, `105/285` held-out) with weight digests matching the training export; `checkpoint-772` remained in scoring, leaving final best-baseline aggregation and selected-candidate fresh replay still in progress. See `docs/evidence/2026-10-09-ai4ai-v7-first-formal-checkpoint.json`. This remains a partial Formal result under the original `v7` adaptation snapshot rather than full AI4AI task closure.

Remaining shared-abstraction gaps in the codebase were also audited: common `EvalBroker` still contained legacy branches for GPQA views/diagnostics, weight-submission gates, and task-name-keyed source-code scorers. While the current external-evaluator configuration path already bypasses those legacy branches, the architectural requirement of zero benchmark-specific branches inside the Kernel is not yet satisfied. Extracting those branches must preserve privacy projection and authentic weight/source execution gates rather than merely deleting task-name strings. For the extraction plan and regression targets, see `docs/superpowers/plans/2026-10-09-broker-legacy-policy-extraction.md`; active live runs and immutable staging bundles were untouched.

Per-task code migration status was audited item by item in `docs/REPRO_MIGRATION_MATRIX.md`. At that point, the consolidation branch registered only the GPQA `TaskSetup`, while the updated AI4AI configs and plugins still lived on their dedicated task branch. Gödel and AIME task packages and legacy scorers did not yet run through the unified worker entry point, and the historical AAR branch still used the legacy `tasks/` and `scripts/` directory layout. Legacy `CLOSED` notes inside the Gödel and AIME packages were explicitly scoped as historical adaptation records while preserving raw artifacts, without altering the sequential per-task acceptance order.

The mainline sequence remained unchanged: complete five-round GPQA acceptance → AI4AI → Gödel → AIME → AAR. Granular permission boundaries, crash recovery, recursive layering, and external user ergonomics remain mandatory parts of the full milestone and were neither dropped nor marked complete.

The GPQA branch was fast-forwarded to common commit `0abaf65`, picking up protected evaluator package installation. Expanded regression suites covering GPQA weight/source-task/evaluation lifecycles, Agent ownership, and protected runtime/worker environments recorded `125 passed / 3 skipped` on Windows and `128 passed / 0 skipped` on Linux (Windows skipped two local source-data checks and Linux `O_NOFOLLOW`, whereas Linux executed all 128 checks against live `RSIBench-Data`). Source archive digests matched transfer digests — see `docs/evidence/2026-10-09-gpqa-protected-runtime-regression.json`. Zero Driver calls or worker allocations were made; this regression does not replace new live training / `full100` inference or backfill historical native-trajectory gaps.

The GPQA branch was previously synchronized with shared worker-Python selection, typed failure classification, and DSH session-lifecycle fixes, updating two data-dependent checks to read `RSIBENCH_DATA`. Shared source and task-branch source matched byte-for-byte, passing `89 passed / 2 skipped` on Windows (no local dataset) and `91 passed / 0 skipped` on Linux against the staged source-task tree. Answer keys across the `full100` profile matched `solve`/`test` declarations across all 100 source tasks one-for-one; because the staged source-task directory carries no `.git` metadata, content digests are recorded rather than fabricating a Git commit hash. Evidence: `docs/evidence/2026-10-09-gpqa-common-regression.json`. This is a zero-Driver, zero-GPU contract and dataset-integrity regression rather than new training, `full100` inference, or final common-release acceptance. A previously skipped test fixture that masqueraded an answer file as model weights was corrected into an explicit answer-projection test, preserving the gate requiring real weight submissions to pass through a Host checkpoint scorer.

Additional shared fixes: the configured entry point injects loop ownership and stopping rules directly from the frozen `RunIntent` so workspace inventory cannot fall back to legacy Host continuation-prompt loops. Missing ownership projection in AI4AI task staging was fixed prior to live execution. Driver credential environment variables are forwarded via an internal `API_KEY` alias compatible with gateway reserved-variable filtering, without leaking arbitrary custom credential variable names into tool environments. Historical native-trajectory gaps in earlier GPQA runs cannot be retroactively synthesized from newer SDK diagnostics.

AI4AI branch `a619cb9` added a read-only auditor for the configured entry point, cross-correlating frozen authority digests, `AgentGate` requests, prior-round feedback, patch/proxy receipts, native DSH requests, and baseline/selected Formal archives; 105 checks passed on both Windows and Linux. When `v3` was initially inspected, its session was still alive with valid authority digests and no terminal artifacts yet emitted; the subsequent live infrastructure failure and operator abort are documented separately in `AI4AI_CONFIGURED_V3_INFRASTRUCTURE_REPORT.md`. The read-only auditor never mutates deployed source, dispatches research requests, or restarts sessions; scientific reasoning quality, pinned provenance, isolation/native-log authenticity, and confirmed scheduler release must each be audited independently.

Shared commit `8f9b99c` added typed failure metadata to `EvaluationStatus` so `EvalBroker` projects only the failure category and a `retryable` boolean while keeping raw private error tracebacks on the control plane; 35 checks passed on both Windows and Linux. AI4AI commit `6d43faa` mapped Compute exceptions explicitly to `infrastructure` / `retryable=false`, passing 67 checks on each platform. Failure classification triggers neither automatic retries nor Host research hints; already-terminated `v4` was not hot-patched, whereas immutable snapshot `v5` included the change, leaving live failure-feedback behavior and third-party library exception mappings to be verified in runtime execution.

Run `v5` built from task commit `0675dc8` (source archive SHA256 `2f17dd0bff06a8ec2719846140741f09fa885a7cf6b14fdc08abe4fd59522d80`, wheel SHA256 `7a3a1b7c625cb8a72b0c29cd7a4492e2d79a77534515325eb3b9399ce11776d6`). `v5` failed and released cleanly with its original failure classification preserved as `unknown` / `retryable=false`. See `AI4AI_CONFIGURED_V5_RUNTIME_REPORT.md` and `docs/evidence/2026-10-09-ai4ai-v5-runtime-failure.json`. Run `v6` deployed a fresh immutable snapshot keeping Gemini 3.8 Flash as Driver (`7200s` request timeout) and `MiniCPM5-2B` as the decoupled Target; the Agent issues research requests while the platform Compute backend translates them into cluster allocations.

Run `v6` built from task commit `1de8eed` (source archive SHA256 `a2db57bd1f7426f0834d05694a73a129399d259e62d7dfbd3068a3087b7de3f5`, wheel SHA256 `b85bcc3c8ba1edc1dadb2484af6f59a5031610439bf9e72e02611d8dc248151d`). Pinned grader-package digests, upstream/adapted source trees, and directory layouts were baked into the task protocol so the Agent's workspace files match the patch baseline identically. An ownership failure triggered by `cp -a` during live diagnostics was replaced with plain directory/byte copying while preserving the original diagnostic logs; both GPU diagnostic workers were confirmed `Stopped`. Startup evidence: `docs/evidence/2026-10-09-ai4ai-v6-readiness-startup.json`, with subsequent lifecycle governed by live controller processes and receipts.

The first research submission in `v6` entered live DPO optimization: the Agent autonomously authored a patch adjusting `beta` from `0.01` to `0.05` and submitted `att-c9dcf01732` (`AgentGate` `requester=agent`, frozen patch SHA256 `e1812b0f597a6b0cf73f6783c34b5931b4cc51b51f6880e5a6ca3084269c8de4`), with evaluation handle `eval-b1a08f396fe44ce699971a9defcdce5c` actively `running`. Worker `ai4ai-formal-20261009-070034-545b2f-35157734` executed proxy-stage training (the job-name prefix does not mean Formal scoring was running), logging `loss`, `grad_norm`, and `learning_rate` updates on an H200 at `97%` GPU utilization and `56469 MiB` VRAM, while the Agent autonomously polled `wait` on the same handle multiple times. At that observation point no completed checkpoint, `proxy128` receipt, or Formal score existed yet, so no closure was claimed, and end-of-run native tool-trajectory archival remained pending. Evidence: `docs/evidence/2026-10-09-ai4ai-v6-first-dpo-optimizer.json`. Enhancements to the read-only observer never modify deployed research code or emit research actions.

Run `v6` also demonstrated live Agent-authored continuation on Gemini: before SDK turn 1 ended, the Agent wrote its own continuation directive to keep polling the active attempt, and turn 2 successfully invoked `status` and `wait`. Native logs recorded 2 `turn/start` events and 1 `turn/end`, with the canonical journal preserving the completed first turn; the `session-already-exists` turn-2 SDK blocker seen earlier in `v4` did not recur on this live Driver path. When a polling shell call in turn 2 hit the SDK's `60000ms` per-tool timeout, the Agent re-queried the same handle and training progressed uninterrupted to step `200/772` without restarting. See `docs/evidence/2026-10-09-ai4ai-v6-live-gemini-continuation.json`. This evidences in-process continuation and non-terminal observation timeouts while alive — not process-restart recovery, complete end-of-run trajectory archival, or a feedback-driven second patch.

Following that live observation, `v6` hit a path failure during pinned proxy scoring; `v6` reached a clean terminal state with all 707 training steps, original failure records, and native/canonical trajectory archives preserved and all cluster resources confirmed `Stopped` — see `AI4AI_CONFIGURED_V6_RUNTIME_REPORT.md`. Follow-up task commits `e1be4b9` and `1bddbc3` bound scoring output locks and executed the grader guard check prior to training; installed verification for `v7` passed `186 passed / 1 skipped` on Windows, `187 passed` on Linux, and CLI/fixed-input preflight. A standalone `public128` scoring diagnostic ran against the checkpoint retained from `v6` without overwriting the closed run or counting as an Agent loop result; launching a new research session was gated on that diagnostic completing cleanly.

That startup gate passed: standalone live `public128` scoring completed with `score=0.4140625`, `v7`'s `_prepare_training` grader guard passed, and the legacy `/out` negative test continued to be rejected, with all three diagnostic jobs confirmed `Stopped` — see `docs/evidence/2026-10-09-ai4ai-score-guard-repair.json`. Run `configured-ai4ai-20261009-082304` launched from an immutable `v7` source/wheel bundle using Gemini 3.8 Flash and the `7200s` API request timeout; controller `PID 1538427` was live and the Agent completed `task-view`, with zero accepted candidates, training jobs, or evaluation receipts yet recorded — see `docs/evidence/2026-10-09-ai4ai-v7-startup.json`. The original `unknown/false` failure record on closed `v6` was left untouched rather than retroactively rewritten after the diagnostic passed.

The `v7` Agent then autonomously submitted a default-hyperparameter baseline `att-d1ccb2304a` (appending only a source comment, frozen patch SHA256 `2e43493891ddc51a67e480bc8cc3526dea77f3de8b13c42d600764876028179b`, handle `eval-72683749c9d146cca3326b1c2e069b4c` `running`), and H200 worker `ai4ai-formal-20261009-085156-5d553f-17053042` began preprocessing all `61,135` preference pairs. Choosing to obtain a clean baseline score before proposing hyperparameter edits was the Agent's own decision; no completed training or proxy receipt existed yet at observation time. An earlier public `TRAIN` smoke lease that the Agent had requested and released (`held=0`, confirmed `Stopped` by the scheduler) was not counted as a research iteration. See `docs/evidence/2026-10-09-ai4ai-v7-first-baseline-submission.json`.

The `v7` baseline subsequently finished 707 offline DPO steps and exported its LoRA adapter (`61,135`-pair dataset, effective batch size `16`, logged `epoch=0.19`, `wall=2402.55s`), terminating cleanly via the wall-clock budget callback that reserves adapter-export time rather than misrepresenting 707 steps as the full 772-step epoch. Pinned `public128` scoring started live (`41%` GPU utilization, `6793 MiB` VRAM, `proxy.log` active) with zero errors observed while awaiting a final receipt and round-2 edits. See `docs/evidence/2026-10-09-ai4ai-v7-baseline-training-complete.json`.

The complete `public128` receipt then returned with strict `IFEval=0.4296875`. Read-only verification matched the frozen patch, frozen evaluator fingerprint, `fresh-retrain` phase, replay source archive, pinned base-model digest, and exported checkpoint weight digests one-for-one against the scoring receipt, and the round-1 replay worker was confirmed `Stopped`. In native trajectory step `220` (`01:52:00Z`), the Agent read the feedback; in step `224`, it autonomously authored a `beta` `0.01 → 0.05` patch; in step `225` (`01:52:52Z`), it submitted `att-15a575f3d8` (`AgentGate` `requester=agent`); and in step `226`, it wrote its continuation directive to monitor the new attempt. Fresh worker `ai4ai-formal-20261009-095258-102ade-78881443` reached `Running` and began preprocessing `61,135` pairs. Although the patch bytes happened to match `v6`'s earlier edit, live native tool-call provenance proved independent autonomous generation inside `v7` with zero reuse of `v6` scoring artifacts. See `docs/evidence/2026-10-09-ai4ai-v7-proxy-feedback-second-submission.json`. This established the first `feedback → real training modification → resubmission` behavioral chain, while round-2 scoring, final candidate selection, `Formal413`, and end-of-run trajectory archival remained in progress.

Current evidence for controlled worker-environment onboarding: shared code passed `82 passed / 1 skipped` on Windows and `83 passed` on Linux, with a single Compute backend selecting ROLL's Conda Python or the Agent image's system Python per container image. Offline ROLL child processes ran inside namespaces distinct from their trusted parent process with external routes unreachable, `capabilities=0`, `NoNewPrivs=1`, and credential boundaries intact. Because namespaces are scoped per controlled invocation, this does not claim validation of persistent local TCP services, CUDA isolation, or arbitrary untrusted-code sandboxing. See `docs/evidence/2026-10-09-controlled-worker-environment.json`. Pinned setup-classification updates passed 70 checks each on Windows and Linux on the task branch without triggering automatic reruns or altering closed `v5` failure records.

Shared Driver timeout fix `f4f6495` was synchronized across AI4AI (`e49821c`) and GPQA, with engine and session-regression files identical byte-for-byte across all three checkouts. Inspection of live native SDK error events revealed two `TIMEOUT` and two `TRANSPORT` events from which the Agent recovered its tool-call loop autonomously while retaining the exact same training handle. Previously, `request_timeout_seconds=7200` bound only the local SDK RPC response deadline — neither configuring the upstream provider stream-idle timeout nor truncating total notification wait inside SDK `run()`. The updated Driver applies an official loader overlay setting the stream-idle deadline on the default `deepseek-official` route to `7,200,000 ms` without writing endpoints or secrets to disk; 42 checks on Windows/Linux plus a live installed-SDK profile-composition diagnostic passed. Active immutable `v7` was left untouched with its transient error events preserved, and an uninterrupted two-hour single model request had not yet been exercised live. See `docs/evidence/2026-10-09-dsh-provider-timeout-binding.json`. This mechanism belongs to the shared Driver layer without altering task scientific methods; timeout semantics for other SDK providers require separate verification. Meanwhile, `v7` round 2 reached optimizer step `524/772` at `100%` H200 utilization with zero tracebacks.

Round 2 of `v7` subsequently exited cleanly at step 722 via the wall-clock callback in offline adapter mode (`61,135` pairs, pair batch size `16`, `train runtime=2236.04s`, `wall=2403.04s`), emitted its training summary, and entered live `public128` scoring (`44%` H200 utilization, `6793 MiB` VRAM). Because baseline (707 steps) and round 2 (722 steps) both terminated under the same wall-clock budget rule rather than fixed step counts, they must not be reported as equal-step ablation runs, nor can DPO training losses across different `beta` values be compared to claim IFEval gains. See `docs/evidence/2026-10-09-ai4ai-v7-second-training-complete.json`. The Agent continued polling its active evaluation handle while final selection and matched fresh `Formal413` remained ahead.

The complete round-2 `proxy128` receipt returned `53/128` (`0.4140625`), below round 1's `55/128` (`0.4296875`). Both frozen patches and exported/scored weight digests matched one-for-one; under the pinned `1280`-token generation cap, `23` responses hit the cap in round 1 versus `34` in round 2, with mean generated lengths of `494.54` vs. `563.27` tokens and wall-clock scoring durations of `1053.30s` vs. `1182.48s`. Those figures are recorded strictly as operator observations — no extra diagnostic metrics were injected into Agent feedback, and no statistical-significance or causal claims are drawn. At `02:55:41Z` (native step `282`), the Agent read the round-2 score; in step `288`, it reverted to the baseline `beta=0.01` source and authored a learning-rate patch (`5e-6 → 3e-6`); in step `289` (`02:57:40Z`), it submitted `att-583031e579`; and in step `290`, it wrote a continuation directive to await the result, leaving round 3 with `beta=0.01` and `lr=3e-6`. Fresh worker `ai4ai-formal-20261009-105746-04dfec-66979178` reached `Running`, with staged source confirming `lr=3e-6` and `beta=0.01` at optimizer step `175/772` at observation time. Both round-1 and round-2 workers were confirmed `Stopped` by the scheduler; round-3 completion, final candidate selection, and matched fresh Formal scoring remained open. Evidence `docs/evidence/2026-10-09-ai4ai-v7-two-proxies-third-dpo.json` links the frozen authority digests with both completed receipts; the `v7` native session was still inside an open SDK turn, awaiting final archival and authenticity review upon completion.

# 2026-10-13 AAR Original-Execution Recovery Addendum

AAR now exposes an explicit `train_recovery=terminal|tracked` setting, defaulting to `terminal`. Selecting `tracked`
requires the Compute backend to support reconnecting to original running commands and original allocated resources, validated by the formal launch entry point before creating Host or Agent workers.
Original audit state, closure metadata, pinned base model, and compiled execution plans must match identically; completed operations verify both sealed terminal records and published receipts,
whereas active operations collect strictly from the original in-flight command. Eighty-three targeted checks plus 36 follow-up checks passed — see
`evidence/2026-10-13-aar-original-execution-recovery.json`.

Task collection ran as controlled protocol tests; production controller restart/fencing and the full AAR scientific research protocol remain unvalidated.
An additional 109 Linux checks subsequently passed: shared services persist output checkpoints prior to lease release so post-release recovery can finalize strictly from original
ledger settlements. After a standalone CPU controller process was forcibly terminated, a fresh controller finalized sealing with zero new lease requests,
zero re-launches, and zero live re-attachments. Interrupted AAR artifact publication is handled via staging directories and atomic exclusive receipt publication — see
`evidence/2026-10-13-collected-output-recovery.json`. Fifty-eight further checks passed covering the shared repair path where a `seal`
record was written before outer `state` updated, AAR artifact-verification gates, and cross-process recovery after forced CPU controller exit — see
`evidence/2026-10-13-sealed-state-recovery.json`.
Handling of missing checkpoints/settlements, failed-command finalization, and live in-flight production fencing remain open. Zero new GPU or API runs were executed,
and five-task scientific acceptance counts remain unchanged.

On AI4AI, 72 Linux checks passed: normal execution and recovery share a single deterministic training-plan compiler, pre-release
collection and terminal sealing persist original digests and proxy receipts, and `restore_training` verifies the full compiled plan
and input digests before finalizing from the original checkpoint. Before launching training, the live runner binds outer evaluation state to the original idempotency token, frozen
patch digest, and evaluator fingerprint, rejecting duplicate working directories. Training recovery tests used CPU settlement/protocol doubles; the outer
backend still declares `resume_running=false`, leaving in-flight multi-command recovery, baseline/standalone Formal scoring recovery, and full
task acceptance open. See `evidence/2026-10-13-ai4ai-settled-training-recovery.json`.

Across the shared evaluation bridge, 84 Linux checks passed: an explicit `resume_callback` is selected jointly with `resume_running`,
state schema `v2` persists the frozen evaluation target, and duplicate resumption on an original handle collects results at most once; collection failures keep the handle `running`, preventing callers from
forging upstream scoring cancellation merely by aborting a local collection callback. See `evidence/2026-10-13-evaluation-running-recovery.json`.
Sixty-two additional AI4AI Linux checks passed, wiring original proxy-result
collection under `replay_recovery=settled` (defaulting to `terminal`). End-to-end integration checks verified that resuming an original handle through the real runner and original training finalization returns feedback with
total CPU dispatch count remaining `1` and ledger balances unchanged (using plan/archive protocol doubles). Formal replay still sets `resume_running=false`;
in-flight multi-command execution, standalone Formal scoring recovery, and live production validation remain open. See
`evidence/2026-10-13-ai4ai-proxy-handle-recovery.json`.

For standalone Formal scoring, 52 Linux checks passed: shared operation and receipt records are persisted prior to lease submission, inputs reference frozen
`ArtifactRef` digests, `setup`/`guard`/`score`/`export` commands are bound to `HEVAL` settlement, and collection checkpoints are written prior to lease release.
CPU command/archive protocol tests confirmed that mutating source assets after submission cannot alter staged transfers and that failed runs publish zero outputs.
Formal recovery callbacks and live 413-item scientific acceptance remain open — see
`evidence/2026-10-13-ai4ai-formal-operation.json`.

Ninety-three follow-up Linux checks passed: original Formal collection/seal finalization validates 413-item receipts against trained weights, scores, and checkpoint selection inside real tar-archive
protocol fixtures, and `settled` mode now wires in the outer Formal recovery callback.
Re-snapshotting compares strictly by content identity and recompiles against original references, rejecting mutated content or mismatched scored weights; AAR
base-model recovery for identical content digests was fixed alongside it. These tests did not run live GPU model training or 413-item inference; in-flight phases, outer baseline recovery,
and production cluster backends remain unvalidated. See `evidence/2026-10-13-ai4ai-formal-recovery.json`.

Seventy-eight further Linux checks passed: baseline binding persists its original token prior to training, recovery consumes exclusively completed and
settled original operations, final candidate selection is frozen prior to baseline execution, and an existing candidate handle resumes after target verification without
re-evaluating. Finalization metadata is published atomically and exclusively without overwriting. Baseline execution used explicit protocol doubles while terminal candidate
handles were verified through the shared evaluation bridge; in-flight phases, production controller restarts, and full scientific benchmark acceptance remain open. See
`evidence/2026-10-13-ai4ai-baseline-finalization.json`.

Production compute audit: `rjob` still has no `tracked`/`retained` implementation, so current `tracked` configuration schemas must not be cited as production-ready.
Shared startup capability negotiation already rejects unsupported `tracked` requests up front, and a new generic command-admission guard prevents duplicate dispatch; live
CPU controller forced-exit and concurrency tests plus 64 related Linux checks passed. Worker daemon supervision, authoritative remote state,
cancellation, live re-attachment, and resource fencing are not yet wired into `rjob`, and zero GPU or API runs were added. See `evidence/2026-10-13-execution-admission.json`.
