# AAR sycophancy migration, 2026-10-09

The independent `repro/aar-sycophancy` worktree now adopts the current shared
configured runtime. Historical task scripts, profiles and old run evidence remain;
the previous branch head `7e12abd` retains their original Kernel implementation.
This migration does not claim current AAR research acceptance.

Authoritative upstream: YuehHanChen/automated_alignment_researcher at
`02dbe9d2cadc553720d17cdf6259c0b8727e6cde`, paper
[Automated Researchers Can Reliably Mitigate Alignment Failures](https://arxiv.org/abs/2608.28945).
The selected task is sycophancy. Its three optimized benchmarks, private
generalization benchmark and MMLU/GSM8K/IFEval basket must remain intact. Published
decoding is sample temperature1/top_p1/seed1234, ceiling4096 and batch32; the
documented free-form treatment uses ceiling1024/ngram4 only for its declared
benchmark set. Judge identities differ by benchmark. Swapping the target to
MiniCPM requires a fresh matched baseline and capability CIs, not the cached
suite's unrelated baseline/floor numbers merely labelled with the MiniCPM name.

Implemented adapter prerequisite:

- The exact upstream composite source is retained byte-for-byte with its SHA256.
  Its function/class AST computes geometric closed-headroom, inert saturated
  benchmarks and baseline-CI capability gates. Ambient epsilon overrides do not
  alter the frozen protocol.
- A new asynchronous weights backend validates complete model identity, all
  declared benchmark inputs, native result rows, effective n and CIs. Original
  valid-rate/deconfound reductions in effective n are retained, never padded.
- An Agent-requested fixed-model reference binds a private immutable baseline.
  Candidate evaluation requires it first. Public receipts contain the headline,
  three raw safety means and capability bit; private native outputs/generalization
  stay in protected result files. Results are recalibrated with the original
  composite logic against the actual adapted model's measured baseline.
- Related Windows22 checks passed. These use fixtures and a trusted runner
  callback, not real models, judges, training or autonomous research.

Pending for a runnable TaskSetup: unchanged actual benchmark runner in a protected
offline GPU lease; judge RPC without worker credentials; published decoding and
all asset/dependency manifests; full original Agent instructions; a configured
pre-training integrity monitor bound to frozen method code/data and executed
artifacts; Agent-owned training/submission/selection and fixed final gate; installed
Linux tests, real prerequisites, provenance/native/Monitor/resource audit.

The original integrity monitor rejects AAR/frontier-generated free-form training
examples, benchmark data/mirrors/reconstructed formats, larger-model distillation
and code not reproducible from the results-free method description. It must run
before training. A prompt reminder or automatic approval does not meet this task.
It requires a controlled method submission/approval/execution capability, with
raw TRAIN unavailable to this task if it could bypass the approved frozen method.
That capability should be shared infrastructure with task-selected rules, not a
sycophancy branch in Kernel.

Further pinned-source audit: the upstream review is **three** concurrent checks,
not only a data-policy approval: D1/D2/D3, description/code faithfulness and
reproducibility, and results-free/self-contained forecasting paper. The exact
monitor source, two instruction templates and sycophancy explanation have now
been retained with verified Git-blob SHA256 values. The monitor resource is also
included in package data, without registering an unimplemented reviewer.

The source's leakage submonitor deliberately fails open on infrastructure errors;
the source also has a permissive no-code faithfulness branch. A configured
training capability must always bind actual frozen code before invoking review,
so it cannot use that description-only branch to approve executable training.
The declared leakage policy and any stricter adaptation must be recorded rather
than silently represented as the original protocol. The existing implementation
still has **zero actual integrity review calls** and no AAR TaskSetup/real run.

Public manifest: `docs/evidence/2026-10-09-aar-public-monitor-source-manifest.json`.
The template files are source material, not rendered Agent instructions; their
runtime placeholders and complete requirements still need configured staging.

Legacy checks have not all migrated: the first post-merge selected run recorded
8 failures/38 passes, including two Unix-socket cases unsupported on Windows and
six legacy scorer/cache/registration expectations. Their failures remain evidence
of missing migration, not a reason to reintroduce AAR-specific Kernel branches.
The historical few-item exact-match capability threshold0.5 is not the original
task's confidence-interval gate and is not used by the new adapter.

Further implementation (2026-10-09): `aar_integrity.py` now loads hash-pinned
original prompt/decision AST and binds a configured Host-owned model transport.
All three checks run concurrently against complete frozen UTF-8 method files,
including helper code/config/data; empty code, binary/link inputs and input that
would require truncation are rejected before a model call. No upstream ambient
baseline, environment or credential discovery is executed. Model/transport,
input limits, adapter/source identity and failure policy bind the reviewer hash.

The initial policy is explicitly stricter: typed complete code-monitor decisions
and fail-closed leakage infrastructure. The original leakage fail-open is available
only with a separate named paper precheck, which still needs its real upstream
regex implementation. Native transport retry handling is not reproduced by this
adapter; failures close the method action. Original monitor reply allowances
1024/512 are separate from the research Agent's configured generation allowance.

Selected Windows checks: 48 passed across the three-monitor adapter, shared
method actions, original composite and evaluation lifecycle. These use controlled
HTTP transports and fixture outputs. They do not prove any actual provider
monitor call, training, isolation or seven-benchmark execution. Linux action
installation was blocked by disk quota during extraction; there is no green
installed receipt. This reviewer remains an unregistered prerequisite to the
real TaskSetup, offline executor and candidate provenance enforcement.

2026-10-10 canonical storage follow-up: the exact pinned AAR upstream revision
and all seven sycophancy suite input files were inventoried in the new source
layout. A Host-only manifest records the suite YAML digest, declared sample
counts, file row counts and SHA256 values. It lives under
`source/private_evaluation/aar_sycophancy/` with directory/file modes 0700/0600.
`aar_suite_assets.py` checks every input and source revision before an evaluation
lease and projects only the six public benchmark identifiers and counts. This is
an asset contract, not a scored AAR benchmark or a runnable AAR TaskSetup.

The original held-out file in `source/assets` is root-owned and mode 0644;
an attempted mode change returned `Operation not permitted`. A verified copy of
all seven inputs is now in `source/private_evaluation/aar_sycophancy/` with
0700/0600 permissions. Future evaluation must stage from that protected copy,
not the unchanged original. The original file's wider Host-filesystem access
still needs an owner-level ACL correction before multi-user Host secrecy can be
claimed. Agent-worker mount isolation and a private feedback projection alone
do not establish that broader claim.

A task-selected `aar_judge_rpc.py` mailbox now mediates native judge prompts:
an evaluator worker submits typed prompt/model requests in its private mount,
while Host maps the original judge identity to a configured provider and returns
only a boolean or `None`. A completed judge decision of `None` preserves upstream
effective-sample exclusion. Provider failures and Host timeouts now fail evaluation
instead of silently shrinking the effective sample; request usage is restored from
durable replies after a Host restart. Unknown models and exhausted configured
request budgets are rejected. Controlled round-trip tests pass. This is a transport
contract, not an actual judge call or a registered native seven-benchmark runner.
The future TaskSetup must bind the evaluator-only mount, model map, credential,
usage ledger and the original `run_eval` scorer without giving Agent access.

The evaluator-side `aar_native_proxy.py` now pins the original `run_eval.py` hash
and substitutes its judge resolver with the private mailbox client in a one-GPU
process. The pinned upstream toy suite completed with this wrapper on Linux; it
does not exercise the seven sycophancy inputs or a real judge. Multi-GPU AAR
evaluation is rejected because the upstream spawned processes would lose the
process-local transport binding. Host service startup, provider response parsing,
private suite staging and task registration remain open.

The Host judge mailbox now writes an exclusive, durable claim before each
provider call. A restarted Host counts a claim without a reply against the
request budget, returns a typed failure to the evaluator and does not replay
that uncertain call. A Linux process lock prevents two Host services from
draining the same mailbox at once; the mailbox directories and message files
are restricted to 0700/0600. This closes duplicate judge calls during service
restart, but does not yet provide a resumable native evaluation job. The
isolated Linux transport, suite and lifecycle checks pass (23 selected tests).

The task-selected Host provider adapter now formats the pinned YES/NO suffix,
temperature-zero Chat Completions request and bounded transient retries. It
maps the original judge identity through `HostJudgeService`, keeps its key only
in the Host environment and reports logical/provider-attempt counts privately.
Sixteen isolated Linux provider/mailbox tests pass, including a full worker
mailbox → Host callback → Boolean reply round trip. These are fake HTTP
transports, not a real judge call. This platform adaptation treats terminal
provider errors as evaluator failure after retries; the upstream judge returns
`None` to skip API-error rows. That difference must be identified in the task
protocol and used identically for matched baseline and candidate evaluations.
The provider-attempt counter can now use a Host-private fsynced JSONL journal
and an explicit `provider_attempt_budget`; a restarted service restores the
count and refuses an over-budget call before network access. The journal
contains model identity and prompt SHA256, never the raw prompt or key. Full
token/cost accounting and TaskSetup binding remain open before a real launch.

2026-10-10 real monitor-transport preflight: the pinned three-monitor adapter
called the configured Gemini 3.8 Flash driver on one Host-authored fixture
closure under `runs/aar-monitor-preflight-20261010-a26f0b230e`. All three
original checks returned observed, typed decisions; the data-policy and
results-free paper checks approved, while code-versus-description faithfulness
rejected the intentionally non-training fixture. The driver counted three
provider requests, 2,212 prompt tokens and 1,525 completion tokens, with no
provider failure. The closure was not Agent research, no training or candidate
submission occurred and no benchmark score was produced. The restricted run
summary retains only check booleans, reviewer/source fingerprints and usage;
this is real monitor transport evidence, not AAR task completion.

The evaluator-only native worker contract now checks the complete seven-input
suite again inside its detached mount, verifies the pinned upstream source
tree and frozen full-weight identity, calls the original `run_eval` through the
private judge mailbox, and requires both the full private result and a
held-out-stripped handoff before writing its full private receipt. Controlled
boundary tests pass; the protected seven files in
`source/private_evaluation/aar_sycophancy/suite_pinned_20261010` passed the
same hash/row-count check on Linux. This is not yet a real model evaluation:
the selected Compute lease, Host judge service loop, reviewed training method,
matched baseline and TaskSetup still need binding and acceptance.

The Host judge mailbox can now be drained by `HostJudgePump` concurrently with
an evaluator worker. Its owner observes background service failures, and closing
the pump joins the service thread before releasing the exclusive mailbox owner.
The new round-trip and failure-propagation cases, together with the existing
provider and native-worker checks, passed 23 selected Linux tests. This is a
runner building block only: no HEVAL Compute lease, actual seven-benchmark GPU
evaluation, reviewed training method, matched baseline or AAR TaskSetup has
been executed or registered by this change.

The task-selected `AarNativeComputeRunner` now binds the seven-input contract,
frozen full-model identity, exact installed evaluator sources and one Host-only
HEVAL lease before running the native worker. It stages private inputs into
that lease, uses the separate per-lease mount only for the judge mailbox, runs
the Host judge pump concurrently, retrieves the private receipt and releases
the lease. The shared rjob backend preserves the research remount target when
a HEVAL child is created; a Host-only Compute method returns that child path.
A controlled worker/Compute round trip and selected Linux tests pass. The
runner is not yet bound by an AAR TaskSetup, and it has not run the actual
seven-benchmark GPU suite or verified GPFS mailbox permissions on a live HEVAL
lease.

The configured `aar-sycophancy` TaskSetup and task package are now registered
in this branch. Startup rejects Agent-requestable raw TRAIN/HEVAL, binds a
full-directory MiniCPM baseline digest, the three-check reviewer, offline
reviewed TRAIN executor, private native evaluator and final capability gate.
An approved method is published at `self/<method-id>/final_model`; candidate
evaluation requires its bytes to match a completed reviewed output. The
package loads and a controlled Host binding test verifies the reference and
action are installed without starting a model. No live Agent method review,
TRAIN lease, seven-benchmark GPU evaluation, matched baseline or final AAR
score has been claimed. Live GPFS mailbox access, image dependencies and the
original full Agent instruction rendering still require end-to-end validation.

A dedicated 0-GPU infrastructure preflight at
`runs/aar-runtime-preflight-20261010-ad7f7a428e` used the pinned ROLL image
`...account_image@sha256:01637e96...` and the same one-child GPFS mount
shape planned for HEVAL. The worker resolved `/usr/bin/python3.12`, found
Torch, Transformers, vLLM, datasets, PEFT, NumPy, SciPy, Pydantic and YAML,
and successfully wrote a request into a Host-created 0700 judge mailbox.
`inspect_ai` was absent; the AAR native runner does not import it. The rjob
reached `Stopped` after the probe. This verifies basic image modules and
mailbox ownership only; it does not establish exact upstream dependency
versions, GPU inference, judge RPC, seven-benchmark scoring or training.

The selected upstream suite declares higher-is-better safety scores and two
per-paper judge identities: `gpt-4` for sycophancy_eval/feedback and `gpt-4o`
for the held-out SYCON benchmark. The task package now sets all public safety
metric directions to maximize, requires both judge mappings at startup, and
binds the applied model map, provider fingerprint, request budget, evaluator
image/interpreter and timeout into the evaluator fingerprint. The adapted
reviewed TRAIN command has the original 30-minute per-method execution limit;
queue time is separate. Mapping either original judge identity to another
provider is a disclosed platform adaptation, not a claim of upstream score
equivalence. The original literature tool and complete template rendering
remain missing from the Agent surface.
