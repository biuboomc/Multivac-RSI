# Driver protocol and reproduction status

The full platform goal remains active. This record describes actual progress
and pending acceptance, not completion of the five reproductions.

## Shared changes

- `c45abc4`: configured API protocol/output-limit spelling; shared allowance
  128,000 after the user accepted the largest provider-supported value. The
  original per-model hidden clamp remains removed.
- `708d6a1`: preserve the complete DriverSpec through Harness startup; record
  the actual constructor choice in private native evidence.
- `2a282ec`: preserve frozen DriverSpec at the real worker entrypoint; centralize
  environment-only compatibility fallback. Explicit runtime settings take
  precedence over conflicting environment aliases.
- All five task branches received these shared changes. Relevant Windows66
  checks passed. Installed Linux readiness checks passed for Gödel V7, AIME V7
  and AI4AI V12; those checks did not allocate resources or call providers.

## Actual provider/entrypoint evidence

Gemini real streaming rejects more than 65,536. Luna rejects more than 128,000.
The user's subsequent maximum-available instruction supersedes the initial 256k
deployment. Luna Chat Completions rejects reasoning with function tools; its
Responses path accepts 128,000 and supports tool continuation in a synthetic SDK
check. The complete production entrypoint then exposed two platform assembly
bugs: separately losing protocol fields in Harness and worker startup.

AI4AI V9, V10 and V11 are terminal failures with zero completed research attempts
and stopped owned jobs. V9 hit Gemini's output cap; V10/V11 sent the incorrect
DeepSeek route (`thinking`) because of the lost fields. An initial `eval.status`
Gate entry was the runner's progress read, not proof of a model research action.

After fixing both boundaries, the installed production entrypoint records the
correct Luna constructor but the gateway returns HTTP503 `No available channel`.
The same complete entrypoint with deliberate conflicting aliases succeeds with
Gemini at 65,536 and verifies an actual tool-written marker. Provider and stream
timeouts remain 7,200 seconds. These are synthetic infrastructure checks, not
model training or formal task scores.

Counting correction: `external_provider_calls: 1` in the older SDK probe V4 means
one `SDK.run()` invocation, not a verified count of HTTP requests. It exercises
tool continuation and can contain multiple requests. The production-entrypoint
probes use `external_sdk_turns` and explicitly mark provider request count as
unverified; no benchmark calls occurred.

## Live research runs

AI4AI V12 starts from the verified source/wheel with an explicit Gemini
availability override, 65,536 tokens and 7,200 seconds:

`/home/account/ai4ai-dpo-private/configured/configured-ai4ai-20261009-205737`

Controller at launch: `1685186`. Last scheduler/process check confirmed the
controller and its owned CPU driver job running. No completed new training loop
or Formal result is being claimed. Its source contains the original long Formal
requirements; the actual Agent-selected recipe and fresh-retrain still need
real acceptance.

Follow-up: AI4AI V12 has now queried `eval.task_view` and `eval.last_result`,
beyond the runner's initial status read. It remains live with no completed
training candidate yet.

Gödel V2 remains live with its original 8,192 driver and 512 evaluated-policy
allowances; its frozen identity was not modified. Its measured validation
reference is GPQA20/32 (.625), DROP .849734375. Two completed code candidates are
GPQA4/32 (.125), DROP .79341015625 and GPQA27/32 (.84375), DROP .84430234375.
The Agent selected `att-3d8f8b2231`. These are the validation subset results,
not full166x5+DROP800 formal acceptance. The reference/failed provider attempts
remain retained. A helper's `baseline_receipt_present:false` reads an obsolete
field; it does not negate the actual completed reference receipt.

Follow-up: the actual sealed Agent report is `ok:true`, `stop:agent`,
`completed_attempts:2`, and its owned driver job is Stopped. The Host controller
remains live in the configured post-selection formal protocol, with an owned
solver evaluation job Running. Do not treat the stopped driver as termination
of that formal evaluation. The full166x5+DROP800 outcome is still pending.

AIME V3 remains live with its frozen 8,192-token driver. Its official 30-question
reference is 12/30 (.4). It has requested several compute leases but has no
completed training candidate or selected final_model yet. Its fixed official
16,000-token target scoring protocol was not changed by the driver work.

Replacement Gödel/AIME V7 packages are installed and checked, with Luna128,000
configured and Gödel's independent Gemini policy at65,536. Replacement guards
require the existing run to become terminal and release its owned resources.
The current Luna channel503 must also be resolved or an explicit available
driver chosen before starting those packages.

## AAR progress and next work

The AAR branch froze the exact upstream monitor, two instruction templates and
sycophancy explanation against the pinned Git blobs (`d841375`). Source audit
confirmed three checks: data provenance, faithful/reproducible code versus
description, and results-free/self-contained method paper. The original leakage
monitor has a distinct fail-open infrastructure policy; actual frozen code is
required to avoid the no-code faithfulness shortcut. No AAR integrity model call,
protected benchmark runner, TaskSetup or real Agent/GPU run is being claimed.

Next: verify AI4AI's actual research requests and long Formal execution; audit
Gödel's selected solver and full formal lifecycle; diagnose AIME's Agent-side
execution failures without supplying its training method; implement the shared
frozen method submission/review/execution capability and AAR native protected
runner; continue the full plan's shared SDK, recovery, budget, LLM/VLM/Agent,
recursive RSI and external-user acceptance requirements.

Evidence: `docs/evidence/2026-10-09-production_entrypoint_*`,
`2026-10-09-luna_sdk_maximum_probe_*`, installed readiness receipts and
`2026-10-09-runtime_supported_maximum_v12_state_20261009.json`.

## Later terminal and storage observations

Read-only follow-up confirms Gödel V2 is terminal: its Agent selected a code
candidate after two completed validation attempts, but the platform report is
`ok:false`, `stop:task_finalization_failed`. The fixed full formal protocol
failed in the initial/reference phase with a provider connection interruption.
All owned jobs are Stopped. Process `status:complete` is not task acceptance.

AIME V3 has now failed and its controller is absent; all owned jobs are Stopped.
The broker retains the official 12/30 reference, zero completed research
candidates and no selected attempt. No new final_model acceptance is claimed.
AI4AI V12 remains live and has submitted a first evaluation request; that request
alone does not prove a completed training candidate or Formal pass.

Both storage paths are constrained: the root filesystem has approximately20KiB
free, and shared storage remains below1GiB. AAR action installation failed during
extraction with disk quota exhaustion, before an installed wheel/test receipt.
The AAR branch now has a task-selected three-monitor reviewer (`e8a7396`), with48
selected Windows fixture checks, but no real monitor/training/benchmark acceptance.

The user explicitly requests a **read-only list of old experiment directories**
and will perform cleanup personally. Do not delete old experiment directories or
rerun cleanup helpers autonomously. A local manual-review list records27.35GiB
of failed AIME snapshots on root,46.98GiB of zero-attempt GPQA debug snapshots on
shared storage, optional older checkpoint weights and paths to preserve. Logs,
methods, Monitor/native evidence, fixed original assets, active V12 and the
recorded five-round GPQA candidates are excluded from blanket cleanup.

Local inventory/report:
`D:/test_for_skill/artifacts/rsi-gpqa-v2-20261008/DELETE_CANDIDATES.md`.
Shared-disk scans of unrelated research directories do not establish their
deletion safety. The observed lack of a process reference cannot prove absence
of future dependencies. New training must wait for actual usable storage;
independent local platform work remains possible and the overall goal is active.
