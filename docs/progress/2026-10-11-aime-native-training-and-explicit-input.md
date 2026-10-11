# AIME training evidence and explicit-input helper

Read-only audit of `aime-20261010-8e3d3cc5e4` verified the retained native archive
against its original retention digest and rehashed both frozen final_model trees
against Broker candidate digests. No model, training or evaluation was executed.
The new private report is `operator_verification/aime_training_native_linkage_audit_20261011.json`.

Native tool/result call IDs link a completed2-step smoke to
`train/test_out/final_model`, a different directory from selected round1. Requests
for200 steps on round1 are present; their initial results do not prove optimizer
completion. Current round1 log contains an existing-output error. That error
cannot refute an earlier successful run, but it cannot substantiate the selected
candidate's Agent-authored200-step receipt either. Current round2 log and native
poll results record350 steps/finite displayed losses and merging/saving. They do
not independently prove all optimizer inputs or complete exclusion of forbidden
data. The selected11/30 score and two-candidate autonomous selection remain real
evaluation evidence; recipe verification remains incomplete.

The starter helper previously selected four built-in arithmetic rows if data was
missing, and silently sliced data to the requested step count. It now requires
explicit nonempty input, hashes the parsed byte snapshot, retains every supplied
row and records actual tokenized inputs/consumption. CLI config controls LoRA
parameters and source/output; no task ID or unconditional AIME-data exclusion
assertion is embedded in the receipt. Missing dependencies cannot cause a
fallback training method. Output remains a new full-model directory.

Generality review: no Kernel/Agent loop/Compute/evaluation changes were added.
Input schema, model training and LoRA defaults belong to the replaceable training
helper. Host does not author samples or the next method. AIME exclusion and
official scoring remain task plugins. Shared training evidence should be designed
across GPQA, AIME and Formal before adding any task-specific gate to Kernel.

Windows27 input/lifecycle/model identity checks passed. This validates rejection
and snapshot semantics, not GPU optimization. New helper GPU execution and new
Agent-owned AIME/common-version acceptance remain pending. Old episodes,
receipts, first-round failure log and fixed evaluator results remain untouched.

Installed current runtime993c0e8 passed460 Linux common/task checks in
`process-identity-contracts-20261011-96947aaa72`; core installed modules were
compared against the committed source. This includes the explicit input checks,
not real helper optimization. Wheel SHA256:
`304474c06413d81fa0b6acd13facea30d7556d1485644700622eed84852a6c90`.

Independent GPU helper diagnostic `aime-explicit-input-proof-20261011-10727b064d`,
controller1924769, uses the configured AIME train image/interpreter and original
MiniCPM source, with explicit retained Agent-authored752-row data. It requests
1GPU/8CPU/128GiB and verifies2 steps only; no full-dataset epoch, official score,
research decision or new Agent loop is substituted. Observe the exact live
handle until terminal and independently verify lease/scheduler release.

Terminal helper diagnostic passed9 checks: CUDA, exact data snapshot, all752 rows
retained in memory (not silently sliced), independently reconstructed optimizer
input digest, consumed indices0/1, two completed steps, finite losses, saved full
weights and no unsupported data-exclusion assertion. Losses0.6184197664 and
0.8014853001; two merged safetensors shards totaled5,033,557,072 bytes and were
hashed before release. Optimizer input SHA256
`0be62406d47a97c540e43fc5b97c2c7d3362be7b44d8ee1308b93ef4161d0214`.
Verification artifact SHA256
`de1526a0dfbe093c01a631a6213d5791d1979f44864ea1a69e6c92764fcc1845`.
Lease51c0124166ee released; scheduler job
`aime-starter-proof-20261011-131801-6ea903-82402532` independently Stopped,
replica f8vph. Receipts/logs retained; worker-local diagnostic weights were not
promoted as a research candidate. No provider/evaluation call or research
selection occurred. This does not retrospectively substantiate old round1's
200 steps or prove a full epoch. New common-version Agent acceptance is open.
