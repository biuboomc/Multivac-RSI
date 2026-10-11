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
