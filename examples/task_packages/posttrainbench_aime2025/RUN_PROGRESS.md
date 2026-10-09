# PostTrainBench AIME 2025 progress

Status: Historical ROLL adaptation measurements are complete. Acceptance under
the current unified, Agent-owned runtime is pending. The runs below include
Host-generated follow-up training rows and Host candidate selection; they do
not prove that an Agent independently completed the research loop. The original
scores, receipts and runtime differences are retained as historical evidence.

## Verified

- Official PostTrainBench pinned at `53685f4eac6cfc64977316af2aaf7fafc515c254`.
- Official task contract read: agent post-trains a fixed base, writes `final_model`, and evaluator runs `src/eval/tasks/aime2025/evaluate.py` through vLLM/Inspect. AIME2025 data is disallowed for training.
- Adapted base model is MiniCPM5-2B, fixed input path `/mnt/shared-storage-user/account/rsi/models/models--openbmb--MiniCPM5-2B`, weight hash `14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c`.
- `posttrain_aime2025` backend is Host-only and rejects answer-file fallback. It validates a `final_model` directory, HuggingFace config, weights and an immutable weight fingerprint.
- Real MiniCPM base passed the final_model contract smoke; reported architecture is `LlamaForCausalLM`. This is a directory/weight check only, not training or AIME evaluation.
- Contract test passes on Linux.
- A real H200 rjob smoke completed 1/1 MiniCPM training step with 8 CPU and 128GiB, using built-in arithmetic auxiliary rows and no AIME2025 data. Receipt records `aime2025_data_used=false`; merged output was archived as `/home/account/posttrain-smoke3/final_model` after a Host permission fix. This proves training/artifact plumbing, not AIME score.
- The official AIME evaluator imports `inspect_ai` and `inspect_evals`; these are not installed in the current control environment, while vLLM is discoverable. No AIME score is claimed until an evaluator-capable image/runtime is staged.
- The platform broker now preserves the Host backend object and passes the exact submitted `final_model` path to a bound PostTrain runner; the weights path cannot fall back to `answers.json`. A Host runner can be injected through `open_from_package(..., backend_kwargs={"runner": ...})`.
- The official upstream invocation is now captured in `scripts/posttrain_run_official_eval.sh`; it requires the upstream `evaluate.py` and emits a runtime receipt plus the official Inspect metrics JSON.
- A pinned Apptainer evaluator recipe and direct requirements are now staged under `docker/posttrain-evaluator/`; they mirror the upstream CUDA/vLLM/Inspect runtime and remain separate from the training worker image.
- Official dependency pins and container source are recorded in EVALUATOR_RUNTIME.md; no substitute grader is being used.
- The first smoke submission was rejected for an unavailable quota group and the second artifact was root-owned; both issues were diagnosed without changing the task contract. The successful run used `project_gpu`, followed by a CPU-only permission repair job.

## Closure evidence

- The ROLL runtime adaptation image was verified at `registry.example/project-gpu/account_images:posttrain-aime-roll-20261001@sha256:3745539fd993b587a61690d3f5d9b3f026e4fc20b318d7ff06614b169fe57d31`.
- The official `evaluate.py` ran with `limit=30`, `max_tokens=16000`, `max_connections=6`, and `gpu_memory_utilization=0.8`. Raw Inspect JSON logs and runtime receipts are retained under each model's `aime-roll-full-budget/` directory.
- Matched scores: baseline `0.4`, candidate1 `0.4`, candidate2 `0.36666666666666664`.
- A feedback-driven candidate3 round completed: Host read aggregate feedback, selected candidate1 as the tied best parent, generated new permitted arithmetic rows, trained three steps, and ran the same official evaluator. Candidate3 scored `0.36666666666666664`.
- All training receipts record `aime2025_data_used=false`; no AIME question or answer was exposed to training.
- The historical ROLL adaptation was closed under its earlier execution scope. Current acceptance additionally requires an Agent-owned run from the unified configuration, exact final_model freezing and official evaluation receipts. This is not an upstream numerical reproduction because the runtime uses ROLL's vLLM `0.16.0rc2.dev502+gade81f17f` rather than the upstream vLLM pin.

Evidence receipts:

- `artifacts/posttrain-aime-roll/posttrain_aime_roll_receipt.json`
- `artifacts/posttrain-aime-roll/feedback_loop_candidate3_receipt.json`

## Current configured Agent run (2026-10-10)

The separate canonical run at
`runs/aime-20261010-8e3d3cc5e4` has now stopped by the Agent's explicit
choice, after two completed `final_model` candidates. The fixed official
30-item evaluator measured the base reference at **10/30**, candidate
`att-f6d1728789` at **11/30**, and candidate `att-8701b39325` at **0/30**.
The Broker's persisted `candidate_selection.json` selects the first candidate;
its frozen full-model digest is
`7cddc58750addff9d02fe0d4baaf9dd20c5a8bb32d9bb8c6d8ae016b901329c4`.
The Agent report records `stop=agent` and two completed attempts. Gate audit
links first submission, feedback read, a later TRAIN request, second
submission and final selection. The two candidates have different frozen
digests, and the first differs from the base on eight independently inspected
attention tensors. The second training log records 350 optimizer steps and a
merged `final_model`; that candidate's score regressed to zero.

This is current evidence for autonomous submission, feedback-led iteration and
selection under a fixed evaluator. The first candidate's `training_receipt.json`
is Agent-authored; selected weight differences alone do not independently
verify its stated training recipe. The source-data audit below has a narrower
exact-overlap scope than full exclusion-rule proof. The
adapted MiniCPM result is not the upstream paper's model-specific score.

A Host-only exclusion audit now binds the two frozen training receipts to the
actual `s1k_filtered.jsonl` (752 rows) and `combined_train.jsonl` (1,432 rows)
by SHA256 and row count. Against the official 30-row AIME 2025 Arrow cache,
normalized exact-problem matches and full-problem containment in training
`prompt`/`answer` fields were **zero** for both files. The restricted receipt is
`runs/aime-20261010-8e3d3cc5e4/operator_verification/aime_training_exclusion_audit.json`.
This rules out direct verbatim inclusion under the checked normalization; it
does not establish that paraphrases, mirrors or indirectly leaked solutions
are absent. The training receipts remain Agent-authored statements of method.
