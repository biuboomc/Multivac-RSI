# Gödel task source review

Preparation only: dedicated reproduction execution remains queued after DPO closure.

## Verified sources and downloaded assets

- Official repository: https://github.com/Arvid-pku/Godel_Agent
- Paper: https://arxiv.org/abs/2410.04444 ; full text read from https://arxiv.org/html/2410.04444v3 . Identity/title manually verified against arXiv HTML and the repository citation; this is direct source verification, not a claim that an automated verification helper ran.
- Downloaded checkout: `control-host:/mnt/shared-storage-user/account/rsi/godel-upstream`.
- Pinned commit: `bbb508796be31c7140cdfc7106efd830a1324242`.
- GPQA CSV SHA256: `41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305`.
- DROP gzip SHA256: `7a58d35552dc476699d87ee8af0254f63e9f00f5a7f6b8b033e11c933157e186`.

No environment dependencies were installed during this preparation. Requirements list numpy, tqdm, pandas, openai==1.2.0 and backoff; DROP source also imports scipy.optimize.linear_sum_assignment, so the requirements file is incomplete for the chosen task pair.

## Paper versus current source

The paper proposes recursive runtime self-modification through introspection and monkey patching. Both the solving policy and the improvement algorithm can change. It reports six independent improvement cycles per task, each with up to 30 iterations. The paper uses GPT-4o for the improving Agent and GPT-3.5 for the constrained evaluated policies; current source defaults to gpt-4.1-mini for initial solvers. Our authorized model adaptation must keep driver and evaluated-policy model settings separate and must not claim exact original-model numerical replication.

The platform target is Agent-authored solver-source improvement without MiniCPM post-training. Its implementation should preserve editable Agent logic where required by the task, and must not turn a fixed synthetic-data/weights workflow into a purported Gödel reproduction. Published best-policy code must not be inserted as a human-authored candidate.

## Task semantics to preserve

| Task | Public validation | Final test | Task construction and metric |
| --- | --- | --- | --- |
| GPQA Diamond | First 32 CSV rows | Remaining 166 rows; paper evaluates five times | Choice shuffling with random seed 0; domain included; A/B/C/D extraction and accuracy |
| DROP | 128 examples | Next 800 examples; paper evaluates once | Remove first and last source examples, seed-0 shuffle, one-shot context; upstream DROP normalization and optimal span alignment, mean F1 |

The checked source GPQA path is `src/task_gpqa.py`; DROP is `src/task_drop.py`. GPQA does not randomly select the first 32 rows: it shuffles answer choices while retaining CSV row order. DROP uses the shuffled sliced source after excluding the endpoints. A smaller pilot is not evidence of completing these full task contracts.

Important current-source discrepancies: DROP first slices 128 examples and then further truncates them to 20 at `src/task_drop.py:96`. This is a debug-scale validation set and must not be reported as the paper's 128-row validation. The Agent source stops at 100 evolve calls rather than the paper's maximum 30 iterations per cycle, and its default driver call uses o3-2025-04-16. Task selection and iteration limits must be explicit task configuration. `action_evaluate_on_task` also refers directly to task_mgsm for best-result bookkeeping; a GPQA/DROP adapter must remove that task-specific coupling rather than silently store the wrong task's state.

Upstream evaluate methods may automatically run test evaluation after validation thresholds and return the test score during search. For platform evaluation isolation, any decision to seal the final test until selection must be documented as a deliberate protocol adaptation. Public validation feedback may include detailed examples under the upstream contract; this should be a task configuration, not an accidental global feedback restriction.

## Platform adaptation questions to resolve on the dedicated branch

Shared mechanisms already exercised by DPO include immutable source submissions, feedback iteration, explicit selection of earlier candidates, Host-owned evaluation, recovery and session evidence. Gödel additionally needs a controlled inference capability for executing candidate solvers, clear separation of driver versus solver budgets, multiple task metrics and repeated stochastic evaluation evidence.

Candidate solvers need inference access while remaining unable to read hidden answers or mutate the evaluator. Merely omitting a Host IP is not isolation. The task must explicitly verify the filesystem and inference boundary; a candidate and answer-bearing evaluator in the same unrestricted Python process would not meet it. Keep candidate source and inference requests separate from Host-private answer data, and retain actual self-modification/feedback traces.

Final deliverables remain a dedicated branch task package, matched initial-solver baseline, actual Agent revisions and selection, full GPQA and DROP evaluation receipts, and a shared/configuration/platform-improvement matrix.
