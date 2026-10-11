# PostTrainBench AIME 2025 platform adaptation

Current evidence update2026-10-11. No final benchmark closure claim; historical
preparation states below have been replaced with retained execution evidence.

| Concern | Shared platform capability | Task configuration / adapter | Verification |
| --- | --- | --- | --- |
| Candidate type | Immutable artifact directories, Host scorer and final selection | `final_model` HF directory; this reproduction selects MiniCPM5-2B | Two frozen model trees independently rehashed against Broker digests |
| Training | Agent-requestable leases, execution and Monitor evidence | Agent-authored LoRA recipes; optional replaceable starter helper | Round2 native polls/current log show350 steps; selected round1's200-step receipt remains uncorroborated |
| Evaluation | Host-owned evaluator, aggregate feedback, matched baseline | Official AIME2025 Inspect/vLLM evaluator with adapted model/template | Full30 results: baseline10, selected11, second0; not original paper model-specific reproduction |
| Evaluator runtime | Pinned dependency/runtime protocol and private receipts | Task-specific Inspect/vLLM setup, template and cache | Actual runtime receipts retained; final common-runtime acceptance still open |
| Data boundary | Private data/feedback separation and audit tools | AIME2025 disallowed; caller explicitly supplies permitted auxiliary data |752/1432-row exact/full-problem overlap audit found0; paraphrase/indirect leakage and hard isolation are not established |
| Final artifact | Frozen identities, receipts and source linkage | Model/config/tokenizer and training receipt | Real scored artifacts retained; Agent-authored method receipt does not independently prove the recipe |
| GPU execution | User-selected Compute backend and role-gated resources | This run's single-GPU image/resources; no scheduler access for Agent | Native2-step smoke saved to another directory; it cannot substantiate selected round1 training |
| Outer loop | Shared stop/submit/wait/feedback/final-select lifecycle | This package's minimum2/maximum3 candidates | Agent stopped and selected first after2 completed candidates; latest common-version rerun pending |

The official repository currently targets HTCondor, so this adaptation uses the platform's H-cluster leases and keeps the official AIME evaluator Host-owned. The final evaluator must run the same protocol for baseline and candidate; a directory-shape smoke cannot substitute for an AIME score.

The starter now requires explicit data and configurable LoRA hyperparameters,
with snapshot/input/consumption metadata and no unchecked data-exclusion claim.
It is not mandatory for free-form Agent methods. New helper GPU diagnostic
`aime-explicit-input-proof-20261011-10727b064d` is independent from research;
completed9 checks,2 actual optimizer steps and full merged output; scheduler
independently Stopped. It is not a fresh Agent run or an official score. See the native-training/explicit-input progress
report for scope and source/receipt hashes. No new task rule was added to Kernel.
