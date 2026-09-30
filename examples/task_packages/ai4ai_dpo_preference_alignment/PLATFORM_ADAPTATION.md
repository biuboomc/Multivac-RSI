# DPO platform adaptation record

This is an in-progress record, not a completion claim. DPO must pass the real Agent and Formal checks before this task closes.

| Concern | Shared platform capability | DPO task-specific configuration or adapter | Current verification |
| --- | --- | --- | --- |
| Driver versus trained model | CPU main-Agent lifecycle and GPU resource leases | Gemini driver; fixed MiniCPM5 policy; DPO training image | Real Gemini tools and one complete MiniCPM train/proxy cycle verified; recovered Agent has read its feedback |
| Candidate submission | AgentGate, immutable submission copies, EvalBroker code-scorer hook | UTF-8 source patches; editable training method; source-only patch screen | Frozen-submission regression and source screen pass |
| Evaluation and feedback | Host-owned evaluation, projected aggregate feedback, explicit final selection | proxy128 and Formal413 strict IFEval; fixed generation/checker; source replay | Agent methods scored 54/128 and 53/128 and both feedback reads are verified; full baseline Formal is 158/413; candidate Formal pending |
| Outer loop | Inventory-driven iteration scheduler and configurable stopping policy | Code submissions, minimum 2 / maximum 3 attempts; revision instructions | Two real different methods and feedback between them verified; final selection and full closure pending |
| Fresh retraining | Compute leases and artifact transfer | Fixed model/data start; source patch reapplied; exploratory weights excluded from Formal | Baseline pristine 772-step train and artifact transfer verified |
| Checkpoint selection | Artifact evidence retention | Latest up to three checkpoints; immutable evaluator selects best valid score | Full baseline selection completed; candidate selection and Formal checkpoint selection pending |
| Runtime isolation | Separate Host/Agent mounts and Host-only leases | Full IFEval stays private; Formal training/scoring are separate workers; network namespace required | Lease/mount tests and real unshare checks pass; full boundary audit pending |
| Budget | Per-Host resource accounting and lease limits | Proxy reservation in addition to Formal train/score budgets; one GPU, 8 CPU, 128 GiB per training/scoring lease | Pilot and baseline resource receipts verified |
| Recovery and evidence | Host-only completed-code receipt restoration; sanitized session archives; resume sandbox policy; custom-provider native-tool configuration | Validate proxy128 receipt and immutable method digest; restore prior attempt count and public feedback | Prior attempt actually restored without training; new Agent read feedback; final recovery closure pending |

Promotion candidates for the common platform core are the code-scorer hook, immutable code payloads, generic feedback iteration/final selection, and resumed-turn/evidence fixes. The benchmark dataset, source patch restrictions, DPO training commands, fixed MiniCPM inputs, IFEval metrics and checkpoint rule belong in the task package or its adapter. Feature changes remain on this reproduction branch until integration and broader replay checks finish.
