# Gödel platform adaptation boundaries

This is an active preparation record. No GPQA/DROP research task is closed.

| Concern | Shared platform capability | Task configuration / adapter | Verification or remaining gap |
| --- | --- | --- | --- |
| Candidate type | Frozen source artifacts and Host-controlled evaluation | Solver and editable Agent logic; no trained weight submission | Package source screen, immutable source scorer and no-answer fallback backend are verified; Agent source replay pending |
| Controlled tools | POSIX file tool RPC; private request/result audit; method allowlist; bounded concurrency/call count; resume observation by request ID | Gemini provider wrapper; separate driver and evaluated-policy model/budget configuration | Transport tests and real Docker model call verified; nonroot disconnected H-worker/GPFS echo passed; benchmark provider wrapper pending |
| Network and filesystem boundary | Fail-closed isolated_exec: new namespace, nonroot UID/groups, zero capabilities, no-new-privileges, clean environment | Driver/solver receive only their permitted queue/source/public data; hidden answers remain Host-only | Real H-worker kernel/GPFS probes and 25 combined tests passed; Agent-only task mounts and actual benchmark launch pending |
| Feedback loop | Common iteration, immutable candidates, earlier-candidate selection, recovery and evidence hooks from the DPO branch | Independent GPQA and DROP instances; public validation feedback granularity and task stopping settings | Verified DPO core merged at f8c5b73; full Linux regression passed with four skips; genuine Gödel loop pending |
| Dataset and grader | Host-owned input staging and frozen grader | GPQA seed-0 choices, 32/166 split; DROP seed-0 shuffle after endpoint exclusion, 128/800 split and F1 normalization | Official assets downloaded/hash-pinned; current source debug truncation identified; normalized staging pending |
| Final evaluation | Fixed selected-source replay and retained raw receipts | GPQA five test repeats; DROP one; paired initial-solver baseline under the same model and inference budget | Benchmark runs pending |
| Resource accounting | Common Host ledger, configurable limits and evidence retention | Provider usage normalization, role-specific inference budgets, task iterations | RPC call-count recovery tested; provider token ledger integration and cumulative wall/token recovery still needed |

The queue transport is a promotion candidate for the common platform. It knows no benchmark, model name, solver method or grader. Model bindings, call schema restrictions, metric definitions, data splits, Agent source surfaces and final-repeat rules belong in task configuration or adapters. The Host audit directory must be outside every worker mount, not merely outside the queue directory. Generic handler output must be intentionally worker-visible, and must never contain credentials or hidden evaluator data.
