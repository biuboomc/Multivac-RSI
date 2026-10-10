# Common branch synchronization and Broker policy extraction

The previous turn was progress: it added tested shared task plugins, verified
real native VLM calls and a two-round Agent loop, and completed Linux checks.
The current active goal is not complete.

## Branch synchronization

Task-specific startup registrations were retained during cherry-picks. The
new generic workspace setup was added without inserting absent task modules.
Old matrix/status documents were replaced with shared evidence notes. No
research controllers were restarted, and no user storage was cleaned.

| Branch | Verified sync head | Selected validation |
| --- | --- | --- |
| `repro/rsibench-gpqa-diamond` | `17d98a2` | 67 passed |
| `repro/godel-gpqa-drop` | `8d880eb` | 76 passed |
| `repro/posttrainbench-aime2025` | `3e481b9` | 79 passed |
| `repro/aar-sycophancy` | `35ce3b8` | 81 passed, 1 POSIX case skipped |
| `repro/ai4ai-formal-shared` | `d1b4deb` | 71 passed |

Every selection covered configured startup, workspace binding, gateway
policy, Inspect native behavior and the corresponding task adapter tests.
These are contract tests, not new formal benchmark closures. Generated local
uv lock files were retained untracked rather than cleaning user storage.

## Kernel policy extraction

EvalBroker no longer branches on GPQA, AI4AI, Gödel, AIME or a specific native
library name. Profile compatibility behavior is resolved by registered/frozen
configuration: GPQA owns its private-input/result projection and mandatory
checkpoint inference; source policies require a bound source scorer.
Native synchronous adapters are selected from registry declarations.
The configured async loop is unchanged. Custom named-policy and unknown-name
negative tests passed, together with existing Broker, private GPQA projection,
checkpoint-submission, generic adapter and task-package checks.

This is a compatibility extraction, not a claim that all task adapters are
physical-environment independent: several startup/IPC plugins still reference
backend-specific shared-directory helpers. Their migration to public Compute
workspace bindings remains required. Genuine running-handle recovery,
cumulative budgets, full runtime isolation and recursive replay remain open.

## Live reproduction evidence

AI4AI `ai4ai-20261010-1ce2c09a27`: first Agent patch `att-999d88587b`
completed public128 proxy replay at 0.421875. Source SHA256:
`ee050e1ec78f6f5febeec290d9212322131dd4954a5bcd78b487d5b14adf0dab`.
A second candidate `att-da5eeaa1af` is running; selection is still null.
Actual scheduler query identified a pending private GPU job and a live Agent
job, rather than inferring failure from a long observation wait.

AAR `aar-20261010-e6eccae5e6`: reference remains running, native judge replies
at 200 completed in the latest snapshot. Three substantive SFT method proposals
and multiple protocol probes have been submitted by Agent; several probes
were approved, but no approved method has executed or produced a retained
trained output yet. Private method text and reviewer evidence were not emitted.
Both controllers remain live; original handles and directories are retained.
