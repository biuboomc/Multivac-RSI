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

## Policy follow-up and fixed Gödel replay

The extraction was committed as `b1848f913e820c4170348c0b0749fc238ff5d5b5`
and propagated to task branches: GPQA `c0dd3ad`, Gödel `7929dd2`,
AIME `950207b`, AAR `44fbd91`, AI4AI shared `b1848f9`. The affected-policy,
generic-adapter, GPQA projection and lifecycle selection passed on each branch:
29 passed, one POSIX case skipped per branch. This does not establish complete
source equality or whole-repository acceptance across task branches.
The snapshot was installed remotely with all five task entry points;
wheel SHA256 `a84958e96947aac4d212bd0fb42f746697e01558d29aa510f3b1644e2e193916`.
Critical source/archive/wheel/installed bytes matched before deployment.
Running experiments retained their original snapshots.

Private failure classification of the prior Gödel Luna run established a
model-availability failure. A single non-benchmark probe with its captured
decoder succeeded on `gpt-6-luna-2026-09-22`: configured max_tokens=65536,
temperature=1.0, 14 actual tokens, unchanged provider timeout. This is only
availability evidence, not a benchmark score.

Fixed replay `godel-fixed-replay-20261010-3d591645f0` is live, its private
solver scheduler job is Running and initial formal evaluation is running.
It replays original run `godel-20261010-3d82488e30`'s explicit selection
`att-e6a0ab7ef2`; Host generated no source modifications. Initial source SHA256
`a78977569f71500b1b972733a00503a01d3c60ebf27299d506033040c343867a`,
selected SHA256 `6dfed67a25125eef1bba64e454d078480da7f1d0ccff6cb80ca7577413393ceb`.
All five captured task/RPC source hashes and evaluator fingerprint matched.
The protocol retains full GPQA166 repeated five times and DROP800 once for
both initial and selected source. The replay receives only the predecessor's
remaining token/GPU/lease budget and original wall deadline; no old ledger is
reset. It is independent fixed verification, not original Agent-session resume.
No formal score is available yet.

Two wrapper startup failures remain retained: `090caf9c2d` used an incorrect
adapter string; `67bef523c8` violated the required `solver.py` basename.
Both were confirmed terminal with no solver jobs, before model evaluation.
The corrected wrapper reads the plugin's exported adapter name and validates
each copied source before execution. No failed directory was reset or removed.
