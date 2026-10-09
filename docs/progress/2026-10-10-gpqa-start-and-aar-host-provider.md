# GPQA five-attempt launch and Host judge transport

Date: 2026-10-10. This report separates launch evidence from task completion.

## Current GPQA run

`/mnt/shared-storage-user/account/rsi/runs/gpqa-20261010-f222c346ee`
was launched from the immutable `gpqa-e5e9dc8` snapshot. Its control process
and zero-GPU Agent worker were Running at inspection. The new
`control/agent_lease_ready.json` identifies a bound evaluator and Agent lease
`lease-6c41c3322bbb`; it is not a completed-model or research-attempt receipt.
The frozen task authority declares `mode=attempts`, both minimum and maximum
attempts equal to five, and `full_split=seed23_random_100`. No candidate,
training weight or new five-round final result had appeared at this point.
The driver is Gemini 3.8 Flash with a 65,536-token single-generation allowance
and 7,200-second provider timeout; target MiniCPM identity is independent.

Before launch, a zero-GPU probe of the exact pinned GPQA TRAIN image verified
that the SSH shell finds `/bin/python3`, whose protected physical interpreter
is `/usr/bin/python3.12`; the probe was stopped. This image therefore does not
need the explicit Conda interpreter mapping required by the AIME TRAIN image.

## Shared startup contract

Commit `c5065ca` creates `control/agent_lease_ready.json` only after worker
lease readiness and selected evaluator binding. It does not claim Agent tool
actions, training or final results. The commit was cherry-picked into all five
task branches. Six new versioned source archives, SHA256 records, wheels and
installed runtimes are indexed by `SOURCE_INDEX_20261010_v11.json`; each
installed snapshot passed two selected Linux startup-contract tests. The
installation record is in
`source/development_records/platform/agent_lease_ready_v11_20261010.json`.
The earlier `authority.json` alone was insufficient for launch success, and
some ordinary tasks do not write `rsi_mount.json`.

## AAR Host judge preparation

AAR branch commit `c682465` adds the Host-only OpenAI-compatible Boolean judge
transport. It uses the pinned YES/NO suffix, temperature-zero request, bounded
transient retries and private logical/provider-attempt counts. The transport
and mailbox round trip passed 18 selected installed Linux tests in its
`aar-c682465` versioned runtime, indexed by `SOURCE_INDEX_20261010_v12.json`.
These were fake HTTP responses. No actual AAR judge call, three-monitor
approval, training, seven-benchmark score or Agent run is claimed. The stricter
terminal-error failure policy differs from upstream skip-on-API-error behavior
and must be bound identically for baseline and candidate runs.
