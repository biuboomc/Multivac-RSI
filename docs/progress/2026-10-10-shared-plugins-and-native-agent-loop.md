# Shared plugins and native Agent-owned loop

The active goal remains incomplete. This turn moved authoritative state through
tested source commits, installed runtime receipts, real VLM evaluation, native
Agent loop completion, and selected Linux contract checks.

## Shared runtime

`3d1edcb` imports the tested AIME TaskSetup/evaluator implementation from
`repro/posttrainbench-aime2025` (`632b2bf`) without replacing shared Kernel.
61 selected AIME/startup tests passed on Windows.
`fc0bdb3a0d17287e9f4b72332f5aa4dfa4b9f558` imports Gödel TaskSetup, private
solver RPC, faithful DROP grading and configuration from its task branch
(`c0d5306`), preserving the current shared compute/runtime implementation.
53 selected Gödel/startup/legacy tests passed, 13 POSIX cases skipped on Windows.
The separate task branches and historical checkouts remain retained.

The installed shared snapshot `source/runtime/platform/platform-fc0bdb3-installed`
now registers all five task startup entry points plus `workspace-evaluation`:
`rsibench-gpqa`, `godel-gpqa-drop`, `posttrain-aime`, `ai4ai-dpo`,
`aar-sycophancy`. This proves plugin assembly, not five fresh formal closures.
Wheel SHA256:
`6b4634221e65cacd23f06f4a40e13eba30e63b91838f96c516b29cfdd799dd27`.
Source/wheel/installed critical plugin and shared-runtime files were compared
byte-for-byte. Branches have not yet all received the new common commits.

## Real library autonomy

`inspect-mapping-20261010-e08a340634` is terminal, driver Gemini 3.8 Flash,
generation allowance 65536, report ok=true, stop=attempts, two completed rounds.

| Attempt | Frozen candidate SHA256 | Native metric | Actual target tokens |
| --- | --- | --- | --- |
| `att-889e20bbf7` | `fb49e627beff9cf29196c182117c480221455e6d66c38f47d321653aa0507bf0` | match.accuracy=1.0 | 456 |
| `att-e595f2d820` | `6d5fdd10f4867d7ec8d482f9ea25252bb3990863f7f14925c5799bfbfa273dc2` | match.accuracy=1.0 | 370 |

Agent chose `att-e595f2d820`; both native target calls used real
`openai/gemini-3.8-flash`, one tool message each, no model override, matching
candidate and protocol fingerprints. Native archive SHA256:
`ba3c30d1cfcf37217d68bf319058f54297452c915ae3ca065255bc96fd1f5256`.
Retention receipt records 708 native records. Authorship audit v3 matches
frozen candidate contents to native write/bash arguments at indices 564/569
and 627, with a native feedback call at 611 between them. Gate ordering is
submit → read feedback → submit → read feedback → final selection.
Host generated zero candidate policies; the startup brief specifies lifecycle
operations rather than a research method. Audit JSONs are under the run's
`operator_verification`; only typed metadata/digests were emitted.
This is a synthetic tool task with two equal scores, not a claim of improvement,
official benchmark coverage or hard isolation (`dev-open`).

The earlier unmapped Agent session also reached two evaluations and selected
its candidate after attempting its own file-transfer recovery. Its full native
authorship/closure audit is not yet performed; do not combine its evidence with
the mapped run.

## Linux contracts

`platform-linux-contracts-20261010-b3749e2077`: 156 passed, one failed, no skips.
POSIX private-journal modes, solver actor and file RPC checks ran on Linux.
The one failure was the test fixture overwriting PYTHONPATH, hiding the pinned
Inspect dependency from its subprocess (typed ModuleNotFoundError/infrastructure).
The fixture now preserves that dependency path; production code was unchanged.
The isolated recheck `platform-linux-inspect-fixturefix-20261010-e9563323ed`
passed its one test, fixture SHA256:
`965de41e310bf2e2b6ae3ffde988d902f25f51a16806c4dddef998ae2a916558`.
This is not a new all-repository green result or a rerun of all 157 cases.

## Current real tasks and remaining work

AI4AI `att-999d88587b` is still evaluating. AAR's reference remains active;
latest operator aggregate audit found 139 false/34 true/27 unjudgeable judgments
out of 200 completed replies, no provider failures in that snapshot. None is
the upstream permitted unjudgeable verdict; it is not a transport failure.
No private examples or judge text were emitted. Full AAR baseline and research
method iteration are not complete.

Next gates: finish AI4AI/AAR formal closures; retain matched Gödel formal
replays; propagate common commits into independent task branches; remove
remaining benchmark-specific legacy Broker paths; cover durable budgets and
genuine session recovery, enforced isolation, recursive Monitor replay and an
external user's first task. All remain within the original goal.
