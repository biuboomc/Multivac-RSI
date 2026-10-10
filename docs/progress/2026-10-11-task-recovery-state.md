# Task recovery state and validation limits

## AI4AI

The recovered Agent selected `att-da5eeaa1af`, completed its configured
three-attempt stop, and retained successor native checkpoint sequence 3991.
The controller remained alive at the latest structured inspection.
Baseline Formal job `ai4ai-formal-20261010-233120-5dd826-81816695` was observed
Stopped; subsequent Formal job `ai4ai-formal-20261011-001941-6bf955-81954274`
was observed Running. Final summary was still absent at the latest summary
inspection. Neither a stopped scheduler job nor Agent selection alone proves
complete Formal413 scoring and replay provenance.

## AAR private checkpoint diagnosis

Common diagnostic implementation `b7f259f3da8652b9414eff21f0c6f058051d4401`
is installed at `source/runtime/platform/platform-b7f259f-archive1-installed`.
Wheel SHA256:
`90232396c77b9ec86f8b1daf67f90b41771e9a64ce528738e2554366d86ddc97`.
The original frozen AAR run remains `aar-20261010-e6eccae5e6`.

Four fixed, Host-only diagnostic collectors used independent run directories:

| Run suffix | Diagnostic |
| --- | --- |
| `bee636a64d` | Only `sk_token` shape triggered; no known credential inputs checked |
| `72288caef0` | Two word-prefixed occurrences, zero token-boundary occurrences |
| `d1937f0d14` | No exact matches to the four fixed benign-term probes |
| `73643ac995` | No matches to strict public task/tsk UUID-format probes |

All run names begin `aar-checkpoint-diagnosis-20261011-`. They used zero GPUs,
made zero model calls and zero evaluations, and returned only diagnostic
booleans/counts/categories. Unknown matching words were not exported. The
original rejection policy remained intact; no rejected raw checkpoint was
retained or redacted into runnable state. `known_value_matched=false` is not
evidence of absence of a credential, since `known_values_checked=false`.
Word-prefix matches suggest substring misclassification but do not establish
that these particular values are benign. AAR has not resumed research.

Exact scheduler-name queries confirmed all four collector jobs Stopped,
with finish timestamps. The original native/research material was not removed
or modified. Further diagnosis must inspect safe structural provenance or
official identifier formats rather than expose unknown matching text or
silently relax credential checks.

## Shared implementation and testing

Snapshot binding, explicit preexecution retry, diagnostic-aware accounting,
and safe checkpoint rejection diagnostics are synchronized to five active
task branches. Current heads after synchronization:

| Branch | Head |
| --- | --- |
| `repro/aar-sycophancy` | `06b8c4e` |
| `repro/ai4ai-formal-shared` | `dcd4426` |
| `repro/posttrainbench-aime2025` | `de90b28` |
| `repro/godel-gpqa-drop` | `55a59f5` |
| `repro/rsibench-gpqa-diamond` | `dd8b78c` |

All five and the main integration branch share Git blob
`dea02384136511662d7fa07e996cbb0aae186a2e` for `native_checkpoint.py`.
Equality supports source consistency, not five independent behavioral proofs.

New checkpoint diagnostics plus existing checkpoint contracts passed locally
(14 indicators, exit zero). Parallel GPQA/AI4AI branch selections each failed
only `test_new_controller_process_recognizes_already_recorded_request`, due
to the child process exceeding its 30-second startup bound. Each failing item
then passed individually on its own branch, without changing code or timeout
(approximately 2.4 seconds per invocation). This supports a transient local
execution contention explanation; the initial full selections remain failed
records and must not be presented as uninterrupted green runs.

The whole platform goal remains incomplete. Gödel question six is held; no
third request was made. Remaining work includes AAR safe recovery and actual
training/final choice, AI4AI final audit, full five-task acceptance, real
LLM/VLM/Agent library acceptance, local serving, hard isolation, recursive RSI
and external-user onboarding. Nothing in this report narrows that scope.
