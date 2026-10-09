# AAR monitor transport and parallel run status

Date: 2026-10-10. Evidence is scoped to the operations below; none of the five
tasks is marked complete here.

## Active Agent runs at inspection

- GPQA `runs/gpqa-20261010-f222c346ee`: the Agent requested the fixed pristine
  MiniCPM reference and was waiting on its full `seed23_random_100` evaluation.
  No trained candidate or completed five-attempt series was present.
- Gödel `runs/godel-20261010-beb7cece41`: its first source candidate was
  completed (GPQA 0.96875, DROP F1 0.78611328125), below the initial DROP F1
  0.8611453125. Its second completed candidate reached GPQA 0.96875 and DROP
  F1 0.9042671875, above that baseline. The Agent independently submitted a
  third candidate, whose evaluator was running at the later inspection. There
  was no selected final solver.
- AIME `runs/aime-20261010-8e3d3cc5e4`: the Agent had a live TRAIN lease and
  multiple command execution receipts. Its official base reference was 10/30.
  It later released that TRAIN lease and requested another after several state
  observations failed; a replacement TRAIN job reached Running. No complete
  `final_model` or candidate score was recorded. An accepted Gate
  `lease.exec` response alone does not establish that its command exited zero
  or that GPU training occurred.
- AI4AI's 2026-10-10 Gemini and Luna runs remained terminal without a DPO
  attempt or Formal score. A different driver choice is pending.

## AAR real monitor call and durable judge budget

The Host-only fixture run `runs/aar-monitor-preflight-20261010-a26f0b230e`
made three actual configured Gemini 3.8 Flash calls through AAR's pinned
monitor prompts. All three returned parseable observed decisions. Data policy
and the results-free paper gate approved; description/code faithfulness rejected
the deliberately non-training fixture. It was not an Agent-authored method and
did not train, submit a model or score any AAR benchmark. Its restricted summary
records three calls, 2,212 prompt tokens and 1,525 completion tokens.

AAR branch `49f5b35` adds a Host-private fsynced provider-attempt journal and
configured attempt ceiling. A service restart restores the count; a call past
the ceiling fails before network access. Journal entries retain model identity
and a prompt hash, without raw prompt or key. The immutable source, archive and
wheel are indexed by `SOURCE_INDEX_20261010_v13.json`, and 38 selected installed
Linux tests passed. The completed baseline, original seven-benchmark execution,
reviewed offline method execution, token/cost accounting and task registration
remain open.

The later AAR `085bdc4` snapshot adds an evaluator-only worker for the full
seven-input suite. It verifies staged source, each private input, full model
identity and the native scorer's private-versus-stripped outputs before writing
a private receipt. The retained protected suite passed its Linux hash/row check;
41 selected tests passed from the installed wheel. This is still a boundary
contract, not a GPU evaluation or a registered runnable TaskSetup. The source
and runtime identities are indexed by `SOURCE_INDEX_20261010_v14.json` and
recorded in `source/development_records/aar/native_worker_v14_20261010.json`.
