# Native lm-evaluation-harness adapter smoke, 2026-10-10

`LmEvalHarnessAdapter` ran the actual EleutherAI `lm_eval` 0.4.9.2 CLI in the
digest-pinned ROLL image
`account_image@sha256:01637e96f8aee04dc31996d6b938326e5053da517ce8acd8d5e2be4861db2b3e`.
The evaluator runtime is stored under
`source/runtime/evaluators/lm_eval_0_4_9_2_roll01637e96_complete_v1/`.
Its manifest SHA256 is
`60ecf6c9a29c6adafdff041c81b46706e107e3fd922a038eef4cb45374a9ffab`,
and the versioned wheel directory contains 23 verified dependency archives.
It includes Transformers 4.57.6 and Hugging Face Hub 0.36.2 as evaluator-only
overrides; the underlying ROLL image remains unchanged. The platform wheel
comes from Git commit `16f560eb1885dd0fe5a93b13411f1ed65729b766`.

The independent run `runs/lm-eval-adapter-20261010-76b443a352` used the
full MiniCPM5-2B model directory as its candidate and evaluated two ARC Easy
test rows with seed 23. The native result reported `test` as its actual split,
2 effective rows from 2,376 original rows, and `acc,none = 0.5`. The adapter
receipt also contains `acc_norm,none = 1.0` and the full candidate digest
`8c786e29e1ad6e269b75647bdf86f263f59b8fa3893cbbbce6478eead51e3d5b`.
The rjob succeeded. A Host-only audit independently verified all wheel hashes,
the native split/sample count and metric, the runtime fingerprint, and the
candidate bytes. Evidence is in the run's
`operator_verification/lm_eval_native_adapter_audit.json`.

The first direct CLI attempt exposed missing `sacrebleu`; further dependency
probing found transitive packages and an incompatible Transformers 5.2 image
default. These failed attempts remain in their own `runs/lm-eval-*` directories.
The successful runtime and adapter depend only on versioned `source/runtime/`
paths, not on those diagnostic run directories.

The platform now verifies a native lm-eval candidate before and after scoring,
fills `model_fingerprint` from the actual candidate bytes, and rejects a
completed Broker receipt whose model fingerprint differs from the frozen
submission. Selected local tests pass. This is a real library/adapter smoke,
not yet a complete public Agent task, a full ARC benchmark, VLM coverage,
Agent-benchmark coverage, or live-handle recovery proof.
