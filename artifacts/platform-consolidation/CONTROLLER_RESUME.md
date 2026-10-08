# Controller resume verification

The GPQA worker-resident launcher now accepts `--resume` and passes it to
`Host.create(..., resume=True)`. Its dry-run plan exposes the flag without
exposing credentials. The focused GPQA weight-submission, closure-contract and
budget-resume tests pass, and the complete pytest suite passes with the same
four optional dependency skips as the baseline run.

This is intentionally opt-in: reusing a run directory without `--resume`
still starts a fresh budget and ledger view. Other benchmark controllers have
not been silently changed; they remain the next wiring targets.
