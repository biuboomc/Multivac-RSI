# Cross-controller resume replay

`scripts/e2e_resume_eval_smoke.py` was run in a Linux control-host temporary
checkout. It created one Host run, submitted and read the first result, closed
the Host, reopened the same run with `resume=True`, read the previous result,
submitted a second candidate, read its result, and performed final selection.

The replay summary reports:

- `host_resumed=true`
- `broker_resumed=true`
- `history_count=2`
- the resumed attempt ID equals the first attempt ID;
- final selection points at the second attempt.

This is a platform control replay, not a benchmark score. It demonstrates the
same restart boundary used by the benchmark controllers without consuming a
GPU or exposing held-out data.
