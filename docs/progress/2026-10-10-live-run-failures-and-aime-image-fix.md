# Live-run infrastructure follow-up

Date: 2026-10-10. This records current evidence and a configuration repair;
it does not claim any task reproduction is complete.

## Current Agent-owned runs

- Gödel `runs/godel-20261010-beb7cece41`: controller and Agent worker still
  running. The Agent requested a second reference evaluation after a provider
  failure. That fixed reference completed with public aggregate GPQA accuracy
  0.96875 and DROP F1 0.8611453125. The Agent can read reference metrics via
  `eval.wait` or `eval.attempt_status`; `eval.last_result` is reserved for
  candidate results. No new solver candidate or final GPQA+DROP result is
  established.
- AIME `runs/aime-20261010-9116efec1c`: controller and original Agent worker
  still running. Official 30-item initial reference is 13/30. The Agent made
  three accepted TRAIN lease requests after correcting an initial image-pin
  mismatch, but `lease.exec`, `lease.entry`, and `lease.connect` failed in the
  compute backend. No trained `final_model` or subsequent score is established.
- AI4AI `runs/ai4ai-20261010-5289ed7672`: controller and Agent worker stopped.
  The retained Agent report says `provider_refusal`, `model stopped:
  content_filter`, zero completed attempts, and no Formal replay. This is a
  terminal result for that run, not a Formal score or autonomous iteration.

## AIME TRAIN image root cause and repair

The frozen AIME run config lacked `worker_python_by_image`. Its TRAIN image is
`registry.example/project-gpu/account_image@sha256:b020d14e02f9088aca1c0015eeefb4a78758a4e18516114a0a2c8f2f3d9be820`.
The backend's fallback asks the worker SSH shell for `python3`; that lookup
failed on an independent zero-GPU probe of this exact image. The same probe
confirmed `/opt/conda/bin/python3` executes as `/opt/conda/bin/python3.11`.
The probe rjob was stopped after inspection.

The AIME task branch now pins that protected interpreter to the TRAIN image
in the selected run configuration (`c4a634d`). Its separate evaluator image
retains `/usr/bin/python3.12`. A versioned archive, source snapshot and Linux
wheel were saved under `source/` without changing the active run. The matching
installed snapshot passed 20 selected AIME and worker-interpreter tests. A new
run must use the corrected source/config and a distinct `runs/<run-id>`; this
change cannot repair the already-frozen live configuration in place.

This diagnosis addresses interpreter discovery, not GPU training success. The
next AIME run still must demonstrate an Agent-authored training request,
completed weights, official `final_model` evaluation and feedback-driven
continuation.

## AAR continuation

The AAR branch's `b4ee620` adds a one-GPU pinned native-evaluator judge proxy
and treats Host judge timeout/provider failure as evaluation failure rather
than a valid skipped row. Its source and installed runtime are versioned under
`source/`; 20 related Linux checks and the upstream toy suite passed. Real
seven-benchmark scoring, protected staging, Host service and Agent research
run are still outstanding.

The subsequent `b3e8bc1` makes the private judge mailbox single-owner on
Linux and writes a durable request claim before a provider call. A Host restart
turns an unanswered claim into a counted failure, avoiding an uncertain repeat
call. Its versioned `source/` snapshot passed 23 selected installed Linux
checks. This is recovery of judge-request identity only; full evaluation-job
resume and the original seven-task runtime remain unverified.
