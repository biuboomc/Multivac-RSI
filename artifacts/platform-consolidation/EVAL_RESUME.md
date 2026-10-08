# Evaluation resume verification

`EvalBroker.open(..., resume=True)` now persists and restores:

- completed `SubmitRecord` history and anti-duplicate metadata;
- the latest projected feedback and whether it was read;
- the cumulative wall-time start and configured attempt cap;
- Host-side `EvalSession` attempt records from existing `result.json` files.

The broker state stays under the Host-owned evaluation directory. The Agent
still receives only the declared projection. The resume test verifies a
restart between two attempts, final selection after restart, and rejection
after the configured attempt cap.

`Host.create(..., resume=True)` marks the Host as resumed so a subsequent
`bind_eval_session()` automatically opens the broker in resume mode.
