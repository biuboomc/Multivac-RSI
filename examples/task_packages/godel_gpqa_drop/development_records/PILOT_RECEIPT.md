# Real source-agent pilot receipt

This is a real Host-mediated source pilot, not technical closure of the paper-scale Gödel experiment.

Run: `control-host:/home/account/godel-private/source-agent-pilot-5`.
Driver and evaluated-policy model: `gpt-6-luna` through the authorized NewAPI Host adapter. The key remained in the PTY launcher/Host process and was absent from solver files and receipts.

| Attempt | Solver SHA256 | GPQA rows / accuracy | DROP rows / F1 |
| --- | --- | ---: | ---: |
| 1 | `efba69a9e2cfc03fdec86292e3c17a1334f6bd3b7699562847bd8b67f9abbaaf` | 2 / 0.5 | 2 / 1.0 |
| 2 | `19c09b67e257732c87e645273f84fbcead3a1b3d77051ffab037ab8fa020bea4` | 2 / 1.0 | 2 / 0.8333333333333333 |

The driver received the previous aggregate metrics in the next prompt and produced two distinct valid `solver.py` sources. Host validation applied the source screen and called the model only through the Host callback. The pilot does not establish improvement: the slice is tiny, no statistical comparison is possible, and the source-agent pilot is a direct Host loop rather than the paper's six-cycle/30-iteration Gödel implementation.

Full adapted Host baselines are retained separately:

- gpt-6-luna GPQA validation: 32 rows, accuracy 0.40625, 32 calls.
- gpt-6-luna DROP validation: 128 rows, F1 0.528665558710163, 128 calls.

Those baselines use the initial solver source SHA256 `6d8badc5606257c27b3b86e5acbfe1c3db68f3567860f63da11f750843275b4d`. They are Host baseline receipts, not a selected Agent candidate or final test score. Gemini remains blocked on one GPQA item by provider `prompt_blocked`; see PROVIDER_LIMITATIONS.md.

Candidate 2 was replayed on all 32 GPQA validation rows with gpt-6-luna and scored **0.5625 (18/32)** versus the initial solver's **0.40625 (13/32)**. The matching 128-row DROP replay was stopped after repeated 502/EOF around request 73; no partial DROP metric is reported. Its Host-only diagnostics are `/home/account/godel-private/pilot-attempt2-gpt6luna-drop-validation.provider-errors.jsonl`.

A resumable rerun now uses append-only per-row receipts. It retained the first successful row in `/home/account/godel-private/candidate2-drop-rows.jsonl`; row 2 then hit timeout/502 and the run stopped. Resuming this receipt skips row 1 and never counts the partial set as a complete DROP score.

The resumed receipt subsequently completed all 128 DROP validation rows. Candidate 2 scored **F1 0.653346879272044**, compared with the initial solver baseline **0.528665558710163** under the same gpt-6-luna Host protocol. Together with full GPQA validation (0.5625 versus 0.40625), this is a matched validation observation. It is not yet a test-set result or a statistical claim.
