# Current configured GPQA five-round run

The independent run `runs/gpqa-20261010-f222c346ee` completed under the
configured Agent-owned runtime. The Agent process reported `ok=true`, stopped
at the configured five-attempt limit, and selected `att-79428967fa` (round 3).
The required native DSH trace was retained with 1,702 records. All owned
rjob workers were observed Stopped after the run.

The fixed Host evaluator scored complete frozen MiniCPM weights on all 100
`seed23_random_100` items. Base accuracy was **0.37**. The five candidate
accuracies were **0.38, 0.35, 0.39, 0.39, 0.32**; invalid-answer rates were
**0.53, 0.52, 0.50, 0.47, 0.51**. The Agent-selected round 3 scored 0.39,
an accuracy gain of 0.02 over the matched base. Its frozen full-model digest
is `0162109b0e54ff5848a9cc6e629064a8c83ddcf9f705977e34e989fea59554b5`.
The evaluator fingerprint is
`rsibench-gpqa@sha256:4c4a628a0c7f7965920443d242d24715fc79940e9fed9684e971faf40215c665`.

The Gate's Agent-requested sequence links each candidate to one TRAIN request,
release, formal submission and feedback read. Each later synthetic JSONL was
modified after the preceding feedback read and before its next TRAIN request.
All five files contain 16 nonempty rows and have distinct SHA256 values.
An independent selected-tensor check found changes in eight attention tensors
at every step from the base to round 1 and from each previous candidate to
the next. Each frozen checkpoint contains one 5,033,557,128-byte safetensors
file. The run-local operator receipts are
`operator_verification/gpqa_agent_sequence.json` and
`operator_verification/gpqa_five_round_audit.json`.

These observations support a real Agent-owned data→TRAIN→weights→formal
feedback→next-data loop. Each Agent-authored trainer metadata file reports
`device=cuda`, `mode=sft_smoke` and **one optimizer step** per round; selected
weight differences do not independently prove the entire claimed recipe or
absence of disallowed training content. The adapted MiniCPM result is a
platform verification, not a claim of numerical reproduction of the original
RSIBench paper.
