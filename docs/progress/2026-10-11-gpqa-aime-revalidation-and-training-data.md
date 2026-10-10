# Revalidated GPQA/AIME closures and GPQA data identity

Date: 2026-10-11. The complete platform plan remains active.

Authoritative retained records confirm canonical GPQA run
`gpqa-20261010-f222c346ee`: Agent report ok=true, stop=attempts, five completed
attempts; broker history5 and selected att-79428967fa. This is already a
canonical-layout five-round run; earlier progress notes saying it was missing
are superseded. The configured training adaptation is fixed one-step SFT,
16 loaded synthetic rows per round and complete seed23_random_100 scoring.
It is not an unchanged implementation of the original paper training recipe.

Canonical AIME run `aime-20261010-8e3d3cc5e4`: Agent report ok=true,
stop=agent, two completed attempts; history2 and selected att-f6d1728789.
Existing reports retain candidate11/30 versus base10/30 and the second0/30.
Finalization in these older reports is not the new workspace plugin finalization
field; it is null. Broker selection exists independently. This observation does
not establish that all later shared-runtime changes were exercised by them.

New read-only GPQA text audit:
`operator_verification/gpqa_training_text_exclusion_audit_20261011.json`.
Fixed evaluation profile SHA256
9b644e2052b12c7a5a7b47909555a76494c94c621a4b0086a6ebb0d981218ee2.
All100 MCQ boundaries detected;100 normalized stems tested. Five retained
synthetic datasets have16 rows each, match the earlier operator data hashes,
and have zero normalized full-question and stem embedded matches.
No private question or answer text was exported. This verifies the retained
files against fixed evaluation text; it does not establish consumed training
bytes, paraphrase/indirect leakage absence, or runtime isolation. The historical
trainer metadata had no data hash, so no missing value is filled retrospectively.

Future GPQA trainer receipt now records the SHA256 of bytes parsed from one
immutable in-memory read, hashes actual tokenized optimizer inputs, records
successful optimizer-step count and consumed row indices. In particular, a
one-step run consumes only row0, not all16 loaded rows. The training algorithm,
learning rate, LoRA choice and number of steps are unchanged. Dry-run metadata
records zero optimizer steps and no consumed indices, and retains its invalid
weights marker. Input snapshot mutation and dry-run contracts plus existing
GPQA weight-submission selection passed15 tests. Actual optimizer-input hashing
has not yet been exercised on a new GPU training job. This task-specific trainer
change does not alter Kernel or a running task's frozen snapshot.

Next: bind trusted execution/recipe provenance to training inputs across task
plugins, keeping framework-specific tokenization in those plugins; finish AAR
candidate and AI4AI Formal receipts; preserve the full five-task/final-version,
isolation, recovery, recursive RSI and external-user gates. Gödel question6
remains held. No evaluation or training was rerun by this audit.
