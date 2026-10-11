# GPQA training coverage and generality review

This change addresses the retained GPQA run loading16 synthetic rows while its
fixed recipe requested only1 optimizer step. The historical37/100 to39/100
result remains a partial-data smoke result; no new research result is claimed.

The task package now explicitly configures1 full epoch, LoRA, learning rate1e-5
and seed23 through its existing fixed_recipe_cmd. The trainer defaults to a
complete dataset epoch; explicit --steps retains a labeled smoke path. Dry-run
records planned steps but no optimizer inputs, consumption or completed passes.
Successful training records every consumed row, actual steps, snapshot/input
digests and completed dataset passes. LoRA dependency failure no longer silently
switches to full-parameter training. Ambiguous multi-JSONL directories fail rather
than silently choosing the first file. Existing1024-token truncation/full-sequence
causal-LM loss is retained and is an adaptation, not upstream recipe equivalence.

Generality review:

- Kernel: no GPQA/model/LoRA branching or epoch rules were added.
- Task semantics: synthetic question/answer format, training algorithm and GPQA
  checkpoint scoring stay in the existing task package/plugin. Another task or
  training framework can replace them without changing the runtime loop.
- Configuration: Agent staging reads fixed_recipe_cmd and Monitor's configured
  required fields rather than duplicating their values in Python prompt text.
  The contract test changes epochs/method/lr and the required field name and
  verifies that Agent instructions follow the new configuration.
- Evidence: metadata acceptance alone is not enforcement or proof of training.
  Actual GPU optimizer-input coverage and a fresh Agent-owned5-attempt run remain
  required. Host diagnostics must not choose samples/candidates or stand in for
  the research loop.
- Remaining debt: the GPQA stage adapter still contains task-specific data paths,
  minimum16 rows and1GPU/8CPU/128GiB examples. These are outside Kernel, but should
  be projected from task/environment configuration when extending the staging
  interface. A general training provenance contract must be designed across the
  other trainers before promoting any GPQA-specific coverage gate into Kernel.

Windows relevant checks:31 passed, including epoch/smoke separation, invalid
configuration rejection, data snapshot identity, candidate paths, baseline and
evaluation lifecycle, and changed-config instruction projection. Three older
fixtures were updated to supply configured submission metadata so that they
continue testing their intended scorer/attempt-limit boundary. Production
metadata requirements were not disabled. Installed Linux common/task checks:
407 passed in `process-identity-contracts-20261011-f995e788e2`; installed imports
were byte-compared against committed LF source.

Actual GPU verification `gpqa-trainer-epoch-proof-20261011-f61394467e` passed all8
checks. It reused the retained Agent-authored16-row input without editing it:
SHA256 `1722e9a53ecddcfece7dac1bc9051c32cf9ca9ecc26643ec123e696b93157a68`.
Rows0..15 entered16 optimizer steps; independent tokenization reproduced the
optimizer-input digest `af3b9beaa959996b4159e7699cef8c1eb311950da6404a8b88837b9b4c9f9be1`.
Every loss was finite and the merged model.safetensors was5,033,557,128 bytes,
SHA256 `84f9de6d3a9569fd75b8bc78a68434266b51fc588a3617e6426d3421e5887060`.
The proof checks recipe/method, CUDA, immutable input snapshot, actual input
digest, all row indices, completed epoch, losses and full checkpoint.
Provider/evaluation calls0; research_acceptance=false. No fresh evaluation or
Agent decision was substituted. The diagnostic did not retain a scoreable new
research candidate: its worker-local weight file was hashed before release and
only diagnostic receipts/logs were exported. User assets/failed evidence were
not deleted. Lease released; scheduler job
`gpqa-trainer-proof-20261011-123636-e5a052-97734286` independently Stopped,
replica lfvps. Local proof reports are in docs/evidence.

New runtime `platform-e3714c5-archive1-installed`, wheel SHA256
`35192437cdb9aefe429b536209bf46961f1133d38b31ead347357bb641a19fec`.
All five branches contain the training/projection change. Their older GPQA
trainer snapshot dependency52e6900 was integrated before e3714c5 rather than
discarding task-specific changes in a conflict. Fresh Agent-owned5-attempt
acceptance and the rest of the full platform goal remain open.
