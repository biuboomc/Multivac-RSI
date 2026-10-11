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
metadata requirements were not disabled. Linux/GPU verification is pending.
