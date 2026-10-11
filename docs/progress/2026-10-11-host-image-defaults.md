# Host-owned lease image defaults

The native transcript of GPQA episode `687ce51986`, sequence49, shows the Agent
called exactly `rsiplat lease request --role train --gpu 1 --cpu 8 --mem 128`,
as instructed by the task brief. It did not choose the wrong image explicitly.
CLI substituted the Agent runner image because `RSI_TRAIN_IMAGE` was absent;
the Host correctly rejected that image. Earlier attribution solely to the small
Driver was too strong. The Agent authored a next-turn prompt to check the image
configuration, then ultimately stopped with zero candidates.

The CLI now leaves an omitted image absent. Host AgentGate resolves it from
frozen Task configuration, with optional `extra.lease_images` mapping role names
to images. Existing `extra.train_image` remains compatible. Conflicting TRAIN
declarations refuse startup; explicit wrong image overrides remain rejected.
Other roles keep their existing fallback unless configured. This supplies a
physical execution default, not a research method, samples or continuation.
No benchmark dispatch is added to the common mechanism.

Focused checks: 43 passed, two Windows Unix-socket cases skipped. The regression
checks the real CLI command shape, custom TRAIN pins, explicit wrong overrides,
and invalid/conflicting defaults before allocation. Immutable runtime `b11462e`
deployed; Linux `platform-linux-contracts-20261010-e8b68dac5d` passed 612 checks
including CLI/Unix-socket/TCP paths, with four upstream warnings and no model/GPU
calls. The common change was synchronized to five task branches.

Fresh 4B episode `gpqa-local-driver-20261011-46a5eb4090`, controller PID1942639,
was launched through the operator's configuration-based assembly utility. It
retains five-round full100 semantics, complete training input, 128000 output,
262144 context, timeout7200s and explicit Driver GPU budget. Asset bytes were
reverified before launch; the Host did not author samples or a continuation.
Real training/default-image acceptance remains pending.

That episode failed before Host allocation because the new operator preparer
placed package/preparation files in run_dir, correctly triggering the existing
fresh-run boundary. Zero Agent/model/GPU calls. No guard was relaxed. Preparation
now lives under configured `source/runtime/run_packages` and `run_preparations`,
and the utility checks the startup boundary before spawning. Original failure
is retained. New episode `gpqa-local-driver-20261011-2fd179dfd9`, PID1942891,
has been launched with the corrected layout and the same frozen research task.

The larger local Driver download remains independent and tracked by PID1941354.
Its official revision and each completed shard are checked; it has not allocated
a GPU or completed a research loop. A fresh 4B validation can test the corrected
interface while the larger model downloads. Neither failed episode is resumed
with Host-authored research actions.
