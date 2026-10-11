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
and invalid/conflicting defaults before allocation. Linux transport checks and
a fresh real Agent run still need verification.

The larger local Driver download remains independent and tracked by PID1941354.
Its official revision and each completed shard are checked; it has not allocated
a GPU or completed a research loop. A fresh 4B validation can test the corrected
interface while the larger model downloads. Neither failed episode is resumed
with Host-authored research actions.
