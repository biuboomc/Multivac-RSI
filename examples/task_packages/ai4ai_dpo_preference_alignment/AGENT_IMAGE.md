# DPO main-Agent image

Pinned image: `registry.example/project-gpu/rsiplat-agent-runner@sha256:d524ce17cfb8f2b82dc24c2c1d79831f1e9acac96fd089513fe491d594abd98c`.

Build source: `faf538c`; tag: `dpo-iteration-faf538c`; full target rebuilt with `--no-cache`. PEP517 isolated build produced `rsiplat-0.1.0-py3-none-any.whl`, SHA256 `b3219af26a3663a447294544b3e3ac2328d805cb18419d5083c325c40456a98e` (committed wheel).

Verified inside the actual image: `rsiplat eval request-final --help` succeeds; the image semantics probe resolves a zero turn timeout to `None`, finds worker live-environment and timeout guard functions, and verifies compute hints disabled do not inject the four-step prompt. The image contains the generic source-submission iteration scheduler and explicit final selection support.

These are runtime preparation checks. They do not prove an autonomous DPO run or scientific improvement. The separate baseline training job remains in progress.
