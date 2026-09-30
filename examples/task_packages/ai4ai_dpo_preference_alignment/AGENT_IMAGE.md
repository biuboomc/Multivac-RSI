# DPO main-Agent image

Current pin: `registry.example/project-gpu/rsiplat-agent-runner@sha256:d103e3829e1ac72fea4d1a99aa56404647c13f3d7c77786652391a2190f1ab0b`. Source `7e38e2c`, tag `dpo-resume-7e38e2c`; wheel SHA256 `981e7102bd38f141d1fc7069493ab248afe5278f06f6ff95b15c25d9a786db62`. Full no-cache build and runtime semantics probe passed. This revision reinforces the sandbox mode on resumed Codex turns and retains runner output on normal exits. Live multi-turn validation is still required.

## Previous image

Pinned image: `registry.example/project-gpu/rsiplat-agent-runner@sha256:d524ce17cfb8f2b82dc24c2c1d79831f1e9acac96fd089513fe491d594abd98c`.

Build source: `faf538c`; tag: `dpo-iteration-faf538c`; full target rebuilt with `--no-cache`. PEP517 isolated build produced `rsiplat-0.1.0-py3-none-any.whl`, SHA256 `b3219af26a3663a447294544b3e3ac2328d805cb18419d5083c325c40456a98e` (committed wheel).

Verified inside the actual image: `rsiplat eval request-final --help` succeeds; the image semantics probe resolves a zero turn timeout to `None`, finds worker live-environment and timeout guard functions, and verifies compute hints disabled do not inject the four-step prompt. The image contains the generic source-submission iteration scheduler and explicit final selection support.

These are runtime preparation checks. They do not prove an autonomous DPO run or scientific improvement. The separate baseline training job remains in progress.
