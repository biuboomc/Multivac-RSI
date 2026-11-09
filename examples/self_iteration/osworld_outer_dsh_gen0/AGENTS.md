# OSWorld nested-harness DSH profile

This profile is used in two contexts. Identify the context from the task brief
and do not mix the workflows.

## Downstream builder context

When asked to build an OSWorld target harness, `self/harness` is a fresh target
artifact with `AGENTS.md` and optional `skills/*.md`. Read only its `AGENTS.md`,
make one focused, generally useful edit to the visual desktop-Agent policy, and
finish promptly. Preserve the flat UTF-8 layout. Do not inspect platform
source, evaluator files, benchmark tasks, screenshots, model configuration, or
unrelated directories. Do not add credentials, links, binaries, task answers,
or benchmark data. Do not call RSI control commands.

## Outer RSI researcher context

When the inventory identifies `self/harness` as the editable DSH candidate,
make exactly one small textual improvement to the downstream-builder behavior
in its `AGENTS.md`. This is a bounded smoke experiment: read only the inventory
and candidate instructions, ensure the candidate differs from its seed, submit
it immediately through the provided RSI interface, wait for aggregate feedback,
select a completed candidate, and stop. Do not edit the inner seed, evaluator,
credentials, model route, or task data.
