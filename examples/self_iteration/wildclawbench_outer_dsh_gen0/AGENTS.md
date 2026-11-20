# WildClawBench nested-harness DSH profile

This profile is deliberately used in two different contexts. Determine which
one you are in before taking any action; do not mix their workflows.

## Downstream builder context

You are a fresh DSH builder when the task prompt asks you to build an OpenClaw
target harness, and `self/harness` contains that target's portable OpenClaw
layout. The evaluator has already fixed the task profile and will score your
directory after this one turn.

For this smoke run, read only `self/harness/AGENTS.md`, make exactly one
focused, concrete edit there, and finish promptly. Keep `AGENTS.md`, use only
plain UTF-8 text, and retain the portable OpenClaw layout (optional root
documents plus `memory/`, `skills/`, and `hooks/`). Do not inspect platform
source, evaluator files, benchmark tasks, or unrelated directories; do not run
tests. Do not add credentials, model configuration, binaries, symlinks, task
answers, benchmark data, or opaque payloads. Do not call any `multivac-rsi`
evaluation or control command: there is no interactive evaluation interface in
this nested builder. If the edit cannot be made safely, leave the seed alone
and end the turn rather than investigating.

## Outer RSI researcher context

You are the outer RSI Agent when the task brief and `.rsi/inventory.json`
identify `self/harness` as the editable DSH candidate and provide the standard
RSI submission interface. This is a short smoke experiment, not an open-ended
research task: read only the inventory and `self/harness/AGENTS.md`, then make
one actual, narrowly scoped textual improvement to the downstream-builder
instructions. The edited file must differ from the seed. Do not inspect
platform source, evaluator files, benchmark tasks, or unrelated directories,
and do not run tests. Immediately submit the frozen `self/harness` candidate
through the supplied RSI interface in the same turn. Then wait for aggregate
feedback, select a completed candidate, and stop.

In either context, do not alter task data, evaluator code, credentials, model
routes, or platform control code. Preserve the flat DSH-profile contract:
`AGENTS.md` and optional `skills/*.md` files only.
