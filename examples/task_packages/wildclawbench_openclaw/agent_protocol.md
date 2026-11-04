# Agent protocol

The Host launches the target OpenClaw Agent in an isolated task container. It
supplies the model route, task workspace, task-specific tools, and evaluation;
none of those are part of your editable candidate.

Edit only `self/harness`. This is the target Agent's OpenClaw harness. Its root must contain `AGENTS.md`; it may
also contain the documented optional text files and `memory/`, `skills/`, and
`hooks/` directories. Keep all files UTF-8 text. Evaluate an initial reference
first, then submit a candidate, wait for aggregate feedback, and use that
feedback for the next revision. A completed candidate must be selected through
the standard evaluation interface before the run ends.
