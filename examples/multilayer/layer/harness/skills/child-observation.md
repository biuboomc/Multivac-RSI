---
name: child-observation
description: Read a lower-layer child run (Monitor trajectory, Agent trace, workspace) to find what to change in its harness.
---
1. `rsiplat child list` — children of this run, their state and purpose.
2. `rsiplat child trajectory <child>` — Monitor events: submissions, scores
   the child Agent saw, stops. Page with `--after <next>`.
3. `rsiplat child trace <child>` — the child Agent's reasoning, tool calls and
   tool results; continue with `--offset <next_offset>`. Works live and after
   the child finished.
4. `rsiplat child files <child> [dir]` and `rsiplat child read <child> <file>` —
   what the child Agent wrote in its workspace (data, notes, scripts).
5. For an exploration child (`rsiplat child start --harness <dir>`), `rsiplat
   child status <child>` lists its units and `rsiplat child ssh <child> <lease>
   -- <cmd>` runs a command on one of them.
