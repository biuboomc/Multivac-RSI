---
name: lower-observation
description: Read the layers below you (Monitor trajectory, Agent trace, workspace, round diffs) and decide on the harness of the layer directly below.
---
1. `multivac-rsi layer history` — base task round scores, your activations and
   every harness version you gave the layer below (files in `layer/versions/`).
2. `multivac-rsi layer trajectory` — Monitor events of the layer below:
   submissions, scores it saw, its decisions. Page with `--after <next>`.
   `--layer N` reads a deeper layer.
3. `multivac-rsi layer trace` — the lower Agent's reasoning, tool calls and tool
   results; continue with `--offset <next_offset>`.
4. `multivac-rsi layer files [dir]` and `multivac-rsi layer read <file>` — what the
   lower Agent wrote in its workspace (data, notes, scripts).
5. `multivac-rsi layer diff <roundA> <roundB>` (when available) — inspect the
   actual file and line diff between rounds to distinguish structural paradigm
   shifts from tiny parameter or seed tweaks.
6. `multivac-rsi observation status` (and `multivac-rsi observation define
   --channel <path> -m "..."`) inspects or defines derived observation
   channels over visible sources; `multivac-rsi layer status` also reports
   the lower layer's observation plan (`multivac-rsi layer commit-patch`
   patches it when allowed) and lists the lower layer's units; `multivac-rsi layer ssh
   <lease> -- <cmd>` runs a command on one of them when the stack allows it.
7. Edit the harness copy named in your activation brief (keeping `AGENTS.md`
   consolidated and compact), then `multivac-rsi layer commit -m "..."` — or
   `multivac-rsi layer commit --reset-session -m "..."` (when supported) to
   reset a heavily compacted lower conversation on a paradigm pivot while
   keeping `/workspace` intact; or `multivac-rsi layer pass -m "..."`; or
   `multivac-rsi layer revert vNNN -m "..."`. `diff -r layer/versions/vA
   layer/versions/vB` compares versions.
