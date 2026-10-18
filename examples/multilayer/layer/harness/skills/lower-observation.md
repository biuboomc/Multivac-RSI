---
name: lower-observation
description: Read the layers below you (Monitor trajectory, Agent trace, workspace) and decide on the harness of the layer directly below.
---
1. `rsiplat layer history` — base task round scores, your activations and
   every harness version you gave the layer below (files in `layer/versions/`).
2. `rsiplat layer trajectory` — Monitor events of the layer below:
   submissions, scores it saw, its decisions. Page with `--after <next>`.
   `--layer N` reads a deeper layer.
3. `rsiplat layer trace` — the lower Agent's reasoning, tool calls and tool
   results; continue with `--offset <next_offset>`.
4. `rsiplat layer files [dir]` and `rsiplat layer read <file>` — what the
   lower Agent wrote in its workspace (data, notes, scripts).
5. `rsiplat layer status` lists the lower layer's units; `rsiplat layer ssh
   <lease> -- <cmd>` runs a command on one of them when the stack allows it.
6. Edit the harness copy named in your activation brief, then `rsiplat layer
   commit -m "..."`; or `rsiplat layer pass -m "..."`; or `rsiplat layer
   revert vNNN -m "..."`. `diff -r layer/versions/vA layer/versions/vB`
   compares versions.
