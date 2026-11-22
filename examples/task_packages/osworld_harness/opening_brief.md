# OSWorld target-harness improvement

Your research object is the target Agent harness at `self/harness`. It is a
portable instruction surface consumed by the Host-owned OSWorld visual action
runner: `AGENTS.md` plus optional `skills/*.md`. The Host, not this directory,
owns the desktop VM, task configuration, screenshots, model route, action
validator, time limits, and evaluator.

First read `.rsi/inventory.json` and inspect the existing harness. Make a
small, reasoned improvement to how a visual desktop Agent plans, observes,
acts, checks state, and finishes tasks across the fixed profile. Do not add
links, credentials, model configuration, binaries, task data, benchmark
answers, or any file outside the documented layout.

Submit a frozen candidate with:

```text
multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async
```

Wait for aggregate feedback before deciding on another edit. Record why the
change should affect the target Agent and exactly which harness surface changed.
Select a completed candidate before stopping.
