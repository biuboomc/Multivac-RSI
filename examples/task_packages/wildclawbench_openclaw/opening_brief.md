# WildClawBench OpenClaw target-harness improvement

Your research object is the OpenClaw harness at `self/harness`. It controls
the target Agent's instructions, durable memory, skills, and hooks; when
evaluated it is materialized as a portable OpenClaw workspace. It does not
include OpenClaw configuration or provider credentials.

First read `.rsi/inventory.json` and inspect the existing harness. Make a
small, reasoned improvement to the target Agent's behavior for the configured
task family. Preserve the required `AGENTS.md` and keep the harness within its
documented portable layout. Do not add opaque binaries, links, model
configuration, authentication files, or benchmark task data.

Submit a frozen candidate with:

```text
multivac-rsi eval submit-attempt --kind agent_harness --path self/harness --async
```

Wait for the aggregate result before choosing the next edit. Record why the
change should improve the inner agent and exactly which workspace surface you
changed. Select a completed candidate before stopping.
