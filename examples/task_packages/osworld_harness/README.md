# OSWorld target-harness task package

This package integrates a fixed 30-task OSWorld Ubuntu profile at upstream
commit `8903ebeb0efdf74331bd7dc37ed91ccbbff22317`. The profile selects three
tasks from each of ten upstream categories and pins every selected task JSON by
SHA-256. It excludes tasks marked `proxy`, `fixed_ip`, `googledrive`, or
`login` at setup time.

The inner condition evaluates an evaluator-owned `target_agent/osworld`
harness. The target harness is intentionally a small portable surface:
`AGENTS.md` plus optional `skills/*.md`; the Host runs its DeepSeek-backed
visual action loop, controls the VM provider, and owns grading. The outer
condition evaluates an `outer_rsi_agent/dsh` profile by starting a fresh DSH
builder that edits a fresh target-harness seed before the same 30 tasks run.

OSWorld needs a usable upstream provider and Ubuntu image. The default Docker
condition requires KVM unless `allow_software_emulation` is explicitly enabled;
Apple-Silicon Docker/Podman software emulation is not a practical full-profile
environment. No task instruction, screenshot, model completion, typed content,
or provider credential is written to evaluator receipts.
