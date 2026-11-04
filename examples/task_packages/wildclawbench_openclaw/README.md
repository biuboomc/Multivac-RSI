# WildClawBench OpenClaw package

This package integrates the OpenClaw flavor of WildClawBench as a target-Agent
harness environment. The candidate is an OpenClaw harness rather than a model
checkpoint. Its runtime representation is a portable OpenClaw workspace. The
package-local evaluator creates a short-lived, Host-metered OpenAI-compatible
proxy for the target Agent, runs the selected task in a target container, then
reconstructs its output in a fresh verifier container for scoring.

The active smoke profile is `domains_n2_v1`: two fixed tasks from each of the
six upstream domains (12 tasks total). It is frozen for the inner-harness,
outer-harness, and joint-harness comparisons so those runs share exactly the
same task condition. The inner target-harness template is
`examples/run_configs/self_openclaw_wildclawbench_smoke.json`. The outer
DSH-harness template is
`examples/run_configs/self_outer_openclaw_wildclawbench_smoke.json`.

The outer template is intentionally nested: its candidate is the outer RSI
Agent's flat DSH profile (`AGENTS.md` plus optional `skills/*.md`). A fresh
downstream DSH session runs under that profile, produces a fresh OpenClaw
target harness from the fixed seed, and only that generated target harness is
scored by WildClawBench. The OpenClaw workspace is therefore a target-agent
harness runtime layout, not a separate RSI subject. The smoke configuration
uses `promotion: always` solely to exercise the candidate-selection and
promotion path; it is not a held-out improvement claim.

The upstream source is pinned at commit
`8e1fde746584ae1a9c49b70526d49a7a572625cd`, and the selected workspace files
are pinned to Hugging Face dataset revision
`75f945578aa00cbdb8f46e4d42e4f4e98f704b4f`. The task workspace data and a
digest-pinned WildClaw OpenClaw image are intentionally operator-provided;
they are not copied into this repository.

The official image enables Brave web search through `BRAVE_API_KEY`. The smoke
profile passes that variable when an operator provides it; otherwise the runner
disables only that unresolved optional tool so recent OpenClaw versions can
start. Browser and direct network tools remain available to tasks.

The runner also sets OpenClaw's independent per-model-response deadline via
`model_timeout_s` (120 seconds in the smoke profile). This is distinct from a
task's total deadline: the image otherwise defaults that target-Agent deadline to 30
seconds, which can prematurely fail a healthy remote-model request.

`model_max_tokens` is the target Agent's explicit per-request output allowance
(8192 in the DeepSeek smoke profile). It is written into the custom OpenClaw
model catalog and matched by the Host proxy's enforced request bound, so an
inherited image catalog cannot silently expand a request to 32K tokens.

The default `tcp` model transport exposes a short-lived Host proxy only to the
target container. The local macOS/Podman smoke profile instead uses
`proxy_transport: shared_file`: a target-local loopback relay exchanges bounded
requests through an explicitly mounted temporary directory. It forwards only a
scoped proxy token to the Host bridge; the upstream provider key remains in the
Host process. Use this mode only where that directory is genuinely shared by
the Host, VM, and target container.

WildClawBench task data follows an important upstream convention: a task's
declared workspace root contains `exec/`, which is the only tree mounted into
the target OpenClaw container. A sibling `gt/`, when present, remains private
to RSI and is copied only into the fresh verifier after the target delta has
been checked. Keep that layout intact when staging `wildclawbench_root`.
