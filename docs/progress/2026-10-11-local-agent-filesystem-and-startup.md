# Local-driver Agent loop: startup and filesystem findings

Date: 2026-10-11. This is incomplete acceptance, not a successful research loop.

The previous turn brought up the immutable local Qwen service and validated a
real tool request. This turn launched a separate configured Agent against the
real Inspect/Gemini target, with two attempts requested, 128000 Agent output
tokens and 7200-second provider/session timeout. Host authored no candidates,
continuation prompts or final selections.

Retained failed initial runs:
- local-qwen-loop-20261011-9dcf051ac9: external launch config plus pre-created
  launcher receipt violated the new-run bootstrap guard. No worker/candidate.
- local-qwen-loop-20261011-0193631e86: canonical run_dir/launch.json passed;
  deferred evaluator binding rejected the copied historical bridge fingerprint.
  The worker was released before READY; no provider research/candidate.

Before launching another fresh run, the old and current bridge were compared.
The change adds native image-input accounting and requires image inputs for VLM.
The policy task remains agent/tool_math, same protected task and target decoding.
Only the new package binds current bridge fingerprint
inspect-ai@sha256:f27b6e0ecd333521878c914dac01fa1c700be1aaf5c787f01297f6219e4c51f0.
Old runs and active five-task evaluators were not changed.

Actual new run local-qwen-loop-20261011-c678256e13 reached READY and Running,
controller PID1887496, job rsi-20261011-031545-1df437-46862510. Real local
Chat Completions returned HTTP200. The Agent queried eval.status twice and
attempted native file operations, then ended continuation_missing with zero
completed attempts and no selected candidate. Native trace was retained.

Trace diagnosis found real native write failures, including writes to
/workspace/mount_space/policy_v1.txt and /workspace/policy_v1.txt:
EXDEV on hard-link publication from a nested temporary directory to its parent.
This shape is incompatible with previously observed Landlock ABI1 constraints;
the present worker's exact boundary ABI still needs a direct preflight before
claiming that as the verified cause. Some attempted metadata reads pointed at
/workspace/mount_space/.rsi and returned not found; this fixture stages harness
metadata at /workspace/.rsi while candidates use the mount-space projection.
Tool schemas matched the Agent's supplied file_path/content arguments.
Do not attribute this failed run solely to local-model ability or repair it by
Host-authored next actions.

Next environment work: align the configured native cwd with its submission
workspace, probe actual protected native filesystem read/write/publication,
and provide a tested compatible file-operation route without weakening private
path boundaries. Then retry a fresh autonomous run and audit native decisions,
feedback, distinct candidate digests, receipts and selection. The bounded
local service remains available; no run storage was removed.

Common platform improvement: initial run exceptions now retain
control/runtime_failure.json with error class, value-free rsiplat call frames,
controller PID and worker-ready boolean. Exception messages are omitted.
Diagnostic write errors do not mask the primary exception or bypass resource
cleanup. This change is local and not yet installed in the live workers.
38 focused configuration/recovery tests passed, including secret exclusion,
prior-run reset rejection and cleanup when diagnostic I/O fails.

AAR controller1883211 and AI4AI controller1878358 remained alive in the initial
inspection; AAR candidate evaluation and AI4AI successor Formal scoring were
running. No new final scores were observed. Godel question six stays held.
The full plan, isolation, recursive RSI and external-user gates remain open.
