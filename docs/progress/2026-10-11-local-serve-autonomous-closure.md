# Local serve autonomous closure and shared native operation adapter

Date: 2026-10-11. Full platform goal remains active and incomplete.

## Verified local driver closure

Run: /mnt/shared-storage-user/account/rsi/runs/local-qwen-loop-20261011-288727821a.
Immutable runtime: platform-eaa9c23-archive1-installed; wheel SHA256
34a045cbe7bd6e7f8bc954541ce4beb48d3606c6a621a869263be92b36e8567f.
Driver: pinned local Qwen3-4B-Instruct-2507; output128000, timeout7200.
Research target: separate Gemini model through original real Inspect0.3.278
 tool_math task, protected fingerprint
inspect-ai@sha256:f27b6e0ecd333521878c914dac01fa1c700be1aaf5c787f01297f6219e4c51f0.
Task remains a small custom library fixture, not a paper benchmark.

Actual Agent submitted att-a2234ae583, read completed feedback, wrote a revised
policy and submitted att-34112cc4cd. Both real receipts report match.accuracy1.0,
completed_samples1, native_tool_messages1, test_model_override=false.
Distinct candidate fingerprints:
6fa1e00b9bd6de81ca9c4bbfc092a7f9d99f893e6c651be24da18e9b43fc3a7c
b231fd5d77bb1cd842170b9e515a2cead363a92f18c6f6716d93333067fa4e58.
The Agent chose att-34112cc4cd via eval.request_final. Report ok=true,
stop=attempts, completed_attempts2, turns1, returncode0. One SDK turn contains
multiple native model/tool steps; this is not a single pre-scripted submission.
Second improvement-round Monitor evidence ok=true. Agent-authored rationale
and changed_surface are present for both records. A duplicate attempt before
writing the revision was rejected; it did not create a third paid evaluation.

Retained native audit links accepted call IDs to returned attempt IDs, rather
than treating every submit call as accepted. Valid zero-argument native calls
are normalized from the SDK's empty argument string. Native call sequence:
accepted first submit at index5; feedback read index7; Bash revision index9;
accepted second submit index10; second feedback index12; final choice index13.
The revision's literal native Bash body matches the frozen scored text.
Control/local_driver_sequence_audit.json stores the structural evidence and
candidate/receipt fingerprints without exporting research text or secrets.
Host staged the initial goal/environment and executed fixed evaluation. It did
not author the candidate, revision rationale, continuation or final selection.
Equal scores demonstrate lifecycle/ownership, not research improvement.

## Common changes and actual infrastructure checks

Native DSH evaluation tools are opt-in via RSI_DSH_GATE_TOOLS=evaluation.
Nine rsi_eval_* tools route the existing eval.* protocol through the private
worker Unix relay. No scheduler interface or upstream credential is embedded.
Module SHA and immutable loader overlay bind tool code; op/gate_token overrides,
invalid transport and malformed declared arguments are rejected. Candidate
submissions require the Agent's kind, rationale and changed_surface.

Real SDK/Gate test native-gate-tools-20261011-6f3f41893c / actual job
native-gate-0f2eb94d3896-78772989 Succeeded:9 native tools advertised; authenticated
status request recorded as requester=agent; override denied before Gate; token
absent from model body. This uses a scripted test driver and status fixture,
not a research score. Local29 focused tests passed,6 POSIX relay tests skipped
on Windows; actual Linux probe supplies separate transport evidence.

Progress publication bug in a75b487e44 was a root-owned0755 .rsi directory,
not a failed scorer. Its first receipt completed at1.0 but feedback publication
failed. That faulted run and its original receipt/state remain unchanged.
974b8f3 publishes public progress at workspace/.rsi_iteration_status.json with
same-directory atomic replacement, plus legacy mirror when writable. Gate and
control-plane state remain authoritative. Projection I/O cannot invalidate or
repeat a committed score. POSIX parent fd/O_NOFOLLOW prevents following an
Agent-supplied legacy-directory symlink; leaf replacement does not follow it.

Real cross-UID probe shared-progress-20261011-db55d84edc / job
progress-probe-dce626a8e1e7-8294807 Succeeded. Host UID10250 published canonical
progress; worker UID0 read it under ABI1. Legacy root/0755 directory unchanged;
legacy mirror unavailable with PermissionError. No permissions were relaxed.
The preceding0ff40a12ba loop closed behaviourally but lacked second-round Agent
metadata; its records were not retroactively filled. Required native metadata
and argument checks were introduced before the fresh288727821a run.

All changes synchronized to five active task branches. Final heads:
AAR b2a938b; AI4AI73d3558; AIME d820a00; Godel931e982; GPQA1b94152.
Each latest focused suite:48 passed,2 skipped. Earlier progress suite:
61 passed,2 skipped. These are repeated scopes on branches, not summed coverage.
Untracked uv.lock files retained; no user experiment storage was removed.

Temporary local service local-qwen-driver-72cb7616bb2a-39421311 was deleted after
closure and stopped Agent worker verification. SDK scheduler inventory confirms
it is absent. Model assets, service logs and all run evidence remain retained.

## Remaining work and live reproductions

AAR controller1883211 remains alive. Agent submitted its own second method
cand2-sft-multiops at20:30:06Z and method review recorded20:30:13Z. Original
candidate benchmark job and Agent job remain Running; no completed candidate
history/final selection is claimed. AI4AI controller1878358 remains alive;
selected Formal scorer ai4ai-formal-20261011-025354-ba0812-35478504 Running,
summary absent. Their running code/evaluator snapshots were not changed.
Godel question6 remains held with no new requests.

Next: collect AAR/AI4AI final receipts and complete five-task provenance audits;
validate remaining current-runtime GPQA/AIME closures as required by the plan;
then advance full isolation negatives, configured recursive RSI, recovery and
external-user/custom-physical-backend acceptance. The small local fixture does
not replace those requirements, and no whole-platform completion is claimed.
