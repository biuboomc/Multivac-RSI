# Real user-plugin Agent runs and interface failures

The isolated Host DSH environment was prepared at
`source/runtime/user_plugins/user-host-dsh-0_1_5rc1-py310-v2/installed`.
SDK version is 0.1.5rc1; the manifest records seven downloaded archive hashes.
The first direct download attempt failed and remains as v1; using the existing
mihomo proxy at port 17890 then succeeded. An SDK context preflight with Node
v24.12.0 passed in `runs/user-harness-preflight-20261011-af3108d019`, without
calling the model or requesting a GPU.

The local Qwen3-4B-Instruct-2507 driver reused pinned revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, context 262144 and output allowance
128000, with 7200-second Agent timeout. It ran as
`local-qwen-driver-dbdbf46d30ac-78861227` on H200 node0098, reserving one GPU,
8 CPU and 128000 MB memory. Its experiment root is
`runs/local-qwen-driver-20261011-5d9600c798`. This service is separate from the
user task's CPU execution/evaluator plugin and was never supplied as a scheduler
tool to the Agent.

## First run

`runs/user-agent-plugins-20261011-02ec02c7f1/run` used installed example wheels
from source commit 431f4d6 and common runtime eaa9c23. It ended with
`continuation_invalid`, one SDK turn, zero completed evaluations and returncode1.
The retained native trace contains ten tool calls. The model wrote research
files and executed local Python commands, but did not issue any platform lease
or evaluation requests. It wrote a continuation object containing only
decision/reason, which does not satisfy prompt/stop grammar. This is a real
failed model run, not successful plugin autonomy or a scoring failure.

## Protocol correction and second run

Commit 463d0de adds valid JSON continuation examples to the generic DSH startup
protocol even when a user supplies a custom brief. It preserves subsequent
Agent-authored prompts verbatim. The example documents exact platform CLI
arguments and distinguishes local execution from accepted evaluation requests;
it does not supply a solver or next-round research method. Thirty selected tests
passed on main and separately on each of the five task branches. These repeated
scopes are not summed. The common changes were synchronized to all five branches;
the AI4AI-specific recovery audit remains in main/AI4AI, not unrelated task code.

Common immutable runtime is `platform-463d0de-archive1-installed`, wheel SHA256
`0ede885fb746608f055eed2b7ad42e9060b65495f4f78c0a2da630cd630f2622`.
Example wheels were again built from committed LF source and checked against
source bytes; installed archive SHA256 is
`83e2475ee95535914281d7336004826d0ea8907bd28ecf7aec8c60778ff1ddd7`.

`runs/user-agent-plugins-20261011-fec9ce06fd/run` used these versions. Actual
Agent Gate requests provisioned a CPU lease, waited, transferred a solver and
executed it. The get request failed because /output.json did not exist in the
unit. One accepted candidate `att-2fce7a70c5` completed and Agent read its actual
feedback; frozen payload digest is
`547ebdb167e5cc5bf636e1ac79e75183cc2498d52f995b6d3c3deb65da125039`.
No metric value or score provenance is inferred solely from the history count.
Later requests failed for a nonexistent output_v2.json and identical payload
resubmission. Final selection was refused before the configured minimum of two
completed evaluations. The session ended `continuation_missing`, two turns,
one completed attempt, returncode1. Native evidence was retained. No final
selection or successful two-round autonomous acceptance is claimed.

## Next action

The example's goal is to change a solver, but its frozen candidate is currently
an answers JSON file. Different program versions can produce identical answers,
which are correctly rejected by the existing duplicate guard. Fix the task's
candidate/evaluator contract to bind the actual source solver and execute it via
the selected Compute plugin; do not relax the guard, count failed requests, add
arbitrary nonce fields or have Host generate research candidates to force success.
The executable source version and actual execution output must both be bound to
the scoring receipt. This work remains outside Kernel task branches.

Both controllers were confirmed terminal before the temporary driver service
was deleted. SDK scheduler inventory then confirmed its exact job absent. All
run directories, native traces, model assets, package archives and failure
evidence remain retained. AAR credentials and Gödel question six are unchanged.
Hard isolation, live reconnect, recursive RSI, five-task final acceptance and
the genuine external-user autonomous first run remain full-goal requirements.
