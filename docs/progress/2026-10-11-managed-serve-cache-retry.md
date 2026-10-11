# Real managed serve: cache failure retained, independent retry

First process-identity deployment diagnostic
`managed-vllm-process-proof-20261011-615b27b6f3` reached an actual Running
Role.DEPLOY worker, staged Qwen and launched vLLM through Host.launch_vllm_serve.
Its API server process478 exited during engine startup. Independent worker
observation verified the PID missing and retained exact root-cause log lines in
`operator_startup_failure.json`.

Root cause: torch/Inductor/Triton attempted its atomic compiled-file submission
under `/workspace/.rsi-home/.triton/cache` and received OSError18 EXDEV. No model
request, identity registration or successful managed inference was produced.
This is a startup failure, not proof the request guard failed.

After collecting evidence, scheduler job
`managed-driver-proof-20261011-114936-c62316-92c36` was stopped. Independent rjob get
confirmed Stopped/replica87pjd STOPPED. The controller1917638 remains alive until
its original bounded health wait expires; its final Host release/report must
still be observed. No user experiment directory, model asset or failed evidence
was removed, and no live Python controller/source was hot-patched.

The separate retry changes only deployment cache environment to worker-local
`/tmp/rsiplat-{triton,inductor,vllm,hf}-cache`. It retains pinned image/model,
context262144, resources1GPU/8CPU/128GiB and the original platform runtimeeb52acc.
No permission boundary, auth path or serving decode setting was relaxed.
The new startup loop distinguishes authoritative process exit from an observer
failure: exit stops the diagnostic; failed observation remains uncertain until
the existing deadline. This avoids waiting ten minutes after a known dead process.

Retry run `managed-vllm-process-proof-20261011-bce1fba3b1`, controller1918240,
lease-d42db2dc3d03. Latest exact-controller observation confirmed it live in
waiting_ready, without success receipt or provider calls. Continue observing
that handle; do not recreate a job solely because an observation times out.

The public process-identity interface and separate Linux observer passed95
Windows checks/1 skip and374 Linux checks, including actual process replacement.
That proof is distinct from this still-incomplete served-model deployment check.
Core implementation and docs were synchronized to all five branches. The real
proof uses a fixed short-output request and does not alter Agent generation
allowance128000 or constitute autonomous research.

The full platform goal remains active. Managed inference/stop/refusal and resource
cleanup still need terminal evidence. Remote API enforced bounds, endpoint
authentication, final common-version five-task acceptance, training scope,
LLM/VLM/Agent library acceptance, hard isolation, all-role budgets, N-layer RSI/
replay/reconnect and external-user acceptance remain open. AAR has completed
native scoring but no eligible Agent final selection; Gödel request6 is shelved.
