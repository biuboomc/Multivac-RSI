# Reviewed task actions

Tasks can expose named actions alongside Compute and Evaluation. A trusted
TaskSetup binds a run-scoped `TaskActionRegistry` before Agent execution, using
`host.bind_task_actions(registry)`. Gate bindings cannot be replaced during that
run, and there is no Agent binding/approval operation or global action registry.

The current `ReviewedMethodAction` bridge supports:

```text
multivac-rsi action list
multivac-rsi action submit reviewed_training --path proposal --request-id method-v1
multivac-rsi action wait reviewed_training method-v1 --timeout 120
multivac-rsi action execute reviewed_training method-v1
multivac-rsi action status reviewed_training method-v1
multivac-rsi action wait reviewed_training method-v1 --timeout 120
```

`submit` detaches the full closure through ArtifactStore before invoking the
selected reviewer. The default required files are `run.py` and `method.md`;
tasks can require other files, such as a results-free `paper.md`. A submission
ID reused for the same path returns the original frozen proposal; modified
research content needs a new ID. The request cannot specify Host paths, backend
credentials, an approval or execution command.

`execute` is a separate Agent request and accepts only a method ID. It validates
the approval binding and closure hash before invoking the selected executor.
Repeated execution requests attach to the same execution state, including after
failure; they do not silently run another training job. Repeating an experiment
requires a new method submission.

The binding includes closure hash, action/protocol, required files and checks,
closure size limit, public check names, source provider identity, reviewer and
executor fingerprints. Reviewer returns `ReviewVerdict`; missing/malformed
approval or an unsuccessful required check cannot authorize execution.
Public responses expose IDs, hashes, state, allowlisted boolean checks and a
completed output ArtifactRef. Review evidence and detailed failures stay private;
configured sensitive values are redacted before private persistence.

The executor receives the exact frozen path, MethodBinding and immutable
protocol. It returns a stored ArtifactRef. It must use the selected Compute or
Environment interface and honor its fixed execution resources, asset identities
and isolation policy; the shared bridge does not invent a training method or
substitute a local scorer. All research code/data/configuration must be in the
closure or fixed verified assets; external mutable dependencies are not magically
frozen by hashing a directory.

For workers without a shared Host filesystem, bind `snapshot_source(relpath)`
through the public Compute/Environment interface. For example, a selected worker
binding can call `compute.get(lease, worker_workdir / relpath)`. The callback
returns a directory ArtifactRef verified by the Host store; it does not use a
backend's private `_rsi_host_root` or expose physical paths to the Agent.

Tasks that require this channel must exclude raw TRAIN or equivalent bypasses
through `TaskSpec.agent_requestable` and resource roles. Their candidate validator
must call `controller.require_output(method_id, candidate_path)` before scoring,
so arbitrary uploaded or CPU-trained weights cannot bypass approved execution.
Those task-specific integrations are necessary; merely adding the new commands
does not enforce a reviewed-training requirement on existing tasks.

The threaded bridge restores approved/rejected/failed/completed records only
when closure, policy and callback identities match. It cannot reconnect to running
callbacks or cancel running training and advertises these limitations. An
observation timeout leaves the same method/handle intact. Shutdown cancels queued
callbacks and waits for running ones before the owning Host releases resources.

Current verification uses local fixtures and actual TCP Gate/CLI calls, with no
native monitor, model training or GPU claim. AAR still needs its original three
monitor checks, protected seven-benchmark runner, judge RPC, matched baseline,
capability gate and real Agent-owned task integration.
