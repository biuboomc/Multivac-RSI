# Configured-Compute Evaluation Execution

Status: The shared execution path is implemented and end-to-end local CPU checks pass; live containers, GPUs,
`lm_eval` models, and the three-library combination have not been executed. This is not five-suite reproduction acceptance.

## Responsibilities and Entry Points

When `evaluation_runtime` is assembled, the built-in `command`, `lm_eval_harness`, and `inspect_ai` scorers
can opt into the shared `ComputeEvaluationAdapter`. Through the Host-injected `ComputeAdapter`, it handles
lease acquisition, readiness waiting, file staging, scoring execution, output retrieval, and lease release; it neither imports scheduler SDKs nor holds cluster connections directly.
Each library plugin remains responsible for its own command construction, dependency verification, result parsing, and feedback projection.

The Agent continues to submit candidates and decide its own iterations autonomously; the Host does not introduce any new training or research loop on account of this transport.
Fixed evaluation may request only the `HEVAL` role, while networking, mounts, and isolation are enforced by `TaskSpec` and the compute backend.
The Host `runtime_context` is never passed into the worker. Resource acquisition, release, and budget accounting continue to go through the existing Gateway.

User plugins can reuse the execution layer inside a trusted Host factory by calling
`configured_scoring_adapter(MyAdapter.from_target, target, runtime_context)`.
A scorer must be assemblable inside the worker environment from an installed evaluation factory; native backends that require Host-side dependencies
are not automatically converted into worker scorers. Native asynchronous backends remain free to consume `RuntimeContext` directly.

## Configuration Snippet

Below is an `evaluator_runtime` snippet for an `lm-eval` target. You must supply a real container image digest, dependency versions, and
platform source SHA256 digest; placeholders do not form a runnable environment. Omitting `execution` preserves explicit local-interpreter execution.

```json
{
  "fingerprint": "fixed-evaluator@sha256:<fixed-protocol-identity>",
  "python": "python3",
  "model": "hf",
  "model_args": {"device": "cuda"},
  "version": "0.4.9.2",
  "dependencies": {"transformers": "4.57.6"},
  "timeout_s": 7200,
  "execution": {
    "transport": "compute",
    "python": "python3",
    "runtime_source_sha256": "<64-hex-char-sha256-of-platform-source>",
    "ready_timeout_s": 7200,
    "lease": {
      "image": "registry.example/evaluator@sha256:<real-image-digest>",
      "timeout_s": 7800,
      "gpu": 1,
      "cpu": 8,
      "mem_gb": 128,
      "disk_gb": 40
    },
    "assets": {},
    "plugins": []
  }
}
```

`execution.python` is the worker bootstrap interpreter and `runtime.python` is the library command interpreter; both are paths
inside the worker environment and must not point to a Host virtual environment. If `runtime.python` is omitted, the library plugin
uses the worker's bootstrap interpreter during worker assembly. The lease timeout must not be shorter than the scorer timeout; `ready_timeout_s`
is the configured total deadline for resource readiness. Internally, each readiness observation polls for at most 30 seconds, and on an observation timeout or transient observation failure
it continues waiting on the same lease; only when the configured deadline expires does it stop waiting and release the lease, without spawning fallback scoring runs or replacement leases.

`runtime_source_sha256` binds the platform package source files staged for this execution, including package data files and excluding
bytecode caches. Read it from the active Host installation before writing the configuration:

```python
from multivac_rsi.evaluation_execution import runtime_source_identity
print(runtime_source_identity())
```

Source identity is verified both at startup and after staging transfer. Whenever platform source code is updated, update the configuration explicitly rather than silently carrying forward an older
digest. The platform transfers only its own source files and does not install training, inference, or evaluation libraries; the image must already provide Python >= 3.10 along with
the target libraries and their dependencies. Production deployments must select compatible version combinations rather than treating the example dependencies above as a certified configuration for any MiniCPM setup.

## Fixed Assets and Candidates

Candidates are staged automatically and their digests are verified before and after scoring. Additional fixed inputs are declared under `assets`, where `source` is a Host path and
`sha256` is computed via `payload_digest(kind="code", answers={}, path=Path(source))`.
Every `source` must be a regular file or directory containing no symbolic links.

Use `{asset:<name>}` in scorer configuration fields to bind the staged worker path after transfer. For example:

```json
{
  "include_path": "{asset:tasks}",
  "include_path_sha256": "<tasks-directory-sha256>",
  "execution": {
    "assets": {
      "tasks": {"source": "/host/fixed_tasks", "sha256": "<tasks-directory-sha256>"}
    }
  }
}
```

This snippet supplements a full `execution` configuration. Forms such as `{asset:<dir>}/subfile` or
`{asset:<task_file>}@<entry_name>` are supported; path suffixes must not traverse outside the asset root. Fixed assets are verified on both the Host and the worker, before and
after scoring. Bindings for asset source code, raw datasets, and the concrete evaluation protocol are supplied separately by user configuration.

External scoring plugins must be pre-installed in the container image, and `plugins` must explicitly list their
`multivac_rsi.adapters` entry-point names, such as `evaluation/my-scorer`. Arbitrary module paths are disallowed,
and unselected entry points are neither installed nor loaded automatically. The identity of plugin code and dependencies must still be bound by the image digest
and fixed protocol. A worker plugin receives no Host `runtime_context`; it must complete scoring within the leased environment
without calling cluster management interfaces on its own.

## Receipts, Usage, and Limitations

Each scoring invocation acquires dedicated resources independently and stores retrieved outputs under `compute_output` inside the Host evaluation directory. The Host re-verifies
candidate identity, protocol, and metrics; scores cannot be published if the worker fails, if staged inputs are modified, or if resource release fails.
`compute_execution.json` retains Host diagnostics, while `compute_usage.json` and Monitor record the lease,
the requested image reference, the source digest, and measured resource usage. Recording the requested image reference does not mean actual image contents have been independently attested.

The thread bridge records measured usage returned by the scorer's optional `usage()` method and preserves it when recovering completed receipts.
Resource usage already incurred by a failed scoring run is also preserved; unknown fields are recorded as `null`, and the Gateway remains responsible for cumulative budget accounting
without double-charging from this receipt. The current persisted state schema requires the `measured_usage` field with no backward-compatibility fallback for legacy formats.
The thread bridge still supports only queued cancellation and recovery of already-completed receipts; it does not reattach to an in-flight
worker scoring run after a Host restart or interrupt a scoring run once execution has started.

`LocalProcessBackend` validates only file staging and real local CPU process execution; it ignores container image tags and provides no isolation.
Strict tasks must reject unqualified environments based on backend capabilities. CLI fixtures in the current local test suite simulate only
native argument and result formats; real library loading, container image capabilities, and the five evaluation protocols still require separate acceptance verification.
