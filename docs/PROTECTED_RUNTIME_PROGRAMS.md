# Protected Evaluation Runtime Bundles

`build_protected_runtime` packages fixed program bytes from trusted plugins into a deterministic `tar.gz` archive whose digest is independent of input file order and packaging timestamp. Files are restricted to the platform program namespace, and path traversal or size-limit violations are rejected; identical program bytes always map to the same `sha256` digest and protected directory.

```python
from multivac_rsi.protected_runtime import build_protected_runtime

bundle = build_protected_runtime({
    "src/multivac_rsi/task_protocol/grader.py": frozen_grader_bytes,
})
root = bundle.stage(host_compute, host_owned_lease, directory=control_directory)
```

A backend must declare the `protected_runtime` capability and implement the Host-only staging extension. The Gateway requires a `READY`, Host-owned lease, and `AgentGate` (`Agent Gate`) exposes no staging operation. Unsupported backends never fall back to writing protected directories through research execution commands; task plugins should check backend capabilities before allocating resources.

A managed backend first validates the uploaded archive's canonical path, non-symlink status, byte size, and digest, and then verifies and extracts directly from **those exact bytes** to prevent time-of-check/time-of-use re-reads from a mutable path. Symlinks/hardlinks, duplicate archive members, path traversal, and oversized uncompressed payloads are rejected; the target protected directory must reside outside any writable or private root and must not already exist. Staging only writes program files—it never executes code inside the bundle and cannot overwrite an existing directory. Subsequent execution preserves existing file-permission boundaries and privilege dropping.

Test verification: Windows 71 passed / 2 skipped; Linux 73 passed. A live ROLL, 0-GPU, network-disabled Host-owned DEPLOY check verified staging, execution, and tamper rejection: even when the research process attempted to modify file permissions and overwrite files, the staged program bytes remained unchanged; management-credential isolation checks passed, and the worker reached `Stopped`. Evidence: `docs/evidence/2026-10-09-protected-runtime-programs.json`.

This capability provides fixed program staging; it does not replace read-only mounts for large models or datasets, full `TargetScope` enforcement, cumulative state recovery, or untrusted-code auditing. AI4AI filenames, source-identity adaptation, and task-specific directory layouts remain the responsibility of task plugins; the common runtime has no awareness of benchmarks, models, or grader metrics.
