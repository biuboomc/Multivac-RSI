# Configuring Python for Compute Workers

The optional `worker_python` setting on the `rjob` backend specifies the Python interpreter inside the container image used for controlled operations and credential-boundary checks. It is separate from `control_python` on the control host, the Agent runner's Python, and the Python interpreter selected by training scripts.

```json
"formal_compute": {
  "backend": "rjob",
  "options": {
    "control_python": "/usr/bin/python3",
    "worker_python": "/opt/conda/bin/python3",
    "automount_service_account_token": false
  }
}
```

This example shows a standalone Compute configuration inside a task plugin; the same options may also be placed under `compute.options` in a public run configuration. The backend does not recognize ROLL, conda, or specific task names; the operator selects the interpreter path for the target image. When unset, automatic discovery via `bash -lc 'command -v python3'` remains in effect; if automatic discovery fails, the backend explicitly requires configuration rather than guessing other interpreters.

The path must be a canonical absolute POSIX file path and must not reside inside any research-writable directory. Before execution, the backend resolves symlinks inside the image using `readlink -f` and rejects any interpreter pointing into a research directory; it then validates the resolved path through an isolated standard-library startup check. Failures neither switch automatically to another interpreter nor cache the failed result. Once validation succeeds, the same worker executes the existing process boundary using the resolved interpreter path and corresponding `PATH`, preserving service-account and management-credential checks.

When a single Compute instance serves multiple images, `worker_python_by_image` may be declared. Each key must be a full digest-pinned image reference, and each value undergoes the same path and symlink checks. Matching is performed against the exact full image reference of the request; a matched entry takes precedence over the optional `worker_python` default, while unmatched requests fall back to `worker_python` or standard automatic discovery. If a matched entry fails validation, it does not fall back to another interpreter. The mapping is copied at construction time and does not change if the external configuration object is mutated later.

```json
"worker_python_by_image": {
  "registry.example/training@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": "/opt/conda/bin/python3"
}
```

In AI4AI v5, public `TRAIN` leases use a different image from the Agent runner, so configuring an interpreter on `formal_compute` alone cannot cover it. The per-image mapping has been verified on a single backend instance: ROLL uses the explicit conda path while the Agent image retains its auto-discovered system path, and neither image names nor model names enter the Kernel. Verification evidence is recorded in `docs/evidence/2026-10-09-controlled-worker-environment.json`.

Live diagnostics against the current digest-pinned ROLL image confirmed that neither default login nor non-login SSH `PATH` finds Python, `/usr/bin/python3` does not exist, and `/opt/conda/bin/python3` resolves to Python 3.11.13. With explicit configuration, a 0-GPU worker completed credential-boundary checks and controlled standard-library commands and was cleanly released. This diagnostic does not substitute for GPU training or full task closed-loop acceptance.
