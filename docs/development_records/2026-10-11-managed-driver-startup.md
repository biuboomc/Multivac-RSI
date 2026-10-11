# Temporary local Driver startup work

The user authorized temporary managed Qwen3-4B Driver validation, including one
additional GPU. MiniCPM target and fixed evaluation protocols remain unchanged.

Implementation in progress:

* Optional `driver_service` entry point is independent of task setup. A trusted
  plugin uses this Host's Compute gateway and returns only endpoint, binding,
  and bounds evidence. Effective transport is frozen separately from launch.
* Example vLLM plugin takes model assets, image, context, resources, environment,
  runtime, identity profile, and server arguments from configuration. It
  verifies fresh implementation and over-context rejection, then charges a
  guarded fixed inference through request reservation/settlement.
* New GPQA launcher prepares an independent task-package copy and run directory,
  preserves five attempts and full100, with persistent one-GPU Driver and one
  target GPU. Explicit run budget: 21600 wall seconds, 43200 GPU seconds,
  maximum two concurrent GPUs, 128000 output allowance, 7200 request timeout.

Generality review: Kernel contains only plugin selection, lifecycle, same-Host
binding validation and effective configuration evidence. vLLM/PJLab/image/model
details remain outside Kernel. The deployment result cannot replace Agent
instructions, iteration policy or candidate choice. No benchmark-name branch
was added. Managed-service checkpoint restoration currently refuses before
allocation; fresh binding recovery remains future work.

Validation is pending. Local focused tests were started, but command execution
and tests are slow. No new research episode has been submitted yet, and none of
these changes increases the five-reproduction completion count. Preserve
`uv.lock`; do not deploy a mutable working tree as an immutable runtime.
