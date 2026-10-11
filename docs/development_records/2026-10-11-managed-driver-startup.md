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

Local focused startup/binding/bounds tests and five new managed-service tests
passed. Immutable runtime `0178367` and its independent plugin wheel were
installed after source/wheel/installed byte checks. Linux expanded regression
`platform-linux-contracts-20261010-424b0f6bea` yielded 509 passed and 8 failed;
failures expose AI4AI proxy/Formal stage semantics in earlier grouping changes.
That issue is being fixed through generic phase configuration, outside the
running snapshot. GPQA/Driver checks passed in that regression.

New configured episode `gpqa-local-driver-20261011-50597397c6`, controller
1928838, prepared the service and entered the real Agent session. Agent requested
the fixed baseline but native DSH write hit EXDEV; its attempted stop decision
could not reach the continuation file. Pending last-result was also mistakenly
interpreted as policy failure. Session ended `continuation_missing`, zero
candidates, with native trace/checkpoint retained. Authorized baseline evaluation
is still being drained; do not interrupt it or duplicate its request.

The next independent run will explicitly select the existing shell file-tool
composition and use generic pending feedback semantics. This does not bypass
filesystem isolation or let Host invent Agent decisions. Phase/group/AI4AI
checks have passed apart from a test's overly broad no-directory assertion,
which was corrected to verify no Host authority/ledger was created. Five phase
checks pass; pending/Gate/GPQA/file-tool/phase regression passes with one Windows
skip. Expanded fresh Linux regression is next. Preserve `uv.lock` and evidence.

Follow-up: runtime `46570dd` installed with wheel digest
`c2ebf5f7d41bc3b818a1cf2e64e59ede9a3759234d9fda9e99ec80a82a9e69be`.
Fresh Linux run `platform-linux-contracts-20261010-00324383f8` passed 550 checks.
Old baseline completed full100=0.37; Driver job
`rsi-20261011-144029-4d29c8-30242016` independently observed Stopped.
New independent run `gpqa-local-driver-20261011-d1601d73b3` submitted, PID
1930284, using shell file tools and the repaired pending feedback protocol.
The five task branches received common mechanisms; branches without the AI4AI
plugin retain their existing intentional absence of that plugin, rather than
silently importing a task implementation through conflict resolution.
