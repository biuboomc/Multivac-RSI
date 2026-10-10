# Workspace mapping and native VLM evidence

The previous turn made concrete progress: shared cleanup fixes were committed,
tested and deployed, and three independent Agent controllers were launched
after terminal quota failures. The original active goal remains open.

Inspect submission exposed a general runtime defect: the harness working
directory was not the shared submission root, and the generic setup only knew
the Host path. `3705e925f9419633e167cf7b546a6263bc76cbef` adds the optional
Compute `agent_mount_path` extension paired with `host_mount_path`. The gateway
restricts lookup to Host setup, validates canonical worker paths, and the
generic TaskSetup publishes only the worker path in safe staged instructions.
No scheduler convention enters Kernel. 75 related tests passed, one POSIX test
skipped on Windows. A separate mapping validation run is
`inspect-mapping-20261010-e08a340634`; previous live sessions were not reset.

`e1128c384e1163191d481caadc90d20c0f6c62f2` extends Inspect to native VLM image
content and adds a fixed visual fixture. The native bridge refuses a VLM
receipt for a text-only task. Image content is pinned as a protected asset;
library-native image count is retained. 24 selected tests passed.

Real provider smoke `inspect-vlm-20261010-bf8e243d05` completed on
`openai/gemini-3.8-flash`, handle `eval-e050f610c8744de488900969b5ec4501`:
one image, one sample, match.accuracy=1.0, 1127 input/91 output tokens.
No model override. Candidate SHA256:
`094d5a6fcb448e81fce0545d4719c3cef2ba1e8877b98a030738b511f7c1ed45`.
Protocol fingerprint:
`inspect-ai@sha256:0858284d55dd9c87b7f9c17a28821778140612814b962e75cd177d5f596bfcbb`.
Both identities matched the native receipt. The Host wrote the fixed smoke
policy, so this evidence is not research Agent autonomy. This synthetic
example is not official benchmark or isolation acceptance.

Current AI4AI Agent submitted `att-999d88587b`, running. AAR reference remains
running with 133 completed judge replies/145 requests at the latest snapshot.
Typed private provider outcomes are being added for subsequent snapshots:
HTTP code/result category, request identity and attempt number only, without
prompts, exception text or provider bodies. They do not change charged usage,
and a diagnostic write failure cannot retry a successful provider request.
22 selected AAR tests passed, one POSIX test skipped on Windows; Linux
permission verification is still required.

Five-task formal acceptance, autonomous library iteration, full recovery,
budgets, runtime isolation, recursive RSI and external-user acceptance remain
open. Do not equate these narrow runtime proofs with final completion.
