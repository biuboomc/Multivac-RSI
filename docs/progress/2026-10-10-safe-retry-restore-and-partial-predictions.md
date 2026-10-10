# Safe retry restoration and partial prediction retention

Implementation commit: `b0eb389d57477f9a6d13d6ac420923939250473e`.

Reviewed actions now reject restored retryable failures unless the persisted state is an execution failure, execution has been attempted, no output exists, frozen approval matches, and all required checks passed. Failure kind/code pairs and capability flags are validated. The Agent must explicitly request each permitted retry; the Host does not initiate it.

Gödel provider disconnects are classified as nonretryable transport failures because the provider may have processed the request. The evaluator retrieves actual worker predictions before failure handling and lease teardown, preserving a private partial file. A failure-path test verifies retention before release without publishing metrics.

Validation: Windows selected tests 33 passed, 1 POSIX skip. Linux selected contracts 237 passed, no skips or failures, in `runs/platform-linux-contracts-20261010-00ed45705e`. These checks made no real provider calls or GPU allocations and do not establish whole-repository acceptance.

Installed immutable runtime: `/mnt/shared-storage-user/account/rsi/source/runtime/platform/platform-b0eb389-lf1-installed`. Wheel SHA256: `c015f065759eaec4f6a9c1232c9ab34a73c93def367e0114e00eb6aa2e450b60`. It registers all five task setups and generic workspace evaluation. Source/archive/wheel/installed critical files are byte-identical. An earlier Windows checkout wheel failed byte comparison because of line endings; installation was blocked. The replacement was built from the Git archive. Failed deployment material was retained.

Existing AI4AI and AAR controllers remain on their original immutable runtimes. This change cannot retroactively make their previous execution failures retryable. As observed after deployment, AI4AI's third public128 candidate was running; its first two scored 0.421875 with no final selection. AAR's reference remained running with 287 completed judge replies. Completion, Formal413 acceptance and AAR trained-candidate acceptance remain outstanding.

Gödel fixed replay `godel-fixed-replay-20261010-3d591645f0` is terminal failed. Corrected inventory found six requests and six RPC responses, but no prediction artifact. RPC responses are not solver final predictions. Do not claim restored scoring or blindly repeat uncertain calls. Safe recovery requires separately validated replay semantics, preserved original source/protocol/budget/deadline, and genuine final prediction provenance.

Branch propagation is complete for applicable paths, preserving absent benchmark/action modules rather than importing partial dependency trees. Branch heads: AI4AI `1d58eac`, AAR `c920906`, AIME `6dcd278`, Gödel `b67f342`, GPQA `7b583fb`. The four non-AI4AI branches each passed 56 common mapping/resource/config checks; AAR additionally passed 23 action/task/native checks; Gödel passed 7 affected checks with 1 POSIX skip on Windows; AI4AI passed 70 affected checks. Empty selected path lists are skipped explicitly when exporting selective patches, because an empty Git pathspec would export every changed file.

Remaining: validate Agent-driven resource retry on a new compatible run, complete five task formal closures, and implement safe persistent recovery and portable candidate transport. The legacy AIME/GPQA/Gödel branches do not gain reviewed-action support solely from this sync; that interface remains present where already implemented.
