# Public Compute workspace bindings

The previous goal turn was progress: shared policy extraction and branch
synchronization were committed, and a protocol-matched fixed Gödel replay was
started with predecessor remaining budget. The active objective remains open.

Commit `1ae17bd7b66473111c9619ed42518b2339a8d008` makes all five TaskSetup
Agent-workspace bindings consume public Compute `host_mount_path` and
`agent_mount_path`, instead of backend private fields. A common staging helper
publishes the worker path and remaps adapter-owned opening/inventory path hints.
Published upstream instruction files are not rewritten. Private Host paths
are absent from the submitted public mapping. GPQA's legacy launch helper now
receives an explicit mount root; callers and its scoped-model test were updated.

Gödel binds its private model-RPC queue to the actual ready solver lease and
uses the backend's worker-side queue path. AIME checks actual evaluator/Agent
mount separation after lease readiness, before private inputs are copied.
Equal or nested aliases are rejected. AAR native judge mailbox arguments use
the actual evaluator lease mapping. AI4AI resolves Formal compute through the
same run-selected factory resolver as the driver; an external-factory test
verifies selection rather than builtin fallback.

Validation includes 84 selected startup/mapping tests, a later 64-test affected
selection, and separate lifecycle tests. These selections overlap and should
not be summed as unique checks. Linux run
`platform-linux-contracts-20261010-6e7315e8be` completed 215 selected tests,
zero failures or skips, with no real provider calls or GPU allocations. This
is not all-repository or runtime-isolation acceptance. Fixture queue tests
explicitly do not claim real offline boundary enforcement.

Installed snapshot:
`/mnt/shared-storage-user/account/rsi/source/runtime/platform/platform-1ae17bd-installed`.
Wheel SHA256:
`0c0cb6aa9c0580cac298d9250494f591eb72fca9c023608fb0cbc6a74c52b1e3`.
Critical source/archive/wheel/installed files were compared byte-for-byte.
Existing AI4AI, AAR and Gödel controllers retain earlier immutable snapshots;
none was reset or moved to this new implementation during execution.

Remaining compatibility work includes AI4AI internal asset staging's legacy
backend helpers and hardcoded training mount paths. Shared-storage-free remote
candidate transport is not supported by these shared-workspace TaskSetups.
The current change still needs propagation into task branches and real
execution under a genuinely different physical backend layout.

Live AAR evidence now shows `test-007` and `test-013` failed at lease request
with `LeaseRejected`; training outputs are absent. Its initial package permits
one concurrent GPU, while baseline HEVAL holds one GPU. The rejection reason
must be independently classified before attributing both failures to that
capacity conflict. Current reviewed-action feedback exposes only execution
phase, which is insufficient for informed retry decisions; safe typed failure
codes and retryability are a follow-up. Do not change a live run's GPU limit,
retry the method on Host's initiative, or treat this as model-method failure.

Five formal closures, durable complete-session recovery, cumulative accounting,
hard runtime isolation, recursive Monitor replay and external-user acceptance
remain required by the original goal.
