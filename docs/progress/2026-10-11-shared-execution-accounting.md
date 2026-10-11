# Shared private execution accounting

`191fc5d` introduces `Host.create(..., accounting_host=root)` and a common
Compute admission group. Private scopes keep independent execution policy,
artifacts, credentials and lease lookup tables. They share the root Budget and
deadline; pending/active resources count against root concurrency. The binding
is retained under control storage and cannot be removed on resume to obtain
another allowance. Root shutdown drains registered child Hosts.

AI4AI's configured private replay uses this interface. AIME's evaluator Host
also uses it and retains an offline DEPLOY role even when the public Host's
DEPLOY role is open for a temporary local Driver. Task semantics stay in these
plugins; the common interface contains no benchmark dispatch.

Validation:

- 128 focused Windows contracts passed; GPQA branch accounting/gateway checks
  passed 30 cases after preserving its intentionally absent unrelated plugins.
- Linux `platform-linux-contracts-20261010-d0914e06fa`: 585 passed, four upstream
  deprecation warnings, no paid model calls or GPU allocations.
- Real two-CPU-lease probe `execution-accounting-live-20261011-7a78f38cf0`: both
  scopes executed successfully; private lease lookup through the root refused;
  both receipts reduced the root's remaining leases from 10 to 8; root close
  drained both; reassembly retained cumulative usage and the original deadline.
  Model calls and GPU allocations were zero. Both scheduler jobs were separately
  confirmed Stopped (`accounting-root-20261011-171902-40bbbd-43715205` and
  `accounting-private-20261011-171930-13caab-70976173`).
- The earlier probe `45b290da75` failed before allocation because the operator
  had not created the configured backend parent directory. Its evidence remains.
- AIME binding plus accounting/task contracts: 48 passed. No research or scoring
  was launched by the binding fixture.
- Follow-up `7d721de` deployed immutable AIME scope integration. Linux
  `platform-linux-contracts-20261010-3f1abe8860`: 586 passed, four upstream
  warnings. Public changes synchronized to the five active task branches;
  intentionally absent unrelated task plugins remain absent.

Aggregate allowance comes only from root configuration. This does not implement
separate child spending quotas, distributed budget admission or reservation of
future GPU seconds for all live leases. Live Formal and multi-layer acceptance
remain open; these tests must not be reported as their completion.

GPQA temporary 4B Driver episode `687ce51986` stopped with two turns and zero
candidates after CLI supplied a wrong TRAIN image for an omitted image flag.
The raw call was consistent with the brief; see the Host image-default report
for corrected attribution and the common fix. Baseline evaluation drained,
controller exited and Driver was confirmed Stopped. Its native session and
checkpoint remain. The Host did not author a continuation or choose a candidate.

Larger temporary Driver metadata preflight `moe-driver-preflight-20261011-93bed75250`
verified public Qwen3-30B-A3B Thinking revision
`144afc2f379b542fdd4e85a1fcd5e1f79112d95d`, declared context262144, safetensors
61066575656 bytes and sufficient shared-storage space. Metadata is not inference
or single-GPU capacity evidence; deployment still needs fresh live verification.

Pinned download PID1941354 began under
`source/development_records/local_driver/pinned-driver-download-20261011-18df62c2e4`.
Its options freeze repository, commit, destination, expected model type/context
and storage reserve. The downloader uses mihomo, verifies file size and LFS/Git
identity, and does not install environments or allocate GPUs. At the last check
the process was live and small configuration assets verified; all shard checks
remain pending. Old 4B experiments and their evidence are untouched.
