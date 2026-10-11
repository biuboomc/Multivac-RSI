# Native submission contracts and Host clients

Third local episode: `gpqa-local-driver-20261011-088c4184cb`, PID1932516,
runtime `dd09b05`. Agent authored two harness turns. No candidate entered
evaluation and no TRAIN lease started. First TRAIN image was wrong and correctly
rejected; the corrected request encountered the operator's too-tight global
GPU ceiling (Driver+reference already held two). Five subsequent submission
commands omitted the actual `--rationale` and `--changed-surface` arguments,
despite the Agent's narration claiming they were supplied. Monitor correctly
rejected them. Final stop was `continuation_missing`; native trace and checkpoint
are retained. Baseline completed full100=0.37 at07:28:20 UTC.

Corrections prepared:

* Next launch retains the original task-package `max_concurrent_gpus=4` instead
  of clamping it to2. The persistent Driver still accounts for one GPU; each
  target lease stays limited to one GPU. Fixed training/evaluation and five-round
  stop policy remain unchanged. Run wall/token/GPU allowances stay explicit.
* Enable the existing native evaluation tool profile through configuration.
  Native submission schemas obtain their required fields from frozen Monitor
  configuration rather than imposing a second fixed field list. CLI and Gate
  remain available and retain their actual hard checks. Agent writes its own
  rationale and chooses its actions; Host does not manufacture research metadata.
* Extract a common configured Host model-client context from the Agent proxy
  assembly. AAR monitor can select its explicit bound transport and charge the
  same root budget. Its fixed monitor model is unchanged. Judge token metering
  remains a gap; this is not an AAR acceptance result.

Generality: schemas derive from task configuration, concurrency derives from
the existing authority, and request admission is shared across callers. No
benchmark/model-name dispatch was added to Kernel. Unknown provider bounds
cannot be replaced with a token estimate or a caller's unsupported declaration.

Windows focused transport, Native-tool, configured-runtime and AAR binding
checks pass. Committed-source wheel deployment and fresh Linux regression are
next; startup, rejects and baseline receipts do not prove the five-round loop.

Runtime `b895feb` is installed from the committed LF archive; wheel SHA256
`2031919f48e39a260e6a38b6ff13b8694fc34e1e693d1fb992b551b4f489b5c1`.
Linux `platform-linux-contracts-20261010-865c8e2ce3`: 568 passed, four upstream
warnings, no provider calls or GPU allocations. Driver job of episode three
`rsi-20261011-151354-8c5999-35301298` was independently confirmed Stopped.
New episode `gpqa-local-driver-20261011-53cd1f3529`, PID1933810, is submitted
with native evaluation tools and the original ceiling of four concurrent GPUs.
The effective run configuration and task package are frozen independently.
