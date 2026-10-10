# Reviewed training evidence and AI4AI input transport

The preceding goal turn made code and deployment progress. This turn leaves the full goal active: five task closures, safe recovery, isolation, recursion and independent-user acceptance are not all complete.

Commit `1a2e409` saves each reviewed AAR execution's stdout, stderr and typed status in a distinct private directory before releasing the training lease. Evidence binds method, frozen closure, approval and lease. Worker exit failure or timeout cannot publish a candidate; the action exposes only nonretryable `execution_failed`, without worker text. A typed post-execution failure cannot certify a safe retry. This corrects the former inaccurate claim that diagnostics were retained.

Commit `6f2d372` makes configured AI4AI staging local to the private Host and transfers the policy/data through Compute.put to the declared worker layout. Training receives public preferences/proxy data; only scoring receives Formal inputs. Each configured phase rejects equal/nested Agent and evaluator mounts before staging inputs. Configured startup no longer requires `_rsi_host_root` or `ensure_platform_rsi_dir`. Explicit historical named-mount scripts retain a compatibility branch. Backend capability negotiation and the fresh-training/scoring protocol are unchanged.

Validation: main/AAR branch 25 reviewed-action/training/setup tests passed. Main/AI4AI branch 91 affected tests passed, 2 POSIX checks skipped on Windows. Installed Linux selection `runs/platform-linux-contracts-20261010-7dd5d1113f`: 303 passed, no skips or failures, zero provider calls/GPU allocations. This is a selected contract regression, not a whole-repository or new physical-backend research acceptance.

Immutable deployment `/mnt/shared-storage-user/account/rsi/source/runtime/platform/platform-6f2d372-archive1-installed`; wheel SHA256 `e4bce9a585d3160a85ddad2400681c8e81d8f59e059016948e7d675cca20e3a1`. Built from Git archive, with all Python source/wheel bytes checked before transfer and critical installed files verified. Task branches updated: AI4AI `e16773b`, AAR `169ff98`. Running snapshots were not changed.

Scheduler observation confirms AI4AI third proxy worker Inqueue and Agent worker Running; AAR's Agent and baseline workers Running; Gödel fixed replay worker Stopped. AAR judge replies advanced to 501/504 requests during this turn. These observations do not imply new final task closure.

Next main-line acceptance: finish AI4AI Agent final choice and matched Formal413, finish AAR matched baseline and a real approved method/candidate loop, and solve Gödel recovery without silently duplicating uncertain calls or inventing final predictions. The safe retry behavior needs genuine Agent acceptance on a compatible run. Local-serve fixture acceptance previously stopped on invalid continuation; cumulative accounting currently has permissive ledger restore and non-idempotent charge methods, so a reliable restart claim still requires work.
