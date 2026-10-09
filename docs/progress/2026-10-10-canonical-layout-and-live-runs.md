# Canonical layout and live reproduction state

Date: 2026-10-10. This is a point-in-time engineering record, not a completion
claim for the five-task platform objective.

The storage owner retained source, original assets, private evaluator material,
runtime build inputs and development records under
`/mnt/shared-storage-user/account/rsi/source/`. New experiments belong under
`/mnt/shared-storage-user/account/rsi/runs/<run-id>/`. Old cleanup guidance
from 2026-10-09 is obsolete because the top-level RSI path now contains source.
Root and shared filesystems had approximately 33GiB and 778GiB free when work
resumed; availability can change while runs are active.

## Shared platform behavior

- `fea3f80` makes the rjob adapter derive its GPFS mount URI from the configured
  Host root. The task examples set `compute.options.rsi_host_root={run_dir}` and
  `transfer_temp_root={run_dir}/transfer_temp`; a worker mounts only the new
  `run_dir/rsi-*` child, not its sibling control, Monitor or private evaluator
  files. Custom GPFS locations may set `rsi_gpfs_prefix` explicitly.
- `24fa9b5` permits a new run directory to contain only its selected
  `launch.json` and optional controller stdout/stderr logs at bootstrap. Prior
  authority, ledger or workspace state still refuses a fresh launch. Each Host
  freezes `control/run_config.json` before the Agent starts.
- Both changes were cherry-picked into all five task branches. Windows selected
  mapping/startup tests passed, and the installed Linux versions of Gödel, AIME
  and AI4AI each passed their selected bootstrap and mount checks.
- Six versioned source archives, SHA256 values and Linux wheels were retained in
  `source/source_archives/`, `source/code/` and `source/runtime/`. Historical
  snapshots remain intact. Every current control run uses an immutable source
  snapshot and an independent run directory.
- The driver is selected separately from each target model. A fresh gateway
  check returned HTTP503 for Luna/Responses at 128,000 and HTTP200 with a
  nonempty stream for Gemini/Chat Completions at 65,536. The three new runs
  explicitly use Gemini/65,536 with 7,200-second provider timeout. This does
  not change Godel's evaluated solver policy or AIME's fixed 16,000-token
  target decoding protocol. No credential value was stored in a config file.

## Task evidence and differences

| Task | Current evidence | Task-specific configuration or remaining acceptance |
| --- | --- | --- |
| RSIBench GPQA Diamond | Historical five-round Agent run and weight evidence remain in prior reports; new canonical branch, asset paths and worker/Gate staging passed preflight. | MiniCPM training data/weights and complete `seed23_random_100` protocol. A fresh five-round run under the new layout has not been claimed. |
| Gödel GPQA+DROP | New `runs/godel-20261010-beb7cece41` has a live Agent worker. Gate records `eval.task_view`, reference requests and wait/feedback observations; the first reference evaluator failed with a provider category, and the Agent requested a retry. | Solver code is the research object; no MiniCPM training. Both validation metrics and the full repeated final protocol must finish. There is no selected new candidate or final score yet. |
| PostTrainBench AIME 2025 | New `runs/aime-20261010-9116efec1c` has a live Agent worker and a completed official 30-question reference at 13/30. The Agent has read aggregate feedback. The preserved offline cache, its SHA256 manifest, pinned upstream source and initial MiniCPM weight hash passed preflight. | Agent must supply a training method and complete `final_model`, then obtain official evaluation. Zero completed trained candidates so far. Private cache files were absent from the Agent staging directory. |
| AI4AI Formal | New `runs/ai4ai-20261010-5289ed7672` has a live Agent worker. Gate records target/status/last-result reads. | DPO/proxy decisions and fresh-retrain Formal413 remain task-specific. No new completed candidate or Formal result yet. |
| Anthropic AAR sycophancy | The installed AAR three-monitor adapter passed 48 selected Linux fixture checks from the retained source snapshot. Its new suite contract passed installed Linux checks and verified the pinned upstream revision, complete seven input files, row counts and hashes. A Host-only copy lives under `source/private_evaluation/aar_sycophancy/` with 0700/0600 permissions. | Still needs actual monitor calls, reviewed offline training, protected judge mediation, full native seven-benchmark receipts, matched baseline, capability gate and a registered TaskSetup. No AAR research run or score is claimed. |

The original AAR held-out file in `source/assets` is root-owned and mode 0644;
the current user could not change its mode. The new protected copy has restricted
permissions, and the intended evaluator must use that copy. The original
source's broader filesystem visibility remains a limitation for multi-user
Host-level secrecy; evaluator and Agent mount separation has not yet been
accepted as a complete AAR task boundary.

## What is shared and what is configured

RunConfig, Agent Runtime, AgentGate, Compute/Environment, versioned candidates,
EvaluationBackend lifecycle, Monitor and the reviewed method action are shared.
The selected source assets, writable research object, images/resources, driver,
evaluator library and fixed scoring protocol are task configuration or plugins.
The Host initializes these fixed capabilities and responds to Agent requests;
it has not selected a research method, generated training examples or forced a
new Agent iteration in the live runs.

The platform still needs stronger cumulative recovery/budgets, real LLM/VLM/
Agent library integrations, the native AAR execution path, multi-level RSI and
external-user acceptance. Task metrics and these platform capabilities require
separate evidence. The active runs may produce more results or errors after
this record was written.
