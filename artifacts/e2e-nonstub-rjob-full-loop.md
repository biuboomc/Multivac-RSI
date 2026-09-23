# e2e nonstub × 真 rjob full-loop — branch `pr/nonstub-rjob-full-loop`

- **时间**: 2026-09-24 01:47:00 +0800 CST (Asia/Shanghai)
- **状态**: **PASS（codex × RjobRlaunchBackend × gpu=0 × 持 lease ≥3 eval.submit_attempt → 再 release）**
- **拒关返工**: Review/PM 拒 `082cd93`（先 `lease.release` 再 Host 评测；空 `round_*_last_result` / `projection_keys=[]`）
- **base tip（拒关）**: `082cd9371264692b2d2ced8c409a633f27a50de3`
- **branch tip**：**`bcd62ec2944e215855d85dbb4ad4e6623c7f961e`**（fix=`b925934`）（**未 push**）
- **配置包**: `examples/task_packages/demo_control`（package_id=`explicit-control`，score_backend=harbor fixture）
- **harness**: `codex`（非 stub）
- **compute backend**: `RjobRlaunchBackend`（`delete_job_on_destroy=False` → `rjob stop`）
- **executor**: `HarnessExecutor`（**非** InnerLoop / KeepGoal / TemplatePlan / KernelCycleImprover / ConnectCli / stub ENV）
- **路径模型**: 单次 `run_turn` 内 `lease.request→wait→connect` → **持 lease** 做 ≥3 `eval.submit_attempt` (+ `last_result`) → **最后** `lease.release`（stop≠delete）
- **workplace_mode**: `host_workspace_inprocess_no_work_container`（评测在控制面 workspace；**持 lease 证据**由 gate 时间线证明；**未**强制 worker 内评测）
- **session**: `full-loop-e1325216`
- **控制面**: control-host；跳板 Mac `youngdeMac-mini.local`
- **GPU**: 0（红线 ≤1）

## 可复现命令（control-host）

```bash
# 经 Mac 同步本分支树后：
source /etc/profile.d/ssh-init.sh
set -a; source ~/newapi-harness.env; set +a
export PYTHONPATH=$PWD/src
export PATH=/tmp/rsi-harness-bin:/usr/local/bin:$PATH
export RSI_HARNESS=codex RSI_COMPUTE=rjob RSI_SMOKE_GPU=0 MULTI_IN_TURN=3
export RSI_CODEX_SANDBOX=workspace-write RSI_CODEX_NETWORK_ACCESS=1
export RSI_CODEX_COMPUTE_HINT=0 RSI_CODEX_RESUME=0
export RSI_TURN_TIMEOUT_S=1800
bash scripts/e2e-nonstub-rjob-full-loop-remote.sh
```

Mac 一键：`scripts/e2e-nonstub-rjob-full-loop.sh`（`RSI_RJOB_REMOTE=control-host`）。

## gate 时间线（持 lease 证据；Asia/Shanghai）

| 顺序 | op | 本地时间 (CST) | UTC |
|------|-----|----------------|-----|
| 1 | lease.request | 2026-09-24 01:45:06 +0800 | 17:45:06Z |
| 2 | lease.wait | 2026-09-24 01:45:56 +0800 | 17:45:56Z |
| 3 | lease.connect | 2026-09-24 01:46:04 +0800 | 17:46:04Z |
| 4 | eval.task_view | 2026-09-24 01:46:10 +0800 | 17:46:10Z |
| 5 | eval.submit_attempt #1 | 2026-09-24 01:46:13 +0800 | 17:46:13Z |
| 6 | eval.submit_attempt #2 | 2026-09-24 01:46:25 +0800 | 17:46:25Z |
| 7 | eval.submit_attempt #3 | 2026-09-24 01:46:39 +0800 | 17:46:39Z |
| 8 | **lease.release** | 2026-09-24 01:46:51 +0800 | 17:46:51Z |

`hold_lease_eval`: 末次 submit `17:46:39Z` **严格早于** release `17:46:51Z`；`submits_before_release=3`；`submits_after_release=0`。

## 轨迹如何证明「持 lease × 投影驱动 × stop≠delete」

| 证据 | 含义 |
|------|------|
| gate 时间线上表 | **全部 3×submit 在 release 之前**（相对 082cd93 的「先 release 再评测」） |
| `last_connect.json` | `initiated_from=model-via-rsiplat-cli`；`HOSTNAME=rjob-1fb172ceef30ea27-…`；`NO_GPFS=True`；lease=`lease-42de8cd372f9` |
| adapter `[rjob stop] rc=0` | release 走 **stop≠delete**；job=`rsi-20260924-014503-055549-4626528` |
| `delete_job_on_destroy=false` | 适配器默认；summary 显式记录 |
| `round_*_last_result.json` 非空 | 含 `aggregate`/`datasets`/`attempt_id` 等；`projection_keys` 每轮非空 |
| `agent_cycles.jsonl` k=1..3 | 三份不同 answers（`p1:0` → `p1:4,h1:1` → `p1:4,h1:4`） |
| attempt_id | `att-769aa7fd4b` → `att-04bcbb6df0` → `att-2d7af48eea` |
| `heval_isolation.gold_hits=[]` | 投影无 gold |
| `forbidden_guards` | 无 InnerLoop/KeepGoal/TemplatePlan/stub-eval-smoke/KernelCycle |

## 本分支相对 082cd93 的脚本改动（产品默认未改）

1. `TURN_PROMPT_MULTI_RJOB`：去掉「PART B after release」；锁定 **持 lease 做 ≥N submit → 最后 release**。
2. gate 验收：`_submit_before_release` — 末次 `eval.submit_attempt` ts **严格早于** 对应 `lease.release`。
3. harvest：`_materialize_round_projections` 从 live broker / monitor 回填非空 `round_*_last_result.json` 与 `projection_keys`（不落 HEVAL gold）。
4. 文档诚实写 `workplace_mode=host_workspace_inprocess_no_work_container` + 持 lease 时间线证据。

## 未证边界

- **worker 内**评测（本刀评测仍在 Host 控制面 workspace，但 **lease 仍持有**）
- opencode 同路径实跑（本刀用 codex）
- GPU=1 与 ≥3 eval 同会话（本刀 gpu=0）
- worker 内 opening brief 注入
- live Harbor / 付费评分

## 证据索引

| 路径 | 含义 |
|------|------|
| `artifacts/e2e-nonstub-rjob-full-loop-run/summary.json` | PASS 摘要（含 `hold_lease_ok`） |
| `artifacts/e2e-nonstub-rjob-full-loop-run/gate_audit.jsonl` | 持 lease 时间线 |
| `artifacts/e2e-nonstub-rjob-full-loop-run/round_*_last_result.json` | 非空投影 |
| `artifacts/e2e-nonstub-rjob-full-loop-run/agent_cycles.jsonl` | 可辨 answers |
| `artifacts/e2e-nonstub-rjob-full-loop-pass.tgz` | 精简回拉包 |
| `artifacts/e2e-nonstub-rjob-run.log` | Mac→control-host 远端日志 |

## 说明

- 本轮 **未 push**；分支 `pr/nonstub-rjob-full-loop`。
- 评分仍低（hillclimb 未满分），但持 lease 闭环、投影非空、stop≠delete、决策归属已证。
