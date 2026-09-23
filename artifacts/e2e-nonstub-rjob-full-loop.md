# e2e nonstub × 真 rjob full-loop — branch `pr/nonstub-rjob-full-loop`

- **时间**: 2026-09-24 01:32:00 +0800 CST (Asia/Shanghai)
- **状态**: **PASS（codex × RjobRlaunchBackend × gpu=0 × 同会话 ≥3 eval.submit_attempt）**
- **base tip / origin/main**: `566dd2993cdcddb2ba71c82d0bacaa7893d10359`
- **branch tip**：见本提交后 `git log -1`（**未 push**）
- **配置包**: `examples/task_packages/demo_control`（package_id=`explicit-control`，score_backend=harbor fixture）
- **harness**: `codex`（非 stub；opencode 优先但 control-host 本刀沿用上一刀可用引擎）
- **compute backend**: `RjobRlaunchBackend`（`delete_job_on_destroy=False` → `rjob stop`）
- **executor**: `HarnessExecutor`（**非** InnerLoop / KeepGoal / TemplatePlan / KernelCycleImprover / ConnectCli / stub ENV）
- **路径模型**: 单次 `run_turn` 内 PART A 真 rjob lease→wait→connect→release + PART B agent 自主 ≥3 轮 `eval.submit_attempt`（`--multi-in-turn 3 --compute rjob`）
- **session**: `full-loop-b983ec57`
- **控制面**: control-host 宿主机（`source /etc/profile.d/ssh-init.sh` + `~/newapi-harness.env`）；跳板 Mac `youngdeMac-mini.local`
- **GPU**: 0（红线 ≤1；本刀未烧卡）

## 可复现命令（control-host）

```bash
# 经 Mac 同步本分支树后（或直接在 control-host 检出）：
source /etc/profile.d/ssh-init.sh
set -a; source ~/newapi-harness.env; set +a
export PYTHONPATH=$PWD/src
export PATH=/tmp/rsi-harness-bin:/usr/local/bin:$PATH
export RSI_HARNESS=codex RSI_COMPUTE=rjob RSI_SMOKE_GPU=0 MULTI_IN_TURN=3
export RSI_CODEX_SANDBOX=workspace-write RSI_CODEX_NETWORK_ACCESS=1
export RSI_CODEX_COMPUTE_HINT=0 RSI_CODEX_RESUME=0
export RSI_TURN_TIMEOUT_S=1800
export RSI_CODEX_MODEL=${OPENAI_MODEL:-gemini-3.8-flash}
export RSI_CODEX_BASE_URL=$OPENAI_BASE_URL RSI_CODEX_PROVIDER=newapi
# 短 run_dir（AF_UNIX + Codex CODEX_HOME 不在 /tmp）
bash scripts/e2e-nonstub-rjob-full-loop-remote.sh
# 或：
python3 scripts/e2e_nonstub_full_loop.py \
  --out artifacts/e2e-nonstub-rjob-full-loop-run \
  --harness codex --steps 1 --multi-in-turn 3 \
  --compute rjob --gpu 0 --turn-timeout 1800 \
  --run-dir $HOME/rsi-flnr-$$
```

Mac 一键同步：`scripts/e2e-nonstub-rjob-full-loop.sh`（`RSI_RJOB_REMOTE=control-host`）。

## 轨迹如何证明「agent 据投影自改 + 真 rjob」

| 证据 | 含义 |
|------|------|
| `gate_audit.jsonl` lease.request/wait/connect/release | 模型经 rsiplat CLI→AgentGate 真 lease（`lease-8818d009ccf6`） |
| `last_connect.json` | `initiated_from=model-via-rsiplat-cli`；`HOSTNAME=rjob-d5cb835cc0faa141-…`；`NO_GPFS=True` |
| adapter log `[rjob stop] rc=0` | release 走 **stop≠delete**；job=`rsi-20260924-012930-5841e5-71051351` |
| `delete_job_on_destroy=false` | 适配器默认；summary 显式记录 |
| `gate_audit.jsonl` ×3 `eval.submit_attempt` + ×3 `eval.last_result` | 同会话真实提交（非 Host 代跑） |
| `agent_cycles.jsonl` k=1..3 三份不同 answers | 决策归属在 agent；轮间可辨差异 |
| attempt_id 三枚 | `att-ed1527c3e0` → `att-21b502dd21` → `att-bb41e0e0ba` |
| R1→R2：`p1:0→4` + 加 `h1:1` | 读投影后改正 |
| R2→R3：`h1:1→2` | 据投影继续试探 |
| `opening_brief_round1=true` + marker | Host 侧 opening brief 已注入（本路径 harness 在控制面 workspace） |
| `heval_isolation.gold_hits=[]` | 投影/HEVAL 无 gold |
| `forbidden_guards` | 无 InnerLoop/KeepGoal/TemplatePlan/stub-eval-smoke/KernelCycle |

## 与 stub / LocalProcess 边界

- stub × `RSI_STUB_EVAL_SMOKE`：**不算**本刀；见 `artifacts/e2e-full-loop-213050b.md`。
- 上一刀非 stub × **LocalProcess** × ≥3 eval：`artifacts/e2e-nonstub-full-loop.md`（明确写「真 rjob×≥3 另列」）。
- 真 rjob × lease-only（无 ≥3 eval）：`e2e_real_rjob_harness_smoke.py` / `artifacts/e2e-full-loop-213050b.md` 推进段。
- **本刀**：把两者焊成一次产品故事 — 同会话 HarnessExecutor × 真 rjob × ≥3 eval。

## 产品小补丁（本分支）

1. `scripts/e2e_nonstub_full_loop.py`：`--compute local|rjob`、`--gpu`、`--run-dir`；rjob 路径不 `bootstrap_workplace`（避免第二只 work-container rjob）；同 turn PART A lease + PART B ≥N eval。
2. `scripts/e2e-nonstub-rjob-full-loop.sh` + `e2e-nonstub-rjob-full-loop-remote.sh`：Mac→control-host 同步/执行包装。
3. **未改**产品默认后端 / KeepGoal / InnerLoop / `delete_job_on_destroy` 默认。

## 未证边界

- opencode 同路径实跑（本刀用 codex）
- GPU=1 与 ≥3 eval 同会话（本刀 gpu=0）
- **worker 内** opening brief 注入（本刀 harness 在 Host 控制面 workspace；Host 侧已注入已证）
- `round_*_last_result.json` 回填为空 `{}`（synth 时 workspace 投影文件未落盘到 out；**以 gate_audit ×3 last_result + agent_cycles 聚合为准**）
- live Harbor / 付费评分

## 证据索引

| 路径 | 含义 |
|------|------|
| `artifacts/e2e-nonstub-rjob-full-loop-run/summary.json` | PASS 摘要 |
| `artifacts/e2e-nonstub-rjob-full-loop-run/agent_cycles.jsonl` | agent 自记 ≥3 轮 |
| `artifacts/e2e-nonstub-rjob-full-loop-run/gate_audit.jsonl` | Host gate 审计 |
| `artifacts/e2e-nonstub-rjob-full-loop-run/last_connect.json` | 真 worker 指纹 |
| `artifacts/e2e-nonstub-rjob-full-loop-pass.tgz` | 精简回拉包 |
| `artifacts/e2e-nonstub-rjob-run.log` | control-host 远端日志 |
| 对照 LocalProcess≥3 | `artifacts/e2e-nonstub-full-loop.md` |

## 说明

- 本轮 **未 push**；分支 `pr/nonstub-rjob-full-loop`。
- 评分仍低（hillclimb 未满分），但闭环、真 rjob stop、决策归属已证。
