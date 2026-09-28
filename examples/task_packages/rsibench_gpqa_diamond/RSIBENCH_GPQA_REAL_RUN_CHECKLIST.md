# RSIBench GPQA Diamond 真跑 checklist

> **Dean 硬纠偏（2026-09-24）：脚本 ≠ 关单；Host answers ≠ 关单。**
> `scripts/rsibench_gpqa_minicpm_close_loop.py` 与 `artifacts/rsibench-gpqa-minicpm-close-loop/**`
> （含 0.5→0.43 等）= **pathway-only**，**不算包1关单**。
> **作废 Session：** `t2-fe-rjob-f6f8011b`（Host answers）— checklist **FAIL** if cited as closing.


> **§1.D 可见性白名单：** agent 仅见尝试级聚合分 / invalid / timeout / token·cost / 非敏感轨迹结构 / Harbor 错误类型 + 基线只读诊断；不见 GPQA 题干/选项/金标/task/verifier/oracle/eval trajectories（`/workspace/rsi-four-pack-source-task-deepdive.md` §1.D）。 `self_modify_agent=false`；`harness_model=platform-owned`；target=MiniCPM；关单 = 合成数据→**AgentGate 自申领 GPU≤1** 训 MiniCPM → **`eval --kind weights`**（Tinker/Qwen 非必要条件；**禁外环代 submit**）。**未宣称包1已关。**
**运行前钉死：** harness **住在** `agent_cpu` / `root_v2`；pack1 agent CPU Session 使用 `extra.agent_runner_image` / `src/rsiplat/agent_cpu.py::AGENT_RUNNER_IMAGE` = `registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/rsiplat-agent-runner@sha256:a398b660725806ccd42a6d3b9c7cf9d2967d1d5f8b7f02654b1b8c9026ae8677`；不要把 train/deploy 的显式镜像 默认改成该值。Host/control-plane 设置 `RSIPLAT_RJOB_SSH_IDENTITY` 或提供 `~/.ssh/id_ed25519`；密钥永不进入 agent workspace（见 `docs/TEST_SAFETY.md`）。拉起：`PYTHONPATH=src python scripts/rsibench_gpqa_agent_cpu_launch.py --check`（不实跑）；实跑前 Host 须自备 model+key（`RSI_CODEX_MODEL`/`OPENAI_MODEL` + `RSI_LLM_API_KEY`/`OPENAI_API_KEY`），launch 经 `env=` 注入 worker（`--dry-run-launch` 仅见 model_id / api_key_set / proxy_http_host，无密钥）；worker 默认 mihomo `100.96.226.167:17890`/`:17891`，pack1 **forbid** `RSI_DISABLE_PROXY=1`。 Launch `--timeout` = lease wall；Codex turn wall = `RSI_TURN_TIMEOUT_S`（pack1 默认 `0` = no turn kill）。 Pack1 默认 `RSI_CODEX_COMPUTE_HINT=0`，避免 env-lease FIRST probe 覆盖 opening_brief/skill `role=train`。 **镜像 tip：** Host `4ce37be`（TURN_TIMEOUT nail 0 + COMPUTE_HINT nail 0）之后，**必须**重建并推送 `registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/rsiplat-agent-runner:root_v2`（或新 tag 并更新 `AGENT_RUNNER_IMAGE` / `extra.agent_runner_image`），使容器内 wheel 含 `RSI_TURN_TIMEOUT_S<=0`→`None` 与 `RSI_CODEX_COMPUTE_HINT=0` 跳过 env 四步；步骤见 `docs/AGENT_RUNNER_IMAGE.md`（`pip wheel . -w docker/agent-runner/wheels` → docker build/push）。 **ENV_NAIL 验活：** 跑后从 worker workdir 取 `.rsi/worker_live_env.json`（须见 `RSI_TURN_TIMEOUT_S=0`、`RSI_CODEX_COMPUTE_HINT=0`、`resolved_turn_timeout_s: null`；禁密钥）。Host tip 须经 `set_extra_policy_env` 把 TIMEOUT/HINT 与 GATE 同级注入；nail=0 但 glue 仍返回正数 → runner fail-closed（stale wheel）。

## 包1关单验收（验证 SoT）

**PASS 必须同时满足：**

1. **worker-resident harness 主 agent 轨迹**（worker 内 `python -m rsiplat.runner.main` pid/logs / trajectory / 工具调用记录可复核；**不是** Host driver）
2. 路径形态：`observe` → 合成 train（禁蒸馏）→ **AgentGate** `lease request --role train --gpu 1` 训 **target MiniCPM**（非主 agent 自改；禁外环代 submit；**勿**报 `train_orchestration_tools_missing`）→ **`eval submit-attempt --kind weights`** → **`eval last-result`**
3. `gate_audit` 出现 **`role=train`** 且 GPU≤1
4. 金标 **Host-only**；真 `rsibench_gpqa_heval`；禁 fixture / `harbor_scores.json`
5. 评测规模：closing 认 **full seed23_random_100 ≈100**（n16/n2 最多冒烟）

**FAIL（不得关单）：**

- 仅有 `*_close_loop.py` / `serve_heval_summary.json` / close_loop `summary.json`，**无** harness 轨迹（`*_close_loop.py` **forbidden** as closing package SoT）
- 契约：`python -c "from rsiplat.closing_sot import assess_closing_sot; print(assess_closing_sot('artifacts/...'))"` → close_loop-only 必须 FAIL
- Session `t2-fe-rjob-f6f8011b` / Host answers / Host `HarnessExecutor.run_turn` 当作关单或 T2 主路径
- KeepGoal / agent own-loop / 主 agent 自改 scaffold 当作关单叙事
- opus / improve-loop 刷 `answers.json`（无 weights 评测路径）
- 把 pathway 分数（含 0.5→0.43）写成关单或涨分
- 有 `lease.*` 却写 `train_orchestration_tools_missing`

## pathway-only 通路（算力冒烟，非关单）

红线仍适用：`gpu≤1`、`stop≠delete`、Host→`self/`、零挂载整层 shared-storage、synth 禁蒸馏；**关单 GPU 仅 AgentGate 自申领**（pathway 脚本 `--submit-rjob` ≠ 关单）。

```bash
# PATHWAY ONLY — NOT package-1 closing
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile primary --steps 8 --n-train 16 --submit-rjob
```

## Profiles

1. `eval/profile_seed23_random_100.json` — ≈100（关单评测规模；仍须 harness）
2. `eval/profile_medium_n16.json` — SMOKE ONLY
3. `eval/profile_smoke_n2.json` — SMOKE ONLY

## 自改边界

- **允许关单叙事：** 主 agent（worker-resident）驱动对 **target=MiniCPM** 的训/合并权重 + `eval --kind weights`
- **禁止关单叙事：** 主 agent KeepGoal / own-loop 自改自身；脚本代跑无 harness 轨迹；**外环 / Host 代 submit rjob GPU 而不经 AgentGate**；Host answers / 作废 Session `t2-fe-rjob-f6f8011b`
