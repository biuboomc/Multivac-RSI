# Codex turn 收尾 × NewAPI/Gemini model-turn 400

## 现象（GPU=1 冒烟）

- Gate：`lease.request → wait → connect → release` 成功；`summary.ok=true`
- Codex CLI 进程非 0：`exec_status=error`，stderr 含  
  `Requests ending with a model turn are not supported`（upstream 400）
- `cycle.ok=false`（跟 exec），与 lease 成功解耦

## 根因

1. 逐步 CLI 冒烟上下文偏大（GPU=1 探针 + 多步 tool 输出；曾见 ~109k tokens）。
2. Codex（≥0.145）默认 **`remote_compaction_v2=true`**；任务结束后仍可能再发一条 Responses 请求做 compact。
3. NewAPI 把该请求转成 Gemini `contents` 时，历史以 **model turn** 收尾 → Gemini 400。
4. 这不是 lease/release 失败，而是 **Codex 会话收尾 / compaction 与 Gemini 不兼容**。

参考：CLIProxyAPI#5358、crewAI#6984 同类「ending with a model turn」。

## 修复（平台侧）

`CodexHarness`（`src/multivac_rsi/runner/engines.py`）：

1. **预防**：NewAPI `config.toml` 写 `[features] remote_compaction_v2 = false`，并设  
   `model_auto_compact_token_limit = 100000000`；argv 再加  
   `--disable remote_compaction_v2` 与 `-c model_auto_compact_token_limit=100000000`。
2. **诚实降级**：若仍出现该 400，且 turn 输出已有 **DONE + release 证据** →  
   `status=ok` + `meta.codex_turn_end_residual=model_turn_400_after_done`（error 字段写 residual 说明）。  
   **无 DONE 证据则仍标 error**（禁止假装成功）。
3. Prompt/AGENTS.md：强调 release 后以 DONE 为最终消息、不再调工具。

## 与 lease 成功解耦

| 信号 | 含义 |
|------|------|
| `summary.ok` | 仅看 gate audit + credible `last_connect` + probe（HOSTNAME/NO_GPFS[/GPU]） |
| `exec_status` | Codex CLI 退出 / 诚实 residual 降级后的 turn status |
| `codex_turn_end_residual` | 冒烟证据字段；非空表示曾见 model-turn 收尾问题 |

**禁止**仅因 `lease.release` 成功就把未完成的 Codex turn 标成完美 ok。

## 回归

```bash
# Mac → control-host（零挂载、project_gpu、ROLL_0722、测完 destroy）
RSI_SMOKE_GPU=0 bash scripts/e2e-real-rjob-harness-smoke.sh artifacts/real-rjob-harness-smoke-codex-turnend
# 或 GPU=1：
bash scripts/e2e-real-rjob-harness-smoke-gpu1.sh artifacts/real-rjob-harness-smoke-gpu1-turnend
```

期望：尽量 `exec_status=ok`；若 residual 仍触发，summary 须带 `codex_turn_end_residual`，且 `summary.ok` 仍只跟 probe/gate。

## Verified regression (2026-09-18 CST)

| Run | Artifact | ok | exec_status | residual | lease |
|-----|----------|----|-------------|----------|-------|
| gpu=0 | `artifacts/real-rjob-harness-smoke-codex-turnend/` | true | **ok** | null | lease-b2c4c4383913 |
| gpu=1 | `artifacts/real-rjob-harness-smoke-gpu1-turnend/` | true | **ok** | null | lease-344ba4b790f7 |

Pre-fix gpu=1 (`artifacts/real-rjob-harness-smoke-gpu1/`): ok=true but exec_status=error + model-turn 400.
