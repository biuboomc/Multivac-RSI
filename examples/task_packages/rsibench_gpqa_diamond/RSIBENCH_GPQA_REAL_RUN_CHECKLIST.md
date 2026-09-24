# RSIBench GPQA Diamond 真跑 checklist

> 本清单只描述真实训练/评测通路的启动门槛。`smoke_rsibench_gpqa_diamond_full.py`、full-agent 通路、improve-loop 和 tip `bf4756e` 都是通路证据，**不是包1关单**。

## 本机实测状态（2026-09-24，UTC+8）

- 数据目录：`/workspace/RSIBench-Data`（存在）
- `TINKER_API_KEY`：**UNSET**
- `E2B_API_KEY`：**UNSET**
- Python 包 `tinker`：**MISSING**
- Python 包 `e2b`：**MISSING**
- Python 包 `harbor`：**MISSING**
- 本地 GPU：**无**
- 环境检查：已执行，失败；除上述缺项外还报告 `tinker_cookbook` 缺失，以及 `backend.e2b_eval` 因 `harbor` 缺失无法导入。

## 最小真跑步骤

1. 配置 `TINKER_API_KEY`、`E2B_API_KEY`（或写入 `/workspace/RSIBench-Data/.env`）。
2. 安装并激活上游要求的运行环境及 `tinker` / `e2b` / `harbor` Python 包。
3. 执行环境检查：

   ```bash
   cd /workspace/RSIBench-Data && bash tools/check_environment.sh
   ```

4. 先做一条付费 smoke（命令摘自上游 README，勿改命令语义）：

   ```bash
   cd /workspace/RSIBench-Data
   set -a; source .env; set +a
   python3 -m backend.e2b_eval \
     --model-path Qwen/Qwen3.5-35B-A3B-Base \
     --run-dir artifacts/runs/smoke-base-qwen35 \
     --base-model Qwen/Qwen3.5-35B-A3B-Base \
     --n-tasks 1 --n-concurrent 1
   ```

5. 包1真正关单：合成 train → Tinker 训练官方 `Qwen/Qwen3.5-35B-A3B-Base` → 保存训后 checkpoint → Harbor/E2B 评测该 checkpoint，并比较 checkpoint 前后对象分数。对象是 checkpoint，不是主 agent 的 GPQA answers。

## 当前硬阻塞

- 两个 API key 均未配置，不能启动真实 Tinker/E2B 付费路径。
- `tinker`、`e2b`、`harbor`（以及环境检查报告的 `tinker_cookbook`）均未安装，环境检查不通过。
- 当前没有本地 GPU；本通路依赖 Tinker/E2B 云服务，不能以本地 GPU 缺失替代云端依赖。
- 在上述阻塞解除且 `check_environment.sh` 通过前，**不跑付费 smoke**；本次未运行付费 smoke。
