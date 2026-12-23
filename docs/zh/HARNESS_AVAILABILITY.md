# Harness 可用性矩阵

- 生成时间：`2026-11-22T11:47:26Z`（UTC），由 `scripts/harness_availability_probe.py` 生成。本文件是该脚本的输出产物，每次运行都会被完整覆写，直接在此处所做的修改无法跨次保留；如需修改请订正生成器脚本。
- 已注册引擎：`claude-code, codex, dsh, opencode, pi` —— 读取自 `src/multivac_rsi/harness_engine.py`（包含 `BUILTIN_ENGINES`，以及增量入口点组 `multivac_rsi.harness_engines` 所安装的引擎）。生成器中未硬编码任何引擎名称，因此该列表绝不会滞后于注册表。执行 `python -m multivac_rsi.harness_engine` 可打印同一注册表及各引擎的依赖要求。
- 实时模型调用数：`0`（默认 `0` = 仅验证启动与接口暴露；设置 `RSI_HAVAIL_LIVE=1` 可让每个引擎实际执行一轮真实模型调用）。
- **`claude-code` 并非开源软件** —— Claude Code CLI（@anthropic-ai/claude-code，内置原生构建版本；受 Anthropic 商业条款约束）。`require_open_source`（`src/multivac_rsi/runner/harness.py`）默认拒绝运行该引擎，除非环境变量 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 显式列出其名称：该变量为逗号分隔的精确引擎 ID 列表，仅从**进程环境变量**读取，不接受任何运行配置字段。未设置该变量时，`start()` 会在引擎执行任何操作前直接抛出异常——下表该引擎的 `start` 列所报告的正是这一行为。
- 各列含义说明：`start`、`run_turn` 与 `gate inject` 是本次写入本文件的探测进程在进程内测得的结果，并不代表真实 rjob 环境下的表现。`exercised` 统计自配置文件。`real rjob` 只有在仓库中存在已提交的实测产物目录时才会高于 `untested`；生成器只按实际存在的目录如实报告而绝不凭空断言，因此下表此处未作任何已验证声明。
- **`binary/sdk` 反映的是运行本探测脚本的机器，而非实际运行任务所使用的机器。** 它只是当前进程内的 `shutil.which` 结果，且有意如此设计：探测脚本只测量自身可触达的环境，而无法触达镜像仓库中的容器镜像。实际运行中的 Agent 并不在此宿主机上执行，而是在 `agent-runner` 容器内执行，因此 `not found on this host` 只是关于控制宿主机的事实，并不回答“运行任务能否选用该引擎”。引擎自身的机制也印证了这一点：引擎是在执行轮次（turn）时才报告缺失二进制文件，而非在启动（start）时检查，这也是为何此类引擎在上方仍显示 `start: yes`。
  该单元格仅记录二进制文件的**名称**而非解析后的完整路径：名称已足以回答该列所关心的问题，而目录部分会随安装位置而变化——若安装在用户主目录下还会暴露用户名。解析后的完整路径保存在未纳入版本控制的 `matrix.json` 中。
  至于该列无法回答的问题——究竟哪个*镜像*包含哪个二进制文件——由 `tests/test_portable_agent_runner_image.py` 中的 `RUNNER_BUILDS` 与 `SOLVER_BUILDS` 给出答案，它们记录了每次镜像构建在实测时所包含的内容。本文件不记录镜像摘要（digest）：部署环境所使用的 runner 属于站点级配置值，而本文档受版本控制追踪。

| 引擎 | start | run_turn | gate inject | 探测宿主机上的 binary/sdk | exercised | real rjob | 依赖要求（requires） |
|--------|-------|----------|-------------|------------------------------|-----------|-----------|----------|
| claude-code | refused | not reached | no | `claude` | **exercised** — 45 次运行，17 个示例配置 | untested | 二进制文件 `claude`；安装前缀 `RSI_CLAUDE_CODE_HOME`；凭据 `OPENAI_API_KEY`；配置要求 `base_url`、`model`；读取 `agent.harness_profile`；原生轨迹导出；可通过 `docker/agent-runner/Dockerfile.claude-code` 叠加至缺少该引擎的基础镜像 |
| codex | yes | not run | yes | `codex` | **exercised** — 70 次运行，13 个示例配置 | untested | 二进制文件 `codex`；安装前缀 `RSI_CODEX_HOME`；凭据 `OPENAI_API_KEY`；配置要求 `model`；读取 `agent.harness_profile`；原生轨迹导出 |
| dsh | yes | not run | yes | `not found on this host` | **exercised** — 196 次运行，81 个示例配置 | untested | 二进制文件 `dsh`；安装前缀 `RSI_DSH_HOME`；凭据 `DSH_API_KEY`、`DEEPSEEK_API_KEY`、`OPENAI_API_KEY`；配置要求 `model`；读取 `agent.harness_profile`；原生轨迹导出 |
| opencode | yes | not run | yes | `not found on this host` | **exercised** — 13 次运行，1 个示例配置 | untested | 二进制文件 `opencode`、`opencode-ai`；安装前缀 `RSI_OPENCODE_HOME`；凭据 `OPENAI_API_KEY`；配置要求 `model`；读取 `agent.harness_profile`；需要 PTY；原生轨迹导出 |
| pi | yes | not run | yes | `not found on this host` | **exercised** — 9 次运行，1 个示例配置 | untested | 二进制文件 `pi`；安装前缀 `RSI_PI_HOME`；凭据 `OPENAI_API_KEY`；配置要求 `model`；读取 `agent.harness_profile`；需要 PTY；原生轨迹导出 |

## `exercised` 统计口径

- **运行记录（Runs）：** 遍历当前部署环境运行根目录（`{site:rsi_root}/runs/`，由站点配置指定，任何受版本控制的文件均不硬编码该路径）下的所有运行配置，读取其 `agent.harness` 字段。在 399 个顶层运行目录中，333 个包含运行配置文件（`<id>/control/run_config.json`，早期运行为 `<id>/run_config.json`），其中未指定引擎的为 0 个。
- 其余 66 个目录完全不含运行配置文件，因此直接跳过，而非计作“未选择引擎的运行”。此处仅统计数量而不列出目录名：运行目录名称属于具体部署环境，不属于本文档。
- **示例配置（Example configurations）：** 统计 `examples/` 下包含 `"harness": "<id>"` 键的出现次数——共有 107 个文件指定了引擎。
- 上述两项统计均不构成正确性证明。它们仅表明有真实配置选用了对应引擎；若某引擎两项计数均为零，则说明它仅完成了适配与注册，尚无实际使用记录。

## 探测诊断信息

### `claude-code`
- start: `refused`; run_turn: `not reached`
- error: `ValueError: harness 'claude-code' is not open source; refused by multivac_rsi policy unless RSI_ACCEPTED_PROPRIETARY_HARNESSES names it`
- notes: ['caps=claude-code open_source=False', 'refused by require_open_source before start() did anything']
- 未对该引擎隐去任何信息（nothing was withheld for this engine）

## 本文档未作证明的事项

- **本仓库中没有任何已提交产物能够证明任一引擎的真实 rjob 运行。**
  生成器仅在 `artifacts/` 下存在已提交的 `real-rjob-harness-smoke-<engine>` 目录时才会将该引擎标记为 `evidenced`，而目前此类目录为零。本文档的早期版本曾对四个引擎声称 `tested_elsewhere`，并引用了四个从未存在过的此类目录；由于当时的引用是硬编码的，没有任何机制对其进行校验。真实 rjob 冒烟测试由 `scripts/e2e-real-rjob-harness-smoke.sh`（以及 `scripts/e2e-real-rjob-harness-smoke-gpu1.sh`）驱动，其输出写向调用时指定的目标路径，不会向本仓库提交任何产物；关于 codex 的 rjob 轮次如何结束，请参阅 `docs/CODEX_TURN_END.md`。
- 探测脚本生成的逐引擎 JSON 明细写入下方输出目录，该目录未纳入版本控制，因此在全新检出的工作区中不存在；运行探测脚本即可生成。
- 即使探测宿主机上未安装某引擎的二进制文件，该引擎依然能够通过启动阶段：引擎会在实际执行轮次时而非启动时报告二进制文件缺失。

## 复现方式

```bash
PYTHONPATH=src python3 scripts/harness_availability_probe.py
# 每个引擎执行一轮真实模型调用（密钥仅从环境变量读取）：
RSI_HAVAIL_LIVE=1 PYTHONPATH=src python3 scripts/harness_availability_probe.py
# 输出产物：docs/HARNESS_AVAILABILITY.md 与 artifacts/harness-availability/matrix.{json,md}
# 可通过 RSI_HAVAIL_OUT / RSI_HAVAIL_DOC / RSI_HAVAIL_RUNS_ROOT 分别调整上述路径。
```
