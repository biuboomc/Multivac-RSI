# 工作区恢复与 DSH 原生会话接口边界

2026-10-10，延续五任务统一平台目标。本次实现没有启动真实 Agent 续跑。

## 已实现

`Host.from_task_package(..., resume=True)` 在校验原权威配置、加载累计账本后，要求保留的 run_intent/inventory/opening_brief 存在；只比较 immutable run_intent，不重新生成 inventory、opening brief 或研究代码。缺失 context 明确拒绝，不伪装成已恢复。测试证明17 tokens 的既有扣账、绝对截止时间与研究文本跨重建保持一致。

AAR setup 提供独立 `restore_agent` 和 `restore_worker` hooks。恢复使用现有 stage 与经 Compute 公共映射解析的工作区，验证 Agent 路径映射和 self/methods 目录后重绑定 reviewed action 与 evaluation Broker；不发布初始 workspace、不复制初始研究材料、不创建另一个 baseline。调用者必须提供后端恢复的 workspace lease。hook 本身不分配 worker、不启动 Agent、不证明旧进程还活着；executor/reviewer 身份校验继续由 reviewed action 执行。

Windows 相关 Host/authority/run-config/action/AAR/Broker/reference/budget/DSH 生命周期选集156 passed、1 POSIX skipped，非全仓测试。研究工作区字节不变、缺失上下文拒绝、映射不一致拒绝以及重新绑定不评分均有针对性检查。

实现提交 `6f248e3062d32b7e25ca2268df70d87e5d57c987` 已发布为 `source/runtime/platform/platform-6f248e3-archive1-installed`，wheel SHA256 `9b769e916fb2330a9ebef4aa81179f3b7d7d86c71bc4de7ac820bce450cf7ac5`。对应 Linux 选集 `platform-linux-contracts-20261010-e61f1e3b92`：471 passed、零 skip/failure，零 provider 调用/GPU 申请；覆盖 workspace restore 与 AAR restore hook 以及相邻契约，非全仓声明。

公共 Host/setup 验证同步到五任务分支；AAR hook 仅保留在包含该任务的分支。AIME/Gödel/GPQA 分支原本不包含 AAR setup，解决 modify/delete 冲突时保留该分支范围。随后将公共恢复测试改为自建中立任务包（`c97067a`），不依赖 AAR fixture；五分支各 Host/context/authority 选集24 passed。部署的6f248e3与后续修改生产源码相同，后者仅更换测试fixture。

## SDK 调研证据

重新下载公开 `deepseek-harness-sdk==0.1.5rc1` wheel 只阅读源码：`DeepSeekHarness.run` 使用 start_session → Session.run → client.session_prompt。原保存的镜像嵌入源码 `dsh-shell-embedded-source.txt` 的 createSession 路径调用 `ctx.agents.create`，没有调用持久会话恢复接口。因此当前平台 facade 的 resume→run_turn 只表示 live harness 内续接，不能证明 worker 重启后恢复了旧历史。

公开 DeepSeek Harness source `d743267388641bc76f17c45ce8b4c231aed1d32c` 显示独立 `ctx.agents.resume({resumeSessionId, ...})` 原生生命周期，以及 ACP session/resume。最新 source 仅用于方案调查，不代表镜像已经升级，也不作为已安装 SDK 的能力证据。未修改第三方库/镜像、未调用 provider。

## 后续实施入口

先落实受支持的原生 persisted-session 载入：验证保存 session、工作目录、配置和工具绑定，确认旧 turn 不在执行，然后恢复其完整历史；不以复用字符串 ID 或把审计 archive 当运行 checkpoint 代替。统一 run-config 恢复入口还必须与 setup hooks、累计预算、独立 continuation 日志、Compute workspace 恢复配合，不能调用现有 fresh staging 路径。

AAR 已完成的七项 baseline 审计记录保留，AI4AI 三项候选已 completed；两者仍未恢复 Agent 决策和最终选择。Gödel 第六题按用户要求搁置，不重发。
