# AI4AI v5 固定运行环境失败

`configured-ai4ai-20261009-045348` 继续使用 Gemini 3.8 Flash 驱动 Agent，目标为 MiniCPM5-2B。Agent 自行生成和提交了两次源码 patch：`att-7d8911d094`、`att-288e41a86a`，并自己查询异步结果；这不是完成了两轮研究。两个 replay 均在固定 setup 阶段失败，实际错误为 `/assets/models`、`/assets/data` 创建被文件权限边界拒绝。没有 CUDA 训练、proxy 分数、有效最终选择或 baseline/selected Formal。

Agent 还自行申请并释放了两个公共 TRAIN lease；这些 lease 使用与 Agent runner 不同的 ROLL 镜像，公共后端没有该镜像的显式 Python 配置，实际 entry/logs 失败。独立 formal_compute 的 `worker_python` 不覆盖公共实例。原始记录保留，不能把这些失败算作训练方法欠佳。

同一摘要镜像的 0 GPU 对照证实：普通受控进程 capabilities=0、NoNewPrivs=1，不能创建旧资产目录，也不能执行 `unshare -n`；可信启动器在降权前可以创建 namespace。该问题位于固定运行协议和环境适配，source patch 无法修复。

操作端在确认两个真实 setup 失败后，仅向本次唯一 Agent runner PID 293 发送 SIGINT；记录 `ai4ai_v5_operator_abort.json` 明确 `initiator=operator`、原因和失败句柄。原平台报告为 `task_finalization_failed`、`agent_stop=missing_session_report`、returncode255；不把基础设施干预冒充 Agent 自主停止。已有 v5 源码/wheel 和所有原始失败不热改。

874 条原生记录已在释放前留存，释放后完整性校验通过；本次只保留 `native/session.jsonl`，没有 canonical SDK event 文件。摘要 `a6fc36bb686ac1306baf908ff0504ade18d190f477553744bab56776635d2f84`。本次五个 task worker 及五个独立运行环境诊断 worker 均通过精确 scheduler 查询确认 Stopped。远端控制根保留 `ai4ai_v5_terminal_audit_receipt.json` 与 `ai4ai_v5_resources_and_environment_receipt.json`。

共有修复 `04e99ff` 增加按镜像选择可信 Python、显式角色网络能力和降权前断网 namespace。Windows 82 passed/1 skipped，Linux 83 passed；真实 ROLL 子进程外网路由不可达、capabilities=0、NoNewPrivs=1、凭据读取拒绝，Agent image 的 open 执行正常。首个 namespace 观察探针异常退出并保留；新探针通过可信父进程对照，记录了受控进程读取 container init namespace 元数据被拒绝（errno13）。这是 0 GPU 基础设施验证，不是训练验收。

任务修复 `0cc6c19` 将固定 setup/score-setup 失败映射为 infrastructure/false，保留私有错误证据；训练阶段不会一概改成基础设施，框架不自动重跑。Windows/Linux 各 70 项相关检查通过。v5 原状态仍是 unknown/false，不改写旧分类或旧结果。

下一步完成可信 grader 的保护目录装配和任务可写目录映射，冻结 Agent 看到的适配源码与实际 patch 起点；绑定程序、原始/适配源码和路径配置摘要。之后验证同镜像实际 setup、CUDA，再创建 v6 新不可变快照进行 Gemini 源码/proxy128 反馈闭环与 matched baseline/selected fresh Formal413。当前没有新的研究会话，任务和完整平台目标均未关单。
