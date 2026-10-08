# 配置镜像中的可信 worker Python

触发：AI4AI v3 的第一次 Agent 提交 `att-2db0f4ef73` 在训练开始前失败，Compute 报 `cannot resolve trusted worker interpreter`；对应 replay worker 已 Stopped，Agent 仍存活。现有自动发现只执行 `bash -lc 'command -v python3'`，与镜像训练环境所用解释器未必一致。

目标：Compute 后端通过用户配置选择镜像内的可信 Python；不硬编码 ROLL、DPO 或 conda，不关闭服务账号/进程边界，不让 Agent 请求覆写控制配置。

实施顺序：

1. 用同一摘要镜像的 0 GPU 短诊断核对 login/nonlogin PATH 和解释器可用性，保留失败和资源释放证据。
2. 在共有 rjob 后端加入可选 `worker_python` 绝对 POSIX 路径。无配置保留自动发现；显式配置不能静默换解释器。
3. 检查候选路径，并使用隔离模式运行标准库探针取得实际解释器路径；候选和实际路径均须在研究可写目录外。无效配置在分配前拒绝，镜像内探针失败在执行前拒绝。
4. 添加配置、login PATH 缺失、缓存、symlink 指向可写目录、无效/失败探针的针对性测试；保留现有凭据及转移边界检查。
5. 将公共改动同步任务分支，只在新不可变快照中配置镜像 Python。旧运行不热改；若因真实基础设施故障停止，明确标记来源并尽量经 runner 正常收尾保留原生轨迹。
6. 在真实短诊断中验证配置后的受控执行和凭据检查，再继续新的 Gemini 任务入口。

验收：配置决定 backend 用于受控操作的解释器，路径不会从研究目录取值；真实镜像可完成凭据检查及一个受控标准库命令；SDK/研究运行与诊断证据分开。训练器和 Agent 的 Python 选择仍由各自环境/配置决定。

本轮状态：公共配置和实际路径/标准库验证已实现。Windows 50 passed/1 skipped，Linux 51 passed；同一 ROLL 摘要镜像的配置验证 worker 为 0 GPU，凭据检查与受控标准库命令成功，已 Stopped。v3 研究运行已因真实基础设施故障中止、保留失败及原生记录，两个任务 worker 已 Stopped。新任务快照和真实训练仍待继续；详见对应报告与 `docs/evidence/2026-10-09-roll-worker-python.json`。
