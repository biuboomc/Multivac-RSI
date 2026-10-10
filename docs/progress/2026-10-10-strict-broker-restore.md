# Broker 恢复状态校验与当前真实运行

2026-10-10。目标仍是五任务在公共平台上的 Agent 自主闭环；本项修复不等于恢复能力或五任务验收全部完成。

## 变更

显式 `resume=True` 要求已保存的 Broker 状态。缺失、截断、不支持的 schema、错误类型、重复 attempt、无效摘要、非有限或非正起始时间、未知最终选择、缺失反馈以及损坏 reference 描述均拒绝恢复，不再静默创建空历史。首次创建 Host 后从未绑定 Broker 的情况不能称作恢复已有评测会话，需走新绑定路径。

在接触后端前校验 reference 的候选摘要、attempt 关联、handle 关联与本次运行目录。后端仍自行声明能否重接；运行中的 Threaded 后端继续拒绝重接，不能因观察超时另起一次评测。合法状态保留原起始时间、完成记录及 Agent 最终选择。

本项未实现 native Agent 同会话恢复、训练 worker 重接、跨 Host 总预算或完整持久化 pending candidate 生命周期。损坏状态拒绝是这些工作的基础，不能替代它们。

## 验证

Windows：`uv run --extra dev python -m pytest tests/test_eval_broker_gate.py tests/test_gpqa_evaluation_lifecycle.py tests/test_godel_evaluation_lifecycle.py tests/test_aime_evaluation_lifecycle.py tests/test_aar_evaluation_lifecycle.py tests/test_evaluation_backend.py tests/test_budget_resume.py tests/test_run_authority.py -p no:cacheprovider`：125 passed、1 POSIX skipped。覆盖故障状态拒绝、合法恢复及相邻任务生命周期；非全仓测试。

已发布独立快照 `source/runtime/platform/platform-2b9ffc2-archive1-installed`，对应实现提交 `2b9ffc2062efd4a376738deb58e5776b20b8b5da`；wheel SHA256 `4995801a0aa2b66bf981b9f3cbcf2caabbf2a437189cebb6dbebf4e90822f5a9`。从 Git LF archive 构建并校验 wheel 与源码字节，未改变旧运行的冻结版本。

Linux 任务/运行时契约选集 `platform-linux-contracts-20261010-174bd21a5d`：396 passed，无 skip/failure。专项 Broker/Gate/reference/backend/authority 检查 `broker-restore-linux-20261010-a20728e5cd`：67 passed，无 skip/failure。两个集合有重叠，不累加成独立测试数，均没有真实 provider 请求或 GPU 申请，均非全仓测试。

专项第一次 `broker-restore-linux-20261010-b86de8b279` 因 pytest 临时目录过长触发 AF_UNIX path too long，失败记录保留。改用唯一短 `/tmp/rsi-br-*` 临时目录后全选集通过；没有清理用户存储。

## 实跑观察

读取两个主 Agent 的有界 SDK terminal reason，均为 `DeepSeek API error (HTTP 502)`。这是 SDK 错误标签，不能据此推断实际选择了 DeepSeek 模型，也不能将 502 说成 token 或余额不足。未输出 benchmark prompt/reply 或凭据。

- AI4AI `ai4ai-20261010-1ce2c09a27`：主 Agent turn_error，已完成 2 次；第三次 `att-6fd46e5f80` 仍 running，Host controller 经 `/proc` 核验存活。未重启、未改冻结运行时、未代 Agent 选择。
- AAR `aar-20261010-e6eccae5e6`：主 Agent turn_error，Host 已结束；reference `ref-32f2b1593fef43efb79204fa0514c53c` 后端 completed，721 judge 请求全部完成。尚须审计原生全套回执并恢复 Agent 研究循环；没有训练候选与最终选择。
- Gödel `godel-row6-reissue-20261010-2fac0d7058`：用户授权的一次第六题重发失败，HTTP 503 / model_not_found；原五题 prefix 保留。用户随后要求搁置第六题，不再重发或替换 target 模型。完整原协议为 GPQA166×5、DROP800×1，初始和 Agent 选中 solver 各一次，总3260次解题；未完成全量结果。

## 下一步

审计 AAR completed reference 原生回执和配置指纹，保留 baseline、方法、原预算与轨迹，再实现恢复 Agent 的路径。AI4AI 继续观察原训练/评测句柄。恢复必须证明没有重置次数、时间、预算或重复发起评分；Host 不负责研究方案与候选选择。
