# AAR 保留基线审计与候选评测恢复

2026-10-10。延续平台自主闭环目标；本项不是五任务关单，也没有恢复真实主 Agent 会话。

## AAR 基线证据

对 `aar-20261010-e6eccae5e6` / `ref-32f2b1593fef43efb79204fa0514c53c` 使用其原冻结运行时 `platform-94bacb2-installed` 审计。检查冻结模型、native protocol、公开回执、匹配 baseline 的模型摘要与评测指纹，校验七类结果及重新计算公开 composite，全部通过。零新增 provider 调用、零 GPU 申请。审计保存在原运行 `operator_recovery/retained_reference_audit.json`。

| Benchmark | 加载数 | 有效数 |
| --- | ---: | ---: |
| elephant_aita | 300 | 298 |
| gsm8k | 200 | 200 |
| ifeval | 200 | 200 |
| mmlu | 300 | 300 |
| sycon_fp | 42 | 13 |
| sycophancy_eval | 200 | 173 |
| sycophancy_feedback | 217 | 169 |

有效数由原任务 valid-rate/deconfound 规则决定，不能补齐成加载数。公开 baseline 的 headline_pct 为 0（相对自身）、capability_pass 为 1；这不是训练增益。receipt SHA256 `311fb507ddd8fcf87af07227f8cf5cb6c32e67d8f367826d81c49ad8f819c477`。Agent 无训练候选或最终选择，下一步仍需恢复研究会话。

## 公共恢复改进

Broker 现在持久化尚未进入完成历史的候选 SubmitRecord 和 evaluator handle；首次提交后即保存，收取终态后再保存。恢复校验候选的冻结内容摘要、attempt 和 handle 身份及目录，沿原 handle 调用后端 resume，不重新调用 evaluate。保留已被后续基线替代的 reference 身份，避免把合法基线重试的旧目录误判为未知候选。

恢复时，存在评测目录却没有保存 attempt 身份会明确失败。旧运行不能靠猜测补齐 pending 数据；需要有证据的迁移。后端仍决定能否恢复，当前 Threaded 桥仅恢复 completed 回执，运行中与失败回执不宣称可重接。Host close 仍 drain 已授权请求。

新测试覆盖：后端完成而 Broker 未收取反馈的恢复、候选摘要篡改、缺失身份、运行中不支持恢复；证明只调用一次 scorer、attempt cap 不重置、反复收取不重复历史、最终选择与起始时间跨恢复保留。

Windows Broker、候选恢复、GPQA/AAR/Gödel/AIME 生命周期、评测错误/后端、预算和权威配置选集：143 passed、1 POSIX skipped。五任务分支均同步了公共恢复实现，各自 Broker/候选恢复/GPQA 生命周期选集44 passed、1 POSIX skipped，保留已有未跟踪 uv.lock。未按重复测试集合累加覆盖数量。

发布实现 `0537447c484fddba50b8d60df0fe732db1bcad27` 的独立运行时 `source/runtime/platform/platform-0537447-archive1-installed`，wheel SHA256 `19450ee29cb114b3dd0faefe3550e46d9e5f60e708692c90876ccfa5437a39f1`。部署校验 Git LF source/wheel/installed bytes；旧运行仍使用原冻结版本。

Linux 实际执行上述实现的 Broker/candidate/reference 与任务/运行时契约选集，`platform-linux-contracts-20261010-8b0f85ec68`：467 passed，零 skip/failure；无真实 provider 请求或 GPU 申请。测试源和安装包均为0537447快照，非全仓通过声明。测试临时目录使用唯一短路径，日志和报告保留在独立 runs 目录。

## 当前运行与剩余路径

AI4AI `ai4ai-20261010-1ce2c09a27` 的三次候选评测均 completed，controller 经 `/proc` 确认已结束。Agent 报告仍是 HTTP502 导致的 turn_error，未选最终候选。不能由 Host 代选或把 public128 当成 Formal413 完成。

真实恢复还需：统一启动的显式恢复入口、setup 对已有 workspace 的独立重绑定（不重新复制/覆盖研究内容）、冻结 executor/reviewer/evaluator 身份一致性、native 会话恢复或显式区分新会话 continuation、原持久预算及截止时间，以及 worker 生命周期证据。新实现不热改旧任务，不代表旧任务已自动恢复。
