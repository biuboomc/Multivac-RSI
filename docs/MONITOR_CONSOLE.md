# Monitor实时控制台

当前工作范围是Monitor；SCP-Lab算力协议重构由另一位开发者负责。控制台不依赖具体ComputeBackend，不调用rjob、训练或评测接口。

## 启动

在能够访问运行目录的机器安装当前平台，然后：

```bash
rsiplat-monitor --config examples/monitor_config.json --port 8765
# 或直接选择一个或多个运行目录的父目录
python -m rsiplat.monitoring.server --runs-root /path/to/runs --port 8765
```

仅绑定127.0.0.1，远端使用SSH隧道：

```bash
ssh -N -L 8765:127.0.0.1:8765 control-host
```

浏览器打开 `http://127.0.0.1:8765`。没有第三方前端/CDN依赖。查看完整记录的接口面向操作人员；不要直接对研究Agent或公网暴露。

## 已实现

- 汇总指定roots中的运行，按任务/运行名称查找，筛选在线或需关注；每3秒刷新，暂停只影响画面。
- 最近动作流与单运行摘要，关联attempt、角色、租约及原事件文件位置。
- 外部评测曲线与逐个回执详情：按evaluator指纹、split、phase、metric分组。零分保留；没有分数不伪造；缺轮次不连线；缺协议/split时仅画独立点。指标单位、方向通过配置选择。
- 改进阶梯图：选中一个运行时，对它所在的整个层级栈（单层运行就是它自己）画“当前最佳分 vs 提交时全栈累计Token”。每次刷新最佳的点标注Agent提交评测时自己写的`rationale`第一句，未刷新的候选画成×，已提交未出分的画成空心点（评测失败单独着色），上层每次激活的决定（提交修改/看过不改）按层画在底部，悬停或下方列表可读全文和`changed_surface`。数据与`scripts/attempt_curves.py`同源（`rsiplat.monitoring.curves`）：分数取最底层运行的评测，Token取栈内所有`ledger.jsonl`中提交时刻已结算的量，上层决定取各层`control/layer/activations.jsonl`。优劣方向优先用配置`metrics.<id>.direction`，否则用运行task spec里`run_intent.evaluation`声明的方向；都没有时只画分数点、不画阶梯。标注不调用LLM。
- 分页读取平台事件或原生归档，使用原事件字段；归档成员进行摘要核验。历史脱敏归档明确标注，不能还原成无损原件。
- 新配置运行自动写控制进程心跳、缓存资源状态及总流程结果。Agent会话结束不等于终评结束。心跳过期是未知，不推断进程停止。
- 资源页显示缓存租约状态和申请形状，未测量的GPU利用率/显存显示未知。没有额外GPU探测、API请求或调度器操作。
- 总览与每行显示已记账Token、未决预留上界及累计已结算GPU卡时；“进程与资源”展开预算、结果不明请求、排队/配置时长、申请GPU/CPU/内存和逐个租约。申请规格来自心跳或账本锚定且摘要核验通过的operation compute凭据，不等同于实际分配。
- 原生留存新增 `agent.evidence.trace_content`，默认 `original`；`sanitized`为显式选择。原始模式保留原生会话的记录字节，不由摘要覆盖。Agent自己的工具能看到它的受限驱动凭据，会话打印过环境变量时原件里会出现；发现传入的已知凭据时逐处替换为`[REDACTED]`，每个文件条目、manifest和留存回执都记录替换次数（`redacted_credentials`），不悄悄改写；无法逐字节替换时仍拒绝留存。恢复checkpoint独立保持现有核验。

## 数据来源与限制

`monitor_trajectory.jsonl` / `gate_audit.jsonl`提供运行中的控制动作；原生详细轨迹使用会话收尾时已归档的`session_evidence.tar.gz`。完整原生消息的运行中持续传输尚未实现，UI不能在收尾前显示尚未归档的消息。可配置`layout.native`读取已有的实时JSONL来源；新来源可以通过独立观测Adapter接入，不改变Agent循环。

旧运行没有新增心跳和总流程结果，因此其在线状态默认未知；Agent结束记录不会被当作所有资源停止。历史正式结果与开发分数保持各自协议身份，不跨运行强行比较。

文件布局可通过`layout`配置覆写`events/broker/receipts/archives/native/reports/compute_requests`，路径必须在运行目录内。默认只读取已声明的文件种类，不跟随回执中的绝对路径，不提供任意文件下载；软链接与越界路径拒绝。

用量来自运行根目录的`ledger.jsonl`，复用Budget的完整性核验与请求状态规则，只在内存回放；共享预算的嵌套子Host账本不重复加总。相同charge_id/lease_id回执去重，冲突或损坏返回未知。预留按每个请求最新状态计算，`uncertain`继续保留上界，不计作实际用量；独立输入/输出/推理明细及金额没有可靠记录时不推算。没有累计Token上限与缺配置分别显示。已结算Token按请求所记的用途汇总为`tokens_by_purpose`（`agent`、`harness_evaluation`等，未记用途的计入`unattributed`）；客户端中途断开、以流内已报计数或预留上界结算的请求数为`partial_settlements`。卡时为结算后的GPU数量乘持有时长，基础设施故障的实际持有与计入任务预算的卡时分列；未结束租约尚未入账，无法据此推算实时GPU利用率。

账本读取所有完整记录并按文件身份、大小、修改时间缓存，不截取尾部计算累计量。未写完的尾记录暂缓计入并提示；超过`max_file_bytes`（默认8MiB）的账本返回未知，可按部署需要增大该限制。此接口是现存文件的观测，并不声称轮转后能恢复已删除的历史。总览合计覆盖全部已发现且账本有效的运行（含历史），显示覆盖数量；缺失运行不当作零。

对于只发布标量baseline/selected摘要的评测器，可配置`score_views`声明摘要位置、指标、split、phase以及同一候选的标准评测回执位置；只有候选身份和得分都与回执一致时才加入图表。示例配置包含Formal413的这种声明，解析器不按任务名称选择逻辑。指标的`range`限定正常显示范围，`direction`定义最佳值方向，`unit`控制原始分数或百分比展示；超出声明范围的实际分数仍保留，不裁掉数据。

大量运行通过后台索引逐步载入，列表每页8项。没有心跳但刚出现动作的运行标记为“近期有动作/进程待确认”，不称为控制进程在线。新运行心跳与既有动作分别记录观测时间。

监控读取端缺少数据时返回缺失/未知，不修复账本、不重启运行、不刷新Broker去触发评分，也不把UI展示变成新的Agent决策。摘要目前是结构化事件投影，未调用额外LLM。真实N层RSI、GPU遥测采集、统计显著性推断不作为本次已完成项。

## API

- `GET /api/runs`：运行概览、最新事件、资源观测与分数组。
- `GET /api/runs/{id}`：单运行观察投影。
- `GET /api/runs/{id}/steps`：该运行所在层级栈的改进阶梯（`points`含`best`/`improved`/`label`/`rationale`，另有`pending`、`layers`、`total_tokens`）；同一栈缓存20秒。没有分数时`status`为`no_scores`，栈内有多个各自评测的运行时为`ambiguous`。
- `GET /api/runs/{id}/sources`：允许读取的记录来源。
- `GET /api/runs/{id}/sources/{source}?after=0&limit=100`：JSONL增量读取；返回generation与下一字节游标，后续传入generation检测轮转。
- 原生归档同一路径不指定member时返回成员清单；指定`member=...&after=0`时分页读取原生JSONL，after为行号。

所有接口只读，错误不返回原始异常正文。任意其他UI可以消费同一API。
