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
- 分页读取平台事件或原生归档，使用原事件字段；归档成员进行摘要核验。历史脱敏归档明确标注，不能还原成无损原件。
- 新配置运行自动写控制进程心跳、缓存资源状态及总流程结果。Agent会话结束不等于终评结束。心跳过期是未知，不推断进程停止。
- 资源页显示缓存租约状态和申请形状，未测量的GPU利用率/显存显示未知。没有额外GPU探测、API请求或调度器操作。
- 原生留存新增 `agent.evidence.trace_content`，默认 `original`；`sanitized`为显式选择。原始模式保留原生会话的记录字节，不由摘要覆盖。发现传入的已知凭据时拒绝留存，不悄悄改写原件。恢复checkpoint独立保持现有核验。

## 数据来源与限制

`monitor_trajectory.jsonl` / `gate_audit.jsonl`提供运行中的控制动作；原生详细轨迹使用会话收尾时已归档的`session_evidence.tar.gz`。完整原生消息的运行中持续传输尚未实现，UI不能在收尾前显示尚未归档的消息。可配置`layout.native`读取已有的实时JSONL来源；新来源可以通过独立观测Adapter接入，不改变Agent循环。

旧运行没有新增心跳和总流程结果，因此其在线状态默认未知；Agent结束记录不会被当作所有资源停止。历史正式结果与开发分数保持各自协议身份，不跨运行强行比较。

文件布局可通过`layout`配置覆写`events/broker/receipts/archives/native/reports`，路径必须在运行目录内。默认只读取已声明的文件种类，不跟随回执中的绝对路径，不提供任意文件下载；软链接与越界路径拒绝。

对于只发布标量baseline/selected摘要的评测器，可配置`score_views`声明摘要位置、指标、split、phase以及同一候选的标准评测回执位置；只有候选身份和得分都与回执一致时才加入图表。示例配置包含Formal413的这种声明，解析器不按任务名称选择逻辑。指标的`range`限定正常显示范围，`direction`定义最佳值方向，`unit`控制原始分数或百分比展示；超出声明范围的实际分数仍保留，不裁掉数据。

大量运行通过后台索引逐步载入，列表每页8项。没有心跳但刚出现动作的运行标记为“近期有动作/进程待确认”，不称为控制进程在线。新运行心跳与既有动作分别记录观测时间。

监控读取端缺少数据时返回缺失/未知，不修复账本、不重启运行、不刷新Broker去触发评分，也不把UI展示变成新的Agent决策。摘要目前是结构化事件投影，未调用额外LLM。真实N层RSI、GPU遥测采集、统计显著性推断不作为本次已完成项。

## API

- `GET /api/runs`：运行概览、最新事件、资源观测与分数组。
- `GET /api/runs/{id}`：单运行观察投影。
- `GET /api/runs/{id}/sources`：允许读取的记录来源。
- `GET /api/runs/{id}/sources/{source}?after=0&limit=100`：JSONL增量读取；返回generation与下一字节游标，后续传入generation检测轮转。
- 原生归档同一路径不指定member时返回成员清单；指定`member=...&after=0`时分页读取原生JSONL，after为行号。

所有接口只读，错误不返回原始异常正文。任意其他UI可以消费同一API。
