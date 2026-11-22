# 自定义评测插件示例

此插件用 Host 私有答案表评测候选 JSON，返回 `accuracy`。它不调用模型，
不执行候选代码，目的是提供用户可安装、可替换的最小评测后端。
开源库后端采用相同注册和生命周期协议；库命令、环境、输入转换和
原生结果解析放在插件中，不在 Kernel 增加任务分支。

在安装平台的 Host 环境运行：

```sh
python -m pip install ./examples/plugins/json_accuracy
```

运行配置显式选择已安装插件：

```json
{"plugins":{"adapters":["evaluation_backend.json_accuracy"]}}
```

评测 target 配置示意（这些字段合并到任务的统一评测配置）：

```json
{
  "id": "custom",
  "adapter": "json_accuracy",
  "backend_api_version": "multivac_rsi.evaluation_backend.v1",
  "execution_mode": "async",
  "modality": "llm",
  "suite": "my-classification-task",
  "candidate_kind": "answers",
  "feedback": "aggregate",
  "metrics": [{"id":"accuracy","direction":"maximize"}],
  "evaluator_runtime": {
    "answer_key": "/host/private/answers.json",
    "fingerprint": "json-accuracy@sha256:<computed digest>"
  }
}
```

候选与答案表格式均为 `{"question-id":"answer"}`。缺失答案计为错误。
Host 启动前计算摘要：`sha256(plugin_source_bytes + b'\0' + answer_key_bytes)`，
加上 `json-accuracy@sha256:` 前缀。答案表路径和源码是 Host 可信输入；
不能让研究 Agent 写入或替换。`execution_context.candidate_sha256` 由
Broker 注入，用户不应自行设置。插件拒绝与冻结摘要不符的候选。

`ThreadedEvaluationBackend` 提供 evaluate/status/wait/cancel/resume/receipt/usage。
它支持排队取消与已完成回执恢复；不支持正在运行的取消或跨进程重接。
需要这些能力的任务必须提供真正支持它们的后端，不能只修改能力声明。
此示例只提供 aggregate/none 反馈，不返回答案表、逐题明细或私有路径。

需要 GPU、容器或物理环境的 evaluator，可在 factory 中显式声明
`runtime_context` 参数，使用其中的 Compute、Artifact、Environment 和
Monitor 接口；每次申请资源必须在 finally 中释放。参考
`tests/test_evaluation_runtime_context.py` 的真实本地 Compute 生命周期验证。

验证：`python -m pytest tests/test_custom_evaluator_example.py`。
该测试验证插件加载、真实评分、候选身份、错误配置与能力拒绝；
它不表示任何第三方评测库或自主 Agent 任务已经通过验收。
