# 配置评测后端

当前接口支持在 Host 端根据 Task Package 的 evaluation target 创建 evaluator，不需要为每个任务手工编写装配代码。评分仍同步执行；异步 lifecycle 与真实库验收见[进度记录](PLATFORM_PROGRESS_2026-10-08.md)。

## 内置后端

`command` 接收候选和 target 文件，执行配置命令，读取包含 `metrics` 的 JSON 回执。`lm_eval_harness` 接收 lm-evaluation-harness 结果文件并解析其 `results`；运行环境必须提供实际库及结果输出包装命令，平台不会自动安装依赖。

以下是 evaluation target 的配置片段，放入现有 evaluation config 的 `targets` 数组：

```json
{
  "id": "main",
  "modality": "llm",
  "adapter": "lm_eval_harness",
  "suite": "gpqa_diamond",
  "split": "test",
  "candidate_kind": "final_model",
  "feedback": "aggregate",
  "metrics": [{"id": "gpqa_diamond.acc,none", "direction": "maximize", "public": true}],
  "evaluator_runtime": {
    "fingerprint": "evaluator-image@sha256:<实际镜像摘要>",
    "command": ["python", "/evaluator/run_lm_eval.py", "--candidate", "{candidate}", "--target", "{target}", "--results", "{results}"],
    "timeout_s": 7200
  }
}
```

示例中的 `/evaluator/run_lm_eval.py` 由 evaluator 环境提供，不是仓库已有脚本；该配置片段本身不是可直接运行的任务包。任务名、split 与 metric ID 必须按所使用的 lm-eval 版本确认，不能只改标签。此处 GPQA 示例只是接口说明，不等于 RSIBench 的固定评测协议。

指标保留原始量纲。第一个公开声明指标为主指标；其他指标独立返回。`minimum_delta` 与 `direction` 控制主指标改善判定。当前不支持隐式组合指标或外部 adapter 的 bit/per_item 反馈。

## 自有评测插件

插件使用已有 `AdapterRegistry` 的 `evaluation` 类别，factory 接收 Host-only `target`，返回实现 `prepare/score/receipt/project_feedback` 的对象。

```python
from rsiplat.adapters import AdapterRegistry
from rsiplat.eval_broker import EvalBroker

registry = AdapterRegistry()
registry.register("evaluation", "my-evaluator", my_evaluator_factory)
# 在配置中设置 adapter 为 my-evaluator。
broker = EvalBroker.open_from_package(
    package, workroot=agent_workspace, run_dir=host_evaluation_dir,
    adapter_registry=registry,
)
```

`my_evaluator_factory`、`package` 和目录由用户的 Host 入口提供。也可显式调用 `registry.load_entry_points()` 加载已安装插件；任务 manifest 不会触发任意模块导入。

选择外部后端后，Broker 不初始化旧的 native scorer。CLI 的 `--kind` 由配置决定，Host 校验候选类型。外部后端经 Gate 的 submit/last-result/request-final 路径评分与选择候选；Host 负责执行，研究内容由 Agent 产生。

每个 attempt 使用独立输出目录。重复 ID、缺失配置指标或非有限指标会失败，不能复用旧回执掩盖新候选的评测失败。后端反馈仍由 Broker 按配置再次过滤。
