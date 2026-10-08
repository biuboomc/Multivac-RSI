# 配置评测后端

Task Package 的 evaluation target 决定 evaluator。`Host.from_task_package()` 统一装配配置、Broker、评测后端与 Monitor；Agent 通过 Gate 提交冻结候选、查询进度、读取反馈和选择结果。支持同步提交，以及返回句柄的异步提交。真实库验收见[进度记录](PLATFORM_PROGRESS_2026-10-08.md)。

## 内置后端

`command` 执行配置命令并读取 `metrics` JSON 回执。`lm_eval_harness` 可直接调用官方 `python -m lm_eval`，解析原生结果目录；也可使用自有包装命令。运行环境负责依赖，平台不会自动安装。官方 CLI 路径会校验原生 task 定义实际使用的 split，并保存实际样本数和 task version。

以下是 evaluation target 的配置片段，放入现有 evaluation config 的 `targets` 数组：

```json
{
  "id": "main",
  "modality": "llm",
  "adapter": "lm_eval_harness",
  "backend_api_version": "rsiplat.evaluation_backend.v1",
  "execution_mode": "async",
  "required_capabilities": ["asynchronous"],
  "suite": "arc_easy",
  "split": "test",
  "candidate_kind": "final_model",
  "feedback": "aggregate",
  "metrics": [{"id": "arc_easy.acc,none", "direction": "maximize", "public": true}],
  "evaluator_runtime": {
    "fingerprint": "evaluator-image@sha256:<实际镜像摘要>",
    "python": "/evaluation_env/bin/python",
    "model_args": {"device": "cpu", "dtype": "float32"},
    "limit": 2,
    "batch_size": 1,
    "seed": "23,23,23,23",
    "timeout_s": 7200
  }
}
```

这仍是配置片段，需填入已有任务包并替换实际环境路径和 fingerprint。已验证的环境为 lm-eval 0.4.9.2、Transformers 4.57.6、HF Hub 0.36.2；ROLL 原环境的 Transformers 5.2 不兼容此版本 lm-eval。ARC 两题仅证明接口执行，不是五类任务复现。任务名、split、prompt 和 metric 必须按实际库版本及研究协议核对。

## 生命周期与 Agent 操作

```bash
rsiplat eval submit-attempt --kind final_model --path artifacts/model-001 --async \
  --rationale "Agent chosen change" --changed-surface weights
rsiplat eval attempt-status <attempt-id>
rsiplat eval wait <attempt-id> --timeout 30
rsiplat eval last-result
rsiplat eval request-final --attempt-id <attempt-id>
```

`wait` 超时仅结束本次观察，保持原句柄和正在运行的评测；不取消、不重跑。读取 status/wait 不代替 Agent 读取反馈。`--timeout` 是观察超时；evaluator runtime 的 `timeout_s` 默认 7200，任务总时间限制单独配置。

版本化后端实现 `capabilities/evaluate/status/wait/cancel/resume/receipt/usage`，以 `evaluation_backend` 类别注册。内置线程桥支持异步执行、取消排队任务及恢复已完成回执；不支持中断已开始的 scorer 或 Host 重启后重接正在运行的评分任务。任务要求不支持的能力时，启动拒绝。GPU 和 token 用量未测量时返回 null。

指标保留原始量纲。第一个公开声明指标为主指标；其他指标独立返回。`minimum_delta` 与 `direction` 控制主指标改善判定。当前不支持隐式组合指标或外部 adapter 的 bit/per_item 反馈。

## 自有评测插件

旧同步插件使用 `evaluation` 类别，factory 接收 Host-only `target`，返回 `prepare/score/receipt/project_feedback`。原生异步插件使用 `evaluation_backend` 类别，实现上述生命周期并返回 `EvaluationCapabilities`。配置 `backend_api_version`、异步模式或 required capabilities 会选择生命周期路径。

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

## Agent 自主进程参考入口

```python
from rsiplat.host import Host
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.agent_process import AgentProcessSpec, run_agent_process

host = Host.from_task_package("/task_package", LocalProcessBackend("/run/units"), "/run/session")
try:
    # JSON 配置须包含 harness 和 driver；只填写 api_key_env 名称。
    report = run_agent_process(host, AgentProcessSpec.from_mapping(agent_config))
finally:
    host.close()
```

任务必须声明 `ownership=agent_owned`。Host 只启动一次独立 runner 进程，初始目标来自任务 brief，后续研究 prompt 来自 Agent 的 `agent_next.json`。driver 的 `kind` 可选 `openai_compatible` 或 `local_serve`，base_url/model 与 target model 独立；harness 缺失会失败。

此参考 transport 仅允许 `dev-open`，与 Host 共用文件系统，不提供隔离。远程容器路径继续使用 `agent_cpu` 启动同一 runner；当前参考进程不代表远程配置装配、完整累计预算和恢复已经验收。DSH 的权限模式通过其原生 `DSH_PERMISSION_MODE` 配置，不能把 dev-open 的工具成功当成 sandbox 支持。
