# 自有算力、评测器和任务的首跑示例

这个包通过 `multivac_rsi.backends:user-process` 注册用户的 CPU 执行环境，
通过 `multivac_rsi.adapters:evaluation_backend.source_solver_accuracy` 注册源码
评测后端。既有 json_accuracy 仍提供独立的答案 JSON 评测示例。
生成器创建自己的 Task Package 和统一启动配置，
无需修改平台核心。研究候选、solver 和反馈后的修改留给真实 Agent。

这是开发环境示例：没有容器、GPU、文件系统或网络隔离，也不支持跨进程
重接 live lease。`image` 仅是执行标签，实际使用配置的 Python。
任务要求这些能力时网关会拒绝。不要用于需要保护私有题目/管理凭据的研究。
自有集群接入时替换 backend 实现，按真实能力声明；平台上层流程不变。

在已安装平台及 DSH Harness 的 Linux Host 环境中：

```sh
python -m pip install ./examples/plugins/json_accuracy ./examples/plugins/user_process
multivac-rsi-example-user-init --output ./my-first-task \
  --base-url http://127.0.0.1:8000/v1 --model YOUR_CONTROLLER_MODEL --max-tokens 128000
multivac-rsi-run ./my-first-task/launch.json --check
```

输出目录必须不存在。生成器只写固定任务输入与评分资产，没有初始候选，
不调用模型或申请算力。`--check` 不导入插件实现、不测试模型连接或实际能力。
远程兼容 API 可以选 `--driver-kind openai_compatible`；单次生成上限显式
由 `--max-tokens` 设置，按服务商实际能力选择，例如 Gemini 使用 65536。
运行进程中的 `RSI_DRIVER_KEY` 必须配置好；无认证本地服务需要提供其接受
的占位值。配置只记录环境变量名，不保存密钥值。

```sh
multivac-rsi-run ./my-first-task/launch.json
```

Agent 创建自己的 triangular-number solver，提交 `--kind code` 的源码候选、
读取真实反馈，继续修改/验证程序，最后自主选择合法候选。初始配置要求两次
完成的评测，超时两小时。评测插件通过 Host 注入的 EvaluationRuntimeContext
申请 HEVAL CPU lease；同一个用户 Compute 后端执行冻结程序，读取固定公开
输入并产生真实答案文件。程序接口是 `python solver.py inputs.json answers.json`。
Agent 也可以申请 env lease 自测，使用 `multivac-rsi lease`，无需接触物理环境管理接口。

固定评测执行是对 Agent 提交的响应。Host 不生成候选程序，不替 Agent 决定
第二轮方法。相同输出可以来自不同源码版本，但重复源码仍由 Monitor 拒绝。
执行失败、缺失/错误输出属于 candidate 错误；算力失败属于 infrastructure；
固定评分材料变更属于 evaluator 错误。失败不产生伪造分数，并释放已申请 lease。

`launch.json` 的 `compute.options.python/root` 是用户算力参数；
`package/manifest.json` 中 target 的 `evaluator_runtime` 是独立评测参数。
source_solver_accuracy 的 fingerprint 绑定已安装插件源码、公开输入和固定
答案表字节。typed receipt 的 model_fingerprint 绑定冻结源码，metadata 同时
记录实际执行 lease、输入摘要和取回输出 ArtifactRef；公开反馈仅为配置允许的指标。
`requirements-evaluator.txt` 只记录直接安装版本，不是完整传递依赖锁。
更换评分实现、答案表或路径后应生成新任务与运行目录，不修改旧权威配置。

观察 `run/monitor_trajectory.jsonl`、`run/gate_audit.jsonl`、
`run/heval/broker_state.json`、`run/agent_process/report.json` 及原生轨迹归档。
核验候选与 receipt 摘要、实际 lease 执行与释放、反馈后的 Agent 修改、
最终选择和停止原因。没有真实 driver 轨迹的插件评分测试不算自主首跑。

当前 `local_process` 不支持 checkpoint 续跑，也不提供 live reconnect。
失败时保留目录和报告，按错误修正环境后生成新目录；不能通过覆盖旧 run
清除预算。需要恢复研究会话时选择具有相应能力的 Compute worker transport。

验证：`python -m pytest tests/test_user_process_example.py tests/test_user_source_evaluator.py`；真实安装和模型
首跑证据需另行记录，单元测试不能代替它们。
